import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from camie_tagger import sidecar


def test_exiftool_nonzero_exit_is_an_error(monkeypatch):
    monkeypatch.setattr(sidecar, "ensure_exiftool", lambda binary: binary)
    monkeypatch.setattr(
        sidecar.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr="Permission denied"
        ),
    )
    with pytest.raises(sidecar.ExiftoolError, match="Permission denied"):
        sidecar.run_exiftool("exiftool", ["-ver"])


def test_invalid_sidecar_json_is_not_treated_as_empty():
    with pytest.raises(sidecar.ExiftoolError):
        sidecar._parse_taglist("not valid JSON")


def test_existing_sidecar_does_not_prove_update_succeeded(tmp_path, monkeypatch):
    image = tmp_path / "image.jpg"
    sidecar.sidecar_path(image).touch()
    monkeypatch.setattr(
        sidecar,
        "run_exiftool",
        lambda *args, **kwargs: (json.dumps([{"TagsList": ["manual/tag"]}]), ""),
    )
    assert sidecar.write_taglist("exiftool", image, ["character/new"]).startswith("ERR:")


@pytest.mark.parametrize("payload", ["[]", "{}", '[{"Error":"bad XMP"}]', '[{"TagsList":42}]'])
def test_unreadable_metadata_is_rejected(payload):
    with pytest.raises(sidecar.ExiftoolError):
        sidecar._parse_taglist(payload)


@pytest.fixture
def fake_exiftool(tmp_path, monkeypatch):
    image = tmp_path / "image with spaces.jpg"
    sidecar.sidecar_path(image).touch()
    store = SimpleNamespace(image=image, tags=["manual/tag"], calls=[])

    def run(binary, arguments, **kwargs):
        store.calls.append(arguments)
        if "-j" in arguments:
            return json.dumps([{"TagsList": store.tags}]), ""
        for argument in arguments:
            if argument.startswith(f"-{sidecar.TAGS_FIELD}+="):
                store.tags.append(argument.split("+=", 1)[1])
            elif argument.startswith(f"-{sidecar.TAGS_FIELD}-="):
                store.tags.remove(argument.split("-=", 1)[1])
        return "1 image files updated", ""

    monkeypatch.setattr(sidecar, "run_exiftool", run)
    return store


def test_merge_is_deduplicated_and_idempotent(fake_exiftool):
    store = fake_exiftool
    assert sidecar.write_taglist("exiftool", store.image, ["character/new"] * 2) == "+1"
    assert sidecar.write_taglist("exiftool", store.image, ["character/new"]) == "NO_CHANGE"
    assert store.tags == ["manual/tag", "character/new"]


def test_update_preserves_unrelated_tags(fake_exiftool):
    store = fake_exiftool
    store.tags.append("character/old")
    assert sidecar.update_taglist(
        "exiftool", store.image, ["character/new"], ["character/old"]
    ) == "+1-1"
    assert store.tags == ["manual/tag", "character/new"]


@pytest.mark.parametrize("argument", ["general/tag\n-overwrite_original", "bad\rpath.xmp"])
def test_argfile_line_breaks_are_rejected(argument):
    with pytest.raises(sidecar.ExiftoolError, match="line breaks"):
        sidecar.run_exiftool("exiftool", [argument])


def test_argfile_is_removed_after_subprocess_error(tmp_path, monkeypatch):
    monkeypatch.setattr(sidecar, "ensure_exiftool", lambda binary: binary)
    paths = []

    def fail(arguments, **kwargs):
        paths.append(Path(arguments[-1]))
        assert paths[0].read_text(encoding="utf-8") == "-ver\n"
        raise sidecar.subprocess.TimeoutExpired(arguments, 1)

    monkeypatch.setattr(sidecar.subprocess, "run", fail)
    with pytest.raises(sidecar.ExiftoolError, match="timed out"):
        sidecar.run_exiftool("exiftool", ["-ver"])
    assert not paths[0].exists()


def test_invalid_directory_scan_is_not_treated_as_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(sidecar, "run_exiftool", lambda *args, **kwargs: ("invalid", ""))
    with pytest.raises(sidecar.ExiftoolError):
        sidecar.scan_directory_taglists("exiftool", tmp_path)


@pytest.fixture
def stay_open_process(tmp_path, monkeypatch):
    script = tmp_path / "fake_exiftool.py"
    script.write_text(
        """
import json
import sys
import time

arguments = []
for line in sys.stdin:
    argument = line.rstrip("\\r\\n")
    if arguments == ["-stay_open"] and argument == "False":
        break
    if not argument.startswith("-execute"):
        arguments.append(argument)
        continue
    if "EXIT" in arguments:
        sys.exit(3)
    if "HANG" in arguments:
        time.sleep(60)
    status = 1 if "FAIL" in arguments else 0
    if status:
        print("Permission denied", file=sys.stderr, flush=True)
    elif "WARN" in arguments:
        print("A warning", file=sys.stderr, flush=True)
    print(json.dumps([{"TagsList": ["manual/tag"]}]), flush=True)
    marker = arguments[arguments.index("-echo4") + 1]
    print(marker.replace("${status}", str(status)), file=sys.stderr, flush=True)
    print("{ready" + argument.removeprefix("-execute") + "}", flush=True)
    arguments = []
""",
        encoding="utf-8",
    )
    original_popen = sidecar.subprocess.Popen
    processes = []

    def popen(arguments, **kwargs):
        process = original_popen([sys.executable, "-u", str(script)], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(sidecar, "ensure_exiftool", lambda binary: binary)
    monkeypatch.setattr(sidecar.subprocess, "Popen", popen)
    return processes


def test_stay_open_reuses_process_and_keeps_request_diagnostics_separate(stay_open_process):
    with sidecar.ExiftoolSession("exiftool") as session:
        stdout, stderr = sidecar.run_exiftool(session, ["WARN"])
        assert sidecar._parse_taglist(stdout) == ["manual/tag"]
        assert stderr.strip() == "A warning"
        assert sidecar.run_exiftool(session, ["-j"])[1] == ""
        assert len(stay_open_process) == 1
        assert stay_open_process[0].poll() is None
    assert stay_open_process[0].poll() is not None


def test_stay_open_command_error_does_not_poison_next_request(stay_open_process):
    with sidecar.ExiftoolSession("exiftool") as session:
        with pytest.raises(sidecar.ExiftoolError, match="Permission denied"):
            sidecar.run_exiftool(session, ["FAIL"])
        assert sidecar._parse_taglist(sidecar.run_exiftool(session, ["-j"])[0]) == ["manual/tag"]
    assert len(stay_open_process) == 1


@pytest.mark.parametrize("argument, message", [("HANG", "timed out"), ("EXIT", "closed")])
def test_stay_open_timeout_or_exit_closes_process(stay_open_process, argument, message):
    with sidecar.ExiftoolSession("exiftool") as session:
        with pytest.raises(sidecar.ExiftoolError, match=message):
            sidecar.run_exiftool(session, [argument], timeout=1)
    assert stay_open_process[0].poll() is not None


def test_scan_selected_images_only_reads_existing_candidate_sidecars(tmp_path, monkeypatch):
    images = [tmp_path / f"{name}.jpg" for name in ("old", "new", "missing")]
    for image in images[:2]:
        sidecar.sidecar_path(image).touch()
    calls = []

    def scan(binary, arguments, **kwargs):
        calls.append(arguments)
        return json.dumps([{
            "SourceFile": str(sidecar.sidecar_path(images[1])),
            "TagsList": ["manual/tag"],
        }]), ""

    monkeypatch.setattr(sidecar, "run_exiftool", scan)
    assert sidecar.scan_image_taglists("exiftool", images[1:]) == {images[1]: ["manual/tag"]}
    assert calls == [["-j", f"-{sidecar.TAGS_FIELD}", str(sidecar.sidecar_path(images[1]))]]


def test_scan_selected_images_without_sidecars_does_not_start_exiftool(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("No ExifTool request is needed without candidate sidecars")

    monkeypatch.setattr(sidecar, "run_exiftool", unexpected)
    assert sidecar.scan_image_taglists("exiftool", [tmp_path / "new.jpg"]) == {}


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not installed")
def test_real_exiftool_roundtrip_preserves_image_and_manual_tags(tmp_path):
    image = tmp_path / "image with spaces.jpg"
    Image.new("RGB", (8, 4), "red").save(image)
    original_hash = hashlib.sha256(image.read_bytes()).digest()

    assert sidecar.write_taglist("exiftool", image, ["manual/tag"]) == "+1"
    assert sidecar.write_taglist("exiftool", image, ["character/old"]) == "+1"
    assert sidecar.write_taglist("exiftool", image, ["character/old"]) == "NO_CHANGE"
    assert sidecar.update_taglist(
        "exiftool", image, ["character/new"], ["character/old"]
    ) == "+1-1"
    assert set(sidecar.read_taglist("exiftool", image)) == {"manual/tag", "character/new"}
    assert sidecar.scan_directory_taglists("exiftool", tmp_path)[image] == ["manual/tag", "character/new"]
    assert hashlib.sha256(image.read_bytes()).digest() == original_hash


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not installed")
def test_real_stay_open_roundtrip_and_error_recovery(tmp_path):
    image = tmp_path / "image with spaces.jpg"
    Image.new("RGB", (8, 4), "red").save(image)
    original = image.read_bytes()
    with sidecar.ExiftoolSession("exiftool") as session:
        assert sidecar.write_taglist(session, image, ["manual/tag"]) == "+1"
        assert sidecar.write_taglist(session, image, ["character/old"]) == "+1"
        assert sidecar.update_taglist(session, image, ["character/new"], ["character/old"]) == "+1-1"
        assert set(sidecar.read_taglist(session, image)) == {"manual/tag", "character/new"}
        assert sidecar.scan_image_taglists(session, [image])[image] == ["manual/tag", "character/new"]
        with pytest.raises(sidecar.ExiftoolError):
            sidecar.run_exiftool(session, ["-j", str(tmp_path / "missing.xmp")])
        assert sidecar.read_taglist(session, image) == ["manual/tag", "character/new"]
    assert image.read_bytes() == original


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not installed")
def test_real_exiftool_invalid_sidecar_is_not_overwritten(tmp_path):
    image = tmp_path / "image.jpg"
    xmp = sidecar.sidecar_path(image)
    xmp.write_bytes(b"not XMP")

    assert sidecar.write_taglist("exiftool", image, ["character/new"]).startswith("ERR:")
    assert xmp.read_bytes() == b"not XMP"


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("exiftool") is None, reason="exiftool is not installed")
def test_real_exiftool_scan_without_sidecars_is_empty(tmp_path):
    Image.new("RGB", (8, 4), "red").save(tmp_path / "image.jpg")
    assert sidecar.scan_directory_taglists("exiftool", tmp_path) == {}