import threading

import pytest

from camie_tagger.config import ConfigError
from camie_tagger.pipeline import run_tagging
from camie_tagger.state import StateStore


def test_limited_all_run_preserves_prior_state(settings, state, tagging):
    previous = settings.scan_dirs[0] / "previous.jpg"
    state.mark_processed(previous, 2, "+2")
    state.save_processed()
    image = settings.scan_dirs[0] / "new.jpg"
    image.touch()

    run_tagging(settings, state, mode="all", limit=1)

    reloaded = StateStore(settings.data_dir)
    assert reloaded.is_processed(previous)
    assert reloaded.is_processed(image)


def test_already_tagged_image_is_persisted(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.sidecars[image] = ["character/manual"]

    result = run_tagging(settings, state, mode="all")

    assert result.skipped == 1
    assert tagging.calls == []
    assert StateStore(settings.data_dir).is_processed(image)


def test_dry_run_does_not_write_state_or_sidecars(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    result = run_tagging(settings, state, mode="all", dry_run=True)

    assert result.tagged == 1
    assert not settings.data_dir.exists()
    assert tagging.sidecars == {}
    assert state.processed == {}


def test_failed_image_is_not_marked_processed(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.fail_on.add(image)

    result = run_tagging(settings, state, mode="all")

    assert result.failed == 1
    assert not StateStore(settings.data_dir).is_processed(image)


def test_reprocess_removes_only_model_owned_tags(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.sidecars[image] = ["character/old", "character/manual", "copyright/verified"]
    state.update_managed_tags(image, ["character/old"], source="model")
    state.update_managed_tags(image, ["copyright/verified"], source="tier0")
    state.mark_processed(image, 3, "+3")

    result = run_tagging(settings, state, mode="all", reprocess=True, allow_tag_removal=True)

    assert result.tagged == 1
    assert set(tagging.sidecars[image]) == {
        "character/manual", "copyright/verified", "character/new"
    }
    assert state.managed_tags(image, source="model") == {"character/new"}
    assert state.managed_tags(image, source="tier0") == {"copyright/verified"}
    assert state.processed[str(image)]["profile"]["model_fingerprint"] == "test-model"


def test_reprocess_legacy_tags_are_protected_and_second_run_is_idempotent(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.sidecars[image] = ["character/legacy"]
    state.mark_processed(image, 1, "+1")

    for _run in range(2):
        run_tagging(settings, state, mode="all", reprocess=True, allow_tag_removal=True)

    assert tagging.sidecars[image] == ["character/legacy", "character/new"]
    assert state.managed_tags(image) == {"character/new"}


def test_reprocess_dry_run_does_not_change_existing_state(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.sidecars[image] = ["character/manual"]
    state.mark_processed(image, 1, "+1")
    state.save_processed()
    before = (settings.data_dir / "processed.json").read_bytes()

    run_tagging(settings, state, mode="all", reprocess=True, dry_run=True)

    assert tagging.calls == [image]
    assert tagging.sidecars[image] == ["character/manual"]
    assert (settings.data_dir / "processed.json").read_bytes() == before


def test_reprocess_requires_explicit_nonincremental_mode(settings, state, tagging):
    with pytest.raises(ConfigError):
        run_tagging(settings, state, mode="recent", reprocess=True)


def test_narrowed_scan_preserves_records_from_other_directories(settings, state, tagging):
    previous = settings.scan_dirs[0] / "previous.jpg"
    previous.touch()
    state.mark_processed(previous, 1, "+1")
    narrowed = settings.scan_dirs[0] / "narrowed"
    narrowed.mkdir()
    image = narrowed / "new.jpg"
    image.touch()
    settings.scan_dirs = [narrowed]

    run_tagging(settings, state, mode="all")

    reloaded = StateStore(settings.data_dir)
    assert reloaded.is_processed(previous)
    assert reloaded.is_processed(image)


def test_already_tagged_dry_run_is_completely_read_only(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.sidecars[image] = ["character/manual"]
    run_tagging(settings, state, mode="all", dry_run=True)
    assert not settings.data_dir.exists()
    assert state.processed == {}


def test_provenance_only_record_becomes_processed_when_existing_tags_are_skipped(settings, state, tagging):
    image = settings.scan_dirs[0] / "image.jpg"
    image.touch()
    tagging.sidecars[image] = ["character/verified"]
    state.update_managed_tags(image, ["character/verified"], source="tier0")

    run_tagging(settings, state, mode="all")

    assert StateStore(settings.data_dir).is_processed(image)
    assert state.managed_tags(image, source="tier0") == {"character/verified"}


@pytest.mark.parametrize("limit", [0, -1, True])
def test_invalid_image_limit_is_rejected(settings, state, limit):
    with pytest.raises(ConfigError):
        run_tagging(settings, state, mode="all", limit=limit)


def test_recent_scan_only_checks_unprocessed_selected_images(settings, state, tagging):
    images = [settings.scan_dirs[0] / f"{name}.jpg" for name in ("a_old", "b_new", "c_new")]
    for image in images:
        image.touch()
    state.mark_processed(images[0], 1, "+1")
    tagging.sidecars[images[0]] = ["character/old"]
    tagging.sidecars[images[1]] = ["manual/tag"]

    run_tagging(settings, state, mode="recent", limit=1)

    assert tagging.scans == [[images[1]]]
    assert tagging.calls == [images[1]]
    assert tagging.sidecars[images[0]] == ["character/old"]
    assert tagging.sidecars[images[1]] == ["manual/tag", "character/new"]


def test_recent_run_with_no_candidates_does_not_scan_or_load_model(
    settings, state, tagging, monkeypatch
):
    from camie_tagger import pipeline

    image = settings.scan_dirs[0] / "old.jpg"
    image.touch()
    state.mark_processed(image, 1, "+1")

    def unexpected(*args, **kwargs):
        pytest.fail("An empty recent run must not start ExifTool or inference")

    monkeypatch.setattr(pipeline.sidecar, "scan_taglists", unexpected)
    monkeypatch.setattr(pipeline.sidecar, "scan_image_taglists", unexpected)
    monkeypatch.setattr(pipeline, "CamieTagger", unexpected)
    assert run_tagging(settings, state).total == 0


def test_pipeline_overlaps_preparation_inference_and_verified_writes(
    settings, state, tagging, monkeypatch
):
    from camie_tagger import pipeline

    images = [settings.scan_dirs[0] / f"{index}.jpg" for index in range(4)]
    for image in images:
        image.touch()
    main_thread = threading.current_thread()
    first_inference = threading.Event()
    second_preparation = threading.Event()
    first_write = threading.Event()
    second_inference = threading.Event()
    prepared = []
    inferred = []
    verified = set()

    class OverlappingTagger:
        fingerprint = "test-model"

        def __init__(self, *args):
            pass

        def preprocess(self, image):
            assert threading.current_thread() is not main_thread
            if image == images[1]:
                second_preparation.set()
                assert first_inference.wait(3)
            prepared.append(image)
            assert len(prepared) <= len(inferred) + 2
            return image

        def predict_tensor(self, image, *args):
            assert threading.current_thread() is main_thread
            if image == images[0]:
                first_inference.set()
                assert second_preparation.wait(3)
            if image == images[1]:
                assert first_write.wait(3)
                assert not state.is_processed(images[0])
                second_inference.set()
            inferred.append(image)
            return tagging.prediction

        def predict(self, image, *args):
            return self.predict_tensor(self.preprocess(image), *args)

    def write(binary, image, tags):
        assert threading.current_thread() is not main_thread
        if image == images[0]:
            first_write.set()
            assert second_inference.wait(3)
        verified.add(image)
        return "+1"

    original_mark = state.mark_processed

    def mark(image, *args, **kwargs):
        assert threading.current_thread() is main_thread
        assert image in verified
        original_mark(image, *args, **kwargs)

    monkeypatch.setattr(pipeline, "CamieTagger", OverlappingTagger)
    monkeypatch.setattr(pipeline.sidecar, "write_taglist", write)
    monkeypatch.setattr(state, "mark_processed", mark)
    result = run_tagging(settings, state, mode="recent")

    assert (result.tagged, result.failed) == (4, 0)
    assert inferred == images
    assert verified == set(images)
    assert all(StateStore(settings.data_dir).is_processed(image) for image in images)
    assert not any(thread.name.startswith("camie-") for thread in threading.enumerate())


@pytest.mark.parametrize("stage", ["preprocess", "inference", "write"])
def test_pipeline_worker_failures_leave_image_retryable_and_drain_other_writes(
    settings, state, tagging, monkeypatch, caplog, stage
):
    from camie_tagger import pipeline

    images = [settings.scan_dirs[0] / f"{index}.jpg" for index in range(3)]
    for image in images:
        image.touch()

    class FailingTagger:
        fingerprint = "test-model"

        def __init__(self, *args):
            pass

        def preprocess(self, image):
            if stage == "preprocess" and image == images[1]:
                raise OSError("preprocessing failed")
            return image

        def predict_tensor(self, image, *args):
            if stage == "inference" and image == images[1]:
                raise ValueError("inference failed")
            return tagging.prediction

    def write(binary, image, tags):
        if stage == "write" and image == images[1]:
            raise OSError("write failed")
        return "+1"

    monkeypatch.setattr(pipeline, "CamieTagger", FailingTagger)
    monkeypatch.setattr(pipeline.sidecar, "write_taglist", write)
    result = run_tagging(settings, state, mode="recent")

    assert (result.tagged, result.failed) == (2, 1)
    reloaded = StateStore(settings.data_dir)
    assert reloaded.is_processed(images[0])
    assert not reloaded.is_processed(images[1])
    assert reloaded.is_processed(images[2])
    assert "failed" in caplog.text
    assert not any(thread.name.startswith("camie-") for thread in threading.enumerate())


def test_pipeline_interrupt_waits_for_active_workers(settings, state, tagging, monkeypatch):
    from camie_tagger import pipeline

    images = [settings.scan_dirs[0] / f"{index}.jpg" for index in range(3)]
    for image in images:
        image.touch()
    interrupted = threading.Event()
    write_finished = threading.Event()

    class InterruptedTagger:
        fingerprint = "test-model"

        def __init__(self, *args):
            pass

        def preprocess(self, image):
            return image

        def predict_tensor(self, image, *args):
            if image == images[1]:
                interrupted.set()
                raise KeyboardInterrupt()
            return tagging.prediction

    def write(binary, image, tags):
        assert interrupted.wait(3)
        write_finished.set()
        return "+1"

    monkeypatch.setattr(pipeline, "CamieTagger", InterruptedTagger)
    monkeypatch.setattr(pipeline.sidecar, "write_taglist", write)
    with pytest.raises(KeyboardInterrupt):
        run_tagging(settings, state, mode="recent")

    assert write_finished.is_set()
    assert not any(thread.name.startswith("camie-") for thread in threading.enumerate())