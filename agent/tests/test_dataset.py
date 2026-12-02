import json
from pathlib import Path

import pytest

from mun_agent.cli import main
from mun_agent.dataset import load_dataset


def test_collect_command_persists_validated_dataset(tmp_path):
    config = Path(__file__).resolve().parents[1] / "configs/debug.json"
    output = tmp_path / "data"
    main(["collect", "--config", str(config), "--out", str(output),
          "--episodes", "2", "--seed", "7", "--device", "cpu"])
    replay, metadata = load_dataset(output)
    assert sum(map(len, replay.episodes)) == metadata["env_steps"]
    assert len(replay.episodes) == 2
    record = output / "collection.json"
    metadata["manifest"]["starts"][0]["seed"] += 1
    record.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(output)


def test_collection_checks_manifest_replay_and_event_alignment(tmp_path):
    from copy import deepcopy

    from mun_agent.collect import collect
    from mun_agent.dataset import save_dataset
    from mun_agent.replay import Replay

    replay, metadata = collect(seed=17, episodes=2, noise_levels=(0.0,), random_fraction=0.0)
    output = tmp_path / "dataset"
    save_dataset(output, replay, metadata)
    record_path = output / "collection.json"
    original = json.loads(record_path.read_text())

    def reject(update, error):
        record = deepcopy(original)
        update(record)
        record_path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match=error):
            load_dataset(output)

    reject(lambda r: r["reset_seeds"].reverse(), "reset_seeds")
    reject(lambda r: r["episode_provenance"].reverse(), "start_id")
    reject(lambda r: r["episode_provenance"][0].update(steps=0), "steps")
    reject(lambda r: r["episode_provenance"][0].update(reset_seed=0), "reset_seed")
    reject(lambda r: r["episode_provenance"][0].update(status="timeout"), "terminal flags")
    reject(lambda r: r.update(status_counts={}), "status_counts")

    legacy_record = deepcopy(original)
    del legacy_record["status_counts"]
    for row in legacy_record["episode_provenance"]:
        del row["status"]
    record_path.write_text(json.dumps(legacy_record))
    assert len(load_dataset(output)[0].episodes) == 2

    swapped = tmp_path / "swapped"
    save_dataset(swapped, Replay(reversed(replay.episodes)), metadata)
    with pytest.raises(ValueError, match="initial observation"):
        load_dataset(swapped)


def test_ksp_observed_initial_fuel_compared_at_archive_precision(tmp_path, monkeypatch):
    import numpy as np
    from ksp_env.recorder import KSPRecorder

    path = tmp_path / "ksp"
    writer = KSPRecorder(path, split="validation", craft="Apollo", save_name="baseline")
    obs = [0.] * 14
    obs[6] = 1.
    obs[13] = 1700.123456789
    assert abs(float(np.float32(obs[13])) - obs[13]) > 1e-5
    writer.start_episode(0, obs, {"mode": "save", "ut_s": 80.})
    writer.record_step([0.] * 4, obs, -50., False, True, .1, {"contact": False})
    writer.finish_episode(dict(status="timeout", in_target=False, main_fuel_used_kg=0.,
                               rcs_fuel_used_kg=0., total_fuel_used_kg=0.))
    writer.finalize()

    reads = []
    read_text = Path.read_text
    def track_reads(file, *args, **kwargs):
        if file == path / "collection.json":
            reads.append(file)
        return read_text(file, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", track_reads)
    replay, meta = load_dataset(path)
    assert len(reads) == 1
    assert replay.episodes[0].obs[0, 13] == np.float32(obs[13])
    # One representable change in the fuel field is still rejected.
    meta["episode_provenance"][0]["observed_initial_obs"][13] = float(
        np.nextafter(np.float32(obs[13]), np.float32(np.inf)))
    (path / "collection.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="observed reset"):
        load_dataset(path)


@pytest.mark.parametrize("writer", ["recorder", "mock"])
def test_load_ksp_collection_with_only_infrastructure_failures(tmp_path, writer):
    from mun_agent.dataset import load_ksp_dataset

    path = tmp_path / writer
    if writer == "recorder":
        from ksp_env.contracts import ResetError
        from ksp_env.recorder import KSPRecorder
        recorder = KSPRecorder(path, split="test", craft="Apollo", save_name="baseline")
        recorder.record_infrastructure_error(0, ResetError("test reset failure"))
        recorder.finalize()
    else:
        from mun_agent.backends import MockKSPBackend, StartSpec, collect_backend_episodes, save_ksp_collection
        backend = MockKSPBackend(fail_on_attempts={0: "reset_failure"})
        try:
            collected = collect_backend_episodes(backend, [StartSpec("origin")], lambda obs: [0.] * 4,
                                                 max_infra_retries=0)
        finally:
            backend.close()
        save_ksp_collection(path, *collected, split="test", craft="Apollo", save_name="baseline")

    replay, meta = load_ksp_dataset(path, expected_split="test")
    assert replay.episodes == ()
    assert meta["infrastructure_error_count"] == 1
    assert meta["env_steps"] == replay.transitions == meta["episodes"] == len(replay) == 0
    assert meta["status_counts"] == {}
    assert load_dataset(path)[1] == meta


@pytest.fixture
def ksp_metadata_sample(tmp_path):
    from ksp_env.contracts import ResetError
    from ksp_env.recorder import KSPRecorder

    path = tmp_path / "records"
    writer = KSPRecorder(path, split="adaptation", craft="Apollo", save_name="baseline")
    obs = [0.] * 14
    obs[6] = 1.
    obs[13] = 100.
    writer.start_episode("flight-1", obs, {"episode_id": "landing", "mode": "save", "ut_s": 15.})
    writer.record_step([0.] * 4, obs, -50., False, True, .1, {"contact": False})
    writer.finish_episode(dict(status="timeout", in_target=False, main_fuel_used_kg=1.1,
                               rcs_fuel_used_kg=.2, total_fuel_used_kg=1.3))
    writer.record_infrastructure_error(2, ResetError("retry"))
    writer.finalize()
    return path


def test_ksp_metadata_permitted_nulls_and_rounding(ksp_metadata_sample):
    folder = ksp_metadata_sample
    _, record = load_dataset(folder)
    row = record["episode_provenance"][0]
    row.pop("observed_initial_obs")
    row["total_fuel_used_kg"] += 5e-8
    record["status_counts"]["crash"] = 0
    (folder / "collection.json").write_text(json.dumps(record))
    failures = folder / "infrastructure_failures.jsonl"
    failure = json.loads(failures.read_text())
    failure["message"] = None
    failures.write_text(json.dumps(failure) + "\n")
    _, restored = load_dataset(folder)
    assert restored == record
    assert row["landing_error_m"] is None and failure["last_valid_ut_s"] is None


_MISSING = object()


@pytest.mark.parametrize(("category", "field", "value"), [
    ("collection", "episodes", True), ("collection", "env_steps", 1.),
    ("collection", "infrastructure_error_count", -1),
    ("collection", "status_counts", {"timeout": True}), ("collection", "status_counts", {"timeout": 1.}),
    ("collection", "status_counts", {"timeout": 1, "reset_failure": 0}),
    ("physical", "steps", True), ("physical", "steps", 1.),
    ("physical", "attempt_id", None), ("physical", "episode_id", []),
    ("physical", "episode_id", _MISSING), ("physical", "attempt_id", False),
    ("physical", "main_fuel_used_kg", -1.), ("physical", "rcs_fuel_used_kg", float("nan")),
    ("physical", "rcs_fuel_used_kg", False), ("physical", "main_fuel_used_kg", _MISSING),
    ("physical", "total_fuel_used_kg", float("inf")), ("physical", "total_fuel_used_kg", 1.31),
    ("physical", "landing_error_m", -1.), ("physical", "landing_error_m", _MISSING),
    ("physical", "reset_mode", ""), ("physical", "reset_ut_s", _MISSING),
    ("physical", "reset_ut_s", float("nan")), ("physical", "reset_ut_s", True),
    ("failure", "attempt_id", []), ("failure", "attempt_id", "flight-1"),
    ("failure", "message", 5), ("failure", "message", _MISSING),
    ("failure", "last_valid_ut_s", _MISSING), ("failure", "last_valid_ut_s", float("inf")),
    ("failure", "tick_sample_count", True), ("failure", "tick_sample_count", -1),
    ("failure", "tick_sample_count", 1.), ("failure", "tick_sample_count", _MISSING),
])
def test_ksp_reader_rejects_invalid_metadata(ksp_metadata_sample, category, field, value):
    filename = "infrastructure_failures.jsonl" if category == "failure" else "collection.json"
    path = ksp_metadata_sample / filename
    record = json.loads(path.read_text())
    row = record["episode_provenance"][0] if category == "physical" else record
    if value is _MISSING:
        del row[field]
    else:
        row[field] = value
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError):
        load_dataset(ksp_metadata_sample)
