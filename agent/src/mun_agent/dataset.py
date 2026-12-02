"""Store a replay together with the simulator manifest and collection provenance."""
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from mun_lander.env import TERMINAL
from mun_lander.evaluation import validate_manifest
from mun_lander.state import LanderState

from .replay import Replay


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_dataset(path, replay, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        replay_path = stage / "replay.npz"
        replay.save(replay_path)
        record = dict(metadata, replay_sha256=file_hash(replay_path))
        (stage / "collection.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
        stage.rename(path)


def _validate_provenance(replay, metadata):
    manifest = metadata["manifest"]
    starts = manifest["starts"]
    if len(replay.episodes) != len(starts):
        raise ValueError("episode count does not match collection manifest")
    expected = {"episodes": len(starts), "split": manifest["split"], "seed": manifest["seed"],
                "reset_seeds": [start["seed"] for start in starts],
                "env_steps": sum(map(len, replay.episodes))}
    for key, value in expected.items():
        if key in metadata and metadata[key] != value:
            raise ValueError(f"collection {key} does not match manifest or replay")

    rows = metadata.get("episode_provenance")
    if rows is not None and len(rows) != len(starts):
        raise ValueError("episode provenance count does not match manifest")
    counts = Counter()
    for i, (ep, start) in enumerate(zip(replay.episodes, starts, strict=True)):
        if not np.array_equal(ep.obs[0], LanderState.from_dict(start["initial_state"]).observation()):
            raise ValueError(f"episode {i} initial observation does not match manifest")
        if rows is None:
            continue
        row = rows[i]
        for key, value in (("start_id", start["id"]), ("reset_seed", start["seed"]), ("steps", len(ep))):
            if row.get(key) != value:
                raise ValueError(f"episode {i} provenance {key} does not match manifest or replay")
        if "status" in row:
            status = row["status"]
            # Legacy RSSM collections predate the per-episode terminal labels.
            truncated = status in ("timeout", "out_of_bounds")
            if status not in TERMINAL or ep.truncated[-1] != truncated or ep.terminated[-1] == truncated:
                raise ValueError(f"episode {i} status does not match terminal flags")
            counts[status] += 1
    if "status_counts" in metadata and (sum(counts.values()) != len(starts) or dict(counts) != metadata["status_counts"]):
        raise ValueError("collection status_counts do not match episode labels")


def load_dataset(path):
    path = Path(path)
    metadata = json.loads((path / "collection.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("collection metadata must be a JSON object")
    if metadata.get("source") == "ksp":
        return _load_ksp_replay(path, metadata, expected_split=None)
    manifest = metadata["manifest"]
    validate_manifest(manifest)
    if manifest["split"] != "train" or manifest["sha256"] != metadata["train_manifest_sha256"]:
        raise ValueError("collection manifest mismatch")
    replay_path = path / "replay.npz"
    if file_hash(replay_path) != metadata["replay_sha256"]:
        raise ValueError("collection replay checksum mismatch")
    replay = Replay.load(replay_path)
    _validate_provenance(replay, metadata)
    return replay, metadata


def load_ksp_dataset(path, *, expected_split=None):
    """Load complete KSP attempts using observed resets and the recorded split."""
    path = Path(path)
    meta = json.loads((path / "collection.json").read_text(encoding="utf-8"))
    return _load_ksp_replay(path, meta, expected_split)


def _nonnegative_int(value):
    return type(value) is int and value >= 0


def _valid_id(value):
    return _nonnegative_int(value) or (isinstance(value, str) and bool(value.strip()))


def _finite_number(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _validate_ksp_episode_row(row):
    if not isinstance(row, dict) or not all(_valid_id(row.get(key)) for key in ("episode_id", "attempt_id")):
        raise ValueError("invalid KSP physical episode or attempt ID")
    if not _nonnegative_int(row.get("steps")):
        raise ValueError("invalid KSP physical step count")
    if not isinstance(row.get("reset_mode"), str) or not row["reset_mode"].strip():
        raise ValueError("invalid KSP reset_mode")
    if not _finite_number(row.get("reset_ut_s")):
        raise ValueError("invalid KSP reset_ut_s")
    if "landing_error_m" not in row or (row["landing_error_m"] is not None and
            (not _finite_number(row["landing_error_m"]) or row["landing_error_m"] < 0)):
        raise ValueError("invalid KSP landing_error_m")
    main, rcs, total = (row.get(key) for key in ("main_fuel_used_kg", "rcs_fuel_used_kg", "total_fuel_used_kg"))
    if not all(_finite_number(value) and value >= 0 for value in (main, rcs, total)):
        raise ValueError("KSP fuel use must contain three finite nonnegative masses")
    if not math.isclose(float(main) + float(rcs), total, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("KSP total fuel use disagrees with main and RCS masses")


def _validate_ksp_failure(row):
    if not isinstance(row, dict) or not _valid_id(row.get("attempt_id")):
        raise ValueError("invalid KSP infrastructure attempt ID")
    if row.get("error_type") not in ("connection_loss", "reset_failure", "tick_timeout", "vessel_error"):
        raise ValueError("unknown KSP infrastructure error_type")
    if "message" not in row or (row["message"] is not None and not isinstance(row["message"], str)):
        raise ValueError("invalid KSP infrastructure message")
    if "last_valid_ut_s" not in row or (row["last_valid_ut_s"] is not None and not _finite_number(row["last_valid_ut_s"])):
        raise ValueError("invalid KSP infrastructure last_valid_ut_s")
    if not _nonnegative_int(row.get("tick_sample_count")):
        raise ValueError("invalid KSP infrastructure tick_sample_count")


def _load_ksp_replay(path, meta, expected_split):
    if (not isinstance(meta, dict) or meta.get("source") != "ksp" or type(meta.get("schema_version")) is not int
            or meta["schema_version"] != 1 or meta.get("split") not in ("adaptation", "validation", "test")
            or (expected_split is not None and meta["split"] != expected_split)):
        raise ValueError("invalid KSP collection schema or split")
    for field in ("craft", "save_name", "reward_version"):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ValueError(f"invalid KSP collection {field}")
    for field in ("episodes", "env_steps", "infrastructure_error_count"):
        if not _nonnegative_int(meta.get(field)):
            raise ValueError(f"invalid KSP collection {field}")
    status_counts = meta.get("status_counts")
    if not isinstance(status_counts, dict) or any(
            status not in TERMINAL or not _nonnegative_int(value) for status, value in status_counts.items()):
        raise ValueError("invalid KSP physical status counts")
    archive = path / "replay.npz"
    if meta.get("replay_file") != archive.name or file_hash(archive) != meta.get("replay_sha256"):
        raise ValueError("KSP replay filename or checksum mismatch")
    with np.load(archive, allow_pickle=False) as data:
        for key, dtype in (("lengths", np.int64), ("obs", np.float32), ("action", np.float32),
                           ("dt", np.float32), ("reward", np.float32), ("terminated", bool),
                           ("truncated", bool)):
            if key not in data or data[key].dtype != dtype:
                raise ValueError(f"invalid KSP replay type for {key}")
        for key in ("contact", "episode_has_contact"):
            if key in data and data[key].dtype != bool:
                raise ValueError(f"invalid KSP replay type for {key}")
    replay = Replay.load(archive)
    rows = meta.get("episode_provenance")
    if (not isinstance(rows, list) or len(rows) != len(replay)
            or meta.get("episodes") != len(rows) or meta.get("env_steps") != replay.transitions):
        raise ValueError("KSP episode or transition count mismatch")
    counts = Counter()
    physical_ids = set()
    episode_ids = set()
    for ep, row in zip(replay.episodes, rows, strict=True):
        _validate_ksp_episode_row(row)
        status = row.get("status")
        truncated = status in ("timeout", "out_of_bounds")
        if (row["steps"] != len(ep) or not isinstance(status, str) or status not in TERMINAL
                or ep.terminated[-1] == truncated or ep.truncated[-1] != truncated or ep.dt is None):
            raise ValueError("KSP provenance disagrees with episode duration or terminal flags")
        if ((ep.action[:, 0] < 0).any() or (ep.action[:, 0] > 1).any() or (np.abs(ep.action[:, 1:]) > 1).any()
                or not np.allclose(np.linalg.norm(ep.obs[:, 6:10], axis=1), 1., atol=1e-4, rtol=0)):
            raise ValueError("invalid physical KSP action or attitude")
        if (type(row.get("in_target")) is not bool or type(row.get("safe_in_target")) is not bool
                or row["safe_in_target"] != (row["in_target"] and status == "safe_landing")):
            raise ValueError("inconsistent KSP target flags")
        if "observed_initial_obs" in row:
            initial = np.asarray(row["observed_initial_obs"])
            # JSON preserves the observed telemetry in double precision; replay stores float32.
            if (initial.shape != (14,) or initial.dtype.kind not in "fiu"
                    or not np.allclose(initial.astype(ep.obs.dtype), ep.obs[0], atol=1e-5, rtol=0)):
                raise ValueError("KSP observed reset disagrees with replay")
        if row["attempt_id"] in physical_ids or row["episode_id"] in episode_ids:
            raise ValueError("duplicate KSP physical attempt or episode")
        physical_ids.add(row["attempt_id"])
        episode_ids.add(row["episode_id"])
        counts[status] += 1
    if counts != Counter(status_counts):
        raise ValueError("KSP status counts disagree with provenance")
    with (path / "infrastructure_failures.jsonl").open(encoding="utf-8") as stream:
        failures = [json.loads(line) for line in stream]
    for row in failures:
        _validate_ksp_failure(row)
    failed_ids = {r["attempt_id"] for r in failures}
    if (meta["infrastructure_error_count"] != len(failures) or len(failed_ids) != len(failures)
            or physical_ids & failed_ids):
        raise ValueError("inconsistent KSP infrastructure failure log")
    return replay, meta
