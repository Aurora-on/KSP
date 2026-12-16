"""Read short, unscored Apollo system-identification clips for dynamics fitting.

These segments have no recorded landing outcome. They must never be passed to
the normal scored replay loader or included in a success-rate denominator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .actuator_fit import AirborneSequences
from .dataset import file_hash

_FILES = {"before.json", "initial.json", "restored.json", "result.json", "trace.json",
          "transitions.json", "trial.json"}


@dataclass(frozen=True)
class IdentificationClip:
    obs: np.ndarray
    action: np.ndarray
    dt: np.ndarray
    contact: np.ndarray


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _near(a, b):
    return math.isclose(a, b, abs_tol=1.e-8, rel_tol=0.)


def _verify_trace(trace, records, tick_s):
    """Identification clips stay airborne and have one command per five ticks."""
    _require(len(trace) == len(records) > 0, "incomplete clip timing")
    for index, (batch, row) in enumerate(zip(trace, records, strict=True), 1):
        _require(batch["step"] == index and batch["writes_action"]
                 and _near(batch["start_ut_s"], row["start"]), "clip step sequence mismatch")
        ticks = batch["ticks"]
        _require(len(ticks) == 6 and ticks[0]["kind"] == "boundary", "missing physics ticks")
        for j, t in enumerate(ticks):
            _require(t["ok"] and (not j or t["kind"] in ("ut_only", "full"))
                     and _near(t["ut_s"], row["start"] + j * tick_s)
                     and _near(t["delta_s"], tick_s if j else 0.), "clip timing discontinuity")
        _require(_near(ticks[-1]["ut_s"], row["end"]), "clip timing endpoint changed")


def read_clip(directory, session, tick_s, dt):
    """Reject held-out clips, partial measurements or altered commands."""
    _require(session["split"] == "measurement" and session["axis"] in ("X", "Y", "Z"),
             "only single-axis training measurements may be fitted")
    _require(_read(directory / "trial.json") == session, "unexpected identification trial")
    result = _read(directory / "result.json")
    records = _read(directory / "transitions.json")
    initial = _read(directory / "initial.json")
    n = len(records)
    _require(result["status"] == "measured" and n == result["observations"] == len(session["actions"])
             and not result["timing"]["discontinuities"]
             and result["timing"]["ticks_verified"] == 5 * n, "incomplete identification clip")
    _verify_trace(_read(directory / "trace.json"), records, tick_s)
    for filename in ("before.json", "restored.json"):
        base = _read(directory / filename)
        _require(base["paused"] and base["body"] == "Mun" and base["parts"] == 46
                 and abs(base["mass"] - 4858.5) <= 1. and base["gravity"] == 1. and base["thrust"] == [1.],
                 "invalid identification base state")
    prior = initial["ut"]
    for command, row in zip(session["actions"], records, strict=True):
        _require(row["applied"] == command and not row["contact"], "altered command or contact in clip")
        _require(_near(prior, row["start"]) and _near(row["end"] - prior, dt), "irregular clip interval")
        prior = row["end"]
    obs = np.asarray([initial["obs"]] + [r["obs"] for r in records], dtype=np.float32)
    actions = np.asarray([r["applied"] for r in records], dtype=np.float32)
    _require(obs.shape == (n + 1, 14) and np.isfinite(obs).all() and (obs[:, 2] > 0.).all(),
             "invalid airborne observations")
    _require(actions.shape == (n, 4) and np.isfinite(actions).all() and (np.abs(actions) <= 1.).all()
             and (actions[:, 0] >= 0.).all(), "invalid applied commands")
    axis = 1 + "XYZ".index(session["axis"])
    _require(not np.any(np.delete(actions, [0, axis], axis=1)), "coupled commands in single-axis data")
    return IdentificationClip(obs, actions, np.full(n, dt, dtype=np.float64), np.zeros(n + 1, dtype=bool))


def load_identification(root: Path, spec):
    """Respect the sealed role of each segment, in the original protocol order."""
    plan = _read(root / "protocol.json")
    audit = _read(root / "audit.json")
    digest = file_hash(root / "protocol.json")
    _require(audit["protocol"] == digest and plan["control_s"] == spec["control_dt"] == .1
             and plan["dt_s"] == .02, "identification protocol mismatch")
    sessions = plan["sessions"]
    rows = {r["id"]: r for r in audit["rows"]}
    _require(len(rows) == len(audit["rows"]) == len(sessions)
             and set(rows) == set(range(len(sessions))), "missing or duplicate clip")
    data, sources = [], []
    visited = set()
    for j, session in enumerate(sessions):
        _require(session["id"] == j, "unexpected session ID")
        entry = rows[j]
        if session["split"] == "check":
            _require(entry["role"] == "diagnostic", "diagnostic clip mislabeled")
            continue
        _require(entry["role"] == "identify", "clip not authorized for fitting")
        # Use the archived basename only, so the folder can be moved as a unit.
        folder = (root / Path(entry["path"]).name).resolve()
        _require(folder.parent == root.resolve() and folder not in visited, "unexpected or repeated clip directory")
        visited.add(folder)
        _require(set(entry["hashes"]) == _FILES, "incomplete clip digests")
        for filename, value in entry["hashes"].items():
            _require(file_hash(folder / filename) == value, "identification clip digest mismatch")
        clip = read_clip(folder, session, plan["dt_s"], plan["control_s"])
        data.append(clip)
        sources.append({"id": j, "path": str(folder), "steps": len(clip.action), "hashes": entry["hashes"]})
    _require(data and sum(len(c.action) for c in data) == audit["training_steps"], "incorrect clip count")
    return AirborneSequences.from_episodes(data, spec), {
        "protocol": digest, "audit_sha256": file_hash(root / "audit.json"), "measurements": sources,
    }


def append_identification(data, clips):
    """Concatenate precomputed segments without extending any history across a boundary."""
    rows = [torch.cat((getattr(data, key), getattr(clips, key)), dim=0)
            for key in ("current", "actions", "history", "following", "remaining")]
    return AirborneSequences(*rows, data.lengths + clips.lengths)
