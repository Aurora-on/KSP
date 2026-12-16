"""Artificial, unscored short sequences for testing the identification reader."""
import json

import numpy as np
import pytest
import torch

from mun_agent.dataset import file_hash
from mun_agent.identification import append_identification, load_identification
from mun_agent.interface import deterministic_spec
from mun_lander import SimConfig


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def clips(tmp_path):
    spec = deterministic_spec(SimConfig.load_default())
    p = tmp_path / "first"
    p.mkdir()
    u = [[.125, .25, 0., 0.], [.125, -.25, 0., 0.]]
    x = [0., 0., 70., 0., 0., -3., 1., 0., 0., 0., 0., 0., 0., 1600.]
    trial = {"id": 0, "split": "measurement", "axis": "X", "actions": u}
    hold = {"id": 1, "split": "check", "axis": "combined"}
    write(tmp_path / "protocol.json", {"control_s": .1, "dt_s": .02, "sessions": [trial, hold]})
    write(p / "trial.json", trial)
    write(p / "initial.json", {"ut": 0., "obs": x})
    base = {"body": "Mun", "paused": True, "parts": 46, "mass": 4858.5, "gravity": 1., "thrust": [1.]}
    for f in ("before", "restored"):
        write(p / f"{f}.json", base)
    write(p / "result.json", {"status": "measured", "observations": 2,
                               "timing": {"discontinuities": [], "ticks_verified": 10}})
    transitions, trace = [], []
    for j, a in enumerate(u):
        transitions.append({"start": j * .1, "end": (j + 1) * .1, "applied": a, "contact": False, "obs": x})
        ticks = [{"ok": True, "kind": "boundary" if k == 0 else "full", "ut_s": j * .1 + k * .02,
                  "delta_s": .02 if k else 0.} for k in range(6)]
        trace.append(dict(step=j + 1, start_ut_s=j * .1, writes_action=True, ticks=ticks))
    write(p / "transitions.json", transitions)
    write(p / "trace.json", trace)
    audit = {"protocol": file_hash(tmp_path / "protocol.json"), "training_steps": 2, "rows": [
        {"id": 0, "role": "identify", "path": "archive/first", "hashes": {f.name: file_hash(f) for f in p.iterdir()}},
        {"id": 1, "role": "diagnostic", "path": "never-open"},
    ]}
    write(tmp_path / "audit.json", audit)
    return tmp_path, spec


def test_clip_reader_excludes_diagnostic_and_preserves_boundaries(clips):
    data, meta = load_identification(*clips)
    assert data.lengths == (2,) and len(meta["measurements"]) == 1
    both = append_identification(data, data)
    assert both.lengths == (2, 2)
    assert both.remaining.tolist() == [2, 1, 2, 1]
    assert torch.equal(both.history[2], both.history[0])
    assert torch.equal(both.history[3, 0], both.actions[2])
    assert both.history[2].numpy()[:, 0].tolist() == [-1., -1.]
    assert np.array_equal(both.actions[:, 1], [.25, -.25, .25, -.25])


@pytest.mark.parametrize("defect", ["digest", "contact", "interval", "tick", "diagnostic", "role", "repeat",
                                    "motion", "command", "mixed", "restore", "partial"])
def test_clip_reader_refuses_corruption(clips, defect):
    root, spec = clips
    folder = root / "first"
    audit = json.loads((root / "audit.json").read_text())
    row = audit["rows"][0]
    def change(name, index, key, value):
        path = folder / f"{name}.json"
        z = json.loads(path.read_text())
        dest = z if index is None else z[index]
        dest[key] = value
        write(path, z)
        row["hashes"][path.name] = file_hash(path)

    if defect == "digest":
        row["hashes"]["trace.json"] = "incorrect"
    if defect == "contact":
        change("transitions", 0, "contact", True)
    if defect == "interval":
        change("transitions", 0, "end", .08)
    if defect == "tick":
        change("trace", 1, "ticks", [])
    if defect == "diagnostic":
        audit["rows"][1]["role"] = "identify"
    if defect == "role":
        row["role"] = "diagnostic"
    if defect == "repeat":
        audit["rows"].append(row.copy())
    if defect == "motion":
        change("initial", None, "obs", [0.] * 14)
    if defect == "command":
        change("transitions", 0, "applied", [.125, .27, 0., 0.])
    if defect == "mixed":
        proto = root / "protocol.json"
        data = json.loads(proto.read_text())
        data["sessions"][0]["axis"] = "Z"
        write(proto, data)
        audit["protocol"] = file_hash(proto)
        change("trial", None, "axis", "Z")
    if defect == "restore":
        change("restored", None, "paused", False)
    if defect == "partial":
        change("result", None, "status", "infrastructure")
    write(root / "audit.json", audit)
    with pytest.raises(ValueError):
        load_identification(root, spec)
