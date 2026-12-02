"""The fixed-gain comparison must grant cloning and online training the same four-way test."""
import importlib
import json
from pathlib import Path

import pytest
import torch
from mun_agent.dataset import file_hash
from mun_agent.imagination import Actor
from mun_agent.interface import deterministic_spec
from mun_agent.nominal import evaluate_nominal, prepare_manifest
from mun_agent.policy import load_policy, policy_checkpoint
from mun_lander import SimConfig


def test_compare_paired_checkpoints_and_gains(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    comparison = importlib.import_module("compare_apollo_guidance")
    cfg = SimConfig.load_default()
    test = tmp_path / "test.json"
    starts = prepare_manifest(test, "test", seed=2059, episodes=1, config=cfg)
    run = tmp_path / "seed-31"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    provenance = dict(seed=31, config=dict(task="nominal", iterations=24), device="cpu",
                      pretrained_sha256="model", prefill_replay_sha256="replay",
                      prefill_manifest_sha256="prefill", validation_sha256="validation")
    (run / "config.json").write_text(json.dumps(provenance))
    files = {"clone": checkpoints / "bc-only.pt", "online": checkpoints / "online-000024.pt"}
    with torch.random.fork_rng():
        for i, (phase, path) in enumerate(files.items()):
            torch.manual_seed(400 + i)
            actor = Actor(width=16, vertical_only=False, yaw_invariant=True)
            saved = policy_checkpoint(actor, deterministic_spec(cfg))
            saved.update(provenance=provenance, progress=dict(iteration=0 if phase == "clone" else 24))
            torch.save(saved, path)

    output = tmp_path / "results"
    comparison.compare([run], test, output)
    design = json.loads((output / "design.json").read_text())
    assert design["starts_sha256"] == starts["sha256"]
    assert len(design["sources"]) == 2
    rows = json.loads((output / "summary.json").read_text())
    assert {(r["phase"], r["gain"]) for r in rows} == {
        ("clone", False), ("clone", True), ("online", False), ("online", True)}
    for row in rows:
        phase, guided = row["phase"], row["gain"]
        detail = json.loads((output / f"{row['seed']}-{phase}-{'guided' if guided else 'original'}.json").read_text())
        assert detail["starts_sha256"] == starts["sha256"] and detail["source_sha256"] == file_hash(files[phase])
        policy = load_policy(files[phase], expected_config=cfg)
        if guided:
            comparison.calibrate(policy.actor, 1.6, 1.2, 1.0)
        reference = evaluate_nominal(policy, starts, config=cfg)
        actual, expected = detail["episodes"][0], reference["episodes"][0]
        expected.pop("wall_time_seconds")
        actual.pop("wall_time_seconds")
        assert actual == expected
        assert row["fuel"] == reference["mean_total_fuel_used_kg"]
        assert row["returned"] == reference["mean_return"]
    with pytest.raises(ValueError, match="per seed"):
        comparison.compare([run, run], test, tmp_path / "duplicates")
    assert not (tmp_path / "duplicates").exists()
