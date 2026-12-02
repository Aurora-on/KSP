"""Run the shipping Apollo training and deployment commands with a fake game transport."""
import json
from pathlib import Path
import subprocess
import sys
import runpy

import pytest
import torch

from mun_agent.dataset import file_hash, load_ksp_dataset

ROOT = Path(__file__).resolve().parents[2]


def test_apollo_reward_change_is_isolated_from_nominal_baseline():
    configs = ROOT / "agent/configs"
    nominal = json.loads((configs / "s3_nominal.json").read_text())
    apollo = json.loads((configs / "s3_apollo.json").read_text())
    assert nominal.get("imagination_touchdown_distance_cost_per_m", 0.0) == 0.0
    assert apollo == dict(nominal, imagination_touchdown_distance_cost_per_m=10.0)
    for filename, coefficient in (("s3_apollo_efficient.json", 1.0), ("s3_apollo_2_per_m.json", 2.0)):
        variant = json.loads((configs / filename).read_text())
        assert variant == dict(apollo, imagination_touchdown_distance_cost_per_m=coefficient)


def test_exported_online_policy_runs_on_apollo_profile(tmp_path):
    run = tmp_path / "training"
    subprocess.run([sys.executable, "agent/scripts/train_apollo.py", "--smoke", "--out", run],
                   cwd=ROOT, check=True)
    checkpoint = run / "policy.pt"
    export = json.loads((run / "export.json").read_text())
    used_recipe = json.loads((run / "online/config.json").read_text())["config"]
    assert used_recipe["imagination_touchdown_distance_cost_per_m"] == 10.0
    online_metrics = json.loads((run / "online/metrics.jsonl").read_text().splitlines()[-1])
    assert online_metrics["imagined_touchdown_distance_cost"] > 0
    assert export["policy_sha256"] == file_hash(checkpoint)
    assert export["simulator_config_sha256"] == file_hash(ROOT / "simulator/configs/apollo.json")
    assert export["wm_updates"] == export["planned_wm_updates"] > 0
    assert export["clone_updates"] > 0
    assert export["online_iterations"] == export["planned_iterations"] == export["selected_iteration"] == 1
    assert export["online_model_updates"] > 0 and export["online_actor_updates"] > 0
    assert sum(export["status_counts"].values()) == export["validation_episodes"] == 2

    calibrated = tmp_path / "guided"
    subprocess.run([sys.executable, "agent/scripts/select_apollo_guidance.py",
                    "--run", run / "online", "--validation", run / "validation.json",
                    "--position-gain", "1.6", "--velocity-gain", "1.2", "--out", calibrated],
                   cwd=ROOT, check=True)
    selection = json.loads((calibrated / "selection.json").read_text())
    assert selection["selected"]["policy_sha256"] == file_hash(calibrated / "policy.pt")
    assert selection["selected"]["iteration"] == 1
    assert selection["starts_sha256"] == export["validation_manifest_sha256"]

    capture = tmp_path / "fake-krpc"
    subprocess.run([sys.executable, "tests/check_ksp_checkpoint.py", "--checkpoint", checkpoint, "--out", capture],
                   cwd=ROOT, check=True)
    replay, metadata = load_ksp_dataset(capture, expected_split="validation")
    assert metadata["checkpoint_sha256"] == export["policy_sha256"]
    assert metadata["backend_source"] == "fake_krpc" and metadata["profile"] == "apollo"
    assert replay.transitions == 2 and metadata["infrastructure_error_count"] == 0


def test_horizontal_guidance_export_uses_only_observed_xy():
    from copy import deepcopy
    from mun_agent.imagination import Actor

    calibrate = runpy.run_path(str(ROOT / "agent/scripts/select_apollo_guidance.py"))["calibrate"]
    torch.manual_seed(2026)
    state = torch.randn(12, 18)
    actor = Actor(width=32, vertical_only=False, yaw_invariant=True)
    original = deepcopy(actor)
    calibrate(actor, 1.8, 1.2, .5)
    scaled = state.clone()
    scaled[:, :2] *= 1.4
    scaled[:, 3:5] *= 1.1
    torch.testing.assert_close(actor(state), original(scaled))
    for gain in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="gains"):
            calibrate(actor, gain, 1, 1)
    with pytest.raises(ValueError, match="fraction"):
        calibrate(actor, 1, 1, 1.1)


@pytest.mark.parametrize("problem,expected_error", [
    ("missing_round", "training schedule"),
    ("duplicate_round", "training schedule"),
    ("foreign_recipe", "training provenance"),
    ("foreign_model", "training provenance"),
    ("foreign_prefill", "training provenance"),
])
def test_guidance_rejects_incomplete_or_mixed_training_inputs(tmp_path, problem, expected_error):
    from mun_agent.nominal import SELECTION_ORDER, prepare_manifest
    from mun_lander import SimConfig

    guidance = runpy.run_path(str(ROOT / "agent/scripts/select_apollo_guidance.py"))
    validation = tmp_path / "validation.json"
    manifest = prepare_manifest(validation, "validation", episodes=2, config=SimConfig.from_json(guidance["VEHICLE"]))
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    recipe = {"task": "nominal", "iterations": 5, "validate_every": 2, "bc_updates": 1,
              "imagination_touchdown_distance_cost_per_m": 1.0}
    provenance = dict(config=recipe, seed=32, device="cpu", validation_sha256=manifest["sha256"],
                      pretrained_sha256="original model", prefill_replay_sha256="original replay",
                      prefill_manifest_sha256="original starts", prefill_touchdown_history_sha256="original contacts")
    (run / "config.json").write_text(json.dumps(dict(provenance, selection_order=SELECTION_ORDER)))
    (run / "summary.json").write_text(json.dumps(dict(iteration=5, best_iteration=5, elapsed_s=1)))
    rounds = [1, 2, 4, 5]
    rows = []
    for iteration in (0, *rounds):
        row = dict(iteration=iteration, phase="online" if iteration else "bc_only", starts_sha256=manifest["sha256"],
                   safe_landing_rate=1, safe_in_target_rate=1, mean_return=iteration)
        if not (iteration == 2 and problem == "missing_round"):
            rows.append(row)
        if iteration == 2 and problem == "duplicate_round":
            rows.append(row)
        if not iteration:
            continue
        source = provenance.copy()
        if iteration == 2:
            if problem == "foreign_recipe":
                source["config"] = dict(recipe, imagination_touchdown_distance_cost_per_m=10.)
            elif problem == "foreign_model":
                source["pretrained_sha256"] = "other model"
            elif problem == "foreign_prefill":
                source["prefill_replay_sha256"] = "other replay"
        torch.save(dict(progress={"iteration": iteration}, provenance=source),
                   run / "checkpoints" / f"online-{iteration:06}.pt")
    (run / "validation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "calibrated"
    with pytest.raises(ValueError, match=expected_error):
        guidance["select"]([run], validation, output, 1.6, 1.2, 1)
    assert not output.exists()
