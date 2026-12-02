"""Run the shipping Apollo training and deployment commands with a fake game transport."""
import json
from pathlib import Path
import subprocess
import sys

import torch

from mun_agent.dataset import file_hash, load_ksp_dataset

ROOT = Path(__file__).resolve().parents[2]


def test_apollo_reward_change_is_isolated_from_nominal_baseline():
    configs = ROOT / "agent/configs"
    nominal = json.loads((configs / "s3_nominal.json").read_text())
    apollo = json.loads((configs / "s3_apollo.json").read_text())
    assert nominal.get("imagination_touchdown_distance_cost_per_m", 0.0) == 0.0
    assert apollo == dict(nominal, imagination_touchdown_distance_cost_per_m=10.0)
    current = json.loads((configs / "s3_apollo_2_per_m.json").read_text())
    assert current == dict(nominal, imagination_touchdown_distance_cost_per_m=2.0)


def test_exported_online_policy_runs_on_apollo_profile(tmp_path):
    run = tmp_path / "training"
    subprocess.run([sys.executable, "agent/scripts/train_apollo.py", "--smoke", "--out", run],
                   cwd=ROOT, check=True)
    checkpoint = run / "policy.pt"
    export = json.loads((run / "export.json").read_text())
    used_recipe = json.loads((run / "online/config.json").read_text())["config"]
    assert used_recipe["imagination_touchdown_distance_cost_per_m"] == 2.0
    online_metrics = json.loads((run / "online/metrics.jsonl").read_text().splitlines()[-1])
    assert online_metrics["imagined_touchdown_distance_cost"] > 0
    assert export["policy_sha256"] == file_hash(checkpoint)
    assert export["simulator_config_sha256"] == file_hash(ROOT / "simulator/configs/apollo.json")
    assert export["wm_updates"] == export["planned_wm_updates"] > 0
    assert export["clone_updates"] > 0
    assert export["online_iterations"] == export["planned_iterations"] == export["selected_iteration"] == 1
    assert export["online_model_updates"] > 0 and export["online_actor_updates"] > 0
    assert sum(export["status_counts"].values()) == export["validation_episodes"] == 2

    selected = torch.load(run / "online/checkpoints/best.pt", map_location="cpu", weights_only=True)
    inference = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert inference["actor"].keys() == selected["actor"].keys()
    assert all(torch.equal(tensor, selected["actor"][name]) for name, tensor in inference["actor"].items())

    capture = tmp_path / "fake-krpc"
    subprocess.run([sys.executable, "tests/check_ksp_checkpoint.py", "--checkpoint", checkpoint, "--out", capture],
                   cwd=ROOT, check=True)
    replay, metadata = load_ksp_dataset(capture, expected_split="validation")
    assert metadata["checkpoint_sha256"] == export["policy_sha256"]
    assert metadata["backend_source"] == "fake_krpc" and metadata["profile"] == "apollo"
    assert replay.transitions == 2 and metadata["infrastructure_error_count"] == 0
