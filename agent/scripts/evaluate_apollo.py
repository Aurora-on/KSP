"""Evaluate the shared Apollo world model or the validation-selected S3 policies.

Use --stage world-model after fitting. Use --stage policies after mun-agent report
has frozen the three-run selection. Every evaluation uses simulator transitions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mun_lander import SimConfig
from mun_lander.evaluation import evaluate
from mun_lander.state import LanderState
from mun_agent.dataset import file_hash, load_dataset
from mun_agent.deterministic import load_deterministic
from mun_agent.deterministic_report import deterministic_report
from mun_agent.interface import dataset_config
from mun_agent.nominal import load_manifest
from mun_agent.nominal_report import read_candidate, save_json, select_candidate
from mun_agent.policy import load_policy, policy_checkpoint
from mun_agent.task_reward import reward_parity


def heldout(root, output, vehicle):
    checkpoint = root / "wm" / "best.pt"
    model, spec = load_deterministic(checkpoint, "cpu", expected_config=vehicle)
    replay, data = load_dataset(root / "holdout")
    dataset_config(data, vehicle)
    used = set(spec["train_reset_seeds"]) | set(spec["dev_reset_seeds"])
    if used.intersection(data["reset_seeds"]) or len(replay.episodes) < 50:
        raise ValueError("expected at least 50 episodes disjoint from fitting and model selection")
    result = deterministic_report(model, replay, spec["interface_spec"],
                                  provenance=data["episode_provenance"], train_mean=spec["train_mean"])
    result.update(scope="Apollo simulator heldout diagnostics", checkpoint_sha256=file_hash(checkpoint),
                  selected_update=spec["updates"], replay_sha256=data["replay_sha256"],
                  dataset_manifest_sha256=data["train_manifest_sha256"], code=spec["code"],
                  train_manifest_sha256=spec["train_manifest_sha256"], dev_manifest_sha256=spec["dev_manifest_sha256"],
                  status_counts=data["status_counts"], reward_parity=reward_parity(replay, data, spec["interface_spec"]))
    save_json(output / "heldout.json", result)


def test_metrics(result):
    episodes = result["episodes"]
    touched = [ep["touchdown"] for ep in episodes if ep["touchdown"]]
    return dict(
        status_counts=result["status_counts"], safe_rate=result["safe_landing_rate"],
        in_target_rate=result["precision_rate"], safe_in_target_rate=result["safe_in_target_rate"],
        safe_landing_error_m=result["mean_landing_error_safe"],
        safe_total_propellant_kg=result["mean_total_fuel_used_safe"],
        first_touch_speed_m_s=float(np.mean([event["speed"] for event in touched])) if touched else None,
        mean_raw_return=float(np.mean([ep["return"] for ep in episodes])),
    )


def paired_delay(nominal, delayed):
    pairs = list(zip(nominal["episodes"], delayed["episodes"], strict=True))
    if any(a["start_id"] != b["start_id"] for a, b in pairs):
        raise ValueError("paired test starts differ")
    return dict(
        safe_to_failed=sum(a["is_success"] and not b["is_success"] for a, b in pairs),
        failed_to_safe=sum(b["is_success"] and not a["is_success"] for a, b in pairs),
        mean_raw_return_delta=float(np.mean([b["return"] - a["return"] for a, b in pairs])),
    )


def policies(root, output, vehicle):
    validation = load_manifest(root / "validation.json", "validation", config=vehicle)
    candidates = [read_candidate(root / f"seed-{seed}", validation["sha256"]) for seed in (31, 32, 33)]
    winner, order = select_candidate(candidates)
    selection = json.loads((root / "report" / "selection.json").read_text())
    if (selection["seed"] != winner["seed"] or selection["selection_order"] != order or
            any(c["completed_iterations"] != 24 for c in candidates)):
        raise ValueError("expected a frozen selection from three completed 24-round runs")
    test = load_manifest(root / "test.json", "test", config=vehicle)
    if test["sha256"] != selection["test_sha256"] or len(test["starts"]) != 100:
        raise ValueError("test bank differs from frozen 100-start evaluation")
    summary = dict(scope="Apollo simulator", validation_sha256=validation["sha256"],
                   test_sha256=test["sha256"], count=len(test["starts"]), selected_seed=winner["seed"],
                   selected_round=winner["best"]["iteration"], control_dt_s=vehicle.control_dt,
                   delay_s=vehicle.physics_dt, initial_previous_throttle=0, seeds={})
    for candidate in candidates:
        seed = candidate["seed"]
        by_method = {}
        for method, filename in (("bc_only", "bc-only.pt"), ("online", "best.pt")):
            checkpoint = Path(candidate["run"]) / "checkpoints" / filename
            policy = load_policy(checkpoint, expected_config=vehicle)
            trained_hash = file_hash(checkpoint)
            if seed == winner["seed"]:
                if selection["checkpoint_sha256"][method] != trained_hash:
                    raise ValueError("chosen checkpoint changed after selection")
                nominal = json.loads((root / "report" / f"test-{method}.json").read_text())
                if nominal["checkpoint_sha256"] != trained_hash or nominal["starts_sha256"] != test["sha256"]:
                    raise ValueError("cached nominal evaluation differs from the frozen policy or test bank")
            else:
                nominal = evaluate(vehicle, test, policy)
            delayed = evaluate(vehicle, test, policy, one_tick_throttle_delay=True)
            for label, report in (("nominal", nominal), ("delay", delayed)):
                report["checkpoint_sha256"] = trained_hash
                save_json(output / f"seed-{seed}-{method}-{label}.json", report)
            by_method[method] = dict(checkpoint_sha256=trained_hash, nominal=test_metrics(nominal),
                                     delay=test_metrics(delayed), paired=paired_delay(nominal, delayed))
            if seed == winner["seed"]:
                export = output / ("policy.pt" if method == "online" else "bc-only.pt")
                torch.save(policy_checkpoint(policy.actor, policy.spec), export)
                loaded = load_policy(export, expected_config=vehicle)
                for start in validation["starts"]:
                    observation = LanderState.from_dict(start["initial_state"]).observation()
                    loaded.reset()
                    policy.reset()
                    np.testing.assert_array_equal(loaded(observation), policy(observation))
                digest_key = "exported_policy_sha256" if method == "online" else "exported_bc_sha256"
                summary[digest_key] = file_hash(export)
        summary["seeds"][str(seed)] = dict(selected_round=candidate["best"]["iteration"], methods=by_method)
    save_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="shared Apollo training directory")
    parser.add_argument("--stage", choices=("world-model", "policies"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    vehicle = SimConfig.load_default()
    if args.stage == "world-model":
        heldout(args.root, args.out, vehicle)
    else:
        policies(args.root, args.out, vehicle)


if __name__ == "__main__":
    main()
