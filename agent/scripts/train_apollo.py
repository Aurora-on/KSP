"""Train and export one Apollo simulator policy. Run --smoke for the small CPU workflow."""
import argparse
import json
from pathlib import Path

import torch
from mun_lander import SimConfig
from mun_agent.cli import main as mun_agent
from mun_agent.dataset import file_hash
from mun_agent.nominal import prepare_manifest
from mun_agent.policy import load_policy, policy_checkpoint

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "agent" / "configs"
APOLLO = ROOT / "simulator" / "configs" / "apollo.json"
APOLLO_POLICY = RECIPES / "s3_apollo_2_per_m.json"


def write_json(path, record):
    with path.open("x", encoding="utf-8") as output:
        json.dump(record, output, allow_nan=False, indent=2)
        output.write("\n")


def train(out, device, seed, smoke, policy_config=APOLLO_POLICY):
    out.mkdir(parents=True, exist_ok=False)
    vehicle = SimConfig.from_json(APOLLO)
    world_model = json.loads((RECIPES / "s1-contact.json").read_text())
    policy = json.loads(policy_config.read_text())
    if smoke:
        world_model.update(updates=16, batch_size=32, width=32, checkpoint_every=8, cpu_threads=1)
        policy.update(iterations=1, cpu_threads=1, collect_episodes=1, fifo_episodes=2,
                      bc_updates=256, bc_batch=64, actor_width=64, critic_width=64,
                      wm_updates=2, wm_batch=16, actor_updates=2, imagined_batch=16,
                      horizon=8, critic_epochs=1, validate_every=1)
    write_json(out / "s1.json", world_model)
    write_json(out / "s3.json", policy)

    # Seeds follow the original S1/S3 roles; development and policy validation are separate.
    for folder, recipe, collect_seed, count in (
        ("train", "base.json", 170, 6 if smoke else 200),
        ("dev", "base.json", 180, 3 if smoke else 50),
        ("prefill", "s3_prefill.json", 240, 8 if smoke else 400),
    ):
        mun_agent(["collect", "--config", str(RECIPES / recipe), "--sim-config", str(APOLLO),
                   "--episodes", str(count), "--seed", str(collect_seed), "--device", "cpu",
                   "--out", str(out / folder)])

    mun_agent(["fit-deterministic", "--sim-config", str(APOLLO), "--config", str(out / "s1.json"),
               "--data", str(out / "train"), "--dev-data", str(out / "dev"), "--out", str(out / "wm"),
               "--seed", str(seed), "--device", device])
    validation = out / "validation.json"
    prepare_manifest(validation, "validation", episodes=2 if smoke else 100, config=vehicle)
    mun_agent(["train-policy", "--sim-config", str(APOLLO), "--config", str(out / "s3.json"), "--world-model", str(out / "wm" / "best.pt"),
               "--data", str(out / "prefill"), "--validation", str(validation), "--out", str(out / "online"),
               "--seed", str(seed), "--device", device])

    selected = out / "online" / "checkpoints" / "best.pt"
    trained = load_policy(selected, expected_config=vehicle)
    exported = out / "policy.pt"
    torch.save(policy_checkpoint(trained.actor, trained.spec), exported)
    mun_agent(["evaluate-policy", "--checkpoint", str(exported), "--validation", str(validation),
               "--device", "cpu", "--out", str(out / "simulator-evaluation.json")])
    result = json.loads((out / "simulator-evaluation.json").read_text())
    selected_training = torch.load(selected, map_location="cpu", weights_only=True)["progress"]
    policy_hash = file_hash(exported)
    if (selected_training["iteration"] < 1 or not selected_training["actor_updates"]
            or not selected_training["model_updates"] or result["checkpoint_sha256"] != policy_hash):
        raise RuntimeError("The export must match an evaluated checkpoint with online model and actor updates")
    wm_summary = json.loads((out / "wm" / "summary.json").read_text())
    online_summary = json.loads((out / "online" / "summary.json").read_text())
    receipt = dict(mode="smoke" if smoke else "training", source="simulator", seed=seed,
                   simulator_config_sha256=file_hash(APOLLO), validation_manifest_sha256=result["starts_sha256"],
                   world_model_sha256=file_hash(out / "wm" / "best.pt"),
                   selected_checkpoint_sha256=file_hash(selected), policy_sha256=policy_hash,
                   wm_updates=wm_summary["updates"], planned_wm_updates=world_model["updates"],
                   clone_updates=online_summary["bc_training"]["updates"],
                   online_iterations=online_summary["iteration"], planned_iterations=policy["iterations"],
                   selected_iteration=selected_training["iteration"],
                   completed_fixed_iterations=online_summary["completed_fixed_iterations"],
                   online_actor_updates=online_summary["actor_updates"],
                   online_model_updates=online_summary["model_updates"],
                   validation_episodes=result["n_episodes"], status_counts=result["status_counts"])
    write_json(out / "export.json", receipt)
    print(f"Exported {exported} ({policy_hash})")
    if not online_summary["completed_fixed_iterations"]:
        print(f"Training stopped at round {online_summary['iteration']} of {policy['iterations']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for datasets, checkpoints and logs")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--policy-config", type=Path, default=APOLLO_POLICY,
                        help="S3 training recipe (default: Apollo, 2 points per metre at first touchdown)")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="cpu")
    parser.add_argument("--smoke", action="store_true", help="use a small data and update budget for a wiring check")
    args = parser.parse_args()
    train(args.out.resolve(), args.device, args.seed, args.smoke, args.policy_config)
