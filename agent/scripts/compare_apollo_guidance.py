"""Compare cloning and final-round training with and without the frozen Apollo guidance gains."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import torch
from mun_agent.nominal import evaluate_nominal, load_manifest
from mun_agent.nominal_report import save_json
from mun_agent.policy import load_policy
from mun_lander import SimConfig

from select_apollo_guidance import calibrate, checked_source_digest

POSITION_GAIN = 1.6
VELOCITY_GAIN = 1.2


def compare(runs, test, out):
    vehicle = SimConfig.load_default()
    starts = load_manifest(test, "test", config=vehicle)
    shared = None
    seeds = set()
    sources = []
    for run in runs:
        record = json.loads((run / "config.json").read_text())
        seed = record["seed"]
        if seed in seeds:
            raise ValueError("supply one training run per seed")
        seeds.add(seed)
        cohort = {key: record[key] for key in ("config", "pretrained_sha256", "prefill_replay_sha256",
                                               "prefill_manifest_sha256", "validation_sha256")}
        cohort["prefill_touchdown_history_sha256"] = record.get("prefill_touchdown_history_sha256")
        if cohort["config"]["task"] != "nominal" or (shared is not None and cohort != shared):
            raise ValueError("expected runs from one nominal training recipe, world model and dataset")
        shared = cohort
        provenance = dict(cohort, seed=seed, device=record["device"])
        rounds = record["config"]["iterations"]
        for phase, iteration, filename in (("clone", 0, "bc-only.pt"),
                                            ("online", rounds, f"online-{rounds:06}.pt")):
            source = run / "checkpoints" / filename
            digest = checked_source_digest(source, iteration, provenance)
            sources.append(dict(seed=seed, phase=phase, iteration=iteration,
                                checkpoint=str(source.resolve()), sha256=digest))

    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "design.json", dict(starts_sha256=starts["sha256"], sources=sources,
              position_gain=POSITION_GAIN, velocity_gain=VELOCITY_GAIN))
    torch.set_num_threads(1)
    summary = []
    for source in sources:
        contents = Path(source["checkpoint"]).read_bytes()
        if hashlib.sha256(contents).hexdigest() != source["sha256"]:
            raise ValueError(f"checkpoint changed after verification at {source['checkpoint']}")
        for guided in (False, True):
            policy = load_policy(BytesIO(contents), expected_config=vehicle)
            if guided:
                calibrate(policy.actor, POSITION_GAIN, VELOCITY_GAIN, 1.0)
            result = evaluate_nominal(policy, starts, config=vehicle)
            seed, phase = source["seed"], source["phase"]
            row = dict(seed=seed, phase=phase, gain=guided,
                       safe=sum(ep["is_success"] for ep in result["episodes"]),
                       target=sum(ep["safe_in_target"] for ep in result["episodes"]),
                       error=result["mean_landing_error_m"], fuel=result["mean_total_fuel_used_kg"],
                       returned=result["mean_return"])
            result.update(source_sha256=source["sha256"], iteration=source["iteration"], **row)
            save_json(out / f"{seed}-{phase}-{'guided' if guided else 'original'}.json", result)
            summary.append(row)
    save_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path,
                        help="completed Apollo policy training directory (repeat for each seed)")
    parser.add_argument("--test", type=Path, required=True, help="fixed nominal test manifest")
    parser.add_argument("--out", type=Path, required=True, help="new directory for paired results")
    args = parser.parse_args()
    compare(args.run, args.test, args.out)
