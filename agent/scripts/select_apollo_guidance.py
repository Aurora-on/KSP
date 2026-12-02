"""Calibrate horizontal guidance on Apollo online checkpoints and select on validation starts."""
import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from shutil import copyfile

import torch
from mun_lander import SimConfig
from mun_agent.dataset import file_hash
from mun_agent.nominal import SELECTION_ORDER, evaluate_nominal, load_manifest, validation_rank
from mun_agent.nominal_report import read_candidate, save_json
from mun_agent.policy import load_policy, policy_checkpoint

VEHICLE = Path(__file__).resolve().parents[2] / "simulator/configs/apollo.json"


def calibrate(actor, position_gain, velocity_gain, fraction):
    """Scale xy position and xy velocity in the first affine layer of a full-action policy."""
    if actor.vertical_only:
        raise ValueError("expected a full-action policy")
    if not all(math.isfinite(g) and g > 0 for g in (position_gain, velocity_gain)):
        raise ValueError("guidance gains must be positive and finite")
    if not 0 <= fraction <= 1:
        raise ValueError("the fraction of completed training must lie in [0, 1]")
    with torch.no_grad():
        first = actor.network[0]
        first.weight[:, :2].mul_(1 + fraction * (position_gain - 1))
        first.weight[:, 3:5].mul_(1 + fraction * (velocity_gain - 1))


def checked_source_digest(source, iteration, expected):
    contents = source.read_bytes()
    saved = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    provenance = saved["provenance"]
    if saved["progress"]["iteration"] != iteration or any(
            provenance.get(key) != value for key, value in expected.items()):
        raise ValueError(f"checkpoint differs from recorded training provenance at {source}")
    return hashlib.sha256(contents).hexdigest()


def evaluate_checkpoint(task):
    source, source_digest, seed, iteration, rounds, gains, manifest, directory = task
    torch.set_num_threads(1)
    vehicle = SimConfig.from_json(VEHICLE)
    contents = source.read_bytes()
    if hashlib.sha256(contents).hexdigest() != source_digest:
        raise ValueError(f"checkpoint changed after verification at {source}")
    policy = load_policy(BytesIO(contents), expected_config=vehicle)
    fraction = iteration / rounds
    calibrate(policy.actor, *gains, fraction)
    destination = directory / source.name
    torch.save(policy_checkpoint(policy.actor, policy.spec), destination)
    result = evaluate_nominal(load_policy(destination, expected_config=vehicle), manifest, config=vehicle)
    result.update(seed=seed, iteration=iteration, source_sha256=source_digest,
                  policy_sha256=file_hash(destination), calibration_fraction=fraction)
    save_json(destination.with_suffix(".json"), result)
    fields = (*SELECTION_ORDER, "mean_landing_error_m", "mean_total_fuel_used_kg",
              "mean_flight_time_s", "mean_touchdown_speed_m_s", "starts_sha256", "policy_sha256")
    return dict(seed=seed, file=str(destination.relative_to(directory.parent)),
                **{key: result[key] for key in fields})


def select(runs, validation, output, position_gain, velocity_gain, jobs):
    manifest = load_manifest(validation, "validation", config=SimConfig.from_json(VEHICLE))
    candidates = [read_candidate(run, manifest["sha256"]) for run in runs]
    seeds = [c["seed"] for c in candidates]
    if len(set(seeds)) != len(seeds):
        raise ValueError("supply one training run per seed")
    recipe = candidates[0]["training_config"]
    budget = recipe["iterations"]
    if any(c["training_config"] != recipe or c["completed_iterations"] != budget
           or c["world_model_sha256"] != candidates[0]["world_model_sha256"]
           or c["prefill_replay_sha256"] != candidates[0]["prefill_replay_sha256"] for c in candidates):
        raise ValueError("expected completed runs from one training recipe, world model and prefill")
    # Nominal training validates immediately after the first online round, at
    # each scheduled interval, and at the final round even off the interval.
    scheduled = sorted({1, budget, *range(recipe["validate_every"], budget + 1, recipe["validate_every"])})
    tasks = []
    for run, candidate in zip(runs, candidates, strict=True):
        directory = output / f"seed-{candidate['seed']}"
        rows = [json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines() if line]
        if sorted(row["iteration"] for row in rows if row.get("phase") == "online") != scheduled:
            raise ValueError(f"online validation rounds do not match the training schedule in {run}")
        record = json.loads((run / "config.json").read_text())
        expected = {key: record[key] for key in ("config", "seed", "device", "pretrained_sha256",
                    "prefill_replay_sha256", "prefill_manifest_sha256", "validation_sha256")}
        expected["prefill_touchdown_history_sha256"] = record.get("prefill_touchdown_history_sha256")
        for iteration in scheduled:
            source = run / "checkpoints" / f"online-{iteration:06}.pt"
            digest = checked_source_digest(source, iteration, expected)
            tasks.append((source, digest, candidate["seed"], iteration, budget,
                          (position_gain, velocity_gain), manifest, directory))
    output.mkdir(parents=True, exist_ok=False)
    for seed in seeds:
        (output / f"seed-{seed}").mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(evaluate_checkpoint, tasks))
    winner = max(results, key=validation_rank)
    copyfile(output / winner["file"], output / "policy.pt")
    save_json(output / "selection.json", dict(
        position_gain=position_gain, velocity_gain=velocity_gain, schedule="linear_from_one",
        rounds=budget, starts_sha256=manifest["sha256"], selection_order=list(SELECTION_ORDER),
        world_model_sha256=candidates[0]["world_model_sha256"],
        prefill_sha256=candidates[0]["prefill_replay_sha256"], selected=winner, validations=results))
    print(f"Exported seed {winner['seed']}, round {winner['iteration']} to {output / 'policy.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--position-gain", required=True, type=float, help="final horizontal position gain")
    parser.add_argument("--velocity-gain", required=True, type=float, help="final horizontal velocity gain")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    select(args.run, args.validation, args.out, args.position_gain, args.velocity_gain, args.jobs)
