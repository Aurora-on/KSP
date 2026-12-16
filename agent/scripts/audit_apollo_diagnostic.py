"""Offline audit of one nominal Apollo diagnostic attempt.

Inputs are an existing scripts/check_ksp_timing.py output directory and the
original exported actor. An infrastructure interruption is reported separately.
This program does not import a game client or open a network connection.
"""

from __future__ import annotations

import argparse
import json
import math
import tomllib
from pathlib import Path

import numpy as np
from mun_lander import SimConfig

from mun_agent.dataset import file_hash, load_ksp_dataset
from mun_agent.policy import HistoryPolicy, load_policy

ASSET_MANIFEST = Path(__file__).resolve().parents[2] / "configs" / "ksp_assets.toml"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def near(a, b, *, atol=1.e-8):
    return math.isclose(a, b, rel_tol=0., abs_tol=atol)


def check_trace(trace, steps, dt=.02, per_step=5):
    """Check actual UTs, including repeated boundary samples between RPC batches."""
    require(len(steps) > 0 and len(trace) > 0, "empty steps or trace")
    now = steps[0]["ut_start_s"]
    number = total = 0
    counts = [0] * len(steps)
    for batch in trace:
        step = batch["step"]
        require(1 <= step <= len(steps) and step in (number, number + 1), "out-of-order step")
        require(near(batch["start_ut_s"], now), "gap at batch start")
        require(bool(batch["writes_action"]) == (number != step), "expected one action write per step")
        require(batch["ticks"] and batch["ticks"][0]["kind"] == "boundary", "missing boundary")
        number = step
        for j, tick in enumerate(batch["ticks"]):
            if j:
                require(tick["kind"] in ("ut_only", "full"), "unexpected physics tick kind")
            delta = dt if j else 0.
            require(tick["ok"] and near(tick["delta_s"], delta)
                    and near(tick["ut_s"] - now, delta), "inconsistent physics tick")
            now = tick["ut_s"]
            if j:
                total += 1
                counts[number - 1] += 1
    require(number == len(steps), "incomplete physics trace")
    now = steps[0]["ut_start_s"]
    for step, count in zip(steps, counts, strict=True):
        require(near(step["ut_start_s"], now) and near(step["ut_end_s"] - now, dt * count),
                "recorded step times disagree with trace")
        require(step["physics_ticks"] == count and near(step["dt_s"], dt * count), "tick count changed")
        now = step["ut_end_s"]
    require(all(n == per_step for n in counts[:-1]) and 1 <= counts[-1] <= per_step,
            "incomplete nonterminal control period")
    return total


def check_raw(raw, ep, policy):
    """Require the recorded action, applied action and fresh inference to agree."""
    steps = raw["steps"]
    require(len(steps) == len(ep) > 0, "raw/replay length mismatch")
    require(np.array_equal(ep.obs[0], np.asarray(raw["initial_obs"], np.float32)), "reset mismatch")
    require(ep.contact is not None, "missing recorded contact flags")
    initial_contact = raw.get("reset", {}).get("contact")
    if initial_contact is not None or isinstance(policy, HistoryPolicy):
        require(type(initial_contact) is bool and initial_contact == ep.contact[0], "reset contact mismatch")
    policy.reset()
    tolerance = 0. if isinstance(policy, HistoryPolicy) else 1.e-6
    maximum = 0.
    for i, step in enumerate(steps):
        require(not step["observation_stale"] and step["action_applied"] and not step["action_clipped"],
                f"stale observation or altered action at step {i + 1}")
        require(np.array_equal(ep.obs[i + 1], np.asarray(step["observation"], np.float32)),
                f"raw observation mismatch at step {i + 1}")
        require(all(np.array_equal(ep.action[i], np.asarray(step[key], np.float32))
                    for key in ("action", "requested_action", "applied_action")), f"action mismatch at step {i + 1}")
        action = policy(ep.obs[i], contact=ep.contact[i])
        require(np.shape(action) == (4,), f"invalid policy action shape at step {i + 1}")
        diff = float(np.max(np.abs(np.asarray(action, np.float64) - ep.action[i])))
        require(math.isfinite(diff) and diff <= tolerance, f"inference mismatch at step {i + 1}")
        maximum = max(maximum, diff)
        require(type(step["contact"]) is bool and step["contact"] == ep.contact[i + 1],
                "contact flag disagreement")
        require(near(step["dt_s"], float(ep.dt[i])), "dt mismatch")
        require(near(sum(step["reward_terms"].values()), step["reward"]) and
                np.float32(step["reward"]) == ep.reward[i], "reward disagreement")
    return maximum


def audit(root, checkpoint):
    config = SimConfig.load_default()
    plan = read(root / "plan.json")
    digest = file_hash(checkpoint)
    require(digest == plan["checkpoint_sha256"], "wrong policy checkpoint")
    require(plan["physics_dt_s"] == .02 and plan["control_dt_s"] == config.control_dt == .1,
            "unexpected timing profile")
    before = read(root / "before.json")
    restored = read(root / "restored.json")
    with ASSET_MANIFEST.open("rb") as stream:
        assets = tomllib.load(stream)
    asset_name = plan.get("asset", "apollo")
    try:
        asset = assets["base"][asset_name]
    except KeyError as exc:
        raise ValueError(f"unknown Apollo asset {asset_name!r}") from exc
    for sample in (before, restored):
        expected_vessel = asset["vessel_name"] if "asset" in plan else sample["vessel"]
        require(sample["body"] == "Mun" and sample["paused"]
                and sample["vessel"] == expected_vessel
                and sample["parts"] == asset["vessel_part_count"]
                and sample["thrust"] == [1.] and sample["gravity"] == 1.
                and near(sample["mass"], asset["wet_mass_kg"], atol=1.),
                f"expected a paused registered {asset_name!r} Apollo base")
    require(before["vessel"] == restored["vessel"], "unexpected vessel after restore")
    folder = root / "episode"
    meta = read(folder / "collection.json")
    timing = read(root / "timing.json")
    result = timing["result"]
    require(meta["initial_state_seed"] == plan["seed"] and meta["checkpoint_sha256"] == digest
            and meta["controller"] == "checkpoint" and meta["split"] == "test", "collection identity mismatch")
    output = {"checkpoint": digest, "seed": plan["seed"], "status": result["status"],
              "trace_sha256": file_hash(root / "trace.json"), "collection_sha256": file_hash(folder / "collection.json")}
    if not meta["episodes"]:
        require(meta["infrastructure_error_count"] > 0 and result["status"] == "infrastructure_error",
                "missing physical episode without infrastructure error")
        require(not (folder / "raw_episodes.jsonl").read_text().strip(), "unexpected episode on interruption")
        return dict(output, physical=False)
    require(meta["episodes"] == 1 and meta["infrastructure_error_count"] == 0, "unexpected episode counts")
    replay, _ = load_ksp_dataset(folder, expected_split="test")
    ep, = replay.episodes
    row, = meta["episode_provenance"]
    raw = read(folder / "raw_episodes.jsonl")
    last = raw["steps"][-1]
    require(row["requested_initial_state"] == plan["requested"] and row["initial_state_check"]["within_envelope"],
            "invalid initial request or reset")
    require(row["observed_initial_obs"] == raw["initial_obs"], "actual start changed")
    require(last["episode_evaluated"] and last["status"] == row["status"] == result["status"], "status mismatch")
    require(row["steps"] == len(ep) == meta["env_steps"] == result["steps"], "step count mismatch")
    policy = load_policy(checkpoint, expected_config=config)
    require(file_hash(checkpoint) == digest, "policy checkpoint changed during loading")
    error = check_raw(raw, ep, policy)
    ticks = check_trace(read(root / "trace.json"), raw["steps"])
    require(ticks == timing["timing"]["ticks_verified"] and not timing["timing"]["discontinuities"],
            "timing summary mismatch")
    safe = row["status"] == "safe_landing"
    miss = row["landing_error_m"]
    if safe:
        require(last["stable_time_s"] >= config.landing.stability_time - 1.e-6 and
                not (last["damage_detected"] or last["vessel_destroyed"]), "unsafe terminal state")
        require(near(miss, row["touchdown"]["horizontal_error_m"]), "first contact mismatch")
    hit = bool(safe and miss is not None and miss <= config.landing.target_radius)
    require(hit == row["safe_in_target"] == last["safe_in_target"], "incorrect safe-in-target flag")
    for key in ("main_fuel_used_kg", "rcs_fuel_used_kg", "total_fuel_used_kg"):
        require(near(last[key], row[key]), "propellant summary mismatch")
    require(near(row["main_fuel_used_kg"] + row["rcs_fuel_used_kg"], row["total_fuel_used_kg"], atol=1.e-5),
            "propellant sum mismatch")
    return dict(output, physical=True, replay_sha256=meta["replay_sha256"], ticks=ticks, steps=len(ep),
                max_action_error=error, safe=safe, safe_in_target=hit, error_m=miss,
                raw_return=float(ep.reward.astype(np.float64).sum()), total_kg=row["total_fuel_used_kg"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.attempt, args.checkpoint), allow_nan=False))


if __name__ == "__main__":
    main()
