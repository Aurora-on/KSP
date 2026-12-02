"""Compare airborne Apollo predictions to a recorded KSP collection at matched game times."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from mun_agent.dataset import file_hash, load_ksp_dataset
from mun_lander import LanderEnv, SimConfig
from mun_lander.state import LanderState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ksp_env.episode import CONTACT_SITUATIONS
from scripts.probe_parity import _compare_vectors


def _aligned_steps(raw, row, episode):
    """Reject mismatched files before computing physical errors."""
    steps = raw["steps"]
    if (raw["attempt_id"] != row["attempt_id"] or len(steps) != len(episode)
            or episode.contact is None or episode.dt is None
            or not np.array_equal(np.asarray(raw["initial_obs"], np.float32), episode.obs[0])):
        raise ValueError("raw episode identity, length, contact, time or initial observation disagrees with replay")
    prev = row["reset_ut_s"]
    reasons = []
    past_contact = bool(episode.contact[0])
    for i, step in enumerate(steps):
        start, end = step["ut_start_s"], step["ut_end_s"]
        dt = end - start
        if (not np.isfinite([start, end]).all() or dt < 0 or abs(prev - start) > 1e-6
                or not np.isclose(dt, episode.dt[i], rtol=1e-6, atol=1e-7)
                or not np.array_equal(np.asarray(step["action"], np.float32), episode.action[i])
                or not np.array_equal(np.asarray(step["observation"], np.float32), episode.obs[i+1])
                or (step["contact"], step["terminated"], step["truncated"]) !=
                (episode.contact[i+1], episode.terminated[i], episode.truncated[i])):
            raise ValueError(f"attempt {row['attempt_id']}, step {i}: UT, flags, action or observation mismatch")
        prev = end
        # A landed craft can take off again during the same decision interval.
        ticks_contact = any(
            tick.get("grounded_legs", 0) > 0 or tick.get("situation") in CONTACT_SITUATIONS
            or ("surface_altitude_m" in tick and "contact_clearance_offset_m" in tick
                and tick["surface_altitude_m"] <= tick["contact_clearance_offset_m"])
            for tick in step.get("tick_samples", ())
        )
        past_contact |= bool(ticks_contact or step["contact"] or step.get("touchdown_count", 0)
                             or episode.obs[i, 2] <= 0 or episode.obs[i+1, 2] <= 0)
        if dt <= 1e-10 or step.get("observation_stale") or step.get("action_applied") is False:
            reason = "invalid_transition"
        elif past_contact:
            reason = "at_or_after_observed_contact"
        elif episode.terminated[i] or episode.truncated[i]:
            reason = "observed_terminal"
        else:
            reason = None
        reasons.append(reason)
    return steps, reasons


def _predict(env, config, episode, steps, i, horizon, reset_ut):
    start = episode.obs[i].astype(np.float64)
    try:
        state = LanderState(start[:3], start[3:6], start[6:10], start[10:13], start[13])
        env.reset(options={"initial_state": state})
    except ValueError:
        return "initial_state_outside_simulator", None
    env.time = steps[i]["ut_start_s"] - reset_ut
    for j in range(i, i + horizon):
        dt = steps[j]["ut_end_s"] - steps[j]["ut_start_s"]
        env.config = replace(config, control_dt=dt, physics_dt=min(config.physics_dt, dt))
        predicted, _, terminated, truncated, info = env.step(episode.action[j])
        if info["touchdown_count"]:
            return "predicted_contact", None
        if terminated or truncated:
            return "predicted_terminal", None
    observed = episode.obs[i+horizon]
    errors = _compare_vectors(observed, predicted)
    errors.pop("vector_max_abs")  # Mixed units and raw quaternion signs.
    # Unit quaternion chord distance d gives a sign-invariant attitude error 4 asin(d / 2).
    errors["attitude_deg"] = float(np.degrees(4*np.arcsin(np.clip(errors.pop("quaternion")/2, 0, 1))))
    return None, errors


def _summary(rows):
    if not rows:
        return None
    summary = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        summary[name] = {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))}
    return summary


def compare(directory):
    directory = Path(directory)
    replay, meta = load_ksp_dataset(directory)
    config_file = ROOT / "simulator/configs/apollo.json"
    config = SimConfig.from_json(config_file)
    raw_file = directory / "raw_episodes.jsonl"
    results = {h: {"errors": [], "excluded": Counter()} for h in (1, 5)}
    report = {"backend_source": meta.get("backend_source", "unspecified_ksp_recorder"),
              "craft": meta["craft"], "save_name": meta["save_name"], "split": meta["split"],
              "collection_sha256": file_hash(directory / "collection.json"),
              "replay_sha256": meta["replay_sha256"], "raw_sha256": file_hash(raw_file),
              "apollo_config_sha256": file_hash(config_file), "episodes": [],
              "infrastructure_failures": meta["infrastructure_error_count"]}
    env = LanderEnv(config)
    try:
        with raw_file.open() as stream:
            for line, episode, row in zip(stream, replay.episodes, meta["episode_provenance"], strict=True):
                steps, reasons = _aligned_steps(json.loads(line), row, episode)
                record = {"episode_id": row["episode_id"], "outcome": row["status"], "horizons": {}}
                for h, totals in results.items():
                    errors, excluded = [], Counter()
                    n = max(0, len(episode)-h+1)
                    for i in range(n):
                        reason = next((r for r in reasons[i:i+h] if r), None)
                        if reason is None:
                            reason, error = _predict(env, config, episode, steps, i, h, row["reset_ut_s"])
                        if reason is not None:
                            excluded[reason] += 1
                        else:
                            errors.append(error)
                    record["horizons"][h] = {"windows": n, "scored": len(errors),
                                             "excluded": dict(excluded), "errors": _summary(errors)}
                    totals["errors"].extend(errors)
                    totals["excluded"].update(excluded)
                report["episodes"].append(record)
    finally:
        env.close()
    report["horizons"] = {h: {"scored": len(r["errors"]), "excluded": dict(r["excluded"]),
                              "errors": _summary(r["errors"])} for h, r in results.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new JSON report path")
    args = parser.parse_args()
    report = compare(args.collection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(f"{report['backend_source']}: {len(report['episodes'])} episode(s); {args.output}")
