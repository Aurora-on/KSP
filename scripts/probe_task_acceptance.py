#!/usr/bin/env python3
"""Run scripted task episodes from sampled runtime initial states.

This is a KSP adapter acceptance probe. It samples the frozen ``[scenario]``
initial-state distribution, applies each state with the best-effort runtime
reset, runs the simulator's external ``ScriptedController``, and records the
result. It does not change the task distribution, reward or training split.

The game is left at the base save and paused afterwards.

Example:
    .venv/bin/python scripts/probe_task_acceptance.py --execute \
        --seed 33 --count 5 --output reports/ksp-runtime-acceptance.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "simulator" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.probe_task_episode import _restore_base
from ksp_env import Action, InitialState, KSPConnectionError, KSPEnv, ResetError
from ksp_env.initial_states import InitialStateEnvelope, sample_bank
from ksp_env.episode import tilt_deg


def _vector(value) -> list[float]:
    return [float(item) for item in value]


def _norm(value) -> float:
    return math.sqrt(sum(float(item) * float(item) for item in value))


def _enum_name(value) -> str:
    name = getattr(value, "name", None)
    return str(name) if name is not None else str(value)


def _observation_dict(observation) -> dict[str, Any]:
    return {
        "position_m": _vector(observation.position_m),
        "velocity_m_s": _vector(observation.velocity_m_s),
        "attitude_quaternion": _vector(observation.attitude_quaternion),
        "angular_velocity_rad_s": _vector(observation.angular_velocity_rad_s),
        "main_engine_fuel": float(observation.main_engine_fuel),
        "tilt_deg": tilt_deg(observation.attitude_quaternion),
        "speed_m_s": _norm(observation.velocity_m_s),
    }


def _requested_state(
    sample: InitialState,
    *,
    position_offset: list[float],
    velocity_offset: list[float],
    altitude_offset_m: float,
    vertical_velocity_offset_m_s: float,
    body_z_direction,
    angular_velocity_rad_s,
) -> InitialState:
    return InitialState(
        clearance_m=(
            sample.clearance_m + altitude_offset_m + position_offset[2]
        ),
        position_m=(
            sample.position_m[0] + position_offset[0],
            sample.position_m[1] + position_offset[1],
            sample.clearance_m,
        ),
        velocity_m_s=(
            sample.velocity_m_s[0] + velocity_offset[0],
            sample.velocity_m_s[1] + velocity_offset[1],
            sample.velocity_m_s[2]
            + vertical_velocity_offset_m_s
            + velocity_offset[2],
        ),
        body_z_direction=body_z_direction,
        roll_deg=sample.roll_deg,
        angular_velocity_rad_s=angular_velocity_rad_s,
    )


def _reset_with_retries(
    env: KSPEnv,
    *,
    base_save: str,
    sample: InitialState,
    scenario: dict[str, Any],
    max_attempts: int,
    altitude_offset_m: float,
    vertical_velocity_offset_m_s: float,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    position_offset = [0.0, 0.0, 0.0]
    velocity_offset = [0.0, 0.0, 0.0]
    requested_body_z = sample.body_z_direction
    requested_angular = sample.angular_velocity_rad_s
    attempts: list[dict[str, Any]] = []
    envelope = InitialStateEnvelope.from_scenario(scenario)

    for attempt in range(max_attempts):
        requested = _requested_state(
            sample,
            position_offset=position_offset,
            velocity_offset=velocity_offset,
            altitude_offset_m=altitude_offset_m,
            vertical_velocity_offset_m_s=vertical_velocity_offset_m_s,
            body_z_direction=requested_body_z,
            angular_velocity_rad_s=requested_angular,
        )
        started = time.perf_counter()
        try:
            observation, reset_info = env.reset(
                save_name=base_save,
                initial_state=requested,
            )
            attempts.append(
                {
                    "attempt": attempt + 1,
                    "elapsed_s": time.perf_counter() - started,
                    "requested": asdict(requested),
                    "within_envelope": True,
                    "initial_state_check": reset_info.initial_state_check,
                }
            )
            return observation, reset_info, attempts
        except ResetError as exc:
            observed = env.observe()
            check = (
                envelope.check(observed, requested) if envelope is not None else None
            )
            attempts.append(
                {
                    "attempt": attempt + 1,
                    "elapsed_s": time.perf_counter() - started,
                    "requested": asdict(requested),
                    "within_envelope": False,
                    "error": str(exc),
                    "observed": _observation_dict(observed),
                    "initial_state_check": check.as_dict() if check else None,
                }
            )
            position_offset[0] += sample.position_m[0] - observed.position_m[0]
            position_offset[1] += sample.position_m[1] - observed.position_m[1]
            position_offset[2] += sample.clearance_m - observed.position_m[2]
            velocity_offset[0] += (
                sample.velocity_m_s[0] - observed.velocity_m_s[0]
            )
            velocity_offset[1] += (
                sample.velocity_m_s[1] - observed.velocity_m_s[1]
            )
            velocity_offset[2] += (
                sample.velocity_m_s[2] - observed.velocity_m_s[2]
            )
            if check is not None and not check.checks["attitude_tilt"]:
                requested_body_z = (0.0, 0.0, 1.0)
            if check is not None and not check.checks["angular_speed"]:
                requested_angular = (0.0, 0.0, 0.0)
            print(
                f"  attempt {attempt + 1} outside envelope; "
                f"clearance={observed.position_m[2]:.3f} m, "
                f"tilt={check.observed_tilt_deg if check else float('nan'):.3f} deg, "
                f"omega={check.angular_speed_rad_s if check else float('nan'):.3f} rad/s"
            )

    raise ResetError(
        f"runtime reset failed after {max_attempts} attempts; "
        f"attempts={json.dumps(attempts, ensure_ascii=False)}"
    )


def _run_episode(
    env: KSPEnv,
    controller,
    *,
    max_steps: int,
    record_steps: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    terminal: dict[str, Any] = {"status": None, "limit_reached": True}
    controller.reset()

    with env.control_session():
        observation, ut, _ = env.observe_episode_start(require_initial_envelope=True)
        start = dict(_observation_dict(observation), ut_s=ut, initial_state_check=env.last_initial_state_check)
        start_fuel = float(observation.main_engine_fuel)
        for index in range(max_steps):
            action_values = controller(
                np.asarray(observation.as_vector(), dtype=np.float64)
            )
            action_values = tuple(float(value) for value in action_values)
            result = env.step(Action.from_simulator_vector(action_values))
            observation = result.observation
            info = result.info
            record = {
                "step": index,
                "action": list(action_values),
                "ut_start_s": info.get("ut_start_s"),
                "ut_end_s": info.get("ut_end_s"),
                "ut_delta_s": info.get("ut_delta_s"),
                "physics_ticks": info.get("physics_ticks"),
                "status": info.get("status"),
                "contact": info.get("contact"),
                "stable_time_s": info.get("stable_time_s"),
                "touchdown_count": info.get("touchdown_count"),
                "touchdown": info.get("touchdown"),
                "last_touchdown": info.get("last_touchdown"),
                "part_count": info.get("part_count"),
                "leg_count": info.get("leg_count"),
                "broken_legs": info.get("broken_legs"),
                "clearance_m": observation.position_m[2],
                "speed_m_s": _norm(observation.velocity_m_s),
                "vertical_speed_m_s": observation.velocity_m_s[2],
                "main_engine_fuel_kg": observation.main_engine_fuel,
                "tilt_deg": tilt_deg(observation.attitude_quaternion),
                "angular_speed_rad_s": _norm(observation.angular_velocity_rad_s),
                "terminated": result.terminated,
                "truncated": result.truncated,
                "vessel_destroyed": info.get("vessel_destroyed"),
                "damage_detected": info.get("damage_detected"),
                "damage_reason": info.get("damage_reason"),
                "observation_stale": info.get("observation_stale"),
            }
            if record_steps:
                records.append(record)
            if index % 25 == 0 or result.terminated or result.truncated:
                print(
                    f"  [{index:03d}] clearance={record['clearance_m']:.3f} m, "
                    f"vz={record['vertical_speed_m_s']:.3f} m/s, "
                    f"fuel={record['main_engine_fuel_kg']:.2f} kg, "
                    f"status={record['status']}, contact={record['contact']}"
                )
            if result.terminated or result.truncated:
                terminal = {
                    "status": info.get("status"),
                    "terminated": bool(result.terminated),
                    "truncated": bool(result.truncated),
                    "step": index,
                    "episode_time_s": info.get("episode_time_s"),
                    "safe_in_target": info.get("safe_in_target"),
                    "landing_error_m": info.get("landing_error_m"),
                    "touchdown": info.get("touchdown"),
                    "limit_reached": False,
                    "final_clearance_m": record["clearance_m"],
                    "final_speed_m_s": record["speed_m_s"],
                    "final_tilt_deg": record["tilt_deg"],
                    "final_angular_speed_rad_s": record["angular_speed_rad_s"],
                    "final_main_engine_fuel_kg": record["main_engine_fuel_kg"],
                    "fuel_used_kg": start_fuel - record["main_engine_fuel_kg"],
                    "touchdown_count": record["touchdown_count"],
                    "vessel_destroyed": record["vessel_destroyed"],
                    "damage_detected": record["damage_detected"],
                    "damage_reason": record["damage_reason"],
                    "observation_stale": record["observation_stale"],
                }
                break

    if terminal["status"] is None:
        terminal = {
            "status": "max_steps",
            "terminated": False,
            "truncated": False,
            "step": max_steps - 1,
            "limit_reached": True,
        }
    return terminal, records, start


def _aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    attempted = [episode for episode in episodes if episode.get("terminal")
                 and not episode["terminal"].get("limit_reached")]
    errors = [episode for episode in episodes if episode.get("error")]
    reset_failures = sum(episode.get("error_type") == "reset_failure"
                         or episode["error"].startswith("ResetError:") for episode in errors)
    safe = [
        episode
        for episode in attempted
        if episode["terminal"].get("status") == "safe_landing"
    ]
    safe_in_target = [
        episode
        for episode in attempted
        if episode["terminal"].get("safe_in_target")
    ]
    unsuccessful = [
        episode
        for episode in attempted
        if episode["terminal"].get("status") != "safe_landing"
    ]
    count = len(attempted)
    return {
        "episodes_attempted": len(episodes),
        "episodes_with_terminal": count,
        "safe_landing": len(safe),
        "safe_in_target": len(safe_in_target),
        "unsuccessful": len(unsuccessful),
        "reset_failures": reset_failures,
        "other_errors": len(errors) - reset_failures,
        "incomplete_attempts": len(episodes) - len(errors) - count,
        "safe_landing_rate": len(safe) / count if count else None,
        "safe_in_target_rate": len(safe_in_target) / count if count else None,
        "status_counts": {
            status: sum(
                1
                for episode in attempted
                if episode["terminal"].get("status") == status
            )
            for status in sorted(
                {
                    episode["terminal"].get("status")
                    for episode in attempted
                }
            )
        },
        "mean_landing_error_m_safe": (
            sum(
                float(episode["terminal"]["landing_error_m"])
                for episode in safe
                if episode["terminal"].get("landing_error_m") is not None
            )
            / len(safe)
            if safe
            else None
        ),
        "mean_fuel_used_kg": (
            sum(float(episode["terminal"]["fuel_used_kg"]) for episode in attempted)
            / count
            if count
            else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mun_landing.toml")
    parser.add_argument("--base-save")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--max-reset-attempts", type=int, default=4)
    parser.add_argument("--altitude-offset-m", type=float, default=30.0)
    parser.add_argument("--vertical-velocity-offset-m-s", type=float, default=10.0)
    parser.add_argument("--record-steps", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/ksp-runtime-acceptance.json"),
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.max_reset_attempts < 1:
        parser.error("--max-reset-attempts must be positive")

    env = KSPEnv.from_config(args.config)
    scenario = env.config.raw["scenario"]
    base_save = args.base_save or scenario.get("save_name")
    if not isinstance(base_save, str) or not base_save.strip() or base_save == "TBD":
        parser.error("configure [scenario].save_name or pass --base-save")
    base_save = base_save.strip()
    samples = sample_bank(scenario, seed=args.seed, count=args.count)

    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "runtime_initial_state_scripted_acceptance",
        "config": str(args.config),
        "base_save": base_save,
        "seed": args.seed,
        "count": args.count,
        "execute": args.execute,
        "max_steps": args.max_steps,
        "max_reset_attempts": args.max_reset_attempts,
        "debug_pre_compensation": {
            "altitude_offset_m": args.altitude_offset_m,
            "vertical_velocity_offset_m_s": args.vertical_velocity_offset_m_s,
        },
        "scenario": {
            "descent_altitude_m": scenario.get("descent_altitude_m"),
            "initial_position_range": scenario.get("initial_position_range"),
            "initial_velocity_range": scenario.get("initial_velocity_range"),
            "initial_attitude_range": scenario.get("initial_attitude_range"),
            "initial_angular_velocity_range": scenario.get(
                "initial_angular_velocity_range"
            ),
            "control_hz": scenario.get("control_hz"),
            "episode_horizon_s": scenario.get("episode_horizon_s"),
        },
        "episodes": [],
        "aggregate": None,
        "restored": None,
        "errors": [],
    }

    if not args.execute:
        report["samples"] = [asdict(sample) for sample in samples]
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    try:
        env.connect()
    except KSPConnectionError as exc:
        print(
            f"NOT_READY: {exc}; load a save and start the kRPC server",
            file=sys.stderr,
        )
        return 2

    try:
        conn = env.connection
        scene = _enum_name(conn.krpc.game_scene)
        if scene != "flight":
            print(
                f"NOT_READY: Flight scene required, current scene is {scene}",
                file=sys.stderr,
            )
            return 2

        from mun_lander.controller import ScriptedController

        controller = ScriptedController()
        for index, sample in enumerate(samples):
            print(f"[{index + 1}/{len(samples)}] runtime sample")
            episode: dict[str, Any] = {
                "index": index,
                "sample": asdict(sample),
                "reset_attempts": [],
                "start": None,
                "terminal": None,
                "records": [],
            }
            try:
                observation, reset_info, attempts = _reset_with_retries(
                    env,
                    base_save=base_save,
                    sample=sample,
                    scenario=scenario,
                    max_attempts=args.max_reset_attempts,
                    altitude_offset_m=args.altitude_offset_m,
                    vertical_velocity_offset_m_s=args.vertical_velocity_offset_m_s,
                )
                episode["reset_attempts"] = attempts
                episode["reset"] = {
                    "ut_s": reset_info.ut_s,
                    "mode": reset_info.mode,
                    "elapsed_s": reset_info.elapsed_s,
                    "initial_state_check": reset_info.initial_state_check,
                }
                episode["reset"]["observed"] = _observation_dict(observation)
                print(
                    f"  start: clearance={observation.position_m[2]:.3f} m, "
                    f"vz={observation.velocity_m_s[2]:.3f} m/s, "
                    f"fuel={observation.main_engine_fuel:.2f} kg"
                )
                terminal, records, start = _run_episode(
                    env,
                    controller,
                    max_steps=args.max_steps,
                    record_steps=args.record_steps,
                )
                episode["start"] = start
                episode["terminal"] = terminal
                episode["records"] = records
                print(
                    f"  terminal: status={terminal.get('status')}, "
                    f"safe_in_target={terminal.get('safe_in_target')}, "
                    f"step={terminal.get('step')}, "
                    f"time={terminal.get('episode_time_s')}"
                )
            except Exception as exc:
                episode["error_type"] = getattr(exc, "error_type", type(exc).__name__)
                episode["error"] = f"{type(exc).__name__}: {exc}"
                report["errors"].append(
                    f"sample {index}: {type(exc).__name__}: {exc}"
                )
                print(f"  ERROR: {episode['error']}")
            report["episodes"].append(episode)

        report["aggregate"] = _aggregate(report["episodes"])
        report["restored"] = _restore_base(env, base_save)
        print(f"restored: {base_save}; paused=True")
        _write(report, args.output)
        return int(bool(report["errors"] or report["aggregate"]["incomplete_attempts"]))
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if report.get("restored") is None and args.execute:
                try:
                    report["restored"] = _restore_base(env, base_save)
                    print(f"restored: {base_save}; paused=True")
                    _write(report, args.output)
                except Exception as exc:
                    print(f"WARNING: could not restore {base_save!r}: {exc}", file=sys.stderr)
        finally:
            env.close()


def _write(report: dict[str, Any], output: Path | None) -> None:
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(encoded, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded, encoding="utf-8")
    print(f"JSON report: {output.resolve()}")


if __name__ == "__main__":
    raise SystemExit(main())
