#!/usr/bin/env python3
"""Run one task-profile KSP episode and record adapter-level timing/outcomes.

The probe is read-only unless ``--execute`` is supplied.  It uses the nominal
``configs/mun_landing.toml`` profile, loads its Apollo-like base save, and runs
either a zero-action episode or the simulator's external ScriptedController.
The controller is a test policy, not an autopilot inside the environment.

This records adapter mechanics and task outcomes; it is not a simulator/KSP
parity result and not a training result.

Example:
    .venv/bin/python scripts/probe_task_episode.py --execute \
        --policy scripted --output reports/task-episode.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "simulator" / "src", PROJECT_ROOT / "agent" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ksp_env import Action, KSPConnectionError, KSPEnv
from ksp_env.episode import tilt_deg


def _vector(value) -> list[float]:
    return [float(item) for item in value]


def _norm(value) -> float:
    return math.sqrt(sum(float(item) * float(item) for item in value))


def _availability(env: KSPEnv) -> dict[str, Any]:
    vessel = env.connection.space_center.active_vessel
    return {
        "vessel": vessel.name,
        "engines": [
            {
                "part_name": engine.part.name,
                "active": bool(engine.active),
                "has_fuel": bool(engine.has_fuel),
                "max_thrust_n": float(engine.max_thrust),
            }
            for engine in vessel.parts.engines
        ],
        "legs": [
            {
                "part_name": leg.part.name,
                "grounded": bool(leg.is_grounded),
                "state": getattr(leg.state, "name", str(leg.state)),
            }
            for leg in vessel.parts.legs
        ],
        "active_engine_count": sum(
            1 for engine in vessel.parts.engines if engine.active
        ),
    }


def _restore_base(env: KSPEnv, base_save: str) -> dict[str, Any]:
    conn = env.connection
    try:
        _, _, vessel, _ = env._load_named_save(base_save, timeout_s=env.config.timeout_s)
    finally:
        conn.krpc.paused = True
    return {
        "save_name": base_save,
        "paused": bool(conn.krpc.paused),
        "vessel": vessel.name,
    }


def _policy_action(policy: str, observation, controller) -> tuple[float, ...]:
    if policy == "zero":
        return (0.0, 0.0, 0.0, 0.0)
    values = controller(np.asarray(observation.as_vector(), dtype=np.float64))
    return tuple(float(value) for value in values)


def _summary(records: list[dict[str, Any]], terminal: dict[str, Any]) -> dict[str, Any]:
    if not records:
        return {"steps": 0, "terminal": terminal}
    times = [record["ut_delta_s"] for record in records if record["ut_delta_s"] is not None]
    ticks = [record["physics_ticks"] for record in records]
    wall = [record["wall_time_s"] for record in records if record.get("wall_time_s") is not None]
    return {
        "steps": len(records),
        "terminal": terminal,
        "ut_delta_s": {
            "min": min(times) if times else None,
            "max": max(times) if times else None,
            "mean": sum(times) / len(times) if times else None,
        },
        "physics_ticks": {
            "min": min(ticks) if ticks else None,
            "max": max(ticks) if ticks else None,
            "total": sum(ticks) if ticks else 0,
        },
        "wall_time_s": {
            "min": min(wall) if wall else None,
            "max": max(wall) if wall else None,
            "mean": sum(wall) / len(wall) if wall else None,
            "total": sum(wall) if wall else None,
        },
        "final_clearance_m": records[-1]["clearance_m"],
        "final_speed_m_s": records[-1]["speed_m_s"],
        "final_main_engine_fuel_kg": records[-1]["main_engine_fuel_kg"],
    }


def _write_replay(
    replay_dir: Path,
    *,
    observations: list[list[float]],
    actions: list[list[float]],
    rewards: list[float],
    terminated: list[bool],
    truncated: list[bool],
    durations: list[float],
    trace_records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    from mun_agent.replay import Episode, Replay

    replay_dir.mkdir(parents=True, exist_ok=True)
    episode = Episode(
        obs=np.asarray(observations, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
        reward=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated, dtype=bool),
        truncated=np.asarray(truncated, dtype=bool),
        dt=np.asarray(durations, dtype=np.float32),
    )
    replay_path = replay_dir / "replay.npz"
    Replay([episode]).save(replay_path)
    trace_path = replay_dir / "trace.jsonl"
    trace_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, allow_nan=False, default=str)
            + "\n"
            for record in trace_records
        ),
        encoding="utf-8",
    )
    replay_hash = hashlib.sha256(replay_path.read_bytes()).hexdigest()
    record = {
        **metadata,
        "schema_version": 1,
        "source": "ksp",
        "split": "adapter_calibration",
        "episodes": 1,
        "steps": len(actions),
        "reward_defined": False,
        "reward_note": "KSP reward is undefined; replay stores finite zeros.",
        "replay_file": replay_path.name,
        "trace_file": trace_path.name,
        "replay_sha256": replay_hash,
    }
    (replay_dir / "collection.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "directory": str(replay_dir.resolve()),
        "replay": str(replay_path.resolve()),
        "trace": str(trace_path.resolve()),
        "replay_sha256": replay_hash,
        "steps": len(actions),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mun_landing.toml")
    parser.add_argument("--base-save")
    parser.add_argument(
        "--restore-save",
        help="save to reload after the episode; defaults to [scenario].save_name",
    )
    parser.add_argument("--policy", choices=("zero", "scripted"), default="zero")
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--record-ticks", action="store_true")
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    env = KSPEnv.from_config(args.config)
    controller = None
    if args.policy == "scripted":
        from mun_lander.controller import ScriptedController

        controller = ScriptedController()

    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "policy": args.policy,
        "execute": args.execute,
        "paused_before": None,
        "scene": None,
        "base_save": None,
        "restore_save": None,
        "vessel": None,
        "availability": None,
        "reset": None,
        "records": [],
        "summary": None,
        "replay": None,
        "restored": None,
    }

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
        scene = getattr(conn.krpc.game_scene, "name", str(conn.krpc.game_scene))
        report["scene"] = scene
        report["paused_before"] = bool(conn.krpc.paused)
        if scene != "flight":
            print(f"NOT_READY: Flight scene required, current scene is {scene}", file=sys.stderr)
            return 2

        base_save = args.base_save or env.config.raw.get("scenario", {}).get("save_name")
        if not isinstance(base_save, str) or not base_save.strip() or base_save == "TBD":
            print("NOT_READY: configure [scenario].save_name or pass --base-save", file=sys.stderr)
            return 2
        base_save = base_save.strip()
        restore_save = (
            args.restore_save
            or env.config.raw.get("scenario", {}).get("save_name")
        )
        restore_save = (
            restore_save.strip()
            if isinstance(restore_save, str) and restore_save.strip()
            else base_save
        )
        report["base_save"] = base_save
        report["restore_save"] = restore_save

        if not args.execute:
            observation = env.observe()
            report["vessel"] = conn.space_center.active_vessel.name
            report["availability"] = _availability(env)
            report["summary"] = {
                "dry_run": "pass --execute to reset and run an episode"
            }
            print(
                f"current: clearance={observation.position_m[2]:.3f} m, "
                f"speed={_norm(observation.velocity_m_s):.3f} m/s, "
                f"fuel={observation.main_engine_fuel:.3f} kg"
            )
            _write(report, args.output)
            return 0

        observation, reset_info = env.reset(save_name=base_save)
        report["vessel"] = reset_info.vessel_name
        report["availability"] = _availability(env)
        report["reset"] = {
            "save_name": reset_info.save_name,
            "mode": reset_info.mode,
            "scene": reset_info.scene,
            "ut_s": reset_info.ut_s,
            "game_state_loads": reset_info.game_state_loads,
            "elapsed_s": reset_info.elapsed_s,
            "initial_state_check": reset_info.initial_state_check,
        }
        print(
            f"reset: {reset_info.mode} {reset_info.save_name}; "
            f"vessel={reset_info.vessel_name}; ut={reset_info.ut_s}"
        )
        print(
            f"start: clearance={observation.position_m[2]:.3f} m, "
            f"speed={_norm(observation.velocity_m_s):.3f} m/s, "
            f"fuel={observation.main_engine_fuel:.3f} kg"
        )

        if controller is not None:
            controller.reset()

        observations = [_vector(observation.as_vector())]
        actions: list[list[float]] = []
        rewards: list[float] = []
        terminated_flags: list[bool] = []
        truncated_flags: list[bool] = []
        durations: list[float] = []
        trace_records: list[dict[str, Any]] = []
        terminal: dict[str, Any] = {"status": None, "limit_reached": True}
        with env.control_session():
            observation, decision_ut, _ = env.observe_episode_start()
            report["first_decision_ut_s"] = decision_ut
            report["first_decision_obs"] = list(observation.as_vector())
            for index in range(args.max_steps):
                observation_before = _vector(observation.as_vector())
                action_values = _policy_action(args.policy, observation, controller)
                step_started = time.perf_counter()
                result = env.step(Action.from_simulator_vector(action_values))
                wall_time_s = time.perf_counter() - step_started
                observation = result.observation
                info = result.info
                record = {
                    "step": index,
                    "action": _vector(action_values),
                    "wall_time_s": wall_time_s,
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
                    "situation": info.get("situation"),
                    "part_count": info.get("part_count"),
                    "leg_count": info.get("leg_count"),
                    "broken_legs": info.get("broken_legs"),
                    "clearance_m": observation.position_m[2],
                    "speed_m_s": _norm(observation.velocity_m_s),
                    "vertical_speed_m_s": observation.velocity_m_s[2],
                    "main_engine_fuel_kg": observation.main_engine_fuel,
                    "tilt_deg": tilt_deg(observation.attitude_quaternion),
                    "angular_speed_rad_s": _norm(
                        observation.angular_velocity_rad_s
                    ),
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                    "vessel_destroyed": info.get("vessel_destroyed"),
                    "damage_detected": info.get("damage_detected"),
                    "damage_reason": info.get("damage_reason"),
                    "observation_stale": info.get("observation_stale"),
                }
                if args.record_ticks:
                    record["tick_samples"] = list(info.get("tick_samples") or ())
                report["records"].append(record)
                actions.append(_vector(action_values))
                rewards.append(float(result.reward) if result.reward is not None else 0.0)
                terminated_flags.append(bool(result.terminated))
                truncated_flags.append(bool(result.truncated))
                durations.append(float(info.get("ut_delta_s") or 0.0))
                observations.append(_vector(observation.as_vector()))
                trace_records.append(
                    {
                        "step": index,
                        "observation": observation_before,
                        "action": _vector(action_values),
                        "reward": result.reward,
                        "terminated": bool(result.terminated),
                        "truncated": bool(result.truncated),
                        "dt_s": info.get("ut_delta_s"),
                        "wall_time_s": wall_time_s,
                        "info": info,
                    }
                )
                if index % 25 == 0 or result.terminated or result.truncated:
                    print(
                        f"[{index:03d}] clearance={record['clearance_m']:.3f} m, "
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
                        "vessel_destroyed": info.get("vessel_destroyed"),
                        "damage_detected": info.get("damage_detected"),
                        "damage_reason": info.get("damage_reason"),
                        "limit_reached": False,
                    }
                    break

        if args.replay_dir is not None:
            if terminal.get("status") is None:
                print(
                    "WARNING: replay not written because the episode did not terminate",
                    file=sys.stderr,
                )
            else:
                report["replay"] = _write_replay(
                    args.replay_dir,
                    observations=observations,
                    actions=actions,
                    rewards=rewards,
                    terminated=terminated_flags,
                    truncated=truncated_flags,
                    durations=durations,
                    trace_records=trace_records,
                    metadata={
                        "config": str(args.config),
                        "base_save": base_save,
                        "policy": args.policy,
                        "vessel": report.get("vessel"),
                        "reset": report.get("reset"),
                        "terminal": terminal,
                    },
                )
                print(f"replay: {report['replay']['directory']}")

        report["summary"] = _summary(report["records"], terminal)
        print(
            f"terminal: status={terminal.get('status')}, "
            f"step={terminal.get('step')}, "
            f"time={terminal.get('episode_time_s')}"
        )
        report["restored"] = _restore_base(env, restore_save)
        print(f"restored: {restore_save}; paused=True")
        _write(report, args.output)
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if report.get("restore_save") and report.get("restored") is None and args.execute:
                try:
                    report["restored"] = _restore_base(env, report["restore_save"])
                    print(f"restored: {report['restore_save']}; paused=True")
                except Exception as exc:
                    print(f"WARNING: could not restore {report['restore_save']!r}: {exc}", file=sys.stderr)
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
