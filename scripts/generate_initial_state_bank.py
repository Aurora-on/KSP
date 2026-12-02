#!/usr/bin/env python3
"""Generate a small KSP initial-state bank from the candidate base snapshot.

The sampler is deterministic for a seed. By default each state is applied with
kRPC ``Debug`` at runtime and is not persisted. Pass ``--persist-snapshots`` to
save each state as a named snapshot for a fixed-test bank. Requested and
observed states are recorded in both modes. The live run is a smoke test of the
generation module, not task-grade initial-state acceptance.

Examples:
    # Runtime generation; no random snapshots are written.
    .venv/bin/python scripts/generate_initial_state_bank.py \
        --count 5 --seed 33 \
        --output reports/runtime-initial-state-check.json

    # Fixed-test bank; persist named snapshots.
    .venv/bin/python scripts/generate_initial_state_bank.py \
        --save-dir "/path/to/saves/Munar landing" \
        --persist-snapshots --count 5 --seed 33 \
        --output reports/initial-state-bank.json

    # Persist only selected indices from the same deterministic sequence.
    .venv/bin/python scripts/generate_initial_state_bank.py \
        --save-dir "/path/to/saves/Munar landing" \
        --persist-snapshots --seed 33 --indices 0,7,10,11,18 \
        --output reports/fixed-regression-bank.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ksp_env import (
    InitialState,
    InitialStateEnvelope,
    KSPConnectionError,
    KSPEnv,
    Observation,
    load_config,
)
from ksp_env.initial_states import sample_bank


def _enum_name(value) -> str:
    name = getattr(value, "name", None)
    return str(name) if name is not None else str(value)


def _legs(vessel) -> list[dict]:
    return [
        {
            "part_name": getattr(leg.part, "name", None),
            "state": _enum_name(leg.state),
            "deployed": bool(leg.deployed),
            "is_grounded": bool(leg.is_grounded),
        }
        for leg in vessel.parts.legs
    ]


def _tilt_deg(quaternion) -> float:
    x, y, _z, _w = quaternion
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def _envelope_check(observed, scenario) -> dict:
    envelope = InitialStateEnvelope.from_scenario(scenario)
    if envelope is None:
        return {
            "checks": {},
            "within_frozen_envelope": None,
            "attitude_tilt_deg": _tilt_deg(observed["attitude_quaternion"]),
            "angular_speed_rad_s": math.sqrt(
                sum(value * value for value in observed["angular_velocity_rad_s"])
            ),
        }
    check = envelope.check(
        Observation(
            position_m=tuple(observed["position_m"]),
            velocity_m_s=tuple(observed["velocity_m_s"]),
            attitude_quaternion=tuple(observed["attitude_quaternion"]),
            angular_velocity_rad_s=tuple(observed["angular_velocity_rad_s"]),
            main_engine_fuel=float(observed["main_engine_fuel"]),
        )
    )
    return {
        "checks": dict(check.checks),
        "within_frozen_envelope": check.within_envelope,
        "attitude_tilt_deg": check.observed_tilt_deg,
        "angular_speed_rad_s": check.angular_speed_rad_s,
    }


def _apply_runtime_state(
    env: KSPEnv,
    state,
    *,
    position_offset: list[float],
    velocity_offset: list[float],
    altitude_offset_m: float,
    vertical_velocity_offset_m_s: float,
    body_z_direction,
    angular_velocity_rad_s,
) -> tuple[dict, any, any]:
    vessel = env.connection.space_center.active_vessel
    state_to_apply = InitialState(
        clearance_m=(
            state.clearance_m + altitude_offset_m + position_offset[2]
        ),
        position_m=(
            state.position_m[0] + position_offset[0],
            state.position_m[1] + position_offset[1],
            state.clearance_m,
        ),
        velocity_m_s=(
            state.velocity_m_s[0] + velocity_offset[0],
            state.velocity_m_s[1] + velocity_offset[1],
            state.velocity_m_s[2]
            + vertical_velocity_offset_m_s
            + velocity_offset[2],
        ),
        body_z_direction=body_z_direction,
        roll_deg=state.roll_deg,
        angular_velocity_rad_s=angular_velocity_rad_s,
    )
    observation = env.apply_initial_state(state_to_apply)
    observed = {
        "position_m": list(observation.position_m),
        "velocity_m_s": list(observation.velocity_m_s),
        "attitude_quaternion": list(observation.attitude_quaternion),
        "angular_velocity_rad_s": list(observation.angular_velocity_rad_s),
        "main_engine_fuel": observation.main_engine_fuel,
    }
    flight = vessel.flight(vessel.orbit.body.reference_frame)
    return observed, vessel, flight

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ksp_mun_test.toml")
    parser.add_argument("--task-config", default="configs/mun_landing.toml")
    parser.add_argument(
        "--base-save",
        default="Mun landing-apollo-candidate-140p5-100m-legs",
        help="base save; defaults to the selected Apollo-like craft",
    )
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite persisted snapshots with the same names",
    )
    parser.add_argument("--prefix", default="Mun landing-bank-140p5")
    parser.add_argument(
        "--persist-snapshots",
        action="store_true",
        help="persist each initial state as a named KSP save (fixed-test mode)",
    )
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument(
        "--indices",
        help="comma-separated zero-based sample indices to keep from the seed sequence",
    )
    parser.add_argument(
        "--altitude-offset-m",
        type=float,
        default=30.0,
        help="Debug pre-compensation added to requested clearance before saving",
    )
    parser.add_argument(
        "--vertical-velocity-offset-m-s",
        dest="vertical_velocity_offset_m_s",
        type=float,
        default=10.0,
        help="Debug pre-compensation added to requested vertical velocity before saving",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/initial-state-bank.json"))
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be positive")
    if not args.altitude_offset_m >= 0.0:
        parser.error("--altitude-offset-m must be non-negative")
    if not args.vertical_velocity_offset_m_s >= 0.0:
        parser.error("--velocity-offset-m-s must be non-negative")

    task = load_config(args.task_config)
    scenario = task.raw["scenario"]
    if args.indices:
        try:
            selected_indices = sorted(
                {int(value) for value in args.indices.split(",") if value.strip()}
            )
        except ValueError as exc:
            parser.error("--indices must be comma-separated integers")
        if not selected_indices or selected_indices[0] < 0:
            parser.error("--indices must contain non-negative integers")
        source_count = selected_indices[-1] + 1
        source_states = sample_bank(scenario, seed=args.seed, count=source_count)
        states = [source_states[index] for index in selected_indices]
    else:
        selected_indices = list(range(args.count))
        states = sample_bank(scenario, seed=args.seed, count=args.count)
    env = KSPEnv.from_config(args.config)
    entries = []
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": False,
        "scope": "initial_state_bank_smoke_test",
        "persist_snapshots": bool(args.persist_snapshots),
        "config": str(args.config),
        "task_config": str(args.task_config),
        "base_save": args.base_save,
        "seed": args.seed,
        "count": len(states),
        "indices": selected_indices,
        "debug_pre_compensation": {
            "altitude_offset_m": args.altitude_offset_m,
            "vertical_velocity_offset_m_s": args.vertical_velocity_offset_m_s,
        },
        "entries": entries,
        "errors": [],
    }

    try:
        env.connect()
    except KSPConnectionError as exc:
        print(f"NOT_READY: {exc}; load a save and start the kRPC server", file=sys.stderr)
        return 2

    conn = env.connection
    try:
        scene = _enum_name(conn.krpc.game_scene)
        if scene != "flight":
            print(f"NOT_READY: Flight scene required, current scene is {scene}", file=sys.stderr)
            return 2

        conn.space_center.load(args.base_save)
        conn.krpc.paused = True
        base_vessel = conn.space_center.active_vessel
        base_legs = _legs(base_vessel)
        report["base_legs"] = base_legs
        report["base_gear"] = bool(base_vessel.control.gear)
        if not base_legs or not all(leg["deployed"] for leg in base_legs):
            report["errors"].append(
                "base snapshot does not have all landing legs deployed; expected "
                "the gear-deployed candidate save"
            )
            print(report["errors"][-1], file=sys.stderr)
            return 2

        for position, (index, state) in enumerate(
            zip(selected_indices, states), start=1
        ):
            save_name = f"{args.prefix}-{args.seed}-{index:02d}"
            if not args.persist_snapshots:
                attempts = []
                try:
                    position_offset = [0.0, 0.0, 0.0]
                    velocity_offset = [0.0, 0.0, 0.0]
                    requested_body_z = state.body_z_direction
                    requested_angular = state.angular_velocity_rad_s
                    observed = None
                    vessel = None
                    flight = None
                    observed_clearance = None
                    envelope = None
                    for attempt in range(4):
                        conn.space_center.load(args.base_save)
                        conn.krpc.paused = True
                        observed, vessel, flight = _apply_runtime_state(
                            env,
                            state,
                            position_offset=position_offset,
                            velocity_offset=velocity_offset,
                            altitude_offset_m=args.altitude_offset_m,
                            vertical_velocity_offset_m_s=args.vertical_velocity_offset_m_s,
                            body_z_direction=requested_body_z,
                            angular_velocity_rad_s=requested_angular,
                        )
                        observed_clearance = float(observed["position_m"][2])
                        envelope = _envelope_check(observed, scenario)
                        attempts.append({
                            "attempt": attempt + 1,
                            "observed_surface_altitude_m": observed_clearance,
                            "within_frozen_envelope": envelope["within_frozen_envelope"],
                            "attitude_tilt_deg": envelope["attitude_tilt_deg"],
                            "angular_speed_rad_s": envelope["angular_speed_rad_s"],
                        })
                        if envelope["within_frozen_envelope"]:
                            break
                        position_offset[0] += state.position_m[0] - observed["position_m"][0]
                        position_offset[1] += state.position_m[1] - observed["position_m"][1]
                        position_offset[2] += state.clearance_m - observed_clearance
                        velocity_offset[0] += state.velocity_m_s[0] - observed["velocity_m_s"][0]
                        velocity_offset[1] += state.velocity_m_s[1] - observed["velocity_m_s"][1]
                        velocity_offset[2] += state.velocity_m_s[2] - observed["velocity_m_s"][2]
                        if not envelope["checks"]["attitude_tilt"]:
                            requested_body_z = (0.0, 0.0, 1.0)
                        if not envelope["checks"]["angular_speed"]:
                            requested_angular = (0.0, 0.0, 0.0)
                    entry = {
                        "index": index,
                        "save_name": None,
                        "persisted": False,
                        "sample": dataclasses.asdict(state),
                        "attempts": attempts,
                        "observed": observed,
                        "observed_surface_altitude_m": observed_clearance,
                        "observed_vertical_speed_m_s": float(flight.vertical_speed),
                        "envelope": envelope,
                        "within_frozen_envelope": bool(envelope["within_frozen_envelope"]),
                        "legs": _legs(vessel),
                        "gear": bool(vessel.control.gear),
                        "verified": False,
                    }
                except Exception as exc:
                    entry = {"index": index, "save_name": None, "persisted": False, "sample": dataclasses.asdict(state), "attempts": attempts, "error": f"{type(exc).__name__}: {exc}"}
                    report["errors"].append(f"runtime state {index}: {entry['error']}")
                entries.append(entry)
                if entry.get("within_frozen_envelope") is False:
                    report["errors"].append(f"runtime state {index}: observed state outside the frozen envelope after retries")
                print(f"[{position}/{len(states)}] runtime-{index:02d}: clearance={entry.get('observed_surface_altitude_m')} m, within_envelope={entry.get('within_frozen_envelope')}, legs_deployed={bool(entry.get('legs')) and all(leg['deployed'] for leg in entry['legs'])}")
                continue
            if args.persist_snapshots:
                attempts = []
                try:
                    position_offset = [0.0, 0.0, 0.0]
                    velocity_offset = [0.0, 0.0, 0.0]
                    requested_body_z = state.body_z_direction
                    requested_angular = state.angular_velocity_rad_s
                    info = None
                    vessel = None
                    flight = None
                    observed_clearance = None
                    observed = None
                    envelope = None
                    for attempt in range(4):
                        requested_position = (
                            state.position_m[0] + position_offset[0],
                            state.position_m[1] + position_offset[1],
                            state.clearance_m + args.altitude_offset_m + position_offset[2],
                        )
                        requested_velocity = (
                            state.velocity_m_s[0] + velocity_offset[0],
                            state.velocity_m_s[1] + velocity_offset[1],
                            state.velocity_m_s[2]
                            + args.vertical_velocity_offset_m_s
                            + velocity_offset[2],
                        )
                        conn.space_center.load(args.base_save)
                        conn.krpc.paused = True
                        info = env.create_initial_save(
                            save_name,
                            position_m=requested_position,
                            velocity_m_s=requested_velocity,
                            body_z_direction=requested_body_z,
                            roll_deg=state.roll_deg,
                            angular_velocity_rad_s=requested_angular,
                            fill_resources=True,
                            verify=True,
                            overwrite=args.overwrite or attempt > 0,
                            save_dir=args.save_dir,
                        )
                        vessel = conn.space_center.active_vessel
                        flight = vessel.flight(vessel.orbit.body.reference_frame)
                        observed = info.observed
                        observed_clearance = float(observed["position_m"][2])
                        envelope = _envelope_check(observed, scenario)
                        attempts.append(
                            {
                                "attempt": attempt + 1,
                                "requested_position_m": list(requested_position),
                                "requested_velocity_m_s": list(requested_velocity),
                                "requested_body_z_direction": list(requested_body_z),
                                "requested_angular_velocity_rad_s": list(requested_angular),
                                "observed_surface_altitude_m": observed_clearance,
                                "within_clearance_range": envelope["checks"].get(
                                    "clearance"
                                ),
                                "position_within_range": (
                                    envelope["checks"]["position_x"]
                                    and envelope["checks"]["position_y"]
                                ),
                                "velocity_within_range": all(
                                    envelope["checks"][name]
                                    for name in (
                                        "velocity_x",
                                        "velocity_y",
                                        "velocity_z",
                                    )
                                ),
                                "attitude_within_range": envelope["checks"][
                                    "attitude_tilt"
                                ],
                                "angular_within_range": envelope["checks"][
                                    "angular_speed"
                                ],
                                "within_frozen_envelope": envelope[
                                    "within_frozen_envelope"
                                ],
                            }
                        )
                        if envelope["within_frozen_envelope"]:
                            break
                        position_offset[0] += state.position_m[0] - observed["position_m"][0]
                        position_offset[1] += state.position_m[1] - observed["position_m"][1]
                        position_offset[2] += state.clearance_m - observed_clearance
                        velocity_offset[0] += (
                            state.velocity_m_s[0] - observed["velocity_m_s"][0]
                        )
                        velocity_offset[1] += (
                            state.velocity_m_s[1] - observed["velocity_m_s"][1]
                        )
                        velocity_offset[2] += (
                            state.velocity_m_s[2] - observed["velocity_m_s"][2]
                        )
                        if not envelope["checks"]["attitude_tilt"]:
                            requested_body_z = (0.0, 0.0, 1.0)
                        if not envelope["checks"]["angular_speed"]:
                            requested_angular = (0.0, 0.0, 0.0)
                    entry = {
                        "index": index,
                        "save_name": save_name,
                        "sample": dataclasses.asdict(state),
                        "debug_request": {
                            "position_m": list(requested_position),
                            "velocity_m_s": list(requested_velocity),
                            "body_z_direction": list(requested_body_z),
                            "angular_velocity_rad_s": list(requested_angular),
                        },
                        "attempts": attempts,
                        "observed": observed,
                        "observed_surface_altitude_m": observed_clearance,
                        "observed_vertical_speed_m_s": float(flight.vertical_speed)
                        if flight is not None
                        else None,
                        "clearance_within_range": (
                            None
                            if envelope is None
                            or envelope["checks"].get("clearance") is None
                            else bool(envelope["checks"]["clearance"])
                        ),
                        "envelope": envelope,
                        "within_frozen_envelope": bool(
                            envelope and envelope["within_frozen_envelope"]
                        ),
                        "legs": _legs(vessel) if vessel is not None else [],
                        "gear": bool(vessel.control.gear) if vessel is not None else None,
                        "verified": bool(info.verified) if info is not None else False,
                        "can_save_before": bool(info.can_save_before) if info is not None else None,
                        "can_save_after": bool(info.can_save_after) if info is not None else None,
                        "save_path": info.save_path if info is not None else None,
                        "save_sha256": info.save_sha256 if info is not None else None,
                    }
                except Exception as exc:
                    entry = {
                        "index": index,
                        "save_name": save_name,
                        "sample": dataclasses.asdict(state),
                        "attempts": attempts,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    report["errors"].append(f"{save_name}: {entry['error']}")
                entries.append(entry)
                if entry.get("within_frozen_envelope") is False:
                    report["errors"].append(
                        f"{save_name}: observed state outside the frozen envelope "
                        "after retries"
                    )
                print(
                    f"[{position}/{len(states)}] {save_name}: "
                    f"clearance={entry.get('observed_surface_altitude_m')} m, "
                    f"within_clearance={entry.get('clearance_within_range')}, "
                    f"within_envelope={entry.get('within_frozen_envelope')}, "
                    f"legs_deployed={bool(entry.get('legs')) and all(leg['deployed'] for leg in entry['legs'])}"
                )

        conn.space_center.load(args.base_save)
        conn.krpc.paused = True
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            conn.krpc.paused = True
        except Exception:
            pass
        env.close()

    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    print(f"JSON report: {args.output.resolve()}")
    if report["errors"]:
        print(f"completed with {len(report['errors'])} error(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
