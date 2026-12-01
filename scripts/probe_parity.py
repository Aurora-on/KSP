#!/usr/bin/env python3
"""Compare Apollo simulator and live-KSP behavior from the same start state.

The probe is read-only unless ``--execute`` is supplied.  In execute mode it
loads a named base save, runs the same short action sequence through the KSP
adapter and the source simulator, compares the resulting observations, then
reloads the base and leaves the game paused.

This is an adapter/parity measurement, not a task landing and not a reward or
training result.  It deliberately starts both sides from the *observed* KSP
state; exact reproduction of a requested KSP state is not attempted.
``--case contact`` runs a separate free-fall contact check and intentionally
crashes the base craft before restoring it.

Example:
    .venv/bin/python scripts/probe_parity.py --execute \
        --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
        --output reports/apollo-parity.json

The default config is the local ``ksp_mun_test`` adapter profile.  Pass
``--base-save`` to select the Apollo-like base explicitly.  The script
overrides that profile's task to ``powered_descent`` for the fixed 0.1 s
control interval used by the simulator; it does not change the repository
configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "simulator" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ksp_env import Action, KSPConnectionError, KSPEnv, Observation
from mun_lander.config import SimConfig
from mun_lander.physics import integrate_free
from mun_lander.state import LanderState


DEFAULT_ACTIONS = {
    "rcs": (0.0, 0.25, 0.0, 0.0),
    "engine": (0.2, 0.0, 0.0, 0.0),
}


def _vector(value) -> list[float]:
    return [float(item) for item in value]


def _norm(value) -> float:
    return math.sqrt(sum(float(item) * float(item) for item in value))


def _state_from_observation(observation: Observation) -> LanderState:
    return LanderState(
        position=np.asarray(observation.position_m, dtype=np.float64),
        velocity=np.asarray(observation.velocity_m_s, dtype=np.float64),
        quaternion=np.asarray(observation.attitude_quaternion_wxyz, dtype=np.float64),
        angular_velocity=np.asarray(
            observation.angular_velocity_rad_s, dtype=np.float64
        ),
        fuel=float(observation.main_engine_fuel),
    )


def _state_from_tick_sample(sample: dict[str, Any], fuel: float) -> LanderState:
    attitude_xyzw = sample["attitude_quaternion"]
    return LanderState(
        position=np.asarray(sample["position_m"], dtype=np.float64),
        velocity=np.asarray(sample["velocity_m_s"], dtype=np.float64),
        quaternion=np.asarray(
            (
                attitude_xyzw[3],
                attitude_xyzw[0],
                attitude_xyzw[1],
                attitude_xyzw[2],
            ),
            dtype=np.float64,
        ),
        angular_velocity=np.asarray(
            sample["angular_velocity_rad_s"], dtype=np.float64
        ),
        fuel=float(fuel),
    )


def _tick_sample_vector(sample: dict[str, Any], fuel: float) -> np.ndarray:
    """Convert one raw tick sample to the simulator's 14-wide layout."""

    attitude_xyzw = sample["attitude_quaternion"]
    return np.asarray(
        (
            *sample["position_m"],
            *sample["velocity_m_s"],
            attitude_xyzw[3],
            attitude_xyzw[0],
            attitude_xyzw[1],
            attitude_xyzw[2],
            *sample["angular_velocity_rad_s"],
            float(fuel),
        ),
        dtype=np.float64,
    )


def _quaternion_error(left: np.ndarray, right: np.ndarray) -> float:
    """Return a sign-insensitive quaternion distance."""

    left = left / max(np.linalg.norm(left), 1e-12)
    right = right / max(np.linalg.norm(right), 1e-12)
    if float(np.dot(left, right)) < 0.0:
        right = -right
    return float(np.linalg.norm(left - right))


def _compare_vectors(ksp: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """Compare two 14-wide observations; quaternion sign is irrelevant."""

    ksp = np.asarray(ksp, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    q_error = _quaternion_error(ksp[6:10], sim[6:10])
    return {
        "position_m": float(np.linalg.norm(ksp[0:3] - sim[0:3])),
        "velocity_m_s": float(np.linalg.norm(ksp[3:6] - sim[3:6])),
        "quaternion": q_error,
        "angular_velocity_rad_s": float(np.linalg.norm(ksp[10:13] - sim[10:13])),
        "main_engine_fuel_kg": float(abs(ksp[13] - sim[13])),
        "vector_max_abs": float(np.max(np.abs(ksp - sim))),
    }


def _joint_delta_error(
    ksp_start: np.ndarray, ksp_end: np.ndarray, sim_start: np.ndarray, sim_end: np.ndarray
) -> dict[str, Any]:
    """Compare the change over a case, which isolates the actuator response."""

    ksp_delta = np.asarray(ksp_end, dtype=np.float64) - np.asarray(
        ksp_start, dtype=np.float64
    )
    sim_delta = np.asarray(sim_end, dtype=np.float64) - np.asarray(
        sim_start, dtype=np.float64
    )
    return {
        "ksp_angular_velocity_delta_rad_s": _vector(ksp_delta[10:13]),
        "sim_angular_velocity_delta_rad_s": _vector(sim_delta[10:13]),
        "ksp_vertical_velocity_delta_m_s": float(ksp_delta[5]),
        "sim_vertical_velocity_delta_m_s": float(sim_delta[5]),
        "ksp_main_engine_fuel_delta_kg": float(ksp_delta[13]),
        "sim_main_engine_fuel_delta_kg": float(sim_delta[13]),
        "angular_velocity_delta_ratio": [
            float(ksp_delta[index] / sim_delta[index])
            if abs(float(sim_delta[index])) > 1e-12
            else None
            for index in range(10, 13)
        ],
    }


def _response_summary(case: dict[str, Any]) -> dict[str, Any]:
    """Summarize the dominant actuator response without dividing by zero."""

    delta = case["delta"]
    ksp = np.asarray(delta["ksp_angular_velocity_delta_rad_s"], dtype=np.float64)
    sim = np.asarray(delta["sim_angular_velocity_delta_rad_s"], dtype=np.float64)
    dominant = int(np.argmax(np.abs(sim)))
    sim_dominant = float(sim[dominant])
    ksp_dominant = float(ksp[dominant])
    cross = ksp.copy()
    cross[dominant] = 0.0
    has_angular_action = float(np.linalg.norm(sim)) > 1e-6

    response_delay_ticks = None
    trace = case.get("trace") or []
    if trace:
        initial = np.asarray(trace[0]["ksp"]["angular_velocity_rad_s"], dtype=np.float64)
        for index, item in enumerate(trace[1:], start=1):
            current = np.asarray(item["ksp"]["angular_velocity_rad_s"], dtype=np.float64)
            if float(np.linalg.norm(current - initial)) > 1e-4:
                response_delay_ticks = index - 1
                break

    return {
        "dominant_axis": ("x", "y", "z")[dominant] if has_angular_action else None,
        "ksp_dominant_angular_delta_rad_s": ksp_dominant,
        "sim_dominant_angular_delta_rad_s": sim_dominant,
        "dominant_angular_delta_ratio": (
            ksp_dominant / sim_dominant if abs(sim_dominant) > 1e-9 else None
        ),
        "cross_axis_angular_delta_rad_s": _vector(cross),
        "angular_response_delay_ticks": response_delay_ticks,
        "vertical_velocity_delta_ratio": (
            float(delta["ksp_vertical_velocity_delta_m_s"])
            / float(delta["sim_vertical_velocity_delta_m_s"])
            if abs(float(delta["sim_vertical_velocity_delta_m_s"])) > 1e-9
            else None
        ),
        "main_engine_fuel_delta_ratio": (
            float(delta["ksp_main_engine_fuel_delta_kg"])
            / float(delta["sim_main_engine_fuel_delta_kg"])
            if abs(float(delta["sim_main_engine_fuel_delta_kg"])) > 1e-9
            else None
        ),
    }


def _sample_summary(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "ut_s": float(sample["ut_s"]),
        "situation": sample["situation"],
        "position_m": _vector(sample["position_m"]),
        "velocity_m_s": _vector(sample["velocity_m_s"]),
        "attitude_quaternion_xyzw": _vector(sample["attitude_quaternion"]),
        "angular_velocity_rad_s": _vector(sample["angular_velocity_rad_s"]),
        "speed_m_s": float(sample["speed_m_s"]),
        "angular_speed_rad_s": float(sample["angular_speed_rad_s"]),
        "leg_count": int(sample["leg_count"]),
        "grounded_legs": int(sample["grounded_legs"]),
        "broken_legs": int(sample["broken_legs"]),
    }


def _contact_tick_summary(sample: dict[str, Any]) -> dict[str, Any]:
    """Keep the raw pre-impact/contact signals from one 0.02 s tick."""

    surface_altitude = float(sample["surface_altitude_m"])
    offset = float(sample.get("contact_clearance_offset_m", 0.0))
    return {
        "ut_s": float(sample["ut_s"]),
        "situation": sample["situation"],
        "surface_altitude_m": surface_altitude,
        "contact_clearance_offset_m": offset,
        "unclamped_clearance_m": surface_altitude - offset,
        "position_m": _vector(sample["position_m"]),
        "velocity_m_s": _vector(sample["velocity_m_s"]),
        "vertical_speed_m_s": float(sample["velocity_m_s"][2]),
        "grounded_legs": int(sample["grounded_legs"]),
        "broken_legs": int(sample["broken_legs"]),
    }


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
                "vacuum_specific_impulse_s": float(engine.vacuum_specific_impulse),
            }
            for engine in vessel.parts.engines
        ],
        "rcs_parts": [part.part.name for part in vessel.parts.rcs],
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
        "has_rcs": bool(vessel.parts.rcs),
    }


def _run_case(
    env: KSPEnv,
    sim_config: SimConfig,
    base_save: str,
    name: str,
    action: tuple[float, float, float, float],
    steps: int,
    *,
    require_engine: bool = False,
) -> dict[str, Any]:
    reset_observation, reset_info = env.reset(save_name=base_save)
    availability = _availability(env)
    if require_engine and availability["active_engine_count"] == 0:
        return {
            "case": name,
            "skipped": "no active engine; stage or ignite the intended engine first",
            "reset": {
                "save_name": reset_info.save_name,
                "mode": reset_info.mode,
                "vessel_name": reset_info.vessel_name,
            },
            "availability": availability,
        }
    if action[1:] != (0.0, 0.0, 0.0) and not availability["has_rcs"]:
        return {
            "case": name,
            "skipped": "no RCS parts on the vessel",
            "reset": {
                "save_name": reset_info.save_name,
                "mode": reset_info.mode,
                "vessel_name": reset_info.vessel_name,
            },
            "availability": availability,
        }

    trace: list[dict[str, Any]] = []
    ksp_final: Observation | None = None
    sim_start: LanderState | None = None
    sim_state: LanderState | None = None
    previous_ut: float | None = None
    step_infos: list[dict[str, Any]] = []
    warmup_info: dict[str, Any] | None = None

    with env.control_session():
        # Let the control mode/RCS enable flag become active before the timed
        # case.  A fresh save can otherwise spend the first ticks just
        # accepting the new control state; that transient belongs to reset,
        # not to the actuator comparison.
        warmup = env.step_tick(Action())
        sim_start = _state_from_observation(warmup.observation)
        sim_state = sim_start.copy()
        warmup_info = {
            "ut_start_s": warmup.info.get("ut_start_s"),
            "ut_end_s": warmup.info.get("ut_end_s"),
            "ut_delta_s": warmup.info.get("ut_delta_s"),
            "physics_ticks": warmup.info.get("physics_ticks"),
            "status": warmup.info.get("status"),
        }
        for _ in range(steps):
            result = env.step(Action.from_simulator_vector(action))
            ksp_final = result.observation
            step_infos.append(
                {
                    "ut_start_s": result.info.get("ut_start_s"),
                    "ut_end_s": result.info.get("ut_end_s"),
                    "ut_delta_s": result.info.get("ut_delta_s"),
                    "physics_ticks": result.info.get("physics_ticks"),
                    "status": result.info.get("status"),
                }
            )
            samples = result.info.get("tick_samples") or ()
            for sample in samples:
                ut_s = float(sample["ut_s"])
                if previous_ut is None:
                    previous_ut = ut_s
                    trace.append(
                        {
                            "ut_s": ut_s,
                            "ksp": _sample_summary(sample),
                            "sim": _vector(sim_state.observation()),
                        }
                    )
                    continue
                dt_s = ut_s - previous_ut
                if dt_s < 0.0:
                    raise RuntimeError("KSP tick UT moved backwards")
                if dt_s <= 1e-12:
                    # Each grouped step repeats its start sample; the previous
                    # step already integrated through that boundary.
                    continue
                sim_state, _ = integrate_free(
                    sim_state, action, sim_config.vehicle, dt_s
                )
                previous_ut = ut_s
                trace.append(
                    {
                        "ut_s": ut_s,
                        "ksp": _sample_summary(sample),
                        "sim": _vector(sim_state.observation()),
                        "error": _compare_vectors(
                            _tick_sample_vector(sample, sim_state.fuel),
                            np.asarray(sim_state.observation()),
                        ),
                    }
                )

    if ksp_final is None or sim_start is None or sim_state is None:
        raise RuntimeError(f"case {name!r} produced no step data")

    ksp_final_vector = np.asarray(ksp_final.as_vector(), dtype=np.float64)
    sim_final_vector = np.asarray(sim_state.observation(), dtype=np.float64)
    ksp_start_vector = np.asarray(warmup.observation.as_vector(), dtype=np.float64)
    sim_start_vector = np.asarray(sim_start.observation(), dtype=np.float64)

    return {
        "case": name,
        "action_simulator_order": _vector(action),
        "steps": steps,
        "reset": {
            "save_name": reset_info.save_name,
            "mode": reset_info.mode,
            "vessel_name": reset_info.vessel_name,
            "ut_s": reset_info.ut_s,
        },
        "availability": availability,
        "warmup": warmup_info,
        "step_infos": step_infos,
        "ksp_reset_observation": _vector(reset_observation.as_vector()),
        "ksp_start_observation": _vector(ksp_start_vector),
        "ksp_final_observation": _vector(ksp_final_vector),
        "sim_start_observation": _vector(sim_start_vector),
        "sim_final_observation": _vector(sim_final_vector),
        "final_error": _compare_vectors(ksp_final_vector, sim_final_vector),
        "delta": _joint_delta_error(
            ksp_start_vector, ksp_final_vector, sim_start_vector, sim_final_vector
        ),
        "trace": trace,
    }


def _run_contact_case(
    env: KSPEnv, sim_config: SimConfig, base_save: str, max_steps: int
) -> dict[str, Any]:
    """Compare free-fall contact from the configured base with the simulator.

    This intentionally uses the base state and zero throttle; it is a contact
    semantics check, not a safe-landing attempt.  The base is reloaded by the
    caller's final restore path.
    """

    from mun_lander.env import LanderEnv

    reset_observation, reset_info = env.reset(save_name=base_save)
    availability = _availability(env)
    if reset_observation.position_m[2] <= 0.0:
        return {
            "kind": "contact",
            "case": "contact_freefall",
            "skipped": "base starts on or below the surface",
            "reset": {
                "save_name": reset_info.save_name,
                "mode": reset_info.mode,
                "vessel_name": reset_info.vessel_name,
            },
            "availability": availability,
        }

    ksp_trace: list[dict[str, Any]] = []
    ksp_tick_trace: list[dict[str, Any]] = []
    sim_trace: list[dict[str, Any]] = []
    last_ksp: dict[str, Any] | None = None
    last_sim: dict[str, Any] | None = None
    ksp_terminal: dict[str, Any] | None = None
    sim_terminal: dict[str, Any] | None = None
    ksp_done = False
    sim_done = False
    max_steps = max(1, max_steps)

    with env.control_session():
        start = env.observe()
        sim = LanderEnv(config=sim_config)
        _, sim_info = sim.reset(
            options={"initial_state": _state_from_observation(start)}
        )
        for index in range(max_steps):
            if not ksp_done:
                result = env.step(Action())
                ksp_info = {
                    "status": result.info.get("status"),
                    "episode_time_s": result.info.get("episode_time_s"),
                    "contact": result.info.get("contact"),
                    "stable_time_s": result.info.get("stable_time_s"),
                    "touchdown_count": result.info.get("touchdown_count"),
                    "vessel_destroyed": result.info.get("vessel_destroyed"),
                    "observation_stale": result.info.get("observation_stale"),
                    "surface_altitude_m": result.info.get("surface_altitude_m"),
                    "vertical_speed_m_s": result.info.get("vertical_speed_m_s"),
                    "landing_error_m": result.info.get("landing_error_m"),
                    "touchdown": result.info.get("touchdown"),
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                }
                ksp_trace.append(
                    {
                        "step": index,
                        "ut_s": result.info.get("ut_end_s"),
                        "observation": _vector(result.observation.as_vector()),
                        "status": ksp_info["status"],
                        "contact": ksp_info["contact"],
                        "stable_time_s": ksp_info["stable_time_s"],
                        "touchdown_count": ksp_info["touchdown_count"],
                        "landing_error_m": ksp_info["landing_error_m"],
                        "touchdown": ksp_info["touchdown"],
                        "terminated": result.terminated,
                        "truncated": result.truncated,
                        "vessel_destroyed": ksp_info["vessel_destroyed"],
                    }
                )
                for sample in result.info.get("tick_samples") or ():
                    if (
                        ksp_tick_trace
                        and float(sample["ut_s"])
                        <= float(ksp_tick_trace[-1]["ut_s"]) + 1e-12
                    ):
                        continue
                    ksp_tick_trace.append(_contact_tick_summary(sample))
                last_ksp = ksp_info
                ksp_done = bool(result.terminated or result.truncated)
                if ksp_done:
                    ksp_terminal = {
                        "step": index,
                        "status": ksp_info["status"],
                        "episode_time_s": ksp_info["episode_time_s"],
                        "terminated": bool(result.terminated),
                        "truncated": bool(result.truncated),
                    }

            if not sim_done:
                sim_observation, _, sim_terminated, sim_truncated, sim_info = sim.step(
                    np.zeros(4, dtype=np.float64)
                )
                last_sim = {
                    "status": sim_info.get("status"),
                    "contact": sim_info.get("contact"),
                    "stable_time_s": sim_info.get("stable_time_s"),
                    "touchdown_count": sim_info.get("touchdown_count"),
                    "landing_error_m": sim_info.get("landing_error"),
                    "touchdown": sim_info.get("touchdown"),
                    "time_s": sim_info.get("time"),
                    "terminated": bool(sim_terminated),
                    "truncated": bool(sim_truncated),
                }
                sim_trace.append(
                    {
                        "step": index,
                        "time_s": float(sim_info.get("time", 0.0)),
                        "observation": _vector(sim_observation),
                        "status": sim_info.get("status"),
                        "contact": sim_info.get("contact"),
                        "stable_time_s": sim_info.get("stable_time_s"),
                        "touchdown_count": sim_info.get("touchdown_count"),
                        "landing_error_m": sim_info.get("landing_error"),
                        "touchdown": sim_info.get("touchdown"),
                    }
                )
                sim_done = bool(sim_terminated or sim_truncated)
                if sim_done:
                    sim_terminal = {
                        "step": index,
                        "status": sim_info.get("status"),
                        "episode_time_s": sim_info.get("time"),
                        "terminated": bool(sim_terminated),
                        "truncated": bool(sim_truncated),
                    }

            if ksp_done and sim_done:
                break
        else:
            pass

    assert last_ksp is not None and last_sim is not None
    ksp_touchdown = last_ksp.get("touchdown")
    sim_touchdown = last_sim.get("touchdown")
    touchdown_speed_delta = None
    if ksp_touchdown and sim_touchdown:
        touchdown_speed_delta = abs(
            float(ksp_touchdown.get("speed_m_s", 0.0))
            - float(sim_touchdown.get("speed", 0.0))
        )
    landing_error_delta = None
    if (
        last_ksp.get("landing_error_m") is not None
        and last_sim.get("landing_error_m") is not None
    ):
        landing_error_delta = abs(
            float(last_ksp["landing_error_m"])
            - float(last_sim["landing_error_m"])
        )

    ksp_elapsed = (
        float(ksp_terminal["episode_time_s"])
        if ksp_terminal is not None and ksp_terminal.get("episode_time_s") is not None
        else None
    )
    sim_elapsed = (
        float(sim_terminal["episode_time_s"])
        if sim_terminal is not None and sim_terminal.get("episode_time_s") is not None
        else None
    )
    step_delta = (
        abs(int(ksp_terminal["step"]) - int(sim_terminal["step"]))
        if ksp_terminal is not None and sim_terminal is not None
        else None
    )
    time_delta = (
        abs(ksp_elapsed - sim_elapsed)
        if ksp_elapsed is not None and sim_elapsed is not None
        else None
    )
    terminal = {
        "ksp": ksp_terminal,
        "sim": sim_terminal,
        "ksp_status": ksp_terminal["status"] if ksp_terminal else last_ksp["status"],
        "sim_status": sim_terminal["status"] if sim_terminal else last_sim["status"],
        "step": max(
            ksp_terminal["step"] if ksp_terminal else 0,
            sim_terminal["step"] if sim_terminal else 0,
        ),
        "step_delta": step_delta,
        "episode_time_delta_s": time_delta,
        "limit_reached": not (ksp_done and sim_done),
    }
    return {
        "kind": "contact",
        "case": "contact_freefall",
        "reset": {
            "save_name": reset_info.save_name,
            "mode": reset_info.mode,
            "vessel_name": reset_info.vessel_name,
        },
        "availability": availability,
        "max_steps": max_steps,
        "terminal": terminal,
        "ksp_final": last_ksp,
        "sim_final": last_sim,
        "status_match": terminal["ksp_status"] == terminal["sim_status"],
        "landing_error_delta_m": landing_error_delta,
        "touchdown_speed_delta_m_s": touchdown_speed_delta,
        "ksp_trace": ksp_trace,
        "ksp_tick_trace": ksp_tick_trace,
        "sim_trace": sim_trace,
    }


def _summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Make the headline one-step/short-rollout differences easy to scan."""

    summary = {}
    for name, case in report.get("cases", {}).items():
        if "skipped" in case:
            summary[name] = {"skipped": case["skipped"]}
            continue
        if case.get("kind") == "contact":
            terminal = case.get("terminal") or {}
            summary[name] = {
                "ksp_status": terminal.get("ksp_status"),
                "sim_status": terminal.get("sim_status"),
                "status_match": case.get("status_match"),
                "terminal_step": terminal.get("step"),
                "episode_time_delta_s": terminal.get("episode_time_delta_s"),
                "landing_error_delta_m": case.get("landing_error_delta_m"),
                "touchdown_speed_delta_m_s": case.get("touchdown_speed_delta_m_s"),
            }
            continue
        final = case["final_error"]
        delta = case["delta"]
        summary[name] = {
            "final_error": final,
            "response": _response_summary(case),
            "vertical_velocity_delta_error_m_s": abs(
                delta["ksp_vertical_velocity_delta_m_s"]
                - delta["sim_vertical_velocity_delta_m_s"]
            ),
            "main_engine_fuel_delta_error_kg": abs(
                delta["ksp_main_engine_fuel_delta_kg"]
                - delta["sim_main_engine_fuel_delta_kg"]
            ),
        }
    return summary


def _restore_base(env: KSPEnv, base_save: str) -> dict[str, Any]:
    conn = env.connection
    conn.space_center.load(base_save)
    conn.krpc.paused = True
    return {
        "save_name": base_save,
        "paused": bool(conn.krpc.paused),
        "vessel": conn.space_center.active_vessel.name,
    }


def _write_report(report: dict[str, Any], output: Path | None) -> None:
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(encoded, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded, encoding="utf-8")
    print(f"JSON report: {output.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ksp_mun_test.toml")
    parser.add_argument(
        "--base-save",
        help="KSP save file to load; defaults to the configured save_name",
    )
    parser.add_argument(
        "--sim-config",
        default="simulator/configs/apollo.json",
        help="source-simulator calibration file",
    )
    parser.add_argument(
        "--rcs-input", type=float, default=0.25, help="normalized RCS input"
    )
    parser.add_argument(
        "--throttle", type=float, default=0.2, help="main-engine throttle"
    )
    parser.add_argument(
        "--rollout-steps", type=int, default=5, help="0.1 s steps in the short rollout"
    )
    parser.add_argument(
        "--case",
        choices=("all", "rcs", "engine", "contact"),
        default="all",
        help="actuator cases; use 'contact' for the free-fall contact check",
    )
    parser.add_argument(
        "--contact-steps",
        type=int,
        default=150,
        help="maximum 0.1 s steps for the contact case",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="load the base, send short actions and compare; otherwise only inspect",
    )
    parser.add_argument("--output", type=Path, help="write the report as JSON")
    args = parser.parse_args()

    if not -1.0 <= args.rcs_input <= 1.0:
        parser.error("--rcs-input must be in [-1, 1]")
    if not 0.0 <= args.throttle <= 1.0:
        parser.error("--throttle must be in [0, 1]")
    if args.rollout_steps < 1:
        parser.error("--rollout-steps must be positive")
    if args.contact_steps < 1:
        parser.error("--contact-steps must be positive")

    sim_config = SimConfig.from_json(args.sim_config)
    env = KSPEnv.from_config(args.config)
    # The adapter test profiles deliberately keep the single-tick task.  This
    # probe needs the simulator's 0.1 s decision interval.
    env.config.raw["task"] = "powered_descent"

    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "sim_config": str(args.sim_config),
        "base_save": args.base_save,
        "execute": args.execute,
        "paused_before": None,
        "scene": None,
        "vessel": None,
        "availability": None,
        "reset_observation": None,
        "cases": {},
        "summary": None,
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
            print(
                "NOT_READY: pass --base-save or configure [scenario].save_name",
                file=sys.stderr,
            )
            return 2
        base_save = base_save.strip()
        report["base_save"] = base_save

        if not args.execute:
            observation = env.observe()
            report["vessel"] = conn.space_center.active_vessel.name
            report["availability"] = _availability(env)
            report["reset_observation"] = _vector(observation.as_vector())
            report["summary"] = {
                "dry_run": "no control commands sent; pass --execute to run parity cases"
            }
            _write_report(report, args.output)
            return 0

        actions: list[tuple[str, tuple[float, float, float, float], int, bool]] = []
        if args.case in ("all", "rcs"):
            actions.append(
                ("rcs_one_interval", (0.0, args.rcs_input, 0.0, 0.0), 1, False)
            )
            if args.rollout_steps > 1:
                actions.append(
                    (
                        "rcs_short_rollout",
                        (0.0, args.rcs_input, 0.0, 0.0),
                        args.rollout_steps,
                        False,
                    )
                )
        if args.case in ("all", "engine"):
            actions.append(
                ("engine_one_interval", (args.throttle, 0.0, 0.0, 0.0), 1, True)
            )

        if args.case == "contact":
            report["vessel"] = conn.space_center.active_vessel.name
            report["availability"] = _availability(env)
            print(f"running contact_freefall (max {args.contact_steps} steps)...")
            case = _run_contact_case(
                env, sim_config, base_save, args.contact_steps
            )
            report["cases"]["contact_freefall"] = case
            if "skipped" in case:
                print(f"  skipped: {case['skipped']}")
            else:
                terminal = case["terminal"]
                print(
                    f"  terminal: KSP={terminal.get('ksp_status')}, "
                    f"simulator={terminal.get('sim_status')}, "
                    f"step={terminal.get('step')}, "
                    f"time_delta={terminal.get('episode_time_delta_s')}"
                )
                print(
                    f"  landing error delta: {case['landing_error_delta_m']} m; "
                    f"touchdown speed delta: {case['touchdown_speed_delta_m_s']} m/s"
                )

        first_case = True
        for name, action, steps, require_engine in actions:
            if first_case:
                report["vessel"] = conn.space_center.active_vessel.name
                report["availability"] = _availability(env)
                first_case = False
            print(f"running {name}: action={action}, steps={steps}...")
            case = _run_case(
                env,
                sim_config,
                base_save,
                name,
                action,
                steps,
                require_engine=require_engine,
            )
            report["cases"][name] = case
            if "skipped" in case:
                print(f"  skipped: {case['skipped']}")
            else:
                error = case["final_error"]
                print(
                    "  final error: position={position_m:.6g} m, "
                    "velocity={velocity_m_s:.6g} m/s, "
                    "angular_velocity={angular_velocity_rad_s:.6g} rad/s, "
                    "fuel={main_engine_fuel_kg:.6g} kg".format(**error)
                )

        report["restored"] = _restore_base(env, base_save)
        print(f"restored: {base_save}; paused=True")
        report["summary"] = _summarize(report)
        _write_report(report, args.output)
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        # Restore the base even after a partial run.  A parity probe must not
        # leave the user's game in an experimental state.
        try:
            if args.execute and report.get("restored") is None:
                base_save = report.get("base_save")
                if isinstance(base_save, str) and base_save:
                    try:
                        report["restored"] = _restore_base(env, base_save)
                        print(f"restored: {base_save}; paused=True")
                    except Exception as exc:
                        print(f"WARNING: could not restore {base_save!r}: {exc}", file=sys.stderr)
        finally:
            env.close()


if __name__ == "__main__":
    raise SystemExit(main())
