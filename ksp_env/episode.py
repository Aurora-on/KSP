"""Pure contact, stability and episode-state logic for the KSP adapter.

The kRPC-facing adapter samples telemetry; this module owns the task state
machine so the transport, observation and episode layers stay separate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import Observation


CONTACT_SITUATIONS = frozenset({"landed", "splashed"})


@dataclass(frozen=True)
class ContactSample:
    """One contact-relevant telemetry sample in task-frame units.

    ``clearance_m`` is the unclamped contact-patch clearance. KSP's situation
    and leg flags are post-physics signals; contact detection uses the
    clearance crossing and retains the last airborne sample for pre-impact data.
    """

    ut_s: float
    situation: str
    surface_altitude_m: float
    clearance_m: float
    speed_m_s: float
    vertical_speed_m_s: float
    horizontal_speed_m_s: float
    tilt_deg: float
    angular_speed_rad_s: float
    horizontal_error_m: float
    main_engine_fuel: float
    grounded_legs: int = 0
    part_count: int | None = None
    leg_count: int | None = None
    broken_legs: int = 0


@dataclass
class EpisodeState:
    """Mutable per-episode contact and timing state."""

    started_ut_s: float
    elapsed_s: float = 0.0
    contact: bool = False
    stable_time_s: float = 0.0
    status: str = "flying"
    touchdown: dict[str, Any] | None = None
    last_touchdown: dict[str, Any] | None = None
    touchdown_count: int = 0
    previous_sample: ContactSample | None = None
    last_airborne_sample: ContactSample | None = None
    last_observation: Observation | None = None
    done: bool = False
    initial_part_count: int | None = None
    initial_leg_count: int | None = None
    damage_detected: bool = False
    damage_reason: str | None = None


def tilt_deg(quaternion: tuple[float, float, float, float]) -> float:
    """Return the angle between body +z and target-frame +z in degrees."""

    x, y, z, w = quaternion
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        raise ValueError("attitude quaternion must not be zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    body_z_in_frame = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, body_z_in_frame))))


def safe_motion(
    sample: ContactSample | Mapping[str, Any], safety: Mapping[str, float]
) -> bool:
    def value(name: str) -> float:
        return (
            float(getattr(sample, name))
            if isinstance(sample, ContactSample)
            else float(sample[name])
        )

    return (
        value("speed_m_s") <= safety["max_touchdown_speed_m_s"] + 1e-9
        and value("tilt_deg") <= safety["max_touchdown_tilt_deg"] + 1e-9
        and value("angular_speed_rad_s")
        <= math.radians(safety["max_touchdown_angular_velocity_deg_s"]) + 1e-9
    )


def is_contact(sample: ContactSample) -> bool:
    """Detect contact from clearance first, with KSP state as confirmation.

    KSP's ``situation`` and leg-ground flags are updated after collision
    resolution, so they can remain airborne through the first clearance
    crossing. The unclamped contact-patch clearance is the leading signal.
    """

    return (
        sample.clearance_m <= 0.0
        or sample.situation in CONTACT_SITUATIONS
        or sample.grounded_legs > 0
    )


def damage_reason(
    episode: EpisodeState, sample: ContactSample
) -> str | None:
    """Return a conservative structural-integrity failure, if observed."""

    if sample.situation == "destroyed":
        return "vessel_destroyed"
    if (
        sample.part_count is not None
        and episode.initial_part_count is not None
        and sample.part_count < episode.initial_part_count
    ):
        return "part_loss"
    if (
        sample.leg_count is not None
        and episode.initial_leg_count is not None
        and sample.leg_count < episode.initial_leg_count
    ):
        return "leg_loss"
    if sample.broken_legs > 0:
        return "broken_leg"
    return None


def touchdown_event(
    previous: ContactSample | None, current: ContactSample
) -> dict[str, Any]:
    impact = (
        previous
        if previous is not None
        and previous.situation not in CONTACT_SITUATIONS
        else current
    )
    return {
        "ut_s": current.ut_s,
        "preimpact_ut_s": impact.ut_s,
        "contact_ut_s": current.ut_s,
        "speed_m_s": impact.speed_m_s,
        "vertical_speed_m_s": impact.vertical_speed_m_s,
        "horizontal_speed_m_s": impact.horizontal_speed_m_s,
        "tilt_deg": impact.tilt_deg,
        "angular_speed_rad_s": impact.angular_speed_rad_s,
        "horizontal_error_m": impact.horizontal_error_m,
        "surface_altitude_m": current.surface_altitude_m,
        "clearance_m": current.clearance_m,
        "preimpact_clearance_m": impact.clearance_m,
        "situation": current.situation,
        "contact_speed_m_s": current.speed_m_s,
        "contact_tilt_deg": current.tilt_deg,
        "contact_angular_speed_rad_s": current.angular_speed_rad_s,
    }


def initialize_episode(
    ut_s: float,
    sample: ContactSample,
    observation: Observation,
    safety: Mapping[str, float],
) -> EpisodeState:
    contact = is_contact(sample)
    status = "flying"
    done = False
    damage = None
    if sample.situation == "destroyed":
        damage = "vessel_destroyed"
    elif sample.broken_legs > 0:
        damage = "broken_leg"
    if damage is not None:
        status = "crash"
        done = True
    elif contact:
        if safe_motion(sample, safety):
            status = "stabilizing"
        else:
            status = "crash"
            done = True
    return EpisodeState(
        started_ut_s=float(ut_s),
        contact=contact,
        stable_time_s=0.0,
        status=status,
        previous_sample=sample,
        last_airborne_sample=None if contact else sample,
        last_observation=observation,
        done=done,
        initial_part_count=sample.part_count,
        initial_leg_count=sample.leg_count,
        damage_detected=damage is not None,
        damage_reason=damage,
    )


def update_episode(
    episode: EpisodeState,
    sample: ContactSample,
    observation: Observation,
    dt_s: float,
    safety: Mapping[str, float],
    horizon_s: float,
) -> None:
    episode.elapsed_s += dt_s
    contact_now = is_contact(sample)

    if not episode.done:
        damage = damage_reason(episode, sample)
        if damage is not None:
            episode.damage_detected = True
            episode.damage_reason = damage
            episode.status = "crash"
            episode.done = True

    # A collision can destroy parts on the tick after the first crash
    # classification. Keep recording that damage even when the episode is
    # already terminal due to the touchdown limits.
    if episode.done and episode.status == "crash":
        damage = damage_reason(episode, sample)
        if damage is not None:
            episode.damage_detected = True
            episode.damage_reason = damage

    if not episode.done:
        if episode.contact and not contact_now:
            episode.contact = False
            episode.stable_time_s = 0.0
            episode.status = "flying"
        elif not episode.contact and contact_now:
            event = touchdown_event(
                episode.last_airborne_sample or episode.previous_sample, sample
            )
            episode.touchdown_count += 1
            episode.last_touchdown = event
            episode.contact = True
            episode.stable_time_s = 0.0
            if episode.touchdown is None:
                # Touchdown limits are judged only on the first pre-impact
                # sample. Later recontacts are recorded but their post-contact
                # collision/suspension transients are not training targets.
                episode.touchdown = event
                if safe_motion(event, safety):
                    episode.status = "stabilizing"
                else:
                    episode.status = "crash"
                    episode.done = True
            else:
                episode.status = "stabilizing"
        elif episode.contact and contact_now and episode.status == "stabilizing":
            # The touchdown limits are judged on the pre-impact sample. KSP's
            # post-contact angular response is a collision/suspension transient,
            # not an action or training target; the stable window only requires
            # continuous contact.
            episode.stable_time_s += dt_s
            if episode.stable_time_s + 1e-9 >= safety["stable_window_s"]:
                episode.status = "safe_landing"
                episode.done = True

        if not episode.done and not episode.contact:
            if observation.main_engine_fuel <= 0.0:
                episode.status = "fuel_exhausted"
                episode.done = True
            else:
                episode.status = "flying"

        if not episode.done and episode.elapsed_s + 1e-9 >= horizon_s:
            episode.status = "timeout"
            episode.done = True

    if not contact_now:
        episode.last_airborne_sample = sample
    episode.previous_sample = sample
    episode.last_observation = observation


def episode_info(
    episode: EpisodeState,
    sample: ContactSample | None,
    ut_start: float | None,
    ut_end: float | None,
    physics_ticks: int,
    control_interval_s: float,
    control_hz: float,
    safety: Mapping[str, float],
    *,
    vessel_destroyed: bool = False,
    observation_stale: bool = False,
) -> dict[str, Any]:
    sample = sample if sample is not None else episode.previous_sample
    info: dict[str, Any] = {
        "control_hz": control_hz,
        "control_interval_s": control_interval_s,
        "ut_start_s": ut_start,
        "ut_end_s": ut_end,
        "ut_delta_s": None if ut_start is None or ut_end is None else ut_end - ut_start,
        "dt_s": None if ut_start is None or ut_end is None else ut_end - ut_start,
        "physics_ticks": physics_ticks,
        "episode_evaluated": True,
        "episode_started_ut_s": episode.started_ut_s,
        "episode_time_s": episode.elapsed_s,
        "status": episode.status,
        "contact": episode.contact,
        "stable_time_s": episode.stable_time_s,
        "touchdown_count": episode.touchdown_count,
        "vessel_destroyed": (
            vessel_destroyed or episode.damage_reason == "vessel_destroyed"
        ),
        "damage_detected": episode.damage_detected,
        "damage_reason": episode.damage_reason,
        "observation_stale": observation_stale,
        "reward_defined": False,
    }
    if sample is not None:
        info.update(
            {
                "situation": sample.situation,
                "surface_altitude_m": sample.surface_altitude_m,
                "clearance_m": sample.clearance_m,
                "grounded_legs": sample.grounded_legs,
                "part_count": sample.part_count,
                "leg_count": sample.leg_count,
                "broken_legs": sample.broken_legs,
                "speed_m_s": sample.speed_m_s,
                "vertical_speed_m_s": sample.vertical_speed_m_s,
                "horizontal_speed_m_s": sample.horizontal_speed_m_s,
                "horizontal_error_m": sample.horizontal_error_m,
                "tilt_deg": sample.tilt_deg,
                "angular_speed_rad_s": sample.angular_speed_rad_s,
                "main_engine_fuel": sample.main_engine_fuel,
            }
        )
    if episode.touchdown is not None:
        info["touchdown"] = dict(episode.touchdown)
        info["landing_error_m"] = episode.touchdown["horizontal_error_m"]
        info["safe_in_target"] = (
            episode.status == "safe_landing"
            and episode.touchdown["horizontal_error_m"] <= safety["target_radius_m"]
        )
    if episode.last_touchdown is not None:
        info["last_touchdown"] = dict(episode.last_touchdown)
    return info
