"""Landing reward shared with the nominal simulator, in physical units."""
import math
from dataclasses import dataclass

from .contracts import Observation
from .geometry import normalize_quaternion


@dataclass(frozen=True)
class RewardWeights:
    time_cost: float = 0.02
    horizontal_cost: float = 0.01
    speed_cost: float = 0.005
    tilt_cost: float = 0.02
    main_fuel_cost: float = 0.1
    rcs_fuel_cost: float = 1.0
    safe_bonus: float = 100.0
    crash_cost: float = 100.0
    abort_cost: float = 50.0

    def __post_init__(self):
        for value in vars(self).values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("reward weights must be finite nonnegative numbers")


def compute_ksp_reward(observation: Observation, main_used_kg: float, rcs_used_kg: float,
                       dt_s: float, status: str, weights: RewardWeights) -> tuple[float, dict[str, float]]:
    """Evaluate the seven simulator terms at the observed end of the transition."""
    x, y, _, _ = normalize_quaternion(observation.attitude_quaternion)
    tilt_rad = math.acos(max(-1.0, min(1.0, 1.0 - 2 * (x*x + y*y))))
    terminal = {"safe_landing": weights.safe_bonus, "crash": -weights.crash_cost,
                "out_of_bounds": -weights.abort_cost, "timeout": -weights.abort_cost,
                "fuel_exhausted": -weights.abort_cost}.get(status, 0.0)
    terms = {
        "time": -weights.time_cost * dt_s,
        "horizontal": -weights.horizontal_cost * math.hypot(*observation.position_m[:2]) * dt_s,
        "speed": -weights.speed_cost * math.hypot(*observation.velocity_m_s) * dt_s,
        "tilt": -weights.tilt_cost * tilt_rad * dt_s,
        "main_fuel": -weights.main_fuel_cost * main_used_kg,
        "rcs_fuel": -weights.rcs_fuel_cost * rcs_used_kg,
        "terminal": terminal,
    }
    return sum(terms.values()), terms
