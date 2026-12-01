"""Offline tests for the runtime initial-state acceptance probe helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

try:
    import numpy as np  # noqa: F401
except ImportError as exc:  # pragma: no cover - diagnostic-rules profile
    raise unittest.SkipTest(f"acceptance probe dependencies unavailable: {exc}") from exc

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_task_acceptance.py"
SPEC = importlib.util.spec_from_file_location("probe_task_acceptance_test_module", SCRIPT)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive
    raise AssertionError("could not load probe_task_acceptance.py")
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def _terminal(
    status: str,
    *,
    safe_in_target: bool = False,
    landing_error_m: float | None = None,
    fuel_used_kg: float = 1.0,
) -> dict:
    return {
        "status": status,
        "safe_in_target": safe_in_target,
        "landing_error_m": landing_error_m,
        "fuel_used_kg": fuel_used_kg,
    }


class TaskAcceptanceProbeTests(unittest.TestCase):
    def test_requested_state_applies_retry_offsets_and_precompensation(self):
        sample = PROBE.InitialState(
            clearance_m=100.0,
            position_m=(2.0, -3.0, 100.0),
            velocity_m_s=(1.0, -2.0, -5.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=15.0,
            angular_velocity_rad_s=(0.01, 0.02, 0.03),
        )
        requested = PROBE._requested_state(
            sample,
            position_offset=[1.0, -1.0, 2.0],
            velocity_offset=[0.5, -0.5, 1.0],
            altitude_offset_m=30.0,
            vertical_velocity_offset_m_s=10.0,
            body_z_direction=(0.0, 0.0, 1.0),
            angular_velocity_rad_s=(0.04, 0.05, 0.06),
        )
        self.assertEqual(requested.clearance_m, 132.0)
        self.assertEqual(requested.position_m, (3.0, -4.0, 100.0))
        self.assertEqual(requested.velocity_m_s, (1.5, -2.5, 6.0))
        self.assertEqual(requested.angular_velocity_rad_s, (0.04, 0.05, 0.06))

    def test_aggregate_separates_safe_landing_and_reset_failures(self):
        aggregate = PROBE._aggregate(
            [
                {"terminal": _terminal("safe_landing", safe_in_target=True, landing_error_m=1.0, fuel_used_kg=2.0)},
                {"terminal": _terminal("crash", safe_in_target=False, fuel_used_kg=3.0)},
                {"error": "ResetError: outside envelope"},
                {"error": "TickError: expired", "error_type": "tick_timeout"},
                {"terminal": {"status": "max_steps", "limit_reached": True}},
            ]
        )
        self.assertEqual(aggregate["episodes_attempted"], 5)
        self.assertEqual(aggregate["episodes_with_terminal"], 2)
        self.assertEqual(aggregate["safe_landing"], 1)
        self.assertEqual(aggregate["safe_in_target"], 1)
        self.assertEqual(aggregate["unsuccessful"], 1)
        self.assertEqual(aggregate["reset_failures"], 1)
        self.assertEqual(aggregate["other_errors"], 1)
        self.assertEqual(aggregate["incomplete_attempts"], 1)
        self.assertEqual(aggregate["safe_landing_rate"], 0.5)
        self.assertEqual(aggregate["safe_in_target_rate"], 0.5)
        self.assertEqual(aggregate["status_counts"], {"crash": 1, "safe_landing": 1})
        self.assertEqual(aggregate["mean_landing_error_m_safe"], 1.0)
        self.assertEqual(aggregate["mean_fuel_used_kg"], 2.5)


if __name__ == "__main__":
    unittest.main()
