"""Offline tests for the simulator/KSP parity probe helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

try:
    import numpy as np

    from ksp_env import Observation
except ImportError as exc:  # pragma: no cover - diagnostic-rules profile
    raise unittest.SkipTest(f"parity probe dependencies unavailable: {exc}") from exc


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_parity.py"
SPEC = importlib.util.spec_from_file_location("probe_parity_test_module", SCRIPT)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive
    raise AssertionError("could not load probe_parity.py")
PARITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARITY)


def _observation() -> Observation:
    return Observation(
        position_m=(1.0, 2.0, 3.0),
        velocity_m_s=(0.0, 0.0, -1.0),
        attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_rad_s=(0.1, -0.2, 0.3),
        main_engine_fuel=100.0,
    )


def _tick_sample() -> dict:
    return {
        "ut_s": 12.0,
        "situation": "flying",
        "position_m": [1.0, 2.0, 3.0],
        "velocity_m_s": [0.0, 0.0, -1.0],
        "attitude_quaternion": [0.0, 0.0, 0.0, 1.0],
        "angular_velocity_rad_s": [0.1, -0.2, 0.3],
        "main_engine_fuel": 91.5,
        "speed_m_s": 1.0,
        "angular_speed_rad_s": 0.3741657386773941,
        "leg_count": 4,
        "grounded_legs": 0,
        "broken_legs": 0,
    }


class ParityProbeHelperTests(unittest.TestCase):
    def test_observation_and_tick_sample_use_wxyz(self):
        state = PARITY._state_from_observation(_observation())
        np.testing.assert_allclose(state.quaternion, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(
            state.observation(),
            np.asarray(_observation().as_vector(), dtype=np.float32),
        )

        tick = PARITY._tick_sample_vector(_tick_sample())
        np.testing.assert_allclose(tick[6:10], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(tick[:3], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(tick[10:13], [0.1, -0.2, 0.3])
        self.assertEqual(tick[13], 91.5)

    def test_quaternion_error_ignores_sign(self):
        base = np.asarray(_observation().as_vector(), dtype=np.float64)
        opposite = base.copy()
        opposite[6:10] *= -1.0
        error = PARITY._compare_vectors(base, opposite)
        self.assertAlmostEqual(error["quaternion"], 0.0)
        self.assertAlmostEqual(error["position_m"], 0.0)
        self.assertAlmostEqual(error["velocity_m_s"], 0.0)

    def test_response_summary_uses_dominant_simulation_axis(self):
        case = {
            "delta": {
                "ksp_angular_velocity_delta_rad_s": [0.018, 0.00005, -0.0005],
                "sim_angular_velocity_delta_rad_s": [0.020, 0.0, 0.0],
                "ksp_vertical_velocity_delta_m_s": -0.156,
                "sim_vertical_velocity_delta_m_s": -0.163,
                "ksp_main_engine_fuel_delta_kg": 0.0,
                "sim_main_engine_fuel_delta_kg": 0.0,
            }
        }
        summary = PARITY._response_summary(case)
        self.assertEqual(summary["dominant_axis"], "x")
        self.assertAlmostEqual(summary["dominant_angular_delta_ratio"], 0.9)
        self.assertAlmostEqual(
            summary["vertical_velocity_delta_ratio"], -0.156 / -0.163
        )
        self.assertIsNone(summary["main_engine_fuel_delta_ratio"])

    def test_contact_tick_preserves_unclamped_clearance(self):
        sample = {
            "ut_s": 411.66,
            "situation": "landed",
            "surface_altitude_m": 0.971,
            "contact_clearance_offset_m": 1.316,
            "position_m": [0.0, 0.0, 0.0],
            "velocity_m_s": [0.0, 0.0, 3.4],
            "grounded_legs": 3,
            "broken_legs": 0,
        }
        tick = PARITY._contact_tick_summary(sample)
        self.assertAlmostEqual(tick["unclamped_clearance_m"], 0.971 - 1.316)
        self.assertEqual(tick["grounded_legs"], 3)
        self.assertAlmostEqual(tick["vertical_speed_m_s"], 3.4)

    def test_contact_case_is_summarized_without_actuator_fields(self):
        report = {
            "cases": {
                "contact_freefall": {
                    "kind": "contact",
                    "status_match": True,
                    "terminal": {
                        "ksp_status": "crash",
                        "sim_status": "crash",
                        "step": 55,
                        "episode_time_delta_s": 0.09,
                    },
                    "landing_error_delta_m": 0.025,
                    "touchdown_speed_delta_m_s": 16.4,
                }
            }
        }
        summary = PARITY._summarize(report)["contact_freefall"]
        self.assertTrue(summary["status_match"])
        self.assertEqual(summary["terminal_step"], 55)
        self.assertAlmostEqual(summary["touchdown_speed_delta_m_s"], 16.4)

    def test_joint_delta_error_reports_engine_delay_fraction(self):
        start = np.zeros(14, dtype=np.float64)
        ksp_end = np.zeros(14, dtype=np.float64)
        sim_end = np.zeros(14, dtype=np.float64)
        ksp_end[13] = -0.28
        sim_end[13] = -0.35
        delta = PARITY._joint_delta_error(start, ksp_end, start, sim_end)
        self.assertAlmostEqual(delta["ksp_main_engine_fuel_delta_kg"], -0.28)
        self.assertAlmostEqual(delta["sim_main_engine_fuel_delta_kg"], -0.35)


if __name__ == "__main__":
    unittest.main()
