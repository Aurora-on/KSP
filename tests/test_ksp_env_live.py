"""Opt-in live smoke test for the KSP adapter.

Run with a game and kRPC server available:

    KSP_LIVE=1 .venv/bin/python -m unittest discover -s tests -p 'test_ksp_env_live.py' -v

The smoke case is read-only and skipped by default so CI and offline checks do
not need a running game. The reset/step case loads a save and writes controls;
the current Mun test save is in orbit, so live touchdown detection is not covered.
"""

import math
import os
import unittest
from pathlib import Path

from ksp_env import Action, KSPEnv

TEST_CONFIG = os.environ.get(
    "KSP_TEST_CONFIG",
    str(Path(__file__).resolve().parents[1] / "configs" / "ksp_adapter_test.toml"),
)


@unittest.skipUnless(os.environ.get("KSP_LIVE") == "1", "set KSP_LIVE=1 with KSP and kRPC running")
class LiveAdapterTests(unittest.TestCase):
    def test_connect_and_read_diagnostic_state(self):
        env = KSPEnv.from_config()
        try:
            env.connect()
            scene = env.connection.krpc.game_scene.name
            self.assertIn(scene, {"flight", "space_center"})
            if scene != "flight":
                self.skipTest("enter a vessel in the Flight scene for diagnostic state")
            state = env.read_diagnostic_state()
            self.assertEqual(state["scene"], "flight")
            self.assertIsInstance(state["ut_s"], float)
            self.assertGreaterEqual(state["ut_s"], 0.0)
            self.assertTrue(state["vessel_name"])
            self.assertTrue(state["body_name"])
        finally:
            env.close()

    def test_observation_matches_simulator_layout(self):
        try:
            import numpy as np
            from mun_lander.math3d import tilt_angle
            from mun_lander.state import LanderState
        except ImportError as exc:
            self.skipTest(f"simulator package not installed: {exc}")
        env = KSPEnv.from_config(TEST_CONFIG)
        try:
            env.connect()
            observation = env.observe()
            state = LanderState(
                position=np.asarray(observation.position_m),
                velocity=np.asarray(observation.velocity_m_s),
                quaternion=np.asarray(observation.attitude_quaternion_wxyz),
                angular_velocity=np.asarray(observation.angular_velocity_rad_s),
                fuel=observation.main_engine_fuel,
            )
            expected = np.asarray(observation.as_vector(), dtype=np.float64)
            actual = state.observation().astype(np.float64)
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-5)
            self.assertAlmostEqual(
                tilt_angle(state.quaternion),
                math.radians(env._tilt_deg(observation.attitude_quaternion)),
                places=6,
            )
        finally:
            env.close()


@unittest.skipUnless(
    os.environ.get("KSP_LIVE_RESET_STEP") == "1",
    "set KSP_LIVE_RESET_STEP=1 to load a save and advance one control interval",
)
class LiveResetStepTests(unittest.TestCase):
    def test_reset_and_one_zero_action_step(self):
        env = KSPEnv.from_config(TEST_CONFIG)
        try:
            env.connect()
            # The bundled adapter profiles are single-tick by default.  This
            # opt-in live test exercises the fixed task interval explicitly.
            env.config.raw["task"] = "powered_descent"
            observation, reset_info = env.reset()
            self.assertEqual(reset_info.scene, "flight")
            self.assertGreater(reset_info.game_state_loads, 0)
            self.assertGreaterEqual(observation.main_engine_fuel, 0.0)
            result = env.step(Action())
            control_hz = float(env.config.raw["scenario"]["control_hz"])
            self.assertTrue(result.info["episode_evaluated"])
            self.assertIsNotNone(result.info["ut_delta_s"])
            self.assertGreater(result.info["ut_delta_s"], 0.0)
            self.assertAlmostEqual(result.info["control_hz"], control_hz)
            self.assertAlmostEqual(result.info["control_interval_s"], 1.0 / control_hz)
            self.assertAlmostEqual(result.info["dt_s"], result.info["ut_delta_s"])
            self.assertGreaterEqual(result.info["physics_ticks"], 1)
            self.assertIn(result.info["status"], {"flying", "stabilizing", "safe_landing"})
            self.assertFalse(result.info["vessel_destroyed"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
