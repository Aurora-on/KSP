"""Offline tests for the Gymnasium KSP wrapper."""

from __future__ import annotations

import unittest

try:
    import numpy as np

    from ksp_env import Action, InitialState, KSPGymEnv, Observation, ResetInfo, StepResult
except ImportError as exc:  # diagnostic-rules intentionally has no NumPy/Gymnasium
    raise unittest.SkipTest(f"KSP Gymnasium wrapper dependencies unavailable: {exc}") from exc


class _FakeAdapter:
    def __init__(self):
        self.config = object()
        self.reset_calls = []
        self.step_calls = []
        self.closed = False

    def reset(self, *, save_name=None, initial_state=None, timeout_s=30.0):
        self.reset_calls.append((save_name, initial_state, timeout_s))
        return _observation(), ResetInfo(
            save_name=save_name or "base",
            ut_s=10.0,
            game_state_loads=1,
            scene="flight",
            vessel_name="fake",
            mode="runtime_initial_state" if initial_state else "named_save",
        )

    def step(self, action):
        self.step_calls.append(action)
        return StepResult(
            observation=_observation(),
            terminated=False,
            truncated=False,
            info={"status": "flying", "episode_evaluated": True},
        )

    def close(self):
        self.closed = True


def _observation():
    return Observation(
        position_m=(1.0, 2.0, 3.0),
        velocity_m_s=(0.0, 0.0, -1.0),
        attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_rad_s=(0.0, 0.0, 0.0),
        main_engine_fuel=100.0,
    )


class KSPGymEnvTests(unittest.TestCase):
    def test_real_adapter_under_gym_holds_decision_boundary_and_uses_task_reward(self):
        import test_ksp_env as fixtures
        from ksp_env import KSPEnv

        fixture = fixtures.StepSequencingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        core, conn = fixture.make_env(nominal=True, horizon_s=.12)
        core.config.raw["action"]["rcs_axis_signs"] = (-1, 1, 1)
        env = KSPGymEnv(KSPEnv(core.config, connection=conn, enable_reward=True))
        self.addCleanup(env.close)
        conn.space_center.load = lambda name: setattr(conn.krpc, "game_state_loads", 2)
        _, reset = env.reset(options={"save_name": "test"})
        self.assertTrue(env.env._session_active)
        _, reward, term, trunc, first = env.step([.2, .5, 0., 0.])
        self.assertFalse(term or trunc)
        self.assertTrue(first["reward_defined"])
        self.assertAlmostEqual(reward, sum(first["reward_terms"].values()))
        self.assertEqual(reset["reset_ut_s"], first["ut_start_s"])
        self.assertEqual(first["applied_action"][1], -.5)
        _, _, term, trunc, final = env.step([0.] * 4)
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(final["status"], "timeout")
        self.assertEqual(first["ut_end_s"], final["ut_start_s"])
        self.assertFalse(env.env._session_active)

    def test_spaces_and_reset_options(self):
        adapter = _FakeAdapter()
        env = KSPGymEnv(adapter)
        state = InitialState(
            clearance_m=100.0,
            position_m=(0.0, 0.0, 100.0),
            velocity_m_s=(0.0, 0.0, -5.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=0.0,
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
        )
        observation, info = env.reset(
            seed=7,
            options={"save_name": "base", "initial_state": state, "timeout_s": 12.0},
        )
        self.assertEqual(observation.shape, (14,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertEqual(env.action_space.shape, (4,))
        self.assertEqual(env.observation_space.shape, (14,))
        self.assertEqual(info["save_name"], "base")
        self.assertEqual(adapter.reset_calls, [("base", state, 12.0)])

    def test_action_order_clipping_and_default_reward(self):
        adapter = _FakeAdapter()
        env = KSPGymEnv(adapter)
        env.reset(options={"save_name": "base"})
        observation, reward, terminated, truncated, info = env.step((2.0, 0.1, -0.2, 0.3))
        self.assertEqual(observation.shape, (14,))
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["action_clipped"])
        self.assertFalse(info["reward_defined"])
        np.testing.assert_allclose(info["applied_action"], [1.0, 0.1, -0.2, 0.3])
        self.assertIsInstance(adapter.step_calls[0], Action)
        self.assertAlmostEqual(adapter.step_calls[0].main_engine_throttle, 1.0)
        self.assertAlmostEqual(adapter.step_calls[0].rcs_pitch, 0.1)
        self.assertAlmostEqual(adapter.step_calls[0].rcs_yaw, -0.2)
        self.assertAlmostEqual(adapter.step_calls[0].rcs_roll, 0.3)

    def test_explicit_reward_is_marked_defined(self):
        adapter = _FakeAdapter()
        env = KSPGymEnv(adapter, reward_fn=lambda result: 5.0)
        env.reset(options={"save_name": "base"})
        _, reward, _, _, info = env.step((0.0, 0.0, 0.0, 0.0))
        self.assertEqual(reward, 5.0)
        self.assertTrue(info["reward_defined"])

    def test_rejects_invalid_actions_and_options(self):
        env = KSPGymEnv(_FakeAdapter())
        with self.assertRaises(ValueError):
            env.reset(options={"unknown": True})
        env.reset(options={"save_name": "base"})
        with self.assertRaises(ValueError):
            env.step((0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            env.step((0.0, 0.0, 0.0, float("nan")))
        env.close()


if __name__ == "__main__":
    unittest.main()
