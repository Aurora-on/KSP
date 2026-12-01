"""Offline tests for the frozen initial-state sampler."""

from __future__ import annotations

import io
import math
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ksp_env.contracts import Observation, load_config
from ksp_env.initial_states import (
    InitialState,
    InitialStateEnvelope,
    sample_bank,
    sample_initial_state,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InitialStateSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = load_config(PROJECT_ROOT / "configs" / "mun_landing.toml").raw[
            "scenario"
        ]

    def test_samples_respect_frozen_ranges(self):
        rng = random.Random(7)
        for _ in range(200):
            state = sample_initial_state(rng, self.scenario)
            self.assertGreaterEqual(state.clearance_m, 80.0)
            self.assertLessEqual(state.clearance_m, 120.0)
            self.assertGreaterEqual(state.position_m[0], -30.0)
            self.assertLessEqual(state.position_m[0], 30.0)
            self.assertGreaterEqual(state.position_m[1], -30.0)
            self.assertLessEqual(state.position_m[1], 30.0)
            self.assertAlmostEqual(state.position_m[2], state.clearance_m)
            self.assertGreaterEqual(state.velocity_m_s[0], -2.0)
            self.assertLessEqual(state.velocity_m_s[0], 2.0)
            self.assertGreaterEqual(state.velocity_m_s[1], -2.0)
            self.assertLessEqual(state.velocity_m_s[1], 2.0)
            self.assertGreaterEqual(state.velocity_m_s[2], -8.0)
            self.assertLessEqual(state.velocity_m_s[2], -3.0)
            self.assertGreaterEqual(state.roll_deg, 0.0)
            self.assertLessEqual(state.roll_deg, 360.0)

            body_z_norm = math.sqrt(sum(value * value for value in state.body_z_direction))
            self.assertAlmostEqual(body_z_norm, 1.0)
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, state.body_z_direction[2]))))
            self.assertLessEqual(tilt_deg, 12.0 + 1e-12)
            angular_norm = math.sqrt(
                sum(value * value for value in state.angular_velocity_rad_s)
            )
            self.assertLessEqual(angular_norm, 0.05 + 1e-12)

    def test_bank_is_reproducible_for_a_seed(self):
        first = sample_bank(self.scenario, seed=33, count=5)
        second = sample_bank(self.scenario, seed=33, count=5)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)

    def test_bank_rejects_nonpositive_count(self):
        with self.assertRaises(ValueError):
            sample_bank(self.scenario, seed=1, count=0)

    def test_envelope_accepts_inside_state_and_records_residuals(self):
        envelope = InitialStateEnvelope.from_scenario(self.scenario)
        self.assertIsNotNone(envelope)
        requested = InitialState(
            clearance_m=100.0,
            position_m=(1.0, 2.0, 100.0),
            velocity_m_s=(0.5, -0.5, -5.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=30.0,
            angular_velocity_rad_s=(0.01, -0.02, 0.03),
        )
        observation = Observation(
            position_m=(1.0, 2.0, 100.0),
            velocity_m_s=(0.5, -0.5, -5.0),
            attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
            angular_velocity_rad_s=(0.01, -0.02, 0.03),
            main_engine_fuel=1000.0,
        )
        check = envelope.check(observation, requested)
        self.assertTrue(check.within_envelope)
        self.assertTrue(all(check.checks.values()))
        self.assertAlmostEqual(check.residuals["clearance_m"], 0.0)
        self.assertEqual(check.residuals["position_m"], (0.0, 0.0, 0.0))

    def test_envelope_rejects_out_of_range_state(self):
        envelope = InitialStateEnvelope.from_scenario(self.scenario)
        self.assertIsNotNone(envelope)
        observation = Observation(
            position_m=(0.0, 0.0, 50.0),
            velocity_m_s=(0.0, 0.0, -9.0),
            attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
            main_engine_fuel=1000.0,
        )
        check = envelope.check(observation)
        self.assertFalse(check.within_envelope)
        self.assertFalse(check.checks["clearance"])
        self.assertFalse(check.checks["velocity_z"])

    def test_envelope_rejects_tilt_and_angular_speed(self):
        envelope = InitialStateEnvelope.from_scenario(self.scenario)
        self.assertIsNotNone(envelope)
        half_angle = math.radians(20.0) / 2.0
        observation = Observation(
            position_m=(0.0, 0.0, 100.0),
            velocity_m_s=(0.0, 0.0, -5.0),
            attitude_quaternion=(math.sin(half_angle), 0.0, 0.0, math.cos(half_angle)),
            angular_velocity_rad_s=(0.0, 0.0, 0.1),
            main_engine_fuel=1000.0,
        )
        check = envelope.check(observation)
        self.assertFalse(check.checks["attitude_tilt"])
        self.assertFalse(check.checks["angular_speed"])

    def test_fixed_adapter_profile_has_no_envelope(self):
        scenario = load_config(
            PROJECT_ROOT / "configs" / "ksp_adapter_test.toml"
        ).raw["scenario"]
        self.assertIsNone(InitialStateEnvelope.from_scenario(scenario))

    def test_state_rejects_nonfinite_values(self):
        with self.assertRaises(ValueError):
            InitialState(
                clearance_m=100.0,
                position_m=(math.nan, 0.0, 100.0),
                velocity_m_s=(0.0, 0.0, -5.0),
                body_z_direction=(0.0, 0.0, 1.0),
                roll_deg=0.0,
                angular_velocity_rad_s=(0.0, 0.0, 0.0),
            )


class InitialStateBankLoadTests(unittest.TestCase):
    def test_runtime_bank_waits_for_each_load_before_read_write_and_restore(self):
        from scripts import generate_initial_state_bank as bank

        leg = SimpleNamespace(part=SimpleNamespace(name="leg"), state="deployed",
                              deployed=True, is_grounded=False)
        server = SimpleNamespace(game_scene="flight", game_state_loads=0, paused=False,
                                 release_tick=lambda: None)
        space = SimpleNamespace(active_vessel=None, load=Mock())
        conn = SimpleNamespace(krpc=server, space_center=space, close=Mock())
        env = bank.KSPEnv(load_config(PROJECT_ROOT / "configs/mun_landing.toml"), connection=conn)

        def finish_load(_delay):
            self.assertEqual(space.load.call_count, server.game_state_loads + 1)
            space.active_vessel = SimpleNamespace(parts=SimpleNamespace(legs=[leg]),
                                                  control=SimpleNamespace(gear=True))
            server.game_state_loads += 1

        def apply(_env, state, *, vessel, **kwargs):
            self.assertEqual(server.game_state_loads, 2)
            self.assertIs(vessel, space.active_vessel)
            self.assertTrue(server.paused)
            obs = {"position_m": state.position_m, "velocity_m_s": state.velocity_m_s,
                   "attitude_quaternion": (0., 0., 0., 1.), "angular_velocity_rad_s": (0., 0., 0.),
                   "main_engine_fuel": 1700.}
            return obs, SimpleNamespace(vertical_speed=state.velocity_m_s[2])

        with (tempfile.TemporaryDirectory() as directory,
              patch.object(bank.KSPEnv, "from_config", return_value=env),
              patch("ksp_env.env.time.sleep", side_effect=finish_load),
              patch.object(bank, "_apply_runtime_state", side_effect=apply),
              patch.object(bank.sys, "argv", ["generate_initial_state_bank.py", "--count", "1",
                                               "--base-save", "candidate", "--output", f"{directory}/report.json"]),
              redirect_stdout(io.StringIO())):
            self.assertEqual(bank.main(), 0)
        self.assertEqual([call.args for call in space.load.call_args_list], [("candidate",)] * 3)
        self.assertEqual(server.game_state_loads, 3)
        self.assertTrue(server.paused)


if __name__ == "__main__":
    unittest.main()
