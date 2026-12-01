"""Regression tests for the transport-independent KSP episode state machine."""

import unittest
from dataclasses import replace

from ksp_env.contracts import Observation
from ksp_env.episode import ContactSample, episode_info, initialize_episode, update_episode


class EpisodeTelemetryTests(unittest.TestCase):
    safety = {
        "max_touchdown_speed_m_s": 2.0,
        "max_touchdown_tilt_deg": 10.0,
        "max_touchdown_angular_velocity_deg_s": 12.0,
        "stable_window_s": 5.0,
        "target_radius_m": 5.0,
        "max_horizontal_distance": 1000.0,
        "max_altitude": 2000.0,
    }

    def setUp(self):
        self.flying = ContactSample(
            ut_s=10.0, situation="flying", surface_altitude_m=1.0,
            speed_m_s=1.5, vertical_speed_m_s=-1.5, horizontal_speed_m_s=0.0,
            tilt_deg=0.0, angular_speed_rad_s=0.0, horizontal_error_m=5.1,
            main_engine_fuel=12.0, rcs_fuel_kg=2.0, part_count=3, leg_count=2,
        )
        self.obs = Observation(
            position_m=(5.1, 0.0, 1.0), velocity_m_s=(0.0, 0.0, -1.5),
            attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
            angular_velocity_rad_s=(0.0, 0.0, 0.0), main_engine_fuel=12.0,
        )

    def test_damaged_contact_records_first_contact_position_and_preimpact_motion(self):
        episode = initialize_episode(self.flying.ut_s, self.flying, self.obs, self.safety)
        landed = replace(
            self.flying, ut_s=10.02, situation="landed", speed_m_s=0.0,
            vertical_speed_m_s=0.0, horizontal_error_m=4.9, main_engine_fuel=11.0,
            rcs_fuel_kg=1.8, broken_legs=1, part_count=2,
        )
        update_episode(episode, landed, self.obs, 0.02, self.safety, horizon_s=0.02)
        info = episode_info(episode, landed, 10.0, 10.02, 1, 0.1, 10.0, self.safety)
        self.assertTrue(episode.done)
        self.assertEqual(info["status"], "crash")
        self.assertEqual(info["damage_reason"], "broken_legs")
        self.assertEqual(info["touchdown_count"], 1)
        self.assertEqual(info["touchdown"]["speed_m_s"], 1.5)
        self.assertEqual(info["landing_error_m"], 4.9)
        self.assertTrue(info["in_target"])
        self.assertFalse(info["safe_in_target"])
        self.assertAlmostEqual(info["main_fuel_used_kg"], 1.0)
        self.assertAlmostEqual(info["rcs_fuel_used_kg"], 0.2)

    def test_initial_unsafe_contact_keeps_damage_evidence(self):
        initial = replace(self.flying, situation="landed", speed_m_s=3.0, broken_legs=1)
        episode = initialize_episode(initial.ut_s, initial, self.obs, self.safety)
        self.assertFalse(episode.done)
        update_episode(episode, initial, self.obs, 0.0, self.safety, horizon_s=90.0)
        self.assertTrue(episode.done)
        self.assertEqual(episode.status, "crash")
        self.assertTrue(episode.damage_detected)
        self.assertEqual(episode.damage_reason, "broken_legs")
