"""Offline tests for the pure KSP episode/contact state machine."""

from __future__ import annotations

from dataclasses import replace
import unittest

from ksp_env.contracts import Observation
from ksp_env.episode import (
    ContactSample,
    damage_reason,
    episode_info,
    initialize_episode,
    is_contact,
    update_episode,
)


SAFETY = {
    "stable_window_s": 0.2,
    "max_touchdown_speed_m_s": 2.0,
    "max_touchdown_tilt_deg": 10.0,
    "max_touchdown_angular_velocity_deg_s": 11.459155902616466,
    "target_radius_m": 5.0,
}


def _observation() -> Observation:
    return Observation(
        position_m=(0.0, 0.0, 1.0),
        velocity_m_s=(0.0, 0.0, -1.0),
        attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_rad_s=(0.0, 0.0, 0.0),
        main_engine_fuel=100.0,
    )


def _sample(
    *,
    ut_s: float,
    clearance_m: float,
    speed_m_s: float,
    situation: str = "sub_orbital",
    grounded_legs: int = 0,
    part_count: int | None = None,
    leg_count: int | None = None,
    broken_legs: int = 0,
) -> ContactSample:
    return ContactSample(
        ut_s=ut_s,
        situation=situation,
        surface_altitude_m=clearance_m + 1.0,
        clearance_m=clearance_m,
        speed_m_s=speed_m_s,
        vertical_speed_m_s=-speed_m_s,
        horizontal_speed_m_s=0.0,
        tilt_deg=0.0,
        angular_speed_rad_s=0.0,
        horizontal_error_m=0.0,
        main_engine_fuel=100.0,
        grounded_legs=grounded_legs,
        part_count=part_count,
        leg_count=leg_count,
        broken_legs=broken_legs,
    )


class EpisodeContactTests(unittest.TestCase):
    def test_clearance_crossing_detects_contact_without_situation_change(self):
        sample = _sample(ut_s=1.0, clearance_m=-0.005, speed_m_s=19.7)
        self.assertTrue(is_contact(sample))
        self.assertEqual(sample.situation, "sub_orbital")

    def test_grounded_leg_is_contact_even_with_positive_clearance(self):
        sample = _sample(
            ut_s=1.0, clearance_m=0.1, speed_m_s=0.5, grounded_legs=2
        )
        self.assertTrue(is_contact(sample))

    def test_airborne_sample_is_not_contact(self):
        sample = _sample(ut_s=1.0, clearance_m=0.1, speed_m_s=1.0)
        self.assertFalse(is_contact(sample))

    def test_touchdown_uses_last_airborne_sample(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(ut_s=1.0, clearance_m=0.5, speed_m_s=1.0),
            observation=_observation(),
            safety=SAFETY,
        )
        update_episode(
            episode,
            _sample(ut_s=1.02, clearance_m=0.1, speed_m_s=1.2),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        update_episode(
            episode,
            _sample(ut_s=1.04, clearance_m=-0.01, speed_m_s=1.4, grounded_legs=3),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertTrue(episode.contact)
        self.assertEqual(episode.status, "stabilizing")
        self.assertEqual(episode.touchdown_count, 1)
        self.assertAlmostEqual(episode.touchdown["speed_m_s"], 1.2)
        self.assertAlmostEqual(episode.touchdown["preimpact_ut_s"], 1.02)
        self.assertAlmostEqual(episode.touchdown["contact_ut_s"], 1.04)
        self.assertAlmostEqual(episode.touchdown["clearance_m"], -0.01)
        self.assertAlmostEqual(episode.touchdown["preimpact_clearance_m"], 0.1)

    def test_post_contact_angular_transient_is_not_a_crash(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(ut_s=1.0, clearance_m=0.5, speed_m_s=0.5),
            observation=_observation(),
            safety=SAFETY,
        )
        update_episode(
            episode,
            _sample(ut_s=1.02, clearance_m=-0.01, speed_m_s=0.4),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "stabilizing")
        post_contact = replace(
            _sample(ut_s=1.04, clearance_m=-0.02, speed_m_s=0.2),
            angular_speed_rad_s=1.0,
        )
        update_episode(
            episode,
            post_contact,
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "stabilizing")
        self.assertFalse(episode.done)
        self.assertAlmostEqual(episode.stable_time_s, 0.02)

    def test_recontact_transient_is_recorded_but_not_reclassified(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(ut_s=1.0, clearance_m=0.5, speed_m_s=0.5),
            observation=_observation(),
            safety=SAFETY,
        )
        update_episode(
            episode,
            _sample(ut_s=1.02, clearance_m=-0.01, speed_m_s=0.4),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "stabilizing")
        first_speed = episode.touchdown["speed_m_s"]

        update_episode(
            episode,
            _sample(ut_s=1.04, clearance_m=0.1, speed_m_s=0.4),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "flying")
        self.assertFalse(episode.contact)

        recontact = replace(
            _sample(ut_s=1.06, clearance_m=-0.01, speed_m_s=0.5),
            angular_speed_rad_s=1.0,
        )
        update_episode(
            episode,
            recontact,
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "stabilizing")
        self.assertFalse(episode.done)
        self.assertEqual(episode.touchdown_count, 2)
        self.assertAlmostEqual(episode.touchdown["speed_m_s"], first_speed)

    def test_part_loss_during_descent_is_a_crash(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(
                ut_s=1.0, clearance_m=0.5, speed_m_s=0.5,
                part_count=20, leg_count=4,
            ),
            observation=_observation(),
            safety=SAFETY,
        )
        update_episode(
            episode,
            _sample(
                ut_s=1.02, clearance_m=0.4, speed_m_s=0.5,
                part_count=19, leg_count=4,
            ),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "crash")
        self.assertTrue(episode.done)
        self.assertTrue(episode.damage_detected)
        self.assertEqual(episode.damage_reason, "part_loss")

    def test_part_loss_after_crash_is_still_recorded(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(
                ut_s=1.0, clearance_m=0.5, speed_m_s=20.0,
                part_count=20, leg_count=4,
            ),
            observation=_observation(),
            safety=SAFETY,
        )
        update_episode(
            episode,
            _sample(
                ut_s=1.02, clearance_m=-0.01, speed_m_s=20.0,
                part_count=20, leg_count=4,
            ),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "crash")
        self.assertFalse(episode.damage_detected)
        update_episode(
            episode,
            _sample(
                ut_s=1.04, clearance_m=0.1, speed_m_s=0.5,
                part_count=9, leg_count=3,
            ),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "crash")
        self.assertTrue(episode.damage_detected)
        self.assertEqual(episode.damage_reason, "part_loss")

    def test_broken_leg_on_touchdown_is_a_crash(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(
                ut_s=1.0, clearance_m=0.5, speed_m_s=0.5,
                part_count=20, leg_count=4,
            ),
            observation=_observation(),
            safety=SAFETY,
        )
        update_episode(
            episode,
            _sample(
                ut_s=1.02, clearance_m=-0.01, speed_m_s=0.4,
                grounded_legs=3, part_count=20, leg_count=4, broken_legs=1,
            ),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertEqual(episode.status, "crash")
        self.assertTrue(episode.done)
        self.assertTrue(episode.damage_detected)
        self.assertEqual(episode.damage_reason, "broken_leg")

    def test_initial_broken_leg_is_a_crash(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(
                ut_s=1.0, clearance_m=0.5, speed_m_s=0.5,
                part_count=20, leg_count=4, broken_legs=1,
            ),
            observation=_observation(),
            safety=SAFETY,
        )
        self.assertEqual(episode.status, "crash")
        self.assertTrue(episode.done)
        self.assertEqual(episode.damage_reason, "broken_leg")

    def test_liftoff_clears_contact_and_tracks_new_airborne_sample(self):
        episode = initialize_episode(
            ut_s=1.0,
            sample=_sample(ut_s=1.0, clearance_m=-0.01, speed_m_s=0.5),
            observation=_observation(),
            safety=SAFETY,
        )
        self.assertTrue(episode.contact)
        update_episode(
            episode,
            _sample(ut_s=1.02, clearance_m=0.1, speed_m_s=0.5, situation="flying"),
            _observation(),
            dt_s=0.02,
            safety=SAFETY,
            horizon_s=90.0,
        )
        self.assertFalse(episode.contact)
        self.assertEqual(episode.status, "flying")
        self.assertIsNotNone(episode.last_airborne_sample)
        self.assertAlmostEqual(episode.last_airborne_sample.clearance_m, 0.1)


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

    def test_destroyed_situation_is_retained_in_damage_and_replay_info(self):
        destroyed = replace(self.flying, situation="destroyed")
        self.assertEqual(damage_reason(episode=None, sample=destroyed), "vessel_destroyed")
        episode = initialize_episode(destroyed.ut_s, destroyed, self.obs, self.safety)
        info = episode_info(episode, destroyed, 10., 10., 0, .1, 10., self.safety)
        self.assertTrue(episode.done)
        self.assertTrue(info["vessel_destroyed"])
        self.assertTrue(info["damage_detected"])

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
        self.assertEqual(info["damage_reason"], "broken_leg")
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
        self.assertTrue(episode.done)
        update_episode(episode, initial, self.obs, 0.0, self.safety, horizon_s=90.0)
        self.assertTrue(episode.done)
        self.assertEqual(episode.status, "crash")
        self.assertTrue(episode.damage_detected)
        self.assertEqual(episode.damage_reason, "broken_leg")


if __name__ == "__main__":
    unittest.main()
