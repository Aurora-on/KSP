"""Offline tests for the contact/leg analysis helpers."""

from __future__ import annotations

import unittest

from scripts.analyze_contact import analyze


def _tick(ut, altitude, offset=1.3, *, situation="flying", grounded=0, vz=-1.0):
    return {
        "ut_s": ut,
        "surface_altitude_m": altitude,
        "contact_clearance_offset_m": offset,
        "situation": situation,
        "grounded_legs": grounded,
        "leg_count": 4,
        "broken_legs": 0,
        "part_count": 46,
        "speed_m_s": abs(vz),
        "velocity_m_s": [0.0, 0.0, vz],
    }


class ContactAnalysisTests(unittest.TestCase):
    def test_grounded_leg_can_lead_clearance_crossing(self):
        report = {
            "records": [
                {
                    "tick_samples": [
                        _tick(1.00, 1.40),
                        _tick(1.02, 1.36, grounded=1, situation="landed", vz=-0.2),
                        _tick(1.04, 1.28, situation="landed", grounded=2, vz=-0.1),
                    ]
                }
            ]
        }
        summary = analyze(report)
        self.assertAlmostEqual(summary["first_grounded_leg"]["ut_s"], 1.02)
        self.assertAlmostEqual(summary["first_clearance_crossing"]["ut_s"], 1.04)
        self.assertEqual(summary["delays"]["reference"], "clearance_crossing")
        self.assertEqual(summary["delays"]["grounded_leg"]["ticks"], -1)
        self.assertEqual(summary["grounded_legs_peak"], 2)
        self.assertFalse(summary["first_contact"]["broken_legs"])

    def test_recontact_and_rebound_are_reported(self):
        report = {
            "records": [
                {
                    "tick_samples": [
                        _tick(1.00, 1.40),
                        _tick(1.02, 1.20, situation="landed", grounded=1),
                        _tick(1.04, 1.35, situation="flying", grounded=0, vz=0.3),
                        _tick(1.06, 1.20, situation="landed", grounded=1),
                    ]
                }
            ]
        }
        summary = analyze(report)
        self.assertEqual(summary["recontact_count"], 1)
        self.assertAlmostEqual(summary["max_rebound_clearance_m"], 0.04999999999999982)
        self.assertAlmostEqual(summary["max_rebound_vertical_speed_m_s"], 0.3)


if __name__ == "__main__":
    unittest.main()
