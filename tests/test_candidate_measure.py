"""Offline tests for the candidate-scene measurement helpers."""

from __future__ import annotations

import importlib.util
import io
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "measure_candidate.py"


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "measure_candidate", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load measure_candidate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MEASURE = _load_script()


class PlaneFitTests(unittest.TestCase):
    def test_recovers_a_known_plane(self):
        rows = [
            {
                "north_m": float(north),
                "east_m": float(east),
                "height_m": 0.5 * north + 0.2 * east + 3.0,
                "valid": True,
            }
            for north in (-2, 0, 2)
            for east in (-2, 0, 2)
        ]
        result = MEASURE.fit_plane(rows)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["gradient_north"], 0.5)
        self.assertAlmostEqual(result["gradient_east"], 0.2)
        self.assertAlmostEqual(result["height_at_target_m"], 3.0)
        self.assertAlmostEqual(
            result["slope_deg"],
            math.degrees(math.atan(math.hypot(0.5, 0.2))),
        )
        self.assertEqual(result["samples_used"], 9)

    def test_ignores_invalid_samples(self):
        rows = [
            {
                "north_m": 0.0,
                "east_m": 0.0,
                "height_m": 999.0,
                "valid": False,
            },
            {
                "north_m": -1.0,
                "east_m": 0.0,
                "height_m": 1.0,
                "valid": True,
            },
            {
                "north_m": 1.0,
                "east_m": 0.0,
                "height_m": 1.0,
                "valid": True,
            },
            {
                "north_m": 0.0,
                "east_m": -1.0,
                "height_m": 1.0,
                "valid": True,
            },
            {
                "north_m": 0.0,
                "east_m": 1.0,
                "height_m": 1.0,
                "valid": True,
            },
        ]
        result = MEASURE.fit_plane(rows)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["height_at_target_m"], 1.0)
        self.assertAlmostEqual(result["slope_deg"], 0.0)
        self.assertEqual(result["samples_used"], 4)


class ResourceSummaryTests(unittest.TestCase):
    def test_aggregates_duplicate_resource_parts(self):
        vessel = SimpleNamespace(
            resources=SimpleNamespace(
                all=[
                    SimpleNamespace(name="LiquidFuel", amount=10.0, max=20.0, density=5.0),
                    SimpleNamespace(name="LiquidFuel", amount=5.0, max=10.0, density=5.0),
                    SimpleNamespace(name="Oxidizer", amount=4.0, max=8.0, density=5.0),
                ]
            )
        )
        rows = {row["name"]: row for row in MEASURE.resource_summary(vessel)}
        self.assertEqual(rows["LiquidFuel"]["amount"], 15.0)
        self.assertEqual(rows["LiquidFuel"]["max"], 30.0)
        self.assertEqual(rows["LiquidFuel"]["mass_kg"], 75.0)
        self.assertEqual(rows["Oxidizer"]["mass_kg"], 20.0)


class CapabilityMeasurementTests(unittest.TestCase):
    def test_named_measurement_waits_for_load_then_pauses_and_preserves_saved_controls(self):
        control = SimpleNamespace(throttle=0.4, rcs=True, pitch=0.25)
        vessel = SimpleNamespace(control=control)
        server = SimpleNamespace(game_state_loads=0, game_scene="space_center", paused=False,
                                 release_tick=lambda: None)
        space = SimpleNamespace(active_vessel=None)
        conn = SimpleNamespace(krpc=server, space_center=space, close=Mock())
        env = MEASURE.KSPEnv(SimpleNamespace(raw={}), connection=conn)

        space.load = Mock()

        def finish_load(_delay):
            space.load.assert_called_once_with("Apollo")
            self.assertFalse(server.paused)
            server.game_state_loads += 1
            server.game_scene = "flight"
            space.active_vessel = vessel

        def measure(adapter, **kwargs):
            self.assertTrue(server.paused)
            actual = adapter.connection.space_center.active_vessel.control
            self.assertEqual(vars(actual), {"throttle": 0.4, "rcs": True, "pitch": 0.25})
            return {
                "target": {"terrain": {"fit": None}, "latitude_deg": 0., "longitude_deg": 0.,
                           "target_altitude_m": 0., "vessel_surface_altitude_m": 20.},
                "vessel": {"name": "Apollo", "situation": "flying", "wet_mass_kg": 10.,
                           "dry_mass_kg": 9., "resource_mass_kg": 1., "resources": [],
                           "active_propellant_mass_kg": 1., "configured_main_engine_fuel_mass_kg": 1.,
                           "engines": {"active_count": 1, "active_max_thrust_n": 1000.,
                                       "active_propellants": ["LiquidFuel"]}},
                "warnings": [],
            }

        with (patch.object(MEASURE.KSPEnv, "from_config", return_value=env),
              patch("ksp_env.env.time.sleep", side_effect=finish_load),
              patch.object(MEASURE, "build_report", side_effect=measure) as report,
              patch.object(MEASURE.sys, "argv", ["measure_candidate.py", "--save-name", "Apollo"]),
              redirect_stdout(io.StringIO())):
            self.assertEqual(MEASURE.main(), 0)
        report.assert_called_once()
        conn.close.assert_called_once()

    def test_task_inertia_leg_geometry_and_optional_torque(self):
        leg = SimpleNamespace(deployed=True, state="deployed", part=SimpleNamespace(
            name="leg", bounding_box=lambda frame: ((-1., -2., -3.), (1., 1., 3.))))
        vessel = SimpleNamespace(inertia_tensor=(1., .1, 0., .1, 2., 0., 0., 0., 3.),
                                 parts=SimpleNamespace(legs=[leg]), reference_frame="body",
                                 control=SimpleNamespace(gear=True),
                                 available_torque=((5., 6., 7.), (-4., -3., -2.)))
        env = SimpleNamespace(_body_to_task_reflection=lambda: ((1,0,0),(0,0,1),(0,1,0)),
                              _kinematics=lambda v: {"contact_clearance_offset_m": 1.8})
        result = MEASURE.craft_measurements(env, vessel, [{"name":"LiquidFuel","mass_kg":4.},
                                               {"name":"MonoPropellant","mass_kg":2.}], ["LiquidFuel"])
        self.assertEqual(result["moment_of_inertia_task_body_kg_m2"], [1., 3., 2.])
        self.assertEqual(result["legs"]["count"], 1)
        self.assertTrue(result["legs"]["items"][0]["deployed"])
        self.assertEqual(result["legs"]["items"][0]["bounding_box"][0], [-1., -2., -3.])
        self.assertEqual(result["legs"]["contact_clearance_offset_m"], 1.8)
        self.assertTrue(result["legs"]["gear"])
        self.assertEqual(result["available_torque_ksp_n_m"][1], [-4., -3., -2.])
        self.assertIsNone(result["available_rcs_torque_ksp_n_m"])
        self.assertEqual(result["monopropellant_mass_kg"], 2.)
        self.assertEqual(result["non_main_resource_mass_kg"], 2.)


if __name__ == "__main__":
    unittest.main()
