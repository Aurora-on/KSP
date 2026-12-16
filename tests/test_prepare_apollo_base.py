"""Exercise candidate preparation through the KSP adapter without a game connection."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_ksp_env import _FakeConnection
from ksp_env import KSPEnv
from scripts.prepare_apollo_base import prepare
from scripts.run_ksp_episode import apollo_profile


class PrepareApolloBaseTests(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec("krpc") is None:
            module = SimpleNamespace(ControlInputMode=SimpleNamespace(override=1))
            self.enterContext(patch.dict(sys.modules, {"krpc.services.spacecenter": module}))
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.directory / "persistent.sfs").write_bytes(b"campaign")
        config, self.asset = apollo_profile()
        self.conn = _FakeConnection()
        self.env = KSPEnv(config, connection=self.conn)
        self.addCleanup(self.env.close)
        self.sc = self.conn.space_center
        self.sc.save_dir = self.directory
        self.sc.load = lambda name: setattr(self.conn.krpc, "game_state_loads", self.conn.krpc.game_state_loads + 1)
        self.vessel = self.sc.active_vessel
        self.vessel.orbit.body.name = "Mun"
        self.vessel.name = self.asset["vessel_name"]
        self.vessel.control.gear = True
        self.vessel.parts.legs = [SimpleNamespace(deployed=True, state=SimpleNamespace(name="deployed")) for _ in range(4)]
        self.vessel.parts.engines = [SimpleNamespace(active=True, max_vacuum_thrust=60000)]
        self.vessel.resources.all = [
            SimpleNamespace(name=name, density=density, max=units, amount=units)
            for name, density, units in [("LiquidFuel", 5., 153.), ("Oxidizer", 5., 187.), ("MonoPropellant", 4., 90.)]
        ]

    def run_prepare(self, name="Recovered Apollo"):
        return prepare(self.env, self.asset, save_dir=self.directory, save_name=name)

    def test_creates_verified_new_name_with_actual_readback(self):
        original = self.directory / (self.asset["save_name"] + ".sfs")
        original.write_bytes(b"original")
        result = self.run_prepare()
        dest = self.directory / "Recovered Apollo.sfs"
        self.assertEqual(result["save_sha256"], hashlib.sha256(dest.read_bytes()).hexdigest())
        self.assertTrue(result["verified"])
        self.assertEqual(result["observed"]["main_engine_fuel"], 1700)
        self.assertEqual(result["requested"]["position_m"], self.asset["requested_position_m"])
        self.assertEqual(result["craft"]["resource_capacities_kg"]["MonoPropellant"], 360)
        self.assertFalse(result["initial_state_check"]["checks"]["velocity_z"])
        self.assertEqual(self.conn.krpc.game_state_loads, 2)
        self.assertTrue(self.conn.krpc.paused)
        self.assertEqual(original.read_bytes(), b"original")
        self.assertEqual(set(self.directory.iterdir()), {original, dest, self.directory / "persistent.sfs"})
        self.assertNotIn(result["save_name"], self.sc.saved)

    def test_rejects_wrong_body_craft_or_hardware_before_any_write(self):
        mutations = [
            (self.vessel.orbit.body, "name", "Kerbin"), (self.vessel, "name", "other"),
            (self.vessel.control, "gear", False), (self.vessel.parts, "legs", []),
            (self.vessel.parts.legs[0], "deployed", False),
            (self.vessel.parts.legs[0].state, "name", "broken"),
            (self.vessel.parts.engines[0], "active", False),
            (self.vessel.parts.engines[0], "max_vacuum_thrust", 9000),
            (self.vessel.parts, "engines", self.vessel.parts.engines * 2),
            (self.vessel.resources.all[1], "max", 180), (self.vessel.resources.all[2], "max", 3),
        ]
        for obj, field, value in mutations:
            with self.subTest(field=field, value=value), patch.object(obj, field, value):
                with self.assertRaises(ValueError):
                    self.run_prepare()
                self.assertFalse(self.conn.debug.calls)
                self.assertFalse(self.sc.saved)

    def test_variant_preserves_resources_and_uses_variant_capacity(self):
        config, asset = apollo_profile(asset_name="ood_I")
        self.vessel.name = asset["vessel_name"]
        self.vessel.resources.all = [
            SimpleNamespace(name="LiquidFuel", density=5., max=192.6, amount=153.),
            SimpleNamespace(name="Oxidizer", density=5., max=235.4, amount=187.),
            SimpleNamespace(name="MonoPropellant", density=4., max=90., amount=90.),
        ]
        env = KSPEnv(config, connection=self.conn)
        self.addCleanup(env.close)
        result = prepare(env, asset, save_dir=self.directory, save_name="OOD I descent")
        self.assertEqual(result["craft"]["vessel"], "阿卡佩罗-登录器-I")
        self.assertEqual(result["craft"]["resource_capacities_kg"]["LiquidFuel"], 963.)
        self.assertEqual(result["craft"]["resource_capacities_kg"]["Oxidizer"], 1177.)
        self.assertNotIn(("fill_all_resources",), self.conn.debug.calls)
        self.assertIn(("position", (120.0, 0.0, 0.0)), self.conn.debug.calls)

    def test_protects_reserved_existing_and_path_like_names(self):
        dest = self.directory / "Taken.sfs"
        dest.write_bytes(b"user data")
        for name in ["Taken", self.asset["save_name"], "persistent", "QUICKSAVE", "../other", "bad\\path", "CON", "x.sfs"]:
            with self.subTest(name=name), self.assertRaises((ValueError, FileExistsError)):
                self.run_prepare(name)
        self.assertEqual(dest.read_bytes(), b"user data")
        self.assertFalse(self.sc.saved)

    def test_wrong_campaign_does_not_write_requested_name_in_either_directory(self):
        actual = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sc.save_dir = actual
        existing = actual / "Recovered Apollo.sfs"
        existing.write_bytes(b"other campaign")
        with self.assertRaisesRegex(ValueError, "active campaign"):
            self.run_prepare()
        self.assertEqual(existing.read_bytes(), b"other campaign")
        self.assertFalse((self.directory / existing.name).exists())

    def test_concurrent_creator_keeps_their_own_file(self):
        destination = self.directory / "Recovered Apollo.sfs"
        def create_competing_save(name):
            self.conn.krpc.game_state_loads += 1
            destination.write_bytes(b"competing save")
        self.sc.load = create_competing_save
        with self.assertRaises(FileExistsError):
            self.run_prepare()
        self.assertEqual(destination.read_bytes(), b"competing save")

    def test_changed_staging_bytes_rejected(self):
        def tamper_with_save(name):
            self.conn.krpc.game_state_loads += 1
            (self.directory / f"{name}.sfs").write_bytes(b"changed")
        self.sc.load = tamper_with_save
        with self.assertRaisesRegex(ValueError, "save changed"):
            self.run_prepare()
        self.assertEqual(list(self.directory.iterdir()), [self.directory / "persistent.sfs"])

    def test_reloaded_orbit_instead_of_near_target_position_is_rejected(self):
        def load_orbit(name):
            self.conn.krpc.game_state_loads += 1
            self.vessel.surface_altitude = 30000
            self.vessel.position = lambda frame: (30000, 0, 0)
        self.sc.load = load_orbit
        with self.assertRaisesRegex(ValueError, "target area"):
            self.run_prepare()
        self.assertEqual(list(self.directory.iterdir()), [self.directory / "persistent.sfs"])

    def test_reloaded_vessel_must_still_pass_identity_checks(self):
        def load_wrong_vessel(name):
            self.conn.krpc.game_state_loads += 1
            self.vessel.name = "another craft"
        self.sc.load = load_wrong_vessel
        with self.assertRaisesRegex(ValueError, "another craft"):
            self.run_prepare()
        self.assertEqual(list(self.directory.iterdir()), [self.directory / "persistent.sfs"])


if __name__ == "__main__":
    unittest.main()
