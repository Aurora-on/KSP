"""Validate the local KSP base-asset manifest without reading game files."""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "configs" / "ksp_assets.toml"


class KSPAssetManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with MANIFEST.open("rb") as handle:
            cls.manifest = tomllib.load(handle)

    def test_candidate_bases_and_ood_variants_are_declared(self):
        self.assertEqual(self.manifest["selected_base"], "apollo")
        bases = self.manifest["base"]
        self.assertEqual(set(bases), {"two_stage", "apollo", "ood_I", "ood_W"})
        for name, base in bases.items():
            with self.subTest(base=name):
                self.assertTrue(base["save_name"])
                self.assertTrue(base["vessel_name"])
                self.assertRegex(base["save_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(base["legs"], {"count": 4, "deployed": True})
                self.assertTrue(base["gear"])
                if name in {"ood_I", "ood_W"}:
                    self.assertFalse(base["fill_resources"])
                    self.assertRegex(base["source_save_sha256"], r"^[0-9a-f]{64}$")
                    self.assertNotEqual(base["save_name"], base["source_save_name"])
                else:
                    self.assertTrue(base.get("fill_resources", True))

    def test_reset_pilot_is_recorded(self):
        pilot = self.manifest["reset_pilot"]
        self.assertEqual(pilot["seed"], 33)
        self.assertEqual(pilot["count"], 5)
        self.assertTrue(pilot["runtime_states"])
        self.assertFalse(pilot["fixed_bank_generated"])

    def test_low_altitude_fixture_is_recorded(self):
        fixture = self.manifest["low_altitude_test"]
        self.assertEqual(fixture["save_name"], "Mun landing-apollo-low-20m-probe")
        self.assertLess(fixture["observed_after_load_clearance_m"], 20.0)
        self.assertLess(fixture["observed_after_load_velocity_m_s"][2], 0.0)
        self.assertGreater(fixture["observed_after_load_main_engine_fuel_kg"], 0.0)

    def test_game_files_are_not_marked_as_tracked(self):
        self.assertFalse(self.manifest["saves_are_committed"])
        self.assertEqual(self.manifest["status"], "local_asset_manifest")
        for base in self.manifest["base"].values():
            self.assertFalse(base["save_name"].endswith(".sfs"))


if __name__ == "__main__":
    unittest.main()
