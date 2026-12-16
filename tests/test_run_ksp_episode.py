"""Run the single-episode CLI offline, substituting only its KSP connection."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ksp_env.contracts import KSPConnectionError, Observation, ResetError, ResetInfo, StepResult
from scripts import run_ksp_episode as cli


class SingleEpisodeCliTests(unittest.TestCase):
    def test_asset_profile_selects_variant_save_and_required_vessel(self):
        config, asset = cli.apollo_profile(asset_name="ood_I")
        self.assertEqual(config.raw["scenario"]["save_name"], asset["save_name"])
        self.assertEqual(config.raw["scenario"]["required_vessel_name"], asset["vessel_name"])
        with self.assertRaises(ValueError):
            cli.apollo_profile(asset_name="missing")

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "recording"
        self.env = Mock(spec=cli.KSPEnv)
        self.env.config = SimpleNamespace(raw={"scenario": {"craft": "different-configured-craft"}})
        self.obs = Observation((0., 0., 1.), (0., 0., -1.), (0., 0., 0., 1.), (0., 0., 0.), 50.)
        self.env.reset.return_value = (self.obs, ResetInfo("base", 20., 1, "flight", "observed-craft"))
        self.env.control_session.return_value = nullcontext()
        self.env.observe_episode_start.return_value = (self.obs, 20.1, False)
        self.end = StepResult(replace(self.obs, position_m=(0., 0., 0.)), reward=99., terminated=True,
                              info=dict(status="safe_landing", contact=True, in_target=True,
                                        dt_s=.1, ut_end_s=20.2, landing_error_m=0., main_fuel_used_kg=0.,
                                        rcs_fuel_used_kg=0., total_fuel_used_kg=0.))
        self.env.step.return_value = self.end

    def run_cli(self, *options):
        argv = ["run_ksp_episode", "--config", "offline.toml", "--controller", "zero",
                "--save-name", "base", "--split", "test", "--record-dir", str(self.output), *options]
        with (patch("sys.argv", argv), redirect_stdout(StringIO()) as output,
              patch.object(cli.KSPEnv, "from_config", return_value=self.env) as create):
            try:
                cli.main()
            finally:
                create.assert_called_once_with("offline.toml", enable_reward=True)
                self.env.close.assert_called_once()
        return json.loads(output.getvalue())

    @unittest.skipUnless(find_spec("numpy"), "recorder requires NumPy")
    def test_cli_publishes_completed_episode_using_actual_reset_vessel(self):
        import numpy as np
        result = self.run_cli("--max-steps", "1")
        self.assertEqual(result, {"status": "safe_landing", "steps": 1, "in_target": True})
        self.env.reset.assert_called_once_with(initial_state=None, save_name="base")
        self.assertEqual(self.env.step.call_args.args[0].as_simulator_vector(), (0., 0., 0., 0.))
        meta = json.loads((self.output / "collection.json").read_text())
        self.assertEqual((meta["craft"], meta["save_name"], meta["split"]), ("observed-craft", "base", "test"))
        self.assertEqual((meta["episodes"], meta["env_steps"], meta["infrastructure_error_count"]), (1, 1, 0))
        self.assertEqual(meta["status_counts"], {"safe_landing": 1})
        self.assertEqual(meta["episode_provenance"][0]["reset_ut_s"], 20.1)
        with np.load(self.output / "replay.npz", allow_pickle=False) as replay:
            self.assertEqual(replay["lengths"].tolist(), [1])
            self.assertEqual(replay["contact"].tolist(), [False, True])
            self.assertEqual(replay["reward"].tolist(), [99.])
        self.assertEqual((self.output / "infrastructure_failures.jsonl").read_text(), "")

    @unittest.skipUnless(find_spec("numpy"), "publishing an empty replay requires NumPy")
    def test_cli_records_connection_and_reset_failures_as_unverified(self):
        import numpy as np
        parent = self.output.parent
        for stage, kind in (("connect", KSPConnectionError), ("reset", ResetError)):
            with self.subTest(stage=stage):
                self.output = parent / stage
                self.env.reset_mock(side_effect=True)
                getattr(self.env, stage).side_effect = kind("offline fault")
                with self.assertRaises(kind):
                    self.run_cli()
                meta = json.loads((self.output / "collection.json").read_text())
                self.assertEqual(meta["craft"], "unverified")
                self.assertEqual(meta["status_counts"], {})
                self.assertEqual(meta["episode_provenance"], [])
                self.assertEqual((meta["episodes"], meta["env_steps"], meta["infrastructure_error_count"]), (0, 0, 1))
                failures = (self.output / "infrastructure_failures.jsonl").read_text().splitlines()
                self.assertEqual(len(failures), 1)
                self.assertEqual(json.loads(failures[0]), dict(attempt_id=0, error_type=kind.error_type,
                                                               message="offline fault", last_valid_ut_s=None,
                                                               tick_sample_count=0))
                with np.load(self.output / "replay.npz", allow_pickle=False) as replay:
                    self.assertEqual(replay["lengths"].size, 0)
                self.env.step.assert_not_called()

    def test_operator_step_limit_publishes_no_terminal_outcome(self):
        info = dict(self.end.info, status="flying", contact=False)
        self.env.step.return_value = replace(self.end, terminated=False, info=info, reward=-.1)
        with self.assertRaisesRegex(RuntimeError, "operator step limit"):
            self.run_cli("--max-steps", "1")
        self.env.step.assert_called_once()
        self.assertFalse((self.output / "collection.json").exists())
        self.assertFalse((self.output / "replay.npz").exists())


class RecordedContactTraceTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "replay readback requires NumPy")
    def test_recorded_apollo_clearance_crossing_reaches_replay_before_rebound(self):
        import numpy as np
        from test_ksp_env import _EnumValue, _FakeConnection

        # Measured KSP free-fall trace in docs/validation.md. Drive only the
        # transport fixture; run the actual held-frame runner, reward and recorder.
        clearance = (0.785, 0.371, -0.005, -0.400, -0.022)
        vertical_speed = (-19.698, -19.730, -19.762, -19.789, 3.179)
        config, asset = cli.apollo_profile()
        conn = _FakeConnection()
        vessel = conn.space_center.active_vessel
        vessel.name, vessel.orbit.body.name = asset["vessel_name"], "Mun"
        vessel.parts.legs[0].part = SimpleNamespace(
            bounding_box=lambda frame: ((0., -1., 0.), (0., 0., 0.))
        )
        conn.space_center._ut = 411.58
        conn.space_center.load = lambda name: setattr(conn.krpc, "game_state_loads", 2)

        def apply_tick(i):
            vessel.surface_altitude = clearance[i] + 1.0
            vessel.velocity = lambda frame: (vertical_speed[i], 0., 0.)
            vessel.situation = _EnumValue("landed" if i == 4 else "sub_orbital")
            vessel.parts.legs[0].is_grounded = i == 4

        apply_tick(0)
        conn.krpc.after_tick = apply_tick
        env = cli.KSPEnv(config, connection=conn, enable_reward=True)
        if find_spec("krpc") is None:
            module = SimpleNamespace(ControlInputMode=SimpleNamespace(override=1))
            self.enterContext(patch.dict("sys.modules", {"krpc.services.spacecenter": module}))
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "recording"
            recorder = cli.KSPRecorder(dest, split="validation", save_name="trace", craft="apollo")
            recorder.metadata["backend_source"] = "fake_krpc"
            result = cli.run_episode(cli.KSPVectorEnv(env), lambda _: (0., 0., 0., 0.),
                                     save_name="trace", max_steps=1, recorder=recorder)
            self.assertEqual(result["status"], "crash")
            self.assertEqual(conn.krpc.completed_ticks, 2)
            meta = json.loads((dest / "collection.json").read_text())
            event = meta["episode_provenance"][0]["touchdown"]
            self.assertAlmostEqual(event["preimpact_ut_s"], 411.60)
            self.assertAlmostEqual(event["contact_ut_s"], 411.62)
            self.assertAlmostEqual(event["preimpact_clearance_m"], 0.371)
            self.assertAlmostEqual(event["clearance_m"], -0.005)
            self.assertAlmostEqual(event["speed_m_s"], 19.730)
            raw = json.loads((dest / "raw_episodes.jsonl").read_text())["steps"][0]
            self.assertEqual(raw["touchdown"], event)
            self.assertEqual(raw["tick_samples"][-1]["situation"], "sub_orbital")
            self.assertEqual(raw["tick_samples"][-1]["grounded_legs"], 0)
            with np.load(dest / "replay.npz", allow_pickle=False) as replay:
                self.assertEqual(replay["contact"].tolist(), [False, True])
                self.assertTrue(replay["terminated"][0])
                self.assertAlmostEqual(replay["obs"][-1, 2], 0.)
                self.assertAlmostEqual(replay["reward"][0], raw["reward"], places=4)
                self.assertLess(raw["reward"], 0.)
