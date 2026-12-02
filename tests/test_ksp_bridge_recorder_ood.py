"""Offline integration contracts. Use the existing in-process kRPC transport."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ksp_env import ConfigurationError, InitialState, KSPEnv, ResetError, TickError
from ksp_env.gym_bridge import KSPVectorEnv
from ksp_env.ood import KSPPerturbation, OODSpec
from ksp_env.recorder import KSPRecorder

import test_ksp_env as fixtures


class HeldResetTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.StepSequencingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.env, self.conn = fixture.make_env(nominal=True)
        self.conn.space_center.load = lambda name: setattr(
            self.conn.krpc, "game_state_loads", self.conn.krpc.game_state_loads + 1
        )
        self.vessel = self.conn.space_center.active_vessel
        self.state = InitialState(clearance_m=100., position_m=(0., 0., 100.), velocity_m_s=(0., 0., -5.),
                                  body_z_direction=(0., 0., 1.), roll_deg=0., angular_velocity_rad_s=(0., 0., 0.))

    def test_runtime_envelope_and_residuals_follow_first_held_observation(self):
        bridge = KSPVectorEnv(self.env)
        self.addCleanup(bridge.close)
        def advance_to_hold():
            self.conn.space_center._ut += .02
            self.vessel.surface_altitude = 99.
        with patch.object(self.conn.krpc, "hold_tick", side_effect=advance_to_hold):
            obs, info = bridge.reset(save_name="base", initial_state=self.state)
        self.assertEqual(obs[2], 99.)
        self.assertAlmostEqual(info["reset_ut_s"] - info["ut_s"], .02)
        self.assertEqual(info["requested_initial_state"]["clearance_m"], 100.)
        self.assertTrue(info["initial_state_check"]["within_envelope"])
        self.assertEqual(info["initial_state_check"]["residuals"]["clearance_m"], -1.)
        with patch.object(self.conn.krpc, "hold_tick", side_effect=lambda: setattr(self.vessel, "surface_altitude", 79.)):
            with self.assertRaisesRegex(ResetError, "clearance"):
                bridge.reset(save_name="base", initial_state=self.state)
        self.assertFalse(self.env._session_active)
        self.assertEqual(self.conn.krpc.completed_ticks, 0)

    def test_named_save_reports_out_of_envelope_for_diagnostics(self):
        diagnostic = KSPVectorEnv(self.env)
        self.addCleanup(diagnostic.close)
        _, info = diagnostic.reset(save_name="low-save")
        self.assertIsNone(info["requested_initial_state"])
        self.assertFalse(info["initial_state_check"]["within_envelope"])

    def test_named_save_can_require_envelope_acceptance(self):
        task = KSPVectorEnv(self.env, require_initial_envelope=True)
        self.addCleanup(task.close)
        with self.assertRaisesRegex(ResetError, "clearance"):
            task.reset(save_name="low-save")
        self.assertFalse(self.env._session_active)
        self.assertEqual(self.conn.krpc.completed_ticks, 0)


class RecorderIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("mun_agent") and importlib.util.find_spec("numpy"),
                         "requires replay extras")
    def test_complete_attempts_and_partial_failure(self):
        from mun_agent.dataset import load_dataset, load_ksp_dataset
        from mun_agent.replay import Replay
        fixture = fixtures.StepSequencingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        original, conn = fixture.make_env(stable_window_s=.1)
        env = KSPEnv(original.config, connection=conn, enable_reward=True)
        bridge = KSPVectorEnv(env, rcs_axis_signs=(1, -1, 1))
        self.addCleanup(bridge.close)
        vessel = conn.space_center.active_vessel
        def load(name):
            conn.krpc.game_state_loads += 1
            vessel.situation = fixtures._EnumValue("flying")
        conn.space_center.load = load
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture"
            recorder = KSPRecorder(path, split="validation", craft="fake", save_name="base")
            for index, speed in enumerate((1., 5., 1.)):
                vessel.velocity = lambda frame, v=speed: (0., 0., -v)
                obs, info = bridge.reset(save_name="base")
                recorder.start_episode(index, obs, info, contact=info["contact"])
                def step():
                    obs, reward, term, trunc, info = bridge.step((1.2, 0., 0.3, 0.))
                    expected = (1., 0., -0.3, 0.) if info["action_applied"] else (0., 0., 0., 0.)
                    self.assertEqual(info["applied_action"], expected)
                    if not info["action_applied"]:
                        self.assertTrue(term or trunc)
                        self.assertEqual(info["dt_s"], 0.)
                    recorder.record_step(info["applied_action"], obs, reward, term, trunc, info["dt_s"], info)
                    return info
                flying = step()
                if index == 2:
                    with patch.object(conn.krpc, "next_tick", side_effect=RuntimeError("lost tick")):
                        with self.assertRaises(TickError) as ctx:
                            step()
                    recorder.record_infrastructure_error(index, ctx.exception, last_valid_ut_s=flying["ut_end_s"])
                else:
                    vessel.situation = fixtures._EnumValue("landed")
                    final = step()
                    if final["status"] == "stabilizing":
                        final = step()
                    if index == 1:
                        self.assertFalse(final["action_applied"])
                    recorder.finish_episode(final)
                self.assertFalse(env._session_active)
            metadata = recorder.finalize()
            self.assertEqual(metadata["status_counts"], {"safe_landing": 1, "crash": 1})
            self.assertEqual(metadata["infrastructure_error_count"], 1)
            self.assertEqual(metadata["env_steps"], sum(map(len, Replay.load(path/"replay.npz").episodes)))
            self.assertEqual(load_dataset(path)[1], metadata)
            replay, meta = load_ksp_dataset(path, expected_split="validation")
            self.assertTrue(all(ep.contact[-1] and not ep.contact[0] for ep in replay.episodes))
            self.assertTrue(meta["episode_provenance"][1]["in_target"])
            self.assertFalse(meta["episode_provenance"][1]["safe_in_target"])
            failure = json.loads((path/"infrastructure_failures.jsonl").read_text())
            self.assertEqual(failure["error_type"], "tick_timeout")
            self.assertEqual(failure["tick_sample_count"], len(flying["tick_samples"]) + 1)
            self.assertAlmostEqual(failure["last_valid_ut_s"], flying["ut_end_s"])
            self.assertEqual(replay.episodes[1].action[-1].tolist(), [0.] * 4)
            self.assertEqual(sum(r["in_target"] for r in meta["episode_provenance"]), 2)
            self.assertEqual(sum(r["safe_in_target"] for r in meta["episode_provenance"]), 1)
            raw = list(map(json.loads, (path/"raw_episodes.jsonl").read_text().splitlines()))
            self.assertEqual(len(raw), 2)
            self.assertTrue(raw[0]["steps"][0]["tick_samples"])
            self.assertIn("reward_terms", raw[0]["steps"][0])
            from mun_agent.backends import MockKSPBackend, StartSpec, evaluate_backend_policy
            from mun_lander.state import LanderState
            starts = []
            for episode, row in zip(replay.episodes, meta["episode_provenance"], strict=True):
                pos, vel, quat, rate, fuel = (episode.obs[0, :3], episode.obs[0, 3:6], episode.obs[0, 6:10],
                                              episode.obs[0, 10:13], episode.obs[0, 13])
                initial = LanderState(pos, vel, quat, rate, float(fuel)).to_dict()
                starts.append(StartSpec(str(row["episode_id"]), initial_state=initial))
            backend = MockKSPBackend(reset_drift_std=0., fail_on_attempts={0: "reset_failure"})
            self.addCleanup(backend.close)
            result = evaluate_backend_policy(backend, starts, lambda obs: (0., 0., 0., 0.))
            self.assertEqual(len(result["episodes"]), 2)
            self.assertEqual(result["infrastructure_error_count"], 1)
            with self.assertRaises(ValueError):
                load_ksp_dataset(path, expected_split="test")
            meta["status_counts"]["timeout"] = 1
            (path/"collection.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                load_ksp_dataset(path)


class PerturbationTests(unittest.TestCase):
    def test_scalar_settings_restored_on_success_and_exception(self):
        engines = [SimpleNamespace(active=True, thrust_limit=90.),
                   SimpleNamespace(active=False, thrust_limit=30.)]
        vessel = SimpleNamespace(parts=SimpleNamespace(engines=engines))
        conn = SimpleNamespace(debug=SimpleNamespace(gravity_multiplier=.8),
                               space_center=SimpleNamespace(active_vessel=vessel))
        for fail in (False, True):
            for axis in ("gravity", "thrust"):
                try:
                    with KSPPerturbation(conn, OODSpec(axis, .5)):
                        if axis == "thrust":
                            self.assertEqual([e.thrust_limit for e in engines], [45., 30.])
                        else:
                            self.assertEqual(conn.debug.gravity_multiplier, .4)
                        if fail:
                            raise RuntimeError("interrupted")
                except RuntimeError:
                    if not fail:
                        raise
                self.assertEqual(conn.debug.gravity_multiplier, .8)
                self.assertEqual([e.thrust_limit for e in engines], [90., 30.])

    def test_prebuilt_variants_restore_named_base(self):
        for axis in ("mass", "inertia"):
            with self.assertRaises(ConfigurationError):
                OODSpec(axis, 2.)
            loads = []
            env = SimpleNamespace(config=SimpleNamespace(raw={"scenario": {"save_name": "base"}}),
                                  reset=lambda *, save_name: loads.append(save_name))
            with KSPPerturbation(env, OODSpec(axis, 2., save_name="variant")):
                self.assertEqual(loads, ["variant"])
            self.assertEqual(loads, ["variant", "base"])
            env.last_reset_save_name = "operator-selected-base"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with KSPPerturbation(env, OODSpec(axis, 2., save_name="variant")):
                    raise RuntimeError("interrupted")
            self.assertEqual(loads[-2:], ["variant", "operator-selected-base"])

            conn = SimpleNamespace(space_center=SimpleNamespace(load=loads.append))
            with KSPPerturbation(conn, OODSpec(axis, 2., "variant"), base_save_name="raw-base"):
                self.assertEqual(loads[-1], "variant")
            self.assertEqual(loads[-1], "raw-base")

    def test_thrust_requires_an_active_engine(self):
        engine = SimpleNamespace(active=False, thrust_limit=30.)
        vessel = SimpleNamespace(parts=SimpleNamespace(engines=[engine]))
        conn = SimpleNamespace(space_center=SimpleNamespace(active_vessel=vessel))
        with self.assertRaises(ConfigurationError):
            with KSPPerturbation(conn, OODSpec("thrust", .5)):
                self.fail("thrust perturbation requires an active engine")
        self.assertEqual(engine.thrust_limit, 30.)
