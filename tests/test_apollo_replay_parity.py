"""Exercise measured game-time alignment, event exclusion and provenance without KSP."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    from mun_agent.backends import MockKSPBackend, StartSpec
    from mun_lander import SimConfig, LanderEnv
except ImportError as exc:
    raise unittest.SkipTest(f"replay parity dependencies unavailable: {exc}") from exc

from ksp_env.recorder import KSPRecorder
from scripts.compare_apollo_replay import _predict, compare


def record_mock(dest):
    config = replace(SimConfig.load_default(), max_time=.8)
    env = MockKSPBackend(config, reset_drift_std=0., action_delay_steps=0, seed=15)
    recorder = KSPRecorder(dest, split="validation", craft="apollo-mock", save_name="mock-15")
    recorder.metadata["backend_source"] = "mock_ksp"
    try:
        obs, reset = env.reset(StartSpec("fixture", reset_seed=15))
        ut = 411.
        recorder.start_episode(0, obs, dict(reset, reset_ut_s=ut))
        for i in range(8):
            # Test irregular control intervals; holding every command for 0.1 s gives a wrong result.
            env.env.config = replace(config, control_dt=(.08, .12)[i % 2])
            action = np.array([.1+.05*i, .1, .01*i, -.1])
            obs, reward, terminated, truncated, step = env.step(action)
            start, ut = ut, ut+step["dt"]
            info = dict(status=step["status"], ut_start_s=start, ut_end_s=ut, contact=step["contact"],
                        touchdown_count=step["touchdown_count"], applied_action=step["applied_action"].tolist(),
                        in_target=step.get("in_target", False), landing_error_m=step.get("landing_error"),
                        main_fuel_used_kg=step["main_fuel_used"], rcs_fuel_used_kg=step["rcs_fuel_used"],
                        total_fuel_used_kg=step["total_fuel_used"])
            recorder.record_step(action, obs, reward, terminated, truncated, step["dt"], info)
        recorder.finish_episode(info)
        recorder.finalize()
    finally:
        env.close()


class ApolloReplayComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.dest = Path(tmp) / "mock"
        record_mock(self.dest)

    def test_matches_airborne_variable_time_windows_and_fuel(self):
        report = compare(self.dest)
        self.assertEqual(report["backend_source"], "mock_ksp")
        for horizon, scored in [(1, 7), (5, 3)]:
            result = report["horizons"][horizon]
            self.assertEqual(result["scored"], scored)
            self.assertEqual(result["excluded"], {"observed_terminal": 1})
            self.assertLess(result["errors"]["position_m"]["p95"], 2e-5)
            self.assertLess(result["errors"]["main_engine_fuel_kg"]["p95"], 2e-4)
            self.assertLess(result["errors"]["attitude_deg"]["p95"], 1e-5)

    def test_rejects_a_dropped_clock_interval(self):
        path = self.dest / "raw_episodes.jsonl"
        record = json.loads(path.read_text())
        record["steps"][3]["ut_start_s"] += .02
        path.write_text(json.dumps(record)+"\n")
        with self.assertRaisesRegex(ValueError, "UT"):
            compare(self.dest)

    def test_recontact_inside_a_control_interval_excludes_following_windows(self):
        path = self.dest / "raw_episodes.jsonl"
        record = json.loads(path.read_text())
        record["steps"][1]["touchdown_count"] = 1
        path.write_text(json.dumps(record)+"\n")
        result = compare(self.dest)["horizons"][5]
        self.assertEqual(result["scored"], 0)
        self.assertEqual(result["excluded"], {"at_or_after_observed_contact": 4})
        self.assertIsNone(result["errors"])

    def test_simulator_hits_ground_before_the_recorded_airborne_endpoint(self):
        obs = np.array([0., 0., 0.05, 0., 0., -4., 1., 0., 0., 0., 0., 0., 0., 10.])
        episode = SimpleNamespace(obs=np.array([obs, obs]), action=np.zeros((1, 4)))
        config = SimConfig.load_default()
        env = LanderEnv(config)
        try:
            reason, error = _predict(env, config, episode, [{"ut_start_s": 10., "ut_end_s": 10.08}],
                                     i=0, horizon=1, reset_ut=10.)
            self.assertEqual(reason, "predicted_contact")
            self.assertIsNone(error)
        finally:
            env.close()
