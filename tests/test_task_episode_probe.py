"""Offline tests for the task-profile KSP episode probe helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - diagnostic-rules profile
    raise unittest.SkipTest(f"episode probe dependencies unavailable: {exc}") from exc


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_task_episode.py"
SPEC = importlib.util.spec_from_file_location("probe_task_episode_test_module", SCRIPT)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive
    raise AssertionError("could not load probe_task_episode.py")
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class _FakeObservation:
    def as_vector(self):
        return (0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0)


class TaskEpisodeProbeTests(unittest.TestCase):
    def test_zero_policy_returns_zero_action(self):
        self.assertEqual(PROBE._policy_action("zero", _FakeObservation(), None), (0.0, 0.0, 0.0, 0.0))

    def test_scripted_policy_uses_observation_vector(self):
        class Controller:
            def __init__(self):
                self.values = None

            def __call__(self, values):
                self.values = np.asarray(values)
                return np.array([0.2, 0.1, -0.1, 0.0])

        controller = Controller()
        action = PROBE._policy_action("scripted", _FakeObservation(), controller)
        self.assertEqual(action, (0.2, 0.1, -0.1, 0.0))
        self.assertEqual(controller.values.shape, (14,))

    def test_summary_reports_timing_and_final_state(self):
        records = [
            {
                "ut_delta_s": 0.1,
                "physics_ticks": 5,
                "clearance_m": 1.0,
                "speed_m_s": 0.5,
                "main_engine_fuel_kg": 90.0,
                "wall_time_s": 0.2,
            },
            {
                "ut_delta_s": 0.1,
                "physics_ticks": 5,
                "clearance_m": 0.0,
                "speed_m_s": 0.2,
                "main_engine_fuel_kg": 80.0,
                "wall_time_s": 0.4,
            },
        ]
        summary = PROBE._summary(records, {"status": "crash"})
        self.assertEqual(summary["steps"], 2)
        self.assertAlmostEqual(summary["ut_delta_s"]["mean"], 0.1)
        self.assertEqual(summary["physics_ticks"]["total"], 10)
        self.assertAlmostEqual(summary["wall_time_s"]["mean"], 0.3)
        self.assertAlmostEqual(summary["wall_time_s"]["total"], 0.6)
        self.assertEqual(summary["final_clearance_m"], 0.0)
        self.assertEqual(summary["final_main_engine_fuel_kg"], 80.0)
        self.assertEqual(summary["terminal"]["status"], "crash")

    def test_replay_writer_round_trips_agent_arrays(self):
        if importlib.util.find_spec("mun_agent.replay") is None:
            self.skipTest("mun_agent replay reader unavailable")
        from mun_agent.replay import Replay

        observations = [[0.0] * 14, [0.0] * 13 + [10.0]]
        with TemporaryDirectory() as directory:
            result = PROBE._write_replay(
                Path(directory),
                observations=observations,
                actions=[[0.0, 0.0, 0.0, 0.0]],
                rewards=[0.0],
                terminated=[True],
                truncated=[False],
                durations=[0.1],
                trace_records=[{"step": 0}],
                metadata={"base_save": "test"},
            )
            replay = Replay.load(result["replay"])
            self.assertEqual(len(replay.episodes), 1)
            self.assertEqual(len(replay.episodes[0]), 1)
            self.assertTrue(replay.episodes[0].terminated[-1])
            self.assertEqual(result["steps"], 1)


if __name__ == "__main__":
    unittest.main()
