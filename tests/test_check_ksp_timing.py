"""Offline tests for the one-flight timing diagnostic. No game or model required."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ksp_env import TickError
from scripts import check_ksp_timing as timing


class TimingSummaryTests(unittest.TestCase):
    def test_empty_trace_is_reportable_before_the_first_step(self):
        result = timing.summarize([])
        self.assertEqual(result['groups'], 0)
        self.assertEqual(result['discontinuities'], [])
        for name in ('tick_s', 'exchange_s', 'client_gap_s'):
            self.assertIsNone(result[name])

    def test_summary_separates_boundaries_decisions_ticks_and_failures(self):
        trace = [dict(step=i // 2 + 1, writes_action=i % 2 == 0, exchange_s=i + 1,
                      client_gap_s=None if i == 0 else .01,
                      ticks=[dict(kind='boundary', ok=True, delta_s=0.),
                             dict(kind='full', ok=True, delta_s=.02)])
                 for i in range(20)]
        failure = dict(kind='boundary', ok=False, delta_s=.08)
        trace[-1]['ticks'] = [failure]
        result = timing.summarize(trace)
        self.assertEqual(result['groups'], 20)
        self.assertEqual(result['steps_started'], 10)
        self.assertEqual(result['boundaries_verified'], 19)
        self.assertEqual(result['ticks_verified'], 19)
        self.assertEqual(result['tick_s'], dict(median=.02, p95=.02, maximum=.02))
        self.assertEqual(result['exchange_s'], dict(median=10.5, p95=19, maximum=20))
        self.assertEqual(result['client_gap_s']['median'], .01)
        self.assertEqual(result['discontinuities'], [dict(step=10, **failure)])


def fake_env(asset):
    env = Mock()
    vessel = env.connection.space_center.active_vessel
    vessel.name = asset['vessel_name']
    vessel.orbit.body.name = 'Mun'
    vessel.parts.all = range(asset['vessel_part_count'])
    vessel.parts.engines = [SimpleNamespace(active=True, thrust_limit=1.)]
    vessel.mass = asset['wet_mass_kg']
    env.connection.space_center.ut = 400.
    env.connection.debug.gravity_multiplier = 1.
    env.connection.krpc.clients = [object()]
    env.connection.krpc.game_scene = 'GameScene.flight'
    env.connection.krpc.paused = True
    return env


class TimingFlightTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.config, self.asset = timing.apollo_profile()
        self.flight, self.recovery = fake_env(self.asset), fake_env(self.asset)
        self.factory = self.enterContext(patch.object(timing, 'BatchedKSPEnv',
                                                     side_effect=[self.flight, self.recovery]))
        self.run_episode = self.enterContext(patch.object(timing, 'run_episode'))
        self.enterContext(patch.object(timing, 'KSPVectorEnv'))
        self.recorder = self.enterContext(patch.object(timing, 'KSPRecorder')).return_value

    def execute(self):
        plan = dict(seed=123, checkpoint_sha256='0' * 64, physics_dt_s=.02)
        return timing.execute(self.out, self.config, self.asset, object(), object(), plan)

    def test_default_cli_preflight_makes_no_connection(self):
        checkpoint = self.out / 'model.pt'
        checkpoint.write_bytes(b'test')
        vehicle = SimpleNamespace(control_dt=.1, physics_dt=.02)
        modules = {'torch': Mock(), 'mun_agent': Mock(), 'mun_agent.policy': Mock(),
                   'mun_lander': SimpleNamespace(SimConfig=Mock(from_json=Mock(return_value=vehicle)))}
        with patch.dict(sys.modules, modules):
            self.assertEqual(timing.main(['--checkpoint', str(checkpoint)]), 0)
        self.factory.assert_not_called()

    def test_every_preflight_guard_blocks_an_unregistered_or_busy_base(self):
        conn = self.flight.connection
        vessel = conn.space_center.active_vessel
        for obj, key, value in (
            (conn.krpc, 'clients', []), (conn.krpc, 'clients', [1, 2]),
            (conn.krpc, 'paused', False), (conn.krpc, 'game_scene', 'GameScene.space_center'),
            (vessel, 'name', 'Other'), (vessel.orbit.body, 'name', 'Kerbin'),
            (vessel.parts, 'all', []), (vessel, 'mass', vessel.mass + 2.),
            (vessel.parts.engines[0], 'thrust_limit', .8), (conn.debug, 'gravity_multiplier', 1.25),
        ):
            with self.subTest(field=key, value=value), patch.object(obj, key, value):
                with self.assertRaises(RuntimeError):
                    timing.check_base(conn, self.asset)

    def test_rejected_preflight_closes_without_reloading_save(self):
        self.flight.connection.krpc.paused = False
        with self.assertRaisesRegex(RuntimeError, 'paused'):
            self.execute()
        self.run_episode.assert_not_called()
        self.flight.close.assert_called_once()
        self.flight._load_named_save.assert_not_called()
        self.recovery.connect.assert_not_called()
        self.assertFalse((self.out / 'restored.json').exists())

    def test_tick_failure_is_recorded_then_restored_with_a_fresh_connection(self):
        error = TickError('bad time')
        self.run_episode.side_effect = error
        self.assertEqual(self.execute(), 2)
        self.recorder.record_infrastructure_error.assert_called_once_with(0, error)
        self.recorder.finalize.assert_called_once()
        self.flight.close.assert_called_once()
        self.recovery._load_named_save.assert_called_once_with(self.asset['save_name'], timeout_s=60)
        self.recovery.close.assert_called_once()
        self.assertTrue(json.loads((self.out / 'restored.json').read_text())['paused'])
        report = json.loads((self.out / 'timing.json').read_text())
        self.assertEqual(report['result']['status'], 'infrastructure_error')
        self.assertEqual(report['result']['kind'], 'TickError')

    def test_unexpected_policy_error_propagates_after_restoration(self):
        self.run_episode.side_effect = ValueError('controller stopped')
        with self.assertRaisesRegex(ValueError, 'controller stopped'):
            self.execute()
        self.recovery._load_named_save.assert_called_once()
        self.recovery.close.assert_called_once()
        self.assertTrue((self.out / 'restored.json').exists())

    def test_second_client_blocks_restoration_even_after_a_completed_flight(self):
        self.run_episode.return_value = dict(status='safe_landing')
        self.recovery.connection.krpc.clients.append(object())
        with self.assertRaisesRegex(RuntimeError, 'another client'):
            self.execute()
        self.recovery._load_named_save.assert_not_called()
        self.recovery.close.assert_called_once()
        self.assertFalse((self.out / 'restored.json').exists())
        self.assertEqual(json.loads((self.out / 'timing.json').read_text())['result']['status'], 'safe_landing')


if __name__ == '__main__':
    unittest.main()
