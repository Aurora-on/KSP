"""Offline regression tests for the optional fixed-step batched kRPC checks."""
from __future__ import annotations

import json
import math
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from krpc.encoder import Encoder
from krpc.schema import KRPC_pb2
from krpc.types import Types

from ksp_env import Action, BatchedKSPEnv, KRPCBatcher, KRPCPipeline, TickError, load_config
from ksp_env.tick_sync import TickSync, sample_groups


class ClockTests(unittest.TestCase):
    def test_physics_clock_and_control_intervals(self):
        for dt in (True, 0., -.02, math.inf, math.nan):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                TickSync(dt)
        sync = TickSync(.02)
        self.assertEqual(sync.start_step(None), 1)
        self.assertEqual(sync.start_step(.1), 5)
        for interval in (0., -.02, .011, .09, .101):
            with self.subTest(interval=interval), self.assertRaises(TickError):
                sync.start_step(interval)

    def test_groups_cover_every_tick_and_end_without_pending_advance(self):
        with self.assertRaises(ValueError):
            sample_groups(0, True)
        for count in range(1, 26):
            with self.subTest(count=count):
                self.assertEqual(sample_groups(count, True),
                                 [['ut_only'] * (count - 1) + ['full_final']])
                groups = sample_groups(count, False)
                self.assertEqual(sum(map(len, groups)), count)
                self.assertEqual(len(groups), (count + 1) // 2)
                for pair in groups[:count // 2]:
                    self.assertEqual(pair, ['full_chain', 'full_final'])
                if count % 2:
                    self.assertEqual(groups[-1], ['full_final'])

    def test_exact_boundary_and_no_zero_backward_or_nonfinite_tick(self):
        sync = TickSync(.02)
        sync.start_step(.1)
        sync.exchange(Mock(), 441.8, ['full_final'], write_action=True)
        self.assertEqual(sync.check(441.8, 441.8, 'boundary'), 0.)
        self.assertAlmostEqual(sync.check(441.8, 441.82, 'full'), .02)
        with self.assertRaises(TickError):
            sync.check(441.8, math.nextafter(441.8, math.inf), 'boundary')
        for kind in ('ut_only', 'full', 'fallback'):
            for ut in (441.8, 441.78, 441.84, math.inf, math.nan):
                with self.subTest(kind=kind, ut=ut), self.assertRaises(TickError):
                    sync.check(441.8, ut, kind)
                self.assertFalse(sync.batches[-1]['ticks'][-1]['ok'])
        json.dumps(sync.batches, allow_nan=False)

    def test_nine_recorded_discontinuities_rejected_at_first_bad_timestamp(self):
        # Seven changed boundaries and two large forward jumps immediately
        # preceding duplicate game timestamps on Dec 14.
        for kind, start, end in (
            ('boundary', 411.80, 411.92), ('boundary', 427.12, 427.26),
            ('full', 441.80, 442.16), ('boundary', 413.38, 413.50),
            ('boundary', 434.06, 434.20), ('boundary', 414.96, 415.34),
            ('boundary', 428.84, 428.92), ('boundary', 414.70, 414.76),
            ('full', 440.62, 440.88),
        ):
            with self.subTest(start=start):
                sync = TickSync(.02)
                sync.start_step(.1)
                sync.exchange(Mock(), start, ['full_final'], write_action=True)
                with self.assertRaisesRegex(TickError, kind):
                    sync.check(start, end, kind)
                failure = sync.batches[0]['ticks'][-1]
                self.assertFalse(failure['ok'])
                self.assertAlmostEqual(failure['delta_s'], end - start)

    def test_exchange_records_network_time_and_local_gap_even_on_failure(self):
        sync = TickSync(.02)
        sync.start_step(.1)
        pipe = Mock()
        pipe.execute_raw.side_effect = [[], TimeoutError('stalled')]
        with patch('ksp_env.tick_sync.time.monotonic', side_effect=[1., 1.25, 1.5, 3.]):
            self.assertEqual(sync.exchange(pipe, 1., ['full_final'], write_action=True), [])
            with self.assertRaises(TimeoutError):
                sync.exchange(pipe, 1.02, ['full_final'], write_action=False)
        first, second = sync.batches
        self.assertIsNone(first['client_gap_s'])
        self.assertEqual(first['exchange_s'], .25)
        self.assertEqual(second['client_gap_s'], .25)
        self.assertEqual(second['exchange_s'], 1.5)
        self.assertEqual(second['ticks'], [])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.sock = Mock()
        self.rpc = SimpleNamespace(_socket=self.sock, _buffer=bytearray(), send=Mock())
        self.pipe = KRPCPipeline(SimpleNamespace(_rpc_connection=self.rpc,
                                                _rpc_connection_lock=threading.Lock()))
        for _ in range(2):
            self.pipe.add_batch().request.calls.add(service='SpaceCenter', procedure='get_UT')

    def test_duplicate_hold_is_rejected_before_sending_any_bytes(self):
        for method in (self.pipe.execute_raw, self.pipe.execute):
            with self.assertRaisesRegex(ValueError, 'HoldTick'):
                method(keep_tick_held=True)
        self.rpc.send.assert_not_called()

    def test_expired_step_budget_does_not_send_or_close_a_clean_socket(self):
        self.pipe.response_deadline = 50.
        with patch('ksp_env.batched.time.monotonic', return_value=50.):
            with self.assertRaisesRegex(TickError, 'before dispatch'):
                self.pipe.execute_raw()
        self.rpc.send.assert_not_called()
        self.sock.close.assert_not_called()

    def test_response_wait_respects_remaining_step_budget(self):
        self.pipe.response_deadline = 50.25
        with patch('ksp_env.batched.time.monotonic', return_value=50.), \
                patch('ksp_env.batched.select.select', return_value=([], [], [])) as wait:
            with self.assertRaises(TimeoutError):
                self.pipe.execute_raw()
        wait.assert_called_once_with([self.sock], [], [], .25)
        self.sock.close.assert_called_once_with()

    def test_send_timeout_also_disposes_of_possibly_partial_request(self):
        self.rpc.send.side_effect = TimeoutError('send stalled')
        with self.assertRaisesRegex(TimeoutError, 'send stalled'):
            self.pipe.execute_raw()
        self.sock.close.assert_called_once_with()

    def test_socket_timeout_after_readiness_still_invalidates_stream(self):
        self.sock.recv.side_effect = TimeoutError('read stalled')
        with patch('ksp_env.batched.select.select', return_value=([self.sock], [], [])):
            with self.assertRaisesRegex(TimeoutError, 'read stalled'):
                self.pipe.execute_raw()
        self.sock.close.assert_called_once_with()

    def test_partial_reply_timeout_closes_connection_before_late_reply(self):
        response = KRPC_pb2.Response()
        response.results.add().value = b'first'
        self.rpc._buffer.extend(Encoder.encode_message_with_size(response))
        with patch('ksp_env.batched.select.select', return_value=([], [], [])):
            with self.assertRaises(TimeoutError):
                self.pipe.execute_raw()
        self.assertFalse(self.rpc._buffer)
        self.sock.close.assert_called_once_with()
        self.sock.recv.assert_not_called()
        self.rpc.send.assert_called_once()


class _ClockServer:
    """Record each real KRPCBatcher's requests, synthesizing responses in memory."""

    def __init__(self, *, clearance=1., drift_group=None, damage_tick=None):
        self.space_center = self.krpc = self
        self.groups = []
        self.deadlines = []
        self.now = 410.
        self.types = Types()
        self.clearance = clearance
        self.drift_group = drift_group
        self.damage_tick = damage_tick
        self.ticks = 0
        self.vessel = object()
        self.game_scene = "flight"
        self.active_vessel = self.vessel
        self.touchdown_tick = None

    def _invoke(self, *args):
        raise AssertionError('unexpected call outside batch')

    def _encode_call(self, call, service, procedure, args, param_types):
        call.service, call.procedure = service, procedure

    @property
    def ut(self):
        return self._invoke('SpaceCenter', 'get_UT', [], [], self.types.double_type)

    def next_tick(self):
        self._invoke('KRPC', 'NextTick', [], [], None)

    def action(self, handles, action, *, unpause):
        self._invoke('Test', 'WriteAction', [], [], None)

    def telemetry(self, *args):
        self._invoke('Test', 'FullTelemetry', [], [], self.types.double_type)

    def sample(self, ut):
        tick = round((ut - 410.) / .02)
        landed = self.touchdown_tick is not None and tick >= self.touchdown_tick
        return dict(ut_s=ut, situation='landed' if landed else 'sub_orbital',
                    surface_altitude_m=0. if landed else self.clearance,
                    part_count=45 if tick == self.damage_tick else 46, leg_count=4,
                    grounded_legs=4 if landed else 0,
                    broken_legs=0, vessel_type='lander', vessel_destroyed=False,
                    main_engine_fuel=100., rcs_fuel_kg=10., position_m=(0., 0., self.clearance),
                    velocity_m_s=(0., 0., -.1), attitude_quaternion=(0., 0., 0., 1.),
                    angular_velocity_rad_s=(0., 0., 0.), speed_m_s=.1, angular_speed_rad_s=0.)

    def decode(self, values, *args, **kwargs):
        ut, = values
        return ut, 'flight', self.vessel, self.sample(ut)

    def exchange(self, pipeline):
        if len(self.groups) == self.drift_group:
            self.now += .08
        group = []
        self.groups.append(group)
        self.deadlines.append(pipeline.response_deadline)
        responses = []
        for batch in pipeline.batches:
            response = KRPC_pb2.Response()
            group.append([c.procedure for c in batch.request.calls])
            for proc in group[-1]:
                result = response.results.add()
                if proc == 'NextTick':
                    self.ticks += 1
                    self.now += .02
                elif proc in ('get_UT', 'FullTelemetry'):
                    result.value = Encoder.encode(self.now, self.types.double_type)
                elif proc != 'WriteAction':
                    raise AssertionError(proc)
            responses.append((batch, response))
        return responses


class SessionTests(unittest.TestCase):
    def session(self, **kwargs):
        server = _ClockServer(**kwargs)
        env = BatchedKSPEnv(load_config(), enable_reward=False, tick_sync=TickSync(.02))
        env._conn = server
        env._session_active = True
        env._session_vessel = server.vessel
        env._session_ut = server.now
        env._last_held_raw = (server.now, server.sample(server.now))
        env._ensure_handles = Mock(return_value={})
        env._queue_write_action = server.action
        env._queue_tick_telemetry = server.telemetry
        env._decode_tick_telemetry = server.decode
        self.enterContext(patch.object(KRPCPipeline, 'execute_raw', autospec=True, side_effect=server.exchange))
        return env, server

    def test_near_ground_pre_ut_each_group_and_one_action_per_decision(self):
        env, server = self.session()
        for i in range(2):
            result = env.step(Action())
            self.assertEqual(result.info['physics_ticks'], 5)
            self.assertAlmostEqual(result.info['ut_delta_s'], .1)
            self.assertEqual(len(result.info['tick_samples']), 6)
            self.assertAlmostEqual(result.info['ut_end_s'], 410. + .1 * (i + 1))
        self.assertEqual(server.ticks, 10)
        self.assertEqual(len(server.groups), 6)
        self.assertIsNotNone(server.deadlines[0])
        self.assertEqual(len(set(server.deadlines[:3])), 1)
        self.assertEqual(len(set(server.deadlines[3:])), 1)
        for i, group in enumerate(server.groups):
            head = ['get_UT', 'WriteAction', 'NextTick'] if i % 3 == 0 else ['get_UT', 'NextTick']
            self.assertEqual(group[0], head)
            self.assertEqual(group[-1], ['FullTelemetry'])
            trace = env.tick_sync.batches[i]
            self.assertEqual(trace['step'], 1 + i // 3)
            self.assertEqual(trace['writes_action'], i % 3 == 0)
            self.assertEqual(trace['ticks'][0]['kind'], 'boundary')
            self.assertTrue(all(t['ok'] for t in trace['ticks']))

    def test_airborne_and_single_tick_each_advance_exactly_as_requested(self):
        env, server = self.session(clearance=30.)
        result = env.step(Action())
        self.assertEqual(result.info['physics_ticks'], 5)
        self.assertEqual(len(server.groups), 1)
        self.assertEqual(server.groups[0][1:-1], [['get_UT', 'NextTick']] * 4)
        self.assertEqual(server.groups[0][-1], ['FullTelemetry'])
        single = env.step_tick(Action())
        self.assertEqual(single.info['physics_ticks'], 1)
        self.assertAlmostEqual(single.info['ut_delta_s'], .02)
        self.assertEqual(server.groups[1], [['get_UT', 'WriteAction', 'NextTick'], ['FullTelemetry']])

    def test_changed_middle_boundary_raises_before_publishing_transition(self):
        env, server = self.session(drift_group=1)
        with self.assertRaisesRegex(TickError, 'boundary') as caught:
            env.step(Action())
        self.assertEqual(len(server.groups), 2)
        self.assertEqual(len(caught.exception.tick_samples), 3)
        self.assertIsNone(env._last_held_raw)
        self.assertIsNone(env._episode)
        self.assertFalse(env.tick_sync.batches[-1]['ticks'][0]['ok'])

    def test_stabilizing_after_touchdown_still_samples_every_tick(self):
        env, server = self.session()
        server.touchdown_tick = 1
        self.assertEqual(env.step(Action()).info['status'], 'stabilizing')
        result = env.step(Action())
        self.assertEqual(result.info['status'], 'stabilizing')
        self.assertAlmostEqual(result.info['stable_time_s'], .18)
        self.assertEqual(len(result.info['tick_samples']), 6)
        self.assertEqual(len(server.groups), 6)
        self.assertFalse(any('ut_only' in row['modes'] for row in env.tick_sync.batches))

    def test_telemetry_clock_errors_are_never_replaced_by_fallback(self):
        env, server = self.session()
        env._decode_tick_telemetry = Mock(side_effect=TickError('timestamp changed inside sample'))
        with patch.object(KRPCBatcher, 'execute') as fallback:
            with self.assertRaisesRegex(TickError, 'timestamp changed inside sample'):
                env.step(Action())
            fallback.assert_not_called()
        self.assertEqual(len(server.groups), 1)

    def fail_telemetry(self, env, server, tick):
        # The second frame in a pair is held when the response is decoded.
        def decode(values, *args, **kwargs):
            if round((values[0] - 410.) / .02) == tick:
                raise RuntimeError('missing leg telemetry')
            return server.decode(values, *args, **kwargs)

        env._decode_tick_telemetry = decode
        env._tick_sample = lambda conn, vessel, ut, episode: server.sample(ut)
        self.enterContext(patch.object(KRPCBatcher, 'execute',
                                       side_effect=lambda: (server.now, 'flight', server.vessel)))

    def test_recovered_partial_group_cannot_shorten_a_nonterminal_step(self):
        env, server = self.session()
        self.fail_telemetry(env, server, 2)
        with self.assertRaisesRegex(TickError, 'incomplete fixed control step') as caught:
            env.step(Action())
        self.assertEqual(len(caught.exception.tick_samples), 3)
        self.assertIsNone(env._episode)
        self.assertEqual(env.tick_sync.batches[0]['ticks'][-1]['kind'], 'fallback')

    def test_first_frame_fallback_cannot_silently_skip_to_second_frame(self):
        env, server = self.session()
        self.fail_telemetry(env, server, 1)
        with self.assertRaisesRegex(TickError, 'fallback') as caught:
            env.step(Action())
        self.assertEqual(len(caught.exception.tick_samples), 1)
        self.assertFalse(env.tick_sync.batches[0]['ticks'][-1]['ok'])

    def test_complete_last_frame_fallback_preserves_the_full_decision(self):
        env, server = self.session()
        self.fail_telemetry(env, server, 5)
        result = env.step(Action())
        self.assertEqual(result.info['physics_ticks'], 5)
        self.assertAlmostEqual(result.info['ut_delta_s'], .1)
        self.assertEqual(env.tick_sync.batches[-1]['ticks'][-1]['kind'], 'fallback')

    def test_early_damage_reports_first_terminal_frame_and_stops_further_groups(self):
        env, server = self.session(damage_tick=1)
        result = env.step(Action())
        self.assertTrue(result.terminated)
        self.assertTrue(result.info['damage_detected'])
        self.assertEqual(result.info['physics_ticks'], 1)
        self.assertAlmostEqual(result.info['ut_delta_s'], .02)
        self.assertEqual(len(result.info['tick_samples']), 2)
        self.assertEqual(len(server.groups), 1)
        self.assertLessEqual(server.ticks, 2)


if __name__ == '__main__':
    unittest.main()
