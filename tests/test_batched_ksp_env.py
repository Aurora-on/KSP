"""Offline unit tests for high-RTT batched/pipelined kRPC transport in ksp_env.batched."""
from __future__ import annotations

import socket
import threading
import unittest
from pathlib import Path

from krpc.encoder import Encoder
from krpc.schema import KRPC_pb2
from krpc.types import Types

from ksp_env import BatchedKSPEnv, KRPCBatcher, KRPCPipeline, KSPEnv, TickError, load_config
from ksp_env.batched import _decode_batch_response, _try_pop_response


class _FakeRPCConnection:
    def __init__(self, responses: list[KRPC_pb2.Response], sock: socket.socket | None = None):
        self.sent_requests: list[KRPC_pb2.Request] = []
        self.sent_bytes: list[bytes] = []
        self._responses = list(responses)
        self._buffer = bytearray()
        self._socket = sock

    def send_message(self, msg: KRPC_pb2.Request) -> None:
        self.sent_requests.append(msg)

    def send(self, payload: bytes) -> None:
        self.sent_bytes.append(payload)

    def receive_message(self, cls):
        assert cls is KRPC_pb2.Response
        return self._responses.pop(0)


class _FakeKRPCConn:
    def __init__(self, responses: list[KRPC_pb2.Response], sock: socket.socket | None = None):
        self._rpc_connection_lock = threading.Lock()
        self._rpc_connection = _FakeRPCConnection(responses, sock=sock)
        self._pending_hb_responses = 0
        self.invoked_calls: list[tuple[str, str, list, list, object]] = []

    def _invoke(self, service, procedure, args, param_types, return_type):
        self.invoked_calls.append((service, procedure, list(args), list(param_types), return_type))
        return "direct"

    def _encode_call(self, call_pb, service, procedure, args, param_types):
        call_pb.service = service
        call_pb.procedure = procedure

    def _build_error(self, err):
        return RuntimeError(f"kRPC error: {err.description}")


class BatchedKSPTransportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.types = Types()
        self.double_type = self.types.double_type
        self.bool_type = self.types.bool_type

    def test_decode_batch_response_values_and_nulls(self) -> None:
        conn = _FakeKRPCConn([])
        resp = KRPC_pb2.Response()
        r0 = resp.results.add()
        r0.value = Encoder.encode(42.5, self.double_type)
        r1 = resp.results.add()
        r1.value = Encoder.encode(True, self.bool_type)
        r2 = resp.results.add()
        r2.value = b""

        out = _decode_batch_response(conn, resp, [self.double_type, self.bool_type, None])
        self.assertEqual(out, [42.5, True, None])

    def test_decode_batch_response_errors_and_length_mismatch(self) -> None:
        conn = _FakeKRPCConn([])
        # Length mismatch raises TickError
        resp_short = KRPC_pb2.Response()
        resp_short.results.add().value = Encoder.encode(1.0, self.double_type)
        with self.assertRaises(TickError):
            _decode_batch_response(conn, resp_short, [self.double_type, self.double_type])

        # Top-level RPC error raises built error
        resp_top = KRPC_pb2.Response()
        resp_top.error.description = "top failure"
        with self.assertRaisesRegex(RuntimeError, "top failure"):
            _decode_batch_response(conn, resp_top, [])

        # Per-call RPC error raises built error
        resp_call = KRPC_pb2.Response()
        resp_call.results.add().error.description = "call failure"
        with self.assertRaisesRegex(RuntimeError, "call failure"):
            _decode_batch_response(conn, resp_call, [self.double_type])

    def test_batcher_coalesces_calls_into_single_request_and_restores_invoke(self) -> None:
        resp = KRPC_pb2.Response()
        resp.results.add().value = Encoder.encode(100.25, self.double_type)
        resp.results.add().value = Encoder.encode(False, self.bool_type)
        conn = _FakeKRPCConn([resp])

        batcher = KRPCBatcher(conn)
        with batcher:
            self.assertIsNone(conn._invoke("SpaceCenter", "get_UT", [], [], self.double_type))
            self.assertIsNone(conn._invoke("KRPC", "get_Paused", [], [], self.bool_type))

        # Original _invoke must be restored on exit
        self.assertEqual(conn._invoke("KRPC", "Ping", [], [], None), "direct")
        self.assertEqual(len(batcher.request.calls), 2)

        values = batcher.execute()
        self.assertEqual(values, [100.25, False])
        self.assertEqual(len(conn._rpc_connection.sent_requests), 1)

    def test_pipeline_sends_concatenated_burst_and_decodes_socket_responses(self) -> None:
        client_sock, server_sock = socket.socketpair()
        try:
            conn = _FakeKRPCConn([], sock=client_sock)
            pipe = KRPCPipeline(conn)
            with pipe.add_batch():
                conn._invoke("SpaceCenter", "get_UT", [], [], self.double_type)
            with pipe.add_batch():
                conn._invoke("KRPC", "get_Paused", [], [], self.bool_type)

            # Pre-load two size-prefixed protobuf responses on the server end of socketpair
            r1 = KRPC_pb2.Response()
            r1.results.add().value = Encoder.encode(406.5, self.double_type)
            r2 = KRPC_pb2.Response()
            r2.results.add().value = Encoder.encode(True, self.bool_type)
            wire = Encoder.encode_message_with_size(r1) + Encoder.encode_message_with_size(r2)
            server_sock.sendall(wire)

            decoded = pipe.execute(keep_tick_held=False)
            self.assertEqual(decoded, [[406.5], [True]])
            self.assertEqual(len(conn._rpc_connection.sent_bytes), 1)
            self.assertGreater(len(conn._rpc_connection.sent_bytes[0]), 0)
            self.assertIsNone(_try_pop_response(conn._rpc_connection))
        finally:
            client_sock.close()
            server_sock.close()

    def test_batched_ksp_env_subclass_and_hook_defaults(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "mun_landing.toml"
        cfg = load_config(cfg_path)
        env = BatchedKSPEnv(cfg, enable_reward=True)
        self.assertIsInstance(env, KSPEnv)
        self.assertIsNone(env.post_reset_hook)
        self.assertEqual(env.max_reset_attempts, 5)
        self.assertAlmostEqual(env.altitude_offset_m, 46.0)
        self.assertAlmostEqual(env.vertical_velocity_offset_m_s, 4.2)


if __name__ == "__main__":
    unittest.main()
