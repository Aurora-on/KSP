"""Batched kRPC transport subclass of KSPEnv for high-RTT remote tunnels.

Uses kRPC 0.7.0's native multi-call KRPC_pb2.Request(calls=[...]) protobuf framing
to coalesce per-tick telemetry reads and control writes into single TCP round-trips,
while preserving 100% identical physics-tick sampling, contact/damage detection,
and reward/episode state machine semantics.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
import math
import select
import time
from typing import Any

from krpc.decoder import Decoder
from krpc.encoder import Encoder
from krpc.schema import KRPC_pb2
from krpc.services.spacecenter import ControlInputMode

from ksp_env.contracts import (
    Action,
    ConfigurationError,
    InfrastructureError,
    KSPConnectionError,
    KSPEnvError,
    Observation,
    ResetError,
    ResetInfo,
    StepResult,
    TickError,
    VesselError,
    is_tbd,
    require_number,
)
from ksp_env.env import KSPEnv, _enum_name
from ksp_env.episode import (
    EpisodeState,
    VesselIntegrity,
    damage_reason,
    episode_info,
    initialize_episode,
    record_damage,
    tilt_deg,
    update_episode,
)
from ksp_env.tick_sync import TickSync, sample_groups
from ksp_env.frames import (
    SURFACE_TO_TARGET,
    inverse_transform_body_angular_velocity,
    matrix_vector,
    transform_attitude as transform_attitude_task,
    transform_body_angular_velocity,
    transform_target_vector,
)
from ksp_env.geometry import quaternion_conjugate, rotate_vector
from ksp_env.initial_states import InitialState, InitialStateEnvelope


def _decode_batch_response(
    conn: Any, response: KRPC_pb2.Response, return_types: list[Any]
) -> list[Any]:
    if response.HasField("error"):
        raise conn._build_error(response.error)
    if len(response.results) != len(return_types):
        raise TickError(
            f"kRPC batch result count mismatch: expected {len(return_types)}, got {len(response.results)}"
        )
    decoded: list[Any] = []
    for res, rtype in zip(response.results, return_types, strict=True):
        if res.HasField("error"):
            raise conn._build_error(res.error)
        if rtype is None or res.is_null:
            decoded.append(None)
        else:
            decoded.append(Decoder.decode(conn, res.value, rtype))
    return decoded


def _try_pop_response(rpc_conn: Any) -> KRPC_pb2.Response | None:
    buf = rpc_conn._buffer
    try:
        size, prefix_len = Decoder.decode_size_prefix(buf)
    except IndexError:
        return None
    end = prefix_len + size
    if len(buf) < end:
        return None
    data = bytes(buf[prefix_len:end])
    del buf[:end]
    return Decoder.decode_message(data, KRPC_pb2.Response)


class KRPCBatcher:
    """Coalesce consecutive kRPC stub invocations into one KRPC.Request round-trip."""

    def __init__(self, conn: Any):
        self.conn = conn
        self.request = KRPC_pb2.Request()
        self.return_types: list[Any] = []
        self._orig_invoke = None

    def __enter__(self) -> "KRPCBatcher":
        self._orig_invoke = self.conn._invoke

        def _queue(service, procedure, args, param_types, return_type):
            self.conn._encode_call(
                self.request.calls.add(),
                service,
                procedure,
                list(args),
                list(param_types),
            )
            self.return_types.append(return_type)
            return None

        self.conn._invoke = _queue
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.conn._invoke = self._orig_invoke

    def execute(self) -> list[Any]:
        if not self.request.calls:
            return []
        with self.conn._rpc_connection_lock:
            self.conn._rpc_connection.send_message(self.request)
            response = self.conn._rpc_connection.receive_message(KRPC_pb2.Response)
        return _decode_batch_response(self.conn, response, self.return_types)


class KRPCPipeline:
    """Pipeline multiple KRPC.Request messages in one TCP send burst (1 RTT for entire step)."""

    def __init__(self, conn: Any):
        self.conn = conn
        self.batches: list[KRPCBatcher] = []
        self.response_deadline: float | None = None

    def add_batch(self) -> KRPCBatcher:
        batch = KRPCBatcher(self.conn)
        self.batches.append(batch)
        return batch

    def execute_raw(self, *, keep_tick_held: bool = False) -> list[tuple[KRPCBatcher, KRPC_pb2.Response]]:
        if keep_tick_held:
            # kRPC 0.7 rejects HoldTick while this client already holds the tick.
            # Sending a duplicate and discarding its reply cannot renew a hold.
            raise ValueError("kRPC cannot renew a tick with a second HoldTick")
        active = [b for b in self.batches if b.request.calls]
        if not active:
            return []
        payload = b"".join(Encoder.encode_message_with_size(b.request) for b in active)
        with self.conn._rpc_connection_lock:
            rpc_conn = self.conn._rpc_connection
            sock = rpc_conn._socket
            received: list[KRPC_pb2.Response] = []
            deadline = time.monotonic() + 30.
            if self.response_deadline is not None:
                deadline = min(deadline, self.response_deadline)
            if time.monotonic() >= deadline:
                raise TickError("step exceeded its wall-clock timeout before dispatch")
            try:
                rpc_conn.send(payload)
                while len(received) < len(active):
                    msg = _try_pop_response(rpc_conn)
                    if msg is not None:
                        received.append(msg)
                        continue
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([sock], [], [], remaining)[0]:
                        raise TimeoutError("kRPC pipeline did not return all responses before its deadline")
                    data = sock.recv(8192)
                    if not data:
                        raise ConnectionError("connection closed during kRPC pipeline")
                    rpc_conn._buffer += data
            except BaseException:
                # An incomplete reply must never be mistaken for a future one.
                sock.close()
                raise
        return list(zip(active, received, strict=True))

    def execute(self, *, keep_tick_held: bool = False) -> list[list[Any]]:
        return [
            _decode_batch_response(self.conn, resp, b.return_types)
            for b, resp in self.execute_raw(keep_tick_held=keep_tick_held)
        ]


class BatchedKSPEnv(KSPEnv):
    """High-RTT-safe KSPEnv using immediate post-load pause and batched per-tick RPCs."""

    def __init__(
        self,
        config,
        *,
        enable_reward: bool | None = True,
        max_reset_attempts: int = 5,
        tick_sync: TickSync | None = None,
        altitude_offset_m: float = 46.0,
        vertical_velocity_offset_m_s: float = 4.2,
    ):
        super().__init__(config, enable_reward=enable_reward)
        self.max_reset_attempts = max_reset_attempts
        self.tick_sync = tick_sync
        self.altitude_offset_m = altitude_offset_m
        self.vertical_velocity_offset_m_s = vertical_velocity_offset_m_s
        self.last_reset_attempts: list[dict] = []
        self._handles: dict[str, Any] | None = None
        self._last_held_raw: tuple[float, dict[str, Any]] | None = None
        self._observed_tick_dt_s: float = 0.02
        self.post_reset_hook: Callable[[], None] | None = None

    def _invalidate_handles(self) -> None:
        self._handles = None
        self._target_frame_cache = None
        self._last_held_raw = None

    def _load_named_save(self, name: str, *, timeout_s: float) -> tuple[float, str, Any, int]:
        conn = self._require_connection()
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ResetError("reset timeout_s must be a positive number")
        self._invalidate_handles()
        started = time.monotonic()
        loads_before = int(conn.krpc.game_state_loads)
        try:
            try:
                conn.krpc.release_tick()
            except Exception:
                pass
            conn.space_center.load(name)
            deadline = started + timeout_s
            while int(conn.krpc.game_state_loads) <= loads_before:
                if time.monotonic() > deadline:
                    raise ResetError(f"timed out waiting for save {name!r} to load")
                time.sleep(0.02)
            # Pause + inspect scene/vessel/loads in a single batched RPC immediately on load!
            with KRPCBatcher(conn) as b:
                conn.krpc.paused = True
                conn.krpc.game_scene
                conn.space_center.active_vessel
                conn.krpc.game_state_loads
            _, raw_scene, vessel, loads_now = b.execute()
            scene = _enum_name(raw_scene)
            if scene != "flight":
                raise ResetError(f"save {name!r} loaded scene {scene!r}, expected Flight")
            if vessel is None:
                raise VesselError("there is no active vessel")
        except ResetError:
            raise
        except Exception as exc:
            raise ResetError(str(exc)) from exc
        return started, scene, vessel, int(loads_now)

    def _ensure_handles(self, vessel: Any, *, refresh_legs: bool = False) -> dict[str, Any]:
        if self._handles is not None and self._handles["vessel"] == vessel and not refresh_legs:
            return self._handles
        conn = self._require_connection()
        target_frame = self._target_reference_frame()

        # Batch 1: top-level vessel sub-objects
        with KRPCBatcher(conn) as b1:
            vessel.orbit
            vessel.parts
            vessel.resources
            vessel.control
            vessel.reference_frame
        orbit, parts, resources, control, vessel_ref = b1.execute()

        # Batch 2: body, frames, legs, resource objects
        with KRPCBatcher(conn) as b2:
            orbit.body
            parts.legs
            resources.all
        body, legs, all_res = b2.execute()
        legs = list(legs)
        all_res = list(all_res)

        # Batch 3: body frames, flight, leg parts, static resource names & densities
        with KRPCBatcher(conn) as b3:
            body.name
            body.reference_frame
            body.non_rotating_reference_frame
            for leg in legs:
                leg.part
            for item in all_res:
                item.name
                item.density
        res3 = b3.execute()
        body_name = str(res3[0])
        body_frame = res3[1]
        non_rotating = res3[2]
        n_legs = len(legs)
        leg_parts = list(res3[3 : 3 + n_legs])
        res_pairs = res3[3 + n_legs :]
        densities: dict[str, float] = {}
        for idx in range(0, len(res_pairs), 2):
            densities[str(res_pairs[idx])] = float(res_pairs[idx + 1])

        flight = vessel.flight(body_frame)
        self._handles = {
            "vessel": vessel,
            "body_name": body_name,
            "parts": parts,
            "resources": resources,
            "control": control,
            "vessel_ref": vessel_ref,
            "target_frame": target_frame,
            "non_rotating": non_rotating,
            "flight": flight,
            "legs": legs,
            "leg_parts": leg_parts,
            "densities": densities,
        }
        return self._handles

    def _neutralize_controls(self, vessel: Any) -> None:
        conn = self._require_connection()
        h = self._ensure_handles(vessel)
        ctrl = h["control"]
        with KRPCBatcher(conn) as b:
            ctrl.throttle = 0.0
            ctrl.pitch = 0.0
            ctrl.yaw = 0.0
            ctrl.roll = 0.0
            ctrl.forward = 0.0
            ctrl.right = 0.0
            ctrl.up = 0.0
            ctrl.rcs = False
        b.execute()

    def _queue_write_action(self, h: dict[str, Any], action: Action, *, unpause: bool = False) -> None:
        conn = self._require_connection()
        ctrl = h["control"]
        self._controlled_vessel = h["vessel"]
        if unpause:
            conn.krpc.paused = False
        ctrl.input_mode = ControlInputMode.override
        ctrl.sas = False
        ctrl.reaction_wheels = False
        ctrl.rcs = True
        ctrl.forward = 0.0
        ctrl.right = 0.0
        ctrl.up = 0.0
        ctrl.pitch = action.rcs_pitch
        ctrl.yaw = action.rcs_yaw
        ctrl.roll = action.rcs_roll
        ctrl.throttle = action.main_engine_throttle

    def _write_action(self, vessel: Any, action: Action) -> None:
        conn = self._require_connection()
        h = self._ensure_handles(vessel)
        with KRPCBatcher(conn) as b:
            self._queue_write_action(h, action, unpause=False)
        b.execute()

    def _queue_tick_telemetry(self, h: dict[str, Any], main_names: tuple[str, ...], rcs_names: tuple[str, ...]) -> None:
        conn = self._require_connection()
        vessel = h["vessel"]
        parts = h["parts"]
        resources = h["resources"]
        flight = h["flight"]
        target_frame = h["target_frame"]
        non_rotating = h["non_rotating"]
        vessel_ref = h["vessel_ref"]

        conn.space_center.ut
        conn.krpc.game_scene
        conn.space_center.active_vessel
        vessel.situation
        vessel.type
        parts.all
        parts.legs
        for leg in h["legs"]:
            leg.is_grounded
            leg.state
            leg.deployed
        for lpart in h["leg_parts"]:
            lpart.bounding_box(vessel_ref)
        flight.surface_altitude
        vessel.position(target_frame)
        vessel.rotation(target_frame)
        vessel.velocity(target_frame)
        vessel.rotation(non_rotating)
        vessel.angular_velocity(non_rotating)
        for rname in (*main_names, *rcs_names):
            resources.has_resource(rname)
            resources.amount(rname)
        conn.space_center.ut

    def _decode_tick_telemetry(
        self,
        values: list[Any],
        h: dict[str, Any],
        main_names: tuple[str, ...],
        rcs_names: tuple[str, ...],
        episode: EpisodeState | None,
        expected_ut: float | None = None,
    ) -> tuple[float, str, Any, dict[str, Any]]:
        idx = 0
        ut_before = float(values[idx]); idx += 1
        raw_scene = values[idx]; idx += 1
        active_vessel = values[idx]; idx += 1
        raw_situation = values[idx]; idx += 1
        raw_vtype = values[idx]; idx += 1
        all_parts = values[idx]; idx += 1
        cur_legs = values[idx]; idx += 1

        n_cached_legs = len(h["legs"])
        leg_grounded = []
        leg_states = []
        leg_deployed = []
        for _ in range(n_cached_legs):
            leg_grounded.append(bool(values[idx]))
            leg_states.append(_enum_name(values[idx + 1]))
            leg_deployed.append(bool(values[idx + 2]))
            idx += 3

        leg_boxes = []
        for _ in range(n_cached_legs):
            leg_boxes.append(values[idx])
            idx += 1

        surface_alt = float(values[idx]); idx += 1
        pos_surf = tuple(float(v) for v in values[idx]); idx += 1
        rot_surf = tuple(float(v) for v in values[idx]); idx += 1
        vel_surf = tuple(float(v) for v in values[idx]); idx += 1
        rot_nr = tuple(float(v) for v in values[idx]); idx += 1
        ang_nr = tuple(float(v) for v in values[idx]); idx += 1

        all_rnames = (*main_names, *rcs_names)
        res_map: dict[str, tuple[bool, float]] = {}
        for rname in all_rnames:
            has_r = bool(values[idx])
            amt_r = float(values[idx + 1])
            res_map[rname] = (has_r, amt_r)
            idx += 2

        ut_after = float(values[idx])

        if not math.isfinite(ut_before) or ut_before != ut_after:
            raise TickError("tick hold expired during raw telemetry")
        if expected_ut is not None and ut_before != expected_ut:
            raise TickError("tick hold expired before raw telemetry")

        scene = _enum_name(raw_scene)
        situation = _enum_name(raw_situation)
        vtype = _enum_name(raw_vtype)

        # If a crash detached a leg, cur_legs < n_cached_legs; still compute accurately
        cur_leg_set = set(cur_legs)
        grounded_count = 0
        broken_count = 0
        offsets = []
        for l_obj, grnd, st, dep, box in zip(
            h["legs"], leg_grounded, leg_states, leg_deployed, leg_boxes, strict=True
        ):
            if l_obj not in cur_leg_set:
                continue
            if grnd:
                grounded_count += 1
            if st == "broken":
                broken_count += 1
            if dep and box is not None:
                lower = box.min if hasattr(box, "min") else box[0]
                offsets.append(max(0.0, -float(lower[1])))

        integrity = VesselIntegrity(
            part_count=len(all_parts),
            leg_count=len(cur_legs),
            grounded_legs=grounded_count,
            broken_legs=broken_count,
            vessel_type=vtype,
            vessel_destroyed=(situation == "destroyed"),
        )

        body_to_task = self._body_to_task_reflection()
        pos_target = transform_target_vector(pos_surf)
        attitude = transform_attitude_task(rot_surf, body_to_task=body_to_task)
        tilt_rad = math.radians(tilt_deg(attitude))
        contact_offset = max(offsets, default=0.0) * max(0.0, math.cos(tilt_rad))
        clearance = max(0.0, surface_alt - contact_offset)
        position = (pos_target[0], pos_target[1], clearance)
        velocity = transform_target_vector(vel_surf)
        body_rate = rotate_vector(quaternion_conjugate(rot_nr), ang_nr)
        angular_velocity = transform_body_angular_velocity(body_rate, body_to_task=body_to_task)

        densities = h["densities"]
        allow_missing_main = damage_reason(episode, integrity) is not None

        def _compute_fuel(names: tuple[str, ...], *, allow_missing: bool) -> float:
            masses = []
            for rname in names:
                has_r, amt_r = res_map[rname]
                if not has_r:
                    if allow_missing:
                        continue
                    raise VesselError(f"main-engine resource {rname!r} is not present on the vessel")
                if rname not in densities:
                    raise VesselError(f"resource {rname!r} has no readable density")
                m = amt_r * densities[rname]
                if not math.isfinite(m) or m < 0:
                    raise VesselError(f"resource {rname!r} has invalid mass")
                masses.append(m)
            return math.fsum(masses)

        fuel_kg = _compute_fuel(main_names, allow_missing=allow_missing_main)
        rcs_kg = _compute_fuel(rcs_names, allow_missing=True)

        sample = {
            **vars(integrity),
            "ut_s": ut_before,
            "situation": situation,
            "rcs_fuel_kg": rcs_kg,
            "main_engine_fuel": fuel_kg,
            "position_m": position,
            "surface_altitude_m": surface_alt,
            "velocity_m_s": velocity,
            "attitude_quaternion": attitude,
            "angular_velocity_rad_s": angular_velocity,
            "speed_m_s": math.sqrt(sum(v * v for v in velocity)),
            "angular_speed_rad_s": math.sqrt(sum(v * v for v in angular_velocity)),
            "contact_clearance_offset_m": contact_offset,
        }
        return ut_before, scene, active_vessel, sample

    def _check_session_boundary(self, conn: Any) -> float:
        with KRPCBatcher(conn) as b:
            conn.space_center.ut
            conn.krpc.game_scene
            conn.space_center.active_vessel
        ut_val, raw_scene, active = b.execute()
        ut_now = float(ut_val)
        if not math.isfinite(ut_now):
            raise TickError("game UT is not finite")
        if self._session_ut is None or ut_now != self._session_ut:
            raise TickError("control session lost its held tick; game UT changed or session ended")
        scene = _enum_name(raw_scene)
        if scene != "flight":
            raise VesselError(f"Flight scene required, current scene is {scene}")
        if active is None:
            raise VesselError("there is no active vessel")
        if active != self._session_vessel:
            raise VesselError("active vessel changed during the control session")
        return self._session_ut

    def _rcs_resource_names(self) -> tuple[str, ...]:
        names = self._observation_config().get("rcs_fuel_resources", ["MonoPropellant"])
        if (
            not isinstance(names, (list, tuple))
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(names) != len(set(names))
        ):
            raise ConfigurationError("[observation].rcs_fuel_resources must list distinct resource names")
        return tuple(names)

    def _tick_sample(self, conn: Any, vessel: Any, ut: float, episode: EpisodeState | None) -> dict[str, Any]:
        h = self._ensure_handles(vessel)
        main_names = self._main_engine_fuel_resources()
        rcs_names = self._rcs_resource_names()
        try:
            with KRPCBatcher(conn) as b:
                self._queue_tick_telemetry(h, main_names, rcs_names)
            vals = b.execute()
            _, _, _, sample = self._decode_tick_telemetry(
                vals, h, main_names, rcs_names, episode, expected_ut=ut
            )
            return sample
        except Exception as exc:
            if self.tick_sync is not None and isinstance(exc, TickError):
                raise
            # Fallback (e.g. if a cached leg object was destroyed on high-energy impact)
            self._ensure_handles(vessel, refresh_legs=True)
            return super()._tick_sample(conn, vessel, ut, episode)

    def _observe_vessel(self, vessel: Any) -> Observation:
        conn = self._require_connection()
        h = self._ensure_handles(vessel)
        main_names = self._main_engine_fuel_resources()
        rcs_names = self._rcs_resource_names()
        with KRPCBatcher(conn) as b:
            self._queue_tick_telemetry(h, main_names, rcs_names)
        vals = b.execute()
        _, _, _, sample = self._decode_tick_telemetry(
            vals, h, main_names, rcs_names, None, expected_ut=None
        )
        return self._observation_from_sample(sample)

    def _contact_sample(self, observation: Observation, ut_s: float):
        conn = self._require_connection()
        vessel = self._require_flight()
        raw = self._tick_sample(conn, vessel, ut_s, None)
        return self._tick_contact_sample(raw)

    def _write_initial_state(
        self, vessel: Any, initial_state: InitialState
    ) -> Observation:
        """Batched 2-RTT runtime 6DOF initial-state placement to minimize unpaused drift."""
        conn = self._require_connection()
        h = self._ensure_handles(vessel)
        frame = h["target_frame"]
        non_rotating = h["non_rotating"]
        vessel_ref = h["vessel_ref"]
        body_to_task = self._body_to_task_reflection()

        body_z = initial_state.body_z_direction
        norm = math.sqrt(sum(value * value for value in body_z))
        if norm == 0.0:
            raise ConfigurationError("initial_state.body_z_direction must not be zero")
        body_z = tuple(value / norm for value in body_z)
        tilt_rad = math.acos(max(-1.0, min(1.0, body_z[2])))

        with KRPCBatcher(conn) as b_off:
            for leg in h["legs"]:
                leg.deployed
            for lpart in h["leg_parts"]:
                lpart.bounding_box(vessel_ref)
        off_vals = b_off.execute()
        n_legs = len(h["legs"])
        leg_dep = off_vals[:n_legs]
        leg_boxes = off_vals[n_legs:]
        offsets = []
        for dep, box in zip(leg_dep, leg_boxes, strict=True):
            if dep and box is not None:
                lower = box.min if hasattr(box, "min") else box[0]
                offsets.append(max(0.0, -float(lower[1])))
        offset = max(offsets, default=0.0) * max(0.0, math.cos(tilt_rad))

        position_surface = matrix_vector(
            SURFACE_TO_TARGET,
            (
                initial_state.position_m[0],
                initial_state.position_m[1],
                initial_state.clearance_m + offset,
            ),
        )
        velocity_surface = matrix_vector(SURFACE_TO_TARGET, initial_state.velocity_m_s)
        direction_surface = matrix_vector(SURFACE_TO_TARGET, body_z)
        angular_ksp_body = inverse_transform_body_angular_velocity(
            initial_state.angular_velocity_rad_s,
            body_to_task=body_to_task,
        )

        try:
            pipe1 = KRPCPipeline(conn)
            with pipe1.add_batch():
                conn.krpc.paused = False
            with pipe1.add_batch():
                conn.debug.set_position(position_surface, frame)
            with pipe1.add_batch():
                conn.debug.set_velocity(velocity_surface, frame)
            with pipe1.add_batch():
                conn.debug.set_direction(direction_surface, initial_state.roll_deg, frame)
            with pipe1.add_batch():
                vessel.rotation(non_rotating)
            res1 = pipe1.execute()
            attitude = tuple(float(v) for v in res1[-1][0])

            pipe2 = KRPCPipeline(conn)
            with pipe2.add_batch():
                conn.debug.set_angular_velocity(
                    rotate_vector(attitude, angular_ksp_body), non_rotating
                )
            with pipe2.add_batch():
                conn.krpc.paused = True
            pipe2.execute()
        except Exception as exc:
            try:
                conn.krpc.paused = True
            except Exception:
                pass
            raise ResetError(f"could not apply runtime initial state: {exc}") from exc
        return self._observe_vessel(vessel)

    def reset(
        self,
        *,
        save_name: str | None = None,
        initial_state: InitialState | None = None,
        timeout_s: float = 45.0,
    ) -> tuple[Observation, ResetInfo]:
        if initial_state is None:
            self.last_reset_attempts = []
            obs, rinfo = self._fast_single_reset(
                save_name=save_name, initial_state=None, timeout_s=timeout_s
            )
            if self.post_reset_hook is not None:
                self.post_reset_hook()
            return obs, rinfo

        scenario = self.config.raw["scenario"]
        envelope = InitialStateEnvelope.from_scenario(scenario)
        pos_off = [0.0, 0.0, 0.0]
        vel_off = [0.0, 0.0, 0.0]
        req_body_z = initial_state.body_z_direction
        req_omega = initial_state.angular_velocity_rad_s
        attempts: list[dict] = []

        for attempt in range(self.max_reset_attempts):
            requested = InitialState(
                clearance_m=max(5.0, initial_state.clearance_m + self.altitude_offset_m + pos_off[2]),
                position_m=(
                    initial_state.position_m[0] + pos_off[0],
                    initial_state.position_m[1] + pos_off[1],
                    initial_state.clearance_m,
                ),
                velocity_m_s=(
                    initial_state.velocity_m_s[0] + vel_off[0],
                    initial_state.velocity_m_s[1] + vel_off[1],
                    initial_state.velocity_m_s[2] + self.vertical_velocity_offset_m_s + vel_off[2],
                ),
                body_z_direction=req_body_z,
                roll_deg=initial_state.roll_deg,
                angular_velocity_rad_s=req_omega,
            )
            t0 = time.perf_counter()
            try:
                obs, rinfo = self._fast_single_reset(
                    save_name=save_name, initial_state=requested, timeout_s=timeout_s
                )
                nominal_check = (
                    envelope.check(obs, initial_state).as_dict()
                    if envelope is not None
                    else rinfo.initial_state_check
                )
                self.last_initial_state_check = nominal_check
                rinfo = replace(
                    rinfo,
                    requested_initial_state=asdict(initial_state),
                    initial_state_check=nominal_check,
                )
                self._pending_start = (self._pending_start[0], initial_state)
                attempts.append(
                    {
                        "attempt": attempt + 1,
                        "elapsed_s": time.perf_counter() - t0,
                        "within_envelope": True,
                    }
                )
                self.last_reset_attempts = attempts
                if self.post_reset_hook is not None:
                    self.post_reset_hook()
                return obs, rinfo
            except ResetError as exc:
                observed = self.observe()
                chk = envelope.check(observed, initial_state) if envelope is not None else None
                attempts.append(
                    {
                        "attempt": attempt + 1,
                        "elapsed_s": time.perf_counter() - t0,
                        "within_envelope": False,
                        "error": str(exc),
                        "observed_clearance_m": observed.position_m[2],
                        "observed_vz_m_s": observed.velocity_m_s[2],
                    }
                )
                pos_off[0] += initial_state.position_m[0] - observed.position_m[0]
                pos_off[1] += initial_state.position_m[1] - observed.position_m[1]
                pos_off[2] += initial_state.clearance_m - observed.position_m[2]
                vel_off[0] += initial_state.velocity_m_s[0] - observed.velocity_m_s[0]
                vel_off[1] += initial_state.velocity_m_s[1] - observed.velocity_m_s[1]
                vel_off[2] += initial_state.velocity_m_s[2] - observed.velocity_m_s[2]
                if chk is not None and not chk.checks["attitude_tilt"]:
                    req_body_z = (0.0, 0.0, 1.0)
                if chk is not None and not chk.checks["angular_speed"]:
                    req_omega = (0.0, 0.0, 0.0)
                print(
                    f"    [reset retry {attempt + 1}/{self.max_reset_attempts}] "
                    f"obs_z={observed.position_m[2]:.2f}m, obs_vz={observed.velocity_m_s[2]:.2f}m/s",
                    flush=True,
                )

        self.last_reset_attempts = attempts
        raise ResetError(f"runtime reset outside envelope after {self.max_reset_attempts} attempts")

    def _fast_single_reset(
        self,
        *,
        save_name: str | None = None,
        initial_state: InitialState | None = None,
        timeout_s: float = 45.0,
    ) -> tuple[Observation, ResetInfo]:
        if self._session_active:
            raise ResetError("exit the control session before loading a save")
        if initial_state is not None and not isinstance(initial_state, InitialState):
            raise ConfigurationError("initial_state must be an InitialState")

        conn = self._require_connection()
        self._require_observation_config()
        self._require_episode_config()
        self._episode = None
        self._pending_start = None
        self.last_initial_state_check = None

        configured = self._scenario_config().get("save_name")
        name = save_name if save_name is not None else configured
        if is_tbd(name) or not isinstance(name, str) or not name.strip():
            raise ConfigurationError("reset save_name is TBD; pass save_name explicitly")
        name = name.strip()

        started, scene, vessel, loads = self._load_named_save(name, timeout_s=timeout_s)
        check = None
        requested = None
        try:
            h = self._ensure_handles(vessel)
            required_vessel = self._scenario_config().get("required_vessel_name")
            if required_vessel is not None:
                target = self.config.raw["target_body"]
                v_name = vessel.name
                if v_name != required_vessel or h["body_name"] != target:
                    raise ResetError(
                        f"save {name!r} loaded {v_name!r} at {h['body_name']!r}; expected {required_vessel!r} at {target!r}"
                    )
            else:
                v_name = vessel.name
            self._neutralize_controls(vessel)
            self._controlled_vessel = None
            if initial_state is None:
                main_names = self._main_engine_fuel_resources()
                rcs_names = self._rcs_resource_names()
                with KRPCBatcher(conn) as b:
                    self._queue_tick_telemetry(h, main_names, rcs_names)
                vals = b.execute()
                ut_s, _, _, raw = self._decode_tick_telemetry(vals, h, main_names, rcs_names, None)
                observation = self._observation_from_sample(raw)
                sample = self._tick_contact_sample(raw)
            else:
                observation = self._apply_initial_state(initial_state)
                requested = asdict(initial_state)
                check = self._check_initial_envelope(observation, initial_state)
                ut_s = float(conn.space_center.ut)
                sample = self._contact_sample(observation, ut_s)
            self._episode = initialize_episode(ut_s, sample, observation, self._require_safety_config())
            self._episode.done = False
        except ResetError:
            raise
        except Exception as exc:
            raise ResetError(str(exc)) from exc

        self.last_reset_save_name = name
        self._pending_start = (vessel, initial_state)
        self.last_initial_state_check = check
        return observation, ResetInfo(
            save_name=name,
            ut_s=ut_s,
            game_state_loads=loads,
            scene=scene,
            vessel_name=v_name,
            elapsed_s=time.monotonic() - started,
            mode="runtime_initial_state" if initial_state is not None else "named_save",
            requested_initial_state=requested,
            initial_state_check=check,
        )

    def _end_control(self, conn: Any, error: BaseException | None = None) -> None:
        self._last_held_raw = None
        self._session_ut = None
        try:
            with KRPCBatcher(conn) as b:
                if self._controlled_vessel is not None and self._handles is not None and self._handles["vessel"] == self._controlled_vessel:
                    ctrl = self._handles["control"]
                    ctrl.throttle = 0.0
                    ctrl.pitch = 0.0
                    ctrl.yaw = 0.0
                    ctrl.roll = 0.0
                    ctrl.forward = 0.0
                    ctrl.right = 0.0
                    ctrl.up = 0.0
                    ctrl.rcs = False
                if self._tick_held:
                    conn.krpc.release_tick()
            b.execute()
            self._controlled_vessel = None
            self._tick_held = False
        except Exception as exc:
            self._tick_held = False
            if error is None:
                raise TickError(str(exc)) from exc
            error.add_note(str(exc))

    @contextmanager
    def control_session(self) -> Iterator["BatchedKSPEnv"]:
        if self._session_active:
            raise TickError("a control session is already active")
        conn = self._require_connection()
        self._session_active = True
        error = None
        try:
            try:
                if self._pending_start is not None:
                    vessel = self._pending_start[0]
                else:
                    vessel = self._require_flight()
                h = self._ensure_handles(vessel)
                main_names = self._main_engine_fuel_resources()
                rcs_names = self._rcs_resource_names()
                self._tick_held = True
                # Pipeline unpause + physics-tick hold + initial telemetry in 1 TCP RTT
                pipe = KRPCPipeline(conn)
                with pipe.add_batch():
                    conn.krpc.paused = False
                    conn.krpc.next_tick()
                with pipe.add_batch():
                    self._queue_tick_telemetry(h, main_names, rcs_names)
                _, vals = pipe.execute(keep_tick_held=False)
                ut_now, scene, active, raw = self._decode_tick_telemetry(
                    vals, h, main_names, rcs_names, self._episode, expected_ut=None
                )
                if scene != "flight":
                    raise VesselError(f"Flight scene required, current scene is {scene}")
                if active != vessel:
                    raise VesselError("active vessel changed while entering control session")
                self._session_ut = ut_now
                self._session_vessel = vessel
                self._last_held_raw = (ut_now, raw)
            except KSPEnvError:
                raise
            except Exception as exc:
                raise TickError(f"could not start control session: {exc}") from exc
            yield self
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._session_active = False
            self._session_vessel = None
            self._last_held_raw = None
            if self._tick_held:
                self._end_control(conn, error)

    def observe_episode_start(self, *, require_initial_envelope: bool = False) -> tuple[Observation, float, bool]:
        if not self._session_active or not self._tick_held:
            raise TickError("hold a control session before observing the episode start")
        episode = self._episode
        if self._pending_start is None or episode is None:
            raise ResetError("observe_episode_start requires a fresh reset before any step")
        reset_vessel, requested = self._pending_start
        self._pending_start = None
        if reset_vessel != self._session_vessel:
            raise ResetError("active vessel changed between reset and the first decision")

        conn = self._require_connection()
        if self._last_held_raw is not None and self._last_held_raw[0] == self._session_ut:
            ut, raw = self._last_held_raw
        else:
            ut = self._check_session_boundary(conn)
            raw = self._tick_sample(conn, reset_vessel, ut, episode)
            self._last_held_raw = (ut, raw)

        elapsed = ut - episode.started_ut_s
        if elapsed < 0:
            raise ResetError("game UT moved backwards between reset and the first decision")
        observation = self._observation_from_sample(raw)
        sample = self._tick_contact_sample(raw)

        previous_contact = episode.contact
        safety = self._require_safety_config()
        horizon = self._episode_horizon_s()
        for telemetry, obs, dt in (
            (episode.previous_sample, episode.last_observation, 0.0),
            (sample, observation, elapsed),
        ):
            update_episode(episode, telemetry, obs, dt, safety, horizon)
            if episode.done or episode.contact != previous_contact:
                reason = episode.damage_reason or (episode.status if episode.done else "contact changed")
                raise ResetError(f"physical event before the first decision: {reason}")
        self.last_initial_state_check = self._check_initial_envelope(
            observation, requested, required=require_initial_envelope
        )
        self._episode = initialize_episode(ut, sample, observation, safety)
        return observation, ut, self._episode.contact

    def _advance(self, conn: Any, action: Action, interval: float | None) -> StepResult:
        """Zero-dwell batched physics-tick advance (1 RPC per physics tick)."""
        timeout = require_number(self.config.timeout_s, "timeout_s")
        if timeout <= 0:
            raise ConfigurationError("timeout_s must be positive")
        deadline = time.monotonic() + timeout
        samples: list[dict[str, Any]] = []
        try:
            if self._session_active:
                if self._session_ut is None or self._session_vessel is None:
                    raise TickError("control session has no active held boundary")
                start = self._session_ut
                vessel = self._session_vessel
            else:
                start = self._hold_tick(conn)
                vessel = self._require_flight()

            h = self._ensure_handles(vessel)
            main_names = self._main_engine_fuel_resources()
            rcs_names = self._rcs_resource_names()
            safety = self._require_safety_config()
            horizon = self._episode_horizon_s()
            episode = replace(self._episode) if self._episode is not None else None

            if self._session_active and self._last_held_raw is not None and self._last_held_raw[0] == start:
                raw = self._last_held_raw[1]
            else:
                raw = self._tick_sample(conn, vessel, start, episode)
            samples.append(raw)
            observation = self._observation_from_sample(raw)
            sample = self._tick_contact_sample(raw)
            if episode is None:
                episode = initialize_episode(start, sample, observation, safety)
            dt_s = start - episode.previous_sample.ut_s
            if dt_s < 0:
                raise TickError("tick sample UT moved backwards")
            update_episode(episode, sample, observation, dt_s, safety, horizon)
            main_before = episode.main_fuel_used_kg
            rcs_before = episode.rcs_fuel_used_kg

            if time.monotonic() >= deadline:
                raise TickError("step exceeded its wall-clock timeout")

            action_applied = not episode.done
            ut = start
            ticks = 0
            lost_vessel = False

            if action_applied:
                est_dt = self._observed_tick_dt_s if 0.002 <= self._observed_tick_dt_s <= 0.1 else 0.02
                first_burst = (
                    1
                    if interval is None
                    else max(1, min(25, int(round(interval / est_dt))))
                )
                sync = self.tick_sync
                if sync is not None:
                    first_burst = sync.start_step(interval)
                    est_dt = sync.physics_dt_s
                first_iteration = True

                while True:
                    if time.monotonic() >= deadline:
                        raise TickError("step exceeded its wall-clock timeout")

                    if first_iteration:
                        burst_ticks = first_burst
                        first_iteration = False
                        check_pre_ut = True
                    else:
                        rem = max(0.0, (interval or 0.0) - (ut - start))
                        burst_ticks = max(1, min(10, int(math.ceil(rem / est_dt - 1e-6))))
                        check_pre_ut = False

                    vz_now = float(observation.velocity_m_s[2])
                    safe_airborne_floor_m = max(1.8, -min(0.0, vz_now) * 0.30 + 0.6)
                    already_stabilizing_safely = (
                        episode.contact
                        and episode.status == "stabilizing"
                        and episode.touchdown is not None
                        and (episode.stable_time_s + 0.25 < safety["stable_window_s"])
                    )
                    lightweight_intermediate = (
                        burst_ticks > 1
                        and (
                            (
                                not episode.contact
                                and sample.clearance_m is not None
                                and safe_airborne_floor_m < sample.clearance_m < 1900.0
                            )
                            or (sync is None and already_stabilizing_safely)
                        )
                        and sample.horizontal_error_m < 900.0
                        and observation.main_engine_fuel > 5.0
                        and (episode.elapsed_s + 0.5 < horizon)
                    )

                    def _make_head_batch(target_pipe: KRPCPipeline, is_first: bool) -> None:
                        with target_pipe.add_batch():
                            if is_first or sync is not None:
                                conn.space_center.ut
                            if is_first:
                                self._queue_write_action(h, action, unpause=False)
                            conn.krpc.next_tick()

                    if sync is not None:
                        sub_plans = [(True, modes) for modes in sample_groups(burst_ticks, lightweight_intermediate)]
                    elif lightweight_intermediate or burst_ticks == 1:
                        sub_plans: list[tuple[bool, list[str]]] = [
                            (
                                True,
                                [
                                    "ut_only" if k < burst_ticks - 1 else "full_final"
                                    for k in range(burst_ticks)
                                ],
                            )
                        ]
                    elif burst_ticks == 2:
                        sub_plans = [
                            (True, []),
                            (False, ["full_chain", "full_final"]),
                        ]
                    else:
                        sub_plans = [(True, ["full_chain"])]
                        for _ in range(1, burst_ticks - 2):
                            sub_plans.append((False, ["full_chain"]))
                        sub_plans.append((False, ["full_chain", "full_final"]))

                    is_first_head = check_pre_ut
                    last_tick_dt = est_dt
                    had_fallback = False

                    for include_head, sub_modes in sub_plans:
                        if time.monotonic() >= deadline:
                            raise TickError("step exceeded its wall-clock timeout before next group")
                        sub_pipe = KRPCPipeline(conn)
                        sub_pipe.response_deadline = deadline
                        if include_head:
                            _make_head_batch(sub_pipe, is_first_head)
                        for t_mode in sub_modes:
                            with sub_pipe.add_batch():
                                if t_mode == "ut_only":
                                    conn.space_center.ut
                                    conn.krpc.next_tick()
                                elif t_mode == "full_chain":
                                    self._queue_tick_telemetry(h, main_names, rcs_names)
                                    conn.krpc.next_tick()
                                else:
                                    self._queue_tick_telemetry(h, main_names, rcs_names)

                        if sync is not None:
                            pairs = sync.exchange(sub_pipe, ut, sub_modes, write_action=is_first_head)
                        else:
                            pairs = sub_pipe.execute_raw()
                        telem_pairs = pairs
                        if include_head:
                            head_batch, head_resp = pairs[0]
                            head_vals = _decode_batch_response(
                                conn, head_resp, head_batch.return_types
                            )
                            if is_first_head or sync is not None:
                                pre_ut = float(head_vals[0])
                                if sync is not None:
                                    sync.check(ut, pre_ut, "boundary")
                                elif pre_ut != ut:
                                    raise TickError(
                                        f"tick hold expired before applying controls (expected {ut}, got {pre_ut})"
                                    )
                                is_first_head = False
                            telem_pairs = pairs[1:]

                        for (t_batch, t_resp), t_mode in zip(
                            telem_pairs, sub_modes, strict=True
                        ):
                            if t_mode == "ut_only":
                                u_vals = _decode_batch_response(
                                    conn, t_resp, t_batch.return_types
                                )
                                next_ut = float(u_vals[0])
                                tick_dt = next_ut - ut if sync is None else sync.check(ut, next_ut, "ut_only")
                                if tick_dt <= 0 or not math.isfinite(tick_dt):
                                    raise TickError(
                                        f"physics tick did not advance game UT by a finite duration: {tick_dt:g} s"
                                    )
                                last_tick_dt = tick_dt
                                if 0.002 <= tick_dt <= 0.1:
                                    self._observed_tick_dt_s = tick_dt
                                    est_dt = tick_dt
                                ticks += 1
                                ut = next_ut
                                episode.elapsed_s += tick_dt
                                if episode.contact and episode.status == "stabilizing":
                                    episode.stable_time_s += tick_dt
                                continue

                            chain_next = t_mode == "full_chain"
                            try:
                                telem_vals = _decode_batch_response(
                                    conn, t_resp, t_batch.return_types
                                )
                                if chain_next:
                                    telem_vals = telem_vals[:-1]
                                next_ut, scene_after, active_after, raw = self._decode_tick_telemetry(
                                    telem_vals, h, main_names, rcs_names, episode, expected_ut=None
                                )
                            except Exception as exc:
                                if sync is not None and isinstance(exc, TickError):
                                    raise
                                had_fallback = True
                                with KRPCBatcher(conn) as fb:
                                    conn.space_center.ut
                                    conn.krpc.game_scene
                                    conn.space_center.active_vessel
                                fb_ut, fb_scene, active = fb.execute()
                                next_ut = float(fb_ut)
                                tick_dt = next_ut - ut if sync is None else sync.check(ut, next_ut, "fallback")
                                if tick_dt <= 0 or not math.isfinite(tick_dt):
                                    raise TickError(f"physics tick did not advance UT: {tick_dt:g} s")
                                ticks += 1
                                ut = next_ut
                                if _enum_name(fb_scene) != "flight":
                                    raise VesselError("Flight scene left during a step")
                                if active != vessel:
                                    debris = _enum_name(getattr(active, "type", "")) == "debris"
                                    if self._episode is None or (active is not None and not debris):
                                        raise VesselError("active vessel changed during a step")
                                    lost_vessel = True
                                    record_damage(episode, "debris" if debris else "vessel_destroyed")
                                    episode.elapsed_s += tick_dt
                                    break
                                self._ensure_handles(vessel, refresh_legs=True)
                                raw = self._tick_sample(conn, vessel, ut, episode)
                                samples.append(raw)
                                observation = self._observation_from_sample(raw)
                                sample = self._tick_contact_sample(raw)
                                update_episode(episode, sample, observation, tick_dt, safety, horizon)
                                break

                            tick_dt = next_ut - ut if sync is None else sync.check(ut, next_ut, "full")
                            if tick_dt <= 0 or not math.isfinite(tick_dt):
                                raise TickError(
                                    f"physics tick did not advance game UT by a finite duration: {tick_dt:g} s"
                                )
                            last_tick_dt = tick_dt
                            if 0.002 <= tick_dt <= 0.1:
                                self._observed_tick_dt_s = tick_dt
                                est_dt = tick_dt
                            ticks += 1
                            ut = next_ut
                            if scene_after != "flight":
                                raise VesselError("Flight scene left during a step")
                            if active_after != vessel:
                                debris = _enum_name(getattr(active_after, "type", "")) == "debris"
                                if self._episode is None or (active_after is not None and not debris):
                                    raise VesselError("active vessel changed during a step")
                                lost_vessel = True
                                record_damage(episode, "debris" if debris else "vessel_destroyed")
                                episode.elapsed_s += tick_dt
                                break
                            samples.append(raw)
                            observation = self._observation_from_sample(raw)
                            sample = self._tick_contact_sample(raw)
                            update_episode(episode, sample, observation, tick_dt, safety, horizon)
                            if episode.done or interval is None:
                                break

                        if episode.done or lost_vessel or had_fallback or interval is None:
                            break

                    if episode.done or lost_vessel or had_fallback or interval is None:
                        break
                    tolerance = min(last_tick_dt / 4, ticks * math.ulp(ut) + interval * 2**-24)
                    if ut - start >= interval - tolerance:
                        break
                if sync is not None and not episode.done and not lost_vessel:
                    if ticks != first_burst or (interval is not None and not math.isclose(
                            ut - start, interval, rel_tol=0., abs_tol=max(1e-8, 8 * math.ulp(start)))):
                        raise TickError(f"incomplete fixed control step: got {ticks} of {first_burst} ticks "
                                        f"over {ut - start:.9g} s")
            else:
                # Zero-duration terminal delivery: still verify hold did not expire
                if self._read_ut(conn) != ut:
                    raise TickError("tick hold expired before delivering terminal state")

            if time.monotonic() >= deadline:
                raise TickError("step exceeded its wall-clock timeout")
            if self._session_active and not lost_vessel:
                self._last_held_raw = (ut, samples[-1])
        except InfrastructureError as exc:
            self._last_held_raw = None
            exc.tick_samples = tuple(samples)
            raise
        except KSPEnvError:
            self._last_held_raw = None
            raise
        except (ConnectionError, EOFError) as exc:
            self._last_held_raw = None
            error = KSPConnectionError(str(exc))
            error.tick_samples = tuple(samples)
            raise error from exc
        except Exception as exc:
            self._last_held_raw = None
            error = TickError(str(exc))
            error.tick_samples = tuple(samples)
            raise error from exc

        self._episode = episode
        duration = interval if interval is not None else ut - start
        control_hz = 1.0 / duration if duration else None
        info = episode_info(
            episode,
            sample,
            start,
            ut,
            ticks,
            interval,
            control_hz,
            safety,
            vessel_destroyed=lost_vessel or sample.vessel_destroyed or sample.vessel_type == "debris",
            observation_stale=lost_vessel,
        )
        info.update(
            action_applied=action_applied,
            step_main_fuel_used_kg=episode.main_fuel_used_kg - main_before,
            step_rcs_fuel_used_kg=episode.rcs_fuel_used_kg - rcs_before,
        )
        info["tick_samples"] = samples
        return StepResult(
            observation=observation,
            info=info,
            terminated=episode.status in {"safe_landing", "crash", "fuel_exhausted"},
            truncated=episode.status in {"timeout", "out_of_bounds"},
        )
