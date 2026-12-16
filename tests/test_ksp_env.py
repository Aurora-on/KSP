"""Offline tests for the KSP environment adapter.

No game, kRPC server, NumPy or Gymnasium is required.
"""

import dataclasses
import hashlib
import importlib.util
import math
import sys
import tempfile
import unittest
from ctypes import c_float
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ksp_env import (
    OBSERVATION_VECTOR_FIELDS,
    Action,
    ConfigurationError,
    EnvConfig,
    EpisodeDoneError,
    InfrastructureError,
    InitialState,
    KSPConnectionError,
    KSPEnv,
    Observation,
    ResetError,
    SnapshotError,
    StepResult,
    TickError,
    VesselError,
    is_tbd,
    load_config,
    require_defined,
    require_number,
)
from ksp_env.geometry import quaternion_conjugate, rotate_vector, transform_attitude, transform_body_vector


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "ksp_adapter_test.toml"
MUN_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "ksp_mun_test.toml"


class ConfigurationTests(unittest.TestCase):
    def test_adapter_test_profile_is_complete_but_not_task_ready(self):
        config = load_config(CONFIG_PATH)
        env = KSPEnv(config)
        env._require_observation_config()
        env._require_action_config()
        self.assertEqual(config.raw["status"], "adapter_test_only")
        self.assertEqual(config.raw["target_body"], "Kerbin")
        self.assertEqual(config.raw["scenario"]["save_name"], "persistent")
        self.assertEqual(config.raw["observation"]["frame"], "target_surface")
        self.assertEqual(config.raw["action"]["rcs_semantics"], "normalized_input")
        for key in ("initial_state_ready", "success_thresholds_ready", "reset_step_validated"):
            self.assertFalse(config.raw[key])

    def test_mun_adapter_test_profile_is_complete_but_not_task_ready(self):
        config = load_config(MUN_CONFIG_PATH)
        env = KSPEnv(config)
        env._require_observation_config()
        env._require_action_config()
        self.assertEqual(config.raw["status"], "adapter_test_only")
        self.assertEqual(config.raw["target_body"], "Mun")
        self.assertEqual(config.raw["scenario"]["save_name"], "Mun landing 1")
        self.assertEqual(config.raw["scenario"]["target_position"], [0.0, 140.5, 0.0])
        self.assertEqual(
            config.raw["observation"]["main_engine_fuel_resources"],
            ["LiquidFuel", "Oxidizer"],
        )
        self.assertEqual(
            config.raw["observation"]["body_to_task_reflection"],
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        )
        for key in ("initial_state_ready", "success_thresholds_ready", "reset_step_validated"):
            self.assertFalse(config.raw[key])

    def test_repository_config_loads(self):
        config = load_config()
        self.assertEqual(config.address, "127.0.0.1")
        self.assertEqual(config.rpc_port, 50000)
        self.assertEqual(config.stream_port, 50001)
        self.assertEqual(config.server_version, "0.7.0")
        self.assertEqual(config.raw["target_body"], "Mun")
        self.assertEqual(config.raw["scenario"]["target_position"], [0.0, 140.5, 0.0])

    def test_observation_reflection_must_be_a_reflection(self):
        config = load_config(MUN_CONFIG_PATH)
        env = KSPEnv(config)
        config.raw["observation"]["body_to_task_reflection"] = [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        with self.assertRaises(ConfigurationError):
            env._body_to_task_reflection()

    def test_tbd_helpers_are_explicit(self):
        self.assertTrue(is_tbd("TBD"))
        self.assertTrue(is_tbd(" tbd "))
        self.assertFalse(is_tbd("0.1"))
        with self.assertRaises(ConfigurationError):
            require_defined("TBD", "value")
        with self.assertRaises(ConfigurationError):
            require_number("TBD", "value")
        self.assertEqual(require_number(2.5, "value"), 2.5)

    def test_invalid_connection_block_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            path.write_text(
                "\n".join(
                    [
                        "[connection]",
                        'address = "127.0.0.1"',
                        "rpc_port = 0",
                        "stream_port = 50001",
                        'client_version = "0.7.0"',
                        'server_version = "0.7.0"',
                        'game_version = "1.12.5"',
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigurationError):
                load_config(path)

    def test_missing_config_is_reported(self):
        with self.assertRaises(ConfigurationError):
            load_config("/definitely/not/a/config.toml")


class ContractTests(unittest.TestCase):
    def test_valid_observation(self):
        observation = Observation(
            position_m=(1.0, 2.0, 3.0),
            velocity_m_s=(0.0, 0.0, -1.0),
            attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
            main_engine_fuel=12.5,
        )
        self.assertEqual(observation.position_m, (1.0, 2.0, 3.0))
        self.assertEqual(observation.main_engine_fuel, 12.5)

    def test_observation_vector_matches_simulator_layout(self):
        observation = Observation(
            position_m=(1.0, 2.0, 3.0),
            velocity_m_s=(4.0, 5.0, 6.0),
            attitude_quaternion=(0.1, 0.2, 0.3, 0.4),
            angular_velocity_rad_s=(7.0, 8.0, 9.0),
            main_engine_fuel=12.5,
        )
        self.assertEqual(observation.attitude_quaternion_wxyz, (0.4, 0.1, 0.2, 0.3))
        vector = observation.as_vector()
        self.assertEqual(len(vector), 14)
        self.assertEqual(vector[:3], (1.0, 2.0, 3.0))
        self.assertEqual(vector[3:6], (4.0, 5.0, 6.0))
        self.assertEqual(vector[6:10], (0.4, 0.1, 0.2, 0.3))
        self.assertEqual(vector[10:13], (7.0, 8.0, 9.0))
        self.assertEqual(vector[13], 12.5)
        self.assertEqual(
            OBSERVATION_VECTOR_FIELDS,
            ("position", "velocity", "attitude_quaternion", "angular_velocity", "main_engine_fuel"),
        )

    def test_simulator_action_mapping_matches_measured_apollo_axes(self):
        action = Action.from_simulator_vector((0.25, 0.1, -0.2, 0.3))
        self.assertAlmostEqual(action.main_engine_throttle, 0.25)
        self.assertAlmostEqual(action.rcs_pitch, 0.1)
        self.assertAlmostEqual(action.rcs_yaw, -0.2)
        self.assertAlmostEqual(action.rcs_roll, 0.3)
        self.assertEqual(action.as_simulator_vector(), (0.25, 0.1, -0.2, 0.3))
        with self.assertRaises(ValueError):
            Action.from_simulator_vector((0.0, 0.0, 0.0))

    def test_action_from_vector_requires_explicit_order(self):
        action = Action.from_vector(
            (0.25, 0.1, -0.2, 0.3),
            order=(
                "main_engine_throttle",
                "rcs_pitch",
                "rcs_yaw",
                "rcs_roll",
            ),
        )
        self.assertAlmostEqual(action.main_engine_throttle, 0.25)
        self.assertAlmostEqual(action.rcs_pitch, 0.1)
        self.assertAlmostEqual(action.rcs_yaw, -0.2)
        self.assertAlmostEqual(action.rcs_roll, 0.3)
        with self.assertRaises(ValueError):
            Action.from_vector((0.0, 0.0, 0.0, 0.0), order=(
                "main_engine_throttle",
                "rcs_pitch",
                "rcs_pitch",
                "rcs_roll",
            ))
        with self.assertRaises(ValueError):
            Action.from_vector((0.0, 0.0, 0.0), order=(
                "main_engine_throttle",
                "rcs_pitch",
                "rcs_yaw",
            ))

    def test_observation_rejects_nonfinite_and_zero_quaternion(self):
        with self.assertRaises(ValueError):
            Observation(
                position_m=(math.nan, 0.0, 0.0),
                velocity_m_s=(0.0, 0.0, 0.0),
                attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
                angular_velocity_rad_s=(0.0, 0.0, 0.0),
                main_engine_fuel=0.0,
            )
        with self.assertRaises(ValueError):
            Observation(
                position_m=(0.0, 0.0, 0.0),
                velocity_m_s=(0.0, 0.0, 0.0),
                attitude_quaternion=(0.0, 0.0, 0.0, 0.0),
                angular_velocity_rad_s=(0.0, 0.0, 0.0),
                main_engine_fuel=0.0,
            )

    def test_quaternion_body_mapping(self):
        quarter = math.sqrt(0.5)
        body_to_task = (quarter, 0.0, 0.0, quarter)
        vector = transform_body_vector((0.0, 1.0, 0.0), body_to_task)
        for actual, expected in zip(vector, (0.0, 0.0, 1.0), strict=True):
            self.assertAlmostEqual(actual, expected)
        attitude = transform_attitude(body_to_task, body_to_task)
        for actual, expected in zip(attitude, (0.0, 0.0, 0.0, 1.0), strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_action_ranges(self):
        self.assertEqual(Action().main_engine_throttle, 0.0)
        with self.assertRaises(ValueError):
            Action(rcs_pitch=1.01)
        with self.assertRaises(ValueError):
            Action(main_engine_throttle=-0.01)
        with self.assertRaises(ValueError):
            Action(rcs_roll=math.nan)

    def test_step_result_keeps_reward_undefined(self):
        observation = Observation(
            position_m=(0.0, 0.0, 0.0),
            velocity_m_s=(0.0, 0.0, 0.0),
            attitude_quaternion=(0.0, 0.0, 0.0, 1.0),
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
            main_engine_fuel=1.0,
        )
        result = StepResult(observation=observation, info={"episode_evaluated": False})
        self.assertIsNone(result.reward)
        self.assertFalse(result.terminated)
        self.assertFalse(result.truncated)
        self.assertFalse(result.info["episode_evaluated"])


class AdapterTests(unittest.TestCase):
    def test_construction_does_not_connect(self):
        env = KSPEnv.from_config()
        self.assertFalse(env.connected)
        with self.assertRaises(KSPConnectionError):
            env.read_diagnostic_state()
        env.close()
        env.close()

    def test_reset_and_step_refuse_unresolved_configuration(self):
        config = load_config()
        config.raw["scenario"]["save_name"] = "TBD"
        config.raw["action"]["rcs_semantics"] = "TBD"
        env = KSPEnv(config, connection=object())
        with self.assertRaises(ConfigurationError):
            env.reset()
        with self.assertRaises(ConfigurationError):
            env.step(Action())

    def test_infrastructure_errors_are_separate(self):
        for error in (KSPConnectionError, ResetError, TickError, VesselError):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, InfrastructureError))

    def test_config_dataclass_is_frozen(self):
        config = EnvConfig(
            address="127.0.0.1",
            rpc_port=50000,
            stream_port=50001,
            client_version="0.7.0",
            server_version="0.7.0",
            game_version="1.12.5",
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.address = "0.0.0.0"  # type: ignore[misc]


class _EnumValue:
    def __init__(self, name):
        self.name = name


class _FakeControl:
    def __init__(self):
        self.input_mode = 0
        self.sas = True
        self.reaction_wheels = True
        self.rcs = False
        self.forward = 0.0
        self.right = 0.0
        self.up = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.roll = 0.0
        self.throttle_writes = [0.0]

    @property
    def throttle(self):
        return self.throttle_writes[-1]

    @throttle.setter
    def throttle(self, value):
        self.throttle_writes.append(value)


class _FakeResources:
    def __init__(self):
        self.all = [
            SimpleNamespace(
                name="LiquidFuel", amount=12.0, max=12.0, density=5.0
            ),
            SimpleNamespace(
                name="Oxidizer", amount=4.0, max=4.0, density=5.0
            ),
        ]

    def has_resource(self, name):
        return any(resource.name == name for resource in self.all)

    def amount(self, name):
        if not self.has_resource(name):
            raise KeyError(name)
        return sum(resource.amount for resource in self.all if resource.name == name)


class _FakeBody:
    name = "Kerbin"
    reference_frame = "body"
    non_rotating_reference_frame = "non_rotating"

    def surface_reference_frame(self, latitude, longitude, altitude):
        return (latitude, longitude, altitude)


class _FakeOrbit:
    def __init__(self):
        self.body = _FakeBody()


class _FakeFlight:
    def __init__(self, vessel):
        self.vessel = vessel

    @property
    def surface_altitude(self):
        if self.vessel.situation.name in {"landed", "splashed"}:
            return 0.0
        return float(self.vessel.surface_altitude)


class _FakeVessel:
    def __init__(self):
        self.name = "FakeVessel"
        self.situation = _EnumValue("flying")
        self.surface_altitude = 1.0
        leg = SimpleNamespace(is_grounded=False, state=_EnumValue("deployed"))
        self.parts = SimpleNamespace(all=[1, 2, 3], legs=[leg])
        self.control = _FakeControl()
        self.resources = _FakeResources()
        self.orbit = _FakeOrbit()
        self.position = lambda frame: (1.0, 0.0, 0.0)
        self.velocity = lambda frame: (0.0, 0.0, -1.0)
        self.rotation = lambda frame: (
            (0.0, 0.0, 0.0, 1.0)
            if frame == "non_rotating"
            else (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))
        )
        self.reference_frame = "vessel"
        self.inertial_body_rate = (0.0, 0.0, 0.0)

    def angular_velocity(self, frame):
        if frame == self.reference_frame:
            return (0., 0., 0.)
        return rotate_vector(self.rotation(frame), self.inertial_body_rate)

    def flight(self, frame):
        return _FakeFlight(self)


class _FakeReferenceFrame:
    @staticmethod
    def create_relative(parent, rotation=None, **kwargs):
        return ("relative", parent, rotation, kwargs)


class _FakeDebug:
    def __init__(self, vessel):
        self.vessel = vessel
        self.calls = []

    def set_position(self, position, reference_frame=None):
        self.calls.append(("position", tuple(position)))
        self.vessel.position = lambda frame: tuple(position)
        self.vessel.surface_altitude = float(position[0])

    def set_velocity(self, velocity, reference_frame=None):
        self.calls.append(("velocity", tuple(velocity)))
        self.vessel.velocity = lambda frame: tuple(velocity)

    def set_direction(self, direction, roll, reference_frame=None, vessel=None):
        self.calls.append(("direction", tuple(direction), roll))

    def set_angular_velocity(self, angular_velocity, reference_frame=None, vessel=None):
        self.calls.append(("angular_velocity", tuple(angular_velocity)))
        self.angular_velocity_frame = reference_frame
        self.vessel.inertial_body_rate = rotate_vector(
            quaternion_conjugate(self.vessel.rotation(reference_frame)), angular_velocity
        )

    def fill_all_resources(self, vessel=None):
        self.calls.append(("fill_all_resources",))


class _FakeSpaceCenter:
    def __init__(self):
        self._ut = 100.0
        self.active_vessel = _FakeVessel()
        self.bodies = {"Kerbin": _FakeBody(), "Mun": _FakeBody()}
        self.can_save = True
        self.ReferenceFrame = _FakeReferenceFrame
        self.save_dir = None
        self.saved = []
        self.game_state_loads = 1

    @property
    def ut(self):
        return self._ut

    def save(self, name):
        self.saved.append(name)
        if self.save_dir is not None:
            (Path(self.save_dir) / f"{name}.sfs").write_text("fake save", encoding="utf-8")

    def load(self, name):
        self.game_state_loads += 1


class _FakeKRPC:
    def __init__(self, space_center):
        self.space_center = space_center
        self.game_scene = _EnumValue("flight")
        self.paused = False
        self.game_state_loads = 1
        self.calls = []
        self.tick_durations = None
        self.after_tick = None
        self.completed_ticks = 0
        self.on_next = None

    def hold_tick(self):
        self.calls.append("hold")

    def next_tick(self):
        self.calls.append("next")
        duration = 0.02 if self.tick_durations is None else next(self.tick_durations)
        self.space_center._ut += duration
        self.completed_ticks += 1
        if self.after_tick is not None:
            self.after_tick(self.completed_ticks)
        callback = self.on_next
        if callback is not None:
            self.on_next = None
            callback()

    def release_tick(self):
        self.calls.append("release")


class _FakeConnection:
    def __init__(self):
        self.space_center = _FakeSpaceCenter()
        self.krpc = _FakeKRPC(self.space_center)
        self.debug = _FakeDebug(self.space_center.active_vessel)
        self.closed = False

    def close(self):
        self.closed = True


class StepSequencingTests(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec("krpc") is None:
            # The only client type used by these in-process controls is this enum.
            module = SimpleNamespace(ControlInputMode=SimpleNamespace(override=1))
            self.enterContext(patch.dict(sys.modules, {"krpc.services.spacecenter": module}))

    def make_env(self, *, nominal=False, control_hz=10.0, horizon_s=90.0, stable_window_s=5.0):
        if nominal:
            config = load_config()
            config.raw["scenario"].update(
                target_position=[0.0, 0.0, 0.0],
                control_hz=control_hz,
                episode_horizon_s=horizon_s,
            )
            config.raw["observation"].update(
                frame="target_surface",
                main_engine_fuel_resources=["LiquidFuel"],
                body_to_task_reflection=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            )
            config.raw["action"].update(
                rcs_semantics="normalized_input",
                autopilot_inner_loop=False,
            )
            config.raw["safety"]["stable_window_s"] = stable_window_s
        else:
            config = load_config(CONFIG_PATH)
            config.raw["task"] = "powered_descent"
            config.raw["scenario"]["control_hz"] = control_hz
            config.raw["scenario"]["episode_horizon_s"] = horizon_s
            config.raw["observation"]["body_to_task_reflection"] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
            config.raw["safety"]["stable_window_s"] = stable_window_s
        connection = _FakeConnection()
        env = KSPEnv(config, connection=connection)
        self.addCleanup(env.close)
        return env, connection

    def test_step_holds_advances_and_releases(self):
        env, connection = self.make_env()
        result = env.step(Action(rcs_pitch=0.1, main_engine_throttle=0.5))
        self.assertEqual(
            connection.krpc.calls,
            ["hold", "next", "next", "next", "next", "next", "release"],
        )
        self.assertAlmostEqual(result.info["ut_delta_s"], 0.1)
        self.assertAlmostEqual(result.info["dt_s"], 0.1)
        self.assertEqual(result.info["physics_ticks"], 5)
        self.assertAlmostEqual(result.info["control_interval_s"], 0.1)
        self.assertTrue(result.info["episode_evaluated"])
        self.assertEqual(result.info["status"], "flying")
        self.assertFalse(result.terminated)
        self.assertFalse(result.truncated)
        self.assertEqual(connection.space_center.active_vessel.control.throttle, 0.5)
        self.assertTrue(connection.space_center.active_vessel.control.rcs)
        env.close()
        self.assertEqual(connection.space_center.active_vessel.control.throttle, 0.0)
        self.assertFalse(connection.space_center.active_vessel.control.rcs)
        self.assertTrue(connection.closed)

    def test_nominal_hold_samples_contact_and_part_loss_before_final_observation(self):
        env, connection = self.make_env(nominal=True)
        vessel = connection.space_center.active_vessel
        rpc = connection.krpc

        def simulate_contact(tick):
            if tick == 1:
                vessel.parts.legs[0].is_grounded = True
            elif tick == 2:
                vessel.parts.legs[0].state = _EnumValue("broken")
                vessel.situation = _EnumValue("landed")
            elif tick == 3:
                vessel.parts.legs[0].is_grounded = False
                vessel.parts.all.pop()
                vessel.situation = _EnumValue("flying")

        rpc.after_tick = simulate_contact
        action = Action(rcs_pitch=0.15, main_engine_throttle=0.3)
        result = env.step(action)
        self.assertEqual(vessel.control.throttle_writes.count(0.3), 1)
        self.assertEqual(rpc.calls, ["hold"] + ["next"] * 2 + ["release"])
        self.assertEqual(result.info["physics_ticks"], 2)
        self.assertAlmostEqual(result.info["control_interval_s"], 0.1)
        self.assertAlmostEqual(result.info["ut_delta_s"], 0.04)
        samples = result.info["tick_samples"]
        self.assertEqual(
            [s["situation"] for s in samples],
            ["flying", "flying", "landed"],
        )
        self.assertEqual([s["leg_count"] for s in samples], [1] * 3)
        self.assertEqual([s["grounded_legs"] for s in samples], [0, 1, 1])
        self.assertEqual([s["broken_legs"] for s in samples], [0, 0, 1])
        self.assertEqual([s["part_count"] for s in samples], [3, 3, 3])
        for i, sample in enumerate(samples):
            self.assertAlmostEqual(sample["ut_s"], result.info["ut_start_s"] + i * 0.02)
            expected_altitude = 0.0 if sample["situation"] in {"landed", "splashed"} else 1.0
            self.assertEqual(sample["position_m"], (0.0, 0.0, expected_altitude))
            self.assertEqual(sample["surface_altitude_m"], expected_altitude)
            self.assertEqual(sample["velocity_m_s"], (-1.0, 0.0, 0.0))
            self.assertAlmostEqual(
                KSPEnv._tilt_deg(sample["attitude_quaternion"]), 0.0
            )
            self.assertEqual(sample["angular_velocity_rad_s"], (0.0, 0.0, 0.0))
            self.assertAlmostEqual(sample["speed_m_s"], 1.0)
            self.assertAlmostEqual(sample["angular_speed_rad_s"], 0.0)
        self.assertEqual(result.info["ut_end_s"], samples[-1]["ut_s"])
        self.assertIsNone(result.reward)
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)
        self.assertTrue(result.info["episode_evaluated"])
        self.assertEqual(result.info["status"], "crash")
        self.assertEqual(result.info["damage_reason"], "broken_leg")
        self.assertTrue(result.info["damage_detected"])
        self.assertTrue(result.info["contact"])

    def test_variable_tick_lengths_use_actual_elapsed_ut(self):
        env, connection = self.make_env(nominal=True)
        durations = (0.018, 0.024, 0.040, 0.026)
        connection.krpc.tick_durations = iter(durations)
        info = env.step(Action()).info
        self.assertEqual(info["physics_ticks"], len(durations))
        self.assertAlmostEqual(info["ut_delta_s"], sum(durations))
        self.assertEqual(info["ut_delta_s"], info["ut_end_s"] - info["ut_start_s"])

    def test_task_control_rate_comes_from_configuration(self):
        env, connection = self.make_env(nominal=True)
        env.config.raw["scenario"]["control_hz"] = 25
        self.assertEqual(env.step(Action()).info["physics_ticks"], 2)
        self.assertEqual(connection.krpc.calls, ["hold", "next", "next", "release"])

    def test_float_physics_tick_roundoff_does_not_add_a_sixth_tick(self):
        env, connection = self.make_env(nominal=True)
        connection.space_center._ut = 367.78
        connection.krpc.tick_durations = iter([c_float(0.02).value] * 5)
        self.assertEqual(env.step(Action()).info["physics_ticks"], 5)

    def test_explicit_step_tick_on_nominal_task_advances_only_one_tick(self):
        env, connection = self.make_env(nominal=True)
        info = env.step_tick(Action()).info
        self.assertEqual(connection.krpc.calls, ["hold", "next", "release"])
        self.assertAlmostEqual(info["ut_delta_s"], 0.02)
        self.assertEqual(info["physics_ticks"], 1)

    def test_non_advancing_reversed_and_nonfinite_ticks_fail_and_release(self):
        for bad_duration in (0.0, -0.02, math.nan):
            with self.subTest(bad_duration=bad_duration):
                env, connection = self.make_env(nominal=True)
                connection.krpc.tick_durations = iter([0.02, bad_duration])
                with self.assertRaises(TickError):
                    env.step(Action(main_engine_throttle=0.5))
                self.assertEqual(connection.krpc.calls, ["hold", "next", "next", "release"])
                self.assertEqual(connection.space_center.active_vessel.control.throttle, 0.0)

    def test_hold_expiring_during_observation_fails_without_returning_mixed_state(self):
        env, connection = self.make_env(nominal=True)
        vessel = connection.space_center.active_vessel

        def read_after_lost_hold(frame):
            if connection.krpc.completed_ticks == 5:
                connection.space_center._ut += 0.02
            return (0.0, 0.0, 1.0)

        vessel.position = read_after_lost_hold
        with self.assertRaises(TickError):
            env.step(Action(main_engine_throttle=0.5))
        self.assertEqual(connection.krpc.calls, ["hold"] + ["next"] * 5 + ["release"])
        self.assertEqual(vessel.control.throttle, 0.0)

    def test_slow_transport_times_out_despite_advancing_ut(self):
        env, connection = self.make_env(nominal=True)
        with patch("ksp_env.env.time.monotonic", return_value=0.0) as clock:
            def exceed_timeout(tick):
                clock.return_value = env.config.timeout_s + 1.0

            connection.krpc.after_tick = exceed_timeout
            with self.assertRaises(TickError):
                env.step(Action(main_engine_throttle=0.5))
        self.assertEqual(connection.krpc.calls, ["hold", "next", "release"])
        self.assertEqual(connection.space_center.active_vessel.control.throttle, 0.0)

    def test_vessel_loss_or_switch_aborts_without_commanding_replacement(self):
        for replacement in (None, _FakeVessel()):
            with self.subTest(replacement=replacement):
                env, connection = self.make_env(nominal=True)
                old = connection.space_center.active_vessel
                if replacement is not None:
                    replacement.control.throttle = 0.23

                def change_vessel(tick):
                    connection.space_center.active_vessel = replacement

                connection.krpc.after_tick = change_vessel
                with self.assertRaises(VesselError) as failed:
                    env.step(Action(main_engine_throttle=0.5))
                samples = failed.exception.tick_samples
                self.assertEqual([sample["ut_s"] for sample in samples], [100.0])
                self.assertEqual(samples[0]["situation"], "flying")
                self.assertEqual(connection.krpc.calls, ["hold", "next", "release"])
                self.assertEqual(old.control.throttle, 0.0)
                if replacement is not None:
                    self.assertEqual(replacement.control.throttle, 0.23)

    def test_step_resumes_a_paused_game_at_the_held_tick(self):
        env, connection = self.make_env(nominal=True)
        connection.krpc.paused = True
        result = env.step(Action())
        self.assertFalse(connection.krpc.paused)
        self.assertEqual(result.info["physics_ticks"], 5)

    def test_control_session_keeps_shared_boundary_between_policy_actions(self):
        env, connection = self.make_env(nominal=True)
        throttle_by_tick = []
        control = connection.space_center.active_vessel.control
        connection.krpc.after_tick = lambda tick: throttle_by_tick.append(control.throttle)
        with env.control_session():
            # An accidental nested session must leave the original hold intact.
            with self.assertRaises(TickError):
                with env.control_session():
                    self.fail("nested control session reopened a held physics tick")
            first = env.step(Action(main_engine_throttle=0.25))
            second = env.step(Action(main_engine_throttle=0.75))
            self.assertEqual(connection.krpc.calls, ["hold"] + ["next"] * 10)
        self.assertEqual(connection.krpc.calls[-1], "release")
        self.assertEqual(throttle_by_tick, [0.25] * 5 + [0.75] * 5)
        self.assertEqual(first.info["ut_end_s"], second.info["ut_start_s"])
        self.assertAlmostEqual(second.info["ut_end_s"] - first.info["ut_start_s"], 0.2)

    def test_held_episode_start_matches_first_tick_and_excludes_uncontrolled_fuel_and_time(self):
        env, conn = self.make_env(nominal=True)
        vessel = conn.space_center.active_vessel
        conn.space_center.load = lambda name: setattr(conn.krpc, "game_state_loads", 2)
        reset_obs, reset = env.reset(save_name="base")
        conn.space_center._ut += 0.2
        vessel.surface_altitude += 3.0
        vessel.resources.all[0].amount -= 1.0
        with self.assertRaises(TickError):
            env.observe_episode_start()
        with env.control_session():
            obs, ut, contact = env.observe_episode_start()
            self.assertAlmostEqual(ut, reset.ut_s + 0.2)
            self.assertAlmostEqual(obs.position_m[2], reset_obs.position_m[2] + 3.0)
            self.assertEqual(obs.main_engine_fuel, reset_obs.main_engine_fuel - 5.0)
            self.assertFalse(contact)
            result = env.step(Action())
            self.assertEqual(ut, result.info["episode_started_ut_s"])
            self.assertEqual(ut, result.info["ut_start_s"])
            self.assertEqual(obs.position_m, result.info["tick_samples"][0]["position_m"])
            self.assertEqual(result.info["main_fuel_used_kg"], 0.0)
            self.assertAlmostEqual(result.info["episode_time_s"], result.info["dt_s"])
            with self.assertRaises(ResetError):
                env.observe_episode_start()

    def test_held_episode_start_requires_fresh_reset_and_rejects_intervening_events(self):
        env, _ = self.make_env()
        with env.control_session(), self.assertRaises(ResetError):
            env.observe_episode_start()
        for scenario in ("step", "part_loss", "touchdown", "fuel_exhausted", "active vessel"):
            with self.subTest(scenario=scenario):
                env, conn = self.make_env(nominal=True)
                conn.space_center.load = lambda name: setattr(conn.krpc, "game_state_loads", 2)
                env.reset(save_name="base")
                vessel = conn.space_center.active_vessel
                if scenario == "step":
                    env.step(Action())
                elif scenario == "part_loss":
                    vessel.parts.all.pop()
                elif scenario == "touchdown":
                    vessel.situation = _EnumValue("landed")
                elif scenario == "fuel_exhausted":
                    vessel.resources.all[0].amount = 0.0
                else:
                    conn.space_center.active_vessel = _FakeVessel()
                with env.control_session(), self.assertRaises(ResetError):
                    env.observe_episode_start()

    def test_control_session_releases_after_client_exception_and_can_be_reused(self):
        env, connection = self.make_env(nominal=True)
        with self.assertRaisesRegex(ValueError, "invalid policy output"):
            with env.control_session():
                env.step(Action(main_engine_throttle=0.7))
                raise ValueError("invalid policy output")
        session_calls = ["hold"] + ["next"] * 5 + ["release"]
        self.assertEqual(connection.krpc.calls, session_calls)
        self.assertEqual(connection.space_center.active_vessel.control.throttle, 0.0)
        with env.control_session():
            self.assertEqual(env.step(Action()).info["physics_ticks"], 5)
        self.assertEqual(connection.krpc.calls, session_calls * 2)

    def test_control_session_detects_unrequested_ut_advance_before_applying_action(self):
        env, connection = self.make_env(nominal=True)
        with env.control_session():
            env.step(Action())
            connection.space_center._ut += 0.02
            with self.assertRaises(TickError):
                env.step(Action(main_engine_throttle=0.8))
            self.assertNotIn(0.8, connection.space_center.active_vessel.control.throttle_writes)
            self.assertEqual(connection.krpc.calls[-1], "release")
            with self.assertRaises(TickError):
                env.step(Action())
        self.assertEqual(connection.krpc.calls, ["hold"] + ["next"] * 5 + ["release"])

    def test_step_releases_tick_when_observation_fails(self):
        env, connection = self.make_env()

        def fail(frame):
            if connection.krpc.completed_ticks == 5:
                raise RuntimeError("telemetry failure")
            return (0.0, 0.0, 1.0)

        connection.space_center.active_vessel.position = fail
        with self.assertRaises(TickError):
            env.step(Action())
        self.assertEqual(
            connection.krpc.calls,
            ["hold", "next", "next", "next", "next", "next", "release"],
        )
        env.close()

    def test_contact_records_preimpact_sample_and_completes_stability_window(self):
        env, connection = self.make_env(stable_window_s=0.3)
        env.step(Action())
        vessel = connection.space_center.active_vessel
        vessel.velocity = lambda frame: (0.0, 0.0, -0.5)
        vessel.situation = _EnumValue("landed")

        result = env.step(Action())
        touchdown = result.info["touchdown"]
        self.assertEqual(result.info["status"], "stabilizing")
        self.assertTrue(result.info["contact"])
        self.assertAlmostEqual(touchdown["speed_m_s"], 1.0)
        self.assertAlmostEqual(touchdown["preimpact_ut_s"], 100.1, places=6)
        self.assertAlmostEqual(touchdown["contact_ut_s"], 100.1, places=6)
        self.assertAlmostEqual(result.info["stable_time_s"], 0.1)

        result = env.step(Action())
        self.assertEqual(result.info["status"], "stabilizing")
        self.assertAlmostEqual(result.info["stable_time_s"], 0.2)

        result = env.step(Action())
        self.assertEqual(result.info["status"], "safe_landing")
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)
        self.assertTrue(result.info["safe_in_target"])
        with self.assertRaises(EpisodeDoneError):
            env.step(Action())
        env.close()

    def test_unsafe_touchdown_is_crash(self):
        env, connection = self.make_env()
        vessel = connection.space_center.active_vessel
        vessel.velocity = lambda frame: (0.0, 0.0, -5.0)
        env.step(Action())
        vessel.situation = _EnumValue("landed")

        result = env.step(Action())
        self.assertEqual(result.info["status"], "crash")
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)
        self.assertAlmostEqual(result.info["touchdown"]["speed_m_s"], 5.0)
        env.close()

    def test_liftoff_resets_stability_clock(self):
        env, connection = self.make_env(stable_window_s=0.3)
        env.step(Action())
        vessel = connection.space_center.active_vessel
        vessel.situation = _EnumValue("landed")
        env.step(Action())
        vessel.situation = _EnumValue("flying")
        result = env.step(Action())
        self.assertEqual(result.info["status"], "flying")
        self.assertFalse(result.info["contact"])
        self.assertEqual(result.info["stable_time_s"], 0.0)
        env.close()

    def test_timeout_is_truncated(self):
        env, connection = self.make_env(horizon_s=0.1)
        result = env.step(Action())
        self.assertEqual(result.info["status"], "timeout")
        self.assertFalse(result.terminated)
        self.assertTrue(result.truncated)
        with self.assertRaises(EpisodeDoneError):
            env.step(Action())
        env.close()

    def test_vessel_loss_is_a_crash_with_stale_observation(self):
        env, connection = self.make_env()
        first = env.step(Action())
        connection.krpc.on_next = lambda: setattr(connection.space_center, "active_vessel", None)
        result = env.step(Action())
        self.assertTrue(result.terminated)
        self.assertFalse(result.truncated)
        self.assertEqual(result.info["status"], "crash")
        self.assertTrue(result.info["vessel_destroyed"])
        self.assertTrue(result.info["observation_stale"])
        self.assertIs(result.observation, first.observation)
        self.assertAlmostEqual(result.info["dt_s"], 0.02)
        self.assertTrue(result.info["damage_detected"])
        env.close()

    def test_step_can_advance_one_tick_for_adapter_profile(self):
        env, connection = self.make_env(control_hz=50.0)
        result = env.step(Action())
        self.assertEqual(connection.krpc.calls, ["hold", "next", "release"])
        self.assertAlmostEqual(result.info["dt_s"], 0.02)
        self.assertEqual(result.info["physics_ticks"], 1)
        env.close()

    def test_step_requires_control_interval(self):
        env, connection = self.make_env()
        env.config.raw["scenario"]["control_hz"] = "TBD"
        with self.assertRaises(ConfigurationError):
            env.step(Action())
        self.assertEqual(connection.krpc.calls, [])
        env.close()

    def test_clearance_uses_tuple_or_object_leg_box_and_projects_tilt(self):
        env, conn = self.make_env()
        vessel = conn.space_center.active_vessel
        for box in (((-1., -2., -1.), (1., 3., 1.)), SimpleNamespace(min=(-1., -2., -1.))):
            with self.subTest(box=box):
                vessel.parts.legs[0].part = SimpleNamespace(bounding_box=lambda frame: box)
                self.assertAlmostEqual(env._contact_clearance_offset(vessel), 2.0)
                self.assertAlmostEqual(env._contact_clearance_offset(vessel, math.pi / 3), 1.0)
                self.assertAlmostEqual(env._contact_clearance_offset(vessel, math.pi), 0.0)
                vessel.surface_altitude = 10.0
                self.assertAlmostEqual(env.observe().position_m[2], 8.0)
                with patch.object(env, "_tilt_deg", return_value=60.0):
                    self.assertAlmostEqual(env.observe().position_m[2], 9.0)

    def test_benchmark_corrects_requested_clearance_from_leg_height(self):
        from scripts import benchmark_reset
        desire = {"clearance_m": 100., "position_m": (0., 0., 100.), "velocity_m_s": (0., 0., 0.)}
        def measured(clearance):
            return {"elapsed_s": 0., "observed": {"position_m": (0., 0., clearance),
                    "surface_altitude_m": clearance + 4., "velocity_m_s": (0., 0., 0.)}}
        with patch.object(benchmark_reset, "apply_state", side_effect=[measured(96.), measured(100.)]) as apply:
            result = benchmark_reset.corrected_apply(None, desire)
        self.assertEqual([c.kwargs["altitude_offset"] for c in apply.call_args_list], [30., 34.])
        self.assertEqual(result["error"]["position_error_m"][2], 0.0)

    def test_damage_and_debris_are_physical_crashes(self):
        changes = {
            "part_loss": lambda v: v.parts.all.pop(),
            "leg_loss": lambda v: v.parts.legs.pop(),
            "debris": lambda v: setattr(v, "type", _EnumValue("debris")),
            "vessel_destroyed": lambda v: setattr(v, "vessel_destroyed", True),
        }
        for reason, change in changes.items():
            with self.subTest(reason=reason):
                env, conn = self.make_env(nominal=True, horizon_s=0.02)
                vessel = conn.space_center.active_vessel
                def damage(tick):
                    change(vessel)
                    vessel.surface_altitude = 2500.
                    vessel.resources.all[0].amount = 0.
                conn.krpc.after_tick = damage
                result = env.step(Action())
                self.assertTrue(result.terminated)
                self.assertFalse(result.truncated)
                self.assertEqual(result.info["status"], "crash")
                self.assertTrue(result.info["damage_detected"])
                self.assertEqual(result.info["damage_reason"], reason)
                self.assertTrue(result.info["in_target"])
                self.assertFalse(result.info["safe_in_target"])

    def test_transport_failure_is_distinct_from_confirmed_debris(self):
        env, conn = self.make_env()
        env.step(Action())
        vessel = conn.space_center.active_vessel
        conn.krpc.after_tick = lambda t: setattr(vessel, "type", _EnumValue("debris"))
        physical = env.step(Action())
        self.assertEqual(physical.info["damage_reason"], "debris")
        self.assertTrue(physical.terminated)

        for failure in (KSPConnectionError("connection lost"), ConnectionResetError("peer reset"),
                        EOFError("peer closed")):
            with self.subTest(failure=type(failure).__name__):
                env, conn = self.make_env()
                env.step(Action())
                with patch.object(conn.krpc, "next_tick", side_effect=failure):
                    with self.assertRaises(KSPConnectionError) as caught:
                        env.step(Action())
                self.assertTrue(caught.exception.tick_samples)
                self.assertFalse(env._episode.done)

    def test_reward_flag_and_initial_damage_transition(self):
        base, conn = self.make_env()
        base.config.raw["reward"] = {"enabled": False, "crash_cost": 70.}
        env = KSPEnv(base.config, connection=conn, enable_reward=True)
        conn.space_center.load = lambda name: setattr(conn.krpc, "game_state_loads", 2)
        conn.space_center.active_vessel.parts.legs[0].state = _EnumValue("broken")
        env.reset(save_name="damaged")
        result = env.step(Action())
        self.assertEqual(result.info["dt_s"], 0.)
        self.assertEqual(result.reward, -70.)
        self.assertFalse(result.info["action_applied"])
        self.assertEqual(result.info["damage_reason"], "broken_leg")
        self.assertTrue(result.terminated)
        self.assertTrue(result.info["in_target"])
        self.assertFalse(result.info["is_success"])
        self.assertEqual(result.info["rcs_fuel_used_kg"], 0.)
        with self.assertRaises(EpisodeDoneError):
            env.step(Action())

    def test_bounds_then_fuel_then_deadline(self):
        for case, expected in (("horizontal", "out_of_bounds"), ("vertical", "out_of_bounds"),
                               ("fuel", "fuel_exhausted"), ("fuel_above_residue", "timeout")):
            with self.subTest(case=case):
                env, conn = self.make_env(nominal=True, horizon_s=0.02)
                env.config.raw["bounds"] = {"max_horizontal_distance": 9., "max_altitude": 6.}
                vessel = conn.space_center.active_vessel
                def cross(tick):
                    vessel.resources.all[0].amount = (2e-6 if case == "fuel_above_residue" else 1e-6) / 5.0
                    if case == "horizontal":
                        vessel.position = lambda frame: (5., 7., 8.)
                    if case == "vertical":
                        vessel.surface_altitude = 6.01
                conn.krpc.after_tick = cross
                result = env.step(Action())
                self.assertEqual(result.info["status"], expected)
                self.assertEqual(result.truncated, expected != "fuel_exhausted")
                self.assertEqual(result.terminated, expected == "fuel_exhausted")
                self.assertEqual(result.info["in_target"], case != "horizontal")

    def test_reward_tracks_both_propellants(self):
        base, conn = self.make_env(nominal=True, horizon_s=0.04)
        base.config.raw["reward"] = {}
        env = KSPEnv(base.config, connection=conn)
        vessel = conn.space_center.active_vessel
        mono = SimpleNamespace(name="MonoPropellant", amount=4., density=4.)
        vessel.resources.all.append(mono)
        def burn(tick):
            vessel.resources.all[0].amount -= .03
            mono.amount -= .02
        conn.krpc.after_tick = burn
        for step in (1, 2):
            result = env.step_tick(Action())
            info = result.info
            self.assertEqual(info["reward_version"], "mun_lander_v1")
            self.assertTrue(info["reward_defined"])
            self.assertAlmostEqual(info["step_rcs_fuel_used_kg"], .08)
            self.assertAlmostEqual(info["step_main_fuel_used_kg"], .15)
            self.assertAlmostEqual(info["main_fuel_used_kg"], .15 * step)
            self.assertAlmostEqual(info["rcs_fuel_used_kg"], .08 * step)
            self.assertAlmostEqual(info["total_fuel_used_kg"], .23 * step)
            self.assertAlmostEqual(info["reward_terms"]["main_fuel"], -.015)
            self.assertAlmostEqual(info["reward_terms"]["rcs_fuel"], -.08)
            self.assertAlmostEqual(result.reward, sum(info["reward_terms"].values()))
        self.assertEqual(result.info["status"], "timeout")

    @unittest.skipUnless(importlib.util.find_spec("mun_lander"), "requires the simulator reference reward")
    def test_reward_matches_simulator_terms(self):
        from mun_lander import SimConfig
        from mun_lander.reward import compute_reward
        from mun_lander.state import LanderState
        from ksp_env.reward import RewardWeights, compute_ksp_reward

        sample = Observation((2., -3., 6.), (1., -3., -2.), (.3, .2, -.1, .7), (1.,0.,0.), 3.)
        state = LanderState(sample.position_m, sample.velocity_m_s, sample.attitude_quaternion_wxyz,
                            sample.angular_velocity_rad_s, sample.main_engine_fuel)
        for status in ("flying", "stabilizing", "crash", "safe_landing", "out_of_bounds", "fuel_exhausted", "timeout"):
            r, terms = compute_ksp_reward(sample, 1., .2, .03, status, RewardWeights())
            ref = compute_reward(state, 1., .2, .03, status, SimConfig())
            self.assertAlmostEqual(r, sum(ref.values()), places=7)
            for name in ref:
                self.assertAlmostEqual(terms[name], ref[name], places=7)

    def test_tilt_uses_body_z_axis(self):
        self.assertAlmostEqual(KSPEnv._tilt_deg((0.0, 0.0, 0.0, 1.0)), 0.0)
        half = math.sqrt(0.5)
        self.assertAlmostEqual(KSPEnv._tilt_deg((half, 0.0, 0.0, half)), 90.0)
        self.assertAlmostEqual(KSPEnv._tilt_deg((1.0, 0.0, 0.0, 0.0)), 180.0)

    def test_create_initial_save_bypasses_can_save(self):
        env, connection = self.make_env()
        connection.space_center.can_save = False
        restored = _FakeVessel()
        restored.name = "reloaded lander"
        restored.surface_altitude = 77.5

        def finish_load(_delay):
            self.assertEqual(connection.space_center.game_state_loads, 2)
            connection.space_center.active_vessel = restored
            connection.krpc.game_state_loads += 1

        with (tempfile.TemporaryDirectory() as directory,
              patch("ksp_env.env.time.sleep", side_effect=finish_load)):
            connection.space_center.save_dir = Path(directory)
            info = env.create_initial_save(
                "snapshot",
                position_m=(0.0, 0.0, 100.0),
                velocity_m_s=(0.0, 0.0, -5.0),
                save_dir=directory,
            )
            self.assertFalse(info.can_save_before)
            self.assertFalse(info.can_save_after)
            self.assertTrue(info.verified)
            self.assertEqual(info.save_name, "snapshot")
            self.assertEqual(connection.space_center.saved, ["snapshot"])
            self.assertIn(("fill_all_resources",), connection.debug.calls)
            self.assertIn(("position", (100.0, 0.0, 0.0)), connection.debug.calls)
            self.assertTrue(Path(info.save_path).exists())
            self.assertEqual(
                info.save_sha256,
                hashlib.sha256(Path(info.save_path).read_bytes()).hexdigest(),
            )
            self.assertEqual(info.requested["body_z_direction"], [0.0, 0.0, 1.0])
            self.assertEqual(info.vessel_name, "reloaded lander")
            self.assertEqual(info.observed["position_m"][2], 77.5)
        env.close()

    def test_create_initial_save_refuses_existing_path(self):
        env, connection = self.make_env()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.sfs"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(SnapshotError):
                env.create_initial_save(
                    "snapshot",
                    position_m=(0.0, 0.0, 100.0),
                    velocity_m_s=(0.0, 0.0, -5.0),
                    save_dir=directory,
                )
            self.assertEqual(connection.debug.calls, [])
        env.close()

    def test_create_initial_save_cancels_orbit_velocity_before_moving(self):
        env, connection = self.make_env()
        connection.space_center.active_vessel.situation = _EnumValue("orbiting")
        restored = _FakeVessel()
        restored.surface_altitude = 77.5

        def finish_load(_delay):
            connection.space_center.active_vessel = restored
            connection.krpc.game_state_loads += 1

        with (tempfile.TemporaryDirectory() as directory,
              patch("ksp_env.env.time.sleep", side_effect=finish_load)):
            connection.space_center.save_dir = Path(directory)
            env.create_initial_save(
                "snapshot",
                position_m=(0.0, 0.0, 100.0),
                velocity_m_s=(0.0, 0.0, -5.0),
                save_dir=directory,
            )
            position_velocity = [
                call for call in connection.debug.calls
                if call[0] in ("position", "velocity")
            ]
            self.assertEqual(position_velocity[0], ("velocity", (0.0, 0.0, 0.0)))
            self.assertEqual(position_velocity[1], ("position", (100.0, 0.0, 0.0)))
        env.close()

    def test_observation_sums_configured_propellant_mass(self):
        env, connection = self.make_env()
        env.config.raw["observation"]["main_engine_fuel_resources"] = [
            "LiquidFuel",
            "Oxidizer",
        ]
        observation = env.observe()
        self.assertEqual(observation.main_engine_fuel, 80.0)
        env.close()

    def test_observation_reads_angular_velocity_from_the_nonrotating_frame(self):
        env, connection = self.make_env(nominal=True)
        connection.space_center.active_vessel.angular_velocity = (
            lambda frame: (1.0, 2.0, 3.0)
        )
        observation = env.observe()
        self.assertEqual(observation.angular_velocity_rad_s, (-1.0, -3.0, -2.0))
        env.close()

    def test_reset_loads_named_save_and_observes(self):
        env, connection = self.make_env()
        connection.space_center.can_save = False

        def load(name):
            self.assertEqual(name, "test-save")
            connection.krpc.game_state_loads = 2

        connection.space_center.load = load
        observation, info = env.reset(save_name="test-save")
        self.assertEqual(info.save_name, "test-save")
        self.assertEqual(env.last_reset_save_name, "test-save")
        self.assertEqual(info.scene, "flight")
        self.assertEqual(info.game_state_loads, 2)
        self.assertEqual(info.mode, "named_save")
        self.assertEqual(observation.main_engine_fuel, 60.0)
        env.close()

    def test_apollo_profile_rejects_wrong_vessel_or_body_before_writing_controls(self):
        from scripts.run_ksp_episode import apollo_profile
        config, asset = apollo_profile()
        for name, body in ((asset["vessel_name"], "Kerbin"), ("other vessel", "Mun")):
            with self.subTest(name=name, body=body):
                conn = _FakeConnection()
                conn.space_center.load = lambda save_name: setattr(conn.krpc, "game_state_loads", 2)
                vessel = conn.space_center.active_vessel
                vessel.name = name
                vessel.orbit.body.name = body
                env = KSPEnv(config, connection=conn)
                with patch.object(env, "_neutralize_controls") as neutralize:
                    with self.assertRaisesRegex(ResetError, "expected"):
                        env.reset(save_name=asset["save_name"])
                    neutralize.assert_not_called()
                env.close()

    def test_reset_applies_runtime_initial_state_after_loading_base(self):
        env, connection = self.make_env()

        def load(name):
            self.assertEqual(name, "base-save")
            connection.krpc.game_state_loads = 2

        connection.space_center.load = load
        state = InitialState(
            clearance_m=100.0,
            position_m=(1.0, 2.0, 100.0),
            velocity_m_s=(0.5, -0.5, -5.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=30.0,
            angular_velocity_rad_s=(0.01, -0.02, 0.03),
        )
        observation, info = env.reset(save_name="base-save", initial_state=state)
        self.assertEqual(info.mode, "runtime_initial_state")
        self.assertEqual(info.save_name, "base-save")
        self.assertIsNone(info.initial_state_check)
        self.assertEqual(observation.position_m, (1.0, 2.0, 100.0))
        self.assertEqual(observation.velocity_m_s, (0.5, -0.5, -5.0))
        for actual, expected in zip(
            observation.angular_velocity_rad_s, state.angular_velocity_rad_s, strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(
            [call[0] for call in connection.debug.calls],
            ["position", "velocity", "direction", "angular_velocity"],
        )
        for actual, expected in zip(
            connection.debug.calls[0][1], (100.0, 2.0, 1.0), strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(
            connection.debug.calls[1][1], (-5.0, -0.5, 0.5), strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(
            connection.debug.calls[2][1], (1.0, 0.0, 0.0), strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(connection.debug.calls[2][2], 30.0)
        self.assertEqual(connection.debug.angular_velocity_frame, "non_rotating")
        for actual, expected in zip(
            connection.debug.calls[3][1], (-0.01, -0.03, 0.02), strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        env.close()

    def test_reset_records_and_enforces_initial_state_envelope(self):
        def use_task_envelope(env):
            env.config.raw["scenario"].update(
                descent_altitude_m=[80.0, 120.0],
                initial_position_range={"x_m": [-30.0, 30.0], "y_m": [-30.0, 30.0]},
                initial_velocity_range={
                    "x_m_s": [-2.0, 2.0],
                    "y_m_s": [-2.0, 2.0],
                    "z_m_s": [-8.0, -3.0],
                },
                initial_attitude_range={"max_tilt_deg": 12.0},
                initial_angular_velocity_range={"max_norm_rad_s": 0.05},
            )

        env, connection = self.make_env()
        use_task_envelope(env)

        def load(name):
            self.assertEqual(name, "base-save")
            connection.krpc.game_state_loads = 2

        connection.space_center.load = load
        state = InitialState(
            clearance_m=100.0,
            position_m=(1.0, 2.0, 100.0),
            velocity_m_s=(0.5, -0.5, -5.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=30.0,
            angular_velocity_rad_s=(0.01, -0.02, 0.03),
        )
        observation, info = env.reset(save_name="base-save", initial_state=state)
        self.assertEqual(observation.position_m, (1.0, 2.0, 100.0))
        self.assertIsNotNone(info.initial_state_check)
        self.assertTrue(info.initial_state_check["within_envelope"])
        self.assertEqual(info.requested_initial_state["clearance_m"], 100.0)
        self.assertEqual(info.initial_state_check["residuals"]["clearance_m"], 0.0)

        outside_env, outside_connection = self.make_env()
        use_task_envelope(outside_env)

        def outside_load(name):
            self.assertEqual(name, "base-save")
            outside_connection.krpc.game_state_loads = 2

        outside_connection.space_center.load = outside_load
        outside = InitialState(
            clearance_m=50.0,
            position_m=(0.0, 0.0, 50.0),
            velocity_m_s=(0.0, 0.0, -9.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=0.0,
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
        )
        with self.assertRaises(ResetError) as error:
            outside_env.reset(save_name="base-save", initial_state=outside)
        self.assertIn("outside the initial-state envelope", str(error.exception))
        self.assertIn("clearance", str(error.exception))
        self.assertIn("velocity_z", str(error.exception))

    def test_reset_runtime_initial_state_requires_a_base_save(self):
        env, connection = self.make_env()
        state = InitialState(
            clearance_m=100.0,
            position_m=(0.0, 0.0, 100.0),
            velocity_m_s=(0.0, 0.0, -5.0),
            body_z_direction=(0.0, 0.0, 1.0),
            roll_deg=0.0,
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
        )
        env.config.raw["scenario"]["save_name"] = "TBD"
        with self.assertRaises(ConfigurationError):
            env.reset(initial_state=state)
        self.assertEqual(connection.debug.calls, [])
        env.close()

    def test_reset_loads_even_when_can_save_is_false(self):
        env, connection = self.make_env()
        connection.space_center.can_save = False

        def load(name):
            self.assertEqual(name, "low-save")
            connection.krpc.game_state_loads = 2

        connection.space_center.load = load
        observation, info = env.reset(save_name="low-save")
        self.assertEqual(info.save_name, "low-save")
        self.assertEqual(info.game_state_loads, 2)
        self.assertEqual(observation.main_engine_fuel, 60.0)
        self.assertFalse(connection.space_center.active_vessel.control.rcs)
        env.close()


if __name__ == "__main__":
    unittest.main()
