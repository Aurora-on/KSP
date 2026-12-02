"""Gymnasium adapter for the live KSP environment.

The wrapper exposes the shared 14-wide observation and the simulator's action
ordering ``[throttle, rcs_x, rcs_y, rcs_z]``.  KSP itself has no task reward
yet, so the default reward is zero and ``info["reward_defined"]`` is false.
Pass ``reward_fn`` to supply an explicit reward without hiding it in the
environment.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any

import gymnasium as gym
import numpy as np

from .contracts import Action, EnvConfig, ResetInfo, StepResult
from .env import KSPEnv
from .initial_states import InitialState


RewardFunction = Callable[[StepResult], float]


class KSPGymEnv(gym.Env):
    """Gymnasium-compatible view of :class:`KSPEnv`.

    ``reset`` accepts the same named-save/runtime-initial-state options as the
    adapter::

        obs, info = env.reset(
            seed=0,
            options={"save_name": "base-save", "initial_state": state},
        )

    ``options["initial_state"]`` may be an :class:`InitialState` or a mapping
    with its fields.  A seed initializes Gymnasium's local RNG; KSP reset
    timing itself is not seeded.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        env: KSPEnv | None = None,
        *,
        config: Any = None,
        reward_fn: RewardFunction | None = None,
        clip_action: bool = True,
    ) -> None:
        super().__init__()
        if env is None:
            env = (
                KSPEnv(config)
                if isinstance(config, EnvConfig)
                else KSPEnv.from_config(config)
            )
        if not all(hasattr(env, name) for name in ("reset", "step", "close", "config")):
            raise TypeError("env must provide reset, step, close and config")
        if reward_fn is not None and not callable(reward_fn):
            raise TypeError("reward_fn must be callable or None")
        self.env = env
        self.reward_fn = reward_fn
        self.clip_action = bool(clip_action)
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
            dtype=np.float32,
        )
        # KSP telemetry is unbounded in SI units.  The fuel component is
        # nonnegative; the quaternion components are nominally in [-1, 1].
        low = np.full(14, -np.inf, dtype=np.float32)
        high = np.full(14, np.inf, dtype=np.float32)
        low[6:10] = -1.0
        high[6:10] = 1.0
        low[13] = 0.0
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self._last_reset: ResetInfo | None = None

    @property
    def config(self) -> Any:
        """The underlying adapter configuration (for observation/action checks)."""
        return self.env.config

    def connect(self) -> "KSPGymEnv":
        """Connect the underlying adapter and return this wrapper."""
        self.env.connect()
        return self

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        values = dict(options or {})
        allowed = {"save_name", "initial_state", "timeout_s"}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown reset options: {sorted(unknown)}")
        if "initial_state" in values and isinstance(values["initial_state"], Mapping):
            values["initial_state"] = InitialState(**values["initial_state"])
        save_name = values.get("save_name")
        initial_state = values.get("initial_state")
        timeout_s = values.get("timeout_s", 30.0)
        observation, info = self.env.reset(
            save_name=save_name,
            initial_state=initial_state,
            timeout_s=timeout_s,
        )
        self._last_reset = info
        return self._vector(observation), self._reset_info(info)

    def step(
        self, action: np.ndarray | tuple[float, ...] | list[float]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw = np.asarray(action, dtype=np.float64)
        if raw.shape != (4,):
            raise ValueError(f"action must have shape (4,), got {raw.shape}")
        if not np.isfinite(raw).all():
            raise ValueError("action must contain finite values")
        clipped = (
            np.clip(raw, self.action_space.low, self.action_space.high)
            if self.clip_action
            else raw
        )
        was_clipped = not np.array_equal(raw, clipped)
        ksp_action = Action.from_simulator_vector(
            tuple(float(value) for value in clipped)
        )
        result = self.env.step(ksp_action)
        info = dict(result.info)
        info["applied_action"] = clipped.astype(np.float32, copy=False)
        info["action_clipped"] = was_clipped
        reward_defined = self.reward_fn is not None or result.reward is not None
        reward = (
            float(self.reward_fn(result))
            if self.reward_fn is not None
            else (0.0 if result.reward is None else float(result.reward))
        )
        if not math.isfinite(reward):
            raise ValueError("reward_fn returned a non-finite reward")
        info["reward_defined"] = reward_defined
        return (
            self._vector(result.observation),
            reward,
            bool(result.terminated),
            bool(result.truncated),
            info,
        )

    def close(self) -> None:
        self.env.close()

    @staticmethod
    def _vector(observation: Any) -> np.ndarray:
        return np.asarray(observation.as_vector(), dtype=np.float32)

    @staticmethod
    def _reset_info(info: ResetInfo) -> dict[str, Any]:
        return dataclasses.asdict(info)
