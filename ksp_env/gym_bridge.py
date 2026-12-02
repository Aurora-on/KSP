"""Gym-style boundary over an existing KSPEnv; requires no Gymnasium installation."""
from contextlib import ExitStack
from dataclasses import asdict, replace
import math
import sys

from .contracts import Action, ConfigurationError, EpisodeDoneError, KSPConnectionError, KSPEnvError, ResetError
from .initial_states import InitialState


class KSPVectorEnv:
    name = source = "ksp"

    def __init__(self, env, *, rcs_axis_signs=None, require_initial_envelope=False, clip_action=True):
        self.env = env
        self.require_initial_envelope = require_initial_envelope
        self.clip_action = clip_action
        if rcs_axis_signs is None:
            rcs_axis_signs = getattr(env.config, "raw", {}).get("action", {}).get("rcs_axis_signs", (1, 1, 1))
        self.signs = tuple(rcs_axis_signs)
        if len(self.signs) != 3 or any(s not in (-1, 1) for s in self.signs):
            raise ConfigurationError("rcs_axis_signs must contain three signs")
        self._session = None

    def _release(self, exc=(None, None, None)):
        if self._session is not None:
            stack, self._session = self._session, None
            stack.__exit__(*exc)

    def reset(self, start=None, *, initial_state=None, save_name=None, timeout_s=None):
        self._release()
        if start is not None:
            if initial_state is not None or save_name is not None:
                raise ValueError("pass a start or explicit reset arguments")
            initial_state, save_name = start.initial_state, start.save_name
        if isinstance(initial_state, dict):
            initial_state = InitialState(**initial_state)
        try:
            options = {} if timeout_s is None else {"timeout_s": timeout_s}
            observation, reset = self.env.reset(initial_state=initial_state, save_name=save_name, **options)
            info = asdict(reset)
            boundary_ut = reset.ut_s
            with ExitStack() as stack:
                # A real KSPEnv holds every decision boundary. Simple external Gym
                # adapters supply their own reset observation and manage their clock.
                if hasattr(self.env, "control_session"):
                    stack.enter_context(self.env.control_session())
                    observation, boundary_ut, contact = self.env.observe_episode_start(
                        require_initial_envelope=self.require_initial_envelope
                    )
                    info["contact"] = contact
                    info["initial_state_check"] = getattr(self.env, "last_initial_state_check",
                                                          reset.initial_state_check)
                elif self.require_initial_envelope:
                    raise ConfigurationError("task episodes require a held decision frame")
                info.update(reset_ut_s=boundary_ut, reset_mode=reset.mode,
                            raw_observation=asdict(observation))
                self._session = stack.pop_all()
        except KSPEnvError:
            raise
        except (ConnectionError, EOFError, OSError) as exc:
            raise KSPConnectionError(str(exc)) from exc
        except Exception as exc:
            raise ResetError(f"could not read the initial decision frame: {exc}") from exc
        return observation.as_vector(), info

    def step(self, action):
        result = self.step_result(action)
        return result.observation.as_vector(), result.reward, result.terminated, result.truncated, result.info

    def step_result(self, action, *, reward_fn=None):
        """Apply one vector command and retain the typed result for Gym reward callbacks."""
        try:
            if getattr(action, "shape", (4,)) != (4,):
                raise ValueError("expected four finite controls")
            try:
                values = tuple(float(x) for x in action)
            except (TypeError, ValueError) as exc:
                raise ValueError("expected four finite controls") from exc
            if len(values) != 4 or not all(map(math.isfinite, values)):
                raise ValueError("expected four finite controls")
            if self._session is None:
                raise EpisodeDoneError("reset before stepping")
            controls = values
            if self.clip_action:
                controls = (max(0., min(1., values[0])), *(max(-1., min(1., x)) for x in values[1:]))
            applied = Action.from_simulator_vector(
                (controls[0], *(x * sign for x, sign in zip(controls[1:], self.signs)))
            )
            result = self.env.step(applied)
            actual = applied if result.info.get("action_applied", True) else Action()
            info = dict(result.info, applied_action=actual.as_simulator_vector(), requested_action=values,
                        action_clipped=controls != values, raw_observation=asdict(result.observation),
                        raw_action=asdict(actual))
            info.setdefault("reward_terms", {})
            reward = result.reward
            if reward_fn is not None:
                reward = float(reward_fn(result))
                if not math.isfinite(reward):
                    raise ValueError("reward_fn returned a non-finite reward")
            info["reward_defined"] = reward is not None
            if result.terminated or result.truncated:
                self._release()
            return replace(result, reward=reward, info=info)
        except BaseException:
            self._release(sys.exc_info())
            raise

    def close(self):
        try:
            self._release()
        finally:
            self.env.close()
