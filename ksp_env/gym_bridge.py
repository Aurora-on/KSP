"""Gym-style boundary over an existing KSPEnv; requires no Gymnasium installation."""
from contextlib import ExitStack
from dataclasses import asdict
import math
import sys

from .contracts import Action, ConfigurationError, EpisodeDoneError, KSPConnectionError, KSPEnvError, ResetError
from .initial_states import InitialState


class KSPVectorEnv:
    name = source = "ksp"

    def __init__(self, env, *, rcs_axis_signs=None):
        self.env = env
        if rcs_axis_signs is None:
            rcs_axis_signs = env.config.raw.get("action", {}).get("rcs_axis_signs", (1, 1, 1))
        self.signs = tuple(rcs_axis_signs)
        if len(self.signs) != 3 or any(s not in (-1, 1) for s in self.signs):
            raise ConfigurationError("rcs_axis_signs must contain three signs")
        self._session = None

    def _release(self, exc=(None, None, None)):
        if self._session is not None:
            stack, self._session = self._session, None
            stack.__exit__(*exc)

    def reset(self, start=None, *, initial_state=None, save_name=None):
        self._release()
        if start is not None:
            if initial_state is not None or save_name is not None:
                raise ValueError("pass a start or explicit reset arguments")
            initial_state, save_name = start.initial_state, start.save_name
        if isinstance(initial_state, dict):
            initial_state = InitialState(**initial_state)
        try:
            _, reset = self.env.reset(initial_state=initial_state, save_name=save_name)
            with ExitStack() as stack:
                stack.enter_context(self.env.control_session())
                observation, boundary_ut, contact = self.env.observe_episode_start()
                info = asdict(reset)
                info.update(contact=contact, reset_ut_s=boundary_ut, reset_mode=reset.mode,
                            initial_state_check=getattr(reset, "initial_state_check", None),
                            requested_initial_state=asdict(initial_state) if initial_state is not None else None,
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
        if self._session is None:
            raise EpisodeDoneError("reset before stepping")
        try:
            values = tuple(float(x) for x in action)
            if len(values) != 4 or not all(map(math.isfinite, values)):
                raise ValueError("expected four finite controls")
            controls = (max(0., min(1., values[0])),
                        *(max(-1., min(1., x)) * sign for x, sign in zip(values[1:], self.signs)))
            applied = Action.from_simulator_vector(controls)
            result = self.env.step(applied)
            actual = applied if result.info.get("action_applied", True) else Action()
            info = dict(result.info, applied_action=actual.as_simulator_vector(), requested_action=values,
                        raw_observation=asdict(result.observation), raw_action=asdict(actual))
            info.setdefault("reward_terms", {})
            if result.terminated or result.truncated:
                self._release()
            return result.observation.as_vector(), result.reward, result.terminated, result.truncated, info
        except BaseException:
            self._release(sys.exc_info())
            raise

    def close(self):
        try:
            self._release()
        finally:
            self.env.close()
