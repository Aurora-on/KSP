"""Shared physical-episode collection, evaluation and environment accounting."""
from collections import Counter
from dataclasses import asdict, dataclass, field
from inspect import Parameter, signature
from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Literal, Protocol

import numpy as np

from ..replay import Episode, Replay
from ..transfer import rescale_fuel


INFRA_ERRORS = ("connection_loss", "reset_failure", "tick_timeout", "vessel_error")
TERMINATED = ("safe_landing", "crash", "fuel_exhausted")
TRUNCATED = ("timeout", "out_of_bounds")


@dataclass(frozen=True)
class StartSpec:
    start_id: str
    initial_state: dict | None = None
    save_name: str | None = None
    reset_seed: int | None = None


@dataclass(frozen=True)
class EpisodeOutcome:
    start_id: str
    status: str
    is_success: bool
    in_target: bool
    safe_in_target: bool
    landing_error_m: float | None
    horizontal_error_m: float
    main_fuel_used_kg: float | None
    rcs_fuel_used_kg: float | None
    total_fuel_used_kg: float | None
    return_value: float
    transitions: int
    simulation_seconds: float
    wall_seconds: float
    touchdown: dict | None
    attempt_id: int
    reset_mode: str
    reset_ut_s: float | None
    requested_initial_state: dict | None
    initial_state_check: dict | None


class BackendInfrastructureError(RuntimeError):
    def __init__(self, error_type, message="", *, last_valid_ut_s=None, tick_sample_count=0, tick_samples=()):
        if error_type not in INFRA_ERRORS:
            raise ValueError(f"unknown infrastructure error {error_type!r}")
        super().__init__(message or error_type)
        self.error_type = error_type
        self.tick_samples = tuple(tick_samples)
        self.last_valid_ut_s = (self.tick_samples[-1].get("ut_s", last_valid_ut_s)
                                if self.tick_samples else last_valid_ut_s)
        self.tick_sample_count = max(tick_sample_count, len(self.tick_samples))


class LandingBackend(Protocol):
    name: str
    source: Literal["simulator", "ksp", "mock_ksp"]
    def reset(self, start: StartSpec | None = None) -> tuple[np.ndarray, dict]: ...
    def step(self, action_4d) -> tuple[np.ndarray, float, bool, bool, dict]: ...
    def close(self) -> None: ...


def _count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("expected a nonnegative integer count")
    return int(value)


def _duration(value):
    if not isfinite(value) or value < 0:
        raise ValueError("expected a nonnegative finite duration")
    return float(value)


@dataclass
class ExperimentBudget:
    n_sim_transitions: int = 0
    ksp_train_transitions: int = 0
    ksp_evaluation_transitions: int = 0
    simulation_seconds: float = 0.
    resets: int = 0
    wall_seconds: float = 0.
    policy_updates: int = 0
    model_updates: int = 0
    gpu_hours: float = 0.
    infrastructure_errors: dict = field(default_factory=dict)

    def record_episode(self, *, phase, source, transitions, simulation_seconds, wall_seconds):
        """Count every reset attempt and observed step, including discarded partial attempts."""
        if phase not in ("train", "eval") or source not in ("simulator", "ksp", "mock_ksp"):
            raise ValueError("invalid phase or backend source")
        n = _count(transitions)
        sim, wall = _duration(simulation_seconds), _duration(wall_seconds)
        if source == "simulator":
            self.n_sim_transitions += n
        elif phase == "train":
            self.ksp_train_transitions += n
        else:
            self.ksp_evaluation_transitions += n
        self.simulation_seconds += sim
        self.wall_seconds += wall
        self.resets += 1

    def record_infra_error(self, error_type):
        if error_type not in INFRA_ERRORS:
            raise ValueError(f"unknown infrastructure error {error_type!r}")
        self.infrastructure_errors[error_type] = self.infrastructure_errors.get(error_type, 0) + 1

    def record_updates(self, policy_updates=0, model_updates=0, gpu_hours=0.):
        policy, model, gpu = _count(policy_updates), _count(model_updates), _duration(gpu_hours)
        self.policy_updates += policy
        self.model_updates += model
        self.gpu_hours += gpu

    def __iadd__(self, other):
        """Merge independent worker ledgers without mixing interaction sources."""
        if not isinstance(other, ExperimentBudget):
            return NotImplemented
        for key, value in other.as_dict().items():
            if key != "infrastructure_errors":
                setattr(self, key, getattr(self, key) + value)
        self.infrastructure_errors = dict(Counter(self.infrastructure_errors) + Counter(other.infrastructure_errors))
        return self

    def as_dict(self):
        return asdict(self)


def _backend_call(method, argument):
    try:
        return method(argument)
    except BackendInfrastructureError:
        raise
    except Exception as exc:
        # A bridge may be installed independently of mun_agent. Propagate untyped errors.
        kind = getattr(exc, "error_type", None)
        if kind not in INFRA_ERRORS:
            raise
        raise BackendInfrastructureError(kind, str(exc), last_valid_ut_s=getattr(exc, "last_valid_ut_s", None),
                                         tick_sample_count=getattr(exc, "tick_sample_count", 0),
                                         tick_samples=getattr(exc, "tick_samples", ())) from exc


def _accepts_contact(policy):
    try:
        params = signature(policy).parameters
    except (ValueError, TypeError):
        return False
    return ("contact" in params and params["contact"].kind != Parameter.POSITIONAL_ONLY
            or any(p.kind == Parameter.VAR_KEYWORD for p in params.values()))


def _outcome(start, attempt, initial, info, obs, rewards, elapsed, wall):
    status = info["status"]
    safe = status == "safe_landing"
    inside = bool(info["in_target"])
    horizontal_error = info.get("horizontal_error_m", info.get("horizontal_error"))
    if horizontal_error is None:
        horizontal_error = float(np.hypot(obs[0], obs[1]))
    return EpisodeOutcome(
        start_id=start.start_id, attempt_id=attempt, status=status, is_success=safe, in_target=inside,
        safe_in_target=safe and inside, landing_error_m=info.get("landing_error_m", info.get("landing_error")),
        horizontal_error_m=horizontal_error,
        main_fuel_used_kg=info.get("main_fuel_used_kg", info.get("main_fuel_used")),
        rcs_fuel_used_kg=info.get("rcs_fuel_used_kg", info.get("rcs_fuel_used")),
        total_fuel_used_kg=info.get("total_fuel_used_kg", info.get("total_fuel_used")),
        return_value=sum(rewards), transitions=len(rewards), simulation_seconds=elapsed,
        wall_seconds=wall, touchdown=info.get("touchdown"),
        reset_mode=initial.get("reset_mode", "runtime" if start.initial_state is not None else "default"),
        reset_ut_s=initial.get("reset_ut_s", initial.get("ut_s", initial.get("time"))),
        requested_initial_state=initial.get("requested_initial_state", start.initial_state),
        initial_state_check=initial.get("initial_state_check"))


def _attempt(backend, start, attempt, policy, with_contact, rng, noise, fuel, budget, phase):
    began = perf_counter()
    elapsed = 0.
    actions, rewards, durations, terms, truncs = [], [], [], [], []
    last_ut = None
    samples = 0
    try:
        obs, initial = _backend_call(backend.reset, start)
        frames = [np.array(obs, copy=True)]
        contacts = [initial.get("contact")]
        last_ut = initial.get("reset_ut_s", initial.get("ut_s", initial.get("time")))
        if hasattr(policy, "reset"):
            policy.reset()
        while True:
            obs = frames[-1].copy()
            if fuel is not None:
                obs = rescale_fuel(obs, source_capacity_kg=fuel[0], target_capacity_kg=fuel[1])
            u = policy(obs, contact=contacts[-1]) if with_contact else policy(obs)
            u = np.asarray(u, dtype=np.float32)
            if u.shape != (4,) or not np.isfinite(u).all():
                raise ValueError("policy must return a finite 4D native action")
            if noise:
                u = u + rng.normal(0., noise, size=4)
            command = np.clip(u, [0, -1, -1, -1], 1).astype(np.float32)
            obs, reward, terminated, truncated, info = _backend_call(backend.step, command)
            dt = _duration(info["dt"] if "dt" in info else info["dt_s"])
            elapsed += dt
            last_ut = info.get("ut_end_s", info.get("time", last_ut))
            samples += len(info.get("tick_samples", ()))
            frames.append(np.array(obs, copy=True))
            contacts.append(info.get("contact"))
            actions.append(np.array(info.get("applied_action", command), copy=True))
            rewards.append(float(reward))
            durations.append(dt)
            terms.append(terminated)
            truncs.append(truncated)
            if terminated or truncated:
                if (bool(terminated) != (info["status"] in TERMINATED)
                        or bool(truncated) != (info["status"] in TRUNCATED)):
                    raise ValueError("task outcome does not match termination flags")
                break
        if any(c is None for c in contacts) and not all(c is None for c in contacts):
            raise ValueError("partial backend contact history")
        ep = Episode(frames, actions, rewards, terms, truncs, dt=durations,
                     contact=None if contacts[0] is None else contacts)
        outcome = _outcome(start, attempt, initial, info, obs, rewards, elapsed, perf_counter()-began)
        return ep, outcome
    except BackendInfrastructureError as exc:
        if exc.last_valid_ut_s is None:
            exc.last_valid_ut_s = last_ut
        exc.tick_sample_count += samples
        raise
    finally:
        budget.record_episode(phase=phase, source=backend.source, transitions=len(actions),
                              simulation_seconds=elapsed, wall_seconds=perf_counter()-began)


def collect_backend_episodes(backend, starts, policy, *, noise_std=0.0, seed=0,
                             max_infra_retries=2, budget=None, phase="train", fuel_rescale=None):
    """Retry each start separately. Caller owns the backend and can reuse it after collection."""
    retries = _count(max_infra_retries)
    if phase not in ("train", "eval") or not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("invalid phase or noise standard deviation")
    budget = ExperimentBudget() if budget is None else budget
    episodes, outcomes, errors = [], [], []
    with_contact = _accepts_contact(policy)
    for index, start in enumerate(starts):
        for _ in range(retries + 1):
            attempt = budget.resets
            # Failure and retry do not advance the policy-noise sequence for any other start.
            rng = np.random.default_rng([seed, index])
            try:
                ep, outcome = _attempt(backend, start, attempt, policy, with_contact, rng, noise_std,
                                       fuel_rescale, budget, phase)
            except BackendInfrastructureError as exc:
                budget.record_infra_error(exc.error_type)
                failure = dict(start_id=start.start_id, attempt_id=attempt, error_type=exc.error_type,
                               message=str(exc), last_valid_ut_s=exc.last_valid_ut_s,
                               tick_sample_count=exc.tick_sample_count)
                if exc.tick_samples:
                    failure["failed_step_tick_samples"] = list(exc.tick_samples)
                errors.append(failure)
                continue
            episodes.append(ep)
            outcomes.append(outcome)
            break
    return Replay(episodes), outcomes, errors


def evaluate_backend_policy(backend, starts, policy, *, max_infra_retries=2, budget=None, fuel_rescale=None):
    budget = ExperimentBudget() if budget is None else budget
    _, outcomes, errors = collect_backend_episodes(backend, starts, policy, max_infra_retries=max_infra_retries,
                                                  budget=budget, phase="eval", fuel_rescale=fuel_rescale)
    n = len(outcomes)
    safe = [ep for ep in outcomes if ep.is_success]
    summary = dict(n_episodes=n, episodes=[asdict(ep) for ep in outcomes],
                   safe_landing_rate=len(safe)/n if n else None,
                   precision_rate=sum(e.in_target for e in outcomes)/n if n else None,
                   safe_in_target_rate=sum(e.safe_in_target for e in outcomes)/n if n else None,
                   status_counts=dict(Counter(e.status for e in outcomes)), budget=budget.as_dict(),
                   infrastructure_error_count=len(errors), infrastructure_errors=errors)
    for field_name, units in (("landing_error", "m"), ("main_fuel_used", "kg"),
                              ("rcs_fuel_used", "kg"), ("total_fuel_used", "kg")):
        values = [getattr(ep, f"{field_name}_{units}") for ep in safe]
        summary[f"mean_{field_name}_safe"] = sum(values)/len(safe) if safe and None not in values else None
    return summary
