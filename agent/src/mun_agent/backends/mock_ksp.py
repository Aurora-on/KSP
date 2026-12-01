"""Offline KSP-like resets, delayed throttle, contact observations and transport failures."""
from collections import Counter, deque
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from mun_lander import SimConfig
from mun_lander.state import LanderState, sample_initial_state

from ..dataset import file_hash
from .base import BackendInfrastructureError, INFRA_ERRORS, StartSpec, _count
from .sim_backend import SimulatorBackend


class MockKSPBackend(SimulatorBackend):
    name = "mock_ksp"
    source = "mock_ksp"

    def __init__(self, config: SimConfig | None = None, *, reset_drift_std=.03, action_delay_steps=1,
                 contact_z_jitter_m=.03, fail_on_attempts=None, seed=0):
        super().__init__(config or SimConfig())
        for v in (reset_drift_std, contact_z_jitter_m):
            if not np.isfinite(v) or v < 0:
                raise ValueError("drift and jitter must be finite and nonnegative")
        self.reset_drift_std = reset_drift_std
        self.delay_steps = _count(action_delay_steps)
        self.jitter_m = contact_z_jitter_m
        self.failures = dict(fail_on_attempts or {})
        for index, kind in self.failures.items():
            _count(index)
            if kind not in INFRA_ERRORS:
                raise ValueError(f"unknown infrastructure error {kind!r}")
        self.rng = np.random.default_rng(seed)
        self.attempt = -1
        self.throttle = deque()

    def reset(self, start: StartSpec | None = None):
        self.attempt += 1
        self.successful_steps = 0
        self.throttle = deque([0.] * self.delay_steps)
        kind = self.failures.get(self.attempt)
        if kind in ("connection_loss", "reset_failure"):
            raise BackendInfrastructureError(kind, f"mock reset attempt {self.attempt}")
        start = start or StartSpec(f"mock-{self.attempt}")
        if start.initial_state is None:
            rng = self.rng if start.reset_seed is None else np.random.default_rng(start.reset_seed)
            state = sample_initial_state(rng, self.config)
        else:
            state = LanderState.from_dict(start.initial_state)
        # Drift the physical state before reset, so the next observation follows that actual origin.
        state.position += self.rng.normal(0., self.reset_drift_std, size=3)
        state.position[2] = np.clip(state.position[2], 0., self.config.max_altitude)
        radius = np.linalg.norm(state.position[:2])
        if radius > self.config.max_horizontal_distance:
            state.position[:2] *= self.config.max_horizontal_distance / radius
        obs, info = super().reset(replace(start, initial_state=state.to_dict()))
        return obs, dict(info, reset_mode="mock_runtime", reset_ut_s=0.)

    def step(self, action_4d):
        kind = self.failures.get(self.attempt)
        if kind in ("tick_timeout", "vessel_error") and self.successful_steps:
            raise BackendInfrastructureError(kind, f"mock step failure on attempt {self.attempt}")
        action = np.array(action_4d, dtype=np.float32, copy=True)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("action must be a finite 4-vector")
        self.throttle.append(float(action[0]))
        action[0] = self.throttle.popleft()
        obs, reward, terminated, truncated, info = super().step(action)
        if (terminated or truncated) and kind in ("tick_timeout", "vessel_error"):
            raise BackendInfrastructureError(kind, f"mock step failure on attempt {self.attempt}")
        self.successful_steps += 1
        if info["contact"] and self.jitter_m:
            obs[2] += self.rng.uniform(.5, 1.) * self.jitter_m
        return obs, reward, terminated, truncated, info


def save_ksp_collection(output_dir, replay, outcomes, infra_errors, *, split, craft, save_name):
    """Atomically publish mock data with the same schema and units as a KSP recorder."""
    path = Path(output_dir)
    if split not in ("adaptation", "validation", "test") or not craft or not save_name:
        raise ValueError("provide a valid KSP split, craft and save name")
    if path.exists():
        raise FileExistsError(path)
    provenance = []
    for episode, outcome in zip(replay.episodes, outcomes, strict=True):
        if len(episode) != outcome.transitions or episode.dt is None or episode.contact is None:
            raise ValueError("mock export requires complete aligned episodes with dt and contact")
        row = asdict(outcome)
        row.update(episode_id=f"{outcome.start_id}-{outcome.attempt_id}", steps=len(episode),
                   observed_initial_obs=episode.obs[0].tolist())
        provenance.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "collection"
        stage.mkdir()
        archive = stage / "replay.npz"
        replay.save(archive)
        if not replay.episodes:
            # Even an all-infrastructure-failure collection declares its zero-length optional arrays.
            with np.load(archive, allow_pickle=False) as empty:
                arrays = dict(empty)
            np.savez_compressed(archive, **arrays, dt=np.empty(0, np.float32), contact=np.empty(0, bool))
        meta = dict(schema_version=1, source="ksp", backend_source="mock_ksp", split=split, craft=craft,
                    save_name=save_name, reward_version="mun_lander_v1", replay_file=archive.name,
                    replay_sha256=file_hash(archive), episodes=len(provenance),
                    env_steps=sum(row["steps"] for row in provenance),
                    status_counts=dict(Counter(row["status"] for row in provenance)),
                    infrastructure_error_count=len(infra_errors), episode_provenance=provenance)
        (stage / "collection.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        failures = "".join(json.dumps(error, allow_nan=False)+"\n" for error in infra_errors)
        (stage / "infrastructure_failures.jsonl").write_text(failures, encoding="utf-8")
        stage.rename(path)
    return meta
