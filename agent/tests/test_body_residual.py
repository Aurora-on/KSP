"""Offline unit tests for BodyResidualWorldModel and body-frame policy adaptation."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from mun_agent.body_residual import (
    BodyResidualAdaptConfig,
    BodyResidualFitConfig,
    BodyResidualWorldModel,
    adapt_policy_body_residual,
    fit_body_residual,
)
from mun_agent.deterministic import DeterministicModel
from mun_agent.deterministic_fit import EpisodeWindows
from mun_agent.imagination import Actor, Critic
from mun_agent.interface import deterministic_spec
from mun_agent.policy import load_policy, policy_checkpoint
from mun_agent.replay import Episode, Replay
from mun_lander import SimConfig


def _make_synthetic_episode(
    *,
    steps: int = 24,
    true_b0: tuple[float, float, float] = (0.04, 0.01, -0.005),
    true_b_thr: tuple[float, float, float] = (0.08, -0.02, 0.0),
    true_gain: tuple[float, float, float] = (0.85, 1.10, 0.70),
    seed: int = 0,
) -> Episode:
    rng = np.random.default_rng(seed)
    obs = np.zeros((steps + 1, 14), dtype=np.float32)
    actions = np.zeros((steps, 4), dtype=np.float32)
    rewards = np.zeros(steps, dtype=np.float32)
    terminated = np.zeros(steps, dtype=bool)
    truncated = np.zeros(steps, dtype=bool)
    dt = np.full(steps, 0.1, dtype=np.float32)
    contact = np.zeros(steps + 1, dtype=bool)

    obs[0] = np.array(
        [5.0, -4.0, 60.0, 0.2, -0.2, -3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1600.0],
        dtype=np.float32,
    )
    b0 = np.asarray(true_b0, dtype=np.float32)
    bt = np.asarray(true_b_thr, dtype=np.float32)
    g = np.asarray(true_gain, dtype=np.float32)

    for t in range(steps):
        thr = float(rng.uniform(0.05, 0.6))
        rcs = rng.uniform(-0.3, 0.3, size=3).astype(np.float32)
        actions[t] = np.array([thr, rcs[0], rcs[1], rcs[2]], dtype=np.float32)
        nxt = obs[t].copy()
        rcs_eff = np.clip(rcs * g + b0 + bt * thr, -1.0, 1.0)
        # Angular velocity evolves linearly with effective body RCS (exact synthetic plant)
        nxt[10:13] = obs[t, 10:13] + 0.1 * rcs_eff
        obs[t + 1] = nxt
    terminated[-1] = True
    return Episode(
        obs=obs,
        action=actions,
        reward=rewards,
        terminated=terminated,
        truncated=truncated,
        dt=dt,
        contact=contact,
    )


class _LinearTorqueBaseWM(nn.Module):
    """Minimal exact synthetic DeterministicModel surrogate for parameter recovery tests."""

    def __init__(self, spec: dict):
        super().__init__()
        self.spec = spec
        self.dummy_weight = nn.Parameter(torch.ones(1))
        self.register_buffer("delta_std", torch.ones(16))

    def advance(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        nxt = state.clone()
        ang_scale = self.spec["scales"]["angular_velocity"]
        nxt[..., 12:15] = state[..., 12:15] + (0.1 / ang_scale) * action[..., 1:4] * self.dummy_weight
        return nxt

    def step(self, state: torch.Tensor, action: torch.Tensor):
        nxt = self.advance(state, action)
        probs = torch.zeros((*state.shape[:-1], 3), dtype=state.dtype, device=state.device)
        probs[..., 0] = 1.0
        reward = torch.zeros(state.shape[:-1], dtype=state.dtype, device=state.device)
        return nxt, probs, reward


def test_body_residual_map_action_is_yaw_invariant_and_roundtrips() -> None:
    spec = deterministic_spec(SimConfig.load_default())
    base = _LinearTorqueBaseWM(spec)
    wm = BodyResidualWorldModel(base)
    params = {"b0": [0.03, 0.01, -0.02], "b_thr": [0.06, -0.04, 0.01], "gain": [0.9, 1.1, 0.6]}
    wm.load_parameters_dict(params)

    loaded = wm.parameters_dict()
    assert np.allclose(loaded["b0"], params["b0"], atol=1e-6)
    assert np.allclose(loaded["b_thr"], params["b_thr"], atol=1e-6)
    assert np.allclose(loaded["gain"], params["gain"], atol=1e-6)

    # Action mapping depends only on body-frame action (independent of world heading/yaw)
    act = torch.tensor([[-0.7, -0.05, 0.1, 0.02]], dtype=torch.float32)  # thr01 = 0.15
    mapped = wm.map_action(act)
    expected_rcs = np.clip(
        np.array([-0.05, 0.1, 0.02]) * np.array(params["gain"])
        + np.array(params["b0"])
        + 0.15 * np.array(params["b_thr"]),
        -1.0,
        1.0,
    )
    assert np.allclose(mapped[0, 0].item(), -0.7, atol=1e-6)
    assert np.allclose(mapped[0, 1:4].detach().numpy(), expected_rcs, atol=1e-6)
    assert not base.dummy_weight.requires_grad


def test_fit_body_residual_recovers_synthetic_torque_bias_and_keeps_base_frozen() -> None:
    spec = deterministic_spec(SimConfig.load_default())
    base = _LinearTorqueBaseWM(spec)
    base_before = base.dummy_weight.detach().clone()

    true_b0 = (0.04, 0.01, -0.005)
    true_bt = (0.08, -0.02, 0.01)
    true_g = (0.85, 1.10, 0.70)
    episodes = [
        _make_synthetic_episode(steps=30, true_b0=true_b0, true_b_thr=true_bt, true_gain=true_g, seed=s)
        for s in range(6)
    ]
    replay = Replay(episodes)
    meta = {"episode_provenance": [{"status": "safe_landing"} for _ in episodes]}
    windows = EpisodeWindows(replay, meta, spec, "cpu")

    wm_res, metrics = fit_body_residual(
        base,
        windows,
        BodyResidualFitConfig(updates=350, batch_size=64, horizon=4, lr=1e-2, seed=7),
    )

    assert torch.equal(base.dummy_weight.detach(), base_before)
    assert base.dummy_weight.grad is None
    assert metrics["steps_applied"] == 350
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.05

    fitted = wm_res.parameters_dict()
    assert np.allclose(fitted["b0"], true_b0, atol=0.01)
    assert np.allclose(fitted["b_thr"], true_bt, atol=0.02)
    assert np.allclose(fitted["gain"], true_g, atol=0.03)


def test_adapt_policy_body_residual_exports_loadable_checkpoint(tmp_path) -> None:
    sim_cfg = SimConfig.load_default()
    spec = deterministic_spec(sim_cfg)
    wm = DeterministicModel(spec, width=32, event_weight=1.0, kinematic=True, contact_margin=True)
    actor = Actor(width=32, vertical_only=False, yaw_invariant=True)
    critic = Critic(width=32, value_scale=100.0, upper_bound=100.0, yaw_invariant=True)

    saved = {
        "training_schema": 1,
        "interface_spec": spec,
        "wm_arch": {"width": 32, "event_weight": 1.0, "kinematic": True, "contact_margin": True},
        "world_model": wm.state_dict(),
        "actor_spec": {"width": 32, "vertical_only": False, "yaw_invariant": True},
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "provenance": {
            "config": {
                "critic_width": 32,
                "value_scale": 100.0,
                "critic_upper_bound": 100.0,
                "yaw_invariant": True,
                "near_altitude_m": 10.0,
                "stratify_contact": True,
                "horizon": 8,
            }
        },
    }

    episodes = [_make_synthetic_episode(steps=20, seed=s) for s in range(4)]
    replay = Replay(episodes)
    meta = {"episode_provenance": [{"status": "safe_landing"} for _ in episodes]}
    windows = EpisodeWindows(replay, meta, spec, "cpu")

    wm_res = BodyResidualWorldModel(wm)
    policy, _, metrics, snaps = adapt_policy_body_residual(
        saved,
        wm_res,
        windows,
        meta,
        windows,
        meta,
        BodyResidualAdaptConfig(updates=4, batch_size=8, horizon=6, source_fraction=0.5, seed=11),
        checkpoint_steps=(2, 4),
    )

    assert metrics["imagined_transitions"] == 4 * 8 * 6
    assert set(snaps.keys()) == {2, 4}

    out_ckpt = tmp_path / "adapted_policy.pt"
    torch.save(policy_checkpoint(policy.actor.eval(), spec), out_ckpt)
    reloaded = load_policy(out_ckpt, device="cpu", expected_config=sim_cfg)
    obs0 = episodes[0].obs[0]
    a1 = policy(obs0, contact=False)
    a2 = reloaded(obs0, contact=False)
    assert a1.shape == (4,)
    assert np.allclose(a1, a2, atol=1e-6)
    assert math.isfinite(float(a1[0]))


def test_body_residual_configs_reject_invalid_values() -> None:
    with pytest.raises(ValueError):
        BodyResidualFitConfig(updates=0)
    with pytest.raises(ValueError):
        BodyResidualFitConfig(lr=-1e-3)
    with pytest.raises(ValueError):
        BodyResidualAdaptConfig(source_fraction=1.0)
    with pytest.raises(ValueError):
        BodyResidualAdaptConfig(touchdown_distance_cost_per_m=-1.0)
