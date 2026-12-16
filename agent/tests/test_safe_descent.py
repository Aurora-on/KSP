"""Offline unit tests for Fix-A contact detachment, Fix-B safe descent loss, and RandomizedWorld."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from mun_lander import SimConfig

from mun_agent.actuator_dynamics import ActuatorDynamics, initial_history
from mun_agent.body_dynamics import BodyFrameModel
from mun_agent.history import HistoryActor
from mun_agent.imagination import Actor
from mun_agent.interface import deterministic_spec, preprocess
from mun_agent.policy import load_policy
from mun_agent.safe_descent import (
    ApproachLoss,
    BrakingEnvelope,
    HistoryRollout,
    RandomizedWorld,
    average_tail,
    braking_envelope_rate,
    detach_contact_features,
    export_history_checkpoint,
    fraction_left,
    safe_descent_loss,
    sample_world_variants,
)


def _make_state(spec, z=5.0, vz=-2.5, n=4):
    raw = np.zeros((n, 14), dtype=np.float64)
    raw[:, 0] = np.linspace(-2.0, 2.0, n)
    raw[:, 1] = np.linspace(1.0, -1.0, n)
    raw[:, 2] = z
    raw[:, 5] = vz
    raw[:, 6] = 1.0  # identity quaternion (w=1)
    raw[:, 13] = 1600.0
    x = torch.zeros((n, 18), dtype=torch.float32)
    x[:, :16] = torch.as_tensor(preprocess(raw, spec), dtype=torch.float32)
    return x


def _make_models(seed=7):
    torch.manual_seed(seed)
    spec = deterministic_spec(SimConfig.load_default())
    base = BodyFrameModel(spec, width=32).eval().requires_grad_(False)
    adapted = ActuatorDynamics(base, kind="context").eval().requires_grad_(False)
    with torch.no_grad():
        adapted.weight.normal_(0.0, 0.05)
        adapted.vertical.fill_(0.03)
    return spec, base, adapted


def test_fix_a_preserves_forward_and_zeroes_contact_feature_gradient():
    spec, base, adapted = _make_models()
    detached_base = detach_contact_features(base)
    detached_adapted = detach_contact_features(adapted)

    x = _make_state(spec, z=0.4, vz=-1.2, n=3).requires_grad_(True)
    u = torch.zeros((3, 4), requires_grad=True)
    h = initial_history(x)

    y_orig = adapted.advance(x, u, h)
    y_det = detached_adapted.advance(x, u, h)
    assert torch.equal(y_orig, y_det)

    # Original base keeps autograd through contact_features; detached version blocks it.
    x_a = _make_state(spec, z=0.4, vz=-1.2, n=2).requires_grad_(True)
    c_orig = base.contact_features(x_a)
    assert c_orig.requires_grad
    c_det = detached_base.contact_features(x_a)
    assert not c_det.requires_grad
    assert torch.equal(c_orig.detach(), c_det)
    # Original model must remain unmodified.
    assert base.contact_features(x_a).requires_grad


def test_fraction_left_and_braking_envelope_properties():
    spec = deterministic_spec(SimConfig.load_default())
    eps = spec["ground_epsilon_m"]
    vz = -1.1
    z = eps + 0.5 * (-vz) * spec["control_dt"]
    x = _make_state(spec, z=z, vz=vz, n=2).requires_grad_(True)
    alpha = fraction_left(x, spec)
    assert torch.allclose(alpha, torch.full((2,), 0.5), atol=1e-4)
    grad = torch.autograd.grad(alpha.sum(), x)[0]
    assert grad[:, 2].abs().min() > 0 and grad[:, 5].abs().min() > 0

    # Rising state falls back cleanly to 1.0.
    rising = _make_state(spec, z=0.5, vz=0.2, n=2)
    assert torch.equal(fraction_left(rising, spec), torch.ones(2))

    # Braking envelope is zero above height and positive when exceeding limit near ground.
    brake = BrakingEnvelope(v_limit=1.35, decel=0.60, height=10.0, taper_m=2.0, weight=3.0)
    high_fast = _make_state(spec, z=15.0, vz=-10.0, n=1)[:, :6]
    low_slow = _make_state(spec, z=1.0, vz=-1.0, n=1)[:, :6]
    low_fast = _make_state(spec, z=1.0, vz=-4.0, n=1)[:, :6]
    assert braking_envelope_rate(high_fast, spec, brake).item() == 0.0
    assert braking_envelope_rate(low_slow, spec, brake).item() == 0.0
    assert braking_envelope_rate(low_fast, spec, brake).item() > 0.0

    vals = torch.tensor([1.0, 2.0, 3.0, 10.0])
    assert average_tail(vals, 0.0, 0.25).item() == pytest.approx(4.0)
    assert average_tail(vals, 1.0, 0.25).item() == pytest.approx(10.0)


@pytest.mark.parametrize("mode,beta", [("one", None), ("history", None), ("ema", 0.7)])
def test_history_rollout_checkpoint_roundtrip_and_safe_descent_loss(tmp_path, mode, beta):
    spec, _, adapted = _make_models(seed=11)
    model = detach_contact_features(adapted)
    torch.manual_seed(13)
    ref = Actor(16, vertical_only=False, yaw_invariant=True).eval().requires_grad_(False)
    actor = HistoryActor(16, 8, mode, beta=beta)
    with torch.no_grad():
        actor.from_memory.weight.normal_(0.0, 0.1)
    rollout = HistoryRollout(actor)

    x = _make_state(spec, z=3.0, vz=-2.0, n=3)
    h = initial_history(x)
    cfg = ApproachLoss(horizon=6, fractional=True, tail_weight=0.2, tail_fraction=0.5)
    loss, stats, diag = safe_descent_loss(model, x, h, rollout, ref, cfg, diagnostic=True)
    assert torch.isfinite(loss)
    assert rollout.memory is None
    assert stats["transitions"] > 0 and diag["touch"].shape == (3, 18)
    loss.backward()
    assert actor.network[0].weight.grad is not None and torch.isfinite(actor.network[0].weight.grad).all()
    assert actor.from_memory.weight.grad is not None and torch.isfinite(actor.from_memory.weight.grad).all()

    # Export and reload through the production loader, verifying exact single-step parity.
    path = tmp_path / f"{mode}.pt"
    torch.save(export_history_checkpoint(actor, spec), path)
    loaded = load_policy(path, expected_config=SimConfig.load_default())
    loaded.reset()
    actor.eval()
    rollout.reset()
    raw = np.zeros((3, 14), dtype=np.float64)
    raw[:, 2] = [5.0, 4.0, 3.0]
    raw[:, 5] = [-1.5, -1.4, -1.3]
    raw[:, 6] = 1.0
    raw[:, 13] = 1600.0
    for step in range(3):
        obs = raw[step]
        s = torch.from_numpy(loaded.state(obs, contact=False)).unsqueeze(0)
        # Rewind loaded.steps/ground_steps so loaded.__call__ matches the exact same state vector.
        loaded.steps -= 1
        out_policy = loaded(obs, contact=False)
        with torch.no_grad():
            cmd_rollout = rollout(s).squeeze(0).numpy()
        expected = np.array([(cmd_rollout[0] + 1.0) * 0.5, *cmd_rollout[1:]], dtype=np.float32)
        np.testing.assert_allclose(out_policy, expected, atol=1e-6)


def test_randomized_world_nominal_and_zero_alpha_parity():
    spec, base, adapted = _make_models(seed=19)
    x = _make_state(spec, z=40.0, vz=-3.0, n=4)
    u = torch.tensor([[0.2, 0.1, -0.1, 0.05]] * 4)
    h = initial_history(x)

    # alpha=1 and unit physical multipliers must match ActuatorDynamics.advance.
    unit_params = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0]] * 4)
    world_nom = RandomizedWorld(adapted, unit_params)
    y_world = world_nom.advance(x, u, h)
    y_adapted = adapted.advance(x, u, h)
    torch.testing.assert_close(y_world, y_adapted, atol=1e-5, rtol=1e-5)

    # alpha=0 and unit physical multipliers must match base.advance directly.
    zero_params = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]] * 4)
    world_base = RandomizedWorld(adapted, zero_params)
    y_zero = world_base.advance(x, u, h)
    y_base = base.advance(x, u)
    torch.testing.assert_close(y_zero, y_base, atol=1e-5, rtol=1e-5)

    # Higher gravity must reduce vertical velocity relative to nominal gravity.
    heavy_params = torch.tensor([[1.0, 1.35, 1.0, 1.0, 1.0]] * 4)
    y_heavy = RandomizedWorld(adapted, heavy_params).advance(x, u, h)
    assert (y_heavy[:, 5] < y_world[:, 5]).all()

    # Deterministic draws matching bounds and single/joint axis structure.
    d1 = sample_world_variants(31, updates=8, branches=2, batch_size=4)
    d2 = sample_world_variants(31, updates=8, branches=2, batch_size=4)
    assert np.array_equal(d1, d2)
    assert d1.shape == (8, 2, 4, 5)
    assert (d1[..., 1:] > 0.0).all()
