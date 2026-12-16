"""Offline checks for body-frame D and its causal KSP response fit."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mun_agent.actuator_dynamics import ActuatorDynamics, initial_history, shift_history
from mun_agent.actuator_fit import AirborneSequences, evaluate, reference_scales, refine
from mun_agent.body_dynamics import BodyFrameModel, body_to_world, integrate_attitude
from mun_agent.deterministic import DeterministicModel
from mun_agent.interface import deterministic_spec
from mun_lander import SimConfig


@pytest.fixture()
def base():
    with torch.random.fork_rng():
        torch.manual_seed(8)
        model = BodyFrameModel(deterministic_spec(SimConfig()), width=16)
        model.delta_std.fill_(.01)
        return model


def episode(n=10, value=.2, *, contact_at=None, incomplete_at=None):
    obs = np.zeros((n + 1, 14), dtype=np.float32)
    obs[:, 2] = 45. - .1 * np.arange(n + 1)
    obs[:, 5] = -1.
    obs[:, 6] = 1.
    obs[:, 13] = 700.
    action = np.full((n, 4), value, dtype=np.float32)
    contact = np.zeros(n + 1, dtype=bool)
    if contact_at is not None:
        contact[contact_at] = True
    dt = np.full(n, .1)
    if incomplete_at is not None:
        dt[incomplete_at] = .08
    return SimpleNamespace(obs=obs, action=action, contact=contact, dt=dt)


def test_d_requires_explicit_tag(base):
    record = {"training_schema": 1, "world_model": base.state_dict(),
              "interface_spec": base.spec, "wm_arch": {"width": 16, "arm": "A", "event_weight": 40.,
                                                       "kinematic": True, "contact_margin": True}}
    with pytest.raises(ValueError):
        BodyFrameModel.from_training_checkpoint(record)
    record["wm_arch"]["arm"] = "D"
    restored = BodyFrameModel.from_training_checkpoint(record)
    assert not restored.training
    for k, v in base.state_dict().items():
        torch.testing.assert_close(v, restored.state_dict()[k], atol=0., rtol=0.)
    with pytest.raises(TypeError):
        ActuatorDynamics(DeterministicModel(base.spec))
    with pytest.raises(ValueError):
        ActuatorDynamics(base, "unknown")


def test_increment_at_zero_and_quarter_turn():
    angle = torch.zeros(2, 3, requires_grad=True)
    mat = torch.eye(3).expand(2, -1, -1)
    result = integrate_attitude(mat, angle)
    torch.testing.assert_close(body_to_world(result), mat)
    result[:, 1].sum().backward()
    assert torch.isfinite(angle.grad).all()
    torch.testing.assert_close(angle.grad[:, 2], torch.ones(2))
    actual = integrate_attitude(torch.eye(3), torch.tensor([0., 0., torch.pi / 2]))
    torch.testing.assert_close(actual, torch.tensor([0., 1., 0., -1., 0., 0.]), atol=1e-6, rtol=0.)


def test_free_motion_uses_learned_acceleration(base):
    data = AirborneSequences.from_episodes([episode()], base.spec)
    model = ActuatorDynamics(base)
    with torch.no_grad():
        for p in base.parameters():
            p.zero_()
        base.delta_std.fill_(1.)
        x = data.current
        original = model.advance(x, data.actions, data.history)
        torch.testing.assert_close(original[:, 3:6], x[:, 3:6])
        base.dynamics[-1].bias[3] = .1
        base.dynamics[-1].bias[13] = -.1
        changed = model.advance(x, data.actions, data.history)
    torch.testing.assert_close(changed[:, 3], torch.full((len(x),), .1))
    torch.testing.assert_close(changed[:, 13], torch.full((len(x),), -.1))
    assert not torch.equal(original[:, 6:12], changed[:, 6:12])


@pytest.mark.parametrize("kind", ActuatorDynamics.KINDS)
def test_body_correction_yaw_equivariance(base, kind):
    data = AirborneSequences.from_episodes([episode()], base.spec)
    model = ActuatorDynamics(base, kind)
    model.weight.data.copy_(torch.linspace(-.1, .1, model.weight.numel()).view_as(model.weight))
    x = data.current.clone()
    x[:, 0] = .8
    x[:, 3] = -.25
    x[:, 12:15] = torch.tensor([.1, .2, -.3])
    rot = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    def turn(state):
        return torch.cat(((state[:, :12].reshape(-1, 4, 3) @ rot.T).flatten(1), state[:, 12:]), 1)
    predicted = model.advance(x, data.actions, data.history)
    yawed = model.advance(turn(x), data.actions, data.history)
    torch.testing.assert_close(yawed, turn(predicted), atol=2e-6, rtol=1e-6)
    moved = x.clone()
    moved[:, :2] += 1.
    translated = model.advance(moved, data.actions, data.history)
    torch.testing.assert_close(translated[:, 3:16], predicted[:, 3:16])


def test_history_boundaries_and_first_contact(base):
    rows = [episode(8, .1, contact_at=4), episode(4, .3, incomplete_at=2),
            episode(5, .8, contact_at=0), episode(1, .7)]
    data = AirborneSequences.from_episodes(rows, base.spec)
    assert data.lengths == (3, 2, 0, 1)
    assert data.remaining.tolist() == [3, 2, 1, 2, 1, 1]
    for i in (0, 3, 5):
        torch.testing.assert_close(data.history[i], initial_history(data.current[i]))
    for i in (1, 2, 4):
        torch.testing.assert_close(data.history[i], shift_history(data.actions[i - 1], data.history[i - 1]))
    assert data.history[1, 1, 0] == -1.
    # Future commands cannot change earlier observations or histories.
    rows[0].action[2, 1] = -.75
    altered = AirborneSequences.from_episodes(rows, base.spec)
    torch.testing.assert_close(data.history, altered.history)
    results = evaluate(ActuatorDynamics(base), data, (1, 2, 3, 4))
    assert {k: v["count"] for k, v in results.items()} == {1: 6, 2: 3, 3: 1}


def test_freeze_and_multistep_gradients(base):
    data = AirborneSequences.from_episodes([episode(12, .14), episode(10, .24)], base.spec)
    model = ActuatorDynamics(base).train()
    assert not base.training
    original = {k: v.clone() for k, v in base.state_dict().items()}
    data.initialize(model)
    scales = reference_scales(base, data, (1, 3, 6))
    metrics = refine(model, data, scales, seed=7, updates=3, batch_size=12)
    assert len(metrics) == 3 and all(np.isfinite(r["loss"]) for r in metrics)
    assert not any(p.requires_grad or p.grad is not None for p in base.parameters())
    for k, v in base.state_dict().items():
        torch.testing.assert_close(v, original[k], atol=0., rtol=0.)
    recovered = ActuatorDynamics(base).load_residual(model.export_residual())
    x = data.current
    a = data.actions.detach().requires_grad_()
    h = data.history.detach().requires_grad_()
    nxt, probs, reward = recovered.step(x, a, h)
    torch.testing.assert_close(model.advance(x, a, h), nxt)
    torch.testing.assert_close(probs.sum(-1), torch.ones(len(x)))
    assert torch.isfinite(reward).all()
    second = recovered.advance(nxt, a, shift_history(a, h))
    second[:, 3:15].sum().backward()
    for tensor in (a, h):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_input_validation_and_atomic_restore(base):
    model = ActuatorDynamics(base)
    saved = model.export_residual()
    invalid = model.export_residual()
    invalid["lag"].fill_(2.)
    invalid["vertical"].fill_(torch.nan)
    with pytest.raises(ValueError):
        model.load_residual(invalid)
    torch.testing.assert_close(saved["lag"], model.lag)
    data = AirborneSequences.from_episodes([episode()], base.spec)
    with pytest.raises(ValueError):
        model.advance(data.current, data.actions, data.history[:, 0])
    with pytest.raises(ValueError):
        data.initialize(model, penalty=0.)
    with pytest.raises(ValueError):
        AirborneSequences.from_episodes([episode(contact_at=1)], base.spec)
    with pytest.raises(ValueError):
        reference_scales(base, data, (1, 11))
    with pytest.raises(ValueError):
        refine(model, data, {1: torch.zeros(3)}, seed=0, updates=1)
    data.following[0, 16] = .02
    with pytest.raises(ValueError):
        data.initialize(model)

