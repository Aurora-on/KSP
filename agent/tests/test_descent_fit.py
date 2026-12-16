"""Independent gradient and boundary checks for the offline descent loss."""

import copy

import pytest
import torch
from torch import nn

from mun_agent.actuator_dynamics import ActuatorDynamics
from mun_agent.body_dynamics import BodyFrameModel
from mun_agent.descent_fit import DescentLoss, descent_loss, reset_batch
from mun_agent.imagination import Actor
from mun_agent.interface import deterministic_spec
from mun_agent.task_reward import advance_history
from mun_lander import SimConfig
from mun_lander.evaluation import generate_initial_states


class ConstantActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.pitch = nn.Parameter(torch.tensor(.1))

    def forward(self, state):
        zero = torch.zeros_like(state[:, 0])
        return torch.stack((zero, zero + self.pitch, zero, zero), dim=-1)


class SequenceModel(nn.Module):
    """A test double with known event times and an analytic horizontal derivative."""

    def __init__(self):
        super().__init__()
        self.spec = deterministic_spec(SimConfig())

    def advance(self, state, action, history):
        scale = self.spec["scales"]["position"]
        x = state[:, :1] + action[:, 1:2] / scale
        height = (state[:, 2:3] - 1. / scale).relu()
        velocity = torch.where(height > 0, state[:, 3:6], torch.zeros_like(state[:, 3:6]))
        values = torch.cat((x, state[:, 1:2], height, velocity, state[:, 6:16]), dim=-1)
        return advance_history(state, values, self.spec)


def batch(model):
    entries = generate_initial_states(SimConfig(), 2, seed=827, split="train")["starts"]
    for i, e in enumerate(entries):
        e["initial_state"].update(position=[1., 0., [.5, 2.5][i]], velocity=[0., 0., -1.],
                                  quaternion=[1., 0., 0., 0.], angular_velocity=[0., 0., 0.])
    return reset_batch(entries, model.spec)


@pytest.mark.parametrize(("cut", "active_steps"), [(0, 3), (2, 1)])
def test_contact_gradients_survive_when_other_rows_continue(cut, active_steps):
    m = SequenceModel()
    x, h = batch(m)
    actor = ConstantActor()
    ref = copy.deepcopy(actor).requires_grad_(False)
    loss, log = descent_loss(m, x, h, actor, ref, DescentLoss(
        max_steps=4, truncate_every=cut, process_weight=0., anchor_weight=0., quadratic_distance=True))
    loss.backward()
    # Distances of 1.1 and 1.3 m. The first terminal event must not be detached
    # at the later truncation of the second example's unrolled graph.
    assert actor.pitch.grad.item() == pytest.approx(.25 * (1.1 + 1.3 * active_steps), abs=1e-6)
    assert log["transitions"] == 4
    assert log["arrived"] == 2
    assert log["approach_speed_m_s"] == pytest.approx(1.)
    assert log["distance_m"] == pytest.approx(1.2)
    assert all(t.grad is None for t in ref.parameters())


def test_truncation_changes_gradients_only():
    model = SequenceModel()
    x, h = batch(model)
    actor = ConstantActor()
    ref = copy.deepcopy(actor).requires_grad_(False)
    a, first = descent_loss(model, x, h, actor, ref)
    b, second = descent_loss(model, x, h, actor, ref, DescentLoss(truncate_every=1))
    assert first == second and a.item() == b.item()
    assert torch.autograd.grad(a, actor.pitch)[0] > torch.autograd.grad(b, actor.pitch)[0]


def test_incomplete_and_out_of_bounds_are_charged():
    model = SequenceModel()
    actor = ConstantActor()
    ref = copy.deepcopy(actor).requires_grad_(False)
    x, h = batch(model)
    loss, log = descent_loss(model, x, h, actor, ref, DescentLoss(max_steps=1))
    assert log["transitions"] == 2
    assert log["arrived"] == 1
    assert loss.item() >= model.spec["source_config"]["reward"]["abort_cost"] / 2
    x[:, 0] = 1.e4
    loss, logged = descent_loss(model, x, h, actor, ref)
    assert logged["arrived"] == 0 and logged["transitions"] == 2
    assert torch.isfinite(loss)


def test_d_rollout_updates_actor_only():
    torch.manual_seed(73)
    config = SimConfig()
    model = ActuatorDynamics(BodyFrameModel(deterministic_spec(config), width=16))
    model.base.delta_std.fill_(.02)
    model.requires_grad_(False).eval()
    actor = Actor(width=16, vertical_only=False, yaw_invariant=True)
    ref = copy.deepcopy(actor).eval().requires_grad_(False)
    starts = generate_initial_states(config, 5, seed=112, split="train")["starts"]
    x, h = reset_batch(starts, model.spec)
    loss, info = descent_loss(model, x, h, actor, ref, DescentLoss(max_steps=4))
    loss.backward()
    assert info["transitions"] == 20 and info["arrived"] == 0
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters())
    assert sum(float(p.grad.abs().sum()) for p in actor.parameters()) > 0.
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in ref.parameters())


def test_config_and_rollout_reject_invalid_inputs():
    m = SequenceModel()
    x, h = batch(m)
    actor = ConstantActor()
    with pytest.raises(ValueError):
        DescentLoss(max_steps=0)
    with pytest.raises(ValueError):
        DescentLoss(truncate_every=-1)
    with pytest.raises(ValueError):
        DescentLoss(anchor_weight=float("nan"))
    with pytest.raises(ValueError):
        reset_batch([], m.spec)
    with pytest.raises(ValueError):
        descent_loss(m, x, h, actor, actor)
    with pytest.raises(ValueError):
        descent_loss(m, x, h, actor, copy.deepcopy(actor))
    with pytest.raises(ValueError):
        descent_loss(m, x, h[:, :1], actor, copy.deepcopy(actor).requires_grad_(False))
    with pytest.raises(ValueError):
        descent_loss(ActuatorDynamics(BodyFrameModel(m.spec)), x, h,
                     actor, copy.deepcopy(actor).requires_grad_(False))

