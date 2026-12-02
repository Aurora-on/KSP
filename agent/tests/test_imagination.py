import numpy as np
import pytest
import torch
from torch import nn
from mun_lander import SimConfig

from mun_agent import imagination
from mun_agent.imagination import Actor, Critic, lambda_returns, update_actor_critic
from mun_agent.interface import deterministic_spec, episode_features
from mun_agent.policy import Policy, load_policy, policy_checkpoint


@pytest.mark.parametrize("lam", [0, .45, 1])
def test_lambda_return_matches_explicit_n_step_mixture(lam):
    r = torch.tensor([[1., 2.], [4., 8.], [16., 32.]])
    c = torch.tensor([[.7, 1.], [0., .5], [1., 0.]])
    v = torch.tensor([[0., 1.], [2., 3.], [4., 5.], [6., 7.]])
    gamma = .9
    result = lambda_returns(r, c, v, gamma, lam)
    for t in range(len(r)):
        expected = torch.zeros_like(r[0])
        for n in range(1, len(r) - t + 1):
            total, product = torch.zeros_like(r[0]), torch.ones_like(r[0])
            for j in range(t, t + n):
                total += product * r[j]
                product *= gamma * c[j]
            total += product * v[t + n]
            mix = lam**(n - 1) * (1 if n == len(r) - t else 1 - lam)
            expected += mix * total
        torch.testing.assert_close(result[t], expected)


@pytest.mark.parametrize("terminal_value,multiplier", [(True, 1.), (False, 1.), (True, 5.), (False, 5.)])
def test_pathwise_actor_gradient_and_critic_target(monkeypatch, terminal_value, multiplier):
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(.75))
            self.spec = {"scales": {"position": 2.}, "control_dt": .2,
                         "source_config": {"reward": {"horizontal_cost": .1}}}

        def step(self, state, action):
            following = state + self.weight * action[:, :1]
            continuation = torch.sigmoid(action[:, 0] - state[:, 0])
            return following, continuation, None

    class ToyActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(.2))

        def forward(self, state):
            return (self.bias + state[:, :1]).expand(-1, 4)

    class ToyCritic(Critic):
        def forward(self, state):
            return self.network[-1].bias + state[..., 0] * .3

    def reward(s, a, ns, prob, spec):
        return ns[:, 0] * .1, prob
    monkeypatch.setattr(imagination, "task_reward", reward)
    wm, actor, critic = ToyModel(), ToyActor(), ToyCritic(width=8)
    starts = torch.zeros(3, 18)

    def step_reward(next_state):
        distance = np.sqrt(2) * abs(next_state) * 2.
        return .1 * next_state - (multiplier - 1) * .1 * distance * .2

    def objective(bias):
        state, c, total = 0., 1., 0.
        for t in range(2):
            action = bias + state
            next_state = state + .75 * action
            total += .9**t * c * step_reward(next_state)
            c *= 1 / (1 + np.exp(-(action - state)))
            state = next_state
        return total + (.9**2 * c * (.3 * state) if terminal_value else 0.)

    finite_difference = (objective(.2001) - objective(.1999)) / .0002
    original = wm.weight.detach().clone()
    stats = update_actor_critic(wm, actor, critic, starts, torch.optim.SGD(actor.parameters(), lr=.1),
                                torch.optim.SGD(critic.parameters(), lr=.1), horizon=2, gamma=.9,
                                actor_terminal_value=terminal_value, imagination_horizontal_cost_multiplier=multiplier)
    assert stats["actor_grad_norm"] == pytest.approx(abs(finite_difference), rel=1e-4)
    assert stats["actor_loss"] == pytest.approx(-objective(.2), rel=1e-5)
    assert (actor.bias - .2) * finite_difference > 0
    s1 = .75 * .2
    s2 = s1 + .75 * (.2 + s1)
    cont = 1 / (1 + np.exp(-.2))
    target1 = step_reward(s2) + .9 * cont * (.3 * s2)
    target0 = step_reward(s1) + .9 * cont * (.05 * .3 * s1 + .95 * target1)
    assert stats["value_target_mean"] == pytest.approx((target0 + cont * target1) / (1 + cont), rel=1e-5)
    assert actor.bias.grad.abs() <= .100001
    assert wm.weight.requires_grad and wm.weight.grad is None
    torch.testing.assert_close(wm.weight, original)


def test_distance_cost_uses_metric_first_contact_xy_and_retains_pathwise_gradient():
    spec = {"scales": {"position": 100., "velocity": 10.}, "control_dt": .1}
    state, following = torch.zeros(5, 18), torch.zeros(5, 18)
    # First row descends through the surface halfway through the control interval.
    # Its XY moves from (0, 0) to (6, 8) m; first contact is at (3, 4) m.
    state[:, 2] = .05 / 100.
    state[:, 5] = -1. / 10.
    following[:, :2] = torch.tensor([.06, .08])
    following[:, 16] = 1.
    following[1, :2] = 0.  # touchdown at the centre
    following[2, 16] = 0.  # still airborne
    following[4, :2] *= .4  # 2 m inside the target still costs 20 points
    following.requires_grad_()
    seen = torch.tensor([False, False, False, True, False])
    cost, seen = imagination.first_touchdown_distance_cost(state, following, seen, spec, 10.)
    torch.testing.assert_close(cost, torch.tensor([50., 0., 0., 0., 20.]))
    assert seen.tolist() == [True, True, False, True, True]
    cost.sum().backward()
    torch.testing.assert_close(following.grad[0, :2], torch.tensor([300., 400.]))
    assert torch.isfinite(following.grad).all()
    assert not following.grad[1:4].any()
    following.grad = None
    cost, _ = imagination.first_touchdown_distance_cost(
        state, following, torch.tensor([False, False, False, True, False]), spec, 10., free_radius_m=2.5)
    torch.testing.assert_close(cost, torch.tensor([25., 0., 0., 0., 0.]))
    cost.sum().backward()
    torch.testing.assert_close(following.grad[0, :2], torch.tensor([300., 400.]))
    assert not following.grad[1:].any()


@pytest.mark.parametrize("cost_per_m", [0., 10.])
def test_distance_cost_applied_once_per_episode_in_actor_update(monkeypatch, cost_per_m):
    class LandingModel(nn.Module):
        spec = {"scales": {"position": 10., "velocity": 2.}, "control_dt": .1}

        def __init__(self):
            super().__init__()
            self.contacts = iter([False, True, False, True])

        def step(self, state, action):
            following = state.clone()
            following[:, 0] += action[:, 0]
            following[:, 16] = next(self.contacts)
            return following, None, None

    starts = torch.zeros(3, 18)
    starts[:, :2] = torch.tensor([.3, .4])
    starts[1, 16] = 1.
    # The third origin is airborne after a contact in its recorded history.
    previously_touched = torch.tensor([False, False, True])
    actor, critic = nn.Linear(18, 4, bias=False), Critic(width=8)
    nn.init.zeros_(actor.weight)
    monkeypatch.setattr(imagination, "task_reward", lambda s, a, ns, p, spec:
                        (a[:, 0] * 0, torch.full_like(a[:, 0], .75)))
    stats = update_actor_critic(
        LandingModel(), actor, critic, starts, torch.optim.SGD(actor.parameters(), lr=0),
        torch.optim.SGD(critic.parameters(), lr=0), horizon=4, gamma=.5, actor_terminal_value=False,
        imagination_touchdown_distance_cost_per_m=cost_per_m, touchdown_before_start=previously_touched)
    # Only the first row is eligible. It lands twice, at t=1 and t=3.
    expected_return = -.5 * .75 * 5. * cost_per_m / 3
    assert stats["imagined_return"] == pytest.approx(expected_return)
    assert stats["actor_loss"] == pytest.approx(-expected_return)
    if cost_per_m:
        assert stats["imagined_touchdown_distance_cost"] == pytest.approx(-expected_return)
        assert stats["actor_grad_norm"] > 0
    else:
        assert "imagined_touchdown_distance_cost" not in stats


@pytest.mark.parametrize("free_radius", [0., 2.5])
def test_airborne_endpoint_cost_only_for_outstanding_live_landing(monkeypatch, free_radius):
    class WindowModel(nn.Module):
        spec = {"scales": {"position": 10., "velocity": 1.}, "control_dt": .1,
                "source_config": {"max_horizontal_distance": 20.}}

        def step(self, state, action):
            following = state.clone()
            following[:, 0] += action[:, 0]
            following[1, 16] = 1.  # first contact occurred inside the window
            return following, None, None

    starts = torch.zeros(5, 18)
    starts[:, :2] = torch.tensor([.3, .4])  # 5 metres
    starts[4, 0] = 4.  # bounded extrapolation outside the flight envelope
    previously_touched = torch.tensor([False, False, True, False, False])
    survival = torch.tensor([.75, .75, .75, 0., .75])
    actor, critic = nn.Linear(18, 4, bias=False), Critic(width=8)
    nn.init.zeros_(actor.weight)
    monkeypatch.setattr(imagination, "task_reward", lambda s, a, ns, p, spec: (0*a[:, 0], survival))
    stats = update_actor_critic(
        WindowModel(), actor, critic, starts, torch.optim.SGD(actor.parameters(), lr=0),
        torch.optim.SGD(critic.parameters(), lr=0), horizon=2, gamma=.5, actor_terminal_value=False,
        imagination_touchdown_distance_cost_per_m=10., touchdown_before_start=previously_touched,
        imagination_airborne_endpoint_distance_cost=True, touchdown_distance_free_radius_m=free_radius)
    touchdown = (5. - free_radius) * 10 / 5
    endpoint = .5**2 * .75**2 * (5 + 20 - 2*free_radius) * 10 / 5
    assert stats["imagined_airborne_endpoint_distance_cost"] == pytest.approx(endpoint)
    assert stats["imagined_touchdown_distance_cost"] == pytest.approx(touchdown)
    assert stats["actor_loss"] == pytest.approx(touchdown + endpoint)
    assert stats["actor_grad_norm"] > 0.


def test_observation_history_and_cpu_policy_checkpoint(tmp_path):
    spec = deterministic_spec(SimConfig())
    actor = Actor(width=12, vertical_only=True)
    frames = np.zeros((9, 14), dtype=np.float32)
    frames[:, 6] = 1
    frames[:, 2] = [2, 1, 0, 0, 0, 1e-3, 0, 0, 0]
    policy = Policy(actor, spec)
    actual = np.stack([policy.state(obs) for obs in frames])
    np.testing.assert_array_equal(actual, episode_features(frames, spec))
    policy.reset()
    path = tmp_path / "policy.pt"
    torch.save(policy_checkpoint(actor, spec), path)
    loaded = load_policy(path, device="cpu")
    actions = np.array([policy(obs) for obs in frames])
    np.testing.assert_array_equal(actions, [loaded(obs) for obs in frames])
    assert ((actions[:, 0] >= 0) & (actions[:, 0] <= 1)).all()
    np.testing.assert_array_equal(actions[:, 1:], 0)
    loaded.reset()
    np.testing.assert_array_equal(actions[0], loaded(frames[0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA checkpoint")
def test_cuda_policy_checkpoint_loads_on_cpu(tmp_path):
    spec = deterministic_spec(SimConfig())
    actor = Actor(width=8).cuda()
    path = tmp_path / "cuda-policy.pt"
    torch.save(policy_checkpoint(actor, spec), path)
    policy = load_policy(path, device="cpu")
    obs = np.zeros(14, dtype=np.float32)
    obs[6] = 1
    assert np.isfinite(policy(obs)).all()
    assert next(policy.actor.parameters()).device.type == "cpu"


def test_optional_critic_bound_preserves_negative_tail_and_checkpoint_keys():
    critic = Critic(width=8, upper_bound=100.)
    legacy = Critic(width=8)
    legacy.load_state_dict(critic.state_dict())
    state = torch.zeros(1, 18)
    with torch.no_grad():
        critic.network[-1].bias.fill_(-3.)
    assert critic(state).item() == pytest.approx(-300.)
    with torch.no_grad():
        critic.network[-1].bias.fill_(1.2)
    value = critic(state)
    assert value.item() < 100.
    value.backward()
    assert critic.network[-1].bias.grad.item() > 0


@pytest.mark.parametrize("vertical_first_column", [False, True])
@pytest.mark.parametrize("vertical_only", [False, True])
def test_yaw_frame_changes_neither_actor_nor_critic(vertical_first_column, vertical_only):
    from mun_agent.imagination import yaw_canonical_state
    torch.manual_seed(73)
    state = torch.randn(10, 18)
    if vertical_first_column:
        state[:, 6:8] = 0
    angle = torch.linspace(-3., 3., len(state))[:, None]
    rotated = state.clone()
    for i in (0, 3, 6, 9):
        x, y = state[:, i:i + 1], state[:, i + 1:i + 2]
        rotated[:, i:i + 1] = x * angle.cos() - y * angle.sin()
        rotated[:, i + 1:i + 2] = x * angle.sin() + y * angle.cos()
    torch.testing.assert_close(yaw_canonical_state(rotated), yaw_canonical_state(state))
    actor = Actor(width=16, vertical_only=vertical_only, yaw_invariant=True)
    if not vertical_only:
        assert torch.all(actor(state)[:, 1:].abs().sum(0) > 0)
    critic = Critic(width=16, yaw_invariant=True)
    nn.init.normal_(critic.network[-1].weight)
    for net in (actor, critic):
        torch.testing.assert_close(net(state), net(rotated), atol=1e-5, rtol=1e-5)


def test_score_function_uses_fixed_active_samples_and_ignores_post_abort(monkeypatch):
    class MeanOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.vertical_only = True
            self.bias = nn.Parameter(torch.zeros(4))

        def location(self, states):
            return self.bias.expand(*states.shape[:-1], 4)

    class RecordingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = nn.Parameter(torch.tensor(1.))
            self.spec = {}
            self.actions = []

        def step(self, state, action):
            assert not torch.is_grad_enabled()
            assert not state.requires_grad and not action.requires_grad
            self.actions.append(action.clone())
            assert not action[..., 1:].any()
            return state, self.gain * action[:, 0], None

    monkeypatch.setattr(imagination, "task_reward", lambda s, a, ns, p, spec: (p, torch.zeros_like(p)))
    torch.manual_seed(12)
    actor, critic, model = MeanOnly(), Critic(width=8), RecordingModel()
    std = .3
    starts = torch.zeros(64, 18, requires_grad=True)
    stats = imagination.update_sampled_actor_critic(model, actor, critic, starts,
        torch.optim.SGD(actor.parameters(), lr=.1), torch.optim.SGD(critic.parameters(), lr=0),
        horizon=3, action_std=std)
    first = model.actions[0][:, 0]
    # All later actions are after the first rule abort, with zero score weight.
    standardized = (first - first.mean()) / first.std(unbiased=False)
    analytic = (standardized * first.atanh() / std**2).mean()
    assert stats["actor_grad_norm"] == pytest.approx(analytic.item(), rel=1e-5)
    assert stats["value_target_mean"] == pytest.approx(first.mean().item(), abs=1e-6)
    assert stats["end_survival"] == 0
    assert actor.bias[0] > 0 and not actor.bias[1:].any()
    assert model.gain.grad is None and starts.grad is None
