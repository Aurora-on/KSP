from types import SimpleNamespace

import pytest
import torch
from mun_lander import SimConfig

from mun_agent.airborne import AirborneRegression
from mun_agent.deterministic import DeterministicModel
from mun_agent.interface import deterministic_spec


def model_states():
    torch.manual_seed(7)
    spec = deterministic_spec(SimConfig.load_default())
    base = DeterministicModel(spec, width=16, kinematic=True, contact_margin=True)
    angular = torch.tensor([[.3, 0.], [.4, 0.], [.2, 0.]])
    model = AirborneRegression(base, angular, torch.tensor([.03, .25, .09]), torch.tensor([.001]))
    state = torch.zeros(80, 18)
    state[:, 2] = 4.
    state[:, 6] = state[:, 10] = 1.
    state[:, 12:15] = torch.randn(80, 3)
    state[:, 15] = torch.rand(80) * .3 + .7
    action = (torch.rand(80, 4) - .5) * 2
    return model, state, action


def test_regression_recovers_known_coefficients_and_excludes_low_rows():
    model, state, action = model_states()
    following = model.advance(state, action).detach()
    following[0] = 0.
    following[0, 5] = 1e6
    data = SimpleNamespace(spec=model.spec, current=state, actions=action, following=following)
    fit = AirborneRegression.fit(model.base, data)
    for name in ("angular", "translation", "burn"):
        torch.testing.assert_close(getattr(fit, name), getattr(model, name), atol=1e-6, rtol=1e-4)
    data.actions = torch.zeros_like(action)
    with pytest.raises(ValueError, match="independent"):
        AirborneRegression.fit(model.base, data)
    data.current = torch.zeros_like(state)
    with pytest.raises(ValueError, match="no high-altitude"):
        AirborneRegression.fit(model.base, data)


def test_fallback_history_rotation_and_finite_gradients():
    model, state, action = model_states()
    state[0, 2] = .49
    state[1, 16] = .2
    state[2, 15] = 0.
    state[3, 5] = -400.
    state[4, 12:15] = 0.
    state[4, 2] = .5  # 10 m is included in free flight.
    action[4, :] = 0.
    state.requires_grad_()
    action.requires_grad_()
    expected = model.base.advance(state[:4], action[:4])
    following, probabilities, reward = model.step(state, action)
    torch.testing.assert_close(following[:4], expected)
    assert following[4, 5].item() > .09
    assert torch.allclose(following[4:, 17], torch.full_like(state[4:, 17], 1. / model.spec["episode_step_cap"]))
    x, y = following[4:, 6:9], following[4:, 9:12]
    torch.testing.assert_close(x.norm(dim=-1), torch.ones(len(x)))
    torch.testing.assert_close(y.norm(dim=-1), torch.ones(len(y)))
    assert (x * y).sum(-1).abs().max() < 1e-6
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(len(state)))
    assert reward.isfinite().all()
    (following.sum() + probabilities[:, 0].sum()).backward()
    assert state.grad.isfinite().all() and action.grad.isfinite().all()


def test_context_uses_only_available_prefix_and_stays_fixed_in_rollout():
    model, state, action = model_states()
    state[:, 5] = torch.linspace(0., -1., len(state))
    context = model.context_history(state, action[:-1])
    torch.testing.assert_close(context[0], torch.ones(2))
    for t in (0, 1, 15, 32, 63):
        shortened = model.context_history(state[:t+1], action[:t])
        torch.testing.assert_close(context[t], shortened[-1])
    assert (context[1:] - 1.).abs().max() > 0.
    expected = model.advance(state, action)
    torch.testing.assert_close(model.advance_conditioned(state, action, torch.ones_like(context)), expected)
    state[:, 2] = .2
    torch.testing.assert_close(model.context_history(state, action[:-1]), torch.ones_like(context))
    torch.testing.assert_close(model.advance_conditioned(state, action, context), model.advance(state, action))
    with pytest.raises(ValueError):
        model.context_history(state, action)
    with pytest.raises(ValueError):
        model.advance_conditioned(state, action, context[:-1])


def test_throttle_terms_fit_from_observations_and_do_not_modify_applied_controls():
    model, state, action = model_states()
    model.angular = torch.cat((model.angular, torch.tensor([[.01, .1], [.02, .2], [-.02, -.1]])), 1)
    old = action.clone()
    following = model.advance(state, action).detach()
    data = SimpleNamespace(spec=model.spec, current=state, actions=action, following=following)
    fit = AirborneRegression.fit(model.base, data, torque_bias=True)
    torch.testing.assert_close(model.angular, fit.angular, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(following, fit.advance(state, action))
    assert torch.equal(action, old)
