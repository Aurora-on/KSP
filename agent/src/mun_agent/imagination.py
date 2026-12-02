"""Pathwise actor gradients and lambda-return value fitting on frozen model rollouts."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math

import torch
from torch import nn

from .deterministic import mlp
from .task_reward import task_reward


@dataclass(frozen=True)
class TouchdownMargin:
    speed_m_s: float
    cost_per_m_s: float

    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in (self.speed_m_s, self.cost_per_m_s)):
            raise ValueError("touchdown margin speed and cost must be finite and nonnegative")


_training_margin = ContextVar("imagined_touchdown_margin", default=None)


@contextmanager
def imagined_touchdown_margin(margin):
    """Supply a run-local option to the existing S3 trainer."""
    token = _training_margin.set(margin)
    try:
        yield
    finally:
        _training_margin.reset(token)


def _new_touchdown(state, following, seen):
    return (~seen) & (state[..., 16] == 0) & (following[..., 16] > 0)


def first_touchdown_cost(state, following, seen, velocity_scale, margin):
    """Charge the first airborne-to-supported transition at the incoming 3-D speed."""
    impact = _new_touchdown(state, following, seen)
    speed = torch.linalg.vector_norm(state[..., 3:6], dim=-1) * velocity_scale
    cost = margin.cost_per_m_s * (speed - margin.speed_m_s).clamp_min(0)
    return torch.where(impact, cost, 0.), seen | impact


def first_touchdown_distance_cost(state, following, seen, spec, cost_per_m, free_radius_m=0.):
    """Estimate target-relative XY at the first predicted contact within a control step."""
    impact = _new_touchdown(state, following, seen)
    position_scale = spec["scales"]["position"]
    height = (state[..., 2] * position_scale).clamp_min(0)
    # The model floors predicted height at zero, so it cannot provide an unrounded
    # crossing time. Use the incoming descent rate to estimate the fraction of the
    # step before contact; fall back to the supported endpoint for slower descents.
    descent = -state[..., 5] * spec["scales"]["velocity"] * spec["control_dt"]
    phase = torch.where(descent > height, height / descent.clamp_min(1e-8), 1.)
    xy = torch.lerp(state[..., :2], following[..., :2], phase.unsqueeze(-1))
    distance = torch.linalg.vector_norm(xy, dim=-1) * position_scale
    return torch.where(impact, cost_per_m * (distance - free_radius_m).relu(), 0.), seen | impact


def yaw_canonical_state(state):
    """Express world vectors in the lander heading frame; angular velocity and RCS axes are body-fixed."""
    # Position, velocity and the two rotation columns all transform under a
    # rotation about world z. Angular velocity is in the body frame.
    vectors = state[..., :12].reshape(*state.shape[:-1], 4, 3)
    first = vectors[..., 2, :2]
    second = vectors[..., 3, :2]
    fallback = torch.stack((second[..., 1], -second[..., 0]), dim=-1)
    heading = torch.where(first.norm(dim=-1, keepdim=True) > 1e-6, first, fallback)
    heading = nn.functional.normalize(heading, dim=-1, eps=1e-6)
    x, y = heading[..., 0:1], heading[..., 1:2]
    vx, vy = vectors[..., 0], vectors[..., 1]
    canonical = torch.stack((x * vx + y * vy, -y * vx + x * vy, vectors[..., 2]), dim=-1)
    return torch.cat((canonical.flatten(-2), state[..., 12:]), dim=-1)


class Actor(nn.Module):
    """Deterministic action in the agent's symmetric action coordinates."""
    def __init__(self, width=128, vertical_only=True, yaw_invariant=False):
        super().__init__()
        self.width = width
        self.vertical_only = vertical_only
        self.yaw_invariant = yaw_invariant
        self.network = mlp(18, width, 2, 4)
        nn.init.uniform_(self.network[-1].weight, -.003, .003)
        nn.init.zeros_(self.network[-1].bias)

    def project(self, action):
        if self.vertical_only:
            return torch.cat((action[..., :1], torch.zeros_like(action[..., 1:])), dim=-1)
        return action

    def location(self, state):
        features = yaw_canonical_state(state) if self.yaw_invariant else state
        return self.network(features)

    def forward(self, state):
        return self.project(self.location(state).tanh())


class Critic(nn.Module):
    """Return values in reward units, with a normalized regression coordinate."""
    def __init__(self, width=128, value_scale=100.0, upper_bound=None, yaw_invariant=False):
        super().__init__()
        if not math.isfinite(value_scale) or value_scale <= 0:
            raise ValueError("value_scale must be positive and finite")
        if upper_bound is not None and (not math.isfinite(upper_bound) or upper_bound <= 0):
            raise ValueError("upper_bound must be positive and finite")
        self.upper_bound = upper_bound
        self.yaw_invariant = yaw_invariant
        self.value_scale = float(value_scale)
        self.network = mlp(18, width, 2, 1)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, state):
        features = yaw_canonical_state(state) if self.yaw_invariant else state
        value = self.value_scale * self.network(features).squeeze(-1)
        if self.upper_bound is None:
            return value
        # Smooth upper envelope: values far below it remain in original reward
        # units and retain unit slope, including arbitrarily negative outcomes.
        temperature = 0.1 * self.value_scale
        return self.upper_bound - temperature * nn.functional.softplus((self.upper_bound - value) / temperature)


@contextmanager
def frozen_parameters(module):
    """Preserve the input Jacobian while excluding model weights from the gradient tape."""
    params = tuple(module.parameters())
    flags = [p.requires_grad for p in params]
    try:
        module.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)


def lambda_returns(rewards, continuations, values, gamma=.997, lam=.95):
    """Time-major tensors: rewards/continuations[H,B], values[H+1,B]."""
    if (rewards.shape != continuations.shape or values.shape != (len(rewards) + 1, *rewards.shape[1:])
            or not len(rewards)):
        raise ValueError("lambda-return needs H rewards and continuations and H+1 values")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma and lambda must lie in [0, 1]")
    last = values[-1]
    reversed_returns = []
    for t in reversed(range(len(rewards))):
        last = rewards[t] + gamma * continuations[t] * ((1 - lam) * values[t + 1] + lam * last)
        reversed_returns.append(last)
    return torch.stack(reversed_returns[::-1])


def update_actor_critic(model, actor, critic, starts, actor_optimizer, critic_optimizer, *,
                        horizon=32, gamma=.997, lam=.95, critic_epochs=2,
                        actor_terminal_value=True, imagination_horizontal_cost_multiplier=1.0,
                        touchdown_margin=None, imagination_touchdown_distance_cost_per_m=0.,
                        touchdown_before_start=None, imagination_airborne_endpoint_distance_cost=False,
                        touchdown_distance_free_radius_m=0.):
    """Optimize imagined rewards, with optional actor bootstrap, then fit critic λ-returns."""
    if (type(horizon) is not int or horizon < 1 or type(critic_epochs) is not int or critic_epochs < 1
            or starts.ndim != 2 or starts.shape[1] != 18 or not len(starts)):
        raise ValueError("positive horizon, critic_epochs and a batch of 18-D states are required")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma and lambda must lie in [0, 1]")
    if not math.isfinite(imagination_touchdown_distance_cost_per_m) or imagination_touchdown_distance_cost_per_m < 0:
        raise ValueError("touchdown distance cost per metre must be finite and nonnegative")
    if imagination_airborne_endpoint_distance_cost and not imagination_touchdown_distance_cost_per_m:
        raise ValueError("airborne endpoint cost requires a positive touchdown distance cost")
    if not math.isfinite(touchdown_distance_free_radius_m) or touchdown_distance_free_radius_m < 0:
        raise ValueError("touchdown distance free radius must be finite and nonnegative")
    state = starts.detach()
    margin = touchdown_margin if touchdown_margin is not None else _training_margin.get()
    # Count only transitions predicted inside this rollout. Starting on the
    # ground costs nothing; a subsequent liftoff and landing qualifies once.
    seen_touchdown = torch.zeros_like(state[:, 16], dtype=torch.bool) if margin is not None else None
    if imagination_touchdown_distance_cost_per_m:
        # The distance term scores an episode's first contact. Origins sampled
        # on support or after a previous observed contact have already landed.
        distance_seen = state[:, 16] > 0
        discounted_distance_cost = torch.zeros_like(state[:, 0])
        if touchdown_before_start is not None:
            if touchdown_before_start.shape != distance_seen.shape or touchdown_before_start.dtype != torch.bool:
                raise ValueError("touchdown_before_start must be a boolean mask matching the batch")
            distance_seen = distance_seen | touchdown_before_start
    survival = torch.ones_like(state[:, 0])
    states = [state]
    rewards, continues, weights = [], [], []
    with frozen_parameters(model), frozen_parameters(critic):
        trajectory_return = torch.zeros_like(survival)
        for t in range(horizon):
            action = actor(state)
            following, probs, _ = model.step(state, action)
            reward, continuation = task_reward(state, action, following, probs, model.spec)
            if imagination_horizontal_cost_multiplier != 1.0:
                distance = torch.linalg.vector_norm(following[..., :2], dim=-1) * model.spec["scales"]["position"]
                extra_cost = (imagination_horizontal_cost_multiplier - 1) * model.spec["source_config"]["reward"]["horizontal_cost"]
                reward = reward - extra_cost * distance * model.spec["control_dt"]
            if margin is not None:
                cost, seen_touchdown = first_touchdown_cost(
                    state, following, seen_touchdown, model.spec["scales"]["velocity"], margin)
                reward = reward - cost
            if imagination_touchdown_distance_cost_per_m:
                cost, distance_seen = first_touchdown_distance_cost(
                    state, following, distance_seen, model.spec, imagination_touchdown_distance_cost_per_m,
                    touchdown_distance_free_radius_m)
                reward = reward - cost
                discounted_distance_cost += gamma**t * survival.detach() * cost.detach()
            trajectory_return = trajectory_return + gamma**t * survival * reward
            weights.append(survival.detach())
            rewards.append(reward.detach())
            continues.append(continuation.detach())
            # Exact zero survival occurs after a rule abort. Keep those
            # rows at a bounded state; their subsequent terms carry zero weight.
            state = torch.where((survival > 0).unsqueeze(-1), following, state)
            survival = survival * continuation
            states.append(state.detach())

        actor_return = trajectory_return
        if imagination_airborne_endpoint_distance_cost:
            # Approximate the unobserved landing by the final XY position. Charge
            # only surviving trajectories whose first landing is still outstanding.
            distance = torch.linalg.vector_norm(state[..., :2], dim=-1) * model.spec["scales"]["position"]
            radius = distance.clamp(max=model.spec["source_config"]["max_horizontal_distance"])
            excess = (radius - touchdown_distance_free_radius_m).relu()
            endpoint_cost = gamma**horizon * survival * (~distance_seen) * excess * imagination_touchdown_distance_cost_per_m
            actor_return = actor_return - endpoint_cost
        if actor_terminal_value:
            actor_return = actor_return + gamma**horizon * survival * critic(state)
        objective = actor_return.mean()
        actor_optimizer.zero_grad(set_to_none=True)
        (-objective).backward()
        actor_norm = nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        nn.utils.clip_grad_value_(actor.parameters(), .1)
        actor_optimizer.step()

    visited = torch.stack(states)
    weights = torch.stack(weights)
    with torch.no_grad():
        targets = lambda_returns(torch.stack(rewards), torch.stack(continues), critic(visited), gamma, lam)
    critic_loss, critic_norm = fit_values(critic, visited[:-1], targets, weights, critic_optimizer, critic_epochs)
    metrics = {
        "actor_loss": -objective.detach().item(), "critic_loss": critic_loss.detach().item(),
        "actor_grad_norm": actor_norm.item(), "critic_grad_norm": critic_norm.item(),
        "imagined_return": trajectory_return.detach().mean().item(),
        "end_survival": survival.detach().mean().item(),
        "value_target_mean": (weights * targets).sum().item() / weights.sum().item(),
    }
    if imagination_touchdown_distance_cost_per_m:
        metrics["imagined_touchdown_distance_cost"] = discounted_distance_cost.mean().item()
    if imagination_airborne_endpoint_distance_cost:
        metrics["imagined_airborne_endpoint_distance_cost"] = endpoint_cost.detach().mean().item()
    return metrics


def fit_values(critic, visited, targets, weights, critic_optimizer, critic_epochs):
    """Optimize the normalized fixed lambda targets with incoming survival weights."""
    for _ in range(critic_epochs):
        values = critic(visited)
        errors = (values - targets) / critic.value_scale
        critic_loss = (weights * errors.square()).sum() / weights.sum().clamp_min(1)
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
        critic_optimizer.step()
    return critic_loss, critic_norm


def sampled_action(actor, state, action_std):
    """Return (internal padded action, active pre-tanh latent) for one or many states."""
    if not math.isfinite(action_std) or action_std <= 0:
        raise ValueError("Gaussian action_std must be positive and finite")
    channels = 1 if actor.vertical_only else 4
    mean = actor.location(state)[..., :channels]
    latent = mean + action_std * torch.randn_like(mean)
    return nn.functional.pad(latent.tanh(), (0, 4 - channels)), latent


def update_sampled_actor_critic(model, actor, critic, starts, actor_optimizer, critic_optimizer, *,
                                horizon=32, gamma=.997, lam=.95, critic_epochs=2, action_std=.3):
    """Score-function policy gradient on frozen trajectories of a squashed Gaussian actor."""
    if (type(horizon) is not int or horizon < 1 or type(critic_epochs) is not int or critic_epochs < 1
            or starts.ndim != 2 or starts.shape[1] != 18 or not len(starts)):
        raise ValueError("positive horizon, critic_epochs and a batch of 18-D states are required")
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1 or not math.isfinite(action_std) or action_std <= 0:
        raise ValueError("invalid discount, lambda or Gaussian action standard deviation")
    # The simulator interface masks RCS in the vertical task. Its probability
    # density and gradient are one-dimensional, as is its sampled action.
    channels = 1 if actor.vertical_only else 4
    with torch.no_grad():
        state = starts.detach()
        survival = torch.ones_like(state[:, 0])
        states, rewards, continues, weights, samples = [state], [], [], [], []
        discounted_total = torch.zeros_like(survival)
        objective_weights = []
        for t in range(horizon):
            action, sample = sampled_action(actor, state, action_std)
            following, probs, _ = model.step(state, action)
            reward, continuation = task_reward(state, action, following, probs, model.spec)
            objective_weights.append(gamma**t * survival)
            discounted_total += objective_weights[-1] * reward
            weights.append(survival)
            rewards.append(reward)
            continues.append(continuation)
            samples.append(sample)
            state = torch.where((survival > 0).unsqueeze(-1), following, state)
            survival = survival * continuation
            states.append(state)

        visited = torch.stack(states)
        weights = torch.stack(weights)
        objective_weights = torch.stack(objective_weights)
        latent = torch.stack(samples)
        values = critic(visited)
        targets = lambda_returns(torch.stack(rewards), torch.stack(continues), values, gamma, lam)
        advantage = targets - values[:-1]
        # Center and scale over the same discounted, survival-weighted batch.
        mass = objective_weights.sum().clamp_min(1)
        centered = advantage - (objective_weights * advantage).sum() / mass
        spread = ((objective_weights * centered.square()).sum() / mass).sqrt().clamp_min(1e-6)
        standardized = centered / spread

    location = actor.location(visited[:-1])[..., :channels]
    gaussian = -.5 * ((latent - location) / action_std).square() - math.log(action_std * math.sqrt(2 * math.pi))
    # Stable log Jacobian of tanh at the saved latent, including saturated actions.
    log_jacobian = 2 * (math.log(2.) - latent - nn.functional.softplus(-2 * latent))
    log_prob = (gaussian - log_jacobian).sum(-1)
    actor_loss = -(objective_weights * standardized * log_prob).sum() / mass
    actor_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    actor_norm = nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
    nn.utils.clip_grad_value_(actor.parameters(), .1)
    actor_optimizer.step()
    critic_loss, critic_norm = fit_values(critic, visited[:-1], targets, weights, critic_optimizer, critic_epochs)
    return {"actor_loss": actor_loss.detach().item(), "critic_loss": critic_loss.detach().item(),
            "actor_grad_norm": actor_norm.item(), "critic_grad_norm": critic_norm.item(),
            "imagined_return": discounted_total.mean().item(), "end_survival": survival.mean().item(),
            "value_target_mean": (weights * targets).sum().item() / weights.sum().item(),
            "advantage_std": spread.item()}
