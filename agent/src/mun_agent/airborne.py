"""Experimental observation-only free-flight regression with the frozen S1 contact model.

All increments are per control interval in the checkpoint's normalized coordinates.
The regression basis encodes rigid-body kinematics. No integration calls, simulator
vehicle constants or episode labels enter the predictor.
"""
import math

import torch
from torch import nn
from torch.nn.functional import normalize

from .deterministic import decode_reward
from .task_reward import advance_history


def _products(omega):
    return omega.roll(1, -1) * omega.roll(-1, -1)


def _rotation(columns):
    x = normalize(columns[..., :3], dim=-1)
    z = normalize(torch.linalg.cross(x, columns[..., 3:]), dim=-1)
    return torch.stack((x, torch.linalg.cross(z, x), z), -1)


def _rotate(rotation, vector):
    """Apply a body-frame rotation vector on the right using Rodrigues' formula."""
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    theta = torch.linalg.vector_norm(vector, dim=-1)[..., None, None]
    linear = torch.sinc(theta / math.pi)
    quadratic = .5 * torch.sinc(theta / (2 * math.pi)).square()
    first = rotation @ skew
    return rotation + linear * first + quadratic * (first @ skew)


def _translation(axis, throttle, fuel):
    down = torch.zeros_like(axis)
    down[..., 2] = -1.
    projected = axis * throttle
    return torch.stack((down, projected, projected * (1. - fuel)), -1)


def _fit(features, targets):
    design = features.reshape(-1, features.shape[-1])
    result = torch.linalg.lstsq(design, targets.reshape(-1), driver="gelsd")
    if result.rank.item() != design.shape[-1] or not torch.isfinite(result.solution).all():
        raise ValueError("insufficient independent free-flight data")
    return result.solution


class AirborneRegression(nn.Module):
    """Evaluate a second dynamics model above the existing 10 m diagnostic boundary."""

    def __init__(self, base, angular, translation, burn):
        super().__init__()
        self.base = base
        self.spec = base.spec
        self.register_buffer("angular", angular)
        self.register_buffer("translation", translation)
        self.register_buffer("burn", burn)

    @classmethod
    @torch.no_grad()
    def fit(cls, base, train, *, torque_bias=False):
        """Fit from training transitions alone. Successors are used here as supervision."""
        if train.spec != base.spec:
            raise ValueError("incompatible training features")
        scales = base.spec["scales"]
        high = (train.current[:, 2] * scales["position"] >= 10.) & (
            train.following[:, 2] * scales["position"] >= 10.)
        if not high.any():
            raise ValueError("no high-altitude training transitions")
        state, action, end = [array[high].detach().cpu().double() for array in
                              (train.current, train.actions, train.following)]
        omega = state[:, 12:15]
        d_omega = end[:, 12:15] - omega
        midpoint = omega + .5 * d_omega
        inputs = action[:, 1:]
        terms = [inputs, _products(midpoint)]
        if torque_bias:
            # Estimate the intercept and throttle-dependent body torque from replay.
            terms.extend([torch.ones_like(inputs), (.5 * (action[:, :1] + 1.)).expand_as(inputs)])
        features = torch.stack(terms, -1)
        angular = torch.stack([_fit(features[:, i], d_omega[:, i]) for i in range(3)])
        dt = base.spec["control_dt"]
        mid_axis = _rotate(_rotation(state[:, 6:12]),
                           midpoint * (.5 * dt * scales["angular_velocity"]))[:, :, 2]
        throttle = .5 * (action[:, :1] + 1.)
        basis = _translation(mid_axis, throttle, state[:, 15:16])
        translation = _fit(basis, end[:, 3:6] - state[:, 3:6])
        burn = _fit(throttle, state[:, 15] - end[:, 15])
        ref = next(base.parameters())
        return cls(base, angular.to(ref), translation.to(ref), burn.to(ref))

    def advance(self, state, action):
        scales, dt = self.spec["scales"], self.spec["control_dt"]
        omega = state[..., 12:15]
        controlled = action[..., 1:] * self.angular[:, 0]
        if self.angular.shape[-1] == 4:
            controlled = (controlled + self.angular[:, 2]
                          + (.5 * action[..., :1] + .5) * self.angular[:, 3])
        first = controlled + _products(omega) * self.angular[:, 1]
        change = controlled + _products(omega + .5 * first) * self.angular[:, 1]
        angle = (omega + .5 * change) * (dt * scales["angular_velocity"])
        rotation = _rotation(state[..., 6:12])
        axis = _rotate(rotation, .5 * angle)[..., :, 2]
        rotated = _rotate(rotation, angle)
        throttle = .5 * (action[..., :1] + 1.)
        fuel = state[..., 15:16]
        delta = _translation(axis, throttle, fuel) @ self.translation
        velocity = state[..., 3:6] + delta
        factor = dt * scales["velocity"] / scales["position"]
        position = state[..., :3] + factor * (state[..., 3:6] + .5 * delta)
        following = torch.cat((position, velocity, rotated[..., :, 0], rotated[..., :, 1],
                               omega + change, fuel - self.burn * throttle), -1)
        # The branch decision uses only the current model state and its own prediction.
        high = state[..., 2:3] * scales["position"] >= 10.
        free = high & (position[..., 2:3] > 0.) & (following[..., 15:16] >= 0.) & (state[..., 16:17] == 0)
        return torch.where(free, advance_history(state, following, self.spec),
                           self.base.advance(state, action))

    def step(self, state, action):
        following = self.advance(state, action)
        logits, reward = self.base.heads(state, action, following)
        probabilities = (logits - self.base.class_weights.log()).softmax(-1)
        return following, probabilities, decode_reward(reward)


    @torch.no_grad()
    def context_history(self, states, actions):
        """Return one causal gravity/thrust estimate per origin of a single episode.

        The first origin uses unit multipliers. Row t uses transitions [0,t) only.
        Do not update the estimate with real observations during an open-loop rollout.
        """
        if (states.ndim != 2 or states.shape[1] != 18 or len(states) == 0 or
                actions.shape != (len(states) - 1, 4)):
            raise ValueError("expected L+1 states and L applied internal actions")
        if not len(actions):
            return states.new_ones(1, 2)
        old, end = states[:-1], states[1:]
        start_axis = _rotation(old[:, 6:12])[:, :, 2]
        end_axis = _rotation(end[:, 6:12])[:, :, 2]
        throttle = (actions[:, :1] + 1.) * .5
        g, thrust, extra = self.translation
        projected = (start_axis + end_axis) * (.5 * throttle) * (thrust + extra * (1. - old[:, 15:16]))
        gravity = torch.zeros_like(projected)
        gravity[:, 2] = -g
        design = torch.stack((gravity, projected), -1).double()
        residual = (end[:, 3:6] - old[:, 3:6]).double() - design.sum(-1)
        high = torch.minimum(old[:, 2], end[:, 2]) * self.spec["scales"]["position"] >= 10.
        left = design.transpose(1, 2) * high[:, None, None]
        gram = (left @ design).cumsum(0)
        response = (left @ residual[:, :, None]).cumsum(0)
        # Ridge prior centred on the nominal model, scaled by one gravity increment.
        scale = g.double().square().clamp_min(torch.finfo(gram.dtype).eps)
        prior = torch.eye(2, dtype=gram.dtype, device=gram.device) * scale
        shifts = torch.linalg.solve(gram + prior, response)
        return torch.cat((states.new_ones(1, 2), 1. + shifts[..., 0].to(states)))

    def advance_conditioned(self, state, action, context):
        """Propagate one step with the fixed estimate from the prediction origin."""
        if context.shape != (*state.shape[:-1], 2):
            raise ValueError("expected one gravity/thrust pair per state")
        nominal = self.advance(state, action)
        dv = nominal[..., 3:6] - state[..., 3:6]
        gravity = torch.zeros_like(dv)
        gravity[..., 2] = -self.translation[0]
        delta = (context[..., :1] - 1.) * gravity + (context[..., 1:] - 1.) * (dv - gravity)
        scales = self.spec["scales"]
        high = (state[..., 2] * scales["position"] >= 10.) & (nominal[..., 2] > 0.) & (state[..., 16] == 0.)
        adjust = delta * high[..., None]
        factor = .5 * self.spec["control_dt"] * scales["velocity"] / scales["position"]
        position = nominal[..., :3] + adjust * factor
        physical = torch.cat((position[..., :2], position[..., 2:3].clamp_min(0.),
                              nominal[..., 3:6] + adjust, nominal[..., 6:16]), -1)
        return advance_history(state, physical, self.spec)
