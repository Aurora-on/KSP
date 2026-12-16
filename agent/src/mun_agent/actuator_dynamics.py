"""Causal adaptation of frozen body-frame D transitions.

History is an explicit argument, newest first. It describes applied commands
*before* the current input. These modules are only used in the training world
model. No transformation is inserted between a flight policy and the environment.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from .body_dynamics import BodyFrameModel, body_to_world, integrate_attitude
from .deterministic import decode_reward
from .task_reward import advance_history


def initial_history(state: torch.Tensor) -> torch.Tensor:
    """No actuation before reset. In model coordinates zero throttle is -1."""
    history = state.new_zeros((*state.shape[:-1], 2, 4))
    history[..., 0] = -1.
    return history


def shift_history(action: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Update only with the current action and previous one, preserving gradients."""
    return torch.stack((action, history[..., 0, :]), dim=-2)


def _templates(kind):
    """Initialize a basis of projections in command space, not a thruster layout."""
    directions, centers = [], []
    if kind != "linear":
        for v in torch.eye(3):
            for sign in (-1., 1.):
                for center in (.035, .07, .105):
                    directions.append(sign * v)
                    centers.append(center)
    if kind in ("project", "adaptive", "context"):
        for i, j in itertools.combinations(range(3), 2):
            for a, b in itertools.product((-1., 1.), repeat=2):
                v = torch.zeros(3)
                v[i], v[j] = a, b
                directions.append(v / v.norm())
                centers.append(.055)
    axes = torch.stack(directions) if directions else torch.zeros(0, 3)
    return axes, torch.tensor(centers)


class ActuatorDynamics(nn.Module):
    """Learn corrections to angular and linear acceleration in the body frame.

    The two causal filter rows model the lag of throttle and attitude control.
    The optional context uses measured velocity, angular rate and gravity
    direction. Neither requested initial states nor target position are inputs
    to the correction.
    """

    KINDS = ("linear", "separate", "project", "adaptive", "context")

    def __init__(self, base: BodyFrameModel, kind: str = "context"):
        super().__init__()
        if not isinstance(base, BodyFrameModel):
            raise TypeError("expected a body-frame D model")
        if kind not in self.KINDS:
            raise ValueError(f"unknown response model {kind!r}")
        self.kind = kind
        self.base = base.eval().requires_grad_(False)
        self.spec = base.spec
        self.lag = nn.Parameter(torch.tensor([[.6, .38, .02], [.5, .48, .02]]).log())
        axes, centers = _templates(kind)
        if kind in ("adaptive", "context"):
            self.direction = nn.Parameter(axes)
            self.onset = nn.Parameter(centers.log())
        else:
            self.register_buffer("direction", axes)
            self.register_buffer("onset", centers.log())
        width = 7 + len(centers) + (8 if kind == "context" else 0)
        self.weight = nn.Parameter(torch.zeros(width, 6))
        self.vertical = nn.Parameter(torch.tensor(0.))
        self.to(self.base.delta_std)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def residual_parameters(self):
        return dict(self.named_parameters(recurse=False))

    def export_residual(self):
        return {name: p.detach().clone() for name, p in self.residual_parameters().items()}

    @torch.no_grad()
    def load_residual(self, values):
        """Validate the entire record before replacing any parameter."""
        params = self.residual_parameters()
        if params.keys() != values.keys():
            raise ValueError("unexpected response parameter names")
        for name, p in params.items():
            value = values[name]
            if (not isinstance(value, torch.Tensor) or value.shape != p.shape
                    or value.dtype != p.dtype or not torch.isfinite(value).all()):
                raise ValueError(f"invalid response tensor {name}")
        if not torch.isfinite(values.get("onset", self.onset).exp()).all():
            raise ValueError("invalid activation onset")
        for name, p in params.items():
            p.copy_(values[name])
        return self

    def _features(self, state, action, history):
        if (state.shape[-1:] != (18,) or action.shape != (*state.shape[:-1], 4)
                or history.shape != (*state.shape[:-1], 2, 4)):
            raise ValueError("expected matching state [...,18], action [...,4], history [...,2,4]")
        rotation = body_to_world(state[..., 6:12])
        commands = torch.cat((action.unsqueeze(-2), history), -2)
        taps = self.lag.softmax(-1)
        throttle = (commands[..., 0] * taps[0]).sum(-1, keepdim=True)
        angular = commands[..., 1:]
        control = (angular * taps[1, :, None]).sum(-2)
        filtered = torch.cat((throttle, control), -1)

        # The engine and its interaction with the three attitude channels share
        # a delay. Apply nonlinear activation before averaging command history.
        theta = (commands[..., :1] + 1) * .5
        engine = (torch.cat((theta, theta * angular), -1) * taps[0, :, None]).sum(-2)
        features = [engine, control]
        if len(self.direction):
            axes = F.normalize(self.direction, dim=-1, eps=1e-6)
            projection = angular @ axes.T
            gate = torch.sigmoid((projection - self.onset.exp()) / .006)
            features.append((projection.relu() * gate * taps[1, :, None]).sum(-2))
        if self.kind == "context":
            velocity = (state[..., None, 3:6] @ rotation).squeeze(-2)
            features.extend((state[..., 12:15] * .05, rotation[..., 2, :2] * .1, velocity * .015))
        return rotation, filtered, torch.cat(features, -1)

    def _transition(self, state, action, history):
        rotation, filtered, features = self._features(state, action, history)
        proposal = self.base.advance(state, filtered)
        local = features @ self.weight
        dt, scales = self.spec["control_dt"], self.spec["scales"]
        airborne = (state[..., 16:17] <= 0).to(features.dtype)
        rate = proposal[..., 12:15] + airborne * local[..., :3] * (dt / scales["angular_velocity"])
        mid = (state[..., 12:15] + rate) * (.5 * dt * scales["angular_velocity"])
        attitude = integrate_attitude(rotation, mid)

        # A shared vertical residual is identifiable in the task frame. The
        # learned translation must not lift a state through the contact floor.
        vertical = rotation[..., 2, :] * self.vertical
        accel = (rotation @ (local[..., 3:] + vertical).unsqueeze(-1)).squeeze(-1)
        dv = accel * dt * airborne * (proposal[..., 2:3] > 0).to(features.dtype)
        velocity = proposal[..., 3:6] + dv / scales["velocity"]
        position = proposal[..., :3] + dv * (.5 * dt / scales["position"])
        position = torch.cat((position[..., :2], position[..., 2:3].clamp_min(0)), -1)
        physical = torch.cat((position, velocity, attitude, rate, proposal[..., 15:16]), -1)
        return advance_history(state, physical, self.spec), filtered

    def advance(self, state, action, history):
        return self._transition(state, action, history)[0]

    def step(self, state, action, history):
        following, filtered = self._transition(state, action, history)
        logits, reward = self.base.heads(state, filtered, following)
        probs = (logits - self.base.class_weights.log()).softmax(-1)
        return following, probs, decode_reward(reward)

    @torch.no_grad()
    def initialize(self, current, action, history, following, *, penalty=.001):
        """Fit the single-step residual by ridge regression on pre-contact rows."""
        if not math.isfinite(penalty) or penalty <= 0:
            raise ValueError("expected a positive finite ridge penalty")
        if current.ndim != 2 or current.shape != following.shape or not len(current):
            raise ValueError("supply a nonempty batch of paired transitions")
        if not all(torch.isfinite(x).all() for x in (current, action, history, following)):
            raise ValueError("transition data must be finite")
        if (current[:, 16] != 0).any() or (following[:, 16] != 0).any():
            raise ValueError("only fully airborne transitions may initialize this model")
        rotation, filtered, features = self._features(current, action, history)
        prediction = self.base.advance(current, filtered)
        scales, dt = self.spec["scales"], self.spec["control_dt"]
        rate = (following[:, 12:15] - prediction[:, 12:15]) * (scales["angular_velocity"] / dt)
        dv = (following[:, 3:6] - prediction[:, 3:6]) * (scales["velocity"] / dt)
        accel = (dv[:, None, :] @ rotation).squeeze(1)
        target = torch.cat((rate, accel), -1).double()
        up = rotation[:, 2, :].double()
        x = features.double()
        reg = x.T @ x + penalty * torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
        coeffs = torch.linalg.solve(reg, x.T @ torch.cat((target, up), -1))
        # Eliminate all per-output weights to solve for the one common drift.
        err = target - x @ coeffs[:, :6]
        residual_up = up - x @ coeffs[:, 6:]
        g = (up * err[:, 3:]).sum() / ((up * residual_up).sum() + penalty)
        weights = coeffs[:, :6].clone()
        weights[:, 3:] -= g * coeffs[:, 6:]
        if not torch.isfinite(weights).all() or not torch.isfinite(g):
            raise ValueError("non-finite response fit")
        self.weight.copy_(weights)
        self.vertical.copy_(g)

