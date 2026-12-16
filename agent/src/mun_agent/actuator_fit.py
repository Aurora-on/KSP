"""Pre-contact sequence fitting for the offline Apollo actuator study."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .actuator_dynamics import ActuatorDynamics, initial_history, shift_history
from .body_dynamics import body_to_world
from .interface import episode_features, ground_frames, to_internal_action


@dataclass(frozen=True)
class AirborneSequences:
    current: torch.Tensor
    actions: torch.Tensor
    history: torch.Tensor
    following: torch.Tensor
    remaining: torch.Tensor
    lengths: tuple[int, ...]

    @classmethod
    def from_episodes(cls, episodes, spec, device="cpu"):
        """Use only complete, regular control intervals before first contact.

        A sequence may be an unscored recording. The reader consumes only
        observations, applied commands, contact bits and elapsed durations.
        """
        rows = []
        lengths = []
        dt = spec["control_dt"]
        for ep in episodes:
            action = to_internal_action(ep.action)
            if action.ndim != 2 or len(ep.obs) != len(action) + 1:
                raise ValueError("actions must be bracketed by observations")
            if (np.abs(action) > 1.).any() or not np.isfinite(action).all():
                raise ValueError("applied actions must be finite and in bounds")
            if ep.dt is None or np.shape(ep.dt) != (len(action),):
                raise ValueError("recorded elapsed durations are required")
            if ep.contact is not None and np.shape(ep.contact) != (len(ep.obs),):
                raise ValueError("expected a contact bit for each observation")
            contact = ground_frames(ep.obs, spec, ep.contact)
            valid = (~contact[:-1] & ~contact[1:]
                     & np.isclose(ep.dt, dt, rtol=0., atol=1.e-5))
            invalid = np.flatnonzero(~valid)
            n = int(invalid[0]) if len(invalid) else len(action)
            lengths.append(n)
            if not n:
                continue
            frames = episode_features(ep.obs[:n + 1], spec, contact=contact[:n + 1])
            states = torch.as_tensor(frames, device=device)
            commands = torch.as_tensor(action[:n], device=device)
            history = initial_history(states[:n])
            history[1:, 0] = commands[:-1]
            history[2:, 1] = commands[:-2]
            remaining = torch.arange(n, 0, -1, device=device)
            rows.append((states[:-1], commands, history, states[1:], remaining))
        if not rows:
            raise ValueError("no complete airborne transitions")
        return cls(*(torch.cat(items) for items in zip(*rows, strict=True)), tuple(lengths))

    def initialize(self, model: ActuatorDynamics, penalty=.001):
        model.initialize(self.current, self.actions, self.history, self.following, penalty=penalty)

    def rollouts(self, model, origins, leads):
        """Replay applied actions from one observed state, without teacher forcing."""
        if not leads or any(type(h) is not int or h <= 0 for h in leads):
            raise ValueError("expected positive integer horizons")
        if (origins.ndim != 1 or not len(origins) or origins.dtype != torch.long
                or (origins < 0).any() or (origins >= len(self.current)).any()):
            raise ValueError("expected valid sequence origins")
        x = self.current[origins]
        history = self.history[origins]
        left = self.remaining[origins]
        for step in range(1, max(leads) + 1):
            active = left >= step
            if not active.any():
                break
            if not active.all():
                origins = origins[active]
                x, history, left = x[active], history[active], left[active]
            idx = origins + step - 1
            action = self.actions[idx]
            x = model.advance(x, action, history)
            history = shift_history(action, history)
            if step in leads:
                yield step, x, self.following[idx]


def motion_errors(prediction, target, spec):
    """SI speed-vector error, body-rate error, and thrust-axis chord length."""
    rotation = body_to_world(prediction[..., 6:12])
    reference = body_to_world(target[..., 6:12])
    scales = spec["scales"]
    velocity = (prediction[..., 3:6] - target[..., 3:6]).norm(dim=-1) * scales["velocity"]
    rate = (prediction[..., 12:15] - target[..., 12:15]).norm(dim=-1) * scales["angular_velocity"]
    axis = (rotation[..., 2] - reference[..., 2]).norm(dim=-1)
    return torch.stack((velocity, rate, axis), -1)


@torch.no_grad()
def evaluate(model, data, leads=(1, 8, 15, 32, 64, 100)):
    """Mean errors over every eligible origin. Windows from a flight overlap."""
    origins = torch.arange(len(data.current), device=data.current.device)
    results = {}
    for lead, prediction, target in data.rollouts(model, origins, leads):
        errors = motion_errors(prediction, target, model.spec)
        degrees = torch.rad2deg(2 * torch.asin((errors[..., 2] / 2).clamp(max=1.)))
        position = (prediction[..., :3] - target[..., :3]) * model.spec["scales"]["position"]
        results[lead] = {
            "count": len(errors),
            "velocity_mps": errors[..., 0].double().mean().item(),
            "rate_rad_s": errors[..., 1].double().mean().item(),
            "axis_deg": degrees.double().mean().item(),
            "position_m": position.norm(dim=-1).double().mean().item(),
            "xy_m": position[..., :2].norm(dim=-1).double().mean().item(),
            "early_ground": (prediction[..., 16] > 0).double().mean().item(),
        }
    return results


@torch.no_grad()
def reference_scales(base, training, leads=(1, 8, 16, 32)):
    """Normalize all candidates on a common initial fit to the fixed training set."""
    projected = ActuatorDynamics(base, "project")
    training.initialize(projected)
    origins = torch.arange(len(training.current), device=training.current.device)
    scales = {}
    for step, prediction, target in training.rollouts(projected, origins, leads):
        scales[step] = motion_errors(prediction, target, base.spec).mean(0).clamp_min(1.e-5)
    if set(scales) != set(leads):
        raise ValueError("training data have no windows at one or more requested horizons")
    return scales


def refine(model, data, scales, *, seed, updates=400, batch_size=128):
    """Refine the response while keeping the D dynamics and heads frozen."""
    if type(updates) is not int or updates <= 0 or type(batch_size) is not int or batch_size <= 0:
        raise ValueError("updates and batch_size must be positive integers")
    if not scales or 1 not in scales or any(
            type(h) is not int or h <= 0 or h > max(data.lengths) or v.shape != (3,)
            or not torch.isfinite(v).all() or (v <= 0).any() for h, v in scales.items()):
        raise ValueError("supply three positive finite scales at each valid horizon including 1")
    params = model.residual_parameters()
    if not all(p.requires_grad for p in params.values()):
        raise ValueError("the response parameters must be trainable")
    rates = {"weight": .0015, "vertical": .0008, "onset": .003, "direction": .001, "lag": .009}
    optimizer = torch.optim.Adam([{"params": [p], "lr": rates[k]} for k, p in params.items()])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)
    rng = np.random.default_rng(seed)
    log = []
    for itr in range(updates):
        indices = rng.integers(len(data.current), size=batch_size)
        origins = torch.as_tensor(indices, dtype=torch.long, device=data.current.device)
        terms = []
        for step, prediction, target in data.rollouts(model, origins, scales):
            errors = motion_errors(prediction, target, model.spec) / scales[step]
            terms.append((torch.sqrt(1 + errors.square()) - 1).mean())
        loss = torch.stack(terms).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        log.append({"update": itr + 1, "loss": loss.item(), "norm": norm.item()})
    return log

