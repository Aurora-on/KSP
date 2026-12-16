"""Safe continuous-contact descent loss and randomized imagination worlds.

This module upstreamed the Phase 1/2 repairs for causal memory policy training:
- Fix-A (`detach_contact_features`): stop gradients through `contact_features`
  during frozen-world imagination without changing forward transitions.
- Fix-B (`safe_descent_loss`): differentiable sub-step first-touch interpolation
  (`fraction_left`) plus a continuous near-ground trapezoidal braking envelope.
- `RandomizedWorld` (`M-Interp`): continuous actuator-residual interpolation
  (`alpha`) paired with four-axis physical domain randomization during
  imagination rollouts.

None of these helpers are called during live KSP deployment; deployed policies
receive raw observations and contact flags directly through `HistoryPolicy`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from mun_lander.physics import G0

from .actuator_dynamics import ActuatorDynamics, shift_history
from .body_dynamics import integrate_attitude
from .descent_fit import _tilt_deg
from .deterministic import DeterministicModel
from .history import HistoryActor
from .task_reward import advance_history, process_reward, rule_outcome

WORLD_VARIANT_KEYS = ("alpha", "gravity", "thrust", "mass", "inertia")
WORLD_VARIANT_LOW = (-0.2, 0.8, 0.85, 0.9, 0.6)
WORLD_VARIANT_HIGH = (1.3, 1.2, 1.15, 1.1, 1.8)


@dataclass(frozen=True)
class BrakingEnvelope:
    """Continuous near-ground descent speed limit used during imagination."""

    v_limit: float = 1.35
    decel: float = 0.60
    height: float = 10.0
    taper_m: float = 2.0
    weight: float = 3.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.v_limit, self.decel, self.height, self.taper_m, self.weight)):
            raise ValueError("braking envelope parameters must be finite")
        if self.v_limit < 0 or self.decel < 0 or self.height <= 0 or self.taper_m <= 0 or self.weight < 0:
            raise ValueError("invalid braking envelope parameter values")


@dataclass(frozen=True)
class ApproachLoss:
    """Configuration for `safe_descent_loss`."""

    fractional: bool = True
    lateral: float = 0.0
    tail_weight: float = 0.0
    tail_fraction: float = 0.2
    process: float = 0.5
    anchor: float = 25.0
    position: float = 0.25
    horizon: int = 480
    brake: BrakingEnvelope = BrakingEnvelope()

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if not (0 < self.tail_fraction <= 1) or not (0 <= self.tail_weight <= 1):
            raise ValueError("invalid tail weighting parameters")
        if any(not math.isfinite(v) or v < 0 for v in (self.process, self.anchor, self.lateral, self.position)):
            raise ValueError("loss weights must be finite and nonnegative")
        if not isinstance(self.brake, BrakingEnvelope):
            raise TypeError("brake must be a BrakingEnvelope")


class HistoryRollout(nn.Module):
    """Stateful batched adapter around `HistoryActor` for imagination rollouts."""

    def __init__(self, actor: HistoryActor):
        super().__init__()
        if not isinstance(actor, HistoryActor):
            raise TypeError("expected a HistoryActor")
        self.actor = actor
        self.memory = None

    def reset(self):
        self.memory = None

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        command, self.memory = self.actor.decision(state, self.memory)
        return command


def export_history_checkpoint(actor: HistoryActor, spec: dict) -> dict:
    """Export a `HistoryActor` using the strict schema checked by `load_history_actor`."""
    if not isinstance(actor, HistoryActor):
        raise TypeError("expected a HistoryActor")
    width = int(actor.network[0].out_features)
    hidden = int(actor.from_memory.in_features)
    if actor.mode in ("one", "history"):
        version = 1
        actor_spec = {"width": width, "hidden": hidden, "mode": actor.mode}
    elif actor.mode == "ema":
        if actor.beta != 0.7:
            raise ValueError("temporal v2 EMA checkpoints require beta=0.7")
        version = 2
        actor_spec = {
            "width": width,
            "hidden": hidden,
            "mode": "ema",
            "encoder_mode": "one",
            "beta": 0.7,
        }
    else:
        raise ValueError(f"unsupported history mode {actor.mode!r}")
    weights = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    return {
        "temporal_version": version,
        "actor_spec": actor_spec,
        "actor": weights,
        "interface_spec": spec,
    }


def detach_contact_features(model: nn.Module) -> nn.Module:
    """Return a shallow copy of a frozen world model with Fix-A contact detachment.

    Forward outputs are bit-for-bit identical; gradients through the learned
    dynamics no longer flow into `contact_features(state)` (proximity/clearance).
    """
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("freeze the world model before detaching contact features")

    def _wrap_base(base: DeterministicModel) -> DeterministicModel:
        if not isinstance(base, DeterministicModel):
            raise TypeError("expected a DeterministicModel or ActuatorDynamics")
        cloned = copy.copy(base)
        cloned._modules = base._modules.copy()
        original = DeterministicModel.contact_features

        def _detached_contact(state):
            return original(cloned, state.detach())

        cloned.contact_features = _detached_contact
        return cloned

    if isinstance(model, ActuatorDynamics):
        cloned = copy.copy(model)
        cloned._modules = model._modules.copy()
        cloned.base = _wrap_base(model.base)
        return cloned
    return _wrap_base(model)


def fraction_left(last_airborne: torch.Tensor, spec: dict) -> torch.Tensor:
    """Bounded ratio of predicted time to the contact plane over one control step.

    Retains the `z` and `vz` autograd graph so terminal interpolation is smooth.
    An anomalous rising or stationary final airborne state yields a full step (`1.0`).
    """
    down = -last_airborne[..., 5] * spec["scales"]["velocity"] * spec["control_dt"]
    clearance = last_airborne[..., 2] * spec["scales"]["position"] - spec["ground_epsilon_m"]
    eps = spec["ground_epsilon_m"]
    denom = torch.where(down > eps, down, torch.ones_like(down))
    return torch.where(down > eps, (clearance / denom).clamp(0.0, 1.0), torch.ones_like(down))


def average_tail(values: torch.Tensor, weight: float, fraction: float) -> torch.Tensor:
    """Mixture of mean and empirical upper-tail cost, including a fractional last item."""
    if not weight:
        return values.mean()
    k = len(values) * fraction
    full = int(k)
    ordered = torch.sort(values, descending=True).values
    worst = ordered[:full].sum()
    if full < len(values):
        worst = worst + (k - full) * ordered[full]
    return (1.0 - weight) * values.mean() + weight * worst / k


def touchdown_penalty(state: torch.Tensor, spec: dict):
    """Soft risk penalty on speed, tilt, and angular rate against landing limits."""
    limits = spec["source_config"]["landing"]
    scales = spec["scales"]
    speed = state[:, 3:6].norm(dim=-1) * scales["velocity"]
    omega = state[:, 12:15].norm(dim=-1) * scales["angular_velocity"]
    risk = torch.stack(
        (
            speed / limits["max_touchdown_speed"],
            _tilt_deg(state) / limits["max_tilt_deg"],
            omega / limits["max_angular_speed"],
        ),
        dim=-1,
    )
    cost = (0.5 * risk.square() + 10.0 * (risk - 0.7).relu().square()).sum(-1)
    return cost, risk, speed


def braking_envelope_rate(kinematics: torch.Tensor, spec: dict, brake: BrakingEnvelope) -> torch.Tensor:
    """Instantaneous squared violation above the near-ground descent speed envelope."""
    scales = spec["scales"]
    z = (kinematics[..., 2] * scales["position"]).clamp_min(0.0)
    limit = torch.sqrt(brake.v_limit**2 + 2.0 * brake.decel * z)
    taper = ((brake.height - z) / brake.taper_m).clamp(0.0, 1.0)
    speed = kinematics[..., 3:6].norm(dim=-1) * scales["velocity"]
    return (speed - limit).relu().square() * taper.square() * (3.0 - 2.0 * taper)


def safe_descent_loss(
    model,
    state: torch.Tensor,
    history: torch.Tensor,
    actor: nn.Module,
    reference: nn.Module,
    config: ApproachLoss = ApproachLoss(),
    *,
    diagnostic: bool = False,
):
    """Differentiable full-descent objective with Fix-B continuous touchdown and braking.

    Supports both memoryless `Actor` modules and causal `HistoryRollout` wrappers.
    """
    if (
        state.ndim != 2
        or state.shape[1] != 18
        or not len(state)
        or history.shape != (len(state), 2, 4)
        or (state[:, 16] != 0).any()
    ):
        raise ValueError("supply a nonempty airborne batch with two past commands per state")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("freeze the complete dynamics model before training the actor")
    if reference is actor or any(p.requires_grad for p in reference.parameters()):
        raise ValueError("a separate frozen reference actor is required")

    spec = model.spec
    scales = spec["scales"]
    if hasattr(actor, "reset"):
        actor.reset()
    if hasattr(reference, "reset"):
        reference.reset()

    try:
        x = state
        h = history
        approach = terminal = x
        live = torch.ones(len(x), dtype=torch.bool, device=x.device)
        arrived = torch.zeros_like(live)
        elapsed = tether = running = final_cost = x.new_zeros(len(x))
        path = []

        for _ in range(config.horizon):
            path.append(x[:, :6])
            u = actor(x)
            with torch.no_grad():
                prior = reference(x)
            y = model.advance(x, u, h)
            h = shift_history(u, h)
            step_cost = -process_reward(x, u, y, spec)
            running = running + live * step_cost
            tether = tether + live * (u - prior).square().mean(-1)
            elapsed = elapsed + live
            with torch.no_grad():
                abort = rule_outcome(y, spec) != 0
                contact = live & (y[:, 16] > 0) & ~abort
                end = contact | (live & abort)
                arrived = arrived | contact
            final_cost = torch.where(end, step_cost, final_cost)
            terminal = torch.where(end[:, None], y, terminal)
            approach = torch.where(live[:, None], x, approach)
            x = torch.where(live[:, None], y, x)
            live = live & ~end
            if not live.any():
                break
        terminal = torch.where(live[:, None], x, terminal)
    finally:
        if hasattr(actor, "reset"):
            actor.reset()
        if hasattr(reference, "reset"):
            reference.reset()

    alpha = torch.where(arrived, fraction_left(approach, spec), torch.ones_like(elapsed))
    if config.fractional:
        touch = torch.lerp(approach, terminal, alpha[:, None])
        xy = touch[:, :2]
        running = running - final_cost * (1.0 - alpha)
    else:
        touch = approach
        xy = terminal[:, :2]

    limits = spec["source_config"]["landing"]
    distance = xy.norm(dim=-1) * scales["position"]
    lateral = approach[:, 3:5].norm(dim=-1) * scales["velocity"]
    impact, risk, speed = touchdown_penalty(touch, spec)

    stacked = torch.stack(path)
    costs = braking_envelope_rate(stacked, spec, config.brake)
    full = torch.arange(1, len(path), device=x.device)[:, None] < elapsed
    integral = ((costs[1:] + costs[:-1]) * full).sum(0) + alpha * (
        braking_envelope_rate(approach[:, :6], spec, config.brake)
        + braking_envelope_rate(touch[:, :6], spec, config.brake)
    )
    braking = integral * (0.5 * spec["control_dt"] * config.brake.weight)
    safety = impact + braking

    incomplete = (~arrived) * (
        spec["source_config"]["reward"]["abort_cost"] + terminal[:, 2].relu() * scales["position"]
    )
    reg = tether / elapsed.clamp_min(1)
    per_row = (
        config.position * distance.square()
        + safety
        + config.process * running
        + config.anchor * reg
        + incomplete
        + config.lateral * (lateral / limits["max_touchdown_speed"]).square()
    )
    loss = average_tail(per_row, config.tail_weight, config.tail_fraction)
    with torch.no_grad():
        stats = {
            "transitions": int(elapsed.sum()),
            "arrived": int(arrived.sum()),
            "approach_over_limit": int((risk > 1).any(-1).sum()),
            "distance_m": distance.mean().item(),
            "touch_m_s": speed.mean().item(),
            "lateral_speed": lateral.mean().item(),
            "mean_fraction": alpha.mean().item(),
            "main_kg": ((1 - terminal[:, 15]) * scales["fuel"]).mean().item(),
            "safety_cost": safety.mean().item(),
            "impact": impact.mean().item(),
            "brake": braking.mean().item(),
            "process_cost": running.mean().item(),
            "action_mse": reg.mean().item(),
            "worst_loss": per_row.max().item(),
        }
    if diagnostic:
        diag = {
            "distance": distance,
            "terminal": terminal,
            "approach": approach,
            "touch": touch,
            "fraction": alpha,
            "time": elapsed,
            "risk": risk,
            "speed": speed,
            "safety": safety,
            "braking": braking,
            "loss": per_row,
        }
        return loss, stats, diag
    return loss, stats


def sample_world_variants(
    seed: int,
    *,
    updates: int = 240,
    branches: int = 2,
    batch_size: int = 32,
    low=WORLD_VARIANT_LOW,
    high=WORLD_VARIANT_HIGH,
) -> np.ndarray:
    """Draw reproducible `(updates, branches, batch_size, 5)` `M-Interp` world parameters.

    `alpha` is always uniform over `[low[0], high[0]]`. Independently with probability
    0.5, a single physical axis (`gravity`, `thrust`, `mass`, or `inertia`) is perturbed
    while the other three remain 1.0; otherwise all four axes are perturbed jointly.
    """
    if any(type(v) is not int or v <= 0 for v in (updates, branches, batch_size)):
        raise ValueError("updates, branches, and batch_size must be positive integers")
    rng = np.random.default_rng(26121520 + int(seed))
    shape = (updates, branches, batch_size)
    settings = rng.uniform(low, high, size=(*shape, 5)).astype(np.float32)
    single = rng.random(shape) < 0.5
    axis = rng.integers(1, 5, size=shape)
    for i in range(1, 5):
        settings[..., i] = np.where(single & (axis != i), 1.0, settings[..., i])
    return settings


class RandomizedWorld(nn.Module):
    """Per-trajectory continuous residual interpolation and four-axis physical variants.

    Parameters per row are `[alpha, gravity, thrust, mass, inertia]`.
    `alpha=0` with unit physical scales recovers the base model; `alpha=1` with
    unit physical scales recovers the nominal adapted `ActuatorDynamics`.
    """

    def __init__(self, model: ActuatorDynamics, params: torch.Tensor):
        super().__init__()
        if not isinstance(model, ActuatorDynamics):
            raise TypeError("expected a frozen ActuatorDynamics model")
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("freeze the ActuatorDynamics model before wrapping")
        if params.ndim != 2 or params.shape[1] != 5 or params.requires_grad:
            raise ValueError("params must be a non-differentiable [batch, 5] tensor")
        if not torch.isfinite(params).all() or (params[:, 1:] <= 0.0).any():
            raise ValueError("params must be finite with positive physical multipliers")

        self.model = model
        self.spec = model.spec
        self.alpha, g, self.thrust, mass, inertia_scale = params.split(1, dim=-1)
        self.lag = self.alpha.clamp(0.0, 1.0)
        dt = self.spec["control_dt"]
        vehicle = self.spec["source_config"]["vehicle"]
        self.dry = vehicle["dry_mass"]
        self.ballast = (mass - 1.0) * (self.dry + vehicle["fuel_capacity"])
        self.dg = params.new_tensor([0.0, 0.0, -vehicle["gravity"]]) * (g - 1.0)
        self.inertia = params.new_tensor(vehicle["inertia"])
        self.inv_change = 1.0 / inertia_scale - 1.0
        self.max_thrust = vehicle["max_thrust"]
        self.extra_flow = (self.thrust - 1.0) * (
            dt / (vehicle["main_isp"] * G0 * self.spec["scales"]["fuel"])
        )
        self.eval()

    def advance(self, state: torch.Tensor, action: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        if len(state) != len(self.alpha):
            raise ValueError("batch size must match randomized world parameters")
        model = self.model
        scales = self.spec["scales"]
        dt = self.spec["control_dt"]
        rotation, filtered, features = model._features(state, action, history)
        # Convex FIR interpolation stays causal even when alpha extrapolates beyond [0, 1].
        command = torch.lerp(action, filtered, self.lag)
        prop = model.base.advance(state, command)
        local = self.alpha * (features @ model.weight)
        air = (state[..., 16:17] <= 0).to(features.dtype)

        rate = prop[..., 12:15] + air * local[..., :3] * (dt / scales["angular_velocity"])
        omega = state[..., 12:15] * scales["angular_velocity"]
        gyro = torch.linalg.cross(self.inertia * omega, omega) / self.inertia
        driven = rate - state[..., 12:15] - gyro * (dt / scales["angular_velocity"])
        rate = rate + air * self.inv_change * driven
        mid = (state[..., 12:15] + rate) * (0.5 * dt * scales["angular_velocity"])
        attitude = integrate_attitude(rotation, mid)

        m0 = self.dry + state[..., 15:16].clamp_min(0.0) * scales["fuel"]
        ratio = m0 / (m0 + self.ballast)
        thrust = (command[..., :1] + 1.0) * (0.5 * self.max_thrust)
        extra = self.dg + rotation[..., 2] * ((thrust / m0) * (self.thrust * ratio - 1.0))
        vertical = rotation[..., 2, :] * (self.alpha * model.vertical)
        residual = (rotation @ (local[..., 3:] * ratio + vertical).unsqueeze(-1)).squeeze(-1)
        free = (prop[..., 2:3] > 0).to(features.dtype)
        dv = residual * dt * air * free + extra * dt * air
        vel = prop[..., 3:6] + dv / scales["velocity"]
        pos = prop[..., :3] + (dv * free) * (0.5 * dt / scales["position"])
        pos = torch.cat((pos[..., :2], pos[..., 2:3].clamp_min(0.0)), dim=-1)
        fuel = prop[..., 15:16] - air * thrust * self.extra_flow
        physical = torch.cat((pos, vel, attitude, rate, fuel), dim=-1)
        return advance_history(state, physical, self.spec)
