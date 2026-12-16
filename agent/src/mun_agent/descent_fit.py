"""Policy optimization through frozen learned descent dynamics.

This is a training objective. It supervises pre-contact motion and cannot
determine whether a real landing survived the required settling period.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .actuator_dynamics import initial_history, shift_history
from .body_dynamics import body_to_world
from .interface import preprocess
from .task_reward import process_reward, rule_outcome


@dataclass(frozen=True)
class DescentLoss:
    max_steps: int = 480
    truncate_every: int = 0
    quadratic_distance: bool = False
    process_weight: float = .5
    anchor_weight: float = 25.

    def __post_init__(self):
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if type(self.truncate_every) is not int or self.truncate_every < 0:
            raise ValueError("truncate_every must be a nonnegative integer")
        if not all(math.isfinite(v) and v >= 0 for v in (self.process_weight, self.anchor_weight)):
            raise ValueError("training weights must be finite and nonnegative")


def reset_batch(entries, spec, device="cpu"):
    """Convert a simulator manifest's fresh airborne resets to model coordinates."""
    obs = []
    for item in entries:
        state = item["initial_state"]
        obs.append([*state["position"], *state["velocity"], *state["quaternion"],
                    *state["angular_velocity"], state["fuel"]])
    if not obs:
        raise ValueError("expected at least one start")
    raw = np.asarray(obs, dtype=np.float64)
    if not np.isfinite(raw).all() or (raw[:, 2] < spec["ground_epsilon_m"]).any():
        raise ValueError("expected finite, airborne initial states")
    x = torch.zeros((len(obs), 18), device=device)
    x[:, :16] = torch.as_tensor(preprocess(raw, spec), device=device)
    return x, initial_history(x)


def _tilt_deg(state):
    axis = body_to_world(state[..., 6:12])[..., 2]
    return torch.atan2(axis[..., :2].norm(dim=-1), axis[..., 2]) * (180. / math.pi)


def descent_loss(model, state, history, actor, reference, config=DescentLoss()):
    """Roll out to the first predicted contact without a terminal success bonus.

    The integer contact time is not differentiated. Terminal penalties remain
    connected to their own segment when later segments truncate active rows.
    The initial reference is evaluated at the same imagined states, with no
    reference gradient. It is never called during deployment.
    """
    if (state.ndim != 2 or state.shape[1] != 18 or not len(state)
            or history.shape != (len(state), 2, 4) or (state[:, 16] != 0).any()):
        raise ValueError("supply a nonempty airborne batch with two past commands per state")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("freeze the complete dynamics model before training the actor")
    if reference is actor or any(p.requires_grad for p in reference.parameters()):
        raise ValueError("a separate frozen reference actor is required")

    spec = model.spec
    scales = spec["scales"]
    approach = terminal = state
    alive = torch.ones(len(state), dtype=torch.bool, device=state.device)
    elapsed = state.new_zeros(len(state))
    run_cost = state.new_zeros(len(state))
    tether = state.new_zeros(len(state))
    arrived = torch.zeros_like(alive)
    for t in range(config.max_steps):
        if config.truncate_every and t and t % config.truncate_every == 0:
            state = state.detach()
            history = history.detach()
        action = actor(state)
        with torch.no_grad():
            initial_action = reference(state)
        following = model.advance(state, action, history)
        history = shift_history(action, history)
        run_cost = run_cost - alive * process_reward(state, action, following, spec)
        tether = tether + alive * (action - initial_action).square().mean(-1)
        elapsed = elapsed + alive
        with torch.no_grad():
            abort = rule_outcome(following, spec) != 0
            contact = (following[:, 16] > 0) & ~abort
            end = alive & (contact | abort)
            arrived = arrived | (alive & contact)
        terminal = torch.where(end[:, None], following, terminal)
        approach = torch.where(alive[:, None], state, approach)
        state = torch.where(alive[:, None], following, state)
        alive = alive & ~end
        if not alive.any():
            break
    terminal = torch.where(alive[:, None], state, terminal)

    # A supported state may have a reset velocity. Measure approach risk on the
    # last airborne frame, while measuring XY at the predicted contact position.
    limits = spec["source_config"]["landing"]
    distance = terminal[:, :2].norm(dim=-1) * scales["position"]
    position_cost = (.25 * distance.square() if config.quadratic_distance
                     else (distance.square() + .25).sqrt() - .5)
    speed = approach[:, 3:6].norm(dim=-1) * scales["velocity"]
    spin = approach[:, 12:15].norm(dim=-1) * scales["angular_velocity"]
    risk = torch.stack((speed / limits["max_touchdown_speed"], _tilt_deg(approach) / limits["max_tilt_deg"],
                        spin / limits["max_angular_speed"]), dim=-1)
    # Training margin only. Official landing criteria are evaluated unchanged.
    safety = (.5 * risk.square() + 10. * (risk - .7).relu().square()).sum(-1)
    incomplete = (~arrived) * (spec["source_config"]["reward"]["abort_cost"]
                               + terminal[:, 2].relu() * scales["position"])
    reg = tether / elapsed.clamp_min(1)
    total = position_cost + safety + config.process_weight * run_cost + config.anchor_weight * reg + incomplete
    with torch.no_grad():
        metrics = {
            "transitions": int(elapsed.sum()), "arrived": int(arrived.sum()),
            "approach_over_limit": int((risk > 1).any(-1).sum()),
            "distance_m": distance.mean().item(), "approach_speed_m_s": speed.mean().item(),
            "main_kg": ((1 - terminal[:, 15]) * scales["fuel"]).mean().item(),
            "process_cost": run_cost.mean().item(), "safety_cost": safety.mean().item(),
            "action_mse": reg.mean().item(), "worst_loss": total.max().item(),
        }
    return total.mean(), metrics

