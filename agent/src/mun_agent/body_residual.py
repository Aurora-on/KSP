"""Yaw-equivariant body-frame actuator residual world model and policy adaptation.

Wraps a pretrained simulator DeterministicModel with nine learnable body-frame
RCS residual parameters (constant offset, throttle-coupled torque bias, and
per-axis effectiveness gain):

    u_rcs_eff = clamp(u_rcs * exp(log_gain) + b0 + b_thr * throttle_01, -1, 1)

Because the residual acts strictly in the craft's body frame (matching body-fixed
RCS actuators), it preserves SO(2) yaw equivariance across all 360 deg without
overfitting world-frame heading on small fixed-save KSP datasets.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch
from torch import nn

from .adapt import initialize_models
from .deterministic_fit import EpisodeWindows
from .imagination import Critic, update_actor_critic
from .policy import Policy
from .train import _counts, _near, _sample_start_indices, _touchdown_history


@dataclass(frozen=True)
class BodyResidualFitConfig:
    updates: int = 400
    batch_size: int = 128
    horizon: int = 8
    lr: float = 3e-3
    min_airborne_steps: int = 16
    seed: int = 33

    def __post_init__(self) -> None:
        for name in ("updates", "batch_size", "horizon", "min_airborne_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite")


@dataclass(frozen=True)
class BodyResidualAdaptConfig:
    updates: int = 50
    batch_size: int = 128
    horizon: int = 64
    source_fraction: float = 0.5
    near_fraction: float = 0.75
    actor_lr: float = 5e-5
    critic_lr: float = 2e-4
    gamma: float = 0.997
    lam: float = 0.95
    critic_epochs: int = 2
    actor_terminal_value: bool = False
    horizontal_cost_multiplier: float = 5.0
    touchdown_distance_cost_per_m: float = 2.0
    seed: int = 33

    def __post_init__(self) -> None:
        for name in ("updates", "batch_size", "horizon", "critic_epochs"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= self.source_fraction < 1.0:
            raise ValueError("source_fraction must lie in [0, 1)")
        if not 0.0 <= self.near_fraction <= 1.0:
            raise ValueError("near_fraction must lie in [0, 1]")
        for name in ("actor_lr", "critic_lr"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.lam <= 1.0:
            raise ValueError("gamma and lam must lie in [0, 1]")
        if not math.isfinite(self.horizontal_cost_multiplier) or self.horizontal_cost_multiplier < 0:
            raise ValueError("horizontal_cost_multiplier must be nonnegative and finite")
        if not math.isfinite(self.touchdown_distance_cost_per_m) or self.touchdown_distance_cost_per_m < 0:
            raise ValueError("touchdown_distance_cost_per_m must be nonnegative and finite")


class BodyResidualWorldModel(nn.Module):
    """Frozen pretrained DeterministicModel plus 9 body-frame RCS residual parameters."""

    def __init__(self, base_wm: nn.Module):
        super().__init__()
        self.base_wm = base_wm
        self.spec = base_wm.spec
        for param in self.base_wm.parameters():
            param.requires_grad_(False)
        self.base_wm.eval()
        self.b0 = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.b_thr = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.log_gain = nn.Parameter(torch.zeros(3, dtype=torch.float32))

    def residual_parameters(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        return (self.b0, self.b_thr, self.log_gain)

    def map_action(self, action: torch.Tensor) -> torch.Tensor:
        """Apply learned body-frame RCS gain, constant bias, and throttle coupling."""
        thr01 = 0.5 * (action[..., :1] + 1.0)
        gain = torch.exp(self.log_gain)
        rcs_eff = (action[..., 1:4] * gain + self.b0 + self.b_thr * thr01).clamp(-1.0, 1.0)
        return torch.cat((action[..., :1], rcs_eff), dim=-1)

    def advance(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.base_wm.advance(state, self.map_action(action))

    def step(self, state: torch.Tensor, action: torch.Tensor):
        return self.base_wm.step(state, self.map_action(action))

    def airborne_dynamics_loss(
        self,
        initial: torch.Tensor,
        actions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Multi-step normalized MSE on airborne transitions only."""
        air_mask = mask & (targets[..., 16] == 0) & (initial[:, 16:17] == 0)
        n_valid = int(air_mask.sum().item())
        state = initial
        preds = []
        for t in range(actions.shape[1]):
            state = torch.where(air_mask[:, t, None], self.advance(state, actions[:, t]), state)
            preds.append(state)
        pred = torch.stack(preds, dim=1)
        err = (pred[..., :16] - targets[..., :16]) / self.base_wm.delta_std
        w = air_mask.unsqueeze(-1).float()
        loss = ((err ** 2) * w).sum() / w.sum().clamp_min(1.0)
        return loss, n_valid

    def hover_bias(self, throttle: float = 0.15) -> list[float]:
        with torch.no_grad():
            return [float(x) for x in (self.b0 + float(throttle) * self.b_thr).detach().cpu().numpy()]

    def parameters_dict(self) -> dict:
        with torch.no_grad():
            return {
                "b0": [float(x) for x in self.b0.detach().cpu().numpy()],
                "b_thr": [float(x) for x in self.b_thr.detach().cpu().numpy()],
                "gain": [float(x) for x in torch.exp(self.log_gain).detach().cpu().numpy()],
                "bias_at_thr_0p15": self.hover_bias(0.15),
            }

    def load_parameters_dict(self, values: dict) -> None:
        with torch.no_grad():
            self.b0.copy_(torch.tensor(values["b0"], dtype=torch.float32, device=self.b0.device))
            self.b_thr.copy_(torch.tensor(values["b_thr"], dtype=torch.float32, device=self.b_thr.device))
            gain = torch.tensor(values["gain"], dtype=torch.float32, device=self.log_gain.device)
            if torch.any(gain <= 0):
                raise ValueError("gain entries must be strictly positive")
            self.log_gain.copy_(torch.log(gain))


def fit_body_residual(
    base_wm: nn.Module,
    target_windows: EpisodeWindows,
    config: BodyResidualFitConfig | None = None,
) -> tuple[BodyResidualWorldModel, dict]:
    """Fit the 9 body-frame residual parameters via multi-step airborne backpropagation."""
    cfg = config or BodyResidualFitConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    wm_res = BodyResidualWorldModel(base_wm)
    optimizer = torch.optim.Adam(wm_res.residual_parameters(), lr=cfg.lr)

    initial_loss: float | None = None
    final_loss: float | None = None
    steps_applied = 0
    t0 = time.perf_counter()

    for _ in range(cfg.updates):
        initial, actions, targets, _, _, mask = target_windows.sample(rng, cfg.batch_size, cfg.horizon)
        loss, n_valid = wm_res.airborne_dynamics_loss(initial, actions, targets, mask)
        if n_valid < cfg.min_airborne_steps:
            continue
        loss_val = float(loss.item())
        if initial_loss is None:
            initial_loss = loss_val
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm_res.residual_parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        final_loss = loss_val
        steps_applied += 1

    wm_res.eval()
    metrics = {
        "config": asdict(cfg),
        "steps_applied": steps_applied,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "wall_seconds": time.perf_counter() - t0,
        "parameters": wm_res.parameters_dict(),
    }
    return wm_res, metrics


def adapt_policy_body_residual(
    saved_checkpoint: dict,
    wm_res: BodyResidualWorldModel,
    source_windows: EpisodeWindows | None,
    source_meta: dict | None,
    target_windows: EpisodeWindows,
    target_meta: dict,
    config: BodyResidualAdaptConfig | None = None,
    *,
    checkpoint_steps: tuple[int, ...] = (),
) -> tuple[Policy, Critic, dict, dict[int, dict]]:
    """Adapt pretrained S3 actor and critic inside a fitted BodyResidualWorldModel."""
    cfg = config or BodyResidualAdaptConfig()
    if cfg.source_fraction > 0.0 and (source_windows is None or source_meta is None):
        raise ValueError("source_windows and source_meta are required when source_fraction > 0")

    spec = saved_checkpoint["interface_spec"]
    s3_cfg = saved_checkpoint["provenance"]["config"]
    policy_init, critic, _ = initialize_models(saved_checkpoint)
    actor = policy_init.actor
    wm_res.eval()

    target_near = _near(target_windows, spec, s3_cfg)
    target_td_before = _touchdown_history(target_windows, target_meta["episode_provenance"])
    source_near = _near(source_windows, spec, s3_cfg) if source_windows is not None else None
    source_td_before = (
        _touchdown_history(source_windows, source_meta["episode_provenance"])
        if source_windows is not None and source_meta is not None
        else None
    )

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)

    actor.train()
    critic.train()
    t0 = time.perf_counter()
    last_stats: dict[str, float] = {}
    snapshots: dict[int, dict] = {}
    requested = set(checkpoint_steps)

    for step in range(1, cfg.updates + 1):
        if cfg.source_fraction > 0.0 and source_windows is not None and source_near is not None and source_td_before is not None:
            n_src, n_tgt = _counts(cfg.batch_size, cfg.source_fraction)
            src_idx = _sample_start_indices(source_windows, source_near, rng, n_src, cfg.near_fraction)
            tgt_idx = _sample_start_indices(target_windows, target_near, rng, n_tgt, cfg.near_fraction)
            starts = torch.cat((source_windows.current[src_idx], target_windows.current[tgt_idx]), dim=0)
            td_before = torch.cat((source_td_before[src_idx], target_td_before[tgt_idx]), dim=0)
        else:
            tgt_idx = _sample_start_indices(target_windows, target_near, rng, cfg.batch_size, cfg.near_fraction)
            starts = target_windows.current[tgt_idx]
            td_before = target_td_before[tgt_idx]

        stats = update_actor_critic(
            wm_res,
            actor,
            critic,
            starts,
            opt_actor,
            opt_critic,
            horizon=cfg.horizon,
            gamma=cfg.gamma,
            lam=cfg.lam,
            critic_epochs=cfg.critic_epochs,
            actor_terminal_value=cfg.actor_terminal_value,
            imagination_horizontal_cost_multiplier=cfg.horizontal_cost_multiplier,
            imagination_touchdown_distance_cost_per_m=cfg.touchdown_distance_cost_per_m,
            touchdown_before_start=td_before,
        )
        last_stats = {k: float(v) for k, v in stats.items()}
        if step in requested:
            snapshots[step] = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    actor.eval()
    critic.eval()
    metrics = {
        "config": asdict(cfg),
        "imagined_transitions": cfg.updates * cfg.batch_size * cfg.horizon,
        "wall_seconds": time.perf_counter() - t0,
        "final_stats": last_stats,
    }
    return Policy(actor, spec), critic, metrics, snapshots
