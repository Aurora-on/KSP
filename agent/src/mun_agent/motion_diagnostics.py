"""Descriptive breakdown of S1 motion errors, with the original endpoint weighting."""
from collections import defaultdict

import numpy as np
import torch

from .deterministic_report import PhysicalTotals
from .interface import episode_features, ground_frames, physical_fields, to_internal_action
from .wm_report import _errors


def window_phases(obs, ground, h):
    """Use measured motion only to label windows, never to predict successors."""
    # Prefix sum counts ground frames strictly after the origin through the endpoint.
    counts = np.cumsum(ground)
    descending = obs[:-h, 5] < 0
    slowing = obs[h:, 5] > obs[:-h, 5]
    return np.select(
        [ground[:-h], counts[h:] > counts[:-h], ~descending, slowing],
        ["ground_origin", "contact", "non_descending_origin", "braking"],
        default="other_descent",
    )


class _Group(PhysicalTotals):
    def __init__(self):
        super().__init__()
        self.episodes = 0

    def update(self, errors, mask):
        self.add(errors, mask)
        self.episodes += 1
        for name in ("horizontal_m_s", "vertical_m_s", "signed_vz_m_s"):
            self.totals[name] += float(errors[name][mask].sum(dtype=np.float64))

    def describe(self, overall):
        total = overall.totals["velocity_error_m_s"]
        return {
            **self.summary(),
            "episodes": self.episodes,
            "endpoint_fraction": self.count / overall.count,
            "velocity_error_fraction": self.totals["velocity_error_m_s"] / total if total else None,
            **{key: self.totals[key] / self.count
               for key in ("horizontal_m_s", "vertical_m_s", "signed_vz_m_s")},
        }


def _add_windows(groups, episode, meta, features, spec, ground, h, prediction):
    actual = physical_fields(features[h:, :16], spec)
    estimate = physical_fields(prediction[:, :16], spec)
    errors = _errors(estimate, actual)
    delta = estimate["velocity"].astype(np.float64) - actual["velocity"]
    errors.update(horizontal_m_s=np.linalg.norm(delta[:, :2], axis=-1),
                  vertical_m_s=np.abs(delta[:, 2]), signed_vz_m_s=delta[:, 2])
    near = episode.obs[h:, 2] < 10.0
    altitude = np.where(near, "below_10m", "at_least_10m")
    phases = window_phases(episode.obs, ground, h)
    ctl = meta["controller"]
    full = np.ones(len(near), bool)
    groups["all"]["pooled"].update(errors, full)
    groups["controller"][ctl].update(errors, full)
    for band in np.unique(altitude):
        selected = altitude == band
        groups["altitude"][str(band)].update(errors, selected)
        groups["altitude_controller"][f"{band}/{ctl}"].update(errors, selected)
        for label in np.unique(phases[selected]):
            mask = selected & (phases == label)
            groups["altitude_phase"][f"{band}/{label}"].update(errors, mask)
            groups["altitude_phase_controller"][f"{band}/{label}/{ctl}"].update(errors, mask)


@torch.inference_mode()
def motion_diagnostics(model, replay, spec, provenance):
    """Evaluate every valid 15/32-step origin, including terminal windows, within one episode."""
    if not replay.episodes or len(provenance) != len(replay.episodes):
        raise ValueError("expected one controller record per episode")
    groups = {h: defaultdict(lambda: defaultdict(_Group)) for h in (15, 32)}
    ref = next(model.parameters(), None)
    if ref is None:
        ref = next(model.buffers(), torch.empty(0))
    was_training = model.training
    model.eval()
    try:
        for ep, meta in zip(replay.episodes, provenance, strict=True):
            ground = ground_frames(ep.obs, spec, ep.contact)
            features = episode_features(ep.obs, spec, contact=ep.contact)
            pred = torch.as_tensor(features[:-1], dtype=ref.dtype, device=ref.device)
            actions = torch.as_tensor(to_internal_action(ep.action), dtype=ref.dtype, device=ref.device)
            for h in range(1, min(len(ep), max(groups)) + 1):
                batch = actions[h - 1:]
                pred = model.advance(pred[:len(batch)], batch)
                if h in groups:
                    _add_windows(groups[h], ep, meta, features, spec, ground, h, pred.cpu().numpy())
    finally:
        model.train(was_training)
    return {
        str(h): {axis: {label: row.describe(table["all"]["pooled"])
                        for label, row in sorted(rows.items())}
                 for axis, rows in table.items()}
        for h, table in groups.items()
    }
