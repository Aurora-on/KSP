"""Neural body-frame dynamics for the Apollo D experiment.

The public state stays in task coordinates. The networks predict velocity and
angular-rate changes. Only the attitude update uses the exponential map. The
event and diagnostic reward heads keep their original world-frame inputs.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .deterministic import DeterministicModel
from .interface import validate_deterministic_spec
from .task_reward import advance_history


def body_to_world(columns: torch.Tensor) -> torch.Tensor:
    """Return an orthonormal matrix from its first two columns, concatenated."""
    x = F.normalize(columns[..., :3], dim=-1, eps=1e-6)
    z = F.normalize(torch.linalg.cross(x, columns[..., 3:]), dim=-1, eps=1e-6)
    return torch.stack((x, torch.linalg.cross(z, x), z), dim=-1)


def integrate_attitude(rotation: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Return the first two columns of R exp([angle]×) for a body-frame increment."""
    x, y, z = angle.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    norm_pi = torch.linalg.vector_norm(angle, dim=-1)[..., None, None] / math.pi
    # sinc evaluates both coefficients continuously at zero angular speed.
    linear = torch.sinc(norm_pi)
    quadratic = .5 * torch.sinc(.5 * norm_pi).square()
    first = rotation @ skew
    updated = rotation + linear * first + quadratic * (first @ skew)
    return updated[..., :, :2].transpose(-2, -1).flatten(-2)


def _body_inputs(state, rotation):
    # Keep the S1 input width. XY is carried in the state for displacement and
    # reward but is excluded from the predicted acceleration.
    velocity = (state[..., None, 3:6] @ rotation).squeeze(-2)
    down = -rotation[..., 2, :]
    return torch.cat((torch.zeros_like(state[..., :2]), state[..., 2:3], velocity,
                      down, torch.zeros_like(down), state[..., 12:]), dim=-1)


class BodyFrameModel(DeterministicModel):
    """D uses the same tensor layout as S1, with different transition semantics."""

    def __init__(self, spec, *, width=256, event_weight=40., contact_margin=True):
        super().__init__(spec, width=width, event_weight=event_weight,
                         kinematic=True, contact_margin=contact_margin)

    @classmethod
    def from_training_checkpoint(cls, record, expected_config=None):
        """Construct D only when the architecture tag and interface both agree."""
        arch = record.get("wm_arch", {})
        if (record.get("training_schema") != 1 or arch.get("arm") != "D"
                or arch.get("kinematic") is not True):
            raise ValueError("expected a D training checkpoint with kinematic integration")
        spec = record["interface_spec"]
        validate_deterministic_spec(spec, expected_config)
        model = cls(spec, width=arch["width"], event_weight=arch["event_weight"],
                    contact_margin=arch.get("contact_margin", False))
        model.load_state_dict(record["world_model"], strict=True)
        return model.eval()

    def advance(self, state, action):
        rotation = body_to_world(state[..., 6:12])
        inputs = torch.cat((_body_inputs(state, rotation), action, self.contact_features(state)), -1)
        delta = self.delta_std * self.dynamics(inputs)
        local = delta[..., :6].unflatten(-1, (2, 3))
        world = (local @ rotation.transpose(-1, -2)).flatten(-2)
        physical = state[..., :16] + torch.cat((world, delta[..., 6:]), -1)

        grounded = state[..., 16:17] > 0
        supported_vz = self.liftoff(self.lift_inputs(state, action)).clamp_min(0)
        vz = torch.where(grounded, supported_vz, physical[..., 5:6])
        velocity = torch.cat((physical[..., 3:5], vz), -1)
        scales = self.spec["scales"]
        dt = self.spec["control_dt"]
        factor = dt * scales["velocity"] / scales["position"]
        trapezoid = (state[..., 3:6] + velocity) * (0.5 * factor)
        position = state[..., :3] + trapezoid + 0.05 * world[..., :3]
        z = torch.where(grounded, supported_vz * (0.5 * factor), position[..., 2:3])

        mid = .5 * (state[..., 12:15] + physical[..., 12:15])
        attitude = integrate_attitude(rotation, mid * (dt * scales["angular_velocity"]))
        following = torch.cat((position[..., :2], z.clamp_min(0), velocity,
                               attitude, physical[..., 12:]), dim=-1)
        return advance_history(state, following, self.spec)

