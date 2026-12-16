"""Frozen causal actor for temporal checkpoints. No simulator or recording state."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .imagination import Actor, yaw_canonical_state


def response_features(previous, command, current):
    """Body-frame response over the preceding decision interval, in policy units."""
    x = F.normalize(previous[..., 6:9], dim=-1, eps=1e-6)
    z = F.normalize(torch.linalg.cross(x, previous[..., 9:12]), dim=-1, eps=1e-6)
    rotation = torch.stack((x, torch.linalg.cross(z, x), z), dim=-1)
    dv = current[..., 3:6] - previous[..., 3:6]
    body_dv = (dv.unsqueeze(-2) @ rotation).squeeze(-2)
    omega = previous[..., 12:15]
    return torch.cat((command, omega, rotation[..., 2, :], body_dv, current[..., 12:15] - omega), dim=-1)


class ResponseEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.cell = nn.GRUCell(16, hidden)
        self.register_buffer("mean", torch.zeros(16))
        self.register_buffer("scale", torch.ones(16))

    def forward(self, features, prior):
        return self.cell(torch.asinh((features - self.mean) / self.scale), prior)


class HistoryActor(nn.Module):
    """Memory belongs to the calling episode. No hidden state is shared by actors."""

    def __init__(self, width, hidden, mode, beta=None):
        super().__init__()
        self.mode = mode
        self.beta = beta
        self.network = Actor(width, vertical_only=False, yaw_invariant=True).network
        self.encoder = ResponseEncoder(hidden)
        self.from_memory = nn.Linear(hidden, width, bias=False)

    def decision(self, state, memory):
        zero = state.new_zeros((*state.shape[:-1], self.from_memory.in_features))
        if memory is None:
            hidden = zero
        else:
            previous, command, prior = memory
            features = response_features(previous, command, state)
            # A v2 estimate smooths independent single-step responses. Feeding
            # the EMA into the cell would implement a different recurrence.
            hidden = self.encoder(features, prior if self.mode == "history" else zero)
            if self.mode == "ema":
                hidden = self.beta * prior + (1.0 - self.beta) * hidden

        y = self.network[0](yaw_canonical_state(state)) + self.from_memory(hidden)
        for layer in list(self.network.children())[1:]:
            y = layer(y)
        command = y.tanh()
        return command, (state, command, hidden)


def load_history_actor(saved, device):
    """Reject unknown or ambiguous recurrence metadata before constructing the actor."""
    if set(saved) != {"temporal_version", "actor_spec", "actor", "interface_spec"}:
        raise ValueError("invalid temporal checkpoint fields")
    version = saved["temporal_version"]
    opts = saved["actor_spec"]
    if type(version) is not int or not isinstance(opts, dict):
        raise ValueError("invalid temporal specification")
    fields = {"width", "hidden", "mode"}
    if version == 1:
        if set(opts) != fields or opts["mode"] not in ("one", "history"):
            raise ValueError("expected a single-response or recurrent v1 checkpoint")
    elif version == 2:
        if (set(opts) != fields | {"encoder_mode", "beta"} or opts["mode"] != "ema"
                or opts["encoder_mode"] != "one" or opts["beta"] != 0.7):
            raise ValueError("expected a single-response EMA v2 checkpoint with beta=0.7")
    else:
        raise ValueError("unsupported temporal checkpoint version")

    weights = saved["actor"]
    if not isinstance(weights, dict):
        raise ValueError("invalid temporal weights")
    for key, name in (("width", "network.0.weight"), ("hidden", "from_memory.weight")):
        if type(opts[key]) is not int or opts[key] <= 0:
            raise ValueError(f"invalid temporal {key}")
        tensor = weights.get(name)
        shape = (opts["width"], 18 if key == "width" else opts["hidden"])
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape:
            raise ValueError(f"inconsistent temporal {key}")
    actor = HistoryActor(opts["width"], opts["hidden"], opts["mode"], opts.get("beta"))
    actor.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(t).all() for t in actor.state_dict().values()) or (actor.encoder.scale <= 0).any():
        raise ValueError("invalid temporal weights or normalization")
    return actor.to(device).eval().requires_grad_(False)
