"""Single-axis KSP perturbations. Restore scalar settings even on a failed setup."""
from contextlib import ExitStack
from dataclasses import dataclass
import math
from typing import Literal

from .contracts import ConfigurationError


@dataclass(frozen=True)
class OODSpec:
    axis: Literal["mass", "inertia", "thrust", "gravity"]
    scale: float
    save_name: str | None = None

    def __post_init__(self):
        if self.axis not in ("mass", "inertia", "thrust", "gravity"):
            raise ConfigurationError("expected one OOD axis: mass, inertia, thrust or gravity")
        if not math.isfinite(self.scale) or self.scale <= 0 or (self.axis == "thrust" and self.scale > 1):
            raise ConfigurationError("invalid perturbation scale")
        if self.axis in ("mass", "inertia") and not self.save_name:
            raise ConfigurationError("mass and inertia require a prebuilt variant save_name")


class KSPPerturbation:
    def __init__(self, conn_or_env, spec, *, base_save_name=None):
        self.target = conn_or_env
        self.spec = spec
        self.base_save_name = base_save_name
        self._restore = None

    def __enter__(self):
        if self._restore is not None:
            raise RuntimeError("perturbation is already active")
        conn = getattr(self.target, "connection", self.target)
        spec = self.spec
        with ExitStack() as restore:
            if spec.axis in ("mass", "inertia"):
                baseline = self.base_save_name
                if hasattr(self.target, "reset"):
                    baseline = baseline or getattr(self.target, "last_reset_save_name", None)
                    baseline = baseline or self.target.config.raw["scenario"].get("save_name")
                if not baseline or baseline == "TBD" or baseline == spec.save_name:
                    raise ConfigurationError("supply a distinct named base save for restoration")
                if hasattr(self.target, "reset"):
                    restore.callback(self.target.reset, save_name=baseline)
                    self.target.reset(save_name=spec.save_name)
                else:
                    restore.callback(conn.space_center.load, baseline)
                    conn.space_center.load(spec.save_name)
            elif spec.axis == "gravity":
                previous = conn.debug.gravity_multiplier
                restore.callback(setattr, conn.debug, "gravity_multiplier", previous)
                conn.debug.gravity_multiplier = previous * spec.scale
            else:
                engines = [e for e in conn.space_center.active_vessel.parts.engines if e.active]
                if not engines:
                    raise ConfigurationError("no active engines for thrust perturbation")
                for engine in engines:
                    previous = engine.thrust_limit
                    restore.callback(setattr, engine, "thrust_limit", previous)
                    engine.thrust_limit = previous * spec.scale
            self._restore = restore.pop_all()
        return self

    def __exit__(self, *exc):
        stack, self._restore = self._restore, None
        return stack.__exit__(*exc)
