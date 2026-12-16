"""Optional fixed-physics-step diagnostics for batched kRPC control sessions."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from .contracts import TickError


def sample_groups(count: int, lightweight: bool) -> list[list[str]]:
    """End each group on telemetry, with no outstanding NextTick on the wire.

    Airborne intervals keep the original compact requests. With near-ground
    telemetry the former pipeline had up to one tick already in flight while
    deciding whether contact ended the episode. Preserve that maximum lookahead
    and read both responses before starting another group.
    """
    if count < 1:
        raise ValueError("an interval must include a physics tick")
    if lightweight:
        return [["ut_only"] * (count - 1) + ["full_final"]]
    groups = [["full_chain", "full_final"] for _ in range(count // 2)]
    if count % 2:
        groups.append(["full_final"])
    return groups


@dataclass
class TickSync:
    """Check every timestamp, including lightweight and fallback observations.

    One object per episode. Keep all measurements in memory during flight so
    timing the transport does not add disk I/O to the control loop.
    """

    physics_dt_s: float
    batches: list[dict[str, Any]] = field(default_factory=list, init=False)
    _last_received: float | None = field(default=None, init=False)
    _step: int = field(default=0, init=False)

    def __post_init__(self):
        if isinstance(self.physics_dt_s, bool) or not math.isfinite(self.physics_dt_s) or self.physics_dt_s <= 0:
            raise ValueError("expected a positive finite physics timestep")

    def start_step(self, interval: float | None) -> int:
        count = 1 if interval is None else round(interval / self.physics_dt_s)
        if count < 1 or (interval is not None and not math.isclose(
                count * self.physics_dt_s, interval, rel_tol=0., abs_tol=1e-9)):
            raise TickError("control interval must be an integer number of physics ticks")
        self._step += 1
        return count

    def exchange(self, pipeline, start_ut: float, modes: list[str], *, write_action: bool):
        sent = time.monotonic()
        row = dict(step=self._step, start_ut_s=start_ut, modes=list(modes), writes_action=write_action,
                   client_gap_s=None if self._last_received is None else sent-self._last_received,
                   ticks=[])
        self.batches.append(row)
        try:
            return pipeline.execute_raw()
        finally:
            self._last_received = time.monotonic()
            row["exchange_s"] = self._last_received - sent

    def check(self, previous: float, current: float, kind: str) -> float:
        delta = current - previous
        boundary = kind == "boundary"
        target = 0. if boundary else self.physics_dt_s
        # Hold boundaries must match exactly. Allow only round-off when
        # subtracting two KSP double timestamps on a fixed physics clock.
        tolerance = 0. if boundary else max(1e-9, 8 * math.ulp(previous))
        valid = math.isfinite(delta) and abs(delta-target) <= tolerance and (boundary or delta > 0.)
        self.batches[-1]["ticks"].append(dict(kind=kind, ut_s=current if math.isfinite(current) else None,
                                             delta_s=delta if math.isfinite(delta) else None, ok=valid))
        if not valid:
            raise TickError(f"{kind} UT discontinuity: expected {target:g} s, observed {delta:.9g} s "
                            f"at {previous:.12g} s")
        return delta

