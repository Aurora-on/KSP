"""Select the simulator configuration used by agent training and evaluation.

Production paths use the Apollo-like calibration from
``simulator/configs/apollo.json``.  Tests and historical replay diagnostics may
inject the old pilot configuration explicitly through :func:`set_sim_config`.
"""

from __future__ import annotations

from mun_lander import SimConfig


_CONFIG: SimConfig | None = None


def get_sim_config(config: SimConfig | None = None) -> SimConfig:
    """Return the active simulator configuration, defaulting to Apollo-like."""
    if config is not None:
        return config
    return _CONFIG if _CONFIG is not None else SimConfig.load_default()


def set_sim_config(config: SimConfig | None) -> None:
    """Set or clear the process-local simulator configuration override."""
    global _CONFIG
    if config is not None and not isinstance(config, SimConfig):
        raise TypeError("config must be a SimConfig or None")
    _CONFIG = config
