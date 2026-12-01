"""Importable KSP environment adapter.

Diagnostics remain in ``scripts/``; this package is the library used by the
future task environment and training code.
"""

from .contracts import (
    OBSERVATION_VECTOR_FIELDS,
    Action,
    ConfigurationError,
    EnvConfig,
    EpisodeDoneError,
    InfrastructureError,
    KSPConnectionError,
    KSPEnvError,
    Observation,
    ResetError,
    ResetInfo,
    SnapshotError,
    SnapshotInfo,
    StepResult,
    TickError,
    VesselError,
    is_tbd,
    load_config,
    require_defined,
    require_number,
)
from .env import KSPEnv
from .gym_env import KSPGymEnv
from .initial_states import (
    InitialState,
    InitialStateCheck,
    InitialStateEnvelope,
    sample_bank,
    sample_initial_state,
)

__all__ = [
    "OBSERVATION_VECTOR_FIELDS",
    "Action",
    "ConfigurationError",
    "EnvConfig",
    "EpisodeDoneError",
    "InfrastructureError",
    "KSPConnectionError",
    "KSPEnv",
    "KSPEnvError",
    "KSPGymEnv",
    "InitialState",
    "InitialStateCheck",
    "InitialStateEnvelope",
    "Observation",
    "ResetError",
    "ResetInfo",
    "SnapshotError",
    "SnapshotInfo",
    "StepResult",
    "TickError",
    "VesselError",
    "is_tbd",
    "load_config",
    "require_defined",
    "require_number",
    "sample_bank",
    "sample_initial_state",
]
