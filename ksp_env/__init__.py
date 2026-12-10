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
from .initial_states import (
    InitialState,
    InitialStateCheck,
    InitialStateEnvelope,
    sample_bank,
    sample_initial_state,
)

def __getattr__(name):
    # Keep the base adapter importable in the minimal diagnostic environment.
    if name == "KSPGymEnv":
        from .gym_env import KSPGymEnv

        return KSPGymEnv
    if name in ("BatchedKSPEnv", "KRPCBatcher", "KRPCPipeline"):
        from . import batched

        return getattr(batched, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "OBSERVATION_VECTOR_FIELDS",
    "Action",
    "BatchedKSPEnv",
    "ConfigurationError",
    "EnvConfig",
    "EpisodeDoneError",
    "InfrastructureError",
    "KRPCBatcher",
    "KRPCPipeline",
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
