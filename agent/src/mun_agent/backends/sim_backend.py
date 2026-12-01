"""Adapter for the unchanged standalone simulator dynamics and task outcomes."""
from mun_lander import SimConfig
from mun_lander.env import LanderEnv
from mun_lander.evaluation import in_target

from ..sim_config import get_sim_config
from .base import StartSpec


class SimulatorBackend:
    name = "simulator"
    source = "simulator"

    def __init__(self, config: SimConfig | None = None):
        self.config = get_sim_config(config)
        self.env = LanderEnv(self.config)

    def reset(self, start: StartSpec | None = None):
        initial = start.initial_state if start is not None else None
        return self.env.reset(seed=start.reset_seed if start is not None else None,
                              options={"initial_state": initial})

    def step(self, action_4d):
        obs, reward, term, trunc, info = self.env.step(action_4d)
        if term or trunc:
            info["in_target"] = in_target(info, self.config.landing.target_radius)
        # A fatal impact is also a contact observation. The simulator's internal
        # support flag is only set for a craft that can enter ground dynamics.
        if info["status"] == "crash" and info.get("touchdown") is not None:
            info["contact"] = True
        return obs, reward, term, trunc, info

    def close(self):
        self.env.close()
