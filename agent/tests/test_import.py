from importlib.metadata import version

from mun_agent.sim_config import get_sim_config, set_sim_config


def test_agent_defaults_to_apollo_calibration():
    set_sim_config(None)
    config = get_sim_config()
    assert config.vehicle.fuel_capacity == 1700.0
    assert config.vehicle.max_thrust == 60000.0
    assert config.vehicle.main_isp == 345.0


def test_agent_installation():
    import gymnasium
    import mun_agent
    import torch
    from mun_lander import LanderEnv

    assert mun_agent.__package__ == "mun_agent"
    assert version("mun-agent")
    assert issubclass(LanderEnv, gymnasium.Env)
    assert torch.zeros(1, device="cpu").item() == 0
