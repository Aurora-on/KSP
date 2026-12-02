"""Keep historical agent tests on the explicit pilot simulator configuration."""

import pytest

from mun_agent import sim_config as sim_config_module
from mun_lander import SimConfig


@pytest.fixture(autouse=True)
def _legacy_pilot_sim_config(monkeypatch):
    # Production defaults to SimConfig.load_default() (Apollo-like); these
    # tests exercise the historical pilot checkpoints and replay fixtures.
    monkeypatch.setattr(sim_config_module, "_CONFIG", SimConfig())
