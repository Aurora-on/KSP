"""The decomposition must match S1 scoring, including terminal and contact windows."""
import json

import numpy as np
import pytest
import torch
from mun_lander import SimConfig

from mun_agent.deterministic import DeterministicModel
from mun_agent.deterministic_report import deterministic_report
from mun_agent.interface import deterministic_spec
from mun_agent.motion_diagnostics import motion_diagnostics, window_phases
from mun_agent.replay import Episode, Replay


def episode(n):
    obs = np.zeros((n + 1, 14), np.float32)
    obs[:, 2] = np.maximum(30 - np.arange(n + 1), 0.)
    obs[:, 5] = -np.linspace(2., 0., n + 1)
    obs[:, 6] = 1.
    obs[:, 13] = 100.
    actions = np.zeros((n, 4), np.float32)
    actions[:, 0] = np.linspace(.1, .9, n)
    return Episode(obs, actions, np.zeros(n), np.arange(n) == n - 1, np.zeros(n, bool))


def test_phase_uses_origin_endpoint_and_intermediate_contacts():
    obs = np.zeros((8, 14))
    obs[:, 5] = [-1, -3, -2, 0, 0, -2, -1, -3]
    ground = np.array([False, False, False, False, False, True, False, False])
    assert list(window_phases(obs, ground, 2)) == [
        "other_descent", "braking", "braking", "contact", "contact", "ground_origin"]
    assert window_phases(obs, np.zeros(8, bool), 2)[3] == "non_descending_origin"


def test_each_partition_reproduces_original_report_and_counts():
    torch.manual_seed(20)
    spec = deterministic_spec(SimConfig())
    model = DeterministicModel(spec, width=8)
    data = Replay([episode(15), episode(39)])
    provenance = [dict(controller=name, status="crash") for name in ("random", "scripted")]
    diag = motion_diagnostics(model, data, spec, provenance)
    assert model.training
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag
    report = deterministic_report(model, data, spec, train_mean=np.zeros(16, np.float32),
                                  provenance=provenance)
    for h, n in [("15", 26), ("32", 8)]:
        total = diag[h]["all"]["pooled"]
        assert total["count"] == n
        for axis in diag[h].values():
            assert sum(v["count"] for v in axis.values()) == n
            assert sum(v["velocity_error_fraction"] for v in axis.values()) == pytest.approx(1.)
        for key, val in report["horizons"][h]["all"]["deterministic"].items():
            assert total[key] == pytest.approx(val)
        assert diag[h]["altitude"]["below_10m"]["count"] == (
            report["horizons"][h]["near_ground"]["deterministic"]["count"])
    assert diag["15"]["altitude"]["at_least_10m"]["count"] == 7
    assert diag["15"]["controller"]["random"]["count"] == 1
    assert diag["32"]["all"]["pooled"]["episodes"] == 1
    with pytest.raises(ValueError):
        motion_diagnostics(model, data, spec, [])

