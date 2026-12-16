"""Small CPU-only checks of research entry points and actor-only exports."""

from pathlib import Path
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mun_lander import SimConfig

from mun_agent.body_dynamics import BodyFrameModel
from mun_agent.imagination import Actor
from mun_agent.interface import deterministic_spec
from mun_agent.policy import load_policy, policy_checkpoint


def script(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def fixture(tmp_path, monkeypatch):
    torch.manual_seed(57)
    spec = deterministic_spec(SimConfig.load_default())
    base = BodyFrameModel(spec, width=16)
    base.delta_std.fill_(.01)
    weights = {"training_schema": 1, "world_model": base.state_dict(), "interface_spec": spec,
               "wm_arch": {"arm": "D", "kinematic": True, "contact_margin": True,
                           "width": 16, "event_weight": 40.}, "provenance": {"seed": 7}}
    torch.save(weights, tmp_path / "base.pt")
    actor = Actor(width=16, vertical_only=False, yaw_invariant=True)
    torch.save(policy_checkpoint(actor, spec), tmp_path / "actor.pt")
    fit = script("fit_apollo_actuator")
    for split in ("training", "development"):
        d = tmp_path / split
        d.mkdir()
        (d / "collection.json").write_text("{}")

    def data(path):
        n = 36
        obs = np.zeros((n + 1, 14), dtype=np.float32)
        obs[:, 2] = 55. - np.arange(n + 1) * .3
        obs[:, 5] = -3.
        obs[:, 6] = 1.
        obs[:, 13] = 640.
        u = np.full((n, 4), .13 if path.name == "training" else .09, dtype=np.float32)
        ep = SimpleNamespace(obs=obs, action=u, dt=np.full(n, .1), contact=np.zeros(n + 1, dtype=bool))
        return SimpleNamespace(episodes=[ep]), {
            "split": "test" if path.name == "development" else "validation", "replay_sha256": path.name,
        }

    monkeypatch.setattr(fit, "load_ksp_dataset", data)
    settings = SimpleNamespace(checkpoint=tmp_path / "base.pt", train=[tmp_path / "training"],
                               development=[tmp_path / "development"], updates=1, batch=5,
                               kind="context", output=tmp_path / "response")
    return fit, settings


def test_actuator_script_separation(fixture):
    fit, args = fixture
    training = args.train
    args.train = args.development
    with pytest.raises(ValueError, match="test collections"):
        fit.run(args)
    args.train = training
    args.development = training
    with pytest.raises(ValueError, match="repeated replay"):
        fit.run(args)
    assert not args.output.exists()


def test_fit_and_export_descent_policy(fixture, tmp_path):
    fit, args = fixture
    result = fit.run(args)
    assert result["training_lengths"] == (36,)
    assert result["development_refined"][32]["count"] == 5
    with pytest.raises(FileExistsError):
        fit.run(args)
    train = script("train_apollo_descent")
    initial = tmp_path / "actor.pt"
    response = args.output / "response.pt"
    options = SimpleNamespace(initial_policy=initial, member=[(args.checkpoint, response)],
                              output=tmp_path / "policy", updates=2, batch=3, reset_seed=192,
                              max_steps=4, lr=.00002, cut=2, alternate=True, quadratic=True,
                              process_weight=.5, anchor_weight=25., save_every=2)
    summary = train.run(options)
    assert [r["truncate_every"] for r in summary["trace"]] == [0, 2]
    assert all(r["transitions"] == 12 for r in summary["trace"])
    plan = json.loads((options.output / "plan.json").read_text())
    assert plan["members"][0]["response_sha256"] == result["response_sha256"]
    checkpoint = options.output / "u2.pt"
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert set(data) == {"actor", "interface_spec", "policy_schema_version", "actor_spec"}
    loaded = load_policy(checkpoint, expected_config=SimConfig.load_default())
    obs = np.asarray([2., -1., 80., 0., 0., -4., 1., 0., 0., 0., 0., 0., 0., 640.])
    assert np.isfinite(loaded(obs)).all()
    with pytest.raises(FileExistsError):
        train.run(options)
    with pytest.raises(ValueError, match="does not belong"):
        train.load_member(initial, response, SimConfig.load_default())

