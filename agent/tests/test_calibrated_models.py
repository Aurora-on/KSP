"""A calibrated simulator and frame-aligned contact use the normal agent entry points."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from mun_lander import SimConfig
from mun_lander.evaluation import generate_initial_states

from mun_agent.adapt import CHECKPOINT_SHA, MANIFEST_SHA, PREFILL_SHA, verify_inputs
from mun_agent.backends import SimulatorBackend, StartSpec, evaluate_backend_policy
from mun_agent.behavior_clone import fit_clone
from mun_agent.collect import collect
from mun_agent.dataset import save_dataset
from mun_agent.deterministic import DeterministicModel, load_deterministic
from mun_agent.deterministic_fit import EpisodeWindows, fit_deterministic
from mun_agent.deterministic_report import deterministic_report
from mun_agent.imagination import Actor
from mun_agent.interface import config_from_spec, deterministic_spec, episode_features, validate_deterministic_spec
from mun_agent.nominal import prepare_manifest
from mun_agent.policy import Policy, load_policy, policy_checkpoint
from mun_agent.policy_rollouts import compare_returns
from mun_agent.replay import Episode, Replay


def test_calibrated_simulator_collect_fit_clone_reload_and_evaluate(tmp_path):
    pilot = SimConfig()
    config = replace(pilot, vehicle=replace(pilot.vehicle, dry_mass=3000., max_thrust=60000.,
                                            fuel_capacity=1700.), max_time=2.)
    for name, seed in (("dev", 11), ("train", 12)):
        replay, meta = collect(config=config, seed=seed, episodes=2, noise_levels=(0.,), random_fraction=0.)
        assert meta["manifest"]["fuel_capacity"] == 1700.
        save_dataset(tmp_path / name, replay, meta)
    settings = dict(model_type="deterministic", length=8, width=8, batch_size=4, updates=2,
                    checkpoint_every=2, cpu_threads=1, max_seconds=60, learning_rate=.001, event_weight=1.)
    # Fitting recovers the recorded configuration even without an explicit override.
    summary = fit_deterministic(tmp_path / "train", tmp_path / "dev", tmp_path / "fit", settings)
    assert summary["updates"] == 2
    path = tmp_path / "fit" / "best.pt"
    model, _ = load_deterministic(path)
    assert config_from_spec(model.spec) == config
    assert model.spec["scales"]["fuel"] == 1700.
    load_deterministic(path, expected_config=config)
    with pytest.raises(ValueError, match="mismatch"):
        load_deterministic(path, expected_config=pilot)
    pool = EpisodeWindows(replay, meta, model.spec, "cpu")
    actor = Actor(8, vertical_only=False)
    result = fit_clone(actor, pool, meta, {"bc_updates": 2, "bc_batch": 4, "bc_lr": .001},
                       np.random.default_rng(7), lambda: None, config=config)
    assert result["updates"] == result["selected_episodes"] == 2
    torch.save(policy_checkpoint(actor, model.spec), tmp_path / "actor.pt")
    policy = load_policy(tmp_path / "actor.pt")
    np.testing.assert_array_equal(policy(replay.episodes[0].obs[0]), Policy(actor, model.spec)(replay.episodes[0].obs[0]))
    manifest = prepare_manifest(tmp_path / "validation.json", "validation", config=config, episodes=2)
    starts = [StartSpec(s["id"], initial_state=s["initial_state"], reset_seed=s["seed"])
              for s in manifest["starts"]]
    backend = SimulatorBackend(config)
    try:
        evaluation = evaluate_backend_policy(backend, starts, policy)
    finally:
        backend.close()
    assert evaluation["n_episodes"] == 2
    assert evaluation["status_counts"] == {"timeout": 2}
    assert evaluation["infrastructure_error_count"] == 0


def test_explicit_contact_roundtrip_history_first_impact_and_return_pairing(tmp_path):
    spec = deterministic_spec(SimConfig())
    frames = np.zeros((6, 14), np.float32)
    frames[:, 2] = .04
    frames[:, 6] = 1.
    frames[:, 13] = 120.
    contacts = np.array([False, True, True, False, True, True])
    actions = np.zeros((5, 4), np.float32)
    end = np.array([False, False, False, False, True])
    episode = Episode(frames, actions, np.zeros(5), end, np.zeros(5, bool), contact=contacts)
    assert not episode.contact.flags.writeable
    contacts[0] = True
    assert not episode.contact[0]
    legacy = replace(episode, contact=None)
    for name, episodes in (("measured", [episode]), ("legacy", [legacy]), ("mixed", [episode, legacy])):
        path = tmp_path / f"{name}.npz"
        Replay(episodes).save(path)
        with np.load(path) as archive:
            assert ("episode_has_contact" in archive) == (name == "mixed")
            assert ("contact" in archive) == (name != "legacy")
        loaded = Replay.load(path)
        batch = loaded.sample(2, 3, np.random.default_rng(0))
        assert ("contact" in batch) == (name == "measured")
        if "contact" in batch:
            assert batch["contact"].dtype == bool and batch["contact"].shape == (2, 4)
        for after, before in zip(loaded.episodes, episodes, strict=True):
            if before.contact is None:
                assert after.contact is None
            else:
                np.testing.assert_array_equal(after.contact, before.contact)
                assert not after.contact.flags.writeable
    actor = Actor(8, vertical_only=False)
    model = DeterministicModel(spec, width=8)
    for ep, counts, impacts in ((episode, [0, 1, 2, 0, 1, 2], 1), (legacy, [0]*6, 0)):
        features = episode_features(frames, spec, contact=ep.contact)
        np.testing.assert_array_equal(features[:, 16], np.asarray(counts, np.float32) / spec["ground_history_cap"])
        policy = Policy(actor, spec)
        states = [policy.state(obs, contact=None if ep.contact is None else ep.contact[i]) for i, obs in enumerate(frames)]
        np.testing.assert_array_equal(states, features)
        report = deterministic_report(model, Replay([ep]), spec, provenance=[{"status": "crash"}],
                                      train_mean=features[0, :16])
        assert report["gates"]["W3"]["by_final_status"]["crash"]["count"] == impacts
        policy.reset()
        trajectory = dict(observations=frames, rewards=ep.reward, contact=ep.contact,
                          actions=np.stack([policy(obs, contact=None if ep.contact is None else ep.contact[i])
                                            for i, obs in enumerate(frames[:-1])]))
        paired = compare_returns(model, actor, {"starts": [{"id": "test", "seed": 1}], "sha256": "fixture"},
                                 [({"transitions": len(ep), "touchdown": None, "status": "crash"}, trajectory)],
                                 horizon=1)
        assert ("first_contact" in paired["by_phase"]) == bool(impacts)
    frames[:, 2] = [.001, 0., 0., .001, 0., 0.]
    np.testing.assert_array_equal(episode_features(frames, spec), episode_features(frames, spec, contact=episode.contact))
    with pytest.raises(ValueError, match="boolean"):
        replace(episode, contact=[0] * 6)
    with pytest.raises(ValueError, match="boolean"):
        Policy(actor, spec).state(frames[0], contact=[True])


def test_spec_self_check_and_strict_expected_vehicle():
    config = SimConfig()
    calibrated = replace(config, vehicle=replace(config.vehicle, fuel_capacity=500.))
    spec = deterministic_spec(calibrated, ground_epsilon_m=.06)
    validate_deterministic_spec(spec)
    with pytest.raises(ValueError):
        validate_deterministic_spec(spec, expected_config=config)
    scaled = deepcopy(spec)
    scaled["scales"]["position"] = 35.
    validate_deterministic_spec(scaled)
    with pytest.raises(ValueError):
        validate_deterministic_spec(scaled, expected_config=calibrated)
    bad = deepcopy(spec)
    del bad["source_config"]["vehicle"]["dry_mass"]
    with pytest.raises(ValueError):
        validate_deterministic_spec(bad)
    bad = deepcopy(spec)
    bad["scales"]["position"] = -1.
    with pytest.raises(ValueError):
        validate_deterministic_spec(bad)


def test_unlocked_inputs_use_unpinned_files_and_still_validate_manifests(tmp_path, monkeypatch):
    checkpoint = tmp_path / "policy.pt"
    torch.save(policy_checkpoint(Actor(8), deterministic_spec(SimConfig())), checkpoint)
    replay_sha = "b" * 64
    validation, test = [generate_initial_states(SimConfig(), 1, 7, split) for split in ("validation", "test")]
    with pytest.raises(ValueError, match="seed-33"):
        verify_inputs(checkpoint, {"replay_sha256": replay_sha}, validation, test)
    verify_inputs(checkpoint, {"replay_sha256": replay_sha}, validation, test, verify_pilot_hashes=False)
    with pytest.raises(ValueError, match="checksum"):
        verify_inputs(checkpoint, {"replay_sha256": replay_sha}, dict(validation, seed=8), test, verify_pilot_hashes=False)
    with pytest.raises(ValueError, match="manifest"):
        verify_inputs(checkpoint, {"replay_sha256": replay_sha}, test, validation, verify_pilot_hashes=False)
    monkeypatch.setattr("mun_agent.adapt.file_hash", lambda path: CHECKPOINT_SHA)
    verify_inputs(checkpoint, {"replay_sha256": PREFILL_SHA},
                  {"split": "validation", "sha256": MANIFEST_SHA["validation"]},
                  {"split": "test", "sha256": MANIFEST_SHA["test"]})


def test_default_apollo_collection_and_explicit_pilot_survive_a_default_change(tmp_path):
    from mun_agent.backends import MockKSPBackend
    from mun_agent.interface import dataset_config
    from mun_agent.sim_config import set_sim_config

    set_sim_config(None)  # Exercise the shipped default in addition to the archived pilot fixtures.
    apollo, pilot = SimConfig.load_default(), SimConfig()
    assert apollo.vehicle.fuel_capacity == 1700. and pilot.vehicle.fuel_capacity == 600.
    _, meta = collect(seed=31, episodes=1, noise_levels=(0.,), random_fraction=0.)
    assert dataset_config(meta) == apollo
    for backend_type in (SimulatorBackend, MockKSPBackend):
        backend = backend_type()
        try:
            assert backend.config == apollo
        finally:
            backend.close()
    historical = prepare_manifest(tmp_path / "s3.json", "validation", config=pilot, episodes=1)
    legacy = {"manifest": historical}
    assert dataset_config(legacy) == pilot
    with pytest.raises(ValueError, match="manifest differs"):
        dataset_config(legacy, apollo)
    assert prepare_manifest(tmp_path / "apollo.json", "validation", episodes=1)["fuel_capacity"] == 1700.
