"""Offline coverage of interchangeable backends, KSP-like faults and metrics."""
from dataclasses import replace

import numpy as np
import pytest
from mun_lander import SimConfig

from mun_agent.backends import (ExperimentBudget, MockKSPBackend, SimulatorBackend, StartSpec,
                                collect_backend_episodes, evaluate_backend_policy, save_ksp_collection)
from mun_agent.dataset import load_dataset, load_ksp_dataset


def start(name, height, vz):
    return StartSpec(name, dict(position=[0., 0., height], velocity=[0., 0., vz],
                                quaternion=[1., 0., 0., 0.], angular_velocity=[0., 0., 0.], fuel=100.),
                     reset_seed=42)


class ContactPolicy:
    def __init__(self):
        self.frames = []

    def __call__(self, obs, *, contact):
        self.frames.append((obs.copy(), contact))
        return np.zeros(4, dtype=np.float32)


def test_mock_collection_roundtrip_retry_and_eval(tmp_path):
    cfg = SimConfig()
    cfg = replace(cfg, landing=replace(cfg.landing, stability_time=.3))
    starts = [start("safe", .08, -.2), start("crash", .08, -5.)]
    backend = MockKSPBackend(cfg, reset_drift_std=.002, contact_z_jitter_m=.04,
                             fail_on_attempts={0: "reset_failure", 1: "tick_timeout"}, seed=8)
    tracker = ExperimentBudget()
    policy = ContactPolicy()
    try:
        replay, outcomes, errors = collect_backend_episodes(
            backend, starts, policy, fuel_rescale=(200., 100.), budget=tracker)
        assert [e.status for e in outcomes] == ["safe_landing", "crash"]
        assert [e.attempt_id for e in outcomes] == [2, 3]
        assert [e["error_type"] for e in errors] == ["reset_failure", "tick_timeout"]
        assert errors[1]["last_valid_ut_s"] == pytest.approx(.1)
        assert any(c and .02 <= obs[2] <= .04 for obs, c in policy.frames)
        assert policy.frames[0][0][-1] == 200.
        assert all(e.obs[0, -1] == 100. for e in replay.episodes)
        assert not np.array_equal(replay.episodes[0].obs[0, :3], starts[0].initial_state["position"])
        assert all(e.dt is not None and e.contact[-1] for e in replay.episodes)
        steps = sum(map(len, replay.episodes))
        assert tracker.resets == 4 and tracker.ksp_train_transitions == steps + 1
        assert tracker.simulation_seconds == pytest.approx(sum(e.simulation_seconds for e in outcomes)+.1)
        assert tracker.infrastructure_errors == {"reset_failure": 1, "tick_timeout": 1}

        folder = tmp_path / "ksp_data"
        save_ksp_collection(folder, replay, outcomes, errors, split="adaptation", craft="mock_ksp", save_name="base")
        restored, meta = load_ksp_dataset(folder, expected_split="adaptation")
        assert load_dataset(folder)[1] == meta
        assert meta["source"] == "ksp" and meta["backend_source"] == "mock_ksp"
        assert meta["infrastructure_error_count"] == 2 and meta["env_steps"] == steps
        assert meta["status_counts"] == {"safe_landing": 1, "crash": 1}
        for before, after in zip(replay.episodes, restored.episodes, strict=True):
            for key in ("obs", "reward", "action", "dt", "terminated", "truncated", "contact"):
                np.testing.assert_array_equal(getattr(before,key), getattr(after,key))
        summary = evaluate_backend_policy(backend, starts, policy, budget=tracker)
        assert summary["safe_landing_rate"] == summary["safe_in_target_rate"] == .5
        assert summary["precision_rate"] == 1.
        assert summary["mean_landing_error_safe"] == summary["episodes"][0]["landing_error_m"]
        assert summary["infrastructure_error_count"] == 0 and tracker.resets == 6
        assert tracker.ksp_evaluation_transitions == sum(ep["transitions"] for ep in summary["episodes"])
        assert tracker.n_sim_transitions == 0 and tracker.wall_seconds > 0
        tracker.record_updates(3, 7, .125)
        assert (tracker.policy_updates, tracker.model_updates, tracker.gpu_hours) == (3, 7, .125)
        assert tracker.ksp_train_transitions == steps + 1
    finally:
        backend.close()


def test_mock_delay_applies_only_to_throttle_and_resets():
    backend = MockKSPBackend(reset_drift_std=0., action_delay_steps=1)
    high = start("airborne", 90., -2.)
    try:
        for _ in range(2):
            backend.reset(high)
            cmd = np.array([.5, -.23, .4, .71], dtype=np.float32)
            first = backend.step(cmd)[-1]["applied_action"]
            second = backend.step(np.zeros(4))[-1]["applied_action"]
            np.testing.assert_array_equal(first, np.r_[np.float32(0), cmd[1:]])
            np.testing.assert_array_equal(second, [.5, 0, 0, 0])
    finally:
        backend.close()


def test_simulator_accounting_and_all_failed_eval():
    one = [start("impact", .05, -4)]
    tracker = ExperimentBudget()
    sim = SimulatorBackend()
    mock = MockKSPBackend(fail_on_attempts={0: "reset_failure"})
    def zero(obs):
        return np.zeros(4)
    try:
        summary = evaluate_backend_policy(sim, one, zero, budget=tracker)
        assert summary["n_episodes"] == 1 and tracker.n_sim_transitions == 1
        assert summary["safe_landing_rate"] == 0 and summary["mean_main_fuel_used_safe"] is None
        summary = evaluate_backend_policy(mock, one, zero, max_infra_retries=0, budget=tracker)
        assert summary["n_episodes"] == 0 and summary["precision_rate"] is None
        assert summary["infrastructure_error_count"] == 1 and summary["status_counts"] == {}
        assert tracker.resets == 2 and tracker.ksp_evaluation_transitions == 0
    finally:
        sim.close()
        mock.close()


@pytest.fixture
def exported_mock(tmp_path):
    backend = MockKSPBackend(reset_drift_std=.02, seed=3)
    try:
        elements = collect_backend_episodes(backend, [start("drop", .1, -6.)], ContactPolicy())
    finally:
        backend.close()
    folder = tmp_path / "records"
    save_ksp_collection(folder, *elements, split="validation", craft="mock_ksp", save_name="base")
    return folder


@pytest.mark.parametrize("field,value", [
    ("replay_sha256", "0"*64), ("schema_version", 2), ("episodes", 2), ("env_steps", 999),
    ("status_counts", {"safe_landing": 1}), ("infrastructure_error_count", 1)
])
def test_reader_rejects_changed_collection_fields(exported_mock, field, value):
    import json
    path = exported_mock/"collection.json"
    meta = json.loads(path.read_text())
    meta[field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_ksp_dataset(exported_mock)


def test_reader_checks_observed_origin_and_split_without_requiring_requested_origin(exported_mock):
    import json
    replay, meta = load_ksp_dataset(exported_mock, expected_split="validation")
    row = meta["episode_provenance"][0]
    assert not np.allclose(replay.episodes[0].obs[0, :3], row["requested_initial_state"]["position"])
    with pytest.raises(ValueError, match="split"):
        load_ksp_dataset(exported_mock, expected_split="test")
    row["observed_initial_obs"][1] += .1
    (exported_mock/"collection.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="observed reset"):
        load_dataset(exported_mock)


def test_reader_rejects_truncated_crash_with_a_valid_replay_hash(exported_mock):
    import json
    from mun_agent.dataset import file_hash
    archive = exported_mock/"replay.npz"
    with np.load(archive, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays["terminated"][-1], arrays["truncated"][-1] = False, True
    np.savez_compressed(archive, **arrays)
    path = exported_mock/"collection.json"
    meta = json.loads(path.read_text())
    meta["replay_sha256"] = file_hash(archive)
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="terminal flags"):
        load_ksp_dataset(exported_mock)


def test_action_and_ut_accounting_from_ksp_vector_bridge_contract():
    class TickFailure(Exception):
        error_type = "tick_timeout"
        # Samples verified during the failing grouped step, before the third tick timed out.
        tick_samples = ({"ut_s": 200.12}, {"ut_s": 200.14})

    class IndependentBridge:
        name = source = "ksp"

        def __init__(self):
            self.attempts = 0
            self.obs = np.array([0., 0., 8., 0., 0., -3., 1., 0., 0., 0., 0., 0., 0., 100.])

        def reset(self, start):
            self.attempts += 1
            self.steps = 0
            return self.obs.tolist(), {"contact": False, "reset_ut_s": 200., "reset_mode": "runtime"}

        def step(self, action):
            self.steps += 1
            if self.attempts == 1 and self.steps == 2:
                raise TickFailure("lost physics tick")
            end = self.steps == 2
            return self.obs.tolist(), -1., end, False, {
                "contact": end, "dt_s": .1, "ut_end_s": 200.+.1*self.steps,
                "tick_samples": [{}]*5, "applied_action": [0., -.5, 0., .1],
                "status": "crash" if end else "flying", "in_target": True,
                "safe_in_target": False, "landing_error_m": 0., "horizontal_error_m": 0.,
                "rcs_fuel_used_kg": .02, "main_fuel_used_kg": .1, "total_fuel_used_kg": .12}

    budget = ExperimentBudget()
    replay, outcomes, failures = collect_backend_episodes(
        IndependentBridge(), [StartSpec("ksp", save_name="base")], ContactPolicy(), budget=budget)
    assert len(outcomes) == 1 and outcomes[0].attempt_id == 1
    assert outcomes[0].reset_ut_s == 200. and outcomes[0].rcs_fuel_used_kg == .02
    assert replay.episodes[0].action[0] == pytest.approx([0.,-.5,0.,.1])
    assert failures == [dict(attempt_id=0, start_id="ksp", error_type="tick_timeout",
                             message="lost physics tick", last_valid_ut_s=200.14, tick_sample_count=7,
                             failed_step_tick_samples=list(TickFailure.tick_samples))]
    assert budget.resets == 2 and budget.ksp_train_transitions == 3
    assert budget.simulation_seconds == pytest.approx(.3)
    second = ExperimentBudget()
    second.record_episode(source="simulator", phase="eval", transitions=7, simulation_seconds=.7, wall_seconds=.1)
    budget += second
    assert budget.n_sim_transitions == 7 and budget.ksp_train_transitions == 3 and budget.resets == 3
