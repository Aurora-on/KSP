"""Synthetic history checkpoints through the real episode runner, recorder and offline auditor."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mun_agent.dataset import file_hash
from mun_agent.imagination import Actor
from mun_agent.interface import deterministic_spec
from mun_agent.policy import load_policy
from mun_lander import SimConfig


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("KSP_LIVE", "0")
    monkeypatch.setenv("KSP_LIVE_RESET_STEP", "0")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


@pytest.fixture(params=[1, 2], ids=["history", "ema"])
def checkpoint(request, tmp_path):
    # Assemble the wire format independently of the loader, with a nonzero memory readout.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        network = Actor(16, vertical_only=False, yaw_invariant=True).network
        cell = torch.nn.GRUCell(16, 8)
        state = {f"network.{k}": v for k, v in network.state_dict().items()}
        state.update({f"encoder.cell.{k}": v for k, v in cell.state_dict().items()})
        state["encoder.mean"] = torch.zeros(16)
        state["encoder.scale"] = torch.ones(16)
        state["from_memory.weight"] = torch.randn(16, 8) * .2
    options = dict(width=16, hidden=8, mode="history")
    if request.param == 2:
        options.update(mode="ema", encoder_mode="one", beta=.7)
    path = tmp_path / "history.pt"
    torch.save(dict(temporal_version=request.param, actor_spec=options, actor=state,
                    interface_spec=deterministic_spec(SimConfig.load_default())), path)
    return path


class Bridge:
    """Exercise a held boundary, a contact change and a partial final interval."""

    def __init__(self, failure=None):
        from ksp_env.tick_sync import TickSync

        self.clock = TickSync(.02)
        self.ut = 100.
        self.failure = failure
        self.closed = False
        self.actions = []

    def obs(self):
        n = len(self.actions)
        return (4., 2., 1. - n * .2, .1 * n, 0., -2., 1., 0., 0., 0., .01 * n, 0., 0., 1690. - n)

    def reset(self, *, save_name, initial_state):
        from ksp_env import ResetError

        if self.failure == "reset":
            raise ResetError("synthetic reset failure")
        return self.obs(), dict(reset_mode="fixture", reset_ut_s=self.ut, contact=False,
                                requested_initial_state=initial_state, initial_state_check={"within_envelope": True})

    def step(self, action):
        assert action.shape == (4,) and np.isfinite(action).all()
        assert 0 <= action[0] <= 1 and np.max(np.abs(action[1:])) <= 1
        self.actions.append(action.copy())
        n = len(self.actions)
        last = n == 5
        start = self.ut
        count = self.clock.start_step(.06 if last else .1)
        self.clock.exchange(SimpleNamespace(execute_raw=lambda: None), start, ["full_final"] * count,
                            write_action=True)
        self.clock.check(start, start, "boundary")
        for _ in range(count):
            end = self.ut + (.04 if self.failure == "tick" and n == 4 else .02)
            self.clock.check(self.ut, end, "full")
            self.ut = end
        # Intentionally disagree with a height-only heuristic.
        info = dict(status="crash" if last else "running", contact=n in (2, 3), episode_evaluated=last,
                    ut_start_s=start, ut_end_s=self.ut, physics_ticks=count, dt_s=.02 * count,
                    action_applied=True, observation_stale=False, action_clipped=False,
                    applied_action=action.tolist(), requested_action=action.tolist(),
                    reward_terms={"fixture": -.25}, in_target=False, safe_in_target=False,
                    landing_error_m=6., main_fuel_used_kg=5., rcs_fuel_used_kg=1., total_fuel_used_kg=6.)
        return self.obs(), -.25, last, False, info

    def close(self):
        self.closed = True


def run(bridge, policy, recorder=None):
    from scripts.run_ksp_episode import run_episode

    return run_episode(bridge, policy, save_name="fixture", max_steps=6, checkpoint=True,
                       initial_state={"fixture": 1}, recorder=recorder)


def test_reset_across_episodes_and_infrastructure_retries(checkpoint):
    from ksp_env import ResetError, TickError

    policy = load_policy(checkpoint)
    fresh = Bridge()
    run(fresh, load_policy(checkpoint))
    for failure, error in (("reset", ResetError), ("tick", TickError)):
        policy(Bridge().obs(), contact=True)
        failed = Bridge(failure)
        with pytest.raises(error):
            run(failed, policy)
        assert failed.closed and policy.memory is None and policy.ground_steps == policy.steps == 0
        if failure == "tick":
            np.testing.assert_array_equal(failed.actions, fresh.actions[:4])
        for _ in range(2):
            retry = Bridge()
            run(retry, policy)
            assert retry.closed and policy.memory is None and policy.ground_steps == policy.steps == 0
            np.testing.assert_array_equal(retry.actions, fresh.actions)


def test_recorded_history_replays_exactly_and_rejects_one_ulp(tmp_path, checkpoint):
    from agent.scripts.audit_apollo_diagnostic import audit
    from ksp_env.recorder import KSPRecorder

    folder = tmp_path / "episode"
    digest = file_hash(checkpoint)
    recorder = KSPRecorder(folder, split="test", craft="fixture", save_name="fixture")
    recorder.metadata.update(initial_state_seed=41, controller="checkpoint",
                             backend_source="synthetic", checkpoint_sha256=digest)
    bridge = Bridge()
    result = run(bridge, load_policy(checkpoint), recorder)
    base = dict(body="Mun", mass=4858.5, parts=46, paused=True, gravity=1., thrust=[1.], vessel="fixture")
    plan = dict(checkpoint_sha256=digest, seed=41, requested={"fixture": 1}, physics_dt_s=.02, control_dt_s=.1)
    timing = dict(result=result, timing=dict(ticks_verified=23, discontinuities=[]))
    for name, obj in [("before", base), ("restored", base), ("plan", plan),
                      ("trace", bridge.clock.batches), ("timing", timing)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    report = audit(tmp_path, checkpoint)
    assert report["physical"] and report["ticks"] == 23 and report["steps"] == 5
    assert report["max_action_error"] == 0.0

    # Change all copies consistently, including the replay hash. Only fresh inference
    # can catch a one-ULP difference below the static policy's 1e-6 tolerance.
    archive = folder / "replay.npz"
    with np.load(archive, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    old = arrays["action"][-1, 0]
    new = np.nextafter(old, np.float32(0.))
    assert 0 < old - new < 1.e-6
    arrays["action"][-1, 0] = new
    np.savez_compressed(archive, **arrays)
    log = folder / "raw_episodes.jsonl"
    raw = json.loads(log.read_text())
    for key in ("action", "requested_action", "applied_action"):
        raw["steps"][-1][key][0] = float(new)
    log.write_text(json.dumps(raw) + "\n")
    manifest = folder / "collection.json"
    meta = json.loads(manifest.read_text())
    meta["replay_sha256"] = file_hash(archive)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="inference mismatch"):
        audit(tmp_path, checkpoint)


def test_temporal_contract_and_causal_prefix(checkpoint):
    from mun_agent.policy import HistoryPolicy

    policy = load_policy(checkpoint)
    assert isinstance(policy, HistoryPolicy)
    assert not any(p.requires_grad for p in policy.actor.parameters())
    assert not any(m.training for m in policy.actor.modules())
    bridge = Bridge()
    initial = bridge.obs()
    with pytest.raises(ValueError):
        policy(initial[:-1], contact=False)
    with pytest.raises(ValueError):
        policy(initial, contact=1)
    assert policy.memory is None and policy.steps == 0
    full = []
    for i in range(5):
        full.append(policy(bridge.obs(), contact=i == 2))
        bridge.actions.append(full[-1])
    for stop in range(1, 5):
        policy.reset()
        bridge = Bridge()
        for i in range(stop):
            u = policy(bridge.obs(), contact=i == 2)
            np.testing.assert_array_equal(u, full[i])
            bridge.actions.append(u)


def test_temporal_schema_is_not_interchangeable(checkpoint):
    payload = torch.load(checkpoint, weights_only=True)
    payload["temporal_version"] = 3 - payload["temporal_version"]
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError):
        load_policy(checkpoint)


@pytest.mark.parametrize("fault", ["version", "mixed", "scale", "nonfinite", "width"])
def test_corrupt_temporal_actor_is_rejected(checkpoint, fault):
    z = torch.load(checkpoint, weights_only=True)
    if fault == "version":
        z["temporal_version"] = 3
    elif fault == "mixed":
        z["policy_schema_version"] = 1
    elif fault == "scale":
        z["actor"]["encoder.scale"][0] = 0
    elif fault == "nonfinite":
        z["actor"]["from_memory.weight"][0, 0] = float("nan")
    elif fault == "width":
        z["actor_spec"]["width"] += 1
    torch.save(z, checkpoint)
    with pytest.raises(ValueError):
        load_policy(checkpoint)


def test_one_step_and_ema_state_use_distinct_recurrences(checkpoint):
    z = torch.load(checkpoint, weights_only=True)
    version = z["temporal_version"]
    if version == 1:
        z["actor_spec"]["mode"] = "one"
        torch.save(z, checkpoint)
    policy = load_policy(checkpoint)
    bridge = Bridge()
    observed = []

    def capture(module, inputs, output):
        features, prior = inputs
        assert features.shape == (16,)
        assert torch.count_nonzero(prior) == 0
        observed.append(output.clone())

    handle = policy.actor.encoder.register_forward_hook(capture)
    try:
        prior = torch.zeros(8)
        for i in range(5):
            bridge.actions.append(policy(bridge.obs(), contact=False))
            assert len(observed) == i
            if i:
                prior = observed[-1] if version == 1 else .7 * prior + (1 - .7) * observed[-1]
            assert torch.equal(policy.memory[2], prior)
    finally:
        handle.remove()
    if version == 2:
        z["actor_spec"]["beta"] = .8
        torch.save(z, checkpoint)
        with pytest.raises(ValueError, match="beta"):
            load_policy(checkpoint)
