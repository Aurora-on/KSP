"""Offline adversarial checks of signed-off physics traces and applied actions."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PATH = Path(__file__).parents[1] / "scripts" / "audit_apollo_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("audit_apollo_diagnostic", PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def trace():
    def group(i, t, count, first=True):
        return dict(step=i, start_ut_s=t, writes_action=first, ticks=[
            dict(kind="boundary", ok=True, ut_s=t, delta_s=0.),
            *[dict(kind="full", ok=True, ut_s=t + .02 * j, delta_s=.02) for j in range(1, count + 1)],
        ])
    def record(t, count):
        return dict(ut_start_s=t, ut_end_s=t + count * .02, dt_s=count * .02, physics_ticks=count)
    return [group(1, 20., 5), group(2, 20.1, 1), group(2, 20.12, 2, False)], [record(20., 5), record(20.1, 3)]


def test_combined_batches_preserve_partial_final_interval():
    batches, steps = trace()
    assert audit.check_trace(batches, steps) == 8


@pytest.mark.parametrize("what", ["tick", "gap", "write", "period", "missing", "drift"])
def test_inconsistent_timing_fails_even_if_other_checks_pass(what):
    batches, steps = trace()
    if what == "tick":
        batches[0]["ticks"][1]["ut_s"] += .02
    if what == "gap":
        batches[-1]["start_ut_s"] += .02
    if what == "write":
        batches[-1]["writes_action"] = True
    if what == "period":
        steps[0]["physics_ticks"] = 3
    if what == "missing":
        batches.pop()
    if what == "drift":
        batches[0]["ticks"][0]["delta_s"] = .01
    with pytest.raises(ValueError):
        audit.check_trace(batches, steps)


class ProbeActor:
    def reset(self):
        self.calls = 0

    def __call__(self, state, *, contact):
        self.calls += 1
        return np.array([state[0], .125, float(contact), 0.], dtype=np.float32)


class Record(SimpleNamespace):
    def __len__(self):
        return len(self.action)


def episode():
    x = np.zeros((3, 14), dtype=np.float32)
    x[:, 0] = [.125, .375, .75]
    u = np.array([[.125, .125, 0., 0.], [.375, .125, 1., 0.]], dtype=np.float32)
    replay = Record(obs=x, action=u, contact=np.array([False, True, True]), dt=np.array([.1, .04]),
                    reward=np.array([.25, .25]))
    steps = []
    for j in range(2):
        steps.append(dict(observation_stale=False, action_applied=True, action_clipped=False,
                          observation=x[j + 1].tolist(), action=u[j].tolist(), requested_action=u[j].tolist(),
                          applied_action=u[j].tolist(), contact=True, dt_s=replay.dt[j], reward=.25,
                          reward_terms={"a": .5, "b": -.25}))
    return dict(initial_obs=x[0].tolist(), steps=steps), replay


def test_replays_first_and_grounded_actions():
    raw, record = episode()
    policy = ProbeActor()
    assert audit.check_raw(raw, record, policy) == 0.
    assert policy.calls == 2


@pytest.mark.parametrize("what", ["actor", "reward", "action", "observation", "clipped", "contact"])
def test_mismatched_data_rejected(what):
    raw, record = episode()
    row = raw["steps"][0]
    if what == "actor":
        raw["initial_obs"][0] += .5
        record.obs[0, 0] += .5
    if what == "reward":
        row["reward_terms"]["b"] = 0.
    if what == "action":
        row["applied_action"][2] += .5
    if what == "observation":
        row["observation"][0] += .5
    if what == "clipped":
        row["action_clipped"] = True
    if what == "contact":
        row["contact"] = False
    with pytest.raises(ValueError):
        audit.check_raw(raw, record, ProbeActor())


def test_reset_contact_mismatch_is_detected_before_inference():
    raw, record = episode()
    raw["reset"] = {"contact": True}
    with pytest.raises(ValueError, match="reset contact mismatch"):
        audit.check_raw(raw, record, ProbeActor())


def test_policy_cannot_broadcast_an_action():
    class WrongShape(ProbeActor):
        def __call__(self, state, *, contact):
            return super().__call__(state, contact=contact)[None, :]

    raw, record = episode()
    with pytest.raises(ValueError, match="invalid policy action shape"):
        audit.check_raw(raw, record, WrongShape())
