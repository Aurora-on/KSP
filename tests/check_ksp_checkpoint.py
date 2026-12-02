"""Exercise the single-episode KSP CLI with exported weights and an in-process fake transport."""
import argparse
from contextlib import ExitStack
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ksp_env import KSPEnv
from ksp_env.recorder import KSPRecorder
from mun_agent.dataset import file_hash, load_ksp_dataset
from mun_agent.policy import load_policy
from scripts import run_ksp_episode
from test_ksp_env import _EnumValue, _FakeConnection


def check_episode(checkpoint, out):
    conn = _FakeConnection()
    vessel = conn.space_center.active_vessel
    _, asset = run_ksp_episode.apollo_profile()
    vessel.name = asset["vessel_name"]
    vessel.orbit.body.name = "Mun"
    vessel.surface_altitude = 100.
    vessel.velocity = lambda frame: (-5., 0., 0.)
    vessel.resources.all[0].amount = 180.
    vessel.resources.all[1].amount = 160.

    def load(save_name):
        conn.krpc.game_state_loads += 1
        vessel.situation = _EnumValue("flying")

    def tick(index):
        if index == 7:
            # Supply a known unsafe impact to test the recorder and the policy call at each boundary.
            vessel.situation = _EnumValue("landed")

    def connect(env):
        env._conn = conn
        return env

    def make_recorder(*args, **kwargs):
        recorder = KSPRecorder(*args, **kwargs)
        recorder.metadata["backend_source"] = "fake_krpc"
        return recorder

    conn.space_center.load = load
    conn.krpc.after_tick = tick
    argv = ["run_ksp_episode.py", "--apollo", "--require-initial-envelope",
            "--controller", "checkpoint", "--checkpoint", str(checkpoint),
            "--record-dir", str(out), "--max-steps", "16", "--split", "validation"]
    with ExitStack() as patches:
        if find_spec("krpc") is None:
            enum = SimpleNamespace(ControlInputMode=SimpleNamespace(override=1))
            patches.enter_context(patch.dict(sys.modules, {"krpc.services.spacecenter": enum}))
        patches.enter_context(patch.object(KSPEnv, "connect", connect))
        patches.enter_context(patch.object(run_ksp_episode, "KSPRecorder", make_recorder))
        patches.enter_context(patch.object(sys, "argv", argv))
        run_ksp_episode.main()

    replay, meta = load_ksp_dataset(out, expected_split="validation")
    if meta["status_counts"] != {"crash": 1} or meta["infrastructure_error_count"] != 0:
        raise AssertionError("expected one injected physical impact with no transport failures")
    episode, = replay.episodes
    if (meta["backend_source"] != "fake_krpc" or meta["checkpoint_sha256"] != file_hash(checkpoint)
            or not meta["episode_provenance"][0]["initial_state_check"]["within_envelope"]):
        raise AssertionError("expected the exported policy, tagged synthetic source and accepted Apollo start")
    # The first command is held for five 20 ms physics ticks. The second stops at the injected impact.
    np.testing.assert_allclose(episode.dt, [.1, .04], atol=1e-6, rtol=0)
    policy = load_policy(checkpoint)
    expected = [policy(obs, contact=c) for obs, c in zip(episode.obs[:-1], episode.contact[:-1], strict=True)]
    np.testing.assert_allclose(episode.action, expected, atol=1e-6, rtol=0)
    return dict(transport="fake_krpc", policy_sha256=file_hash(checkpoint), transitions=replay.transitions,
                replay_sha256=meta["replay_sha256"], craft=meta["craft"],
                status_counts=meta["status_counts"], infrastructure_errors=meta["infrastructure_error_count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    receipt = check_episode(args.checkpoint, args.out)
    with (args.out / "offline-check.json").open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")
    print(json.dumps(receipt))
