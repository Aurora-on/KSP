"""Check a frozen Apollo controller locally or make one instrumented game flight.

No network access without --execute. Use a free, paused, nominal Apollo base.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ksp_env import BatchedKSPEnv, InfrastructureError, sample_initial_state
from ksp_env.gym_bridge import KSPVectorEnv
from ksp_env.recorder import KSPRecorder
from ksp_env.tick_sync import TickSync
from scripts.run_ksp_episode import apollo_profile, run_episode


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(trace):
    def describe(values):
        values = sorted(values)
        if not values:
            return None
        return dict(median=statistics.median(values), p95=values[math.ceil(.95 * len(values)) - 1],
                    maximum=values[-1])

    failures = [dict(step=row["step"], **point) for row in trace
                for point in row["ticks"] if not point["ok"]]
    deltas = [point["delta_s"] for row in trace for point in row["ticks"]
              if point["kind"] != "boundary" and point["ok"]]
    return dict(groups=len(trace), steps_started=sum(row["writes_action"] for row in trace),
                boundaries_verified=sum(point["kind"] == "boundary" and point["ok"]
                                        for row in trace for point in row["ticks"]),
                ticks_verified=len(deltas), tick_s=describe(deltas),
                exchange_s=describe(row["exchange_s"] for row in trace),
                client_gap_s=describe(row["client_gap_s"] for row in trace if row["client_gap_s"] is not None),
                discontinuities=failures)


def solo(conn):
    if len(conn.krpc.clients) != 1:
        raise RuntimeError("another client is connected")


def check_base(conn, asset):
    solo(conn)
    if str(conn.krpc.game_scene).lower().split(".")[-1] != "flight" or not conn.krpc.paused:
        raise RuntimeError("expected a paused flight")
    vessel = conn.space_center.active_vessel
    status = dict(vessel=vessel.name, body=vessel.orbit.body.name, parts=len(vessel.parts.all),
                  mass=vessel.mass, gravity=conn.debug.gravity_multiplier,
                  thrust=[engine.thrust_limit for engine in vessel.parts.engines if engine.active],
                  paused=conn.krpc.paused, ut=conn.space_center.ut)
    if not (status["vessel"] == asset["vessel_name"] and status["body"] == "Mun"
            and status["parts"] == asset["vessel_part_count"]
            and math.isclose(status["mass"], asset["wet_mass_kg"], abs_tol=1.)
            and status["gravity"] == 1. and status["thrust"] == [1.] and status["paused"]):
        raise RuntimeError("expected the registered nominal Apollo base")
    solo(conn)
    return status


def connect(env):
    env.connect()
    # kRPC removes the connection timeout after its initial handshake.
    env.connection._rpc_connection._socket.settimeout(25.)
    solo(env.connection)


def restore(config, asset):
    env = BatchedKSPEnv(config)
    try:
        connect(env)
        if str(env.connection.krpc.game_scene).lower().split(".")[-1] != "flight":
            raise RuntimeError("game scene changed, cannot restore automatically")
        env._load_named_save(asset["save_name"], timeout_s=60)
        return check_base(env.connection, asset)
    finally:
        env.close()


def execute(out, config, asset, initial, policy, plan):
    trace = TickSync(plan["physics_dt_s"])
    env = BatchedKSPEnv(config, enable_reward=True, tick_sync=trace)
    recorder = KSPRecorder(out / "episode", split="test", craft=asset["vessel_name"],
                           save_name=asset["save_name"], use_observed_craft=True)
    recorder.metadata.update(controller="checkpoint", checkpoint_sha256=plan["checkpoint_sha256"],
                             initial_state_seed=plan["seed"], require_initial_envelope=True,
                             backend_source="ksp")
    changed = False
    result = {"status": "incomplete"}
    try:
        connect(env)
        write(out / "before.json", check_base(env.connection, asset))
        bridge = KSPVectorEnv(env, require_initial_envelope=True)
        changed = True
        print("Starting one diagnostic flight", flush=True)
        result = run_episode(bridge, policy, save_name=asset["save_name"], max_steps=1000,
                             recorder=recorder, checkpoint=True, initial_state=initial)
    except InfrastructureError as exc:
        result = dict(status="infrastructure_error", kind=type(exc).__name__, reason=str(exc))
        if changed and not (out / "episode").exists():
            recorder.record_infrastructure_error(0, exc)
            recorder.finalize()
    finally:
        try:
            env.close()
        finally:
            try:
                write(out / "trace.json", trace.batches)
                report = dict(result=result, timing=summarize(trace.batches))
                write(out / "timing.json", report)
                print(json.dumps(report, ensure_ascii=False), flush=True)
            finally:
                if changed:
                    write(out / "restored.json", restore(config, asset))
                    print("Verified restored paused Apollo base", flush=True)
    return 2 if result["status"] == "infrastructure_error" else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=26121410)
    parser.add_argument("--asset", default="apollo",
                        help="registered Apollo-family asset name (default: apollo)")
    parser.add_argument("--execute", action="store_true", help="load the registered Apollo asset save and run one flight")
    parser.add_argument("--out", type=Path, help="new directory, required with --execute")
    args = parser.parse_args(argv)
    if args.execute and not args.out:
        parser.error("--execute requires --out")
    import torch
    from mun_agent.policy import load_policy
    from mun_lander import SimConfig

    torch.set_num_threads(1)
    config, asset = apollo_profile("127.0.0.1", args.asset)
    vehicle = SimConfig.from_json(ROOT / "simulator/configs/apollo.json")
    if not math.isclose(1 / config.raw["scenario"]["control_hz"], vehicle.control_dt):
        raise ValueError("simulation and game control periods disagree")
    initial = sample_initial_state(random.Random(args.seed), config.raw["scenario"])
    ck = digest(args.checkpoint)
    policy = load_policy(args.checkpoint, expected_config=vehicle)
    if ck != digest(args.checkpoint):
        raise RuntimeError("checkpoint changed during loading")
    sources = ["ksp_env/batched.py", "ksp_env/tick_sync.py", "scripts/check_ksp_timing.py",
               "scripts/run_ksp_episode.py", "configs/mun_landing.toml", "configs/ksp_assets.toml",
               "simulator/configs/apollo.json"]
    sources.extend(["agent/src/mun_agent/policy.py", "agent/src/mun_agent/history.py",
                    "agent/src/mun_agent/imagination.py", "agent/src/mun_agent/interface.py"])
    plan = dict(seed=args.seed, asset=args.asset, checkpoint_sha256=ck, requested=asdict(initial),
                physics_dt_s=vehicle.physics_dt, control_dt_s=vehicle.control_dt,
                inputs={name: digest(ROOT / name) for name in sources})
    if not args.execute:
        print("Offline checks passed. No game connection.", json.dumps(plan))
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "plan.json", plan)
    return execute(args.out, config, asset, initial, policy, plan)


if __name__ == "__main__":
    raise SystemExit(main())

