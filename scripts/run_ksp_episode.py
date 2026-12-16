"""Run a single closed-loop KSP descent from a named save."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ksp_env import InfrastructureError, KSPEnv, load_config, sample_initial_state
from ksp_env.gym_bridge import KSPVectorEnv
from ksp_env.recorder import KSPRecorder


def apollo_profile(address=None, asset_name="apollo"):
    """Use the frozen task timing and a registered Apollo-family asset."""
    config = load_config(ROOT / "configs/mun_landing.toml")
    with (ROOT / "configs/ksp_assets.toml").open("rb") as stream:
        assets = tomllib.load(stream)
    try:
        asset = assets["base"][asset_name]
    except KeyError as exc:
        raise ValueError(f"unknown Apollo asset {asset_name!r}") from exc
    if assets["selected_base"] != "apollo" or config.raw["scenario"]["craft"] != "apollo_like":
        raise ValueError("Apollo is not the selected task craft")
    if (asset_name == "apollo" and config.raw["scenario"]["save_name"] != asset["save_name"]
            or config.raw["action"]["rcs_semantics"] != "normalized_input"):
        raise ValueError("The task profile must match the registered Apollo save and control convention")
    config.raw["scenario"]["save_name"] = asset["save_name"]
    config.raw["scenario"]["required_vessel_name"] = asset["vessel_name"]
    if address is not None:
        config = replace(config, address=address)
    return config, asset


def run_episode(bridge, controller, *, save_name, max_steps, recorder=None, checkpoint=False,
                initial_state=None):
    last_ut = None
    try:
        # Discard any prior prefix even if the bridge fails during reset.
        if hasattr(controller, "reset"):
            controller.reset()
        obs, info = bridge.reset(save_name=save_name, initial_state=initial_state)
        last_ut = info["reset_ut_s"]
        if recorder:
            recorder.start_episode(0, obs, info, contact=info["contact"])
        for step in range(1, max_steps + 1):
            action = controller(obs, contact=info["contact"]) if checkpoint else controller(obs)
            obs, reward, terminated, truncated, info = bridge.step(action)
            last_ut = info["ut_end_s"]
            if recorder:
                recorder.record_step(info["applied_action"], obs, reward, terminated, truncated, info["dt_s"], info)
            if terminated or truncated:
                if recorder:
                    recorder.finish_episode(info)
                    recorder.finalize()
                return {"status": info["status"], "steps": step, "in_target": info["in_target"]}
        raise RuntimeError("operator step limit reached before a physical outcome; no complete episode")
    except InfrastructureError as error:
        if recorder:
            recorder.record_infrastructure_error(0, error, last_valid_ut_s=last_ut)
            recorder.finalize()
        raise
    finally:
        try:
            bridge.close()
        finally:
            if checkpoint and hasattr(controller, "reset"):
                controller.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    profile = parser.add_mutually_exclusive_group(required=True)
    profile.add_argument("--config", help="use this adapter profile and an explicit save")
    profile.add_argument("--apollo", action="store_true", help="use a registered Apollo-family asset and 10 Hz task timing")
    parser.add_argument("--asset", default="apollo",
                        help="registered base asset name for --apollo (default: apollo)")
    parser.add_argument("--save-name", help="save in the active game (defaults to the Apollo asset save with --apollo)")
    parser.add_argument("--address", help="override the configured kRPC host")
    parser.add_argument("--initial-state-seed", type=int, help="request a reproducible randomized task start")
    parser.add_argument("--require-initial-envelope", action="store_true",
                        help="reject a named save outside the task envelope before the first command")
    parser.add_argument("--controller", choices=("zero", "scripted", "checkpoint"), default="zero")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--enable-reward", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--split", choices=("adaptation", "validation", "test"), default="validation")
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    enabled = True if args.enable_reward or args.record_dir else None
    if args.apollo:
        config, asset = apollo_profile(args.address, args.asset)
        env = KSPEnv(config, enable_reward=enabled)
        save_name = args.save_name or asset["save_name"]
    else:
        if args.asset != "apollo":
            parser.error("--asset requires --apollo")
        if not args.save_name:
            parser.error("--config requires --save-name")
        env = KSPEnv.from_config(args.config, enable_reward=enabled)
        if args.address:
            env.config = replace(env.config, address=args.address)
        save_name = args.save_name
    initial_state = None
    if args.initial_state_seed is not None:
        initial_state = sample_initial_state(random.Random(args.initial_state_seed), env.config.raw["scenario"])

    checkpoint_sha256 = None
    if args.controller == "checkpoint":
        if not args.checkpoint:
            parser.error("--controller checkpoint requires --checkpoint")
        from mun_agent.policy import load_policy
        if args.apollo:
            from mun_lander import SimConfig
            controller = load_policy(args.checkpoint, expected_config=SimConfig.load_default())
        else:
            controller = load_policy(args.checkpoint)
        with args.checkpoint.open("rb") as stream:
            checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    elif args.controller == "scripted":
        from mun_lander.controller import ScriptedController
        controller = ScriptedController()
    else:
        def controller(obs):
            return (0., 0., 0., 0.)
    recorder = None
    if args.record_dir:
        recorder = KSPRecorder(args.record_dir, split=args.split, save_name=save_name,
                               craft="unverified", use_observed_craft=True)
        recorder.metadata.update(controller=args.controller, checkpoint_sha256=checkpoint_sha256,
                                 initial_state_seed=args.initial_state_seed,
                                 profile=("apollo" if args.asset == "apollo" else f"apollo:{args.asset}")
                                 if args.apollo else args.config,
                                 require_initial_envelope=initial_state is not None or args.require_initial_envelope)
    try:
        env.connect()
    except InfrastructureError as exc:
        if recorder:
            recorder.record_infrastructure_error(0, exc)
            recorder.finalize()
        env.close()
        raise
    bridge = KSPVectorEnv(env, require_initial_envelope=args.require_initial_envelope or initial_state is not None)
    result = run_episode(bridge, controller, save_name=save_name, max_steps=args.max_steps,
                         recorder=recorder, checkpoint=args.controller == "checkpoint",
                         initial_state=initial_state)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
