"""Run a single closed-loop KSP descent from a named save."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ksp_env import InfrastructureError, KSPEnv
from ksp_env.gym_bridge import KSPVectorEnv
from ksp_env.recorder import KSPRecorder


def run_episode(bridge, controller, *, save_name, max_steps, recorder=None, checkpoint=False):
    last_ut = None
    try:
        obs, info = bridge.reset(save_name=save_name)
        last_ut = info["reset_ut_s"]
        if recorder:
            recorder.start_episode(0, obs, info, contact=info["contact"])
        if hasattr(controller, "reset"):
            controller.reset()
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
        bridge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--save-name", required=True)
    parser.add_argument("--controller", choices=("zero", "scripted", "checkpoint"), default="zero")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--enable-reward", action="store_true")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--split", choices=("adaptation", "validation", "test"), default="validation")
    parser.add_argument("--max-steps", type=int, default=1000)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.controller == "checkpoint":
        if not args.checkpoint:
            parser.error("--controller checkpoint requires --checkpoint")
        from mun_agent.policy import load_policy
        controller = load_policy(args.checkpoint)
    elif args.controller == "scripted":
        from mun_lander.controller import ScriptedController
        controller = ScriptedController()
    else:
        def controller(obs):
            return (0., 0., 0., 0.)
    env = KSPEnv.from_config(args.config, enable_reward=True if args.enable_reward or args.record_dir else None)
    recorder = None
    if args.record_dir:
        recorder = KSPRecorder(args.record_dir, split=args.split, save_name=args.save_name,
                               craft="unverified", use_observed_craft=True)
    try:
        env.connect()
    except InfrastructureError as exc:
        if recorder:
            recorder.record_infrastructure_error(0, exc)
            recorder.finalize()
        env.close()
        raise
    result = run_episode(KSPVectorEnv(env), controller, save_name=args.save_name, max_steps=args.max_steps,
                         recorder=recorder, checkpoint=args.controller == "checkpoint")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
