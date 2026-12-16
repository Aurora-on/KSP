"""Offline, differentiable descent training inside one or more frozen D models.

Each --member supplies a D checkpoint and its fitted actuator response. Repeat
the flag in the desired cycling order. The saved policy contains only the
standard actor and its interface.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from mun_lander import SimConfig
from mun_lander.evaluation import generate_initial_states

from mun_agent.actuator_dynamics import ActuatorDynamics
from mun_agent.body_dynamics import BodyFrameModel
from mun_agent.dataset import file_hash
from mun_agent.descent_fit import DescentLoss, descent_loss, reset_batch
from mun_agent.policy import load_policy, policy_checkpoint


def load_member(path, response, config):
    base_hash, response_hash = file_hash(path), file_hash(response)
    data = torch.load(response, map_location="cpu", weights_only=True)
    if data.get("schema_version", 1) != 1:
        raise ValueError("unsupported response record")
    # Older experiment snapshots used 'base' for the same training digest.
    if data.get("base_sha256", data.get("base")) != base_hash:
        raise ValueError(f"response does not belong to {path}")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if file_hash(path) != base_hash or file_hash(response) != response_hash:
        raise ValueError("model files changed during loading")
    original = BodyFrameModel.from_training_checkpoint(record, config)
    model = ActuatorDynamics(original, data["kind"])
    model.load_residual(data["params"]).eval().requires_grad_(False)
    return model, {"base": str(path), "base_sha256": base_hash,
                   "response": str(response), "response_sha256": response_hash}


def save_policy(path, actor, spec, config):
    with path.open("xb") as stream:
        torch.save(policy_checkpoint(actor, spec), stream)
    recovered = load_policy(path, expected_config=config).actor.state_dict()
    if not all(torch.equal(recovered[k], v) and torch.isfinite(v).all() for k, v in actor.state_dict().items()):
        raise RuntimeError("exported actor does not match the trained weights")
    return file_hash(path)


def run(args):
    if not args.member or min(args.updates, args.batch, args.save_every) < 1:
        raise ValueError("supply at least one member and positive update, batch and saving intervals")
    if not math.isfinite(args.lr) or args.lr <= 0.:
        raise ValueError("learning rate must be finite and positive")
    if args.cut < 0 or (args.alternate and not args.cut):
        raise ValueError("alternating truncation requires a positive cut")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    config = SimConfig.load_default()
    initial_hash = file_hash(args.initial_policy)
    initial = load_policy(args.initial_policy, expected_config=config)
    if initial_hash != file_hash(args.initial_policy):
        raise ValueError("initial policy changed during loading")
    ref = initial.actor.eval().requires_grad_(False)
    actor = copy.deepcopy(ref).train().requires_grad_(True)
    models, sources = zip(*(load_member(base, response, config) for base, response in args.member))
    if any(m.spec != initial.spec for m in models):
        raise ValueError("policy and dynamics must share the observation and action contract")
    starts = generate_initial_states(config, args.updates * args.batch, args.reset_seed, "train")
    state, history = reset_batch(starts["starts"], initial.spec)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.updates, eta_min=args.lr * .1)
    plan = {
        "initial_policy": str(args.initial_policy), "initial_sha256": initial_hash,
        "members": sources, "torch": str(torch.__version__), "reset_seed": args.reset_seed,
        "training_starts_sha256": starts["sha256"], "updates": args.updates, "batch": args.batch,
        "learning_rate": args.lr, "max_steps": args.max_steps, "cut": args.cut,
        "alternate": args.alternate, "quadratic_distance": args.quadratic,
        "process_weight": args.process_weight, "anchor_weight": args.anchor_weight,
    }
    outputs = {}
    log = []
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "plan.json").write_text(json.dumps(plan, allow_nan=False, indent=2) + "\n")
    for it in range(args.updates):
        member = it % len(models)
        truncate = args.cut if not args.alternate or (it // len(models)) % 2 else 0
        settings = DescentLoss(max_steps=args.max_steps, truncate_every=truncate,
                               quadratic_distance=args.quadratic, process_weight=args.process_weight,
                               anchor_weight=args.anchor_weight)
        idx = slice(it * args.batch, (it + 1) * args.batch)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = descent_loss(models[member], state[idx], history[idx], actor, ref, settings)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite trajectory objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_value_(actor.parameters(), .1)
        optimizer.step()
        schedule.step()
        log.append({"step": it + 1, "member": member, "truncate_every": truncate,
                    "loss": loss.item(), "gradient_norm": norm.item(), **stats})
        if (it + 1) % args.save_every == 0 or it + 1 == args.updates:
            path = args.output / f"u{it + 1}.pt"
            outputs[path.name] = save_policy(path, actor, initial.spec, config)
            print(json.dumps(log[-1], allow_nan=False), flush=True)
    summary = {"plan": file_hash(args.output / "plan.json"), "policies": outputs, "trace": log}
    (args.output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-policy", type=Path, required=True)
    parser.add_argument("--member", type=Path, action="append", nargs=2, required=True,
                        metavar=("D_CHECKPOINT", "RESPONSE"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--reset-seed", type=int, default=2612147)
    parser.add_argument("--max-steps", type=int, default=480)
    parser.add_argument("--lr", type=float, default=.00002)
    parser.add_argument("--cut", type=int, default=0, help="0 backpropagates through the full descent")
    parser.add_argument("--alternate", action="store_true", help="alternate full and cut passes over members")
    parser.add_argument("--quadratic", action="store_true", help="use squared first-contact distance in training")
    parser.add_argument("--process-weight", type=float, default=.5)
    parser.add_argument("--anchor-weight", type=float, default=25.)
    parser.add_argument("--save-every", type=int, default=10)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

