"""Fit the D response on airborne data and report open-loop development metrics.

Run from the project root with mun-agent installed. No game connection is made.
Pass the original training collections in their registered order. Do not reuse
the development data as an independent test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mun_agent.actuator_dynamics import ActuatorDynamics
from mun_agent.actuator_fit import AirborneSequences, evaluate, reference_scales, refine
from mun_agent.body_dynamics import BodyFrameModel
from mun_agent.dataset import file_hash, load_ksp_dataset
from mun_agent.identification import append_identification, load_identification
from mun_lander import SimConfig


def read_collections(paths, spec, seen, *, training):
    episodes, sources = [], []
    for path in paths:
        replay, meta = load_ksp_dataset(path)
        if training and meta["split"] == "test":
            raise ValueError("do not fit the response on test collections")
        digest = meta["replay_sha256"]
        if digest in seen:
            raise ValueError(f"repeated replay in training or development: {path}")
        seen.add(digest)
        episodes.extend(replay.episodes)
        sources.append({
            "path": str(path), "sha256": digest, "split": meta["split"],
            "collection": file_hash(path / "collection.json"), "episodes": len(replay.episodes),
        })
    return AirborneSequences.from_episodes(episodes, spec), sources


def run(args):
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint_hash = file_hash(args.checkpoint)
    record = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint_hash != file_hash(args.checkpoint):
        raise ValueError("checkpoint changed during loading")
    base = BodyFrameModel.from_training_checkpoint(record, SimConfig.load_default())
    spec = base.spec
    seed = record["provenance"]["seed"]
    seen = set()
    data, training = read_collections(args.train, spec, seen, training=True)
    dev, development = read_collections(args.development, spec, seen, training=False)
    # Preserve the same normalization in the base and expanded comparisons.
    scales = reference_scales(base, data)
    identification = None
    if getattr(args, "identification", None) is not None:
        clips, identification = load_identification(args.identification, spec)
        data = append_identification(data, clips)
    response = ActuatorDynamics(base, args.kind)
    data.initialize(response)
    before = evaluate(response, dev)
    log = refine(response, data, scales, seed=seed * 100 + 5, updates=args.updates,
                 batch_size=args.batch)
    after = evaluate(response, dev)
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / "response.pt"
    torch.save({
        "schema_version": 1, "base_sha256": checkpoint_hash, "kind": args.kind,
        "params": response.export_residual(),
    }, destination)
    # Ensure a reloaded response produces the complete reported metrics.
    fresh = ActuatorDynamics(base, args.kind)
    fresh.load_residual(torch.load(destination, map_location="cpu", weights_only=True)["params"])
    if evaluate(fresh, dev) != after:
        raise RuntimeError("serialized response does not reproduce evaluation")
    summary = {
        "base_checkpoint": str(args.checkpoint), "base_sha256": checkpoint_hash,
        "response_sha256": file_hash(destination), "kind": args.kind,
        "seed": seed, "sampling_seed": seed * 100 + 5,
        "updates": args.updates, "batch": args.batch, "torch": str(torch.__version__),
        "identification": identification,
        "training_collections": training, "development_collections": development,
        "training_lengths": data.lengths, "development_lengths": dev.lengths,
        "scales": {k: v.tolist() for k, v in scales.items()}, "training_trace": log,
        "development_initial": before, "development_refined": after,
    }
    with (args.output / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, allow_nan=False, indent=2)
        f.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="tagged D training checkpoint")
    parser.add_argument("--train", type=Path, action="append", required=True, help="one training directory")
    parser.add_argument("--development", type=Path, action="append", required=True,
                        help="one development directory for open-loop predictions")
    parser.add_argument("--identification", type=Path,
                        help="audited airborne clips, measurement split only, for the expanded fit")
    parser.add_argument("--kind", choices=ActuatorDynamics.KINDS, default="context")
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True, help="a new local output directory")
    result = run(parser.parse_args())
    print(json.dumps(result["development_refined"], indent=2))


if __name__ == "__main__":
    main()

