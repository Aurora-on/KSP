"""CLI entry point for yaw-equivariant body-frame actuator residual world-model adaptation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mun_agent.adapt import initialize_models
from mun_agent.body_residual import (
    BodyResidualAdaptConfig,
    BodyResidualFitConfig,
    adapt_policy_body_residual,
    fit_body_residual,
)
from mun_agent.dataset import file_hash, load_dataset, load_ksp_dataset
from mun_agent.deterministic_fit import EpisodeWindows
from mun_agent.policy import policy_checkpoint
from mun_agent.replay import Replay


def load_ksp_collections(paths: list[Path]) -> tuple[Replay, dict]:
    episodes = []
    provenance = []
    sources = []
    for path in paths:
        rep, meta = load_ksp_dataset(path)
        sources.append(
            {
                "dir": str(path),
                "episodes": len(rep.episodes),
                "transitions": int(rep.transitions),
                "replay_sha256": file_hash(path / "replay.npz"),
                "collection_sha256": file_hash(path / "collection.json"),
            }
        )
        episodes.extend(rep.episodes)
        provenance.extend(meta["episode_provenance"])
    return Replay(episodes), {
        "episode_provenance": provenance,
        "sources": sources,
        "total_episodes": len(episodes),
        "total_transitions": int(sum(len(ep) for ep in episodes)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Full S3 training checkpoint (best.pt)")
    parser.add_argument("--source-prefill", type=Path, required=True, help="Simulator source prefill replay dir")
    parser.add_argument(
        "--ksp-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more frozen KSPRecorder collection directories for target adaptation",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--fit-updates", type=int, default=400)
    parser.add_argument("--fit-lr", type=float, default=3e-3)
    parser.add_argument("--adapt-updates", type=int, default=50)
    parser.add_argument("--actor-lr", type=float, default=5e-5)
    parser.add_argument("--source-fraction", type=float, default=0.5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)

    torch.set_num_threads(args.cpu_threads)
    args.out.mkdir(parents=True, exist_ok=True)

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    spec = saved["interface_spec"]
    _, _, base_wm = initialize_models(saved)

    source_replay, source_meta = load_dataset(args.source_prefill)
    target_replay, target_meta = load_ksp_collections(args.ksp_dirs)
    source_windows = EpisodeWindows(source_replay, source_meta, spec, "cpu")
    target_windows = EpisodeWindows(target_replay, target_meta, spec, "cpu")

    fit_cfg = BodyResidualFitConfig(updates=args.fit_updates, lr=args.fit_lr, seed=args.seed)
    wm_res, fit_metrics = fit_body_residual(base_wm, target_windows, fit_cfg)

    adapt_cfg = BodyResidualAdaptConfig(
        updates=args.adapt_updates,
        actor_lr=args.actor_lr,
        source_fraction=args.source_fraction,
        seed=args.seed,
    )
    policy, _, adapt_metrics, _ = adapt_policy_body_residual(
        saved, wm_res, source_windows, source_meta, target_windows, target_meta, adapt_cfg
    )

    policy_path = args.out / "policy.pt"
    torch.save(policy_checkpoint(policy.actor.eval(), spec), policy_path)
    wm_path = args.out / "body_residual_wm.pt"
    torch.save({"interface_spec": spec, "parameters": wm_res.parameters_dict()}, wm_path)

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "source_prefill_sha256": source_meta["replay_sha256"],
        "target_ksp": {
            "total_episodes": target_meta["total_episodes"],
            "total_transitions": target_meta["total_transitions"],
            "sources": target_meta["sources"],
        },
        "fit": fit_metrics,
        "adapt": adapt_metrics,
        "exported_policy": str(policy_path),
        "exported_policy_sha256": file_hash(policy_path),
        "exported_residual_wm": str(wm_path),
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
