"""Fit the exploratory free-flight model and compare on new, shared simulator episodes."""
import argparse
import json
from pathlib import Path

import torch
from mun_lander import SimConfig

from apollo_replay_ablation import collect_split, save
from mun_agent.airborne import AirborneRegression
from mun_agent.dataset import file_hash, load_dataset
from mun_agent.deterministic import load_deterministic
from mun_agent.deterministic_fit import EpisodeWindows
from mun_agent.deterministic_report import deterministic_report
from mun_agent.interface import dataset_config
from mun_agent.motion_diagnostics import motion_diagnostics


def run(root, out):
    torch.set_num_threads(1)
    checkpoint = root / "wm" / "best.pt"
    vehicle = SimConfig.load_default()
    base, ckpt = load_deterministic(checkpoint, expected_config=vehicle)
    replay, meta = load_dataset(root / "train")
    dataset_config(meta, vehicle)
    if meta["replay_sha256"] != ckpt["train_replay_sha256"]:
        raise ValueError("expected S1 training replay")
    features = EpisodeWindows(replay, meta, base.spec, "cpu")
    model = AirborneRegression.fit(base, features).eval()
    panels = [(121421, 50, False), (121422, 50, False), (121423, 50, False), (121424, 100, True)]
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", dict(parent_sha256=file_hash(checkpoint), replay_sha256=meta["replay_sha256"],
                                 source_sha256=file_hash(Path(__file__).parents[1] / "src/mun_agent/airborne.py"),
                                 selection="no hyperparameter search, unchanged S1 gates on mixed panels",
                                 panels=panels, angular=model.angular.tolist(), burn=model.burn.tolist(),
                                 translation=model.translation.tolist()))
    seen = set()
    for split in ("train", "dev", "holdout", "prefill"):
        seen.update(json.loads((root / split / "collection.json").read_text())["reset_seeds"])
    results = {}
    for seed, n, stress in panels:
        data, info = collect_split(out / str(seed), seed, n, random_only=stress)
        dataset_config(info, vehicle)
        seeds = set(info["reset_seeds"])
        if len(seeds) != n or seen.intersection(seeds):
            raise ValueError("initial state overlap")
        seen.update(seeds)
        results[seed] = {}
        for label, candidate in (("frozen", base), ("airborne", model)):
            rows = info["episode_provenance"]
            report = deterministic_report(candidate, data, base.spec, provenance=rows,
                                          train_mean=ckpt["train_mean"])
            report.update(replay_sha256=info["replay_sha256"], stress_only=stress,
                          breakdown=motion_diagnostics(candidate, data, base.spec, rows))
            save(out / f"{label}-{seed}.json", report)
            gates = report["gates"]
            summary = dict(metrics={h: v["all"]["deterministic"] for h, v in report["horizons"].items()},
                           gates={k: gates[k]["pass"] for k in ("W1", "W2", "W4", "W5")},
                           events=gates["W4"]["overall"]["hits"], returns=gates["W5"]["hits"],
                           stress_only=stress, passed=report["acceptance"]["pass"] if not stress else None)
            results[seed][label] = summary
            print(seed, label, *(round(summary["metrics"][h]["velocity_error_m_s"], 5) for h in ("15", "32")),
                  summary["gates"], summary["events"], summary["returns"], flush=True)
    save(out / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
