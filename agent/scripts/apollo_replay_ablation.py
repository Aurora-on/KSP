"""Matched, simulator-only continuation experiment on the original Apollo S1 model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mun_lander import SimConfig

from mun_agent.collect import collect
from mun_agent.dataset import file_hash, load_dataset, save_dataset
from mun_agent.deterministic import load_deterministic
from mun_agent.deterministic_fit import EpisodeWindows
from mun_agent.deterministic_report import deterministic_report
from mun_agent.interface import dataset_config
from mun_agent.motion_diagnostics import motion_diagnostics
from mun_agent.replay import Replay


def save(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def collect_split(out, seed, episodes, *, random_only):
    replay, meta = collect(seed=seed, episodes=episodes, noise_levels=(0., .05, .1, .2),
                           random_fraction=1. if random_only else .05,
                           hard_fraction=0. if random_only else .60, config=SimConfig.load_default())
    # Simulator collections use the 'train' manifest namespace even when reserved for scoring.
    save_dataset(out, replay, meta)
    return load_dataset(out)


def random_windows(replay, meta, spec):
    rows = [(ep, row) for ep, row in zip(replay.episodes, meta["episode_provenance"], strict=True)
            if row["controller"] == "random"]
    if not rows:
        raise ValueError("no random training episodes")
    return EpisodeWindows(Replay([ep for ep, _ in rows]),
                          {"episode_provenance": [row for _, row in rows]}, spec, "cpu")


def sample_pair(common, extra, rng, extra_rng, plan):
    base = common.sample(rng, plan["batch"] - plan["extra"], plan["length"])
    add = extra.sample(extra_rng, plan["extra"], plan["length"])
    return tuple(torch.cat([a, b]) for a, b in zip(base, add, strict=True))


def train(model, common, extra, plan):
    rng, extra_rng = np.random.default_rng(plan["seed"]), np.random.default_rng(plan["seed"] + 1)
    params = [*model.dynamics.parameters(), *model.event.parameters()]
    lr = plan["learning_rate"]
    groups = [{"params": [*params, *model.diagnostic_reward.parameters()]},
              {"params": model.liftoff.parameters(), "lr": lr * .001}]
    params.extend(model.liftoff.parameters())
    optimizer = torch.optim.Adam(groups, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, plan["updates"])
    model.train()
    for step in range(1, plan["updates"] + 1):
        batch = sample_pair(common, extra, rng, extra_rng, plan)
        losses = model.losses(*batch)
        optimizer.zero_grad(set_to_none=True)
        sum(losses).backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(model.diagnostic_reward.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 250 == 0:
            print(step, *[round(float(x.detach()), 5) for x in losses], flush=True)
    model.eval()


def run(root, out):
    torch.set_num_threads(4)
    torch.manual_seed(31)
    vehicle = SimConfig.load_default()
    checkpoint = root / "wm" / "best.pt"
    _, ckpt = load_deterministic(checkpoint, expected_config=vehicle)
    spec = ckpt["interface_spec"]
    replay, meta = load_dataset(root / "train")
    dataset_config(meta, vehicle)
    if not ckpt["config"]["kinematic"] or meta["replay_sha256"] != ckpt["train_replay_sha256"]:
        raise ValueError("expected original kinematic S1 checkpoint and training data")
    plan = dict(parent_sha256=file_hash(checkpoint), parent_update=ckpt["updates"],
                train_sha256=meta["replay_sha256"], updates=1500, batch=192, extra=48,
                length=8, seed=31, learning_rate=.00005, extra_seed=121401, extra_episodes=100,
                eval_seeds=[121411, 121412, 121413], eval_episodes=50,
                variants=["frozen", "uniform", "repeat_random", "new_random"],
                selection="fixed final update, all arms, unchanged S1 gates")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "plan.json", plan)
    used = set()
    for split in ("train", "dev", "holdout", "prefill"):
        old = json.loads((root / split / "collection.json").read_text())
        used.update(old["reset_seeds"])
    panels = {}
    for key, seed, n in [("extra", plan["extra_seed"], plan["extra_episodes"]),
                         *((str(s), s, plan["eval_episodes"]) for s in plan["eval_seeds"])]:
        print("collect", key, n, flush=True)
        data, record = collect_split(out / key, seed, n, random_only=key == "extra")
        dataset_config(record, vehicle)
        seeds = set(record["reset_seeds"])
        if len(seeds) != n or used.intersection(seeds):
            raise ValueError("data split overlap")
        used.update(seeds)
        panels[key] = (data, record)
    save(out / "splits.json", {k: dict(replay=v["replay_sha256"], manifest=v["manifest"]["sha256"],
                                        transitions=v["env_steps"]) for k, (_, v) in panels.items()})
    common = EpisodeWindows(replay, meta, spec, "cpu")
    extras = {"uniform": common, "repeat_random": random_windows(replay, meta, spec),
              "new_random": random_windows(*panels.pop("extra"), spec)}
    log = {}
    for variant in plan["variants"]:
        model, _ = load_deterministic(checkpoint, expected_config=vehicle)
        print("starting", variant, flush=True)
        if variant != "frozen":
            train(model, common, extras[variant], plan)
            # Raw study parameters only. Do not promote a continuation to a production checkpoint.
            torch.save(model.state_dict(), out / f"{variant}.weights.pt")
        log[variant] = {}
        for panel, (data, record) in panels.items():
            rows = record["episode_provenance"]
            result = deterministic_report(model, data, spec, provenance=rows, train_mean=ckpt["train_mean"])
            result["breakdown"] = motion_diagnostics(model, data, spec, rows)
            save(out / f"{variant}-{panel}.json", result)
            metrics = {f"h{h}": result["horizons"][str(h)]["all"]["deterministic"] for h in (15, 32)}
            gates = result["gates"]
            log[variant][panel] = dict(**metrics, passed=result["acceptance"]["pass"],
                                       gates={k: gates[k]["pass"] for k in ("W1", "W2", "W4", "W5")},
                                       events=gates["W4"]["overall"]["hits"], returns=gates["W5"]["hits"])
            print(variant, panel, *(round(v["velocity_error_m_s"], 4) for v in metrics.values()),
                  log[variant][panel]["gates"], flush=True)
    save(out / "summary.json", log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
