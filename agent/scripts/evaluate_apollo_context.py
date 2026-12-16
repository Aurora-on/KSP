"""Offline open-loop A1 comparisons on a manifest of archived Apollo KSP collections."""
import argparse
import json
from pathlib import Path

import torch
from mun_lander import SimConfig

from mun_agent.airborne import AirborneRegression
from mun_agent.dataset import file_hash, load_ksp_dataset
from mun_agent.deterministic import DeterministicModel
from mun_agent.deterministic_fit import EpisodeWindows
from mun_agent.interface import episode_features, to_internal_action, validate_deterministic_spec
from mun_agent.replay import Replay


def load_collections(entries, seen):
    episodes, provenance = [], []
    for entry in entries:
        path = Path(entry["path"])
        if file_hash(path / "collection.json") != entry["collection_sha256"]:
            raise ValueError("collection metadata checksum mismatch")
        replay, record = load_ksp_dataset(path)
        digest = record["replay_sha256"]
        if digest != entry["replay_sha256"] or not replay.episodes or digest in seen:
            raise ValueError("empty, repeated or mismatched replay")
        seen.add(digest)
        episodes.extend(replay.episodes)
        provenance.extend(record["episode_provenance"])
    if not episodes:
        raise ValueError("empty collection group")
    return Replay(episodes), {"episode_provenance": provenance}


@torch.inference_mode()
def score(model, replay):
    """All origins weighted equally, including contact and terminal windows."""
    spec = model.spec
    results = {15: [], 32: []}
    for index, ep in enumerate(replay.episodes):
        x = torch.as_tensor(episode_features(ep.obs, spec, contact=ep.contact))
        a = torch.as_tensor(to_internal_action(ep.action))
        context = model.context_history(x, a)
        baseline = fixed = adaptive = x[:-1]
        for h in range(1, min(len(ep), max(results)) + 1):
            controls = a[h - 1:]
            n = len(controls)
            baseline = model.base.advance(baseline[:n], controls)
            fixed = model.advance(fixed[:n], controls)
            adaptive = model.advance_conditioned(adaptive[:n], controls, context[:n])
            if h not in results:
                continue
            row = {"episode": index, "n": n}
            for name, pred in [("A1", baseline), ("Torque", fixed), ("History", adaptive)]:
                row[name] = {}
                for field, start in (("position", 0), ("velocity", 3)):
                    diff = (pred[:, start:start+3] - x[h:, start:start+3]) * spec["scales"][field]
                    row[name][field] = float(diff.double().norm(dim=1).mean())
            results[h].append(row)
    table = {}
    for h, rows in results.items():
        n = sum(r["n"] for r in rows)
        if not n:
            raise ValueError(f"no {h}-step windows")
        table[h] = dict(n=n, episodes=rows)
        for name in ("A1", "Torque", "History"):
            table[h][name] = {k: sum(r["n"] * r[name][k] for r in rows) / n
                              for k in ("position", "velocity")}
    return table


def run(manifest):
    record = json.loads(manifest.read_text())
    if file_hash(Path(record["checkpoint"])) != record["checkpoint_sha256"]:
        raise ValueError("A1 checkpoint checksum mismatch")
    saved = torch.load(record["checkpoint"], weights_only=True, map_location="cpu")
    spec = saved["interface_spec"]
    validate_deterministic_spec(spec, SimConfig.load_default())
    base = DeterministicModel(spec, kinematic=True, contact_margin=True)
    base.load_state_dict(saved["world_model"])
    seen = set()
    train, meta = load_collections(record["fit"], seen)
    windows = EpisodeWindows(train, meta, spec, "cpu")
    model = AirborneRegression.fit(base, windows, torque_bias=True).eval()
    results = {}
    for name, entries in record["evaluation"].items():
        replay, _ = load_collections(entries, seen)
        results[name] = score(model, replay)
    return dict(manifest_sha256=file_hash(manifest), fit_episodes=len(train.episodes),
                parameters={k: getattr(model, k).tolist() for k in ("angular", "translation", "burn")},
                scores=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.manifest)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
