"""Audit the frozen Apollo simulator model on development or verify a recorded holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mun_lander import SimConfig

from mun_agent.dataset import file_hash, load_dataset
from mun_agent.deterministic import load_deterministic
from mun_agent.interface import dataset_config
from mun_agent.motion_diagnostics import motion_diagnostics


def diagnose(root, split):
    vehicle = SimConfig.load_default()
    path = root / "wm" / "best.pt"
    model, ckpt = load_deterministic(path, expected_config=vehicle)
    replay, data = load_dataset(root / split)
    dataset_config(data, vehicle)
    digest = file_hash(path)
    if split == "dev":
        if (data["replay_sha256"] != ckpt["dev_replay_sha256"] or
                data["manifest"]["sha256"] != ckpt["dev_manifest_sha256"]):
            raise ValueError("development data differ from the checkpoint's selection data")
    elif split == "holdout":
        recorded = json.loads((root / "wm-heldout" / "heldout.json").read_text())
        seen = set(ckpt["train_reset_seeds"]) | set(ckpt["dev_reset_seeds"])
        if (seen.intersection(data["reset_seeds"]) or digest != recorded["checkpoint_sha256"] or
                data["replay_sha256"] != recorded["replay_sha256"] or
                data["manifest"]["sha256"] != recorded["dataset_manifest_sha256"]):
            raise ValueError("expected the original disjoint S1 holdout and checkpoint")
    else:
        raise ValueError("expected dev or holdout")
    tables = motion_diagnostics(model, replay, ckpt["interface_spec"], data["episode_provenance"])
    for h, table in tables.items():
        if not table:
            raise ValueError(f"no complete {h}-step windows")
        if split == "holdout":
            for axis, label, subset in [("all", "pooled", "all"), ("altitude", "below_10m", "near_ground")]:
                source = recorded["horizons"][h][subset]["deterministic"]
                computed = table[axis][label]
                for k, expected in source.items():
                    if not np.isclose(computed[k], expected, rtol=1e-5, atol=1e-6):
                        raise ValueError(f"failed to reproduce S1 {h} {subset} {k}")
    return dict(split=split, checkpoint_sha256=digest, replay_sha256=data["replay_sha256"],
                episodes=len(replay.episodes), update=ckpt["updates"], horizons=tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = diagnose(args.root, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
