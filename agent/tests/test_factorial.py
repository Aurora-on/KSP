"""Exercise all four actual optimizer paths against the same frozen target data."""
import json
from unittest.mock import patch

import pytest
import torch

from mun_agent.dataset import file_hash
from mun_agent.factorial import Settings, prepare, read_freeze, run, verify


@pytest.mark.parametrize("backend", ["simulator", "mock_ksp"])
def test_factorial_freeze_updates_selection_and_checkpoint_replay(tmp_path, backend):
    torch.set_num_threads(1)
    frozen, output = tmp_path / "data", tmp_path / "training"
    digest = prepare(frozen, episodes=2, eval_episodes=1, target_backend=backend)
    settings = Settings(rounds=1, updates_per_round=1, pretrain_updates=1, width=8, batch=4, horizon=2)
    with patch.object(torch.optim.Adam, "step", autospec=True, side_effect=torch.optim.Adam.step) as steps:
        result = run(frozen, output, freeze_sha256=digest, seeds=[17], settings=settings)
    assert steps.call_count == 2 + 4 * 3  # shared source model and clone, then each group's model, actor and critic
    rows = {row["group"]: row for row in result["groups"]}
    assert set(rows) == {"A", "B", "C", "D"}
    for key in ["target_replay_sha256", "target_training_transitions", "retained_target_train_transitions",
                "validation_starts_sha256", "test_starts_sha256"]:
        assert len({r[key] for r in rows.values()}) == 1
    for row in rows.values():
        assert row["target_actor_updates"] == row["target_model_updates"] == row["target_critic_updates"] == 1
        assert row["real_ksp_transitions"] == 0
        assert row["backend_source"] == backend
        assert row["actor_before"] != row["actor_after"]
        assert row["model_before"] != row["model_after"]
        assert row["critic_before"] != row["critic_after"]
        assert row["test_starts_sha256"] != row["validation_starts_sha256"]
    for first, second in [("A", "B"), ("C", "D")]:
        for k in ("actor_before", "critic_before", "model_before", "model_after", "source_sim_transitions"):
            assert rows[first][k] == rows[second][k]
        assert rows[first]["imagined_transitions"] == 0
        assert rows[second]["imagined_transitions"] == 8
        assert rows[first]["actor_after"] != rows[second]["actor_after"]
    assert rows["A"]["actor_before"] != rows["C"]["actor_before"]
    assert rows["A"]["source_sim_transitions"] == 0 < rows["C"]["source_sim_transitions"]
    assert rows["A"]["pretrain_actor_updates"] == 0 < rows["C"]["pretrain_actor_updates"]
    if backend == "mock_ksp":
        assert rows["A"]["retained_target_train_transitions"] + 1 == rows["A"]["target_training_transitions"]
        assert rows["A"]["evaluation_errors"] == {"reset_failure": 3}  # zero-shot, round 1, locked test
    verified = verify(frozen, output, digest)
    assert len(verified) == 4
    for item in verified:
        assert item["checkpoint_sha256"] == file_hash(output / "17" / item["group"] / "selected.pt")
    with pytest.raises(ValueError, match="receipt SHA"):
        read_freeze(frozen, "invalid")
    target = frozen / "adaptation" / "collection.json"
    metadata = json.loads(target.read_text())
    metadata["changed"] = True
    target.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_freeze(frozen, digest)
    manifest = frozen / "freeze.json"
    receipt = json.loads(manifest.read_text())
    del receipt["files"]["adaptation/collection.json"]
    manifest.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="inventory"):
        read_freeze(frozen, file_hash(manifest))
