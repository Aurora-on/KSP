"""Keep the committed acceptance summary consistent with the code it describes."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pytest

from mun_lander import SimConfig
from mun_lander.evaluation import generate_initial_states, rollout

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "docs" / "validation-summary.json"

@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def test_summary_schema_and_sources_are_current(summary):
    assert summary["schema_version"] == 2
    assert summary["source_sha256"], "summary must record source hashes"
    for relative, recorded in summary["source_sha256"].items():
        source = ROOT / relative
        assert source.is_file(), f"summary references missing source {relative}"
        current = hashlib.sha256(source.read_bytes()).hexdigest()
        assert current == recorded, (
            f"{relative} changed; rebuild docs/validation-summary.json with "
            "python examples/build_validation_summary.py")


def test_summary_describes_the_legacy_pilot_configuration(summary):
    # This summary explicitly selects the pilot configuration for historical comparison.
    assert summary["nominal_config"] == SimConfig().to_dict()
    assert summary["stability_window_s"] == SimConfig().landing.stability_time


def test_recorded_start_manifests_are_reproducible(summary):
    # The independent fixed-flight numerical regression below also runs across platforms.
    stack = {"numpy": np.__version__, "system": platform.system(), "machine": platform.machine()}
    if any(summary["environment"][key] != value for key, value in stack.items()):
        pytest.skip(f"exact manifest hashes require {summary['environment']}; running {stack}")
    config = SimConfig.from_dict(summary["nominal_config"])
    for key, spec in summary["starts"].items():
        manifest = generate_initial_states(config, spec["count"], spec["root_seed"], spec["split"])
        assert manifest["sha256"] == spec["sha256"], key


def test_archived_demo_remains_numerically_identical(summary):
    # Rebuild the same fixed start used by examples/build_validation_summary.py.
    result, _ = rollout(SimConfig.from_dict(summary["nominal_config"]), seed=7)
    for key, expected in summary["demo"].items():
        if isinstance(expected, (str, bool, int)):
            assert result[key] == expected, key
        else:
            # Also compares every component of the two recorded touchdown dictionaries.
            assert result[key] == pytest.approx(expected, abs=1e-8, rel=1e-8), key
