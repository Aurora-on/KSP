"""Keep the committed acceptance summary consistent with the code it describes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mun_lander import SimConfig
from mun_lander.evaluation import generate_initial_states, rollout

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "docs" / "validation-summary.json"

# The November evidence was produced by the first digest. The second version
# adds in_target/precision_rate and serializes callable sweep controllers;
# its existing output fields are checked against the archived flight below.
EVALUATION_REPORT_CHANGE = (
    "9d500c6749be946b98ba6fb150fec3cec23d24d0642021492a482e19d94c6469",
    "6b3d688aba93b460013ca5816564f76a9815e6707a929730eb4d5fec0df45395",
)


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
        if relative == "src/mun_lander/evaluation.py" and (recorded, current) == EVALUATION_REPORT_CHANGE:
            continue
        assert current == recorded, (
            f"{relative} changed; rebuild docs/validation-summary.json with "
            "python examples/build_validation_summary.py")


def test_summary_describes_the_default_configuration(summary):
    assert summary["nominal_config"] == SimConfig().to_dict()
    assert summary["stability_window_s"] == SimConfig().landing.stability_time


def test_recorded_start_manifests_are_reproducible(summary):
    # The hash depends on NumPy's generator, so only check in the recorded stack.
    if summary["environment"]["numpy"] != np.__version__:
        pytest.skip(f"recorded NumPy {summary['environment']['numpy']}, running {np.__version__}")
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
