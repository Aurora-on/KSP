#!/usr/bin/env python3
"""Summarize leg/contact calibration from a tick-level task episode report.

The input is a report produced by ``scripts/probe_task_episode.py`` with
``--record-ticks``. The script derives the unclamped contact-patch clearance,
first-contact timing, grounded-leg/landed lag, rebound and recontact events.
It is an analysis tool; it does not control KSP.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


CONTACT_SITUATIONS = frozenset({"landed", "splashed"})


def _clearance(sample: dict[str, Any]) -> float:
    return float(sample["surface_altitude_m"]) - float(
        sample.get("contact_clearance_offset_m", 0.0)
    )


def _contact(sample: dict[str, Any]) -> bool:
    return (
        _clearance(sample) <= 0.0
        or sample.get("situation") in CONTACT_SITUATIONS
        or int(sample.get("grounded_legs", 0)) > 0
    )


def _sample_summary(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        "ut_s": sample.get("ut_s"),
        "clearance_m": _clearance(sample),
        "surface_altitude_m": sample.get("surface_altitude_m"),
        "contact_clearance_offset_m": sample.get("contact_clearance_offset_m"),
        "speed_m_s": sample.get("speed_m_s"),
        "vertical_speed_m_s": (
            sample.get("velocity_m_s", [None, None, None])[2]
            if sample.get("velocity_m_s") is not None
            else None
        ),
        "situation": sample.get("situation"),
        "grounded_legs": sample.get("grounded_legs"),
        "leg_count": sample.get("leg_count"),
        "broken_legs": sample.get("broken_legs"),
        "part_count": sample.get("part_count"),
        "contact": _contact(sample),
    }


def analyze(report: dict[str, Any]) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    for record in report.get("records", []):
        samples.extend(record.get("tick_samples") or [])
    if not samples:
        raise ValueError("report has no tick_samples; rerun with --record-ticks")

    offsets = [
        float(sample["contact_clearance_offset_m"])
        for sample in samples
        if sample.get("contact_clearance_offset_m") is not None
    ]
    contacts = [_contact(sample) for sample in samples]
    first_contact = next(
        (index for index, contact in enumerate(contacts) if contact), None
    )
    first_clearance = next(
        (index for index, sample in enumerate(samples) if _clearance(sample) <= 0.0),
        None,
    )
    first_grounded = next(
        (
            index
            for index, sample in enumerate(samples)
            if int(sample.get("grounded_legs", 0)) > 0
        ),
        None,
    )
    first_landed = next(
        (
            index
            for index, sample in enumerate(samples)
            if sample.get("situation") in CONTACT_SITUATIONS
        ),
        None,
    )

    result: dict[str, Any] = {
        "tick_count": len(samples),
        "ut_start_s": samples[0].get("ut_s"),
        "ut_end_s": samples[-1].get("ut_s"),
        "contact_offset_m": {
            "min": min(offsets) if offsets else None,
            "max": max(offsets) if offsets else None,
            "mean": sum(offsets) / len(offsets) if offsets else None,
        },
        "first_contact": None,
        "first_clearance_crossing": None,
        "first_grounded_leg": None,
        "first_landed_situation": None,
        "delays": {},
        "recontact_count": 0,
        "max_rebound_clearance_m": None,
        "max_rebound_vertical_speed_m_s": None,
        "grounded_legs_peak": max(
            (int(sample.get("grounded_legs", 0)) for sample in samples), default=0
        ),
        "leg_count_min": min(
            (int(sample["leg_count"]) for sample in samples if sample.get("leg_count") is not None),
            default=None,
        ),
        "part_count_min": min(
            (int(sample["part_count"]) for sample in samples if sample.get("part_count") is not None),
            default=None,
        ),
        "broken_legs_max": max(
            (int(sample.get("broken_legs", 0)) for sample in samples), default=0
        ),
    }

    if first_clearance is not None:
        result["first_clearance_crossing"] = {
            **_sample_summary(samples[first_clearance]),
            "sample_index": first_clearance,
        }
    if first_grounded is not None:
        result["first_grounded_leg"] = {
            **_sample_summary(samples[first_grounded]),
            "sample_index": first_grounded,
        }
    if first_landed is not None:
        result["first_landed_situation"] = {
            **_sample_summary(samples[first_landed]),
            "sample_index": first_landed,
        }

    if first_contact is not None:
        previous = next(
            (
                sample
                for sample in reversed(samples[:first_contact])
                if not _contact(sample)
            ),
            None,
        )
        result["first_contact"] = {
            **_sample_summary(samples[first_contact]),
            "sample_index": first_contact,
            "preimpact": _sample_summary(previous) if previous is not None else None,
        }
        reference = first_clearance if first_clearance is not None else first_contact
        result["delays"] = {
            "reference": (
                "clearance_crossing"
                if first_clearance is not None
                else "contact_signal"
            ),
            **{
                name: (
                    None
                    if index is None
                    else {
                        "ticks": index - reference,
                        "ut_s": float(samples[index]["ut_s"])
                        - float(samples[reference]["ut_s"]),
                    }
                )
                for name, index in (
                    ("contact_signal", first_contact),
                    ("grounded_leg", first_grounded),
                    ("landed_situation", first_landed),
                )
            },
        }

        recontacts = 0
        saw_contact = True
        for index in range(first_contact + 1, len(contacts)):
            if not contacts[index]:
                saw_contact = False
            elif not saw_contact:
                recontacts += 1
                saw_contact = True
        result["recontact_count"] = recontacts

        rebound = [
            sample
            for sample in samples[first_contact + 1 :]
            if not _contact(sample) and _clearance(sample) > 0.0
        ]
        if rebound:
            highest = max(rebound, key=_clearance)
            fastest = max(
                rebound,
                key=lambda sample: abs(float(sample.get("velocity_m_s", [0, 0, 0])[2])),
            )
            result["max_rebound_clearance_m"] = _clearance(highest)
            result["max_rebound_vertical_speed_m_s"] = float(
                fastest.get("velocity_m_s", [0.0, 0.0, 0.0])[2]
            )

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    summary = analyze(report)
    encoded = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        print(f"JSON report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
