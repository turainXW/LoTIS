#!/usr/bin/env python3
"""Compute Low/High Repair-Damage profiles for LoTIS, GLM risk, and ABC-3."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .common import (
    DEFAULT_RECORD_DIR,
    DEFAULT_RESULT_DIR,
    hash_fraction,
    lotis_scores,
    read_jsonl,
    write_csv,
)


DATA_FILES = (
    "metatool.jsonl",
    "stabletoolbench_api_select.jsonl",
    "bfcl_clean_prefix.jsonl",
)


def abc_score(row: dict[str, Any]) -> float:
    votes = [
        str(row["base_pred"]),
        str(row["abc_qwen2_5_3b_pred"]),
        str(row["abc_llama3_1_8b_pred"]),
    ]
    return 1.0 - max(Counter(votes).values()) / len(votes)


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    base_wrong = ~frame["base_correct"]
    base_right = frame["base_correct"]
    repair = base_wrong & frame["strong_correct"]
    damage = base_right & (~frame["strong_correct"])
    return {
        "n": len(frame),
        "base_error_rate": float(base_wrong.mean()),
        "repair_rate": float(repair.sum() / base_wrong.sum()) if base_wrong.any() else 0.0,
        "damage_rate": float(damage.sum() / base_right.sum()) if base_right.any() else 0.0,
        "repair_mass": float(repair.mean()),
        "damage_mass": float(damage.mean()),
        "net_mass": float(repair.mean() - damage.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_RESULT_DIR / "external_profiles"
    )
    args = parser.parse_args()
    rows = [
        row
        for name in DATA_FILES
        for row in read_jsonl(args.record_dir / name)
    ]
    all_indices = list(range(len(rows)))
    frame = pd.DataFrame(rows)
    frame["LoTIS"] = pd.Series(
        lotis_scores(rows, all_indices, all_indices)
    ).sort_index()
    frame["GLM-4.5-Air"] = frame["glm_air_risk"].astype(float)
    frame["ABC-3"] = [abc_score(row) for row in rows]
    frame["_tie"] = [
        hash_fraction(
            f"{source}:{sample_id}",
            "full-population-transition-profile",
        )
        for source, sample_id in zip(frame["source"], frame["sample_id"])
    ]

    source_rows: list[dict[str, Any]] = []
    for signal in ("LoTIS", "GLM-4.5-Air", "ABC-3"):
        for source, part in frame.groupby("source", sort=True):
            ordered = part.sort_values(
                [signal, "_tie", "sample_id"], kind="mergesort"
            )
            tail = max(1, int(0.20 * len(ordered)))
            for region, selected in (
                ("Low 20%", ordered.head(tail)),
                ("High 20%", ordered.tail(tail)),
            ):
                source_rows.append(
                    {"signal": signal, "source": source, "region": region, **metrics(selected)}
                )
    write_csv(args.output_dir / "external_score_source_profiles.csv", source_rows)

    pooled_rows: list[dict[str, Any]] = []
    for signal in ("LoTIS", "GLM-4.5-Air", "ABC-3"):
        ordered = frame.sort_values(
            [signal, "_tie", "source", "sample_id"], kind="mergesort"
        )
        bins = (
            pd.Series(range(len(ordered)), index=ordered.index) * 5 // len(ordered) + 1
        ).clip(upper=5)
        ordered = ordered.assign(_quintile=bins)
        for region, quintile in (("Low 20%", 1), ("High 20%", 5)):
            selected = ordered[ordered["_quintile"] == quintile]
            pooled_rows.append(
                {"signal": signal, "region": region, **metrics(selected)}
            )
    write_csv(args.output_dir / "external_score_pooled_profiles.csv", pooled_rows)
    print(args.output_dir)


if __name__ == "__main__":
    main()
