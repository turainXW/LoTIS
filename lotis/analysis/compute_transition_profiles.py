#!/usr/bin/env python3
"""Compute ROC-AUC, quintile curves, and Low/High transition profiles."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    DEFAULT_RECORD_DIR,
    DEFAULT_RESULT_DIR,
    hash_fraction,
    percentile_rank,
    write_csv,
)


FEATURE_COLUMNS = {
    "candidate_entropy": "H_tool_norm",
    "top1_uncertainty": "one_minus_P_top1",
    "margin_ambiguity": "neg_margin",
    "vocabulary_entropy": "H_vocab",
}


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def equal_count_bins(frame: pd.DataFrame, groups: list[str], score: str) -> pd.Series:
    result = pd.Series(index=frame.index, dtype="int64")
    group_key: str | list[str] = groups[0] if len(groups) == 1 else groups
    for _, indices in frame.groupby(group_key, sort=False).groups.items():
        ordered = frame.loc[indices].sort_values(
            [score, "_tie", "source", "sample_id"], kind="mergesort"
        ).index.to_numpy()
        bins = np.floor(np.arange(len(ordered)) * 5 / len(ordered)).astype(int) + 1
        bins = np.minimum(bins, 5)
        result.loc[ordered] = bins
    return result.astype(int)


def transition_metrics(frame: pd.DataFrame) -> dict[str, float]:
    count = len(frame)
    base_wrong = ~frame["base_correct"]
    base_right = frame["base_correct"]
    repair = base_wrong & frame["strong_correct"]
    damage = base_right & (~frame["strong_correct"])
    repair_count = int(repair.sum())
    damage_count = int(damage.sum())
    return {
        "n": count,
        "base_error_rate": float(base_wrong.mean()),
        "repair_rate": repair_count / int(base_wrong.sum()) if base_wrong.any() else 0.0,
        "damage_rate": damage_count / int(base_right.sum()) if base_right.any() else 0.0,
        "repair_mass": repair_count / count,
        "damage_mass": damage_count / count,
        "net_mass": (repair_count - damage_count) / count,
        "repair_count": repair_count,
        "damage_count": damage_count,
    }


def roc_auc(target: pd.Series, score: pd.Series) -> float:
    """Mann-Whitney form of ROC-AUC with average ranks for ties."""
    labels = target.astype(int).to_numpy()
    ranks = score.rank(method="average").to_numpy(dtype=float)
    positives = labels == 1
    n_positive = int(positives.sum())
    n_negative = len(labels) - n_positive
    if not n_positive or not n_negative:
        return float("nan")
    rank_sum = float(ranks[positives].sum())
    return (
        rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RECORD_DIR / "all_model_transition_records.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_RESULT_DIR / "transition_profiles"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.input)
    frame["base_correct"] = frame["base_correct"].map(as_bool)
    frame["strong_correct"] = frame["strong_correct"].map(as_bool)
    frame["strong_model"] = frame["verifier"].replace(
        {"DeepSeek-chat": "DeepSeek-V4-Flash", "Qwen3.5-35B-A3B": "Qwen3.5-35B-A3B"}
    )

    decision_columns = ["base_model", "source", "sample_id"]
    decisions = frame.drop_duplicates(decision_columns).copy()
    decisions["_tie"] = [
        hash_fraction(
            f"{source}:{sample_id}",
            "full-population-transition-profile",
        )
        for source, sample_id in zip(decisions["source"], decisions["sample_id"])
    ]
    for _, indices in decisions.groupby("base_model", sort=False).groups.items():
        for output_name, input_name in FEATURE_COLUMNS.items():
            reference = sorted(
                float(value)
                for value in decisions.loc[indices, input_name]
                if np.isfinite(float(value))
            )
            decisions.loc[indices, f"{output_name}_rank"] = [
                percentile_rank(float(value), reference)
                for value in decisions.loc[indices, input_name]
            ]
    rank_columns = [f"{name}_rank" for name in FEATURE_COLUMNS]
    decisions["lotis"] = decisions[rank_columns].mean(axis=1)
    decisions["quintile"] = equal_count_bins(decisions, ["base_model"], "lotis")
    rank_lookup = decisions.set_index(decision_columns)[
        rank_columns + ["lotis", "quintile", "_tie"]
    ]
    frame = frame.join(rank_lookup, on=decision_columns)

    auc_rows: list[dict[str, Any]] = []
    for (base_model, source), part in decisions.groupby(["base_model", "source"]):
        target = (~part["base_correct"]).astype(int)
        row: dict[str, Any] = {
            "base_model": base_model,
            "source": source,
            "n": len(part),
            "base_accuracy": float(part["base_correct"].mean()),
        }
        for output_name, input_name in FEATURE_COLUMNS.items():
            row[f"auc_{output_name}"] = roc_auc(target, part[input_name])
        auc_rows.append(row)
    write_csv(args.output_dir / "base_error_auc.csv", auc_rows)

    quintile_rows: list[dict[str, Any]] = []
    for keys, part in frame.groupby(
        ["base_model", "strong_model", "quintile"], sort=True
    ):
        quintile_rows.append(
            {
                "base_model": keys[0],
                "strong_model": keys[1],
                "quintile": int(keys[2]),
                **transition_metrics(part),
            }
        )
    write_csv(args.output_dir / "pooled_quintile_profiles.csv", quintile_rows)

    tail_rows: list[dict[str, Any]] = []
    for keys, part in frame.groupby(
        ["base_model", "strong_model", "source"], sort=True
    ):
        unique = part.drop_duplicates("sample_id").sort_values(
            ["lotis", "_tie", "sample_id"], kind="mergesort"
        )
        tail_size = max(1, int(0.20 * len(unique)))
        low_ids = set(unique.head(tail_size)["sample_id"])
        high_ids = set(unique.tail(tail_size)["sample_id"])
        for region, sample_ids in (("Low 20%", low_ids), ("High 20%", high_ids)):
            selected = part[part["sample_id"].isin(sample_ids)]
            tail_rows.append(
                {
                    "base_model": keys[0],
                    "strong_model": keys[1],
                    "source": keys[2],
                    "region": region,
                    **transition_metrics(selected),
                }
            )
    write_csv(args.output_dir / "source_low_high_profiles.csv", tail_rows)
    print(args.output_dir)


if __name__ == "__main__":
    main()
