#!/usr/bin/env python3
"""Compute held-out strong-token curves for LoTISGate and comparison scores."""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    DEFAULT_RECORD_DIR,
    DEFAULT_RESULT_DIR,
    FEATURES,
    SPLIT_SALTS,
    evaluate_routing,
    hash_fraction,
    percentile_rank,
    percentile_reference,
    read_jsonl,
    routing_feature_value,
    routed_indices,
    split_rows,
    threshold_for_token_budget,
    write_csv,
)


DATA_FILES = (
    "metatool.jsonl",
    "stabletoolbench_api_select.jsonl",
    "bfcl_clean_prefix.jsonl",
)
BUDGETS = (0.20, 0.30, 0.40, 0.50)
METHODS = ("LearnedGate", "LoTISGate", "GLM-4.5-Air", "ABC-3", "Random")
EXPERIMENT_KEYS = {
    "MetaTool": "metatool_qwen25_7b_toolname_mean",
    "StableToolBench APISelect": "stabletoolbench_qwen25_7b_toolname_mean",
    "BFCL Clean-Prefix": "bfcl_qwen25_7b_toolname_mean",
}


def add_tiebreak(score: float, sample_id: str, salt: str, scale: float = 1e-9) -> float:
    return float(score) + scale * hash_fraction(sample_id, salt)


def random_score(row: dict[str, Any], split_salt: str) -> float:
    experiment = EXPERIMENT_KEYS[row["source"]]
    return hash_fraction(str(row["sample_id"]), f"random-target-retention:{split_salt}:{experiment}")


def abc_score(row: dict[str, Any]) -> float:
    votes = [
        str(row["base_pred"]),
        str(row["abc_qwen2_5_3b_pred"]),
        str(row["abc_llama3_1_8b_pred"]),
    ]
    disagreement = 1.0 - max(Counter(votes).values()) / len(votes)
    digest = hashlib.md5(str(row["sample_id"]).encode("utf-8")).hexdigest()
    tie = int(digest[:12], 16) / float(16**12)
    return disagreement + 1e-6 * tie


def feature_matrix(
    rows: list[dict[str, Any]], indices: list[int], references: dict[str, list[float]]
) -> np.ndarray:
    return np.asarray(
        [
            [
                percentile_rank(routing_feature_value(rows[index], feature), references[feature])
                for feature in FEATURES
            ]
            for index in indices
        ],
        dtype=float,
    )


def learned_scores(
    rows: list[dict[str, Any]],
    fit_indices: list[int],
    calibration_indices: list[int],
    test_indices: list[int],
) -> tuple[dict[int, float], dict[int, float]]:
    references = {
        feature: percentile_reference(rows, fit_indices, feature)
        for feature in FEATURES
    }
    x_fit = feature_matrix(rows, fit_indices, references)
    x_cal = feature_matrix(rows, calibration_indices, references)
    x_test = feature_matrix(rows, test_indices, references)
    y = np.asarray(
        [
            float(rows[index]["strong_correct"])
            - float(rows[index]["base_correct"])
            for index in fit_indices
        ]
    )
    mean = x_fit.mean(axis=0)
    scale = x_fit.std(axis=0)
    scale[scale == 0] = 1.0
    x_fit = (x_fit - mean) / scale
    x_cal = (x_cal - mean) / scale
    x_test = (x_test - mean) / scale
    design = np.column_stack([np.ones(len(x_fit)), x_fit])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    cal_values = np.column_stack([np.ones(len(x_cal)), x_cal]) @ weights
    test_values = np.column_stack([np.ones(len(x_test)), x_test]) @ weights
    return (
        {index: float(value) for index, value in zip(calibration_indices, cal_values)},
        {index: float(value) for index, value in zip(test_indices, test_values)},
    )


def method_scores(
    method: str,
    rows: list[dict[str, Any]],
    fit_indices: list[int],
    calibration_indices: list[int],
    test_indices: list[int],
    split_salt: str,
) -> tuple[dict[int, float], dict[int, float]]:
    if method == "LoTISGate":
        references = {feature: percentile_reference(rows, fit_indices, feature) for feature in FEATURES}
        # Match the array reduction used to set thresholds in the budget experiment.
        return (
            dict(zip(calibration_indices, feature_matrix(rows, calibration_indices, references).mean(axis=1))),
            dict(zip(test_indices, feature_matrix(rows, test_indices, references).mean(axis=1))),
        )
    if method == "LearnedGate":
        return learned_scores(rows, fit_indices, calibration_indices, test_indices)
    if method == "ABC-3":
        return (
            {index: abc_score(rows[index]) for index in calibration_indices},
            {index: abc_score(rows[index]) for index in test_indices},
        )
    if method == "GLM-4.5-Air":
        return (
            {
                index: add_tiebreak(
                    float(rows[index]["glm_air_risk"]),
                    str(rows[index]["sample_id"]),
                    "glm-token-budget-curve",
                )
                for index in calibration_indices
            },
            {
                index: add_tiebreak(
                    float(rows[index]["glm_air_risk"]),
                    str(rows[index]["sample_id"]),
                    "glm-token-budget-curve",
                )
                for index in test_indices
            },
        )
    if method == "Random":
        return (
            {
                index: random_score(rows[index], split_salt)
                for index in calibration_indices
            },
            {
                index: random_score(rows[index], split_salt)
                for index in test_indices
            },
        )
    raise ValueError(method)


def pool(parts: list[dict[str, float]], method: str, split_salt: str, budget: float) -> dict[str, Any]:
    n = sum(int(part["n"]) for part in parts)
    base_correct = sum(part["base_accuracy"] * part["n"] for part in parts)
    final_correct = sum(part["final_accuracy"] * part["n"] for part in parts)
    routed_n = sum(int(part["routed_n"]) for part in parts)
    repair = sum(int(part["repair_count"]) for part in parts)
    damage = sum(int(part["damage_count"]) for part in parts)
    tokens = sum(int(part["strong_tokens"]) for part in parts)
    always_tokens = sum(int(part["always_strong_tokens"]) for part in parts)
    net = repair - damage
    return {
        "split_salt": split_salt,
        "method": method,
        "target_token_fraction": budget,
        "test_n": n,
        "routed_n": routed_n,
        "trigger_rate": routed_n / n,
        "base_accuracy": base_correct / n,
        "final_accuracy": final_correct / n,
        "accuracy_gain": (final_correct - base_correct) / n,
        "repair_count": repair,
        "damage_count": damage,
        "net_count": net,
        "strong_tokens": tokens,
        "always_strong_tokens": always_tokens,
        "token_fraction": tokens / always_tokens,
        "net_per_100k_tokens": 100000.0 * net / tokens,
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    numeric = (
        "trigger_rate",
        "base_accuracy",
        "final_accuracy",
        "accuracy_gain",
        "repair_count",
        "damage_count",
        "net_count",
        "token_fraction",
        "net_per_100k_tokens",
    )
    for method in METHODS:
        for budget in BUDGETS:
            part = [
                row for row in rows
                if row["method"] == method
                and row["target_token_fraction"] == budget
            ]
            item: dict[str, Any] = {
                "method": method,
                "target_token_fraction": budget,
                "splits": len(part),
            }
            for field in numeric:
                values = [float(row[field]) for row in part]
                item[f"{field}_mean"] = statistics.mean(values)
                item[f"{field}_std"] = statistics.stdev(values)
            output.append(item)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULT_DIR / "budget")
    args = parser.parse_args()
    print("Random hash recipe and reference-value differences: see docs/VALIDATION.md.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_source = {
        path.name: read_jsonl(path)
        for name in DATA_FILES
        for path in [args.record_dir / name]
    }

    split_output: list[dict[str, Any]] = []
    source_output: list[dict[str, Any]] = []
    for split_salt in SPLIT_SALTS:
        partitions = {
            source: split_rows(rows, split_salt)
            for source, rows in rows_by_source.items()
        }
        score_cache: dict[tuple[str, str], tuple[dict[int, float], dict[int, float]]] = {}
        for method in METHODS:
            for source, rows in rows_by_source.items():
                fit_indices, calibration_indices, test_indices = partitions[source]
                score_cache[(method, source)] = method_scores(
                    method,
                    rows,
                    fit_indices,
                    calibration_indices,
                    test_indices,
                    split_salt,
                )
            for budget in BUDGETS:
                parts: list[dict[str, float]] = []
                for source, rows in rows_by_source.items():
                    _, calibration_indices, test_indices = partitions[source]
                    cal_scores, test_scores = score_cache[(method, source)]
                    calibration_tokens = sum(
                        int(rows[index]["strong_tokens"]) for index in calibration_indices
                    )
                    threshold = threshold_for_token_budget(
                        rows,
                        cal_scores,
                        calibration_indices,
                        int(round(budget * calibration_tokens)),
                    )
                    routed = routed_indices(test_indices, test_scores, threshold)
                    result = evaluate_routing(rows, test_indices, routed)
                    source_output.append(
                        {
                            "split_salt": split_salt,
                            "source_file": source,
                            "method": method,
                            "target_token_fraction": budget,
                            "threshold": threshold,
                            **result,
                        }
                    )
                    parts.append(result)
                split_output.append(pool(parts, method, split_salt, budget))
    write_csv(args.output_dir / "budget_source_splits.csv", source_output)
    write_csv(args.output_dir / "budget_pooled_splits.csv", split_output)
    write_csv(args.output_dir / "budget_pooled_aggregate.csv", aggregate(split_output))
    print(args.output_dir)


if __name__ == "__main__":
    main()
