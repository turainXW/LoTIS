from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from bisect import bisect_right
from pathlib import Path
from typing import Any, Iterable


DEFAULT_RECORD_DIR = Path(os.environ.get("LOTIS_DATA_DIR", "data/records"))
DEFAULT_RESULT_DIR = Path(os.environ.get("LOTIS_RESULTS_DIR", "results"))

FEATURES = (
    "candidate_entropy",
    "top1_uncertainty",
    "margin_ambiguity",
    "vocabulary_entropy",
)
SPLIT_SALTS = tuple(f"closure-split-{index:02d}" for index in range(1, 11))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def hash_fraction(value: str, salt: str) -> float:
    digest = hashlib.md5(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def split_rows(
    rows: list[dict[str, Any]], salt: str
) -> tuple[list[int], list[int], list[int]]:
    fit: list[int] = []
    calibration: list[int] = []
    test: list[int] = []
    unit_values: dict[str, float] = {}
    for index, row in enumerate(rows):
        unit = str(row.get("cluster_id") or row["sample_id"])
        unit_values.setdefault(unit, hash_fraction(unit, salt))
        value = unit_values[unit]
        if value < 0.40:
            fit.append(index)
        elif value < 0.60:
            calibration.append(index)
        else:
            test.append(index)
    if not fit or not calibration or not test:
        raise RuntimeError(f"Empty 40/20/40 partition for {salt}")
    return fit, calibration, test


def percentile_reference(
    rows: list[dict[str, Any]], indices: list[int], feature: str
) -> list[float]:
    values = [routing_feature_value(rows[index], feature) for index in indices]
    return sorted(value for value in values if math.isfinite(value))


def routing_feature_value(row: dict[str, Any], feature: str) -> float:
    if feature == "margin_ambiguity" and "routing_margin_score" in row:
        return float(row["routing_margin_score"])
    return float(row[feature])


def percentile_rank(value: float, reference: list[float]) -> float:
    if not reference or not math.isfinite(value):
        return 0.0
    if len(reference) == 1:
        return float(value >= reference[0])
    position = bisect_right(reference, value)
    return max(0.0, min(1.0, (position - 1) / (len(reference) - 1)))


def lotis_scores(
    rows: list[dict[str, Any]], fit_indices: list[int], score_indices: list[int]
) -> dict[int, float]:
    references = {
        feature: percentile_reference(rows, fit_indices, feature)
        for feature in FEATURES
    }
    return {
        index: sum(
            percentile_rank(routing_feature_value(rows[index], feature), references[feature])
            for feature in FEATURES
        )
        / len(FEATURES)
        for index in score_indices
    }


def threshold_for_token_budget(
    rows: list[dict[str, Any]],
    scores: dict[int, float],
    indices: list[int],
    target_tokens: int,
) -> float:
    if target_tokens <= 0 or not indices:
        return math.inf
    ordered = sorted(
        indices, key=lambda index: scores.get(index, -math.inf), reverse=True
    )
    cumulative = 0
    selected = 0
    for position, index in enumerate(ordered, start=1):
        token_count = int(rows[index].get("strong_tokens", 0) or 0)
        if selected and abs(target_tokens - cumulative) <= abs(
            target_tokens - cumulative - token_count
        ):
            break
        cumulative += token_count
        selected = position
        if cumulative >= target_tokens:
            break
    return float(scores[ordered[max(1, selected) - 1]])


def routed_indices(
    indices: list[int], scores: dict[int, float], threshold: float
) -> list[int]:
    return [index for index in indices if scores.get(index, -math.inf) >= threshold]


def evaluate_routing(
    rows: list[dict[str, Any]], indices: list[int], routed: Iterable[int]
) -> dict[str, float]:
    routed_set = set(routed)
    base_correct = sum(bool(rows[index]["base_correct"]) for index in indices)
    repair = sum(
        (not bool(rows[index]["base_correct"]))
        and bool(rows[index]["strong_correct"])
        for index in routed_set
    )
    damage = sum(
        bool(rows[index]["base_correct"])
        and (not bool(rows[index]["strong_correct"]))
        for index in routed_set
    )
    routed_tokens = sum(
        int(rows[index].get("strong_tokens", 0) or 0) for index in routed_set
    )
    always_tokens = sum(
        int(rows[index].get("strong_tokens", 0) or 0) for index in indices
    )
    total = len(indices)
    net = repair - damage
    return {
        "n": total,
        "routed_n": len(routed_set),
        "base_accuracy": base_correct / total,
        "final_accuracy": (base_correct + net) / total,
        "repair_count": repair,
        "damage_count": damage,
        "net_count": net,
        "strong_tokens": routed_tokens,
        "always_strong_tokens": always_tokens,
        "token_fraction": routed_tokens / always_tokens if always_tokens else 0.0,
        "net_per_100k_tokens": 100000.0 * net / routed_tokens if routed_tokens else 0.0,
    }
