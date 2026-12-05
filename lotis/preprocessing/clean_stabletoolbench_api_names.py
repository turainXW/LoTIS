from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


def clean_text(text: Any) -> str:
    value = str(text or "").strip()
    value = re.sub(r"\s+", " ", value)
    return value


def split_action_id(action_id: str) -> tuple[str, str]:
    if "::" not in action_id:
        return "", clean_text(action_id)
    tool_name, api_name = action_id.split("::", 1)
    return clean_text(tool_name), clean_text(api_name)


def clean_api_name(api_name: str) -> str:
    """Normalize structural endpoint names while preserving semantic words."""
    text = clean_text(api_name)

    # Drop path parameters that mostly encode argument names rather than API semantics.
    text = re.sub(r"/:[A-Za-z0-9_]+", "/", text)
    text = re.sub(r"/\{[^}/]+\}", "/", text)

    # Preserve semantic brace contents in human-readable names:
    # "Get {Specifications} by {Brand Name}" -> "Get Specifications by Brand Name".
    text = text.replace("{", " ").replace("}", " ")

    # Swagger/OpenAPI generated suffixes.
    text = re.sub(r"__(get|post|put|delete|patch)$", r" \1", text, flags=re.I)

    # Convert structural separators into spaces.
    text = re.sub(r"[/_|&:+\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_action_name(action_id: str) -> str:
    tool_name, api_name = split_action_id(action_id)
    clean_api = clean_api_name(api_name)
    if tool_name and clean_api:
        return clean_text(f"{tool_name} {clean_api}")
    return tool_name or clean_api


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]


def dedupe_clean_ids(raw_ids: list[str]) -> dict[str, str]:
    base_counts = Counter(clean_action_name(raw_id) for raw_id in raw_ids)
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for raw_id in raw_ids:
        clean_id = clean_action_name(raw_id)
        if not clean_id:
            clean_id = raw_id
        if base_counts[clean_id] > 1 or clean_id in used:
            clean_id = f"{clean_id} [{short_hash(raw_id)}]"
        used.add(clean_id)
        mapping[raw_id] = clean_id
    return mapping


def clean_description(description: str) -> str:
    text = clean_text(description)
    # Normalize only obvious generated API-name/path fragments inside the description.
    text = re.sub(r"API:\s*([^ ](?:.*?))\s+Method:", lambda m: f"API: {clean_api_name(m.group(1))} Method:", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_record(record: dict[str, Any]) -> dict[str, Any]:
    raw_candidate_ids = [tool["id"] for tool in record.get("candidate_tools", []) if tool.get("id")]
    id_map = dedupe_clean_ids(raw_candidate_ids)

    cleaned_tools: list[dict[str, Any]] = []
    for tool in record.get("candidate_tools", []):
        raw_id = tool.get("id")
        clean_id = id_map.get(raw_id, clean_action_name(raw_id or ""))
        cleaned = dict(tool)
        cleaned["id"] = clean_id
        cleaned["name"] = clean_id
        cleaned["description"] = clean_description(tool.get("description", ""))
        cleaned["metadata"] = {
            **(tool.get("metadata") or {}),
            "raw_id": raw_id,
            "raw_name": tool.get("name"),
            "cleaning": "stabletoolbench_api_structural_clean_v1",
        }
        cleaned_tools.append(cleaned)

    def map_gold(raw_gold: str | None) -> str | None:
        if raw_gold is None:
            return None
        return id_map.get(raw_gold, clean_action_name(raw_gold))

    raw_gold_ids = record.get("gold_tool_ids")
    if raw_gold_ids is None and record.get("gold_tool_id") is not None:
        raw_gold_ids = [record.get("gold_tool_id")]

    cleaned_gold_ids = [map_gold(raw) for raw in raw_gold_ids or []]
    cleaned_gold_ids = [gold for gold in cleaned_gold_ids if gold]

    out = dict(record)
    out["candidate_tools"] = cleaned_tools
    out["gold_tool_id"] = map_gold(record.get("gold_tool_id"))
    if raw_gold_ids is not None:
        out["gold_tool_ids"] = cleaned_gold_ids
    out["metadata"] = {
        **(record.get("metadata") or {}),
        "raw_gold_tool_id": record.get("gold_tool_id"),
        "raw_gold_tool_ids": raw_gold_ids,
        "name_cleaning": "stabletoolbench_api_structural_clean_v1",
        "id_mode": "clean_toolname",
    }
    return out


def length_summary(values: list[int]) -> dict[str, Any]:
    if not values:
        return {}
    xs = sorted(values)

    def percentile(q: float) -> float:
        pos = (len(xs) - 1) * q
        lo = int(pos)
        hi = min(lo + 1, len(xs) - 1)
        if lo == hi:
            return float(xs[lo])
        return float(xs[lo] * (hi - pos) + xs[hi] * (pos - lo))

    bins = Counter()
    for value in xs:
        if value <= 20:
            bins["1-20"] += 1
        elif value <= 40:
            bins["21-40"] += 1
        elif value <= 60:
            bins["41-60"] += 1
        elif value <= 80:
            bins["61-80"] += 1
        elif value <= 100:
            bins["81-100"] += 1
        else:
            bins[">100"] += 1
    return {
        "n": len(xs),
        "min": min(xs),
        "p25": percentile(0.25),
        "median": percentile(0.5),
        "mean": mean(xs),
        "p75": percentile(0.75),
        "p90": percentile(0.9),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": max(xs),
        "bins": dict(bins),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a cleaned-name StableToolBench API-selection JSONL.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary or args.output.with_suffix(".summary.json")

    records = 0
    raw_gold_lengths: list[int] = []
    clean_gold_lengths: list[int] = []
    duplicate_clean_ids = 0
    structural_gold_entries = Counter()

    with args.input.open(encoding="utf-8") as fin, args.output.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            records += 1
            raw_ids = record.get("gold_tool_ids") or [record.get("gold_tool_id")]
            raw_ids = [raw for raw in raw_ids if raw]
            for raw_id in raw_ids:
                raw_gold_lengths.append(len(raw_id))
                clean_gold_lengths.append(len(clean_action_name(raw_id)))
                _, api_name = split_action_id(raw_id)
                if "/" in api_name:
                    structural_gold_entries["contains_slash"] += 1
                if re.search(r"/:[A-Za-z0-9_]+", api_name):
                    structural_gold_entries["contains_path_param"] += 1
                if "{" in api_name or "}" in api_name:
                    structural_gold_entries["contains_brace_param"] += 1
                if "__" in api_name:
                    structural_gold_entries["contains_double_underscore"] += 1

            clean_id_values = [tool["id"] for tool in clean_record(record).get("candidate_tools", [])]
            duplicate_clean_ids += len(clean_id_values) - len(set(clean_id_values))
            cleaned = clean_record(record)
            fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "records": records,
        "cleaning": "stabletoolbench_api_structural_clean_v1",
        "duplicate_clean_ids_after_hash_disambiguation": duplicate_clean_ids,
        "structural_gold_entries": dict(structural_gold_entries),
        "raw_gold_action_id_char_lengths": length_summary(raw_gold_lengths),
        "clean_gold_action_name_char_lengths": length_summary(clean_gold_lengths),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
