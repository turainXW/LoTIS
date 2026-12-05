"""Finalize candidate identities and the source-specific evaluation slices.

See the paper's source construction and candidate-scoring appendix. Inputs
come from the source converters in this package, not from model outcomes.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from lotis.core.data_loader import read_jsonl_records, write_jsonl


EXPECTED_COUNTS = {"metatool": 3790, "stabletoolbench": 3264, "bfcl": 1153}


def gold_ids(row: dict[str, Any]) -> list[str]:
    raw = row.get("gold_tool_ids") or row.get("gold_tool_ids_any") or [row["gold_tool_id"]]
    return [str(value) for value in raw]


def validate_samples(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for row in rows:
        sid = str(row["sample_id"])
        if not sid or sid in seen:
            raise ValueError(f"Missing or duplicate sample_id: {sid!r}")
        seen.add(sid)
        tools = row["candidate_tools"]
        ids = [str(tool["id"]) for tool in tools]
        if not ids or len(set(ids)) != len(ids) or any(not value for value in ids):
            raise ValueError(f"{sid}: empty or duplicate candidate IDs")
        if not set(gold_ids(row)).issubset(ids):
            raise ValueError(f"{sid}: gold identity outside the candidate set")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise ValueError(f"{sid}: query must be nonempty text")


def natural_names(row: dict[str, Any]) -> dict[str, Any]:
    mapping = {str(tool["id"]): str(tool["name"]) for tool in row["candidate_tools"]}
    names = list(mapping.values())
    if len(set(names)) != len(names):
        raise ValueError(f"{row['sample_id']}: candidate names are not unique")
    gold = [mapping[value] for value in gold_ids(row)]
    return {
        **row,
        "candidate_tools": [{**tool, "id": mapping[str(tool["id"])]} for tool in row["candidate_tools"]],
        "gold_tool_id": gold[0],
        "gold_tool_ids": gold,
    }


def stable_subset(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    # Appendix: one gold, K=16, every candidate identity has fewer than 15 tokens.
    return [
        row for row in rows
        if len(gold_ids(row)) == 1 and len(row["candidate_tools"]) == 16
        and all(
            len(tokenizer.encode(str(tool["id"]), add_special_tokens=False)) < 15
            for tool in row["candidate_tools"]
        )
    ]


def bfcl_prefix(rows: list[dict[str, Any]], seed: int = 20260529) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["sample_id"]).rsplit("_turn", 1)[0]].append(row)
    kept_groups = []
    for trajectory, group in groups.items():
        prefix = []
        for row in sorted(group, key=lambda item: int(item["metadata"]["turn_index"])):
            status = row["metadata"]["label_status"]
            if status in {"multi_gold", "unavailable_gold_function"}:
                break
            if status not in {"single_gold", "no_call"}:
                raise ValueError(f"{row['sample_id']}: unknown BFCL label status {status}")
            prefix.append({
                **row,
                "candidate_tools": [
                    {"id": str(tool["id"]), "name": str(tool["id"]),
                     "description": "Candidate BFCL function/tool name."}
                    for tool in row["candidate_tools"]
                ],
                "metadata": {**row["metadata"], "trajectory_id": trajectory},
            })
        if prefix:
            kept_groups.append(prefix)
    random.Random(seed).shuffle(kept_groups)
    return [row for group in kept_groups for row in group]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=EXPECTED_COUNTS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", help="Required for StableToolBench; use the paper's Qwen2.5 tokenizer.")
    parser.add_argument("--revision")
    parser.add_argument("--seed", type=int, default=20260529, help="BFCL trajectory order seed.")
    parser.add_argument("--expected-count", type=int, help="Defaults to the paper count; 0 allows custom populations.")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        parser.error("Choose a new output file; inputs and existing outputs are not overwritten.")
    rows = read_jsonl_records(args.input)
    validate_samples(rows)
    if args.source == "metatool":
        result = [natural_names(row) for row in rows]
    elif args.source == "bfcl":
        result = bfcl_prefix(rows, args.seed)
    else:
        if not args.tokenizer:
            parser.error("--tokenizer is required for the token-length filter.")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
        result = stable_subset(rows, tokenizer)
    validate_samples(result)
    expected = EXPECTED_COUNTS[args.source] if args.expected_count is None else args.expected_count
    if expected and len(result) != expected:
        raise ValueError(f"Expected {expected} decisions, obtained {len(result)}. Check the source snapshot and preceding construction steps.")
    write_jsonl(args.output, result)
    print(json.dumps({"source": args.source, "input_rows": len(rows), "output_rows": len(result)}))


if __name__ == "__main__":
    main()
