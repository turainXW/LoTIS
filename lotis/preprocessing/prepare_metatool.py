from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any


TASK_FILES = {
    "similar": "Task2-Subtask1.json",
    "scenario": "Task2-Subtask2.json",
    "reliable": "Task2-Subtask3.json",
}

TOOL_IDS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NO_TOOL_NAME = "no_tool"
NO_TOOL_DESCRIPTION = "Choose this if none of the listed tools should be used for the user request."


def _clean_text(text: Any, max_chars: int = 320) -> str:
    value = str(text)
    value = value.strip().strip('"').strip("'")
    value = re.sub(r"\s+", " ", value)
    if len(value) > max_chars:
        return value[: max_chars - 3].rstrip() + "..."
    return value


def parse_tools_from_action_prompt(action_prompt: str) -> list[dict[str, str]]:
    tools: list[dict[str, str]] = []
    in_list = False
    for raw_line in action_prompt.splitlines():
        line = raw_line.strip()
        if "[List of Tools with Names and Descriptions Start]" in line:
            in_list = True
            continue
        if "[List of Tools with Names and Descriptions End]" in line:
            break
        if not in_list or "tool name:" not in line or "tool description:" not in line:
            continue
        line = re.sub(r"^\d+\.\s*", "", line)
        left, right = line.split("tool description:", 1)
        name = left.replace("tool name:", "").strip().rstrip(",")
        tools.append({"name": _clean_text(name, 80), "description": _clean_text(right, 360)})
    return tools


def convert_record(record: dict[str, Any], task_name: str, ordinal: int) -> dict[str, Any] | None:
    tools = parse_tools_from_action_prompt(record.get("action_prompt", ""))
    if not tools:
        return None
    if len(tools) + 1 > len(TOOL_IDS):
        raise ValueError(f"Too many candidate tools: {len(tools)}")

    candidate_tools: list[dict[str, str]] = []
    name_to_id: dict[str, str] = {}
    for tool_id, tool in zip(TOOL_IDS, tools):
        candidate_tools.append(
            {
                "id": tool_id,
                "name": tool["name"],
                "description": tool["description"],
            }
        )
        name_to_id[tool["name"]] = tool_id

    no_tool_id = TOOL_IDS[len(candidate_tools)]
    candidate_tools.append(
        {
            "id": no_tool_id,
            "name": NO_TOOL_NAME,
            "description": NO_TOOL_DESCRIPTION,
        }
    )

    gold_raw = record.get("tool")
    if isinstance(gold_raw, list):
        return None
    gold_name = _clean_text(gold_raw, 80)
    gold_tool_id = no_tool_id if gold_name in {"", "None", "none", "null"} else name_to_id.get(gold_name, no_tool_id)

    return {
        "sample_id": f"metatool_{task_name}_{ordinal:05d}",
        "query": _clean_text(record.get("query", ""), 1200),
        "candidate_tools": candidate_tools,
        "gold_tool_id": gold_tool_id,
        "metadata": {
            "source": "MetaTool",
            "task": task_name,
            "original_index": record.get("index", ordinal),
            "gold_tool_name": gold_name,
            "gold_in_candidate_list": gold_name in name_to_id,
            "scenario": record.get("scenario"),
        },
    }


def build_dataset(
    raw_dir: Path,
    output_path: Path,
    tasks: list[str],
    max_samples: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    tmp_dir = raw_dir / "dataset" / "tmp_dataset"
    for task in tasks:
        path = tmp_dir / TASK_FILES[task]
        data = json.load(path.open("r", encoding="utf-8"))
        converted = [
            item
            for i, record in enumerate(data)
            if (item := convert_record(record, task, i)) is not None
        ]
        records.extend(converted)

    rng = random.Random(seed)
    rng.shuffle(records)
    if max_samples is not None:
        records = records[:max_samples]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MetaTool Task2 data to standard tool-selection JSONL.")
    parser.add_argument("--raw-dir", default="data/raw/MetaTool")
    parser.add_argument("--output", default="data/processed/metatool_task2_single_1000.jsonl")
    parser.add_argument("--tasks", nargs="+", default=["similar", "scenario", "reliable"], choices=sorted(TASK_FILES))
    parser.add_argument("--max-samples", type=int, default=1000, help="Use 0 for all converted samples.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = build_dataset(
        raw_dir=Path(args.raw_dir),
        output_path=Path(args.output),
        tasks=args.tasks,
        max_samples=None if args.max_samples == 0 else args.max_samples,
        seed=args.seed,
    )
    by_task: dict[str, int] = {}
    gold_missing = 0
    for record in records:
        task = record["metadata"]["task"]
        by_task[task] = by_task.get(task, 0) + 1
        gold_missing += int(not record["metadata"]["gold_in_candidate_list"])
    print(json.dumps({"output": args.output, "num_samples": len(records), "by_task": by_task, "gold_not_in_candidates": gold_missing}, indent=2))


if __name__ == "__main__":
    main()
