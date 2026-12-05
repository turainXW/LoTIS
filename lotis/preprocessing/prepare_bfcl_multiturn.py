from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


NO_TOOL_ID = "no_tool"
NO_TOOL_DESCRIPTION = "Select this when no provided function should be called for the current turn."
MULTI_TURN_CATEGORIES = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]


def parse_serialized(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (json.JSONDecodeError, SyntaxError, ValueError):
            continue
    return value


def clean_text(value: Any, max_chars: int = 1200) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def summarize_parameters(parameters: Any, max_params: int = 10) -> str:
    parameters = parse_serialized(parameters)
    if not isinstance(parameters, dict):
        return ""
    props = parameters.get("properties", {})
    required = set(parameters.get("required", []))
    parts = []
    if isinstance(props, dict):
        for index, (name, spec) in enumerate(props.items()):
            if index >= max_params:
                parts.append("...")
                break
            if not isinstance(spec, dict):
                continue
            type_name = spec.get("type", "any")
            req = " required" if name in required else ""
            desc = clean_text(spec.get("description", ""), 40)
            parts.append(f"{name}: {type_name}{req}. {desc}".strip())
    return " Parameters: " + "; ".join(parts) if parts else ""


def extract_function_spec(tool: Any) -> dict[str, Any] | None:
    tool = parse_serialized(tool)
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("function"), dict):
        fn = tool["function"]
    else:
        fn = tool
    name = str(fn.get("name", "")).strip()
    if not name:
        return None
    return {
        "id": name,
        "name": name,
        "description": clean_text(
            clean_text(fn.get("description", ""), 220) + summarize_parameters(fn.get("parameters")),
            420,
        ),
    }


def normalize_function_name(name: str) -> str:
    return name.strip().replace(".", "_")


def parse_gold_call_names(raw_gold_turn: Any) -> tuple[list[str], list[str]]:
    raw_gold_turn = parse_serialized(raw_gold_turn)
    raw_calls: list[str] = []
    names: list[str] = []
    if raw_gold_turn in (None, "", []):
        return names, raw_calls
    calls = raw_gold_turn if isinstance(raw_gold_turn, list) else [raw_gold_turn]
    for call in calls:
        call = parse_serialized(call)
        if call in (None, "", []):
            continue
        if isinstance(call, dict):
            for key in call.keys():
                name = normalize_function_name(str(key))
                if name:
                    names.append(name)
                    raw_calls.append(json.dumps(call, ensure_ascii=False))
            continue
        text = str(call).strip()
        raw_calls.append(text)
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_.$]*)\s*\(", text)
        if match:
            names.append(normalize_function_name(match.group(1)))
    deduped = list(dict.fromkeys(names))
    return deduped, raw_calls


def format_message(message: Any) -> str:
    message = parse_serialized(message)
    if isinstance(message, dict):
        role = str(message.get("role", "message"))
        content = message.get("content")
        if content is None and message.get("tool_calls") is not None:
            content = message.get("tool_calls")
        if content is None and message.get("function_call") is not None:
            content = message.get("function_call")
        return f"{role}: {clean_text(content, 1000)}"
    return clean_text(message, 1000)


def format_turn(turn: Any) -> str:
    turn = parse_serialized(turn)
    if isinstance(turn, list):
        return "\n".join(format_message(item) for item in turn)
    return format_message(turn)


def build_context(turns: list[Any], turn_index: int, max_chars: int) -> str:
    rendered = []
    for idx, turn in enumerate(turns[: turn_index + 1]):
        rendered.append(f"Turn {idx + 1}:\n{format_turn(turn)}")
    text = "\n\n".join(rendered)
    if len(text) > max_chars:
        text = "...[earlier context truncated]\n" + text[-max_chars:]
    return text


def read_parquet(path: Path, categories: list[str]) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Reading BFCL parquet requires pandas and pyarrow.") from exc
    df = pd.read_parquet(path)
    if "test_category" not in df.columns:
        raise ValueError(f"{path} does not contain test_category")
    df = df[df["test_category"].isin(categories)]
    return df.to_dict(orient="records")


def convert_record(record: dict[str, Any], context_chars: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    category = str(record.get("test_category") or "unknown")
    raw_id = str(record.get("id") or "unknown")
    turns = parse_serialized(record.get("turns"))
    gold_turns = parse_serialized(record.get("ground_truth"))
    raw_tools = parse_serialized(record.get("tools") or record.get("functions") or [])
    if not isinstance(turns, list):
        turns = []
    if not isinstance(gold_turns, list):
        gold_turns = []
    if not isinstance(raw_tools, list):
        raw_tools = []

    candidate_tools = [spec for spec in (extract_function_spec(tool) for tool in raw_tools) if spec is not None]
    seen = set()
    deduped_tools = []
    for tool in candidate_tools:
        if tool["id"] in seen:
            continue
        seen.add(tool["id"])
        deduped_tools.append(tool)
    candidate_tools = deduped_tools
    candidate_names = {tool["id"] for tool in candidate_tools}
    candidate_tools.append({"id": NO_TOOL_ID, "name": NO_TOOL_ID, "description": NO_TOOL_DESCRIPTION})

    samples: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {
        "empty_tools": not candidate_names,
        "turn_count": len(turns),
        "gold_turn_count": len(gold_turns),
        "unmatched_gold": [],
    }
    total_steps = max(len(turns), len(gold_turns))
    for turn_index in range(total_steps):
        raw_gold_turn = gold_turns[turn_index] if turn_index < len(gold_turns) else []
        gold_names, raw_gold_calls = parse_gold_call_names(raw_gold_turn)
        matched_gold = [name for name in gold_names if name in candidate_names]
        unmatched_gold = [name for name in gold_names if name not in candidate_names]
        if unmatched_gold:
            diagnostics["unmatched_gold"].extend(unmatched_gold)

        if matched_gold:
            gold_tool_ids = matched_gold
            label_status = "single_gold" if len(matched_gold) == 1 else "multi_gold"
        elif gold_names and not matched_gold:
            gold_tool_ids = [NO_TOOL_ID]
            label_status = "unavailable_gold_function"
        else:
            gold_tool_ids = [NO_TOOL_ID]
            label_status = "no_call"

        query = (
            "Conversation context up to the current decision point:\n"
            f"{build_context(turns, min(turn_index, max(len(turns) - 1, 0)), context_chars)}\n\n"
            "Select the function that should be called next for the current turn. "
            "If no function should be called now, select no_tool."
        )
        sample = {
            "sample_id": f"bfcl_v3_{category}_{raw_id}_turn{turn_index + 1}",
            "query": query,
            "candidate_tools": candidate_tools,
            "gold_tool_id": gold_tool_ids[0],
            "gold_tool_ids": gold_tool_ids,
            "metadata": {
                "source": "BFCL-v3",
                "category": category,
                "original_id": raw_id,
                "turn_index": turn_index,
                "num_turns_in_record": len(turns),
                "num_gold_turns_in_record": len(gold_turns),
                "candidate_count_without_no_tool": len(candidate_names),
                "label_status": label_status,
                "gold_function_names": gold_names,
                "matched_gold_function_names": matched_gold,
                "unmatched_gold_function_names": unmatched_gold,
                "raw_gold_calls": raw_gold_calls,
                "turn_context": build_context(turns, min(turn_index, max(len(turns) - 1, 0)), context_chars),
            },
        }
        samples.append(sample)
    return samples, diagnostics


def build_dataset(
    input_path: Path,
    output_path: Path,
    categories: list[str],
    max_records: int | None,
    seed: int,
    context_chars: int,
) -> list[dict[str, Any]]:
    records = read_parquet(input_path, categories)
    rng = random.Random(seed)
    rng.shuffle(records)
    if max_records is not None:
        records = records[:max_records]

    all_samples: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    candidate_counts: Counter[int] = Counter()
    unmatched: Counter[str] = Counter()
    diagnostics_by_record: list[dict[str, Any]] = []
    for record in records:
        samples, diagnostics = convert_record(record, context_chars=context_chars)
        category = str(record.get("test_category") or "unknown")
        diagnostics_by_record.append({"id": str(record.get("id")), "category": category, **diagnostics})
        for name in diagnostics.get("unmatched_gold", []):
            unmatched[name] += 1
        for sample in samples:
            all_samples.append(sample)
            label_counts[str(sample["metadata"]["label_status"])] += 1
            category_counts[str(sample["metadata"]["category"])] += 1
            candidate_counts[int(sample["metadata"]["candidate_count_without_no_tool"])] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "records": len(records),
        "decision_points": len(all_samples),
        "by_category": dict(category_counts),
        "by_label_status": dict(label_counts),
        "candidate_count_without_no_tool": dict(sorted(candidate_counts.items())),
        "unmatched_gold_function_count": sum(unmatched.values()),
        "top_unmatched_gold_functions": unmatched.most_common(20),
        "records_with_diagnostics": diagnostics_by_record[:50],
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BFCL v3 multi-turn rows into per-turn tool-selection samples.")
    parser.add_argument("--input", default="data/raw/bfcl_v3/data/train-00000-of-00001.parquet")
    parser.add_argument("--output", default="data/processed/bfcl_v3_multiturn_funcname.jsonl")
    parser.add_argument("--categories", nargs="+", default=MULTI_TURN_CATEGORIES)
    parser.add_argument("--max-records", type=int, default=0, help="Use 0 for all records.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-chars", type=int, default=3000)
    args = parser.parse_args()

    samples = build_dataset(
        input_path=Path(args.input),
        output_path=Path(args.output),
        categories=args.categories,
        max_records=None if args.max_records == 0 else args.max_records,
        seed=args.seed,
        context_chars=args.context_chars,
    )
    summary_path = Path(args.output).with_suffix(".summary.json")
    print(summary_path.read_text(encoding="utf-8"))
    print(f"Wrote {len(samples)} decision points to {args.output}")


if __name__ == "__main__":
    main()
