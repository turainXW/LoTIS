#!/usr/bin/env python3
"""Run deterministic full-candidate base-to-strong escalation with DeepSeek."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://api.deepseek.com/chat/completions"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_samples(path: Path) -> dict[str, dict[str, Any]]:
    return {row["sample_id"]: row for row in read_jsonl(path)}


def trigger_indices(records: list[dict[str, Any]], score: str, rate: float) -> set[int]:
    specs = {
        "H_tool": ("H_tool_norm", True),
        "margin": ("margin", False),
        "P_top1": ("P_top1", False),
        "H_use": ("H_use", True),
        "H_vocab": ("H_vocab", True),
    }
    if score not in specs:
        raise ValueError(f"Unknown trigger score {score!r}. Available: {sorted(specs)}")
    key, high = specs[score]
    k = int(round(len(records) * rate))
    order = sorted(range(len(records)), key=lambda i: float(records[i].get(key, 0.0)), reverse=high)
    return set(order[:k])


def build_reselector_prompt(sample: dict[str, Any]) -> str:
    tools = []
    for tool in sample["candidate_tools"]:
        tools.append(
            f"{tool['id']}. {tool.get('name', tool['id'])}: {tool.get('description', '')}"
        )
    tool_block = "\n".join(tools)
    ids = ", ".join(str(t["id"]) for t in sample["candidate_tools"])
    has_no_tool = any(
        str(tool.get("id", "")).lower() == "no_tool"
        or str(tool.get("name", "")).lower() == "no_tool"
        for tool in sample["candidate_tools"]
    )
    no_tool_rule = (
        "`no_tool` is a valid choice when it appears in the candidate list and the request should be answered directly without any external tool.\n\n"
        if has_no_tool
        else "Select only one tool ID from the candidate list. Do not invent a no_tool option.\n\n"
    )
    return (
        "You are an AI agent choosing the single best tool for a user request.\n\n"
        "Choose from the full candidate list below. Do not restrict yourself to a previous model's top-2 choices.\n"
        f"{no_tool_rule}"
        "Available tools:\n"
        f"{tool_block}\n\n"
        "User request:\n"
        f"{sample['query']}\n\n"
        "Return only valid JSON with exactly these keys:\n"
        f'{{"tool_id": "one of [{ids}]", "reason": "brief reason"}}'
    )


def build_base_selector_prompt(sample: dict[str, Any]) -> str:
    tool_lines = [
        f"{tool['id']}. {tool.get('name', tool['id'])}: {tool.get('description', '')}".rstrip()
        for tool in sample["candidate_tools"]
    ]
    return (
        "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + sample["query"]
        + '\n\nReturn only one valid tool ID from the available tools in JSON format: {"tool_id": "<tool_id>"}'
    )


def build_phase1_like_selector_prompt(sample: dict[str, Any]) -> str:
    tool_lines = [
        f"{tool['id']}. {tool.get('name', tool['id'])}: {tool.get('description', '')}".rstrip()
        for tool in sample["candidate_tools"]
    ]
    return (
        "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + sample["query"]
        + '\n\nReturn only the tool ID in JSON format:\n{"tool_id": "<tool_id>"}'
    )


def build_strict_base_selector_prompt(sample: dict[str, Any]) -> str:
    tool_lines = [
        f"{tool['id']}. {tool.get('name', tool['id'])}: {tool.get('description', '')}".rstrip()
        for tool in sample["candidate_tools"]
    ]
    valid_ids = [str(tool["id"]) for tool in sample["candidate_tools"]]
    has_no_tool = any(
        str(tool.get("id", "")).lower() == "no_tool"
        or str(tool.get("name", "")).lower() == "no_tool"
        for tool in sample["candidate_tools"]
    )
    no_tool_rule = (
        "- You may select no_tool only if no_tool appears in the valid ID list.\n"
        if has_no_tool
        else "- Do not output no_tool because it is not in the valid ID list.\n"
    )
    return (
        "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
        "Selection rules:\n"
        "- Choose exactly one tool ID from the valid ID list.\n"
        "- The value of tool_id must exactly copy one valid ID, including spaces and punctuation.\n"
        "- Do not invent a new tool/API name.\n"
        "- Do not output an API name that is not listed.\n"
        "- Do not output only a service/tool family name if the valid ID is longer.\n"
        "- Do not convert the ID into another format such as tool::api.\n"
        + no_tool_rule
        + "\nValid tool IDs:\n"
        + json.dumps(valid_ids, ensure_ascii=False)
        + "\n\n"
        "Available tools:\n"
        + "\n".join(tool_lines)
        + "\n\nUser request:\n"
        + sample["query"]
        + '\n\nReturn exactly one JSON object and nothing else: {"tool_id": "<one exact valid ID>"}'
    )


def restrict_sample_to_top2(sample: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    top_ids = [str(record.get("top1_tool_id", "")), str(record.get("top2_tool_id", ""))]
    top_ids = [tool_id for tool_id in top_ids if tool_id]
    tools_by_id = {str(tool["id"]): tool for tool in sample["candidate_tools"]}
    restricted_tools = [tools_by_id[tool_id] for tool_id in top_ids if tool_id in tools_by_id]
    if len(restricted_tools) < 2:
        restricted_tools = sample["candidate_tools"]
    return {
        **sample,
        "candidate_tools": restricted_tools,
    }


def build_prompt(sample: dict[str, Any], record: dict[str, Any], prompt_style: str, candidate_scope: str) -> str:
    if candidate_scope == "top2":
        sample = restrict_sample_to_top2(sample, record)
    elif candidate_scope != "all":
        raise ValueError(f"Unknown candidate scope: {candidate_scope}")
    if prompt_style == "base_selector":
        return build_base_selector_prompt(sample)
    if prompt_style == "phase1_like_selector":
        return build_phase1_like_selector_prompt(sample)
    if prompt_style == "strict_base_selector":
        return build_strict_base_selector_prompt(sample)
    if prompt_style == "reselector":
        return build_reselector_prompt(sample)
    raise ValueError(f"Unknown prompt style: {prompt_style}")


def extract_json_object(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def parse_tool_id(text: str, candidate_ids: set[str], name_to_id: dict[str, str]) -> tuple[str | None, str]:
    obj = extract_json_object(text)
    if isinstance(obj, dict):
        value = str(obj.get("tool_id", "")).strip()
        if value in candidate_ids:
            return value, "json"
        if value in name_to_id:
            return name_to_id[value], "json_name"
        lowered = value.lower()
        if lowered in name_to_id:
            return name_to_id[lowered], "json_name"
    for candidate_id in sorted(candidate_ids, key=len, reverse=True):
        if re.search(rf'(?<![A-Za-z0-9_]){re.escape(candidate_id)}(?![A-Za-z0-9_])', text):
            return candidate_id, "regex"
    for name, candidate_id in sorted(name_to_id.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf'(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])', text, flags=re.I):
            return candidate_id, "regex_name"
    return None, "parse_failed"


def gold_ids(record: dict[str, Any]) -> set[str]:
    values = record.get("gold_tool_ids") or record.get("gold_tool_ids_any")
    if values is None:
        values = [record.get("gold_tool_id")]
    if not isinstance(values, list):
        values = [values]
    return {str(value) for value in values if value is not None}


def is_correct(pred: Any, record: dict[str, Any]) -> bool:
    return str(pred) in gold_ids(record)


def call_deepseek(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    timeout: int,
    max_tokens: int,
    retries: int,
    json_mode: bool,
    thinking: str,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a precise tool-selection judge. Return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if thinking != "omit":
        payload["thinking"] = {"type": thinking}
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_error = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            content = parsed["choices"][0]["message"]["content"]
            return {
                "ok": True,
                "content": content,
                "usage": parsed.get("usage"),
                "error": None,
                "raw_model": parsed.get("model"),
            }
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            KeyError,
            json.JSONDecodeError,
            http.client.RemoteDisconnected,
            ConnectionError,
            OSError,
        ) as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
    return {
        "ok": False,
        "content": "",
        "usage": None,
        "error": last_error,
    }


def process_one(
    idx: int,
    record: dict[str, Any],
    sample: dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    timeout: int,
    max_tokens: int,
    retries: int,
    prompt_style: str,
    candidate_scope: str,
    json_mode: bool,
    thinking: str,
) -> tuple[int, dict[str, Any]]:
    prompt_sample = restrict_sample_to_top2(sample, record) if candidate_scope == "top2" else sample
    prompt = build_prompt(sample, record, prompt_style, candidate_scope)
    result = call_deepseek(
        api_key, base_url, model, prompt, timeout, max_tokens, retries, json_mode, thinking
    )
    candidate_ids = {str(t["id"]) for t in prompt_sample["candidate_tools"]}
    name_to_id = {}
    for tool in prompt_sample["candidate_tools"]:
        tool_id = str(tool["id"])
        name = str(tool.get("name", tool_id)).strip()
        name_to_id[name] = tool_id
        name_to_id[name.lower()] = tool_id
    pred, parse_method = parse_tool_id(result["content"], candidate_ids, name_to_id)
    if pred is None:
        pred = str(record["pred_tool_id"])
    routed_correct = is_correct(pred, record)
    base_correct = bool(record["correct"])
    return idx, {
        "sample_id": record["sample_id"],
        "query": record["query"],
        "gold_tool_id": record["gold_tool_id"],
        "gold_tool_ids": sorted(gold_ids(record)),
        "base_pred_tool_id": record["pred_tool_id"],
        "base_correct": base_correct,
        "deepseek_pred_tool_id": pred,
        "deepseek_correct": routed_correct,
        "routed_pred_tool_id": pred,
        "routed_correct": routed_correct,
        "api_called": True,
        "fixed": (not base_correct) and routed_correct,
        "broken": base_correct and (not routed_correct),
        "parse_method": parse_method,
        "api_ok": result["ok"],
        "api_error": result["error"],
        "deepseek_response": result["content"],
        "usage": result["usage"],
        "prompt_style": prompt_style,
        "candidate_scope": candidate_scope,
        "api_model": model,
        "served_model_reported": result.get("raw_model"),
        "enable_thinking": thinking == "enabled",
        "H_tool_norm": record.get("H_tool_norm"),
        "H_use": record.get("H_use"),
        "H_vocab": record.get("H_vocab"),
        "P_top1": record.get("P_top1"),
        "margin": record.get("margin"),
        "top1_tool_id": record.get("top1_tool_id"),
        "top2_tool_id": record.get("top2_tool_id"),
        "candidate_tools": record.get("candidate_tools"),
        "tool_map": record.get("tool_map"),
        "base_error_type": record.get("error_type"),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    called = [r for r in rows if r.get("api_called")]
    base_acc = sum(bool(r["base_correct"]) for r in rows) / n if n else None
    routed_acc = sum(bool(r["routed_correct"]) for r in rows) / n if n else None
    called_base_acc = sum(bool(r["base_correct"]) for r in called) / len(called) if called else None
    called_deepseek_acc = sum(bool(r["deepseek_correct"]) for r in called) / len(called) if called else None
    usage = [r.get("usage") or {} for r in called]
    return {
        "num_samples": n,
        "api_called": len(called),
        "base_accuracy": base_acc,
        "routed_accuracy": routed_acc,
        "accuracy_delta": routed_acc - base_acc if base_acc is not None and routed_acc is not None else None,
        "called_subset_base_accuracy": called_base_acc,
        "called_subset_deepseek_accuracy": called_deepseek_acc,
        "fix": sum(bool(r.get("fixed")) for r in rows),
        "break": sum(bool(r.get("broken")) for r in rows),
        "net": sum(bool(r.get("fixed")) for r in rows) - sum(bool(r.get("broken")) for r in rows),
        "parse_failed": sum(r.get("parse_method") == "parse_failed" for r in called),
        "api_failed": sum(not r.get("api_ok") for r in called),
        "prompt_tokens": sum(int(u.get("prompt_tokens", 0) or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens", 0) or 0) for u in usage),
        "total_tokens": sum(int(u.get("total_tokens", 0) or 0) for u in usage),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument(
        "--prompt-style",
        default="base_selector",
        choices=["reselector", "base_selector", "phase1_like_selector", "strict_base_selector"],
    )
    parser.add_argument("--candidate-scope", default="all", choices=["all", "top2"])
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--trigger-score", default="H_tool", choices=["H_tool", "margin", "P_top1", "H_use", "H_vocab"])
    parser.add_argument("--trigger-rate", type=float, default=1.0,
                        help="Use 1.0 to collect full-population outputs before offline routing.")
    parser.add_argument("--max-triggered", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--thinking", default="disabled", choices=["omit", "disabled", "enabled"])
    args = parser.parse_args()

    if not 0 < args.trigger_rate <= 1:
        parser.error("--trigger-rate must lie in (0, 1].")

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"{args.api_key_env} is not set")

    records = read_jsonl(Path(args.predictions))
    samples = load_samples(Path(args.samples))
    triggered = sorted(trigger_indices(records, args.trigger_score, args.trigger_rate))
    if args.max_triggered > 0:
        triggered = triggered[: args.max_triggered]
    triggered_set = set(triggered)
    output_path = Path(args.output)
    summary_path = Path(args.summary_output) if args.summary_output else output_path.with_suffix(".summary.json")

    rows: list[dict[str, Any]] = []
    for i, record in enumerate(records):
        rows.append(
            {
                "sample_id": record["sample_id"],
                "query": record["query"],
                "gold_tool_id": record["gold_tool_id"],
                "gold_tool_ids": sorted(gold_ids(record)),
                "base_pred_tool_id": record["pred_tool_id"],
                "base_correct": bool(record["correct"]),
                "deepseek_pred_tool_id": None,
                "deepseek_correct": None,
                "routed_pred_tool_id": record["pred_tool_id"],
                "routed_correct": bool(record["correct"]),
                "api_called": False,
                "fixed": False,
                "broken": False,
                "H_tool_norm": record.get("H_tool_norm"),
                "H_use": record.get("H_use"),
                "H_vocab": record.get("H_vocab"),
                "P_top1": record.get("P_top1"),
                "margin": record.get("margin"),
                "top1_tool_id": record.get("top1_tool_id"),
                "top2_tool_id": record.get("top2_tool_id"),
                "candidate_tools": record.get("candidate_tools"),
                "tool_map": record.get("tool_map"),
                "base_error_type": record.get("error_type"),
            }
        )

    print(f"Calling DeepSeek for {len(triggered)} / {len(records)} samples with {args.workers} workers.")
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(
                process_one,
                idx,
                records[idx],
                samples[records[idx]["sample_id"]],
                api_key,
                args.base_url,
                args.model,
                args.timeout,
                args.max_tokens,
                args.retries,
                args.prompt_style,
                args.candidate_scope,
                not args.no_json_mode,
                args.thinking,
            ): idx
            for idx in triggered
            if idx in triggered_set
        }
        done = 0
        for fut in futures.as_completed(future_map):
            try:
                idx, result = fut.result()
            except Exception as exc:  # Keep a full run from dying on one malformed/API failure.
                idx = future_map[fut]
                result = {
                    **rows[idx],
                    "api_called": True,
                    "api_ok": False,
                    "api_error": f"{type(exc).__name__}: {exc}",
                    "parse_method": "exception",
                    "deepseek_response": "",
                    "deepseek_correct": False,
                    "routed_correct": False,
                    "fixed": False,
                    "broken": bool(rows[idx].get("base_correct")),
                }
            rows[idx] = result
            done += 1
            if done % 25 == 0 or done == len(future_map):
                print(f"completed {done}/{len(future_map)}")
                write_jsonl(output_path, rows)
                summary_path.write_text(json.dumps(summarize(rows), ensure_ascii=False, indent=2), encoding="utf-8")

    write_jsonl(output_path, rows)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
