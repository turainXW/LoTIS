#!/usr/bin/env python3
"""Run deterministic full-candidate escalation with Qwen3.5-35B-A3B.

This runner intentionally freezes the 2026-05-25 base-selector prompt style
used by the Stage-2 DeepSeek MetaTool cache, but writes provider/model/prompt
metadata on every row so later verifier caches are auditable.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
PROMPT_STYLE = "base_selector_fixed_20260525"
PROMPT_TEMPLATE = (
    "You are an AI agent. Your task is to select the most appropriate tool for the user request.\n\n"
    "Available tools:\n"
    "{tool_lines}"
    "\n\nUser request:\n"
    "{query}"
    '\n\nReturn only the tool ID in JSON format: {{"tool_id": "<ID>"}}'
)
PROMPT_TEMPLATE_SHA256 = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def normalize_tools(sample: dict[str, Any]) -> list[dict[str, str]]:
    tools: list[dict[str, str]] = []
    for tool in sample.get("candidate_tools", []):
        if isinstance(tool, dict):
            tool_id = str(tool.get("id", tool.get("name", ""))).strip()
            name = str(tool.get("name", tool_id)).strip()
            desc = str(tool.get("description", "")).strip()
        else:
            tool_id = str(tool).strip()
            name = tool_id
            desc = ""
        if tool_id:
            tools.append({"id": tool_id, "name": name or tool_id, "description": desc})
    return tools


def build_prompt(sample: dict[str, Any]) -> str:
    tool_lines = "\n".join(
        f"{tool['id']}. {tool.get('name', tool['id'])}: {tool.get('description', '')}".rstrip()
        for tool in normalize_tools(sample)
    )
    return PROMPT_TEMPLATE.format(tool_lines=tool_lines, query=sample["query"])


def extract_json_object(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        return obj
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_tool_id(text: str, tools: list[dict[str, str]]) -> tuple[str | None, str]:
    candidate_ids = {tool["id"] for tool in tools}
    name_to_id: dict[str, str] = {}
    for tool in tools:
        name_to_id[tool["name"]] = tool["id"]
        name_to_id[tool["name"].lower()] = tool["id"]

    obj = extract_json_object(text)
    if isinstance(obj, dict):
        value = str(obj.get("tool_id", "")).strip()
        if value in candidate_ids:
            return value, "json"
        for candidate_id in candidate_ids:
            if value.lower() == candidate_id.lower():
                return candidate_id, "json_casefold_id"
        if value in name_to_id:
            return name_to_id[value], "json_name"
        lowered = value.lower()
        if lowered in name_to_id:
            return name_to_id[lowered], "json_name"

    for candidate_id in sorted(candidate_ids, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(candidate_id)}(?![A-Za-z0-9_])", text):
            return candidate_id, "regex"
    for name, candidate_id in sorted(name_to_id.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text, flags=re.I):
            return candidate_id, "regex_name"
    return None, "parse_failed"


def gold_ids(sample: dict[str, Any], base: dict[str, Any]) -> set[str]:
    values = sample.get("gold_tool_ids") or base.get("gold_tool_ids") or base.get("gold_tool_ids_any")
    if values is None:
        values = [sample.get("gold_tool_id", base.get("gold_tool_id"))]
    if not isinstance(values, list):
        values = [values]
    return {str(value) for value in values if value is not None and str(value) != ""}


def base_pred(base: dict[str, Any]) -> str:
    value = base.get("pred_tool_id", base.get("base_pred_tool_id", base.get("top1_tool_id")))
    return str(value) if value is not None else ""


def base_correct(sample: dict[str, Any], base: dict[str, Any]) -> bool:
    if "correct" in base:
        return bool(base["correct"])
    if "base_correct" in base:
        return bool(base["base_correct"])
    return base_pred(base) in gold_ids(sample, base)


def call_qwen(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    timeout: int,
    max_tokens: int,
    retries: int,
    json_mode: bool,
    enable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise tool-selection judge. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error: str | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            return {
                "ok": True,
                "content": parsed["choices"][0]["message"].get("content", ""),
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
                time.sleep(min(2**attempt, 8))
    return {"ok": False, "content": "", "usage": None, "error": last_error, "raw_model": None}


def output_row(
    sample: dict[str, Any],
    base: dict[str, Any],
    result: dict[str, Any],
    provider: str,
    model: str,
    base_url: str,
    max_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    tools = normalize_tools(sample)
    pred, parse_method = parse_tool_id(result["content"], tools)
    if pred is None:
        pred = base_pred(base)
    gids = gold_ids(sample, base)
    strong_correct = str(pred) in gids
    b_correct = base_correct(sample, base)

    row = {
        "sample_id": sample["sample_id"],
        "query": sample.get("query", base.get("query")),
        "gold_tool_id": sample.get("gold_tool_id", base.get("gold_tool_id")),
        "gold_tool_ids": sorted(gids),
        "base_pred_tool_id": base_pred(base),
        "base_correct": b_correct,
        "qwen_pred_tool_id": pred,
        "qwen_correct": strong_correct,
        "strong_pred_tool_id": pred,
        "strong_correct": strong_correct,
        "routed_pred_tool_id": pred,
        "routed_correct": strong_correct,
        "api_called": True,
        "fixed": (not b_correct) and strong_correct,
        "broken": b_correct and (not strong_correct),
        "parse_method": parse_method,
        "api_ok": result["ok"],
        "api_error": result["error"],
        "qwen_response": result["content"],
        "usage": result["usage"],
        "verifier_provider": provider,
        "verifier_model": model,
        "verifier_raw_model": result.get("raw_model"),
        "api_base_url": base_url,
        "enable_thinking": enable_thinking,
        "max_tokens": max_tokens,
        "prompt_style": PROMPT_STYLE,
        "candidate_scope": "all",
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "H_tool_norm": base.get("H_tool_norm"),
        "H_use": base.get("H_use"),
        "H_vocab": base.get("H_vocab"),
        "P_top1": base.get("P_top1"),
        "margin": base.get("margin"),
        "top1_tool_id": base.get("top1_tool_id"),
        "top2_tool_id": base.get("top2_tool_id"),
        "candidate_tools": [tool["id"] for tool in tools],
        "tool_map": {tool["id"]: tool["name"] for tool in tools},
        "base_error_type": base.get("error_type", base.get("base_error_type")),
    }
    if base.get("sequence_scoring") is not None:
        row["sequence_scoring"] = base.get("sequence_scoring")
    return row


def summarize(rows: list[dict[str, Any]], dataset_name: str) -> dict[str, Any]:
    n = len(rows)
    usage = [row.get("usage") or {} for row in rows]
    base_acc = sum(bool(row.get("base_correct")) for row in rows) / n if n else None
    strong_acc = sum(bool(row.get("strong_correct")) for row in rows) / n if n else None
    return {
        "dataset": dataset_name,
        "num_samples": n,
        "api_called": sum(bool(row.get("api_called")) for row in rows),
        "base_accuracy": base_acc,
        "strong_accuracy": strong_acc,
        "accuracy_delta": strong_acc - base_acc if base_acc is not None and strong_acc is not None else None,
        "fix": sum(bool(row.get("fixed")) for row in rows),
        "break": sum(bool(row.get("broken")) for row in rows),
        "net": sum(bool(row.get("fixed")) for row in rows) - sum(bool(row.get("broken")) for row in rows),
        "parse_failed": sum(row.get("parse_method") == "parse_failed" for row in rows),
        "api_failed": sum(not row.get("api_ok") for row in rows),
        "prompt_tokens": sum(int(item.get("prompt_tokens", 0) or 0) for item in usage),
        "completion_tokens": sum(int(item.get("completion_tokens", 0) or 0) for item in usage),
        "total_tokens": sum(int(item.get("total_tokens", 0) or 0) for item in usage),
        "verifier_provider": rows[0].get("verifier_provider") if rows else None,
        "verifier_model": rows[0].get("verifier_model") if rows else None,
        "prompt_style": PROMPT_STYLE,
        "candidate_scope": "all",
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-prompt Qwen verifier cache generation.")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default="")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default="qwen3.5-35b-a3b")
    parser.add_argument("--provider", default="qwen")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"{args.api_key_env} is not set")

    samples = read_jsonl(Path(args.samples))
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    base_by_id = {str(row["sample_id"]): row for row in read_jsonl(Path(args.predictions))}
    missing = [sample["sample_id"] for sample in samples if str(sample["sample_id"]) not in base_by_id]
    if missing:
        raise SystemExit(f"Missing {len(missing)} base prediction rows; first missing sample_id={missing[0]}")

    output_path = Path(args.output)
    summary_path = Path(args.summary_output) if args.summary_output else output_path.with_suffix(".summary.json")
    existing_by_id: dict[str, dict[str, Any]] = {}
    if output_path.exists() and not args.overwrite:
        existing_by_id = {
            str(row["sample_id"]): row
            for row in read_jsonl(output_path)
            if row.get("api_called") and row.get("api_ok") and row.get("parse_method") != "parse_failed"
        }

    rows: list[dict[str, Any] | None] = [existing_by_id.get(str(sample["sample_id"])) for sample in samples]
    pending = [(idx, sample) for idx, sample in enumerate(samples) if rows[idx] is None]
    print(
        f"Calling {args.provider} verifier for {len(pending)} / {len(samples)} samples "
        f"with {args.workers} workers; prompt_sha={PROMPT_TEMPLATE_SHA256[:12]}."
    )
    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {}
        for idx, sample in pending:
            prompt = build_prompt(sample)
            future = pool.submit(
                call_qwen,
                api_key,
                args.base_url,
                args.model,
                prompt,
                args.timeout,
                args.max_tokens,
                args.retries,
                not args.no_json_mode,
                args.enable_thinking,
            )
            future_map[future] = idx
        completed = 0
        for future in futures.as_completed(future_map):
            idx = future_map[future]
            sample = samples[idx]
            result = future.result()
            rows[idx] = output_row(
                sample,
                base_by_id[str(sample["sample_id"])],
                result,
                args.provider,
                args.model,
                args.base_url,
                args.max_tokens,
                args.enable_thinking,
            )
            completed += 1
            if completed % 25 == 0 or completed == len(pending):
                partial_rows = [row for row in rows if row is not None]
                write_jsonl(output_path, partial_rows)
                write_json(summary_path, summarize(partial_rows, args.dataset_name or Path(args.samples).stem))
                print(f"completed {completed}/{len(pending)}")

    final_rows = [row for row in rows if row is not None]
    write_jsonl(output_path, final_rows)
    summary = summarize(final_rows, args.dataset_name or Path(args.samples).stem)
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
