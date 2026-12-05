#!/usr/bin/env python3
"""Run the GLM-4.5-Air external risk score through an OpenAI-compatible API.

The router is an external baseline for selective escalation. It
does not choose the final tool and does not see gold labels, verifier outputs,
or LoTIS features. It only assigns an escalation risk score to the base
selector's current tool choice.
"""

from __future__ import annotations

import argparse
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
PROMPT_STYLE = "openweight_risk_router_v1_20260611"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sample_id(row: dict[str, Any], idx: int) -> str:
    return str(row.get("sample_id", idx))


def load_dataset(path: Path, clean_ids_path: Path | None) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if clean_ids_path is None:
        return rows
    clean_ids = {
        sample_id(row, index)
        for index, row in enumerate(read_jsonl(clean_ids_path))
    }
    return [
        row for index, row in enumerate(rows)
        if sample_id(row, index) in clean_ids
    ]


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("sample_id") is not None and row.get("api_ok") and row.get("parse_ok"):
                ids.add(str(row["sample_id"]))
    return ids


def tool_details(row: dict[str, Any]) -> list[dict[str, str]]:
    mapping = row.get("tool_map") if isinstance(row.get("tool_map"), dict) else {}
    tools = row.get("candidate_tools")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    if isinstance(tools, list):
        for item in tools:
            if isinstance(item, dict):
                tid = str(item.get("id") or item.get("name") or item.get("tool_id") or "")
                name = str(item.get("name") or tid)
                desc = str(item.get("description") or "")
            else:
                tid = str(item)
                name = str(mapping.get(tid, tid))
                desc = ""
            if tid and tid not in seen:
                out.append({"id": tid, "name": name, "description": desc})
                seen.add(tid)
    for tid, name in mapping.items():
        stid = str(tid)
        if stid not in seen:
            out.append({"id": stid, "name": str(name), "description": ""})
            seen.add(stid)
    return out


def format_tools(row: dict[str, Any]) -> str:
    lines = []
    for item in tool_details(row):
        desc = f": {item['description']}" if item.get("description") else ""
        lines.append(f"- {item['id']} | {item['name']}{desc}")
    return "\n".join(lines)


def base_pred(row: dict[str, Any]) -> str:
    for key in ["base_pred_tool_id", "pred_tool_id", "top1_tool_id"]:
        if row.get(key) is not None:
            return str(row[key])
    return ""


def prompt_for(row: dict[str, Any]) -> str:
    base = base_pred(row)
    base_name = base
    for item in tool_details(row):
        if item["id"] == base:
            base_name = item["name"]
            break
    return f"""You are a lightweight tool-routing judge.

Your job is not to choose the final tool. Decide whether the base-selected tool is safe to accept, or whether this case should be escalated to a stronger verifier.

Use only:
- the user request or dialogue context
- the available candidate tools
- the base-selected tool

Do not use or assume access to gold labels, verifier outputs, model probabilities, entropy, margins, or LoTIS features.

Risk definition:
0 = definitely safe to accept the base prediction
50 = uncertain or borderline
100 = definitely should escalate to the verifier

Risk anchors:
0-20: base-selected tool is clearly correct and unambiguous
21-40: mostly safe, with minor ambiguity
41-60: uncertain, underspecified, or multiple plausible tools
61-80: likely mismatch or missing key capability
81-100: clearly unsafe; strong need to verify

Return exactly one compact JSON object and nothing else.
The reason must be no more than 8 English words:
{{"risk": <integer 0-100>, "decision": "accept" or "verify", "reason": "<=8 words>"}}

User request or dialogue context:
{row.get("query") or row.get("dialogue_context") or ""}

Available candidate tools:
{format_tools(row)}

Base-selected tool:
{base} | {base_name}
"""


PROMPT_TEMPLATE_SHA256 = hashlib.sha256(prompt_for({"query": "{query}", "candidate_tools": ["{tool}"], "base_pred_tool_id": "{tool}"}).encode("utf-8")).hexdigest()


def parse_router_response(text: str) -> tuple[int | None, str | None, str | None, str]:
    raw = text.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    blob = raw[start : end + 1] if start >= 0 and end > start else raw
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError:
        match = re.search(r"\b(?:risk|Risk)\b[^0-9-]*(-?\d{1,3})", raw)
        if not match:
            return None, None, None, "parse_failed"
        risk = int(match.group(1))
        if not (0 <= risk <= 100):
            return None, None, None, "risk_out_of_range"
        return risk, None, None, "regex_risk"
    if not isinstance(parsed, dict) or "risk" not in parsed:
        return None, None, None, "missing_risk"
    try:
        risk = int(parsed["risk"])
    except (TypeError, ValueError):
        return None, None, None, "invalid_risk"
    if not (0 <= risk <= 100):
        return None, None, None, "risk_out_of_range"
    decision = parsed.get("decision")
    reason = parsed.get("reason")
    return risk, str(decision) if decision is not None else None, str(reason) if reason is not None else None, "json"


def call_chat(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
    timeout: int,
    max_tokens: int,
    retries: int,
    response_format: bool,
    enable_thinking: bool | None,
    stream: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise router. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = {"type": "json_object"}
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error: str | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(base_url, data=data, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            latency = time.time() - t0
            if stream:
                content_parts: list[str] = []
                usage = None
                raw_chunks: list[dict[str, Any]] = []
                raw_lines: list[str] = []
                for line in raw.splitlines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_line = line[len("data:") :].strip()
                    raw_lines.append(data_line)
                    if data_line == "[DONE]":
                        continue
                    chunk = json.loads(data_line)
                    raw_chunks.append(chunk)
                    if chunk.get("usage") is not None:
                        usage = chunk.get("usage")
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                return {
                    "ok": True,
                    "content": "".join(content_parts),
                    "usage": usage,
                    "raw_model": raw_chunks[0].get("model") if raw_chunks else None,
                    "raw_response": {"stream_chunks": raw_chunks, "raw_lines": raw_lines[-3:]},
                    "latency_sec": latency,
                    "error": None,
                }
            parsed = json.loads(raw)
            return {
                "ok": True,
                "content": parsed["choices"][0]["message"].get("content", ""),
                "usage": parsed.get("usage"),
                "raw_model": parsed.get("model"),
                "raw_response": parsed,
                "latency_sec": latency,
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            last_error = f"HTTP {exc.code}: {body[:1000]}"
        except (
            urllib.error.URLError,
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
    return {"ok": False, "content": "", "usage": None, "raw_model": None, "raw_response": None, "latency_sec": None, "error": last_error}


def usage_totals(rows: list[dict[str, Any]]) -> dict[str, int]:
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for row in rows:
        usage = row.get("usage") or {}
        for key in totals:
            totals[key] += int(usage.get(key) or 0)
    return totals


def summarize(path: Path) -> dict[str, Any]:
    raw_rows = read_jsonl(path) if path.exists() else []
    latest: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows):
        latest[sample_id(row, idx)] = row
    rows = list(latest.values())
    ok_rows = [r for r in rows if r.get("api_ok")]
    parsed_rows = [r for r in ok_rows if r.get("parse_ok")]
    risks = [int(r["risk"]) for r in parsed_rows if r.get("risk") is not None]
    return {
        "output_path": str(path),
        "raw_rows": len(raw_rows),
        "unique_samples": len(rows),
        "rows": len(rows),
        "api_ok": len(ok_rows),
        "parse_ok": len(parsed_rows),
        "api_failed": len(rows) - len(ok_rows),
        "parse_failed": len(ok_rows) - len(parsed_rows),
        "risk_min": min(risks) if risks else None,
        "risk_max": max(risks) if risks else None,
        "risk_mean": sum(risks) / len(risks) if risks else None,
        **{f"router_{k}": v for k, v in usage_totals(rows).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Dataset label stored in output rows")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean-ids", type=Path)
    parser.add_argument("--model", default=os.environ.get("ROUTER_MODEL", "glm-4.5-air"))
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--enable-thinking", choices=["true", "false", "omit"], default="false")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key env: {args.api_key_env}")
    base_url = args.base_url
    if base_url.rstrip("/").endswith("/v1"):
        base_url = base_url.rstrip("/") + "/chat/completions"

    rows = load_dataset(args.input, args.clean_ids)
    if args.offset:
        rows = rows[args.offset :]
    if args.limit > 0:
        rows = rows[: args.limit]

    out_path = args.output
    summary_path = out_path.with_suffix(".summary.json")
    done = completed_ids(out_path) if args.resume else set()
    enable_thinking = None if args.enable_thinking == "omit" else args.enable_thinking == "true"

    for idx, row in enumerate(rows):
        sid = sample_id(row, idx + args.offset)
        if sid in done:
            continue
        prompt = prompt_for(row)
        result = call_chat(
            api_key=api_key,
            base_url=base_url,
            model=args.model,
            prompt=prompt,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            retries=args.retries,
            response_format=not args.no_json_mode,
            enable_thinking=enable_thinking,
            stream=args.stream,
        )
        risk, decision, reason, parse_method = parse_router_response(result["content"]) if result["ok"] else (None, None, None, "api_failed")
        output = {
            "dataset": args.dataset,
            "sample_id": sid,
            "model": args.model,
            "raw_model": result.get("raw_model"),
            "prompt_style": PROMPT_STYLE,
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
            "base_pred_tool_id": base_pred(row),
            "risk": risk,
            "decision": decision,
            "reason": reason,
            "parse_method": parse_method,
            "parse_ok": risk is not None,
            "api_ok": result["ok"],
            "api_error": result["error"],
            "raw_response_text": result["content"],
            "usage": result["usage"],
            "latency_sec": result["latency_sec"],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "max_tokens": args.max_tokens,
            "response_format_json": not args.no_json_mode,
            "enable_thinking": enable_thinking,
            "clean_id_filter": args.clean_ids is not None,
        }
        append_jsonl(out_path, output)
        print(json.dumps({"sample_id": sid, "api_ok": output["api_ok"], "risk": risk, "parse_method": parse_method, "usage": result["usage"], "error": result["error"]}, ensure_ascii=False), flush=True)
        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    summary = summarize(out_path)
    summary.update(
        {
            "dataset": args.dataset,
            "model": args.model,
            "prompt_style": PROMPT_STYLE,
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
            "base_url": base_url,
            "limit": args.limit,
            "offset": args.offset,
        }
    )
    write_json(summary_path, summary)
    print(summary_path)


if __name__ == "__main__":
    main()
