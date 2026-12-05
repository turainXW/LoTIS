from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ToolSpec:
    id: str
    name: str
    description: str


@dataclass(frozen=True)
class ToolSelectionSample:
    sample_id: str
    query: str
    candidate_tools: list[ToolSpec]
    gold_tool_id: str
    metadata: dict[str, Any]


def _coerce_tool(raw: Any) -> ToolSpec:
    if isinstance(raw, str):
        return ToolSpec(id=raw, name=raw, description="")
    if not isinstance(raw, dict):
        raise ValueError(f"candidate tool must be a string or object, got: {raw!r}")
    return ToolSpec(
        id=str(raw["id"]),
        name=str(raw.get("name", raw["id"])),
        description=str(raw.get("description", "")),
    )


def load_jsonl(path: str | Path, max_samples: int | None = None) -> list[ToolSelectionSample]:
    samples: list[ToolSelectionSample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            try:
                sample = ToolSelectionSample(
                    sample_id=str(raw.get("sample_id", line_no)),
                    query=str(raw["query"]),
                    candidate_tools=[_coerce_tool(t) for t in raw["candidate_tools"]],
                    gold_tool_id=str(raw["gold_tool_id"]),
                    metadata={k: v for k, v in raw.items() if k not in {"sample_id", "query", "candidate_tools", "gold_tool_id"}},
                )
            except KeyError as exc:
                raise ValueError(f"{path}:{line_no} missing required key {exc}") from exc
            samples.append(sample)
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def read_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n")
