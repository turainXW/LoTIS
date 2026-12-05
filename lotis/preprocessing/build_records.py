"""Join explicit experiment inputs into analysis records without historical paths.

The JSON manifest supplies every input path, relative to the manifest itself.
Joins are by sample ID, never row position. No benchmark records are bundled.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from lotis.analysis.common import read_jsonl, write_csv, write_jsonl
from .finalize_samples import gold_ids, validate_samples


PRIMARY_BASE = "Qwen2.5-7B"
PRIMARY_STRONG = "DeepSeek-V4-Flash"
SOURCES = {
    "MetaTool": ("metatool", "MetaTool"),
    "StableToolBench APISelect": ("stabletoolbench_api_select", "STBench-APISelect"),
    "BFCL Clean-Prefix": ("bfcl_clean_prefix", "BFCL-CleanPrefix"),
}


def index_records(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        sid = str(row["sample_id"])
        if not sid or sid in result:
            raise ValueError(f"Empty or duplicate sample ID: {sid!r}")
        result[sid] = row
    return result


def first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    raise ValueError(f"{row.get('sample_id')}: missing any of {keys}")


def base_prediction(row: dict[str, Any]) -> str:
    return str(first(row, "pred_tool_id", "base_pred_tool_id", "top1_tool_id"))


def strong_prediction(row: dict[str, Any]) -> str:
    return str(first(row, "strong_pred_tool_id", "deepseek_pred_tool_id", "qwen_pred_tool_id", "routed_pred_tool_id"))


def token_usage(row: dict[str, Any]) -> tuple[int, int, int]:
    usage = row.get("usage")
    if not isinstance(usage, dict):
        if row.get("api_ok") is False:
            return 0, 0, 0
        raise ValueError(f"{row.get('sample_id')}: missing API token usage")
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    total = int(usage.get("total_tokens", prompt + completion) or 0)
    if min(prompt, completion, total) < 0 or total < prompt + completion:
        raise ValueError(f"{row.get('sample_id')}: inconsistent token usage")
    return prompt, completion, total


def validate_probabilities(base: dict[str, Any], sample: dict[str, Any]) -> None:
    probabilities = {str(key): float(value) for key, value in base["candidate_probs"].items()}
    if any(not math.isfinite(value) or value < 0 for value in probabilities.values()):
        raise ValueError(f"{sample['sample_id']}: invalid candidate probability")
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"{sample['sample_id']}: candidate probabilities must sum to one")
    candidates = {str(tool["id"]) for tool in sample["candidate_tools"]}
    if probabilities.keys() != candidates:
        raise ValueError(f"{sample['sample_id']}: candidate set mismatch")


def cluster_id(sample: dict[str, Any], source: str) -> str:
    sid = str(sample["sample_id"])
    if source != "BFCL Clean-Prefix":
        return sid
    metadata = sample.get("metadata") or {}
    nested = metadata.get("metadata") or {}
    explicit = metadata.get("trajectory_id") or nested.get("trajectory_id")
    if explicit:
        return str(explicit)
    # Same split key as the submitted decision records, before the turn suffix.
    result = re.sub(r"_turn\d+$", "", sid)
    if result == sid:
        raise ValueError(f"{sid}: BFCL requires a trajectory ID or a _turnN suffix")
    return result


def load_aligned(path: Path, samples: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    records = index_records(read_jsonl(path))
    missing = samples.keys() - records.keys()
    if missing:
        raise ValueError(f"{path.name}: missing {len(missing)} evaluation decisions")
    for sid, sample in samples.items():
        row = records[sid]
        if row.get("query") is not None and row["query"] != sample["query"]:
            raise ValueError(f"{sid}: query mismatch in {path.name}")
        if row.get("gold_tool_id") is not None and str(row["gold_tool_id"]) not in gold_ids(sample):
            raise ValueError(f"{sid}: gold mismatch in {path.name}")
        if row.get("candidate_tools") is not None:
            ids = [str(tool["id"]) if isinstance(tool, dict) else str(tool) for tool in row["candidate_tools"]]
            if ids != [str(tool["id"]) for tool in sample["candidate_tools"]]:
                raise ValueError(f"{sid}: candidate order mismatch in {path.name}")
    return {sid: records[sid] for sid in samples}


def build_source(spec: dict[str, Any], manifest_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = spec["source"]
    if source not in SOURCES:
        raise ValueError(f"Unknown source: {source}")
    sample_rows = read_jsonl(manifest_dir / spec["samples"])
    validate_samples(sample_rows)
    samples = index_records(sample_rows)
    if spec.get("expected_count") is not None and len(samples) != int(spec["expected_count"]):
        raise ValueError(f"{source}: expected {spec['expected_count']} decisions, got {len(samples)}")
    bases = {name: load_aligned(manifest_dir / path, samples) for name, path in spec["bases"].items()}
    strongs = {name: load_aligned(manifest_dir / path, samples) for name, path in spec["strongs"].items()}
    if PRIMARY_BASE not in bases or PRIMARY_STRONG not in strongs:
        raise ValueError("The primary Qwen2.5-7B / DeepSeek-V4-Flash pair is required.")
    glm = load_aligned(manifest_dir / spec["glm_air"], samples) if spec.get("glm_air") else None
    compact_rows, transitions = [], []
    for sid, sample in samples.items():
        candidates = {str(tool["id"]) for tool in sample["candidate_tools"]}
        gold = set(gold_ids(sample))
        for name, records in strongs.items():
            if strong_prediction(records[sid]) not in candidates:
                raise ValueError(f"{sid}: {name} output must already apply the retain-base parser fallback")
            reported = records[sid].get("verifier_model")
            if name == "Qwen3.5-35B-A3B" and reported and reported != "qwen3.5-35b-a3b":
                raise ValueError(f"{sid}: unexpected strong model {reported}")
        for name, records in bases.items():
            base = records[sid]
            if base_prediction(base) not in candidates:
                raise ValueError(f"{sid}: base prediction is outside the candidate set")
            validate_probabilities(base, sample)
            for strong_name, strong_records in strongs.items():
                transitions.append({
                    "source": SOURCES[source][1], "sample_id": sid, "base_model": name,
                    "verifier": "DeepSeek-chat" if strong_name == PRIMARY_STRONG else strong_name,
                    "base_pred": base_prediction(base), "base_correct": base_prediction(base) in gold,
                    "strong_pred": strong_prediction(strong_records[sid]),
                    "strong_correct": strong_prediction(strong_records[sid]) in gold,
                    "H_tool_norm": float(base["H_tool_norm"]),
                    "one_minus_P_top1": 1.0 - float(base["P_top1"]),
                    "neg_margin": -float(base["margin"]), "H_vocab": float(base["H_vocab"]),
                })
        base, strong = bases[PRIMARY_BASE][sid], strongs[PRIMARY_STRONG][sid]
        b_ok, s_ok = base_prediction(base) in gold, strong_prediction(strong) in gold
        prompt, completion, total = token_usage(strong)
        row = {
            "source": source, "sample_id": sid, "cluster_id": cluster_id(sample, source),
            "base_model": PRIMARY_BASE, "strong_model": PRIMARY_STRONG,
            "candidate_entropy": float(base["H_tool_norm"]),
            "top1_uncertainty": 1.0 - float(base["P_top1"]),
            "margin_ambiguity": 1.0 - float(base["margin"]),
            # Preserve the frozen routing preprocessing, including its zero-margin convention.
            "routing_margin_score": -float(base.get("margin", 1.0) or 1.0),
            "vocabulary_entropy": float(base["H_vocab"]),
            "base_pred": base_prediction(base), "base_correct": b_ok,
            "strong_pred": strong_prediction(strong), "strong_correct": s_ok,
            "repair": not b_ok and s_ok, "damage": b_ok and not s_ok,
            "still_wrong": not b_ok and not s_ok, "keep_correct": b_ok and s_ok,
            "strong_prompt_tokens": prompt, "strong_completion_tokens": completion,
            "strong_tokens": total,
        }
        for name, field in (("Qwen2.5-3B", "abc_qwen2_5_3b_pred"), ("Llama-3.1-8B", "abc_llama3_1_8b_pred")):
            if name in bases:
                row[field] = base_prediction(bases[name][sid])
        if glm is not None:
            risk = glm[sid].get("risk")
            if risk is None or not 0 <= int(risk) <= 100:
                raise ValueError(f"{sid}: missing or invalid GLM risk; no silent default is assigned")
            g_prompt, g_completion, g_total = token_usage(glm[sid])
            row.update(glm_air_risk=int(risk), glm_router_prompt_tokens=g_prompt,
                       glm_router_completion_tokens=g_completion, glm_router_tokens=g_total)
        compact_rows.append(row)
    return compact_rows, transitions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    specs = manifest["sources"]
    names = [spec["source"] for spec in specs]
    if not names or len(set(names)) != len(names):
        parser.error("Manifest sources must be nonempty and unique.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory.")
    # Validate all inputs before creating any analysis output.
    built = [(spec, *build_source(spec, args.manifest.resolve().parent)) for spec in specs]
    transitions = []
    for spec, rows, source_transitions in built:
        write_jsonl(args.output_dir / (SOURCES[spec["source"]][0] + ".jsonl"), rows)
        transitions.extend(source_transitions)
    write_csv(args.output_dir / "all_model_transition_records.csv", transitions)
    print(json.dumps({"decisions": sum(len(rows) for _, rows, _ in built), "transitions": len(transitions)}))


if __name__ == "__main__":
    main()
