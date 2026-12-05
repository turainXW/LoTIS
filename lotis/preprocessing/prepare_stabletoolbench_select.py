from __future__ import annotations

import argparse
import hashlib
import math
import json
import random
import re
from collections import Counter
from itertools import permutations
from pathlib import Path
from typing import Any


def clean_text(value: Any, max_chars: int = 1400) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def action_id(tool_name: str, api_name: str) -> str:
    return f"{clean_text(tool_name, 180)}::{clean_text(api_name, 180)}"


def parameter_summary(parameters: Any, max_params: int = 8) -> str:
    if not isinstance(parameters, list) or not parameters:
        return ""
    parts: list[str] = []
    for param in parameters[:max_params]:
        if not isinstance(param, dict):
            continue
        name = clean_text(param.get("name", ""), 80)
        type_name = clean_text(param.get("type", ""), 50)
        desc = clean_text(param.get("description", ""), 140)
        default = clean_text(param.get("default", ""), 80)
        segment = name
        if type_name:
            segment += f": {type_name}"
        if desc:
            segment += f". {desc}"
        if default:
            segment += f" Default: {default}"
        if segment:
            parts.append(segment)
    return "; ".join(parts)


def api_description(api: dict[str, Any]) -> str:
    category = clean_text(api.get("category_name", ""), 80)
    tool = clean_text(api.get("tool_name", ""), 160)
    api_name = clean_text(api.get("api_name", ""), 160)
    method = clean_text(api.get("method", ""), 40)
    desc = clean_text(api.get("api_description", ""), 650)
    req = parameter_summary(api.get("required_parameters"))
    opt = parameter_summary(api.get("optional_parameters"))
    pieces = [
        f"Category: {category}" if category else "",
        f"Tool: {tool}" if tool else "",
        f"API: {api_name}" if api_name else "",
        f"Method: {method}" if method else "",
        f"Description: {desc}" if desc else "",
        f"Required parameters: {req}" if req else "",
        f"Optional parameters: {opt}" if opt else "",
    ]
    return clean_text(" ".join(piece for piece in pieces if piece), 1200)


def dedupe_api_list(api_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for api in api_list:
        if not isinstance(api, dict):
            continue
        tool_name = clean_text(api.get("tool_name", ""), 180)
        api_name = clean_text(api.get("api_name", ""), 180)
        if not tool_name or not api_name:
            continue
        aid = action_id(tool_name, api_name)
        if aid in seen:
            continue
        seen.add(aid)
        rows.append(api)
    return rows


def candidate_tools(api_list: list[dict[str, Any]]) -> list[dict[str, str]]:
    tools: list[dict[str, str]] = []
    for api in dedupe_api_list(api_list):
        tool_name = clean_text(api.get("tool_name", ""), 180)
        api_name = clean_text(api.get("api_name", ""), 180)
        aid = action_id(tool_name, api_name)
        tools.append(
            {
                "id": aid,
                "name": aid,
                "description": api_description(api),
            }
        )
    return tools


def load_query_files(input_dir: Path, groups: list[str] | None) -> list[tuple[str, dict[str, Any]]]:
    paths = sorted(input_dir.glob("*.json"))
    if groups:
        wanted = {group if group.endswith(".json") else f"{group}.json" for group in groups}
        paths = [path for path in paths if path.name in wanted]
    rows: list[tuple[str, dict[str, Any]]] = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        for record in data:
            if isinstance(record, dict):
                rows.append((path.stem, record))
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def api_search_text(api: dict[str, Any]) -> str:
    fields = [
        api.get("category_name", ""),
        api.get("tool_name", ""),
        api.get("api_name", ""),
        api.get("api_description", ""),
        parameter_summary(api.get("required_parameters"), max_params=12),
        parameter_summary(api.get("optional_parameters"), max_params=12),
    ]
    return clean_text(" ".join(str(field) for field in fields if field), 2400)


def load_toolenv_catalog(toolenv_dir: Path) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted(toolenv_dir.glob("*/*.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(obj, dict):
            continue
        category = clean_text(path.parent.name, 120)
        tool_name = clean_text(obj.get("tool_name") or obj.get("name") or obj.get("title") or path.stem, 180)
        tool_description = clean_text(obj.get("tool_description", ""), 650)
        api_list = obj.get("api_list", [])
        if not isinstance(api_list, list):
            continue
        for api in api_list:
            if not isinstance(api, dict):
                continue
            api_name = clean_text(api.get("name") or api.get("api_name"), 180)
            if not tool_name or not api_name:
                continue
            row = {
                "category_name": category,
                "tool_name": tool_name,
                "api_name": api_name,
                "api_description": clean_text(api.get("description") or api.get("api_description") or tool_description, 900),
                "required_parameters": api.get("required_parameters", []),
                "optional_parameters": api.get("optional_parameters", []),
                "method": api.get("method", ""),
                "template_response": api.get("template_response", {}),
                "metadata_source_path": str(path),
            }
            aid = action_id(tool_name, api_name)
            if aid in seen:
                continue
            seen.add(aid)
            catalog.append(row)
    return catalog


class BM25Index:
    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            tokens = tokenize(api_search_text(doc))
            counts = Counter(tokens)
            self.doc_tokens.append(counts)
            self.doc_lens.append(sum(counts.values()))
            df.update(counts.keys())
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        n = len(docs)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return self.docs[:k]
        scores: list[tuple[float, int]] = []
        for idx, counts in enumerate(self.doc_tokens):
            score = 0.0
            dl = self.doc_lens[idx] or 1
            for term in q_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / denom
            if score > 0:
                scores.append((score, idx))
        scores.sort(key=lambda item: item[0], reverse=True)
        if len(scores) < k:
            used = {idx for _, idx in scores}
            for idx in range(len(self.docs)):
                if idx not in used:
                    scores.append((0.0, idx))
                if len(scores) >= k:
                    break
        return [self.docs[idx] for _, idx in scores[:k]]


def _api_lookup(api_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        action_id(clean_text(api.get("tool_name", ""), 180), clean_text(api.get("api_name", ""), 180)): api
        for api in dedupe_api_list(api_list)
    }


def build_retrieved_first_records(
    input_dir: Path,
    groups: list[str] | None,
    min_candidates: int,
    catalog: list[dict[str, Any]],
    retrieval_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index = BM25Index(catalog)
    records: list[dict[str, Any]] = []
    stats = {
        "raw_records": 0,
        "kept_records": 0,
        "skipped_no_relevant_api": 0,
        "skipped_gold_missing_from_local_api_list": 0,
        "skipped_too_few_candidates": 0,
        "gold_in_raw_topk": 0,
        "forced_gold_insertions": 0,
        "catalog_api_count": len(catalog),
        "retrieval_k": retrieval_k,
    }
    for source_group, raw in load_query_files(input_dir, groups):
        stats["raw_records"] += 1
        sequence = _relevant_sequence(raw)
        if not sequence:
            stats["skipped_no_relevant_api"] += 1
            continue
        gold = action_id(*sequence[0])
        local_lookup = _api_lookup(raw.get("api_list", []))
        gold_api = local_lookup.get(gold)
        if gold_api is None:
            stats["skipped_gold_missing_from_local_api_list"] += 1
            continue
        retrieved = index.search(str(raw.get("query", "")), retrieval_k)
        retrieved_lookup = _api_lookup(retrieved)
        raw_gold_in_topk = gold in retrieved_lookup
        if raw_gold_in_topk:
            stats["gold_in_raw_topk"] += 1
        else:
            stats["forced_gold_insertions"] += 1
            retrieved = retrieved[: max(0, retrieval_k - 1)] + [gold_api]
        # Keep retrieval order while deduplicating after forced insertion.
        deduped = dedupe_api_list(retrieved)
        if gold not in _api_lookup(deduped):
            deduped = deduped[: max(0, retrieval_k - 1)] + [gold_api]
        if len(deduped) < min_candidates:
            stats["skipped_too_few_candidates"] += 1
            continue
        candidates = candidate_tools(deduped[:retrieval_k])
        query_id = str(raw.get("query_id", stats["raw_records"]))
        records.append(
            {
                "sample_id": f"stabletoolbench_select_k{retrieval_k}_{source_group}_{query_id}_step0",
                "query": clean_text(raw.get("query", ""), 2600),
                "candidate_tools": candidates,
                "gold_tool_id": gold,
                "metadata": {
                    **_base_metadata(source_group, raw, len(candidates), sequence),
                    "category": "stabletoolbench-select-k",
                    "decision_type": "first_step",
                    "turn_index": 0,
                    "candidate_source": "bm25_topk_with_gold",
                    "retrieval_k": retrieval_k,
                    "gold_in_raw_retrieval_topk": raw_gold_in_topk,
                    "forced_gold_inserted": not raw_gold_in_topk,
                    "gold_tool_name": sequence[0][0],
                    "gold_api_name": sequence[0][1],
                    "has_no_tool": False,
                    "is_multistep": len(sequence) > 1,
                },
            }
        )
    stats["kept_records"] = len(records)
    return records, stats


def build_retrieved_api_remaining_records(
    input_dir: Path,
    groups: list[str] | None,
    min_candidates: int,
    catalog: list[dict[str, Any]],
    retrieval_k: int,
    max_gold_fraction: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index = BM25Index(catalog)
    records: list[dict[str, Any]] = []
    stats = {
        "raw_records": 0,
        "kept_records": 0,
        "raw_decision_points": 0,
        "skipped_no_relevant_api": 0,
        "skipped_gold_missing_from_local_api_list": 0,
        "skipped_too_few_candidates": 0,
        "gold_in_raw_topk": 0,
        "forced_gold_insertions": 0,
        "catalog_api_count": len(catalog),
        "retrieval_k": retrieval_k,
        "max_gold_fraction": max_gold_fraction,
    }
    for source_group, raw in load_query_files(input_dir, groups):
        stats["raw_records"] += 1
        sequence = _dedupe_relevant_sequence(_relevant_sequence(raw))
        if len(sequence) < 2:
            stats["skipped_no_relevant_api"] += 1
            continue
        relevant_ids = [action_id(*item) for item in sequence]
        local_lookup = _api_lookup(raw.get("api_list", []))
        if any(gold not in local_lookup for gold in relevant_ids):
            stats["skipped_gold_missing_from_local_api_list"] += 1
            continue

        query = clean_text(raw.get("query", ""), 2600)
        retrieved = index.search(str(raw.get("query", "")), max(retrieval_k, min_candidates))
        retrieved_lookup = _api_lookup(retrieved)
        stats["gold_in_raw_topk"] += sum(1 for gold in relevant_ids if gold in retrieved_lookup)

        n = len(relevant_ids)
        query_id = str(raw.get("query_id", stats["raw_records"]))
        for prefix_len in range(n):
            for prefix in permutations(relevant_ids, prefix_len):
                previous = list(prefix)
                remaining = [gold for gold in relevant_ids if gold not in previous]
                if not remaining:
                    continue
                stats["raw_decision_points"] += 1
                target_count = max(retrieval_k, min_candidates)
                if max_gold_fraction > 0:
                    target_count = max(target_count, math.ceil(len(remaining) / max_gold_fraction))

                candidate_apis = index.search(str(raw.get("query", "")), target_count)
                candidate_lookup = _api_lookup(candidate_apis)
                for gold in remaining:
                    if gold not in candidate_lookup:
                        stats["forced_gold_insertions"] += 1
                        candidate_apis.append(local_lookup[gold])
                        candidate_lookup[gold] = local_lookup[gold]
                candidate_apis = dedupe_api_list(candidate_apis)
                # If forced insertions pushed us beyond target_count, keep all remaining-gold APIs and trim only negatives.
                remaining_set = set(remaining)
                gold_apis = [api for api in candidate_apis if action_id(api.get("tool_name", ""), api.get("api_name", "")) in remaining_set]
                neg_apis = [api for api in candidate_apis if action_id(api.get("tool_name", ""), api.get("api_name", "")) not in remaining_set]
                candidate_apis = (gold_apis + neg_apis)[: max(target_count, len(gold_apis))]
                if len(candidate_apis) < min_candidates:
                    stats["skipped_too_few_candidates"] += 1
                    continue
                candidates = candidate_tools(candidate_apis)
                candidate_ids = {tool["id"] for tool in candidates}
                if not set(remaining).issubset(candidate_ids):
                    # Should not happen, but keep the derived benchmark conservative.
                    continue

                context = query
                if previous:
                    context += "\n\nAPI actions already selected for this task:\n"
                    context += "\n".join(f"{idx + 1}. {api_id}" for idx, api_id in enumerate(previous))
                    context += "\n\nSelect one next API action that is still needed for the task."
                else:
                    context += "\n\nSelect one API action that is needed for the task. If several API actions are needed, any one of the needed actions is acceptable."

                prefix_key = "root" if not previous else "__".join(previous)
                prefix_hash = hashlib.md5(prefix_key.encode("utf-8")).hexdigest()[:10]
                records.append(
                    {
                        "sample_id": f"stabletoolbench_api_remaining_k{retrieval_k}_{source_group}_{query_id}_p{prefix_len}_{prefix_hash}",
                        "query": clean_text(context, 3200),
                        "candidate_tools": candidates,
                        "gold_tool_id": remaining[0],
                        "gold_tool_ids": remaining,
                        "metadata": {
                            **_base_metadata(source_group, raw, len(candidates), sequence),
                            "category": "StableToolBench-APIRemainingSet-Expanded"
                            + f"-K{retrieval_k}BM25"
                            + (
                                f"-GoldLe{int(max_gold_fraction * 100)}pct"
                                if max_gold_fraction
                                else ""
                            ),
                            "dataset_variant": (
                                "API-endpoint-level multi-gold remaining-set expansion from StableToolBench; "
                                f"candidate APIs are BM25 top-{retrieval_k} over ToolEnv2404 with remaining gold APIs forced in"
                                + (
                                    f"; candidate sets are expanded until remaining gold APIs are at most {max_gold_fraction:.0%} of candidates"
                                    if max_gold_fraction
                                    else ""
                                )
                            ),
                            "decision_type": "api_remaining_set",
                            "prefix_len": prefix_len,
                            "previous_api_actions": previous,
                            "remaining_gold_actions": remaining,
                            "remaining_gold_count": len(remaining),
                            "candidate_source": "bm25_topk_with_remaining_gold",
                            "retrieval_k": retrieval_k,
                            "candidate_api_count": len(candidates),
                            "has_no_tool": False,
                            "is_multistep": len(sequence) > 1,
                            "correctness_rule": "pred_tool_id in gold_tool_ids",
                            "max_gold_fraction": max_gold_fraction or None,
                            "gold_fraction": len(remaining) / len(candidates),
                        },
                    }
                )
    stats["kept_records"] = len(records)
    return records, stats


def _controlled_negative_apis(
    local_apis: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    remaining_ids: list[str],
    relevant_ids: list[str],
    target_count: int,
    max_confusers: int,
    seed_key: str,
) -> list[dict[str, Any]]:
    local_lookup = _api_lookup(local_apis)
    selected: list[dict[str, Any]] = [local_lookup[gold] for gold in remaining_ids if gold in local_lookup]
    seen = {action_id(api.get("tool_name", ""), api.get("api_name", "")) for api in selected}
    remaining_tools = {
        aid.split("::", 1)[0]
        for aid in remaining_ids
        if "::" in aid
    }

    def add_candidates(candidates: list[dict[str, Any]], limit: int | None = None) -> None:
        added = 0
        for api in candidates:
            if len(selected) >= target_count:
                return
            aid = action_id(api.get("tool_name", ""), api.get("api_name", ""))
            if not aid or aid in seen:
                continue
            selected.append(api)
            seen.add(aid)
            added += 1
            if limit is not None and added >= limit:
                return

    same_tool_confusers = [
        api
        for api in local_apis
        if action_id(api.get("tool_name", ""), api.get("api_name", "")) not in seen
        and action_id(api.get("tool_name", ""), api.get("api_name", "")) not in relevant_ids
        and clean_text(api.get("tool_name", ""), 180) in remaining_tools
    ]
    add_candidates(same_tool_confusers, max_confusers)

    local_confusers = [
        api
        for api in local_apis
        if action_id(api.get("tool_name", ""), api.get("api_name", "")) not in seen
        and action_id(api.get("tool_name", ""), api.get("api_name", "")) not in relevant_ids
    ]
    add_candidates(local_confusers, max(0, max_confusers - max(0, len(selected) - len(remaining_ids))))

    rng = random.Random(seed_key)
    random_pool = list(catalog)
    rng.shuffle(random_pool)
    add_candidates(random_pool)
    rng.shuffle(selected)
    return selected


def build_controlled_api_remaining_records(
    input_dir: Path,
    groups: list[str] | None,
    min_candidates: int,
    catalog: list[dict[str, Any]],
    candidate_k: int,
    max_gold_fraction: float,
    max_confusers: int,
    seed: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stats = {
        "raw_records": 0,
        "kept_records": 0,
        "raw_decision_points": 0,
        "skipped_no_relevant_api": 0,
        "skipped_gold_missing_from_local_api_list": 0,
        "skipped_too_few_candidates": 0,
        "catalog_api_count": len(catalog),
        "candidate_k": candidate_k,
        "max_gold_fraction": max_gold_fraction,
        "max_confusers": max_confusers,
        "negative_strategy": "same-tool/local confusers plus deterministic random ToolEnv APIs",
    }
    for source_group, raw in load_query_files(input_dir, groups):
        stats["raw_records"] += 1
        sequence = _dedupe_relevant_sequence(_relevant_sequence(raw))
        if len(sequence) < 2:
            stats["skipped_no_relevant_api"] += 1
            continue
        relevant_ids = [action_id(*item) for item in sequence]
        local_apis = dedupe_api_list(raw.get("api_list", []))
        local_lookup = _api_lookup(local_apis)
        if any(gold not in local_lookup for gold in relevant_ids):
            stats["skipped_gold_missing_from_local_api_list"] += 1
            continue
        query = clean_text(raw.get("query", ""), 2600)
        query_id = str(raw.get("query_id", stats["raw_records"]))
        n = len(relevant_ids)
        for prefix_len in range(n):
            for prefix in permutations(relevant_ids, prefix_len):
                previous = list(prefix)
                remaining = [gold for gold in relevant_ids if gold not in previous]
                if not remaining:
                    continue
                stats["raw_decision_points"] += 1
                target_count = max(candidate_k, min_candidates)
                if max_gold_fraction > 0:
                    target_count = max(target_count, math.ceil(len(remaining) / max_gold_fraction))
                seed_key = f"{seed}::{source_group}::{query_id}::{prefix_len}::{'|'.join(previous)}"
                candidate_apis = _controlled_negative_apis(
                    local_apis=local_apis,
                    catalog=catalog,
                    remaining_ids=remaining,
                    relevant_ids=relevant_ids,
                    target_count=target_count,
                    max_confusers=max_confusers,
                    seed_key=seed_key,
                )
                if len(candidate_apis) < min_candidates:
                    stats["skipped_too_few_candidates"] += 1
                    continue
                candidates = candidate_tools(candidate_apis)
                candidate_ids = {tool["id"] for tool in candidates}
                if not set(remaining).issubset(candidate_ids):
                    continue

                context = query
                if previous:
                    context += "\n\nAPI actions already selected for this task:\n"
                    context += "\n".join(f"{idx + 1}. {api_id}" for idx, api_id in enumerate(previous))
                    context += "\n\nSelect one next API action that is still needed for the task."
                else:
                    context += "\n\nSelect one API action that is needed for the task. If several API actions are needed, any one of the needed actions is acceptable."
                prefix_key = "root" if not previous else "__".join(previous)
                prefix_hash = hashlib.md5(prefix_key.encode("utf-8")).hexdigest()[:10]
                records.append(
                    {
                        "sample_id": f"stabletoolbench_api_remaining_controlled_k{candidate_k}_{source_group}_{query_id}_p{prefix_len}_{prefix_hash}",
                        "query": clean_text(context, 3200),
                        "candidate_tools": candidates,
                        "gold_tool_id": remaining[0],
                        "gold_tool_ids": remaining,
                        "metadata": {
                            **_base_metadata(source_group, raw, len(candidates), sequence),
                            "category": "StableToolBench-APIRemainingSet-ControlledNeg"
                            + f"-K{candidate_k}"
                            + (
                                f"-GoldLe{int(max_gold_fraction * 100)}pct"
                                if max_gold_fraction
                                else ""
                            ),
                            "dataset_variant": (
                                "API-endpoint-level multi-gold remaining-set expansion from StableToolBench; "
                                "remaining gold endpoints are included; 1-2 same-query/same-tool confusers are preferred; "
                                "remaining negatives are deterministic random APIs from ToolEnv2404"
                                + (
                                    f"; candidate sets are expanded until remaining gold APIs are at most {max_gold_fraction:.0%} of candidates"
                                    if max_gold_fraction
                                    else ""
                                )
                            ),
                            "decision_type": "api_remaining_set",
                            "prefix_len": prefix_len,
                            "previous_api_actions": previous,
                            "remaining_gold_actions": remaining,
                            "remaining_gold_count": len(remaining),
                            "candidate_source": "controlled_gold_confusers_random_negatives",
                            "candidate_k": candidate_k,
                            "candidate_api_count": len(candidates),
                            "max_confusers": max_confusers,
                            "has_no_tool": False,
                            "is_multistep": len(sequence) > 1,
                            "correctness_rule": "pred_tool_id in gold_tool_ids",
                            "max_gold_fraction": max_gold_fraction or None,
                            "gold_fraction": len(remaining) / len(candidates),
                            "seed": seed,
                        },
                    }
                )
    stats["kept_records"] = len(records)
    return records, stats


def _relevant_sequence(record: dict[str, Any]) -> list[tuple[str, str]]:
    raw = record.get("relevant APIs", [])
    seq: list[tuple[str, str]] = []
    if not isinstance(raw, list):
        return seq
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        tool_name = clean_text(item[0], 180)
        api_name = clean_text(item[1], 180)
        if tool_name and api_name:
            seq.append((tool_name, api_name))
    return seq


def _dedupe_relevant_sequence(seq: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for tool_name, api_name in seq:
        aid = action_id(tool_name, api_name)
        if aid in seen:
            continue
        seen.add(aid)
        out.append((tool_name, api_name))
    return out


def _base_metadata(source_group: str, record: dict[str, Any], api_count: int, sequence: list[tuple[str, str]]) -> dict[str, Any]:
    query_id = str(record.get("query_id", "unknown"))
    return {
        "source": "StableToolBench",
        "source_group": source_group,
        "source_query_id": query_id,
        "candidate_source": "provided_api_list",
        "candidate_api_count": api_count,
        "relevant_api_count": len(sequence),
        "relevant_api_sequence": [action_id(tool, api) for tool, api in sequence],
        "include_no_tool": False,
        "id_mode": "toolname",
        "split_group": query_id,
    }


def build_first_step_records(input_dir: Path, groups: list[str] | None, min_candidates: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stats = {
        "raw_records": 0,
        "kept_records": 0,
        "skipped_no_relevant_api": 0,
        "skipped_gold_not_in_candidates": 0,
        "skipped_too_few_candidates": 0,
    }
    for source_group, raw in load_query_files(input_dir, groups):
        stats["raw_records"] += 1
        api_list = dedupe_api_list(raw.get("api_list", []))
        candidates = candidate_tools(api_list)
        if len(candidates) < min_candidates:
            stats["skipped_too_few_candidates"] += 1
            continue
        sequence = _relevant_sequence(raw)
        if not sequence:
            stats["skipped_no_relevant_api"] += 1
            continue
        gold = action_id(*sequence[0])
        candidate_ids = {tool["id"] for tool in candidates}
        if gold not in candidate_ids:
            stats["skipped_gold_not_in_candidates"] += 1
            continue
        query_id = str(raw.get("query_id", stats["raw_records"]))
        records.append(
            {
                "sample_id": f"stabletoolbench_select_{source_group}_{query_id}_step0",
                "query": clean_text(raw.get("query", ""), 2600),
                "candidate_tools": candidates,
                "gold_tool_id": gold,
                "metadata": {
                    **_base_metadata(source_group, raw, len(candidates), sequence),
                    "category": "stabletoolbench-select-first",
                    "decision_type": "first_step",
                    "turn_index": 0,
                    "gold_tool_name": sequence[0][0],
                    "gold_api_name": sequence[0][1],
                    "has_no_tool": False,
                    "is_multistep": len(sequence) > 1,
                },
            }
        )
    stats["kept_records"] = len(records)
    return records, stats


def build_step_records(input_dir: Path, groups: list[str] | None, min_candidates: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stats = {
        "raw_records": 0,
        "raw_relevant_steps": 0,
        "kept_records": 0,
        "skipped_no_relevant_api": 0,
        "skipped_gold_not_in_candidates": 0,
        "skipped_too_few_candidates": 0,
    }
    for source_group, raw in load_query_files(input_dir, groups):
        stats["raw_records"] += 1
        api_list = dedupe_api_list(raw.get("api_list", []))
        candidates = candidate_tools(api_list)
        if len(candidates) < min_candidates:
            stats["skipped_too_few_candidates"] += 1
            continue
        candidate_ids = {tool["id"] for tool in candidates}
        sequence = _relevant_sequence(raw)
        if not sequence:
            stats["skipped_no_relevant_api"] += 1
            continue
        query_id = str(raw.get("query_id", stats["raw_records"]))
        previous: list[str] = []
        for turn_index, (tool_name, api_name) in enumerate(sequence):
            stats["raw_relevant_steps"] += 1
            gold = action_id(tool_name, api_name)
            if gold not in candidate_ids:
                stats["skipped_gold_not_in_candidates"] += 1
                previous.append(gold)
                continue
            context = clean_text(raw.get("query", ""), 2300)
            if previous:
                context += "\n\nPrevious API actions already selected:\n" + "\n".join(
                    f"{idx + 1}. {action}" for idx, action in enumerate(previous)
                )
            records.append(
                {
                    "sample_id": f"stabletoolbench_stepselect_{source_group}_{query_id}_step{turn_index}",
                    "query": clean_text(context, 3000),
                    "candidate_tools": candidates,
                    "gold_tool_id": gold,
                    "metadata": {
                        **_base_metadata(source_group, raw, len(candidates), sequence),
                        "category": "stabletoolbench-stepselect",
                        "decision_type": "step",
                        "turn_index": turn_index,
                        "gold_tool_name": tool_name,
                        "gold_api_name": api_name,
                        "previous_gold_actions": previous.copy(),
                        "has_no_tool": False,
                        "is_multistep": len(sequence) > 1,
                    },
                }
            )
            previous.append(gold)
    stats["kept_records"] = len(records)
    return records, stats


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize(records: list[dict[str, Any]], stats: dict[str, Any], output: Path, mode: str) -> dict[str, Any]:
    by_group: dict[str, int] = {}
    by_candidates: dict[int, int] = {}
    by_relevant_count: dict[int, int] = {}
    for record in records:
        meta = record.get("metadata", {})
        group = str(meta.get("source_group", "unknown"))
        by_group[group] = by_group.get(group, 0) + 1
        count = int(meta.get("candidate_api_count", len(record.get("candidate_tools", []))))
        by_candidates[count] = by_candidates.get(count, 0) + 1
        rel = int(meta.get("relevant_api_count", 0))
        by_relevant_count[rel] = by_relevant_count.get(rel, 0) + 1
    return {
        "output": str(output),
        "mode": mode,
        "num_records": len(records),
        "stats": stats,
        "by_source_group": dict(sorted(by_group.items())),
        "by_candidate_api_count": dict(sorted(by_candidates.items())),
        "by_relevant_api_count": dict(sorted(by_relevant_count.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build StableToolBench action-boundary decision JSONL files.")
    parser.add_argument(
        "--input-dir",
        default="data/raw/stabletoolbench/solvable_queries/test_instruction",
        help="Directory containing StableToolBench test_instruction JSON files.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode",
        choices=["first", "step", "retrieved_first", "api_remaining_expanded", "api_remaining_controlled"],
        default="first",
    )
    parser.add_argument("--groups", default="", help="Comma-separated group names, e.g. G1_instruction,G2_instruction.")
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument(
        "--toolenv-dir",
        default="data/raw/stabletoolbench_toolenv2404/toolenv2404_filtered",
        help="Extracted ToolEnv2404 catalog directory, required for retrieved_first.",
    )
    parser.add_argument("--retrieval-k", type=int, default=16)
    parser.add_argument("--candidate-k", type=int, default=16)
    parser.add_argument("--max-confusers", type=int, default=2)
    parser.add_argument("--seed", default="stabletoolbench-controlled-neg-v1")
    parser.add_argument(
        "--max-gold-fraction",
        type=float,
        default=0.0,
        help="For api_remaining_expanded, expand candidate APIs until remaining gold APIs are no more than this fraction.",
    )
    parser.add_argument("--summary-output", default="")
    args = parser.parse_args()

    groups = [group.strip() for group in args.groups.split(",") if group.strip()] or None
    input_dir = Path(args.input_dir)
    output = Path(args.output)
    if args.mode == "first":
        records, stats = build_first_step_records(input_dir, groups, args.min_candidates)
    elif args.mode == "step":
        records, stats = build_step_records(input_dir, groups, args.min_candidates)
    elif args.mode == "retrieved_first":
        catalog = load_toolenv_catalog(Path(args.toolenv_dir))
        records, stats = build_retrieved_first_records(
            input_dir,
            groups,
            args.min_candidates,
            catalog,
            args.retrieval_k,
        )
    elif args.mode == "api_remaining_expanded":
        catalog = load_toolenv_catalog(Path(args.toolenv_dir))
        records, stats = build_retrieved_api_remaining_records(
            input_dir,
            groups,
            args.min_candidates,
            catalog,
            args.retrieval_k,
            args.max_gold_fraction,
        )
    else:
        catalog = load_toolenv_catalog(Path(args.toolenv_dir))
        records, stats = build_controlled_api_remaining_records(
            input_dir,
            groups,
            args.min_candidates,
            catalog,
            args.candidate_k,
            args.max_gold_fraction,
            args.max_confusers,
            args.seed,
        )
    write_jsonl(output, records)
    summary = summarize(records, stats, output, args.mode)
    summary_path = Path(args.summary_output) if args.summary_output else output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
