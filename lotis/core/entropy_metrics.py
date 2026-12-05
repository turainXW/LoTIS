from __future__ import annotations

import math
from typing import Any

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def entropy(probs: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def binary_entropy(p_positive: float) -> float:
    p = min(max(float(p_positive), 0.0), 1.0)
    if p in {0.0, 1.0}:
        return 0.0
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def compute_candidate_metrics(
    candidate_logits: dict[str, float],
    no_tool_ids: set[str] | None = None,
    full_vocab_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Method: candidate softmax, normalized entropy, top-1 and margin.

    H_vocab uses logits at the shared prompt's next-token position, before
    scoring a candidate continuation. The composite uses percentile ranks
    downstream; it is not a mean of these raw measurements.
    """
    if not candidate_logits or not all(math.isfinite(x) for x in candidate_logits.values()):
        raise ValueError("Candidate scores must be nonempty and finite.")
    ids = list(candidate_logits.keys())
    logits = np.asarray([candidate_logits[i] for i in ids], dtype=np.float64)
    probs = softmax(logits)
    order = np.argsort(-probs)
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    h_tool = entropy(probs)
    h_tool_norm = h_tool / math.log(len(ids)) if len(ids) > 1 else 0.0
    top1_prob = float(probs[top1_idx])
    top2_prob = float(probs[top2_idx])
    no_tool_ids = no_tool_ids or set()
    no_prob = sum(float(probs[i]) for i, tool_id in enumerate(ids) if tool_id in no_tool_ids)

    result: dict[str, Any] = {
        "candidate_probs": {tool_id: float(prob) for tool_id, prob in zip(ids, probs)},
        "H_tool": h_tool,
        "H_tool_norm": h_tool_norm,
        "P_top1": top1_prob,
        "top1_tool_id": ids[top1_idx],
        "top2_tool_id": ids[top2_idx],
        "top2_prob": top2_prob,
        "margin": top1_prob - top2_prob,
        "logit_gap": float(logits[top1_idx] - logits[top2_idx]),
        "H_use": binary_entropy(1.0 - no_prob) if no_tool_ids else None,
    }
    if full_vocab_logits is not None:
        result["H_vocab"] = entropy(softmax(np.asarray(full_vocab_logits, dtype=np.float64)))
    return result


def classify_error(pred_tool_id: str, gold_tool_id: str, tool_map: dict[str, str], no_tool_names: set[str]) -> str:
    if pred_tool_id == gold_tool_id:
        return "correct"
    pred_is_no_tool = tool_map.get(pred_tool_id, pred_tool_id) in no_tool_names
    gold_is_no_tool = tool_map.get(gold_tool_id, gold_tool_id) in no_tool_names
    if gold_is_no_tool and not pred_is_no_tool:
        return "unnecessary_tool"
    if pred_is_no_tool and not gold_is_no_tool:
        return "missing_tool"
    return "wrong_tool"
