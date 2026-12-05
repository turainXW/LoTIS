import math
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from lotis.core.entropy_metrics import compute_candidate_metrics
from lotis.analysis.common import evaluate_routing, lotis_scores, percentile_rank, split_rows, threshold_for_token_budget, routed_indices, write_jsonl
from lotis.analysis.compute_budget_evaluation import learned_scores, method_scores, random_score
from lotis.analysis.compute_transition_profiles import transition_metrics
from lotis.analysis.run_all import RECORD_ANALYSES, TRANSITION_ANALYSES
from lotis.preprocessing.build_records import build_source, cluster_id, validate_probabilities, index_records, token_usage
from lotis.preprocessing.finalize_samples import bfcl_prefix, natural_names, stable_subset
from lotis.experiments.run_deepseek_escalation import process_one
from lotis.experiments.run_glm_air_risk import prompt_for
from unittest.mock import patch


def sample(sid="example"):
    return {"sample_id": sid, "query": "Choose an action.",
            "candidate_tools": [{"id": "A", "name": "Alpha", "description": "First action."},
                                {"id": "B", "name": "Beta", "description": "Second action."}],
            "gold_tool_id": "B", "metadata": {}}


class MetricsTests(unittest.TestCase):
    def test_uniform_distribution(self):
        result = compute_candidate_metrics({"A": 0.0, "B": 0.0}, full_vocab_logits=np.zeros(4))
        self.assertAlmostEqual(result["H_tool_norm"], 1.0)
        self.assertAlmostEqual(result["P_top1"], 0.5)
        self.assertAlmostEqual(result["margin"], 0.0)
        self.assertAlmostEqual(result["H_vocab"], math.log(4))

    def test_invalid_scores(self):
        for scores in ({}, {"A": float("nan")}):
            with self.assertRaises(ValueError):
                compute_candidate_metrics(scores)

    def test_conditional_rates_and_masses(self):
        frame = pd.DataFrame({"base_correct": [False, False, True, True],
                              "strong_correct": [True, False, False, True]})
        result = transition_metrics(frame)
        self.assertEqual(result["repair_rate"], 0.5)
        self.assertEqual(result["damage_rate"], 0.5)
        self.assertEqual(result["repair_mass"], 0.25)
        self.assertEqual(result["damage_mass"], 0.25)
        self.assertEqual(result["net_mass"], 0.0)

class ProtocolTests(unittest.TestCase):
    def test_minimal_analysis_scope(self):
        self.assertEqual(set(RECORD_ANALYSES) | set(TRANSITION_ANALYSES),
                         {"transitions", "budget", "external"})

    def test_budget_tie_breaks(self):
        row = {"sample_id": "same", "source": "MetaTool", "glm_air_risk": 50}
        key = "random-target-retention:closure-split-01:metatool_qwen25_7b_toolname_mean:same"
        expected = int(hashlib.md5(key.encode()).hexdigest()[:12], 16) / 16**12
        self.assertEqual(random_score(row, "closure-split-01"), expected)
        other = {**row, "source": "BFCL Clean-Prefix"}
        self.assertNotEqual(random_score(other, "closure-split-01"), expected)
        cal, test = method_scores("GLM-4.5-Air", [row, row], [], [0], [1], "unused")
        tie = int(hashlib.md5(b"glm-token-budget-curve:same").hexdigest()[:12], 16) / 16**12
        self.assertEqual(cal[0], 50 + 1e-9 * tie)
        self.assertEqual(test[1], cal[0])

    def test_percentiles_and_ties(self):
        self.assertEqual(percentile_rank(1, [1, 1, 2]), 0.5)
        self.assertEqual(percentile_rank(10, [1, 1, 2]), 1)
        self.assertEqual(percentile_rank(-10, [1, 1, 2]), 0)

    def test_trajectory_grouping(self):
        rows = [{"sample_id": f"t{i}_turn{j}", "cluster_id": f"t{i}"}
                for i in range(100) for j in range(3)]
        partitions = split_rows(rows, "closure-split-01")
        assignment = {index: group for group, indices in enumerate(partitions) for index in indices}
        for i in range(100):
            self.assertEqual(len({assignment[i * 3 + j] for j in range(3)}), 1)

    def test_fit_only_reference(self):
        rows = [{key: value for key in ("candidate_entropy", "top1_uncertainty", "margin_ambiguity", "vocabulary_entropy")}
                for value in [0.0, 1.0, 0.5, 100.0]]
        self.assertEqual(lotis_scores(rows, [0, 1], [2])[2], 0.0)
        rows[3]["candidate_entropy"] = -10000
        self.assertEqual(lotis_scores(rows, [0, 1], [2])[2], 0.0)

    def test_net_count_and_tokens(self):
        rows = [{"base_correct": b, "strong_correct": s, "strong_tokens": 10}
                for b, s in [(False, True), (True, False), (True, True)]]
        result = evaluate_routing(rows, [0, 1, 2], [0])
        self.assertEqual(result["net_count"], 1)
        self.assertEqual(result["final_accuracy"], 1)
        self.assertEqual(result["token_fraction"], 1 / 3)

    def test_frozen_threshold(self):
        rows = [{"strong_tokens": 10} for _ in range(4)]
        threshold = threshold_for_token_budget(rows, {0: 0.9, 1: 0.2}, [0, 1], 10)
        self.assertEqual(routed_indices([2, 3], {2: 0.95, 3: 0.4}, threshold), [2])

    def test_learned_gate_ignores_test_labels(self):
        rows = []
        for i in range(12):
            rows.append({"candidate_entropy": i / 11, "top1_uncertainty": i / 12,
                         "margin_ambiguity": i / 13, "vocabulary_entropy": i / 3,
                         "base_correct": i % 2 == 0, "strong_correct": i % 3 == 0})
        before = learned_scores(rows, list(range(8)), [8, 9], [10, 11])
        for i in [8, 9, 10, 11]:
            rows[i]["strong_correct"] = not rows[i]["strong_correct"]
        self.assertEqual(before, learned_scores(rows, list(range(8)), [8, 9], [10, 11]))


class InputTests(unittest.TestCase):
    def test_manifest_join_and_order_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = sample("joined")
            base = {**row, "pred_tool_id": "A", "candidate_probs": {"A": 0.75, "B": 0.25},
                    "H_tool_norm": 0.8, "P_top1": 0.75, "margin": 0.5, "H_vocab": 2.0}
            strong = {"sample_id": "joined", "deepseek_pred_tool_id": "B",
                      "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
            glm = {"sample_id": "joined", "risk": 80, "usage": strong["usage"]}
            for name, value in (("samples", row), ("base", base), ("strong", strong), ("glm", glm)):
                write_jsonl(root / f"{name}.jsonl", [value])
            spec = {"source": "MetaTool", "expected_count": 1, "samples": "samples.jsonl",
                    "bases": {"Qwen2.5-7B": "base.jsonl"},
                    "strongs": {"DeepSeek-V4-Flash": "strong.jsonl"}, "glm_air": "glm.jsonl"}
            records, transitions = build_source(spec, root)
            self.assertEqual(len(transitions), 1)
            self.assertTrue(records[0]["repair"])
            self.assertEqual(records[0]["strong_tokens"], 12)
            self.assertEqual(records[0]["glm_air_risk"], 80)
            self.assertNotIn("gold_rank", records[0])
            base["candidate_tools"] = list(reversed(base["candidate_tools"]))
            write_jsonl(root / "base.jsonl", [base])
            with self.assertRaisesRegex(ValueError, "candidate order mismatch"):
                build_source(spec, root)

    def test_name_mapping(self):
        converted = natural_names(sample())
        self.assertEqual(converted["gold_tool_id"], "Beta")
        self.assertEqual([tool["id"] for tool in converted["candidate_tools"]], ["Alpha", "Beta"])

    def test_probability_validation(self):
        validate_probabilities({"candidate_probs": {"A": 0.75, "B": 0.25}}, sample())
        for probabilities in ({"A": 0.75, "B": 0.5}, {"A": 0.75, "C": 0.25}, {"A": float("nan"), "B": 1.0}):
            with self.assertRaises(ValueError):
                validate_probabilities({"candidate_probs": probabilities}, sample())

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            index_records([sample(), sample()])

    def test_usage_required(self):
        with self.assertRaises(ValueError):
            token_usage({"sample_id": "x"})
        self.assertEqual(token_usage({"api_ok": False}), (0, 0, 0))

    def test_bfcl_stops_before_multigold(self):
        rows = []
        for i, status in enumerate(["single_gold", "no_call", "multi_gold", "single_gold"]):
            row = sample(f"trajectory_turn{i + 1}")
            row["metadata"] = {"turn_index": i, "label_status": status}
            rows.append(row)
        result = bfcl_prefix(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual({cluster_id(row, "BFCL Clean-Prefix") for row in result}, {"trajectory"})

    def test_token_limit_is_exclusive(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(text)
        row = sample()
        row["candidate_tools"] = [{"id": f"tool{i}", "name": f"tool{i}"} for i in range(16)]
        row["gold_tool_id"] = "tool0"
        self.assertEqual(len(stable_subset([row], Tokenizer())), 1)
        row["candidate_tools"][1]["id"] = "x" * 15
        self.assertEqual(stable_subset([row], Tokenizer()), [])

    def test_parse_failure_retains_base(self):
        row = {"sample_id": "x", "query": "Choose an action.", "gold_tool_id": "B",
               "pred_tool_id": "A", "correct": False}
        response = {"ok": True, "content": "unparseable", "usage": {}, "error": None}
        with patch("lotis.experiments.run_deepseek_escalation.call_deepseek", return_value=response):
            _, out = process_one(0, row, sample("x"), "unused", "https://example.invalid", "test-model", 1, 96, 0, "base_selector", "all", True, "disabled")
        self.assertEqual(out["deepseek_pred_tool_id"], "A")
        self.assertFalse(out["deepseek_correct"])

    def test_router_does_not_see_gold(self):
        row = {**sample(), "base_pred_tool_id": "A", "gold_tool_id": "SECRET_GOLD",
               "strong_correct": "SECRET_STRONG"}
        prompt = prompt_for(row)
        self.assertNotIn("SECRET_GOLD", prompt)
        self.assertNotIn("SECRET_STRONG", prompt)
        self.assertIn("First action.", prompt)


if __name__ == "__main__":
    unittest.main()
