from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .data_loader import ToolSelectionSample
from .entropy_metrics import classify_error, compute_candidate_metrics
from .prompt_builder import (
    build_api_selection_prompt,
    build_function_name_prompt,
    build_multiple_choice_prompt,
    build_tool_selection_phase1_description_prompt,
    build_tool_selection_phase1_compact_prompt,
    build_tool_selection_no_tool_guided_prompt,
    build_tool_selection_prompt,
)


def _gold_tool_ids(sample: ToolSelectionSample) -> list[str]:
    raw = sample.metadata.get("gold_tool_ids")
    if isinstance(raw, list):
        ids = [str(item) for item in raw if str(item)]
        if ids:
            return ids
    return [sample.gold_tool_id]


@dataclass
class ModelConfig:
    name_or_path: str
    revision: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    load_in_4bit: bool = False
    trust_remote_code: bool = True
    max_length: int = 2048
    truncation_side: str | None = None
    candidate_token_prefix: str = ""
    compute_full_vocab_entropy: bool = True
    no_tool_names: set[str] | None = None
    prompt_mode: str = "tool_id"
    candidate_scoring: str = "single_token"
    sequence_batch_size: int = 2
    sequence_score_aggregation: str = "sum"


class HuggingFaceLogitRunner:
    def __init__(self, config: ModelConfig) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Missing model dependencies. Install this package with the inference extra."
            ) from exc

        self.torch = torch
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.name_or_path, revision=config.revision,
            trust_remote_code=config.trust_remote_code,
        )
        if config.truncation_side:
            self.tokenizer.truncation_side = config.truncation_side

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": config.trust_remote_code,
            "revision": config.revision,
        }
        if config.device == "auto":
            model_kwargs["device_map"] = "auto"
        elif config.device == "mps":
            model_kwargs["device_map"] = None
        if config.dtype != "auto":
            model_kwargs["torch_dtype"] = getattr(torch, config.dtype)
        if config.load_in_4bit:
            model_kwargs["load_in_4bit"] = True

        self.model = AutoModelForCausalLM.from_pretrained(config.name_or_path, **model_kwargs)
        if config.device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.model = self.model.to("mps")
        self.model.eval()

    def inspect_candidate_tokens(self, candidate_ids: list[str]) -> dict[str, list[int]]:
        probes: dict[str, list[int]] = {}
        for tool_id in candidate_ids:
            text = self.config.candidate_token_prefix + tool_id
            probes[text] = self.tokenizer.encode(text, add_special_tokens=False)
        return probes

    def _build_prompt(self, sample: ToolSelectionSample) -> str:
        if self.config.prompt_mode == "api_tool_id":
            return build_api_selection_prompt(sample)
        if self.config.prompt_mode == "function_name":
            return build_function_name_prompt(sample)
        if self.config.prompt_mode == "multiple_choice":
            return build_multiple_choice_prompt(sample)
        if self.config.prompt_mode == "tool_id_no_tool_guided":
            return build_tool_selection_no_tool_guided_prompt(sample)
        if self.config.prompt_mode == "tool_id_phase1_compact":
            return build_tool_selection_phase1_compact_prompt(sample)
        if self.config.prompt_mode == "tool_id_phase1_desc":
            return build_tool_selection_phase1_description_prompt(sample)
        if self.config.prompt_mode == "tool_id":
            return build_tool_selection_prompt(sample)
        raise ValueError(f"Unknown prompt_mode: {self.config.prompt_mode}")

    def _candidate_token_ids(self, candidate_ids: list[str]) -> dict[str, int]:
        token_ids: dict[str, int] = {}
        for tool_id in candidate_ids:
            text = self.config.candidate_token_prefix + tool_id
            encoded = self.tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(
                    f"Candidate tool id {tool_id!r} encoded as {encoded}; expected exactly one token. "
                    "Use single-token IDs or adjust prompt.candidate_token_prefix."
                )
            token_ids[tool_id] = int(encoded[0])
        return token_ids

    def run_sample(self, sample: ToolSelectionSample) -> dict[str, Any]:
        prompt = self._build_prompt(sample)
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.max_length)
        device = next(self.model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        candidate_ids = [tool.id for tool in sample.candidate_tools]

        with self.torch.no_grad():
            outputs = self._forward_logits(encoded, logits_to_keep=1)
        next_logits = outputs.logits[0, -1, :].detach().float().cpu().numpy()
        if self.config.candidate_scoring == "single_token":
            token_ids = self._candidate_token_ids(candidate_ids)
            candidate_logits = {tool_id: float(next_logits[token_id]) for tool_id, token_id in token_ids.items()}
            sequence_diagnostics = None
        elif self.config.candidate_scoring == "sequence":
            prompt_ids = encoded["input_ids"][0].detach().cpu().tolist()
            candidate_logits, sequence_diagnostics = self._sequence_candidate_scores(
                prompt, prompt_ids, candidate_ids, device, next_logits
            )
        else:
            raise ValueError(f"Unknown candidate_scoring: {self.config.candidate_scoring}")
        tool_map = {tool.id: tool.name for tool in sample.candidate_tools}
        no_tool_names = self.config.no_tool_names or {"no_tool"}
        no_tool_ids = {tool_id for tool_id, name in tool_map.items() if name in no_tool_names}
        metrics = compute_candidate_metrics(
            candidate_logits,
            no_tool_ids=no_tool_ids,
            full_vocab_logits=next_logits if self.config.compute_full_vocab_entropy else None,
        )
        pred_tool_id = metrics["top1_tool_id"]
        gold_tool_ids = _gold_tool_ids(sample)
        correct = pred_tool_id in set(gold_tool_ids)
        error_type = (
            "correct"
            if correct
            else classify_error(pred_tool_id, sample.gold_tool_id, tool_map, no_tool_names)
        )
        record = {
            "base_model_requested": self.config.name_or_path,
            "base_model_revision": self.config.revision,
            "sample_id": sample.sample_id,
            "query": sample.query,
            "candidate_tools": candidate_ids,
            "tool_map": tool_map,
            "metadata": sample.metadata,
            "gold_tool_id": sample.gold_tool_id,
            "gold_tool_ids": gold_tool_ids,
            "pred_tool_id": pred_tool_id,
            **metrics,
            "correct": correct,
            "error_type": error_type,
        }
        if sequence_diagnostics is not None:
            record["sequence_scoring"] = sequence_diagnostics
            first_token_metrics = compute_candidate_metrics(
                sequence_diagnostics["first_token_logits"],
                no_tool_ids=no_tool_ids,
                full_vocab_logits=None,
            )
            for key, value in first_token_metrics.items():
                record[f"first_token_{key}"] = value
        return record

    def _continuation_ids(self, prompt: str, prompt_ids: list[int], candidate_id: str) -> list[int]:
        text = self.config.candidate_token_prefix + candidate_id
        combined_ids = self.tokenizer.encode(prompt + text, add_special_tokens=False)
        if combined_ids[: len(prompt_ids)] == prompt_ids:
            continuation = combined_ids[len(prompt_ids) :]
            if continuation:
                return [int(x) for x in continuation]
        return [int(x) for x in self.tokenizer.encode(text, add_special_tokens=False)]

    def _sequence_candidate_scores(
        self,
        prompt: str,
        prompt_ids: list[int],
        candidate_ids: list[str],
        device: Any,
        next_logits: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        # Method: z_ij averages teacher-forced name-token log probabilities.
        continuations = [self._continuation_ids(prompt, prompt_ids, candidate_id) for candidate_id in candidate_ids]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        score_aggregation = self.config.sequence_score_aggregation
        if score_aggregation not in {"sum", "mean"}:
            raise ValueError(f"Unknown sequence_score_aggregation: {score_aggregation}")

        scores: dict[str, float] = {}
        token_logprobs_by_candidate: dict[str, list[float]] = {}
        sum_logprobs: dict[str, float] = {}
        mean_logprobs: dict[str, float] = {}
        first_token_logits: dict[str, float] = {}
        start = len(prompt_ids)
        chunk_size = max(1, int(self.config.sequence_batch_size))
        index = 0
        while index < len(candidate_ids):
            chunk_ids = candidate_ids[index : index + chunk_size]
            chunk_continuations = continuations[index : index + chunk_size]
            try:
                logits = self._sequence_logits_batch(prompt_ids, chunk_continuations, int(pad_id), device)
            except self.torch.OutOfMemoryError:
                if hasattr(self.torch.cuda, "empty_cache"):
                    self.torch.cuda.empty_cache()
                if chunk_size == 1:
                    raise
                chunk_size = max(1, chunk_size // 2)
                continue
            for row_idx, (candidate_id, continuation) in enumerate(zip(chunk_ids, chunk_continuations)):
                total = 0.0
                token_logprobs = []
                for offset, token_id in enumerate(continuation):
                    pos = offset
                    position_logprobs = self.torch.log_softmax(logits[row_idx, pos], dim=-1)
                    token_logprob = float(position_logprobs[token_id].cpu())
                    token_logprobs.append(token_logprob)
                    total += token_logprob
                mean = total / max(1, len(continuation))
                token_logprobs_by_candidate[candidate_id] = token_logprobs
                sum_logprobs[candidate_id] = total
                mean_logprobs[candidate_id] = mean
                first_token_logits[candidate_id] = float(next_logits[continuation[0]]) if continuation else float("-inf")
                scores[candidate_id] = mean if score_aggregation == "mean" else total
            index += chunk_size
        diagnostics = {
            "sequence_score_aggregation": score_aggregation,
            "candidate_token_ids": {candidate_id: continuation for candidate_id, continuation in zip(candidate_ids, continuations)},
            "candidate_token_logprobs": token_logprobs_by_candidate,
            "sequence_logprob_sum": sum_logprobs,
            "sequence_logprob_mean": mean_logprobs,
            "sequence_token_count": {candidate_id: len(continuation) for candidate_id, continuation in zip(candidate_ids, continuations)},
            "first_token_logits": first_token_logits,
        }
        return scores, diagnostics

    def _sequence_logits_batch(
        self,
        prompt_ids: list[int],
        continuations: list[list[int]],
        pad_id: int,
        device: Any,
    ) -> Any:
        sequences = [prompt_ids + continuation for continuation in continuations]
        max_len = max(len(seq) for seq in sequences)
        prompt_len = len(prompt_ids)
        input_rows = []
        mask_rows = []
        for seq in sequences:
            padding = [pad_id] * (max_len - len(seq))
            input_rows.append(seq + padding)
            mask_rows.append([1] * len(seq) + [0] * len(padding))
        input_ids = self.torch.tensor(input_rows, device=device)
        attention_mask = self.torch.tensor(mask_rows, device=device)
        # Only continuation-token prediction positions are needed. This avoids
        # materializing prompt-length full-vocabulary logits for long contexts.
        keep_positions = self.torch.arange(prompt_len - 1, max_len - 1, device=device)
        with self.torch.no_grad():
            outputs = self._forward_logits(
                {"input_ids": input_ids, "attention_mask": attention_mask},
                logits_to_keep=keep_positions,
            )
        return outputs.logits.detach().float()

    def _forward_logits(self, encoded: dict[str, Any], logits_to_keep: Any) -> Any:
        try:
            return self.model(**encoded, logits_to_keep=logits_to_keep)
        except TypeError:
            return self.model(**encoded)

    def run(self, samples: list[ToolSelectionSample]) -> list[dict[str, Any]]:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None
        iterator = tqdm(samples, desc="Running samples") if tqdm is not None else samples
        return [self.run_sample(sample) for sample in iterator]
