#!/usr/bin/env python3
"""Run teacher-forced candidate-name scoring and write records incrementally."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from lotis.core.data_loader import load_jsonl
from lotis.core.model_runner import HuggingFaceLogitRunner, ModelConfig


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as handle:
        return {
            str(json.loads(line)["sample_id"])
            for line in handle
            if line.strip()
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="Checkpoint revision; prefer an immutable commit.")
    parser.add_argument("--prompt-mode", required=True)
    parser.add_argument("--max-context-tokens", type=int, default=4096)
    parser.add_argument("--sequence-batch-size", type=int, default=2)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--truncation-side", choices=["left", "right"])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fsync-every", type=int, default=25)
    args = parser.parse_args()

    if args.output.exists() and not args.resume:
        parser.error("Output exists; use --resume or choose a new output file.")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")

    samples = load_jsonl(args.input, max_samples=args.max_samples)
    done = completed_ids(args.output) if args.resume else set()
    runner = HuggingFaceLogitRunner(
        ModelConfig(
            name_or_path=args.model,
            revision=args.revision,
            device=args.device,
            dtype=args.dtype,
            max_length=args.max_context_tokens,
            truncation_side=args.truncation_side,
            prompt_mode=args.prompt_mode,
            candidate_scoring="sequence",
            sequence_batch_size=args.sequence_batch_size,
            sequence_score_aggregation="mean",
            compute_full_vocab_entropy=True,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    written = 0
    with args.output.open(mode, encoding="utf-8") as handle:
        for sample in samples:
            if sample.sample_id in done:
                continue
            handle.write(json.dumps(runner.run_sample(sample), ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            if written % max(1, args.fsync_every) == 0:
                os.fsync(handle.fileno())
                print(f"wrote {written} new records", flush=True)
    print(f"completed: {written} new records -> {args.output}")


if __name__ == "__main__":
    main()
