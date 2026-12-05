# Reproducing the core analyses

## Data and preprocessing

Obtain each dataset under its own terms. No benchmark records are distributed.

| Source | Input | Paper population |
| --- | --- | --- |
| MetaTool | Original Task2 single-tool JSON files | 3,790 decisions |
| StableToolBench APISelect | Solvable queries, ToolEnv2404, matching cohort | 3,264 decisions, 16 candidates |
| BFCL Clean-Prefix | BFCL V3 multi-turn parquet snapshot | 1,153 decisions, 478 trajectories |

MetaTool expects `dataset/tmp_dataset/Task2-Subtask1.json`, `Task2-Subtask2.json`,
and `Task2-Subtask3.json` below the supplied benchmark directory.

```bash
python -m lotis.preprocessing.prepare_metatool \
  --raw-dir data/raw/MetaTool --max-samples 0 --seed 42 \
  --output data/intermediate/metatool.jsonl
python -m lotis.preprocessing.finalize_samples --source metatool \
  --input data/intermediate/metatool.jsonl --output data/processed/metatool.jsonl
```

For BFCL, use the [V3 release](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html),
not a current rolling snapshot. The recorded parquet SHA-256 is
`75cf35b641dfe29ff146e7b2aaefabf026b6c247d9e95692bf790fbe7998d157`.

```bash
python -m lotis.preprocessing.prepare_bfcl_multiturn \
  --input data/raw/bfcl_v3/data/train-00000-of-00001.parquet \
  --output data/intermediate/bfcl_turns.jsonl --seed 42 --context-chars 3000
python -m lotis.preprocessing.finalize_samples --source bfcl \
  --input data/intermediate/bfcl_turns.jsonl --output data/processed/bfcl.jsonl
```

The prefix stops before the first multi-gold or unavailable-gold decision.
Stored context is preserved; no new agent trajectory is executed. Decisions
are accuracy units, while trajectory IDs keep related decisions in one split.

StableToolBench uses the [benchmark repository](https://github.com/THUNLP-MT/StableToolBench)
at commit `aa4ed9f4737ad98bd706663f01d63623c3427812` and the
`stabletoolbench/ToolEnv2404` catalog. The following are constructors, **not a
verified end-to-end reconstruction of the final cohort**:

```bash
python -m lotis.preprocessing.prepare_stabletoolbench_select \
  --input-dir data/raw/stabletoolbench/solvable_queries/test_instruction \
  --toolenv-dir data/raw/toolenv2404_filtered \
  --mode api_remaining_controlled --candidate-k 16 --max-confusers 2 \
  --max-gold-fraction 0.2 --seed stabletoolbench-controlled-neg-v1 \
  --output data/intermediate/stable_controlled.jsonl
python -m lotis.preprocessing.clean_stabletoolbench_api_names \
  --input data/intermediate/stable_controlled.jsonl \
  --output data/intermediate/stable_names.jsonl
```

Intervening query/description cleanup, filtering, and cohort alignment still
require verification. Once the matching intermediate population is available:

```bash
python -m lotis.preprocessing.finalize_samples --source stabletoolbench \
  --input data/intermediate/stable_paper_population.jsonl \
  --tokenizer models/Qwen2.5-7B-Instruct \
  --output data/processed/stabletoolbench.jsonl
```

The finalizer checks single-gold, 16 candidates, candidate IDs shorter than
15 tokens, and the expected count. A matching count alone does not verify
sample identities, order, or prompt text. `--expected-count 0` permits custom
populations, which must not be presented as the paper cohort.

Processed JSONL rows contain `sample_id`, `query`, ordered `candidate_tools`
objects (`id`, `name`, `description`), `gold_tool_id` (optionally `gold_tool_ids`),
and `metadata`. BFCL requires a trajectory ID or the supported `_turnN` suffix.
Current-step gold labels are evaluation labels, not prompt inputs.

## Model runs

Use a local checkpoint or repository ID plus an immutable `--revision`.
Recorded identifiers are in `configs/paper_settings.yaml`; ModelScope revisions
are not interchangeable with Hugging Face revisions. Download the appropriate
snapshot separately. Repeat base scoring for all three sources and base models:

```bash
python -m lotis.experiments.run_base_scoring \
  --input data/processed/metatool.jsonl --output outputs/metatool/qwen7b.jsonl \
  --model models/Qwen2.5-7B-Instruct --prompt-mode function_name \
  --dtype bfloat16 --max-context-tokens 4096 --truncation-side left
```

The runner uses mean teacher-forced token log probability for candidate scores.
Vocabulary entropy is measured at the shared prompt's next-token position.
Resume only with identical inputs, checkpoint, and settings. Use Qwen2.5-3B
and Llama-3.1-8B outputs for cross-model diagnostics and ABC-3.

The following commands **send input data to hosted providers and incur costs**.
Export `DEEPSEEK_API_KEY` and `DASHSCOPE_API_KEY` in your shell; do not commit
credentials. Full-population collection precedes offline budget selection:

```bash
python -m lotis.experiments.run_deepseek_escalation \
  --samples data/processed/metatool.jsonl --predictions outputs/metatool/qwen7b.jsonl \
  --output outputs/metatool/deepseek.jsonl --model deepseek-chat \
  --candidate-scope all --trigger-rate 1.0 --prompt-style base_selector \
  --thinking disabled --max-tokens 96 --workers 1
python -m lotis.experiments.run_qwen35_escalation \
  --samples data/processed/metatool.jsonl --predictions outputs/metatool/qwen7b.jsonl \
  --output outputs/metatool/qwen35b.jsonl --model qwen3.5-35b-a3b \
  --max-tokens 96 --workers 1
```

Invalid outputs retain the base action under the evaluation parser. Candidate
names and source-specific descriptions are preserved. The historical
`deepseek-chat` alias does not guarantee the same deployment today; the runner
records returned model information rather than asserting every new call is V4.
Hosted reruns are not guaranteed to produce identical historical responses.

Prepare GLM inputs without gold labels and score every decision:

```bash
python -m lotis.preprocessing.prepare_router_inputs \
  --samples data/processed/metatool.jsonl --base outputs/metatool/qwen7b.jsonl \
  --output outputs/metatool/router_inputs.jsonl
python -m lotis.experiments.run_glm_air_risk \
  --dataset MetaTool --input outputs/metatool/router_inputs.jsonl \
  --output outputs/metatool/glm_air.jsonl --model glm-4.5-air --max-tokens 96
```

ABC-3 is computed from the three base predictions. Its two extra local scoring
passes are computation, not zero-cost inference.

## Build records and run

Edit `configs/inputs.example.json` to identify local samples and model outputs.
Paths resolve relative to that manifest. Joins check IDs, coverage, candidate
order, query/gold consistency, probability normalization, and API token usage.

```bash
python -m lotis.preprocessing.build_records \
  --manifest configs/inputs.example.json --output-dir data/records
python -m lotis.analysis.run_all --record-dir data/records --output-dir results
```

Budget and external-score calculations require all three base predictions,
DeepSeek outcomes/usage, and GLM risk scores. The cross-model transition input
also needs Qwen3.5-35B-A3B outcomes. Missing records are not silently imputed.
Outputs are numerical CSVs, not rendered figures.

## Statistical conventions

- Pooled descriptive curves form global equal-count quintiles within each
  base model after percentile-ranking and averaging the four signals.
- Source Low/High tails and globally pooled external-score tails are separate
  summaries. Do not interchange their denominators or populations.
- Budget evaluation uses ten deterministic 40/20/40 splits. Fit data define
  percentile references and LearnedGate weights; calibration fixes thresholds;
  test outcomes are evaluated without selecting a retrospective test subset.
- BFCL trajectories stay within splits. Accuracy counts decisions, and source
  results are micro-pooled within each split. Across-split SD is protocol
  variability, not an independent-example confidence interval.
- Repair rate is Repairs/base-wrong; Damage rate is Damages/base-correct.
  Repair and Damage masses divide by all region decisions; Net mass is their
  difference. Net count is the integer Repair-minus-Damage difference.
- Main token usage counts downstream strong calls. GLM router usage is stored
  separately. Numeric output rates and masses are fractions, not percentages.

For exact replay, the routing feature preserves `-float(margin or 1.0)`,
including its special behavior for an exact zero margin. The descriptive
margin signal is `1 - margin`; their orderings agree only for nonzero margins.
Legacy schema keys such as `verifier` and `DeepSeek-chat` are retained where
needed. Known reproduction gaps are in [VALIDATION](VALIDATION.md).
