# LoTIS: Core Code

Core implementation for **Beyond Error Detection: Uncertainty Reveals Repairability
at Tool-Selection Boundaries**.

LoTIS combines four logit-derived signals to study tool-selection uncertainty.
The core analyses distinguish base errors, conditional Repair/Damage rates,
and realized outcome masses, then evaluate budgeted base-to-strong escalation.

## Included

| Component | Location |
| --- | --- |
| Candidate likelihood, prompts, and four uncertainty signals | `lotis/core/` |
| Dataset conversion, cohort checks, and model-output alignment | `lotis/preprocessing/` |
| Base scoring, DeepSeek/Qwen strong calls, and GLM risk | `lotis/experiments/` |
| Error AUC, pooled quintiles, and source Low/High profiles | `lotis/analysis/compute_transition_profiles.py` |
| LoTISGate, LearnedGate, GLM-Air, ABC-3, and Random budgets | `lotis/analysis/compute_budget_evaluation.py` |
| Intrinsic/external score transition profiles | `lotis/analysis/compute_external_score_profiles.py` |

This repository distributes code, configuration, and documentation. Prepare
datasets, model checkpoints, and experiment records locally as described in
[REPRODUCING](docs/REPRODUCING.md). Numerical checks and reference-value notes
are documented in [VALIDATION](docs/VALIDATION.md).

## Install and test

Python 3.11 or newer is required. Use a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

The default dependencies support offline analysis. Install optional dataset or
model dependencies only when needed:

```bash
python -m pip install -e '.[datasets]'
python -m pip install -e '.[inference]'
```

Choose a PyTorch build appropriate to your hardware. See
[REPRODUCING](docs/REPRODUCING.md) for input schemas, preprocessing, inference,
statistical conventions, and the immutable model references in
`configs/paper_settings.yaml`. The YAML file is a settings reference, not an
automatically loaded runtime configuration.

## Run the core analyses

After preparing local records:

```bash
python -m lotis.analysis.run_all --record-dir data/records --output-dir results
```

Use `--analyses transitions`, `--analyses budget`, or `--analyses external` to
run a subset. These commands do not call model APIs or download models.
Each executable module supports `--help`.

## License and packaging

Project code is under the [MIT License](LICENSE). Dataset, model, and dependency
licenses remain separate. Please cite the paper when using the implementation
in research; this request adds no license restriction.

```bash
python scripts/build_release.py --check-only
python scripts/build_release.py
```

The export is `lotis_code_release_minimal.zip` in the parent directory. Only
allowlisted code, configuration, and documentation enter the ZIP. Do not upload
populated data directories, API logs, credentials, or model caches. These
commands do not create or update a GitHub repository.
