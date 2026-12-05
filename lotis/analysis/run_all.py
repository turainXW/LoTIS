"""Run numerical analyses on user-supplied records; never invokes a model API."""

import argparse
import subprocess
import sys
from pathlib import Path

from .common import DEFAULT_RECORD_DIR, DEFAULT_RESULT_DIR


RECORD_ANALYSES = {
    "budget": "compute_budget_evaluation",
    "external": "compute_external_score_profiles",
}
TRANSITION_ANALYSES = {
    "transitions": "compute_transition_profiles",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-dir", type=Path, default=DEFAULT_RECORD_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--analyses", nargs="+", choices=[*RECORD_ANALYSES, *TRANSITION_ANALYSES],
                        default=["transitions", "budget", "external"])
    args = parser.parse_args()
    required = set()
    if set(args.analyses) & RECORD_ANALYSES.keys():
        required.update(["metatool.jsonl", "stabletoolbench_api_select.jsonl", "bfcl_clean_prefix.jsonl"])
    if set(args.analyses) & TRANSITION_ANALYSES.keys():
        required.add("all_model_transition_records.csv")
    missing = [name for name in sorted(required) if not (args.record_dir / name).is_file()]
    if missing:
        parser.error("Missing local inputs: " + ", ".join(missing) + ". See docs/REPRODUCING.md.")
    for analysis in args.analyses:
        module = (RECORD_ANALYSES | TRANSITION_ANALYSES)[analysis]
        command = [sys.executable, "-m", f"lotis.analysis.{module}"]
        if analysis in TRANSITION_ANALYSES:
            command += ["--input", str(args.record_dir / "all_model_transition_records.csv")]
        else:
            command += ["--record-dir", str(args.record_dir)]
        command += ["--output-dir", str(args.output_dir / analysis)]
        print(f"Running {analysis}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
