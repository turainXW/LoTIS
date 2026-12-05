"""Attach base predictions to the same candidate descriptions for GLM risk scoring."""

import argparse
from pathlib import Path

from lotis.analysis.common import read_jsonl, write_jsonl
from .build_records import base_prediction, index_records, load_aligned
from .finalize_samples import validate_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    rows = read_jsonl(args.samples)
    validate_samples(rows)
    base = load_aligned(args.base, index_records(rows))
    # Only the information consumed by the router prompt is exported.
    write_jsonl(args.output, [{
        "sample_id": row["sample_id"], "query": row["query"],
        "candidate_tools": row["candidate_tools"],
        "base_pred_tool_id": base_prediction(base[str(row["sample_id"])]),
    } for row in rows])


if __name__ == "__main__":
    main()
