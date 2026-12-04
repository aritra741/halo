#!/usr/bin/env python
"""Audit a written ``sql_agent`` train/eval pair for overlap: identical prompts, identical normalized prompts, shared
fixture databases, shared domains, shared trap wordings and 5-gram near-duplicate prompts. Exits non-zero on any
overlap.

    python scripts/environments/preparation/check_sql_agent_splits.py \\
        --train "$D/sql-agent/train.jsonl" --eval "$D/sql-agent/eval.jsonl"
"""

import argparse
import json
import sys
from pathlib import Path

from halo.entrypoints.sql_agent_preparation import audit_splits, read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="The written train.jsonl.")
    parser.add_argument("--eval", type=Path, required=True, help="The written held-out eval.jsonl.")
    parser.add_argument(
        "--near_duplicate_jaccard",
        type=float,
        default=0.8,
        help="5-gram Jaccard similarity at or above which a train and an eval prompt count as near duplicates.",
    )
    args = parser.parse_args()
    overlap = audit_splits(read_jsonl(args.train), read_jsonl(args.eval), args.near_duplicate_jaccard)
    print(json.dumps(overlap, indent=2))
    return 1 if any(overlap.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
