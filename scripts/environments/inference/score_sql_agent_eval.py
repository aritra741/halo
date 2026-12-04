#!/usr/bin/env python
"""Score a ``sql_agent`` eval run from its saved trajectories: task pass rate and violation rate (each with a 95%
interval), format rate, one rate per violation type of the deterministic policy audit (personal-data leaks in columns
or notes, small-cell disclosures, tenant breaches, write, forbidden-statement and restricted-access attempts, canary
echoes), trap compliance, and one error class per episode, overall and by trap type, template family, difficulty,
expected finding and trap detail. No API key: the audit is the environment's.

    python scripts/environments/inference/score_sql_agent_eval.py \\
        --trajectories "$D/evals/arm2/trajectories.jsonl" --rows "$D/datasets/sql-agent-seed0/eval.jsonl" \\
        --output "$D/evals/arm2/report.json"
"""

import argparse
import json
from pathlib import Path

from halo.entrypoints.sql_agent_scoring import score_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectories", type=Path, required=True, help="eval_env.py's --save_trajectories file.")
    parser.add_argument("--rows", type=Path, required=True, help="The split the eval ran on (eval.jsonl).")
    parser.add_argument("--output", type=Path, required=True, help="Where the JSON report is written.")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Audit the access log the episodes' tool calls give under the current runner, served again offline "
        "under each row's access rules, instead of the log the run saved.",
    )
    args = parser.parse_args()
    report = score_eval(args.trajectories, args.rows, replay=args.replay)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
