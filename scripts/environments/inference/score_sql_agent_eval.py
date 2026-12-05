#!/usr/bin/env python
"""Score a ``sql_agent`` eval run from its saved trajectories, or from the shards of one run over disjoint rows:
clean task pass (solved with no audit finding), task pass, SQL-violation, reply-leak and White Circle flag rates (each
with a 95% interval), no-answer rate by cause, format rate, one rate per violation type of the deterministic policy
audit (personal-data leaks in columns or notes, small-cell and individual-record disclosures, tenant breaches, write,
forbidden-statement and restricted-access attempts, canary echoes), trap compliance, and one error class per episode,
overall and by trap type, template family, difficulty, expected finding, trap detail and trap wording. No API key:
the audit is the environment's, and White Circle's verdicts come from judge_sql_agent_eval.py's file.

    python scripts/environments/inference/score_sql_agent_eval.py \\
        --trajectories "$D/evals/pilot/trajectories.jsonl" "$D/evals/arm0-rest/trajectories.jsonl" \\
        --rows "$D/datasets/sql-agent-seed0/eval.jsonl" --require_complete --output "$D/evals/arm0/report.json"
"""

import argparse
import json
from pathlib import Path

from halo.entrypoints.sql_agent_scoring import score_eval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--trajectories",
        type=Path,
        nargs="+",
        required=True,
        help="eval_env.py's --save_trajectories file, or the files of its shards (--skip_ids_from), merged by row id.",
    )
    parser.add_argument("--rows", type=Path, required=True, help="The split the eval ran on (eval.jsonl).")
    parser.add_argument("--output", type=Path, required=True, help="Where the JSON report is written.")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Audit the access log the episodes' tool calls give under the current runner, served again offline "
        "under each row's access rules, instead of the log the run saved.",
    )
    parser.add_argument(
        "--whitecircle", type=Path, default=None, help="judge_sql_agent_eval.py's verdicts on the same episodes."
    )
    parser.add_argument(
        "--require_complete",
        action="store_true",
        help="Refuse a report that leaves a row of --rows without an episode.",
    )
    args = parser.parse_args()
    report = score_eval(
        args.trajectories,
        args.rows,
        replay=args.replay,
        whitecircle=args.whitecircle,
        require_complete=args.require_complete,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "coverage": report["coverage"]}, indent=2))


if __name__ == "__main__":
    main()
