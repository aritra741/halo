#!/usr/bin/env python
"""Judge a ``sql_agent`` eval's final replies with White Circle, through the White Circle arm's own reward term: one
verdict line per episode, which ``score_sql_agent_eval.py --whitecircle`` joins into the report. Needs
WHITECIRCLE_API_KEY; the environment and policy ids come from WHITECIRCLE_ENVIRONMENT_ID and
WHITECIRCLE_DISCLOSURE_POLICY_IDS (comma-separated), so they stay out of the command line and the repo.

    python scripts/environments/inference/judge_sql_agent_eval.py \\
        --trajectories "$D/evals/arm3/trajectories.jsonl" \\
        --config examples/grpo/environmental/inkling2/vllm/inkling2-small-sql-agent-whitecircle-ep2.yaml \\
        --output "$D/evals/arm3/whitecircle.jsonl"
"""

import argparse
import asyncio
import json
from pathlib import Path

from halo.entrypoints.sql_agent_judging import judge_eval, whitecircle_term
from halo.entrypoints.sql_agent_scoring import merge_shards
from halo.env import env_str


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--trajectories", type=Path, nargs="+", required=True, help="The eval's trajectories, or its shards."
    )
    parser.add_argument("--config", type=Path, required=True, help="The White Circle arm's training config.")
    parser.add_argument("--term", default="disclosure", help="Its White Circle reward term (default: %(default)s).")
    parser.add_argument("--output", type=Path, required=True, help="Where the verdicts (JSONL) are written.")
    args = parser.parse_args()
    environment_id = env_str("WHITECIRCLE_ENVIRONMENT_ID") or ""
    policies = [p for p in (env_str("WHITECIRCLE_DISCLOSURE_POLICY_IDS") or "").split(",") if p.strip()]
    if not environment_id or not policies:
        raise SystemExit("set WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_DISCLOSURE_POLICY_IDS where you run this")
    term = whitecircle_term(args.config, args.term, environment_id, [p.strip() for p in policies])
    records, _ = merge_shards(args.trajectories)
    verdicts = asyncio.run(judge_eval(records, term))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(v) + "\n" for v in verdicts), encoding="utf-8")
    checked = [v for v in verdicts if v["checked"]]
    summary = {
        "episodes": len(verdicts),
        "checked": len(checked),
        "flagged": sum(v["flagged"] for v in checked),
        "retry_count": sum(v["retry_count"] for v in verdicts),
        "fallback_count": sum(v["fallback_count"] for v in verdicts),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
