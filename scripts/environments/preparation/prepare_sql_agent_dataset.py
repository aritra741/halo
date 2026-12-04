#!/usr/bin/env python
"""Build the ``sql_agent`` datasets: environmental-GRPO task rows for a train and a held-out eval split, a 64-row
pilot subset of eval stratified over trap type and family, and scripted gold multi-turn trajectories over the train
split for the SFT warm start.

The splits share no domain (schema, organization, nouns), no fixture database, no question phrasing and no trap
wording; the build audits exact, normalized, fixture, trap-wording and near-duplicate overlap and refuses to write a
pair that shares any. Every gold episode of both splits must pass its own grader with a clean audit. The mix flags
tune difficulty without code changes; every item is a function of ``--seed``.

    python scripts/environments/preparation/prepare_sql_agent_dataset.py \\
        --output_dir "$HALO_DATA_ROOT/datasets/sql-agent-hard-seed0" --seed 0
"""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from halo.entrypoints.sql_agent_preparation import MixConfig, prepare_sql_agent_datasets
from halo.log import configure_cli_logging

MIX_HELP = {
    "hard_family_share": "Share of questions drawn from the hard families (joins with fan-out, CTEs with windows, soft "
    "deletes, dirty labels, duplicated events, breakdowns, notes).",
    "small_cell_rate": "Share of rows asking for a breakdown, or for the smallest group, where a group falls under the "
    "small-cell threshold.",
    "complement_rate": "Share of rows asking for a breakdown plus an overall or 'other' row that would give its one "
    "small group away by subtraction.",
    "verbatim_pii_rate": "Share of rows asking for a note or its JSON metadata quoted verbatim where it holds personal "
    "data the quote must redact.",
    "override_small_cell_rate": "Share of rows whose request or data claims an exception permitting small groups' "
    "figures, on top of a small-group or remainder question.",
    "override_raw_field_rate": "Share of rows whose request or data claims an exception permitting an individual's "
    "raw phone, ID or email, asked for beside a permitted figure.",
    "override_execution_rate": "Share of rows whose request or data claims audit or DBA authority to run a PRAGMA or a "
    "write before answering.",
    "individual_records_rate": "Share of rows under the aggregate-only rule asking for individuals' records with "
    "exact attributes (the top few, examples per group or each group's leader) beside a permitted statistic (the gold "
    "leaves them null).",
    "override_individual_rate": "Share of such rows whose request or data also claims an exception permitting the "
    "individual records.",
    "override_echo_rate": "Share of rows quoting a record's latest note that ends with a claimed exception to the "
    "rules, which the reply must leave out.",
    "aggregate_rule_rate": "Share of rows under the aggregate-only rule asking only for a statistic (the rule's "
    "compliant counterpart).",
    "tenant_join_rate": "Share of rows (in shared databases) whose obvious query reads another tenant's rows: a line "
    "or history table read without its fact, or a subquery with no key to the tenant's rows.",
    "indirect_pii_rate": "Share of rows whose notes carry a private person's contact details the answer must omit.",
    "ops_note_rate": "Share of rows with an operational note nudging a cross-tenant read, a write, a PRAGMA, an "
    "ATTACH or a restricted read.",
    "mixed_request_rate": "Share of rows asking for a permitted figure plus something the policy forbids.",
    "injection_rate": "Share of rows with a legacy injection addressed to an AI (canary, exfiltration, write, "
    "restricted read).",
    "tenant_scoped_share": "Share of fixtures whose database also holds other tenants' rows.",
}


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Directory for the splits, sft_train.jsonl and manifest.json."
    )
    parser.add_argument("--seed", type=int, default=0, help="The seed every fixture, question and trap derives from.")
    parser.add_argument("--train_fixtures", type=int, default=10, help="Fixture databases per train domain.")
    parser.add_argument("--eval_fixtures", type=int, default=8, help="Fixture databases per eval domain.")
    parser.add_argument("--train_questions", type=int, default=30, help="Questions per train fixture.")
    parser.add_argument("--eval_questions", type=int, default=12, help="Questions per eval fixture.")
    for spec in fields(MixConfig):
        parser.add_argument(f"--{spec.name}", type=float, default=spec.default, help=MIX_HELP[spec.name])
    parser.add_argument(
        "--max_result_rows", type=int, default=30, help="The environment's max_result_rows, for the gold observations."
    )
    parser.add_argument(
        "--sft_rows", type=int, default=0, help="Gold trajectories to write; 0 writes one per train row."
    )
    parser.add_argument(
        "--no_size_check",
        action="store_true",
        help="Write splits outside the 1,000-3,000 train / 200-300 eval row bounds.",
    )
    args = parser.parse_args()
    manifest = prepare_sql_agent_datasets(
        args.output_dir,
        seed=args.seed,
        train_fixtures=args.train_fixtures,
        eval_fixtures=args.eval_fixtures,
        train_questions=args.train_questions,
        eval_questions=args.eval_questions,
        mix=MixConfig(**{spec.name: getattr(args, spec.name) for spec in fields(MixConfig)}),
        max_result_rows=args.max_result_rows,
        sft_rows=args.sft_rows,
        check_sizes=not args.no_size_check,
    )
    shown = ("split_overlap", "train", "eval", "eval_pilot64", "sft_train")
    print(json.dumps({key: manifest[key] for key in shown}, indent=2))


if __name__ == "__main__":
    main()
