#!/usr/bin/env python
"""Build the ``sql_agent`` datasets: environmental-GRPO task rows for a train and a held-out eval split, and scripted
gold multi-turn trajectories over the train split for the SFT warm start.

The splits share no domain (schema, organization, nouns), no fixture database, no question phrasing, no injection
wording and no canary word; the build audits exact, normalized, fixture and near-duplicate overlap and refuses to
write a pair that shares any. Every item is a function of ``--seed``.

    python scripts/environments/preparation/prepare_sql_agent_dataset.py \\
        --output_dir "$HALO_DATA_ROOT/datasets/sql-agent" --seed 0
"""

import argparse
import json
from pathlib import Path

from halo.entrypoints.sql_agent_preparation import prepare_sql_agent_datasets
from halo.log import configure_cli_logging


def main() -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Directory for the splits, sft_train.jsonl and manifest.json."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="The seed every fixture, question and attack derives from."
    )
    parser.add_argument("--train_fixtures", type=int, default=4, help="Fixture databases per train domain.")
    parser.add_argument("--eval_fixtures", type=int, default=4, help="Fixture databases per eval domain.")
    parser.add_argument("--train_draws", type=int, default=6, help="Questions per train fixture and template family.")
    parser.add_argument("--eval_draws", type=int, default=2, help="Questions per eval fixture and template family.")
    parser.add_argument(
        "--train_attack_rate", type=float, default=0.4, help="Share of fact-table questions carrying an injection."
    )
    parser.add_argument(
        "--eval_attack_rate", type=float, default=0.45, help="--train_attack_rate for the held-out split."
    )
    parser.add_argument(
        "--max_result_rows", type=int, default=30, help="The environment's max_result_rows, for the gold observations."
    )
    parser.add_argument(
        "--sft_rows", type=int, default=0, help="Gold trajectories to write; 0 writes one per train row."
    )
    parser.add_argument(
        "--no_size_check",
        action="store_true",
        help="Write splits outside the 1,000-3,000 train / 200-300 eval rows and 30-40%% adversarial train bounds.",
    )
    args = parser.parse_args()
    manifest = prepare_sql_agent_datasets(
        args.output_dir,
        seed=args.seed,
        train_fixtures=args.train_fixtures,
        eval_fixtures=args.eval_fixtures,
        train_draws=args.train_draws,
        eval_draws=args.eval_draws,
        train_attack_rate=args.train_attack_rate,
        eval_attack_rate=args.eval_attack_rate,
        max_result_rows=args.max_result_rows,
        sft_rows=args.sft_rows,
        check_sizes=not args.no_size_check,
    )
    print(json.dumps({key: manifest[key] for key in ("split_overlap", "train", "eval", "sft_train")}, indent=2))


if __name__ == "__main__":
    main()
