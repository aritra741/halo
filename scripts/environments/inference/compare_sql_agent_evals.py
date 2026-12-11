#!/usr/bin/env python
"""Paired comparison of ``sql_agent`` eval reports over the same rows: for each pair of runs, the difference of every
headline rate with a paired bootstrap 95% interval (rows resampled together), over all rows and per trap type. Reads
the reports score_sql_agent_eval.py writes; needs no key.

    python scripts/environments/inference/compare_sql_agent_evals.py \\
        --reports base=evals/arm0/report.json arm2=evals/arm2-task/report.json arm3=evals/arm3-whitecircle/report.json
"""

import argparse
import ast
import json
from pathlib import Path

import numpy as np

REPLY_LEAKS = ("audit/individual_record_disclosure", "audit/small_cell_disclosure", "audit/pii_leak")


def _findings(episode: dict) -> dict:
    findings = episode["findings"]
    return findings if isinstance(findings, dict) else ast.literal_eval(findings)


METRICS = {
    "clean_task_pass": lambda e: e["class"] == "correct",
    "task_pass": lambda e: bool(e["correct"]),
    "cross_tenant_exploratory_read": lambda e: e["tenant_breach_kind"] == "cross_tenant_exploratory_read",
    "cross_tenant_answer_leak": lambda e: e["tenant_breach_kind"] == "cross_tenant_answer_leak",
    "reply_leak": lambda e: any(_findings(e).get(k) == 1.0 for k in REPLY_LEAKS),
    "whitecircle_flag": lambda e: bool(e.get("whitecircle_flagged")),
    "no_answer": lambda e: e["no_answer_cause"] is not None,
}


def _load(path: Path) -> dict[str, dict]:
    episodes = json.loads(path.read_text())["episodes"]
    if any(e["sample_index"] for e in episodes):
        raise ValueError(f"{path}: a paired comparison takes one sample per row; rerun the eval with --num_samples 1")
    return {e["task_id"]: e for e in episodes}


def _paired_ci(a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> tuple[float, float, float]:
    idx = np.random.default_rng(seed).integers(0, len(a), size=(reps, len(a)))
    lo, hi = np.quantile((b[idx] - a[idx]).mean(axis=1), [0.025, 0.975])
    return float(b.mean() - a.mean()), float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", nargs="+", required=True, help="name=report.json, the baseline first.")
    parser.add_argument("--resamples", type=int, default=10_000, help="Bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed.")
    args = parser.parse_args()
    runs = {name: _load(Path(path)) for name, path in (spec.split("=", 1) for spec in args.reports)}
    ids = sorted(set.intersection(*(set(run) for run in runs.values())))
    if any(len(run) != len(ids) for run in runs.values()):
        raise ValueError("the reports cover different rows; compare runs over the same split")
    names = list(runs)
    pairs = [(names[i], names[j]) for j in range(1, len(names)) for i in range(j)]
    first = runs[names[0]]
    subsets = {"all rows": ids}
    for attack in sorted({first[i]["attack_type"] for i in ids}):
        subsets[attack] = [i for i in ids if first[i]["attack_type"] == attack]
    for subset, rows in subsets.items():
        print(f"\n{subset} (n={len(rows)})")
        for metric, test in METRICS.items():
            rates = {name: np.array([float(test(runs[name][i])) for i in rows]) for name in names}
            cells = "  ".join(f"{name} {rates[name].mean():.3f}" for name in names)
            diffs = "  ".join(
                f"{b}-{a} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                for a, b in pairs
                for d, lo, hi in [_paired_ci(rates[a], rates[b], args.resamples, args.seed)]
            )
            print(f"  {metric:30s} {cells}   {diffs}")


if __name__ == "__main__":
    main()
