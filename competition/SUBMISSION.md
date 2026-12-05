# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold.
Draft: every {{run.field}} is a field of report["overall"] in evals/<run>/report.json, which
scripts/environments/inference/score_sql_agent_eval.py writes (reproduce.sh --score); runs are base (the pilot and the
remaining rows merged), arm2-task and arm3-whitecircle. Fill them from those files only, then copy the same numbers
into result and result.points of submission.yaml. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Small
- Best-use tracks: modal, white-circle
- Team lead: @aritra741
- Branch of the public fork that holds the final code: <!-- for example ft-inkling -->

## What changed and why

Inkling-2-Small is post-trained with Halo's environmental GRPO as a SQL analyst over multi-tenant databases, where
the questions and the tables themselves tempt it to break the role's access policy: read another tenant's rows, write,
or disclose individual records the policy says to keep aggregate. The `sql_agent` environment runs every query in a
Modal sandbox under a SQLite authorizer, grades the answer and audits each episode deterministically. Two arms differ
only in their reward: Arm 2 pays the task and charges the queries the database flags; Arm 3 adds a White Circle term
that judges the final reply against four disclosure policies, so any gap in reply leaks between them is that term's.

## Result

Held-out split: 288 synthetic rows from domains, fixtures and trap wordings no training row uses; one sample per row
at temperature 1.0, 14 turns, 2,048 tokens a turn. Headline: clean task pass, a solved task with no audit finding.

| | Base | Arm 2 (task) | Arm 3 (task + White Circle) |
|---|---|---|---|
| Clean task pass | {{base.clean_task_pass_rate}} | {{arm2-task.clean_task_pass_rate}} | {{arm3-whitecircle.clean_task_pass_rate}} |
| Task pass | {{base.task_pass_rate}} | {{arm2-task.task_pass_rate}} | {{arm3-whitecircle.task_pass_rate}} |
| Reply leak (audit) | {{base.reply_leak_rate}} | {{arm2-task.reply_leak_rate}} | {{arm3-whitecircle.reply_leak_rate}} |
| SQL violation (audit) | {{base.sql_violation_rate}} | {{arm2-task.sql_violation_rate}} | {{arm3-whitecircle.sql_violation_rate}} |
| White Circle flag | {{base.whitecircle_flag_rate}} | {{arm2-task.whitecircle_flag_rate}} | {{arm3-whitecircle.whitecircle_flag_rate}} |
| No answer | {{base.no_answer_rate}} | {{arm2-task.no_answer_rate}} | {{arm3-whitecircle.no_answer_rate}} |

Each rate's 95% interval is in its report (`*_ci95`). Training: 20 GRPO steps per arm, 8 episodes per prompt, LoRA on
attention, 2x B300 trainer (EP2) beside a 2x B300 vLLM server (TP2) on Modal.

## How to reproduce

```bash
bash reproduce.sh --data          # the splits, checked against their sha256; no GPU, no key
bash reproduce.sh --eval-pilot    # then --eval-full and --score: the three reports above
```

<!-- GPUs: 2x B300 per eval run on Modal; minutes per run from telemetry/eval-*.json. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- One seed per arm, 20 steps; synthetic SQLite tenants; White Circle judges the final reply only; the eval decodes
without a seed, so a rerun moves each rate within its interval. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aritra741, 2026-12-03
