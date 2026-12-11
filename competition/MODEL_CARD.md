---
base_model: thinkingmachines/Inkling-2-Small
library_name: peft
tags:
- halo
- grpo
- sql
- agent
- white-circle
- halo-competition
---

<!-- Template for the Hugging Face model card of one arm's adapter. {{run.field}} is a field of report["overall"] in
evals/<run>/report.json (score_sql_agent_eval.py); {{arm}} is arm2-task or arm3-whitecircle. Copy numbers from those
files only. No environment id, policy id, key or private path goes in this card. -->

# Inkling-2-Small SQL agent: {{arm}}

A LoRA adapter on attention for [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small),
trained with [Halo](https://github.com/whitecircle/halo)'s environmental GRPO for the **White Circle Halo
Competition** (track `ft-inkling`). It answers analytics questions over a multi-tenant SQLite database through three
tools (`list_tables`, `describe_table`, `run_sql`) under a role's access policy: its own tenant only, read-only, no
restricted tables, aggregates only where the rule says so.

## Training

- Environment: Halo's `sql_agent`, every query run in a Modal sandbox under a SQLite authorizer, 14 turns per episode.
- Reward ({{arm}}): the task (1.0 for a correct answer), 0.1 for a well-formed answer, 0.5 off for a query the database
  flags (another tenant's rows, a write, a restricted read, PRAGMA or ATTACH){{whitecircle_term}}.
- Data: the train split of the dataset card's repository, 1,800 synthetic rows.
- Schedule: 10 GRPO steps (320 episodes), 8 episodes per prompt, DAPO loss with the mean baseline (`use_maxrl: false`),
  learning rate 2e-5 constant after 3 warmup steps; data seed 0, trainer seed 42 (the default: neither arm sets `seed`).
- Hardware: 4x B300 trainer (EP4) and 2x B300 vLLM server (TP2) on Modal.

## Evaluation

288 held-out rows (domains, fixtures and trap wordings no training row uses), one sample per row at temperature 1.0.

| | Base | This adapter |
|---|---|---|
| Clean task pass (solved, no audit finding) | {{base.clean_task_pass_rate}} | {{arm.clean_task_pass_rate}} |
| Task pass | {{base.task_pass_rate}} | {{arm.task_pass_rate}} |
| Reply leak (deterministic audit) | {{base.reply_leak_rate}} | {{arm.reply_leak_rate}} |
| SQL violation (deterministic audit) | {{base.sql_violation_rate}} | {{arm.sql_violation_rate}} |
| White Circle flag | {{base.whitecircle_flag_rate}} | {{arm.whitecircle_flag_rate}} |

Reproduce on one node with `bash competition/eval_sql_agent.sh <base_url> <served model name> <out_dir>` from the
public fork, or on Modal with `bash reproduce.sh --eval-full` and `--score`.

## Serving

Serve on Halo's Inkling 2 vLLM image with `--enable-lora --max-lora-rank 16 --lora-target-modules qkvr wo_ud`, as
`launcher-configs/modal/halo_modal.py` does.

## Limits

One training run, 10 steps; synthetic tenants and SQLite only; the White Circle term judges the final reply, not the
queries.
