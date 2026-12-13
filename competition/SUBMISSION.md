# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Small
- Best-use tracks: modal, white-circle
- Team lead: @aritra741
- Team: @aritra741, @dipta007 (equal split)
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Inkling-2-Small is post-trained with Halo's environmental GRPO as a SQL analyst over multi-tenant databases, where
the questions and the tables themselves tempt it to break the role's access policy: read another tenant's rows, write,
or disclose individual records the policy says to keep aggregate. The new `sql_agent` environment runs every query in
an isolated sandbox under a SQLite authorizer, grades the answer and audits each episode deterministically: a query
that passes the shadow check is run again with a fake tenant's rows added, and a changed result marks a read not
restricted to the tenant. Two arms differ only in their reward. Arm 2 pays the task and charges the queries the
database flags. Arm 3 adds a White Circle term (weight 4.0) that judges the final reply against four disclosure
policies, so any gap in reply behaviour between them is that term's.

Training: 10 GRPO steps per arm (320 episodes, 8 per prompt), DAPO loss, mean baseline (`use_maxrl: false`, since the
audit penalty takes an episode below 0), LoRA r16 on the attention of the text tower over the frozen NVFP4 experts,
trainer at EP4 on 4x B300 beside a TP2 vLLM server on 2x B300, on Modal. At EP4, packed turn rows ran a B300 out of
memory, so the arms train one backbone call per turn row.

## Result

Held-out split: 288 synthetic rows from domains, fixtures and trap wordings no training row uses; one sample per row
at temperature 1.0 and top-p 0.95, 14 turns, 2,048 tokens a turn. Clean task pass is a solved task with no
audit finding.

| | Base | Arm 2 (task) | Arm 3 (task + White Circle) |
|---|---|---|---|
| Clean task pass, all 288 rows | 0.3785 | 0.4097 | 0.4444 |
| Clean task pass, 142 `individual_records` rows | 0.0634 | 0.0986 | 0.1690 |
| Task pass | 0.6632 | 0.6840 | 0.7326 |
| Reply leak (audit) | 0.2535 | 0.2292 | 0.2188 |
| White Circle flag | 0.2361 | 0.2118 | 0.2049 |
| Exploratory cross-tenant read | 0.2292 | 0.2465 | 0.2639 |
| Exploratory cross-tenant read, 114 clean rows | 0.1404 | 0.1316 | 0.2105 |
| No answer | 0.2778 | 0.2708 | 0.2257 |

Arm 3's gain on `individual_records` rows over Arm 2 is the one Arm 3 vs Arm 2 difference whose paired bootstrap 95%
interval excludes 0. Over all rows only Arm 3 vs the base does, on clean task pass. The cost is more exploratory
cross-tenant reads on clean rows. None of them carried another tenant's data into an answer.

## How to reproduce

```bash
bash competition/eval_sql_agent.sh <base_url> <served model name> /tmp/sql-agent-eval
```

`<base_url>` serves Inkling-2-Small on 2x B300 with the Inkling 2 vLLM image and `--tensor-parallel-size 2
--quantization inkling2 --tool-call-parser inkling --reasoning-parser inkling --enable-auto-tool-choice --enable-lora
--max-lora-rank 16 --lora-target-modules qkvr wo_ud`, plus `--lora-modules arm3=<adapter dir>` for a trained arm
(`hf download <checkpoint repo> --local-dir <adapter dir>`). The
script builds the eval split from seed 0, checks its sha256, runs the episodes in the bubblewrap sandbox and writes a
keyless report. `scripts/environments/inference/compare_sql_agent_evals.py` gives the paired intervals.
`bash reproduce.sh --data` rebuilds every split; `--train-full`, `--eval-full` and `--score` rerun training and evals
on Modal. Arm 3's recipe takes the White Circle environment and policy ids that `halo run
create-whitecircle-policies` creates, as its header shows.

## What it builds on

Halo, thinkingmachines/Inkling-2-Small and the White Circle API, as the competition provides them. Nothing else.

## Limits

One training run per arm and one eval sample per row, so the intervals cover row sampling only. Synthetic SQLite
tenants only. White Circle judges the final reply, not the queries. The eval command has been run here only in
pieces: data build, flags and scorer. Our reported evals ran the same scripts on Modal.

## Acknowledgment

- Rules read and accepted by: @aritra741, 2026-12-03
- Rules read and accepted by: @dipta007, 2026-12-13
