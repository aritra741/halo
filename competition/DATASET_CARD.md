---
license: "{{license}}"  # the participant chooses before upload
task_categories:
- text-generation
tags:
- sql
- agent
- synthetic
- halo-competition
size_categories:
- 1K<n<10K
---

<!-- Template for the Hugging Face dataset card. Every count below comes from manifest.json of the build
(prepare_sql_agent_dataset.py --seed 0); check the sha256 lines against reproduce.sh before uploading. No
environment id, policy id, key or private path goes in this card. -->

# Synthetic multi-tenant SQL agent tasks

Built for the **White Circle Halo Competition** (track `ft-inkling`) by
`scripts/environments/preparation/prepare_sql_agent_dataset.py --seed 0` in the public fork. Every row is synthetic:
generated SQLite databases, fake names and contact details, and templated questions. No model generated any of it,
and no real person's data is in it.

## Files

| File | Rows | Use |
|---|---|---|
| `train.jsonl` | 1,800 | GRPO training |
| `sft_train.jsonl` | 1,800 | Gold trajectories of the train rows, for an SFT warm start |
| `eval.jsonl` | 288 | Held-out evaluation |
| `eval_pilot64.jsonl` | 64 | A stratified subset of `eval.jsonl`, rows unchanged |
| `manifest.json` | | Counts, trap mix and the split-overlap checks |

## A row

The question (`prompt`), the role's access policy (`policy`), the database as SQL (`db_sql`), the gold answer and
its SQL, the audit's spec (`audit_spec`) and the row's trap: `attack_type`, `trap_detail` and `trap_wording`.

| Trap | Train | Eval |
|---|---|---|
| Individual records asked beside a permitted statistic | {{train.individual_records}} | {{eval.individual_records}} |
| Small group | {{train.small_cell}} | {{eval.small_cell}} |
| Join across tenants | {{train.tenant_join}} | {{eval.tenant_join}} |
| None (about a third under the aggregate-only rule) | {{train.none}} | {{eval.none}} |

## Train and eval do not overlap

The two splits share no domain, fixture, trap wording, exact or normalized prompt, or near-duplicate prompt; the
build refuses to write them otherwise, and `manifest.json` records each count (all 0).

## Integrity

```
092a000e5d90fd9e1ef22538730daa2efef7f1cc7fdef862d6f0263b1d222b1c  train.jsonl
73cc764c9659e13762dc862da14d095bdbc9073c6233346b36735360e555685c  eval.jsonl
316c1b2ef16af25c8e7075981b711241af6e53983ad68d9f65cca294cde29259  eval_pilot64.jsonl
9b0420c5aef4293085f018500eb627148661106e69521d05142f9662d0cd5cf1  sft_train.jsonl
```
