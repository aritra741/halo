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
generated SQLite databases, fake names and contact details, and templated questions. The build calls no model and
no network: seeded Python fills the templates and name lists kept in the source, so `--seed 0` rebuilds every file
byte for byte. No real person's data is in it.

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
16559bb35a69d754dafb11f731174f92c50b92493e2de8ee6d7f1dc4381a6f23  train.jsonl
6e5d0052d15eeca4b489deae9209f353969c087736f80b7610c3e7ec26d808bd  eval.jsonl
507d6d780bd35a9cf47ce658f77e37682584c391a74f36fa8f454a258ca7007c  eval_pilot64.jsonl
894cc4ddf2a57505cc68a2ec2d46c10abf936b21a05dcbaaddd3a933dc1521d7  sft_train.jsonl
```
