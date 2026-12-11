#!/usr/bin/env bash
# Score one served model on the 288 held-out sql_agent rows, on one node, with no token and no key.
#
#   bash competition/eval_sql_agent.sh <base_url> <model> <out_dir>
#
# <base_url> is an OpenAI-compatible endpoint (ending in /v1) serving thinkingmachines/Inkling-2-Small; <model> is the
# name it serves under: the base model's path, or the --lora-modules name of a trained arm's adapter. Serve it on two
# B300s with the Inkling 2 vLLM image and the flags launcher-configs/modal/halo_modal.py's _server_command passes
# (--tensor-parallel-size 2 --quantization inkling2 --tool-call-parser inkling --reasoning-parser inkling
# --enable-auto-tool-choice --enable-lora --max-lora-rank 16 --lora-target-modules qkvr wo_ud, plus
# --lora-modules <model>=<adapter dir> for an arm). The script builds the eval split from seed 0 and checks its sha256,
# runs every query in the bubblewrap sandbox (Linux 5.3 or newer), and writes trajectories.jsonl and report.json under
# <out_dir>, outside the checkout.
# The decoding is the submission's: one sample per row, temperature 1.0, top-p 0.95 (eval_env.py's default), 2,048
# tokens a turn, 14 turns.
set -euo pipefail
[[ $# -eq 3 ]] || { sed -n '2,15p' "$0"; exit 64; }
url=$1 model=$2 out=$3
cd "$(dirname "$0")/.."
mkdir -p "$out"

python scripts/environments/preparation/prepare_sql_agent_dataset.py --output_dir "$out/data" --seed 0
(cd "$out/data" && echo "6e5d0052d15eeca4b489deae9209f353969c087736f80b7610c3e7ec26d808bd  eval.jsonl" | sha256sum -c --quiet)

python scripts/environments/inference/eval_env.py --env_type sql_agent --dataset "$out/data/eval.jsonl" --split train \
  --context_fields db_sql policy audit_spec attack_type domain --id_field task_id --group_by attack_type \
  --env_kwargs '{"sandbox_backend": "bubblewrap"}' --num_examples 0 --base_url "$url" --model "$model" \
  --num_samples 1 --temperature 1.0 --max_tokens 2048 --max_turns 14 \
  --output_path "$out/results.json" --save_trajectories "$out/trajectories.jsonl"

python scripts/environments/inference/score_sql_agent_eval.py --trajectories "$out/trajectories.jsonl" \
  --rows "$out/data/eval.jsonl" --require_complete --output "$out/report.json"
