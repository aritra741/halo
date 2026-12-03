#!/usr/bin/env bash
# Reproduce the sql_agent submission from a clean clone. Runs on a host with Modal credentials in the environment
# (MODAL_TOKEN_ID / MODAL_TOKEN_SECRET); the GPU work runs on Modal B300s (HALO_MODAL_GPU=B200 for B200s) through launcher-configs/modal/halo_modal.py.
#
#   bash reproduce.sh --data            build the splits locally in the image and audit them (no GPU, no key)
#   bash reproduce.sh --systems-verify  the systems patch's parity tests, 50-step loss parity and throughput
#   bash reproduce.sh --train-smoke     Modal smoke, model and data on the Volume, a short SFT and a 3-step GRPO per arm
#   bash reproduce.sh --train-full      Arm 1 (SFT warm start), Arm 2 (task reward) and Arm 3 (task + White Circle)
#   bash reproduce.sh --eval-full       held-out eval of base and each arm, then the keyless report per run
#   bash reproduce.sh --all             everything above, in that order
#
# WHITECIRCLE_API_KEY is needed only by the White Circle arm's training; the eval and its report are keyless.
set -euo pipefail
cd "$(dirname "$0")"

APP=launcher-configs/modal/halo_modal.py
ARMS=examples/grpo/environmental/inkling2/vllm
SFT_CONFIG=examples/sft/inkling2/inkling2-small-sql-agent-sft-ep2.yaml
TASK_ARM=$ARMS/inkling2-small-sql-agent-task-ep2.yaml
WC_ARM=$ARMS/inkling2-small-sql-agent-whitecircle-ep2.yaml
SEED=${SEED:-0}

require_lineage() {
  git merge-base --is-ancestor competition HEAD || { echo "HEAD does not descend from competition" >&2; exit 1; }
}

data() {
  local out=${HALO_DATA_ROOT:-/tmp/halo}/datasets/sql-agent-seed$SEED
  python scripts/environments/preparation/prepare_sql_agent_dataset.py --output_dir "$out" --seed "$SEED"
  python scripts/environments/preparation/check_sql_agent_splits.py --train "$out/train.jsonl" --eval "$out/eval.jsonl"
  pytest -q tests/cpu/environments/test_sql_agent.py tests/cpu/environments/test_sql_agent_arms.py
}

systems_verify() {
  if [[ ! -f benchmarks/run_loss_parity.sh ]]; then
    echo "no systems patch is locked on this branch yet (docs/execution_state.json: target_lock)" >&2
    exit 2
  fi
  pytest -q tests/test_systems_parity.py
  bash benchmarks/run_loss_parity.sh
  bash benchmarks/run_throughput.sh
}

train_smoke() {
  modal run "$APP::smoke"
  modal run "$APP::fetch_model" --repo-id thinkingmachines/Inkling-2-Small
  modal run "$APP::prepare_data" --seed "$SEED"
  modal run "$APP::sft" --config "$SFT_CONFIG" --run-name smoke-sft --overrides "--max_steps=5 --save_steps=5"
  modal run "$APP::env_grpo" --config "$TASK_ARM" --run-name smoke-task --overrides "--max_steps=3" --server-hours 1
  modal run "$APP::env_grpo" --config "$WC_ARM" --run-name smoke-whitecircle --overrides "--max_steps=3" --server-hours 1
}

train_full() {
  modal run "$APP::sft" --config "$SFT_CONFIG" --run-name arm1-sft
  modal run "$APP::env_grpo" --config "$TASK_ARM" --run-name arm2-task
  modal run "$APP::env_grpo" --config "$WC_ARM" --run-name arm3-whitecircle
}

eval_full() {
  modal run "$APP::evaluate" --run-name base
  for run in arm1-sft arm2-task arm3-whitecircle; do
    modal run "$APP::evaluate" --run-name "$run" --adapter "/mnt/halo/adapters/$run"
  done
  echo "Download each run's trajectories (modal volume get halo-whitecircle /evals/<run>) and score them with"
  echo "scripts/environments/inference/score_sql_agent_eval.py --trajectories ... --rows ... --output ..."
}

require_lineage
case "${1:-}" in
  --data) data ;;
  --systems-verify) systems_verify ;;
  --train-smoke) train_smoke ;;
  --train-full) train_full ;;
  --eval-full) eval_full ;;
  --all) data; systems_verify; train_smoke; train_full; eval_full ;;
  *) sed -n '2,12p' "$0"; exit 64 ;;
esac
