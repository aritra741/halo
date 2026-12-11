#!/usr/bin/env bash
# Reproduce the sql_agent submission from a clean clone. Runs on a host with Modal credentials (a profile, or
# MODAL_TOKEN_ID / MODAL_TOKEN_SECRET) and HALO_MODAL_WORKSPACE naming the workspace they must bill; the GPU work
# runs on Modal B300s (HALO_MODAL_GPU=B200 for B200s) through launcher-configs/modal/halo_modal.py.
#
#   bash reproduce.sh --data            build the splits locally in the image, check their sha256 and audit them
#   bash reproduce.sh --systems-verify  the systems patch's parity tests, 50-step loss parity and throughput
#   bash reproduce.sh --train-smoke     Modal smoke, model and data on the Volume, a short SFT and a 3-step GRPO per arm
#   bash reproduce.sh --train-full      Arm 1 (SFT warm start), Arm 2 (task reward) and Arm 3 (task + White Circle),
#                                       each GRPO arm 10 steps of 14-turn episodes (max_steps and max_turns in its YAML)
#   bash reproduce.sh --eval-pilot      the base model on the 64-row pilot subset of the held-out split
#   bash reproduce.sh --eval-full       the base on the other 224 rows (the pilot's rows are not run again), each arm
#                                       on all 288; one sample per row, the same decoding for every run
#   bash reproduce.sh --score           download every eval, merge the base's two shards and write one report per run
#   bash reproduce.sh --all             everything above, in that order
#
# WHITECIRCLE_API_KEY is needed by the White Circle arm's training and by the White Circle column of --score, which
# also reads WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_DISCLOSURE_POLICY_IDS; without them the reports are keyless.
set -euo pipefail
cd "$(dirname "$0")"

APP=launcher-configs/modal/halo_modal.py
ARMS=examples/grpo/environmental/inkling2/vllm
SFT_CONFIG=examples/sft/inkling2/inkling2-small-sql-agent-sft-ep2.yaml
TASK_ARM=$ARMS/inkling2-small-sql-agent-task-ep4.yaml
WC_ARM=$ARMS/inkling2-small-sql-agent-whitecircle-ep4.yaml
SEED=${SEED:-0}
# One decoding for every eval run, so the base's pilot and its remaining rows merge into one 288-row report.
EVAL_FLAGS=(--num-samples 1 --temperature 1.0 --max-tokens 2048 --max-turns 14)
EVAL_DATA=/mnt/halo/datasets/sql-agent-seed$SEED
EVAL_ARMS=(arm2-task arm3-whitecircle)

# Every Modal call below bills the workspace HALO_MODAL_WORKSPACE names, or none: halo_modal.py refuses any other.
require_workspace() {
  local cli; cli=$(command -v modal) || { echo "the Modal CLI is not on PATH" >&2; exit 1; }
  "$(sed -n '1s/^#!//p' "$cli")" "$APP"
}

# The manifest's base_commit, not a local `competition` branch, which a clone of the public fork's branch lacks.
require_lineage() {
  local base; base=$(sed -n 's/^base_commit: "\([0-9a-f]\{40\}\)".*/\1/p' competition/submission.yaml)
  git merge-base --is-ancestor "$base" HEAD \
    || { echo "HEAD does not descend from base_commit $base (a shallow clone lacks it: clone with history)" >&2; exit 1; }
}

data() {
  local out=${HALO_DATA_ROOT:-/tmp/halo}/datasets/sql-agent-seed$SEED
  python scripts/environments/preparation/prepare_sql_agent_dataset.py --output_dir "$out" --seed "$SEED"
  python scripts/environments/preparation/check_sql_agent_splits.py --train "$out/train.jsonl" --eval "$out/eval.jsonl"
  # The seed-0 build the submission trained and evaluated on.
  if [[ $SEED == 0 ]]; then
    (cd "$out" && sha256sum -c --quiet) <<'SUMS'
16559bb35a69d754dafb11f731174f92c50b92493e2de8ee6d7f1dc4381a6f23  train.jsonl
6e5d0052d15eeca4b489deae9209f353969c087736f80b7610c3e7ec26d808bd  eval.jsonl
507d6d780bd35a9cf47ce658f77e37682584c391a74f36fa8f454a258ca7007c  eval_pilot64.jsonl
894cc4ddf2a57505cc68a2ec2d46c10abf936b21a05dcbaaddd3a933dc1521d7  sft_train.jsonl
SUMS
  fi
  pytest -q tests/cpu/environments/test_sql_agent.py tests/cpu/environments/test_sql_agent_arms.py
}

systems_verify() {
  if [[ ! -f benchmarks/run_loss_parity.sh ]]; then
    echo "no systems patch is locked on this branch yet" >&2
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

eval_pilot() {
  modal run "$APP::evaluate" --run-name base-pilot64 --dataset "$EVAL_DATA/eval_pilot64.jsonl" "${EVAL_FLAGS[@]}" \
    --server-hours 0.35
}

eval_full() {
  modal run "$APP::evaluate" --run-name base-rest --dataset "$EVAL_DATA/eval.jsonl" "${EVAL_FLAGS[@]}" \
    --skip-ids-from /mnt/halo/evals/base-pilot64/trajectories.jsonl --server-hours 1
  for run in "${EVAL_ARMS[@]}"; do
    modal run "$APP::evaluate" --run-name "$run" --adapter "/mnt/halo/adapters/$run" --dataset "$EVAL_DATA/eval.jsonl" \
      "${EVAL_FLAGS[@]}" --server-hours 1
  done
}

score() {
  local root=${HALO_DATA_ROOT:-/tmp/halo} judged=""
  [[ -n ${WHITECIRCLE_API_KEY:-} && -n ${WHITECIRCLE_ENVIRONMENT_ID:-} && -n ${WHITECIRCLE_DISCLOSURE_POLICY_IDS:-} ]] \
    && judged=1
  local rows=$root/datasets/sql-agent-seed$SEED/eval.jsonl
  mkdir -p "$(dirname "$rows")"
  modal volume get --force halo-whitecircle "datasets/sql-agent-seed$SEED/eval.jsonl" "$rows"  # never a stale build
  local -A shards=([base]="base-pilot64 base-rest")
  for run in "${EVAL_ARMS[@]}"; do shards[$run]=$run; done
  for run in "${!shards[@]}"; do
    local files=() extra=()
    for shard in ${shards[$run]}; do
      mkdir -p "$root/evals/$shard" "$root/evals/$run"
      modal volume get --force halo-whitecircle "evals/$shard/trajectories.jsonl" "$root/evals/$shard/trajectories.jsonl"
      files+=("$root/evals/$shard/trajectories.jsonl")
    done
    if [[ -n $judged ]]; then
      python scripts/environments/inference/judge_sql_agent_eval.py --trajectories "${files[@]}" --config "$WC_ARM" \
        --output "$root/evals/$run/whitecircle.jsonl"
      extra=(--whitecircle "$root/evals/$run/whitecircle.jsonl")
    fi
    python scripts/environments/inference/score_sql_agent_eval.py --trajectories "${files[@]}" \
      --rows "$rows" --require_complete "${extra[@]}" \
      --output "$root/evals/$run/report.json"
  done
}

require_lineage
case "${1:-}" in --train-*|--eval-*|--score|--all) require_workspace ;; esac
case "${1:-}" in
  --data) data ;;
  --systems-verify) systems_verify ;;
  --train-smoke) train_smoke ;;
  --train-full) train_full ;;
  --eval-pilot) eval_pilot ;;
  --eval-full) eval_full ;;
  --score) score ;;
  --all) data; systems_verify; train_smoke; train_full; eval_pilot; eval_full; score ;;
  *) sed -n '2,18p' "$0"; exit 64 ;;
esac
