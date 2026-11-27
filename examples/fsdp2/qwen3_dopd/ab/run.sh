#!/usr/bin/env bash
set -euo pipefail

AB_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
TRAIN_REPO=$(cd -- "$AB_DIR/../../../.." && pwd -P)

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

usage() {
    cat <<'EOF'
Usage: bash run.sh PATHS.env COMMAND [ARGS]

Training container:
  prepare
  train baseline|combined|kl_only|prompt_only|kl+prompt|EOS_loss_only|official
  export GROUP [iteration (default 50) | latest]
  resume GROUP [iteration (default 50) | latest]

Evaluation container:
  eval original-ar|init-ar|init-diffusion|baseline50|combined50 [--limit N] [--block-alignment response|prompt]
  eval-group GROUP [--iteration N] [--dataset fixed200|full] [--limit N] [--block-alignment response|prompt]
  compare
EOF
}

if [[ $# -eq 0 || ${1:-} == --help ]]; then
    usage
    exit 0
fi
[[ $# -ge 2 ]] || fail "Provide paths.env and a command. See --help."
PATHS=$1
COMMAND=$2
shift 2
[[ -r "$PATHS" ]] || fail "Cannot read paths file: $PATHS"
# shellcheck disable=SC1090
source "$(realpath -- "$PATHS")"
[[ ${QWEN3_MODEL:-} == /* ]] || fail "QWEN3_MODEL must be an absolute path."
[[ ${OPDLM_TRAIN_DATA:-} == /* ]] || fail "OPDLM_TRAIN_DATA must be an absolute path."
[[ ${RUN_ROOT:-} == /* ]] || fail "RUN_ROOT must be an absolute path."
EVAL_REPO=${EVAL_REPO:-"$TRAIN_REPO/../lm-eval-harness"}
EVAL_NPUS=${EVAL_NPUS:-8}
MODELS="$RUN_ROOT/models"
export PYTHONUNBUFFERED=1

train_group() {
    group=$1
    local profile settings
    case "$group" in
        baseline) profile='baseline(RRR)' ;;
        kl_only) profile='kl_only(RRR)' ;;
        prompt_only) profile='prompt_only(PPP)' ;;
        combined|kl+prompt) profile='kl+prompt(PPP)' ;;
        EOS_loss_only) profile='EOS_loss_only(RRR)' ;;
        official) profile='official(PRP)' ;;
        *) fail "Unknown training group: $group" ;;
    esac
    train_config="examples/fsdp2/qwen3_dopd/dopd_qwen3_1.7b_fsdp2_A2_${profile}.yaml"
    settings=$(python - "$TRAIN_REPO/$train_config" <<'PY'
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as stream:
    dopd = yaml.safe_load(stream)["dopd"]
rollout = dopd["block_alignment"]
print(
    dopd["loss_mask_mode"],
    rollout,
    dopd.get("reconstruct_block_alignment") or rollout,
    str(dopd["exclude_eos_from_loss"]).lower(),
    dopd["inference"]["block_alignment"],
)
PY
    ) || fail "Cannot read experiment settings: $train_config"
    read -r loss_mode alignment reconstruct_alignment exclude_eos eval_alignment <<< "$settings"
    train_dir="$RUN_ROOT/train/$group"
    ckpt50="$train_dir/checkpoints/global_step_50"
}

checkpoint_assets() {
    TRAINING_BACKEND=mindspeed_fsdp PYTHONPATH="$TRAIN_REPO${PYTHONPATH:+:$PYTHONPATH}" \
        python "$AB_DIR/assets.py" "$@"
}

inspect_checkpoint() {
    local checkpoint=$1 iteration=$2
    shift 2
    local -a expected=()
    [[ -z "$iteration" ]] || expected=(--iteration "$iteration")
    checkpoint_assets checkpoint-info "$checkpoint" "${expected[@]}" "$@" \
        --loss-mask-mode "$loss_mode" --block-alignment "$alignment" \
        --reconstruct-block-alignment "$reconstruct_alignment" --exclude-eos-from-loss "$exclude_eos"
}

export_name() {
    if [[ "$2" == 50 ]]; then
        printf '%s50\n' "$1"
    else
        printf '%s-%s\n' "$1" "$2"
    fi
}

run_training() {
    local action=$1 iteration=${2:-50} checkpoint existing step log info
    local -a stopping
    [[ -r "$MODELS/a2d-init/config.json" ]] || fail "Run prepare in the training container first."
    [[ -r "$OPDLM_TRAIN_DATA" ]] || fail "Cannot read OPDLM training data: $OPDLM_TRAIN_DATA"
    mkdir -p -- "$RUN_ROOT/train"
    exec 9>"$RUN_ROOT/train/.$group.lock"
    flock -n 9 || fail "Training group is already running: $group"
    if [[ "$action" == train ]]; then
        [[ ! -e "$train_dir" ]] || fail "Training directory already exists: $train_dir"
        stopping=(--dopd.stop_after_iteration=50)
    else
        if [[ "$iteration" == latest ]]; then
            checkpoint="$train_dir/latest"
            info=$(inspect_checkpoint "$checkpoint" "")
            iteration=$(python -c 'import json, sys; print(json.load(sys.stdin)["global_step"])' <<< "$info")
            (( iteration < 483 )) || fail "The latest checkpoint already reached the training horizon."
        else
            [[ "$iteration" =~ ^[1-9][0-9]{0,2}$ ]] && (( iteration >= 50 && iteration < 483 && iteration % 50 == 0 )) \
                || fail "Resume iteration must be one of 50, 100, ..., 450, or latest."
            checkpoint="$train_dir/checkpoints/global_step_$iteration"
            inspect_checkpoint "$checkpoint" "$iteration"
        fi
        for existing in "$train_dir"/{checkpoints,latest}/global_step_*; do
            [[ -f "$existing/.metadata" ]] || continue
            step=${existing##*/global_step_}
            step=${step%_final}
            if [[ "$step" =~ ^[0-9]+$ ]] && (( step > iteration )); then
                fail "A newer checkpoint exists: $existing. Resume from the latest complete checkpoint."
            fi
        done
        stopping=("--training.resume_from_checkpoint=$checkpoint")
    fi
    mkdir -p -- "$train_dir/logs"
    log=$(mktemp "$train_dir/logs/$action.XXXXXX")
    cd -- "$TRAIN_REPO"
    export PYTHONPATH="${PYTHONPATH:-}"
    source examples/fsdp2/env_config.sh
    python -m torch.distributed.run --standalone --nproc_per_node=8 \
        train_dopd_fsdp2.py "$train_config" \
        "--model.model_name_or_path=$MODELS/a2d-init" \
        "--dopd.teacher_model_name_or_path=$QWEN3_MODEL" \
        "--dopd.train_data_path=$OPDLM_TRAIN_DATA" \
        "--training.output_dir=$train_dir" \
        "${stopping[@]}" 2>&1 | tee "$log"
    if [[ "$action" == train ]]; then
        inspect_checkpoint "$ckpt50" 50 --allow-model-only
    fi
}

run_evaluation() {
    local mode=$1 name=$2 log
    mkdir -p -- "$RUN_ROOT/eval-logs"
    log=$(mktemp "$RUN_ROOT/eval-logs/$name.XXXXXX")
    python -m torch.distributed.run --standalone --nproc_per_node="$EVAL_NPUS" \
        "$eval_entry" --model "$model" --tokenizer "$QWEN3_MODEL" --mode "$mode" --device npu \
        --block-alignment "$alignment" --output-dir "$output_root/$name" \
        "${extra[@]}" 2>&1 | tee "$log"
}

case "$COMMAND" in
    prepare)
        [[ $# -eq 0 ]] || fail "prepare takes no arguments."
        python "$AB_DIR/assets.py" prepare "$QWEN3_MODEL" "$MODELS"
        ;;
    train|resume)
        [[ $# -ge 1 && $# -le 2 ]] || fail "Provide a group. Only resume accepts a checkpoint iteration."
        [[ "$COMMAND" == resume || $# -eq 1 ]] || fail "train takes a group only."
        train_group "$1"
        run_training "$COMMAND" "${2:-50}"
        ;;
    export)
        [[ $# -ge 1 && $# -le 2 ]] || fail "export takes a training group and optional iteration or latest."
        train_group "$1"
        iteration=${2:-50}
        if [[ "$iteration" == latest ]]; then
            checkpoint="$train_dir/latest"
            expected_iteration=
        else
            [[ "$iteration" =~ ^[1-9][0-9]*$ ]] || fail "Iteration must be a positive integer or latest."
            checkpoint="$train_dir/checkpoints/global_step_$iteration"
            if [[ ! -f "$checkpoint/.metadata" ]]; then
                checkpoint="$train_dir/latest"
            fi
            expected_iteration=$iteration
        fi
        info=$(inspect_checkpoint "$checkpoint" "$expected_iteration" --allow-model-only)
        readarray -t source < <(python -c '
import json
import sys

info = json.load(sys.stdin)
sys.stdout.reconfigure(newline="\n")
print(info["global_step"])
print(info["checkpoint"])
' <<< "$info")
        [[ ${#source[@]} -eq 2 ]] || fail "Cannot read checkpoint identity."
        export_root="$RUN_ROOT/exports"
        name=$(export_name "$group" "${source[0]}")
        destination="$export_root/$name"
        [[ -r "$EVAL_REPO/scripts/prepare_dopd_hf_checkpoint.py" ]] || fail "Evaluation checkout not found: $EVAL_REPO"
        [[ -r "$MODELS/a2d-init-hf/config.json" ]] || fail "Run prepare first."
        [[ ! -e "$destination" ]] || fail "Export already exists: $destination"
        mkdir -p -- "$export_root"
        stage=$(mktemp -d "$export_root/.$name.XXXXXX")
        printf '%s\n' "$info" > "$stage/source_dcp.json"
        cd -- "$TRAIN_REPO"
        checkpoint_assets export-weights "${source[1]}" "$stage"
        python "$EVAL_REPO/scripts/prepare_dopd_hf_checkpoint.py" \
            --source-model-dir "$MODELS/a2d-init-hf" --output-dir "$stage" --mask-token-id 151669
        mv -T -- "$stage" "$destination"
        printf 'Exported %s\n' "$destination"
        ;;
    eval|eval-group)
        [[ $# -ge 1 ]] || fail "Provide an evaluation group."
        group=$1
        shift
        mode=diffusion
        alignment=response
        if [[ "$COMMAND" == eval-group ]]; then
            train_group "$group"
            alignment=$eval_alignment
        else
            case "$group" in
                original-ar) model=$QWEN3_MODEL; mode=ar ;;
                init-ar) model="$MODELS/a2d-init-hf"; mode=ar ;;
                init-diffusion) model="$MODELS/a2d-init-hf" ;;
                baseline50) model="$RUN_ROOT/exports/baseline50" ;;
                combined50) model="$RUN_ROOT/exports/combined50"; alignment=prompt ;;
                *) fail "Unknown evaluation group: $group" ;;
            esac
        fi
        override=
        limit=
        iteration=50
        dataset=fixed200
        while [[ $# -gt 0 ]]; do
            [[ $# -ge 2 ]] || fail "Missing value for $1."
            case "$1" in
                --limit)
                    [[ "$2" =~ ^[1-9][0-9]{0,3}$ ]] || fail "Limit must be a positive integer."
                    limit=$2 ;;
                --iteration)
                    [[ "$COMMAND" == eval-group && "$2" =~ ^[1-9][0-9]*$ ]] \
                        || fail "Only eval-group accepts a positive checkpoint iteration."
                    iteration=$2 ;;
                --dataset)
                    [[ "$COMMAND" == eval-group && ( "$2" == fixed200 || "$2" == full ) ]] \
                        || fail "Only eval-group accepts fixed200 or full."
                    dataset=$2 ;;
                --block-alignment)
                    [[ "$mode" == diffusion && ( "$2" == response || "$2" == prompt ) ]] \
                        || fail "Block-alignment overrides apply only to diffusion and must be response or prompt."
                    override=$2 ;;
                *) fail "Unknown evaluation option: $1" ;;
            esac
            shift 2
        done
        if [[ "$COMMAND" == eval-group ]]; then
            group=$(export_name "$group" "$iteration")
            model="$RUN_ROOT/exports/$group"
        fi
        output_root="$RUN_ROOT/eval"
        extra=()
        if [[ -n "$override" ]]; then
            output_root="$RUN_ROOT/eval-cross"
            alignment=$override
        elif [[ "$COMMAND" == eval-group ]]; then
            output_root="$RUN_ROOT/eval-groups"
        fi
        max_items=200
        if [[ "$dataset" == full ]]; then
            output_root="$output_root-full"
            max_items=1319
        fi
        if [[ -n "$limit" ]]; then
            (( limit <= max_items )) || fail "Limit must be between 1 and $max_items."
            output_root="$output_root-smoke-$limit"
            extra+=(--limit "$limit")
        fi
        [[ "$EVAL_NPUS" =~ ^[1-9][0-9]*$ ]] || fail "EVAL_NPUS must be a positive integer."
        eval_entry=scripts/dopd_eval.py
        if [[ -r "$EVAL_REPO/$eval_entry" ]]; then
            extra+=(--dataset "$dataset")
        else
            eval_entry=scripts/dopd50_eval.py
            [[ "$dataset" == fixed200 && -r "$EVAL_REPO/$eval_entry" ]] \
                || fail "The requested evaluation needs the current evaluation checkout: $EVAL_REPO"
        fi
        [[ -r "$model/config.json" ]] || fail "Prepared model/export not found: $model"
        cd -- "$EVAL_REPO"
        export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
        export TOKENIZERS_PARALLELISM=false
        if [[ "$COMMAND" == eval-group ]]; then
            if [[ -z "$override" ]]; then
                run_evaluation ar "$group-ar"
            fi
            run_evaluation diffusion "$group-$alignment"
        else
            run_evaluation "$mode" "${group}${override:+-$override}"
        fi
        ;;
    compare)
        [[ $# -eq 0 ]] || fail "compare takes no arguments."
        python "$AB_DIR/compare.py" "$RUN_ROOT/eval" "$RUN_ROOT/comparison.json"
        ;;
    *) fail "Unknown command: $COMMAND. See --help." ;;
esac
