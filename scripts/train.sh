#!/usr/bin/env bash
set -euo pipefail
usage="Usage: bash scripts/train.sh --dataset interact|omomo|behave [--stage all|vae|flow|joint|caption] [--dry-run] [-- EXTRA_ARGS]"
selector=--stage
mode=all
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

vae="$run_dir/latent_vae"
train_stage() {
    local stage=$1
    shift
    case "$stage" in
        vae)
            run python -m train.train_latent_vae --config configs/latent_vae.json \
                --dataset "$dataset" --output-dir "$vae" "$@" ;;
        flow)
            run python -m train.train_coupling_flow --config configs/coupling_flow.json \
                --dataset "$dataset" --output-dir "$flow" --vae-checkpoint "$vae/best.pt" "$@" ;;
        joint)
            run python -m train.train_any_stream_flow --config configs/any_stream_flow.json \
                --dataset "$dataset" --output-dir "$joint" --vae-checkpoint "$vae/best.pt" \
                --initialize-checkpoint "$flow/best_fid.pt" --latent-statistics "$flow/latent_statistics.pt" "$@" ;;
        caption)
            run python -m train.train_unified_hoi --config configs/unified_hoi.json \
                --dataset "$dataset" --output-dir "$caption" --vae-checkpoint "$vae/best.pt" \
                --flow-checkpoint "$flow/best_fid.pt" --flow-config "$flow/config.json" \
                --latent-statistics "$flow/latent_statistics.pt" "$@" ;;
        *) fail "Unknown training stage: $stage" ;;
    esac
}

if [[ $mode == all ]]; then
    (( $# == 0 )) || fail "Select one stage before passing extra arguments."
    for stage in vae flow joint caption; do
        train_stage "$stage"
    done
else
    train_stage "$mode" "$@"
fi
