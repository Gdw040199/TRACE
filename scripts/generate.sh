#!/usr/bin/env bash
set -euo pipefail
usage="Usage: bash scripts/generate.sh --dataset interact|omomo|behave [--task text_to_hoi|completion|caption] [--trained] [--dry-run] [-- EXTRA_ARGS]
       bash scripts/generate.sh --task duration -- --text PROMPT"
selector=--task
mode=text_to_hoi
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

results="outputs/inference/$dataset"
if "$trained"; then results="$run_dir/inference"; fi

case "$mode" in
    text_to_hoi|completion)
        if [[ $mode == text_to_hoi ]]; then
            export_args=(--task text_to_hoi --export-npz-dir "$results/generated")
        else
            export_args=(--task single_missing --export-any-stream-dir "$results/completion")
        fi
        run python -m evaluation.evaluate_any_stream_flow --config "$joint/config.json" \
            --checkpoint "$joint/best_joint.pt" "${export_args[@]}" --export-count 8 --export-only "$@" ;;
    caption)
        run python -m evaluation.sample_understanding_captions --config "$caption/config.json" \
            --checkpoint "$caption/best_grounded_m2t.pt" --sample-count 8 \
            --output-json "$results/captions.json" "$@" ;;
    duration)
        (( $# )) || fail "Supply a prompt after -- --text."
        run python -m inference.predict_duration --checkpoint assets/duration_estimator/interact/best.pt "$@" ;;
    *) fail "Unknown inference task: $mode" ;;
esac
