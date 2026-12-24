#!/usr/bin/env bash
set -euo pipefail
usage="Usage: bash scripts/eval.sh --dataset interact|omomo|behave [--task generation|joint|completion|caption] [--trained] [--dry-run] [-- EXTRA_ARGS]
Completion tasks: body_hand_to_object, body_object_to_hand, hand_object_to_body"
selector=--task
mode=generation
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

case "$mode" in
    generation)
        args=(evaluation.evaluate_coupling_flow --config "$flow/config.json"
              --checkpoint "$flow/best_fid.pt" --repeats 20) ;;
    joint|completion|body_hand_to_object|body_object_to_hand|hand_object_to_body)
        task=$mode
        repeats=2
        case "$mode" in
            joint) task=text_to_hoi; repeats=20 ;;
            completion) task=single_missing ;;
        esac
        args=(evaluation.evaluate_any_stream_flow --config "$joint/config.json"
              --checkpoint "$joint/best_joint.pt" --task "$task" --repeats "$repeats") ;;
    caption)
        args=(evaluation.evaluate_unified_hoi --config "$caption/config.json"
              --checkpoint "$caption/best_grounded_m2t.pt" --mode caption) ;;
    *) fail "Unknown evaluation task: $mode" ;;
esac

results="outputs/evaluation/$dataset"
if "$trained"; then results="$run_dir/evaluation"; fi
run mkdir -p "$results"
run python -m "${args[@]}" --output-json "$results/$mode.json" "$@"
