#!/usr/bin/env bash
set -euo pipefail
usage="Usage: bash scripts/download.sh --dataset interact|omomo|behave [--dry-run]
       bash scripts/download.sh --target distilbert|llada|duration [--dry-run]"
selector=--target
mode=trace
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

(( $# == 0 )) || fail "Unexpected download arguments."
case "$mode" in
    trace)
        run hf download guand1/TRACE --include "outputs/*/$dataset/*" --local-dir . ;;
    distilbert)
        run hf download distilbert/distilbert-base-uncased \
            config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors \
            --local-dir models/distilbert-base-uncased ;;
    llada)
        run hf download GSAI-ML/LLaDA-8B-Instruct --local-dir models/LLaDA-8B-Instruct ;;
    duration)
        run hf download guand1/TRACE --include "assets/duration_estimator/interact/*" --local-dir . ;;
    *) fail "Unknown download target: $mode" ;;
esac
