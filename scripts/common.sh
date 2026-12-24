# Shared argument parsing and dataset paths for the TRACE entry points.
# Source this file without arguments so the caller receives any flags after --.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail() {
    printf '%s\n' "$1" "$usage" >&2
    exit 2
}

dataset=
trained=false
dry_run=false
while (( $# )); do
    case "$1" in
        --dataset|-d)
            dataset=${2:-}
            case "$dataset" in
                interact|omomo|behave) shift 2 ;;
                *) fail "Choose a dataset: interact, omomo, or behave." ;;
            esac ;;
        "$selector")
            [[ -n ${2:-} ]] || fail "Missing value for $1."
            mode=$2
            shift 2 ;;
        --trained)
            [[ $selector == --task ]] || fail "Use --trained with generate.sh or eval.sh."
            trained=true
            shift ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) printf '%s\n' "$usage"; exit 0 ;;
        --) shift; break ;;
        *) fail "Unknown option: $1" ;;
    esac
done

run() {
    if "$dry_run"; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

# Text backbones and the single InterAct duration estimator are shared.
if [[ $selector == --target && $mode != trace ]] || [[ $selector == --task && $mode == duration ]]; then
    [[ -z $dataset && $trained == false ]] || fail "This option uses a shared model."
    return 0
fi

[[ -n $dataset ]] || fail "Missing --dataset."
run_dir="outputs/training/$dataset"
if "$trained" || [[ $selector == --stage ]]; then
    flow="$run_dir/coupling_flow"
    joint="$run_dir/any_stream_flow"
    caption="$run_dir/unified_hoi"
else
    flow="outputs/coupling_flow/$dataset/tsc_moce"
    joint="outputs/any_stream_flow/$dataset/mask_routed_upcycle"
    case "$dataset" in
        interact) caption="outputs/unified_hoi/interact/llada_caption_v3" ;;
        omomo)    caption="outputs/unified_hoi/omomo/llada_grounded" ;;
        behave)   caption="outputs/unified_hoi/behave/llada_caption" ;;
    esac
fi
