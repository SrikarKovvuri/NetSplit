#!/usr/bin/env bash
#SBATCH --job-name=netsplit-flex
#SBATCH --account=edu
#SBATCH --partition=short,burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --time-min=01:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_JOB_END_TIME:?Slurm allocation end time is required}"
campaign=${1:?Absolute campaign asset directory}
shift
# Slurm --chdir changes the execution directory, not SLURM_SUBMIT_DIR.
# Downstream frozen launch scripts use SLURM_SUBMIT_DIR as their source root.
source_root=${NETSPLIT_SOURCE_ROOT:-$(pwd -P)}
cd "$source_root"
if [[ ! -f scripts/campaign.sbatch || ! -d src/netsplit ]]; then
    echo 'Launch from the source tree, use sbatch --chdir, or set NETSPLIT_SOURCE_ROOT.' >&2
    exit 2
fi
export SLURM_SUBMIT_DIR=$(pwd -P)
selector=${NETSPLIT_SELECTOR:-"$SLURM_SUBMIT_DIR/scripts/select-resume.py"}
selected=$(python3 "$selector" "$@")
if [[ -n "${NETSPLIT_STRICT_RESUME:-}" && "$selected" != "$NETSPLIT_STRICT_RESUME" ]]; then
    echo 'Continuation hardware does not match its saved campaign; stopping.' >&2
    exit 1
fi
unset NETSPLIT_RESUME_ROOT
extra=()
if [[ -n "$selected" ]]; then
    export NETSPLIT_RESUME_ROOT="$selected"
    extra+=(--resume)
    printf 'Resume root: %s\n' "$selected"
    allowance=180
    printf 'Selected compatible campaign; full runtime/source/checkpoint checks remain mandatory.\n'
else
    # This is a new hardware baseline. The starting dimension is only a
    # calibration candidate; measured refinement and all preview gates apply.
    extra+=(--matrix-sizes 1664)
    printf 'Fresh output: %s/runs/job-%s/campaign\n' "$campaign" "$SLURM_JOB_ID"
    allowance=1200
    printf 'Starting an independent campaign; all prerequisites will run.\n'
fi
output_root=${selected:-"$campaign/runs/job-$SLURM_JOB_ID/campaign"}
if [[ -n "${NETSPLIT_CHAIN_HELPER:-}" ]]; then
    : "${NETSPLIT_CHAIN_LAUNCHER:?Set the immutable uploaded launcher path}"
    before=$(python3 "$NETSPLIT_CHAIN_HELPER" --count-only "$output_root")
fi
remaining=$((SLURM_JOB_END_TIME - $(date +%s) - allowance))
cells=$((remaining / 3000))
if (( cells < 1 )); then cells=1; fi
printf 'Remaining seconds after setup allowance: %s; cell limit: %s\n' "$remaining" "$cells"
bash scripts/campaign.sbatch "$campaign" sweep --gpu-model any \
    --dtype float32 --matrix-dtype float32 --max-cells "$cells" "${extra[@]}"
# set -e prevents submission after any failed benchmark or validation gate.
if [[ -n "${NETSPLIT_CHAIN_HELPER:-}" ]]; then
    python3 "$NETSPLIT_CHAIN_HELPER" --root "$output_root" --assets "$campaign" \
        --launcher "$NETSPLIT_CHAIN_LAUNCHER" --selector "$selector" \
        --job "$SLURM_JOB_ID" --node "$SLURM_JOB_NODELIST" --before "$before"
fi
