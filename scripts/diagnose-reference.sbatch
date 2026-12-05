#!/usr/bin/env bash
#SBATCH --job-name=ns-reference-check
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
campaign=${1:?Absolute campaign directory}
device=${2:-cuda}
case "$device" in cuda|cpu) ;; *) echo "Invalid diagnostic device" >&2; exit 2;; esac
shift
if (( $# )); then shift; fi
root=${SLURM_SUBMIT_DIR:?}
runtime="$campaign/runtime"
model=$(realpath "$(cat "$campaign/manifests/model-path.txt")")
model_root=$(dirname "$(dirname "$model")")
test "$(basename "$(dirname "$model")")" = snapshots
out="$campaign/runs/reference-diagnostic-$SLURM_JOB_ID"
mkdir -p "$out"
module load apptainer/1.4.5
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
export APPTAINERENV_SLURM_JOB_ID=$SLURM_JOB_ID
gpu_flags=()
if [[ "$device" == cuda ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?}
    gpu_flags=(--nv)
fi
export APPTAINERENV_PYTHONPATH=/netsplit/src
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_OMP_NUM_THREADS=4
export APPTAINERENV_MKL_NUM_THREADS=4
exec apptainer exec --cleanenv "${gpu_flags[@]}" \
    --bind "$root:/netsplit:ro,$runtime:/runtime,$model_root:/checkpoint:ro,$out:/output" \
    --pwd /netsplit "$HOME/vllm-runtime/containers/vllm.sif" \
    /runtime/venv/bin/python scripts/diagnose-reference.py \
    --model "/checkpoint/snapshots/$(basename "$model")" --output /output/diagnostic --device "$device" "$@"
