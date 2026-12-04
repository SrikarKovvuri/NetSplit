#!/usr/bin/env bash
#SBATCH --job-name=netsplit-prepare
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
campaign=${1:?Absolute campaign directory}
root=${SLURM_SUBMIT_DIR:?}
export NETSPLIT_RUNTIME="$campaign/runtime"
export NETSPLIT_RESULTS="$campaign/runs"
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
image=${NETSPLIT_SIF:-"$HOME/vllm-runtime/containers/vllm.sif"}
mkdir -p "$NETSPLIT_RUNTIME" "$NETSPLIT_RESULTS" "$campaign/manifests"
cd "$root"
bash scripts/setup-runtime.sh
module load apptainer/1.4.5
apptainer exec --cleanenv --bind "$root:/netsplit:ro,$NETSPLIT_RUNTIME:/runtime" \
    --env HF_HOME=/runtime/cache/huggingface "$image" \
    /runtime/venv/bin/python /netsplit/scripts/stage-model.py
snapshot=$(apptainer exec --cleanenv --bind "$NETSPLIT_RUNTIME:/runtime" "$image" \
    /runtime/venv/bin/python -c 'import json; print(json.load(open("/runtime/checkpoint.json"))["container_snapshot"])')
case "$snapshot" in /runtime/*) ;; *) echo 'Unexpected checkpoint path' >&2; exit 2;; esac
export NETSPLIT_MODEL="$NETSPLIT_RUNTIME/${snapshot#/runtime/}"
printf '%s\n' "$NETSPLIT_MODEL" > "$campaign/manifests/model-path.txt"
cp "$NETSPLIT_RUNTIME/checkpoint.json" "$campaign/manifests/checkpoint.json"
bash scripts/step1.sbatch smoke
printf 'NETSPLIT_SMOKE_COMPLETE\n'
