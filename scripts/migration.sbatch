#!/usr/bin/env bash
#SBATCH --job-name=netsplit-migration
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
# Usage (from the source directory):
#   sbatch scripts/migration.sbatch 1.5B   # profile (if missing) + sweep + report
#   sbatch scripts/migration.sbatch 0.5B --factors 2 --trials 2
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
size=${1:?Model size: 1.5B or 0.5B}
shift
scratch=${NETSPLIT_SCRATCH:-/insomnia001/depts/edu/users/$USER}
py="$scratch/step2-venv/bin/python"
model="$scratch/models/Qwen2.5-$size-Instruct"
out="$scratch/step2/qwen-$size"
mkdir -p "$out"
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$out/gpus-$SLURM_JOB_ID.txt"
nvidia-smi topo -m >> "$out/gpus-$SLURM_JOB_ID.txt"
git rev-parse HEAD > "$out/source-$SLURM_JOB_ID.txt" 2>/dev/null || true
if [[ ! -f $out/profile.json ]]; then
    "$py" -m netsplit.migration profile --model "$model" --output "$out" "$@"
fi
"$py" -m netsplit.migration sweep --model "$model" --output "$out" "$@"
"$py" -m netsplit.migration report --output "$out"
echo NETSPLIT_STEP2_DONE
