#!/usr/bin/env bash
#SBATCH --job-name=netsplit-step2
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
# Step 2 runs in a plain virtual environment (no container):
#   NETSPLIT2_BASE/venv, NETSPLIT2_BASE/model-path.txt from the one-time setup.
# Usage: sbatch scripts/step2.sbatch profile|live [extra netsplit.step2 options]
set -euo pipefail
: "${SLURM_JOB_ID:?Submit using sbatch}"
mode=${1:?profile or live}
shift
root=${NETSPLIT_SOURCE_ROOT:-${SLURM_SUBMIT_DIR:?}}
test -f "$root/src/netsplit/step2/__main__.py"
base=${NETSPLIT2_BASE:-/insomnia001/depts/edu/users/$USER/netsplit2}
model=${NETSPLIT_MODEL:-$(cat "$base/model-path.txt")}
test -f "$model/config.json"
out=${NETSPLIT2_RESULTS:-$base/results}/$mode-$SLURM_JOB_ID
mkdir -p "$out"
scontrol show job "$SLURM_JOB_ID" > "$out/allocation.txt"
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi -q > "$out/nvidia-smi.txt"
find "$root/src" "$root/scripts" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.sbatch' \) -print0 |
    sort -z | xargs -0 sha256sum > "$out/source.sha256"
export PYTHONPATH="$root/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo "NETSPLIT2_OUTPUT=$out"
exec "$base/venv/bin/python" -m netsplit.step2 "$mode" --model "$model" --output "$out" \
    --gpu-model "RTX A6000" "$@"
