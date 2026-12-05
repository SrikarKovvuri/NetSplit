#!/usr/bin/env bash
#SBATCH --job-name=netsplit-step1
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit using sbatch}"
mode=${1:-smoke}
case "$mode" in smoke|paired|sweep|run|correctness) ;; *) echo "Unknown mode: $mode" >&2; exit 2;; esac
shift || true
root=${SLURM_SUBMIT_DIR:?}
image=${NETSPLIT_SIF:-"$HOME/vllm-runtime/containers/vllm.sif"}
runtime=${NETSPLIT_RUNTIME:-"$HOME/netsplit-runtime"}
: "${NETSPLIT_MODEL:?Set the absolute existing Qwen2.5-1.5B-Instruct directory}"
model=$(realpath "$NETSPLIT_MODEL")
# Include blobs when binding an HF snapshot with relative symlinks.
model_root=$model
model_inside=/checkpoint
if [[ $(basename "$(dirname "$model")") == snapshots ]]; then
    model_root=$(dirname "$(dirname "$model")")
    model_inside="/checkpoint/snapshots/$(basename "$model")"
fi
out=${NETSPLIT_RESULTS:-"$root/results"}/job-$SLURM_JOB_ID
mkdir -p "$out"
test -f "$model/config.json"
test -r "$image"
test -f "$runtime/venv/pyvenv.cfg"  # Interpreter symlinks resolve inside the SIF.
module load apptainer/1.4.5
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
scontrol show job "$SLURM_JOB_ID" > "$out/allocation.txt"
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi -q > "$out/nvidia-smi.txt"
apptainer inspect --json "$image" > "$out/container.json"
sha256sum "$image" > "$out/container.sha256"
find "$root/src" "$root/scripts" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.sbatch' \) -print0 |
    sort -z | xargs -0 sha256sum > "$out/source.sha256"
while IFS='=' read -r key value; do export "APPTAINERENV_${key}=$value"; done < <(env | grep '^SLURM_')
export APPTAINERENV_CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Slurm must set CUDA_VISIBLE_DEVICES}
export APPTAINERENV_PYTHONPATH=/netsplit/src
export APPTAINERENV_HF_HOME=/runtime/cache/huggingface
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_OMP_NUM_THREADS=4
export APPTAINERENV_MKL_NUM_THREADS=4
campaign_output=/output/campaign
extra_binds=()
lock_command=()
if [[ -n "${NETSPLIT_RESUME_ROOT:-}" ]]; then
    test -f "$NETSPLIT_RESUME_ROOT/manifest.json"
    extra_binds=(--bind "$NETSPLIT_RESUME_ROOT:/resume")
    campaign_output=/resume
    # flock holds the lock outside the container and releases it on job exit.
    lock_command=(flock -n "$NETSPLIT_RESUME_ROOT/.resume.lock")
fi
exec "${lock_command[@]}" apptainer exec --cleanenv --nv "${extra_binds[@]}" \
    --bind "$root:/netsplit:ro,$runtime:/runtime,$model_root:/checkpoint:ro,$out:/output" \
    --pwd /netsplit "$image" /runtime/venv/bin/python -m netsplit.cli "$mode" \
    --model "$model_inside" --output "$campaign_output" "$@"
