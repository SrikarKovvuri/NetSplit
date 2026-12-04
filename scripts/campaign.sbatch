#!/usr/bin/env bash
#SBATCH --job-name=netsplit-campaign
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
: "${SLURM_JOB_ID:?Submit with sbatch}"
campaign=${1:?Absolute campaign directory}
mode=${2:-sweep}
shift
if (( $# )); then shift; fi
export NETSPLIT_RUNTIME="$campaign/runtime"
export NETSPLIT_RESULTS="$campaign/runs"
export NETSPLIT_MODEL
NETSPLIT_MODEL=$(cat "$campaign/manifests/model-path.txt")
cd "${SLURM_SUBMIT_DIR:?}"
bash scripts/step1.sbatch "$mode" "$@"
