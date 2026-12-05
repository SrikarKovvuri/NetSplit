#!/usr/bin/env bash
#SBATCH --job-name=netsplit-continue
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --time-min=01:00:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${SLURM_JOB_END_TIME:?Slurm must provide the granted allocation end time}"
campaign=${1:?Absolute campaign directory}
export NETSPLIT_RESUME_ROOT=${2:?Absolute validated campaign output directory}
shift 2
cd "${SLURM_SUBMIT_DIR:?}"
# A measured cell includes all 9 A trials and all 27 matched B trials.
# Budget 50 minutes per cell plus 3 minutes for per-allocation checks. This
# estimate limits how much work starts; acceptance still requires all checks.
# Interrupted groups remain unaccepted and restart as a whole on continuation.
remaining=$((SLURM_JOB_END_TIME - $(date +%s) - 180))
cells=$((remaining / 3000))
if (( cells < 1 )); then cells=1; fi
printf 'Granted remaining seconds after setup allowance: %s; cell limit: %s\n' "$remaining" "$cells"
exec bash scripts/campaign.sbatch "$campaign" sweep --resume --max-cells "$cells" "$@"
