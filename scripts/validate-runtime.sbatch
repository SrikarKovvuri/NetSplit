#!/usr/bin/env bash
#SBATCH --job-name=netsplit-cpu-check
#SBATCH --account=edu
#SBATCH --partition=burst
#SBATCH --qos=burst
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
campaign=${1:?Absolute campaign directory}
root=${SLURM_SUBMIT_DIR:?}
runtime="$campaign/runtime"
image=${NETSPLIT_SIF:-"$HOME/vllm-runtime/containers/vllm.sif"}
module load apptainer/1.4.5
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
apptainer exec --cleanenv --bind "$root:/netsplit:ro,$runtime:/runtime,$campaign/manifests:/evidence" \
    --pwd /netsplit \
    --env PYTHONPATH=/netsplit/src,PYTHONDONTWRITEBYTECODE=1,PYTEST_DISABLE_PLUGIN_AUTOLOAD=1,MPLCONFIGDIR=/runtime/cache/matplotlib \
    "$image" /runtime/venv/bin/python -m pytest -q \
    --basetemp="/runtime/pytest-$SLURM_JOB_ID" -p no:cacheprovider \
    --junitxml="/evidence/runtime-cpu-tests-$SLURM_JOB_ID.xml"
printf 'NETSPLIT_RUNTIME_TESTS_PASSED\n'
