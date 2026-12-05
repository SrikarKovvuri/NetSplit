#!/bin/bash
# Synthetic launcher regression: no GPU work or Slurm submissions.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
fixture=$(mktemp -d "${TMPDIR:-/tmp}/netsplit-launch-directory.XXXXXXXX")
mkdir -p "$fixture/source/scripts" "$fixture/source/src/netsplit" "$fixture/submission"
printf 'print("/validated")\n' > "$fixture/selector.py"
cat > "$fixture/source/scripts/campaign.sbatch" <<'STUB'
set -euo pipefail
[[ "$SLURM_SUBMIT_DIR" = "$(pwd -P)" ]]
[[ "$SLURM_SUBMIT_DIR" = "$TEST_SOURCE" ]]
printf 'benchmark stub reached\n' > "$TEST_MARKER"
STUB
export SLURM_JOB_ID=123 SLURM_JOB_END_TIME=$(($(date +%s)+3600))
export SLURM_SUBMIT_DIR="$fixture/submission" NETSPLIT_SELECTOR="$fixture/selector.py"
export TEST_SOURCE="$fixture/source" TEST_MARKER="$fixture/ran"
unset NETSPLIT_CHAIN_HELPER NETSPLIT_CHAIN_LAUNCHER NETSPLIT_STRICT_RESUME NETSPLIT_SOURCE_ROOT
# Reproduce sbatch --chdir=source issued from a different submission directory.
(cd "$fixture/source"; bash "$repo/scripts/opportunistic-resume.sbatch" /assets /validated)
test -f "$TEST_MARKER"
printf 'Different submission and execution directories: PASS\n'
rm "$TEST_MARKER"
# An explicit source root also works when the execution directory is elsewhere.
(cd "$fixture/submission"; NETSPLIT_SOURCE_ROOT="$TEST_SOURCE" bash "$repo/scripts/opportunistic-resume.sbatch" /assets /validated)
test -f "$TEST_MARKER"
printf 'Explicit source override: PASS\n'
rm "$TEST_MARKER"
# Refuse a missing source tree before selector/container work.
if (cd "$fixture/submission"; bash "$repo/scripts/opportunistic-resume.sbatch" /assets /validated); then
    echo 'Invalid source directory was accepted' >&2
    exit 1
fi
test ! -f "$TEST_MARKER"
printf 'Invalid execution directory rejected: PASS\n'
