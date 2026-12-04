#!/usr/bin/env bash
# Dependencies only: no GPU computations, no new container pull.
set -euo pipefail
: "${SLURM_JOB_ID:?Run dependency preparation inside a Slurm allocation}"
root=$(pwd -P)
image=${NETSPLIT_SIF:-"$HOME/vllm-runtime/containers/vllm.sif"}
runtime=${NETSPLIT_RUNTIME:-"$HOME/netsplit-runtime"}
test -r "$image"
mkdir -p "$runtime"
module load apptainer/1.4.5
apptainer exec --cleanenv --bind "$root:/netsplit:ro,$runtime:/runtime" "$image" bash -euc '
  python3 -m venv --system-site-packages /runtime/venv
  /runtime/venv/bin/python -m pip install "transformers==4.46.3" "matplotlib>=3.7" "pytest>=8"
  PYTHONPATH=/netsplit/src /runtime/venv/bin/python -c "
import torch, transformers
from netsplit.runner import require_version
require_version()
assert torch.version.cuda is not None, \"CUDA-enabled PyTorch required\"
print(\"torch\", torch.__version__, \"CUDA\", torch.version.cuda, \"transformers\", transformers.__version__)
"
  /runtime/venv/bin/python -m pip freeze > /runtime/requirements-resolved.txt
'
