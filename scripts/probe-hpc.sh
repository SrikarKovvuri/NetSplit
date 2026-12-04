#!/usr/bin/env bash
# Read-only login-node inventory, no allocation or GPU computations.
set -u
hostname
command -v sbatch || true
squeue -u "$USER" || true
sinfo -o '%P %a %l %G' || true
module avail apptainer 2>&1 || true
ls -lh "$HOME/vllm-runtime/containers/vllm.sif" 2>/dev/null || true
for base in "$HOME/vllm-runtime/models" "$HOME/.cache/huggingface/hub" "/insomnia001/depts/edu/users/$USER/tokenflow"; do
    if [[ -d $base ]]; then
        find "$base" -maxdepth 6 -type f -name config.json -print 2>/dev/null
    fi
done
