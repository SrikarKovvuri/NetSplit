#!/usr/bin/env bash
# One-time Step 2 setup on Insomnia: venv + both Qwen checkpoints on scratch.
# Run on the LOGIN node (compute nodes have no internet):  bash scripts/migration-setup.sh
# Large files are fetched as byte ranges (scripts/fetch-chunked.sh) because the
# login node drops single transfers after ~390 MB.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
scratch=${NETSPLIT_SCRATCH:-/insomnia001/depts/edu/users/$USER}
venv="$scratch/step2-venv"
models="$scratch/models"
wheels="$scratch/wheels"
mkdir -p "$scratch" "$models" "$wheels"
py=""
for candidate in python3.12 python3.11 python3.10; do
    if command -v "$candidate" >/dev/null; then py=$candidate; break; fi
done
[[ -n $py ]] || { module load anaconda/2023.09; py=python3; }
echo "Using $($py --version) at $(command -v "$py")"
[[ -x $venv/bin/python ]] || "$py" -m venv "$venv"
"$venv/bin/python" -m pip install -q --upgrade pip
pkgs=("torch==2.5.1" "transformers==4.46.3" "matplotlib>=3.7" "numpy<2.3" "pytest>=8" huggingface_hub safetensors)
# Resolve without downloading wheels (PyPI serves metadata separately), then fetch in ranges.
"$venv/bin/python" -m pip install -q --dry-run --ignore-installed --report "$wheels/report.json" "${pkgs[@]}"
"$venv/bin/python" - "$wheels/report.json" > "$wheels/urls.txt" <<'EOF'
import json, sys
for item in json.load(open(sys.argv[1]))["install"]:
    print(item["download_info"]["url"])
EOF
while read -r url; do
    bash "$here/fetch-chunked.sh" "$url" "$wheels/$(basename "${url%%#*}")"
done < "$wheels/urls.txt"
"$venv/bin/python" -m pip install -q --no-index --find-links "$wheels" "${pkgs[@]}"
"$venv/bin/python" -c 'import torch, transformers; print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)'
for repo in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct; do
    dest="$models/$(basename "$repo")"
    mkdir -p "$dest"
    "$venv/bin/python" - "$repo" > "$dest/.files" <<'EOF'
import sys
from huggingface_hub import HfApi
info = HfApi().model_info(sys.argv[1])
keep = [s.rfilename for s in info.siblings
        if s.rfilename.endswith((".json", ".safetensors")) or s.rfilename in ("merges.txt", "vocab.json")]
for name in keep:
    print(info.sha, name)
EOF
    while read -r rev name; do
        bash "$here/fetch-chunked.sh" "https://huggingface.co/$repo/resolve/$rev/$name" "$dest/$name"
        echo "$rev" > "$dest/REVISION"
    done < "$dest/.files"
done
du -sh "$venv" "$models" "$wheels"
echo NETSPLIT_STEP2_READY
