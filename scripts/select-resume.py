#!/usr/bin/env python3
"""Choose a compatible saved campaign before the container performs full checks."""
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess


def pair_link(text):
    rows = re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines()
    for line in rows:
        row = line.split()
        if len(row) >= 3 and row[:2] == ["GPU0", "X"]:
            return row[2]
    raise ValueError("Allocated GPU-pair topology is missing")


def select_resume(candidates, hostname, gpu_names, link):
    if len(gpu_names) != 2 or len(set(gpu_names)) != 1:
        raise ValueError("Exactly two matching allocated GPUs are required")
    eligible = []
    for candidate in candidates:
        root = Path(candidate).resolve()
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        accepted = manifest.get("accepted_runs", [])
        if not accepted or manifest.get("gpu_names") != gpu_names:
            continue
        if any(Path(name).name != name or name in (".", "..") for name in accepted):
            raise ValueError("Campaign has an unsafe accepted-run path")
        if manifest.get("model_dtype") not in ("float32", "torch.float32") or manifest.get("matrix_dtype") != "float32":
            continue
        if not manifest.get("calibration", {}).get("passed"):
            continue
        correctness = json.loads((root / "correctness.json").read_text(encoding="utf-8"))
        preview = json.loads((root / "trace-check-preview-b4-p128.json").read_text(encoding="utf-8"))
        if not (correctness.get("passed") and correctness.get("actual_two_gpu_run") and preview.get("passed")):
            continue
        metadata = json.loads((root / accepted[0] / "metadata.json").read_text(encoding="utf-8"))
        if metadata["hostname"] != hostname or pair_link(metadata["gpu_topology"]["stdout"]) != link:
            continue
        eligible.append((len(accepted), str(root)))
    return max(eligible)[1] if eligible else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", nargs="*", type=Path)
    args = parser.parse_args()
    names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    topology = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    chosen = select_resume(args.candidates, socket.gethostname(), [n.strip() for n in names], pair_link(topology))
    if chosen:
        print(chosen)


if __name__ == "__main__":
    main()
