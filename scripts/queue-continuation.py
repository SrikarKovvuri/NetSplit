#!/usr/bin/env python3
"""Queue one strict continuation after a successful, progressing partial sweep."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def progress(root):
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.exists():
        return None, 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    accepted = manifest["accepted_runs"]
    if len(accepted) != len(set(accepted)):
        raise ValueError("Duplicate accepted paths")
    keys = set()
    for name in accepted:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Unsafe accepted path")
        result = json.loads((Path(root) / name / "result.json").read_text(encoding="utf-8"))
        if not result["actual_two_gpu_run"] or not result["coverage"]["complete"]:
            raise ValueError("Incomplete accepted run")
        cfg = result["config"]
        key = tuple(cfg[k] for k in ("purpose", "batch", "prompt_tokens", "split", "condition", "trial"))
        if key in keys:
            raise ValueError("Duplicate accepted configuration")
        keys.add(key)
    complete = 0
    for batch in (1, 2, 4, 8):
        for prompt in (128, 512):
            expected = {(purpose, batch, prompt, split, condition, trial)
                for purpose in ("healthy_baseline", "timed_sweep")
                for split in (12, 14, 16) for trial in range(3)
                for condition in (("healthy",) if purpose == "healthy_baseline"
                                  else ("healthy", "brief", "sustained"))}
            complete += expected <= keys
    return manifest, complete


def queue(root, assets, launcher, selector, job, node, before):
    root = Path(root).resolve()
    manifest, completed = progress(root)
    if manifest is None:
        raise ValueError("Successful sweep did not create a manifest")
    if manifest["status"] == "sweep_complete":
        if completed != 8 or len(manifest["accepted_runs"]) != 297:
            raise ValueError("Complete manifest lacks the full grid")
        print("Full grid recorded; no continuation queued. Independent audit remains required.")
        return None
    if manifest["status"] != "sweep_partial" or completed <= before:
        raise ValueError("Continuation requires successful progress by at least one whole cell")
    if not job.isdigit() or not node or any(c in node for c in ",[] "):
        raise ValueError("One numeric job and one node are required")
    helper = str(Path(__file__).resolve())
    exports = {"NETSPLIT_SELECTOR": str(Path(selector).resolve()),
        "NETSPLIT_CHAIN_HELPER": helper,
        "NETSPLIT_CHAIN_LAUNCHER": str(Path(launcher).resolve()),
        "NETSPLIT_STRICT_RESUME": str(root)}
    if any("," in value for value in exports.values()):
        raise ValueError("Slurm export values cannot contain commas")
    record = root / f"continuation-after-{job}.json"
    command = ["sbatch", "--parsable", f"--dependency=afterok:{job}",
        f"--nodelist={node}", f"--output={assets}/logs/gpu-%j.out",
        f"--error={assets}/logs/gpu-%j.err",
        "--export=ALL," + ",".join(f"{k}={v}" for k, v in exports.items()),
        exports["NETSPLIT_CHAIN_LAUNCHER"], str(assets), str(root)]
    # Preserve the queue actually used by the successful parent allocation.
    # A multi-partition default may otherwise silently select a lower-priority QoS.
    for env, option in (("SLURM_JOB_PARTITION", "--partition"), ("SLURM_JOB_QOS", "--qos")):
        if os.environ.get(env):
            command.insert(2, f"{option}={os.environ[env]}")
    # An exclusive record prevents duplicate submission even after an ambiguous
    # scheduler response. Such a record requires manual inspection, never retry.
    fd = os.open(record, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    data = {"state": "submitting", "completed_cells": completed, "command": command}
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    try:
        response = subprocess.run(command, check=True, text=True, capture_output=True)
        successor = response.stdout.strip().split(";", 1)[0]
        if not successor.isdigit():
            raise ValueError("Unrecognized scheduler response; inspect before retrying")
        data.update(state="submitted", job_id=successor)
    except Exception as exc:
        data.update(state="submission_uncertain", error=str(exc))
        record.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        raise
    record.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Queued strict continuation {successor} after {job}; completed cells={completed}/8")
    return successor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count-only", type=Path)
    for key in ("root", "assets", "launcher", "selector", "job", "node"):
        parser.add_argument("--" + key)
    parser.add_argument("--before", type=int)
    args = parser.parse_args()
    if args.count_only:
        print(progress(args.count_only)[1])
        return
    if any(getattr(args, key) is None for key in ("root", "assets", "launcher", "selector", "job", "node", "before")):
        parser.error("All submission arguments are required")
    queue(args.root, args.assets, args.launcher, args.selector, args.job, args.node, args.before)


if __name__ == "__main__":
    main()
