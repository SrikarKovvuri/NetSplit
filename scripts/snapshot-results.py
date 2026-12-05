#!/usr/bin/env python3
"""Snapshot finished benchmark evidence while a continuation is writing.

Archives are private evidence: keep them outside Git. The captured manifest is
fixed before files are collected. Accepted runs must have a complete result and
trace; unfinished runs enter only if already recorded as abandoned attempts.
"""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tarfile


def snapshot(campaign, destination, logs=None):
    campaign, destination = Path(campaign).resolve(), Path(destination).resolve()
    if destination == campaign or campaign in destination.parents:
        raise ValueError("Write the archive outside the live campaign directory")
    manifest_bytes = (campaign / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    accepted = set(manifest["accepted_runs"])
    abandoned = {name for item in manifest.get("failed_attempts", []) for name in item.get("runs", [])}
    for name in accepted | abandoned:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Run paths must be immediate campaign children")
    for name in accepted:
        folder = campaign / name
        json.loads((folder / "result.json").read_bytes())
        if not (folder / "trace.jsonl").is_file():
            raise ValueError("Accepted run has no trace: " + name)
    # step1.sbatch stores campaign under RUNS/job-ID/campaign and allocation
    # evidence beside it; resume allocations keep their own job-ID directory.
    runs_root, original_job = campaign.parent.parent, campaign.parent.name
    jobs = {str(s.get("allocation", {}).get("SLURM_JOB_ID", "")) for s in manifest.get("sessions", [])}
    jobs = {job for job in jobs if job.isdigit()}
    if original_job.startswith("job-") and original_job[4:].isdigit():
        jobs.add(original_job[4:])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    missing_allocations = []
    with tarfile.open(temporary, "w:gz") as archive:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o600
            archive.addfile(info, io.BytesIO(data))
        prefix = original_job + "/campaign/"
        add(prefix + "manifest.json", manifest_bytes)
        for entry in sorted(campaign.iterdir()):
            if entry.is_symlink():
                raise ValueError("Unexpected symlink in measurement evidence")
            if entry.name == "manifest.json" or entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix in (".json", ".png", ".md"):
                data = entry.read_bytes()
                if entry.suffix == ".json":
                    try:
                        json.loads(data)
                    except json.JSONDecodeError:
                        continue  # A current session may be writing its report.
                add(prefix + entry.name, data)
            elif entry.is_dir():
                finished = (entry / "result.json").is_file()
                if finished:
                    try:
                        json.loads((entry / "result.json").read_bytes())
                    except json.JSONDecodeError:
                        finished = False
                if not finished and entry.name not in abandoned:
                    continue
                for file in sorted(entry.iterdir()):
                    if file.is_symlink():
                        raise ValueError("Unexpected symlink in a run directory")
                    if file.is_file():
                        add(prefix + entry.name + "/" + file.name, file.read_bytes())
        for job in sorted(jobs):
            outer = runs_root / ("job-" + job)
            if outer.is_dir():
                for name in ("allocation.txt", "topology.txt", "nvidia-smi.txt",
                             "container.json", "container.sha256", "source.sha256"):
                    file = outer / name
                    if file.is_file() and not file.is_symlink():
                        add(outer.name + "/" + file.name, file.read_bytes())
            else:
                missing_allocations.append(job)
            if logs:
                for suffix in ("out", "err"):
                    file = Path(logs) / f"gpu-{job}.{suffix}"
                    if file.is_file() and not file.is_symlink():
                        add("logs/" + file.name, file.read_bytes())
        add("snapshot.json", json.dumps({"captured_utc": datetime.now(timezone.utc).isoformat(),
            "accepted_runs": len(accepted), "allocation_jobs": sorted(jobs),
            "missing_allocation_directories": missing_allocations,
            "note": "Captured manifest and finished/abandoned run folders; live log files are prefixes."},
            indent=2).encode())
    temporary.replace(destination)
    return {"accepted_runs": len(accepted), "bytes": destination.stat().st_size,
            "missing_allocation_directories": missing_allocations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.campaign, args.destination, args.logs)))
