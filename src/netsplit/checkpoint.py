"""Validate immutable experiment identity before continuing a saved sweep."""
import json
from pathlib import Path
import re

CORE_FILES = ("benchmark.py", "correctness.py", "environment.py", "runner.py", "workload.py")


def run_key(config):
    return tuple(config[k] for k in ("purpose", "batch", "prompt_tokens", "split", "condition", "trial"))


def cell_keys(batch, prompt, purpose):
    conditions = ("healthy",) if purpose == "healthy_baseline" else ("healthy", "brief", "sustained")
    return {(purpose, batch, prompt, split, condition, trial)
            for split in (14, 16, 12) for condition in conditions for trial in range(3)}


def pair_link(metadata):
    text = re.sub(r"\x1b\[[0-9;]*m", "", metadata["gpu_topology"]["stdout"])
    rows = [line.split() for line in text.splitlines()]
    header = next((r for r in rows if r and r[0] == "GPU0" and "GPU1" in r), None)
    if header is None or any(re.fullmatch(r"GPU[2-9][0-9]*", x) for x in header):
        raise ValueError("Topology must describe exactly the allocated GPU pair")
    row = next((r for r in rows if len(r) >= 3 and r[0] == "GPU0" and r[1] == "X"), None)
    if row is None:
        raise ValueError("Cannot identify GPU-pair interconnect")
    return row[2]


def validate_identity(manifest, previous, current, seed, matrix_dtype, model_dtype):
    for key, expected in (("seed", seed), ("matrix_dtype", matrix_dtype),
                          ("model_dtype", model_dtype), ("gpu_names", current["gpu_names"])):
        if manifest.get(key) != expected:
            raise ValueError(f"Resume identity mismatch: {key}")
    for key in ("hostname", "torch", "transformers", "cuda_runtime", "cudnn", "attention", "tf32_matmul", "peer_access"):
        if previous.get(key) != current.get(key):
            raise ValueError(f"Resume runtime mismatch: {key}")
    def drivers(data):
        lines = data.get("gpu_inventory", {}).get("stdout", "").splitlines()
        return sorted({line.rsplit(",", 1)[-1].strip() for line in lines[1:] if line.strip()})
    if drivers(previous) != drivers(current):
        raise ValueError("Resume GPU driver mismatch")
    if pair_link(previous) != pair_link(current):
        raise ValueError("Resume interconnect mismatch")
    for key in ("files", "weight_dtypes"):
        if previous["model"][key] != current["model"][key]:
            raise ValueError(f"Resume checkpoint mismatch: {key}")
    for name in CORE_FILES:
        key = "src/netsplit/" + name
        if not previous["source_sha256"].get(key) or previous["source_sha256"][key] != current["source_sha256"].get(key):
            raise ValueError(f"Resume benchmark code mismatch: {name}")


def load_checkpoint(root, current, seed, matrix_dtype, model_dtype):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for key, expected in (("planned_splits", [14, 16, 12]), ("planned_batches", [1, 2, 4, 8]),
                          ("planned_prompt_tokens", [128, 512]), ("trials", 3)):
        if manifest.get(key) != expected:
            raise ValueError(f"Resume experiment scope mismatch: {key}")
    calibration = manifest.get("calibration", {})
    if not calibration.get("passed"):
        raise ValueError("Resume requires a passed frozen calibration")
    correctness = json.loads((root / "correctness.json").read_text(encoding="utf-8"))
    if not correctness.get("passed") or not correctness.get("actual_two_gpu_run"):
        raise ValueError("Resume requires prior real-checkpoint two-GPU correctness")
    if not json.loads((root / "trace-check-preview-b4-p128.json").read_text(encoding="utf-8")).get("passed"):
        raise ValueError("Resume requires a passed full preview")
    accepted = manifest["accepted_runs"]
    if not accepted or len(accepted) != len(set(accepted)):
        raise ValueError("Missing or duplicate accepted run paths")
    records, names_by_key = {}, {}
    for name in accepted:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Accepted run must be an immediate campaign child")
        folder = root / name
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        previous = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        validate_identity(manifest, previous, current, seed, matrix_dtype, model_dtype)
        cfg = result["config"]
        if not result["actual_two_gpu_run"] or not result["coverage"]["complete"]:
            raise ValueError("Resume refuses an incomplete/non-GPU accepted run")
        if not (folder / "trace.jsonl").is_file():
            raise ValueError("Accepted run has no trace")
        if (cfg["seed"], cfg["matrix_dtype"], cfg["matrix_size"]) != (seed, matrix_dtype, calibration["chosen_size"]):
            raise ValueError("Accepted run differs from frozen configuration")
        if cfg["purpose"] in ("preview", "timed_sweep") and result["decode_elapsed_s"] < 45:
            raise ValueError("Accepted paired run has insufficient duration")
        key = run_key(cfg)
        if key in records:
            raise ValueError("Duplicate accepted configuration")
        records[key], names_by_key[key] = result, name
    preview = {("preview", 4, 128, 14, condition, trial)
               for condition in ("healthy", "brief", "sustained") for trial in range(3)}
    if not preview <= records.keys():
        raise ValueError("Complete three-trial preview is missing")
    # Interrupted healthy groups restart together; incomplete paired groups are
    # never accepted and are rerun wholly in the next allocation.
    for batch in (1, 2, 4, 8):
        for prompt in (128, 512):
            healthy = cell_keys(batch, prompt, "healthy_baseline") & records.keys()
            timed = cell_keys(batch, prompt, "timed_sweep") & records.keys()
            if len(timed) not in (0, 27):
                raise ValueError("Partially accepted paired group")
            if timed and len(healthy) != 9:
                raise ValueError("Paired group has no complete healthy baseline")
            if 0 < len(healthy) < 9:
                discarded = [names_by_key[k] for k in healthy]
                manifest["failed_attempts"].append({"runs": discarded,
                    "reason": "Interrupted healthy cell; restart all nine trials together."})
                manifest["accepted_runs"] = [n for n in manifest["accepted_runs"] if n not in discarded]
                for key in healthy:
                    del records[key]
    accounted = {name for attempt in manifest["failed_attempts"] for name in attempt.get("runs", [])}
    accepted_names = set(manifest["accepted_runs"])
    abandoned = sorted(p.name for p in root.iterdir() if p.is_dir()
                       and any(tag in p.name for tag in ("-timed_sweep-", "-healthy_baseline-"))
                       and p.name not in accepted_names and p.name not in accounted)
    if abandoned:
        manifest["failed_attempts"].append({"runs": abandoned,
            "reason": "Interrupted/unaccepted runs retained; complete comparison group restarts."})
    counters = [int(m.group(1)) for p in root.iterdir() if p.is_dir()
                and (m := re.match(r"^(\d+)-", p.name))]
    return manifest, set(records), max(counters, default=-1) + 1
