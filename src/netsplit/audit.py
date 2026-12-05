"""Read-only final evidence audit; partial campaigns cannot pass.

Run after the sweep: python -m netsplit.audit /path/to/campaign
This checks saved evidence; it does not replace the actual GPU correctness run.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from .benchmark import coverage
from .campaign import inspect_pairs
from .checkpoint import cell_keys, load_checkpoint, run_key
from .report import active_comparison, load_runs
from .workload import digest


def require_full_grid(manifest, configs):
    if manifest.get("status") != "sweep_complete":
        raise ValueError("Full sweep has not completed")
    expected = {("preview", 4, 128, 14, condition, trial)
                for condition in ("healthy", "brief", "sustained") for trial in range(3)}
    for batch in (1, 2, 4, 8):
        for prompt in (128, 512):
            for purpose in ("healthy_baseline", "timed_sweep"):
                expected |= cell_keys(batch, prompt, purpose)
    keys = [run_key(config) for config in configs]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate accepted configuration/trial")
    if set(keys) != expected:
        raise ValueError(f"Full grid mismatch: {len(expected-set(keys))} missing, "
                         f"{len(set(keys)-expected)} unexpected")
    if any(c["output_tokens"] != 256 for c in configs if c["purpose"] == "healthy_baseline"):
        raise ValueError("Experiment A must use 256 generated tokens")


def verify_run(folder, result, trace):
    """Reconcile one result with the workload and per-step evidence on disk."""
    folder = Path(folder)
    cfg = result["config"]
    def require(ok, message):
        if not ok:
            raise ValueError(f"{folder.name}: {message}")
    tokens = result["generated_tokens_by_step"]
    require(len(tokens) == cfg["output_tokens"] and
            all(len(row) == cfg["batch"] for row in tokens), "generated token shape")
    require(digest(tokens) == result["output_sha256"], "output digest")
    workload = json.loads((folder / "workload.json").read_text(encoding="utf-8"))
    saved_hash = workload.pop("sha256")
    require(digest(workload) == saved_hash == result["workload_sha256"], "workload digest")
    require(workload["lengths"] == [cfg["prompt_tokens"]] * cfg["batch"], "prompt lengths")
    require(len({tuple(row) for row in workload["input_ids"]}) == cfg["batch"], "distinct requests")
    require(len(trace) == cfg["output_tokens"] - 1, "truncated trace")
    for step, row in enumerate(trace, 1):
        require(row["decode_step"] == step and row["batch_size"] == cfg["batch"], "trace step/batch")
        require(row["token_ids"] == tokens[step], "trace token mismatch")
        require(row["cached_tokens_before"] == [cfg["prompt_tokens"] + step - 1] * cfg["batch"], "cache positions")
        require(row["split"] == f"{cfg['split']}/{28-cfg['split']}", "trace split")
        require(all(math.isfinite(row[k]) and row[k] > 0 for k in
                    ("batch_step_ms", "gpu0_stage_ms", "gpu1_stage_ms")), "invalid timing")
    require(coverage(cfg["condition"], trace, result["decode_elapsed_s"]) == result["coverage"], "coverage mismatch")
    require(math.isclose(trace[-1]["host_delivery_s"], result["decode_elapsed_s"]), "decode interval")
    numerator = cfg["batch"] * (cfg["output_tokens"] - 1)
    require(result["decode_tokens"] == numerator and math.isclose(
        result["decode_tokens_per_second"], numerator/result["decode_elapsed_s"]), "throughput definition")


def audit(root):
    root = Path(root)
    manifest, runs = load_runs(root)
    require_full_grid(manifest, [r["config"] for _, r, _ in runs])
    reference = json.loads((runs[0][0] / "metadata.json").read_text(encoding="utf-8"))
    load_checkpoint(root, reference, manifest["seed"], manifest["matrix_dtype"], manifest["model_dtype"])
    groups = defaultdict(list)
    for folder, result, trace in runs:
        verify_run(folder, result, trace)
        cfg = result["config"]
        groups[(cfg["purpose"], cfg["batch"], cfg["prompt_tokens"])].append((folder.name, result, trace))
    for (purpose, _, _), group in groups.items():
        if len({r["output_sha256"] for _, r, _ in group}) != 1 or len({r["workload_sha256"] for _, r, _ in group}) != 1:
            raise ValueError("Placements/conditions/trials disagree on workload or outputs")
        if len({r["config"]["output_tokens"] for _, r, _ in group}) != 1:
            raise ValueError("Unmatched output lengths")
        if purpose != "healthy_baseline" and not inspect_pairs(group)["passed"]:
            raise ValueError("Recomputed slowdown/recovery checks failed")
    active = active_comparison(runs)
    if len(active["trials"]) != 72 or len(active["summary"]) != 24:
        raise ValueError("Incomplete matched active-window placement analysis")
    return {"passed": True, "accepted_runs": len(runs), "experiment_a_runs": 72,
            "experiment_b_runs": 216, "preview_runs": 9,
            "note": "Saved identity, grid, token/workload hashes, traces and paired checks revalidated."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    print(json.dumps(audit(parser.parse_args().campaign), indent=2))
