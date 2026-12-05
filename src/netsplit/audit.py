"""Read-only final evidence audit; partial campaigns cannot pass.

Run after the sweep: python -m netsplit.audit /path/to/campaign
This checks saved evidence; it does not replace the actual GPU correctness run.
"""
import argparse
from collections import defaultdict
import json
import math
import statistics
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



def verify_instrumentation(result, trace, model_dtype):
    """Reconcile required latency, device, memory and injector evidence."""
    cfg = result["config"]
    def require(ok, message):
        if not ok:
            raise ValueError("Instrumentation: " + message)
    def close(a, b):
        return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-6)
    require(cfg["warmup"] >= 2, "warmup missing")
    ttft, gap = result["prefill_to_first_token_ms"], result["timing_setup_gap_ms"]
    require(math.isfinite(ttft) and ttft > 0 and math.isfinite(gap) and gap >= 0, "prefill/setup timing")
    latency = ttft + gap + result["decode_elapsed_s"] * 1000
    for key, expected in (("per_request_ttft_ms", ttft), ("per_request_latency_ms", latency)):
        require(len(result[key]) == cfg["batch"] and all(close(x, expected) for x in result[key]), key)
    previous = -gap / 1000
    for step, row in enumerate(trace, 1):
        require(row["context_tokens_after"] == [cfg["prompt_tokens"] + step] * cfg["batch"], "context after step")
        start, delivery = row["host_step_start_s"], row["host_delivery_s"]
        require(math.isfinite(start) and start >= previous and delivery > start, "host timing order")
        require(close(row["batch_step_ms"], (delivery-start)*1000), "batch step interval")
        require(len(row["per_request_itl_ms"]) == cfg["batch"] and
                all(close(x, (delivery-previous)*1000) for x in row["per_request_itl_ms"]), "token delivery interval")
        for key in ("layers_13_14_ms", "layers_15_16_ms", "boundary_copy_ms"):
            require(math.isfinite(row[key]) and row[key] > 0, "missing/invalid " + key)
        require(row["injected_matmuls"] == (cfg["split"] if row["injection_active"] else 0), "per-layer injector count")
        previous = delivery
    for gpu in (0, 1):
        require(close(result[f"mean_gpu{gpu}_stage_ms"], statistics.mean(
            row[f"gpu{gpu}_stage_ms"] for row in trace)), "mean GPU stage time")
    for value in result["prefill_stage_timings"].values():
        require(math.isfinite(value) and value > 0, "prefill GPU timing")
    required_prefill = {"gpu0_stage_ms", "gpu1_stage_ms", "layers_13_14_ms", "layers_15_16_ms", "boundary_copy_ms"}
    require(required_prefill <= result["prefill_stage_timings"].keys(), "prefill instrumentation missing")
    injector = result["injector"]
    require(injector["size"] == cfg["matrix_size"] and injector["dtype"] == "torch." + cfg["matrix_dtype"], "injector configuration")
    itemsize = {"float32": 4, "float16": 2, "bfloat16": 2}[cfg["matrix_dtype"]]
    require(injector["reserved_scratch_bytes"] == 3 * cfg["matrix_size"]**2 * itemsize, "preallocated scratch bytes")
    require(injector["matmul_count"] == sum(row["injected_matmuls"] for row in trace), "total injector count")
    memory = result["memory"]
    require(len(memory) == 2 and {x["device"] for x in memory} == {"cuda:0", "cuda:1"}, "memory devices")
    for record in memory:
        require(0 < record["baseline"]["allocated"] <= record["peak_allocated_bytes"] <= record["peak_reserved_bytes"], "peak allocated memory")
        require(record["baseline"]["allocated"] <= record["baseline"]["reserved"] <= record["peak_reserved_bytes"], "peak reserved memory")
    placement = result["placement"]
    modules = placement["modules"]
    for name, device in (("embeddings", "cuda:0"), ("rotary", "cuda:0"), ("final_norm", "cuda:1"), ("head", "cuda:1")):
        require(modules[name] == device, "module placement: " + name)
    cache = placement["kv_cache"]
    require(len(cache) == 28, "cache layer count")
    for layer, entry in enumerate(cache, 1):
        device = "cuda:0" if layer <= cfg["split"] else "cuda:1"
        require(modules[f"layer_{layer}"] == entry["device"] == device and entry["layer"] == layer, "layer/cache placement")
        require(entry["dtype"] == entry["value_dtype"] == "torch." + model_dtype.removeprefix("torch."), "KV dtype")
        require(entry["shape"] == [cfg["batch"], 2, cfg["prompt_tokens"] + cfg["output_tokens"] - 1, 128], "final cache shape")


def audit(root):
    root = Path(root)
    manifest, runs = load_runs(root)
    require_full_grid(manifest, [r["config"] for _, r, _ in runs])
    reference = json.loads((runs[0][0] / "metadata.json").read_text(encoding="utf-8"))
    load_checkpoint(root, reference, manifest["seed"], manifest["matrix_dtype"], manifest["model_dtype"])
    from .audit_gates import verify_session_gates
    sessions = verify_session_gates(root, manifest, runs)
    groups = defaultdict(list)
    for folder, result, trace in runs:
        verify_run(folder, result, trace)
        verify_instrumentation(result, trace, manifest["model_dtype"])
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
            "experiment_b_runs": 216, "preview_runs": 9, "prerequisite_sessions": sessions,
            "note": "Saved identity, grid, token/workload hashes, traces and paired checks revalidated."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    print(json.dumps(audit(parser.parse_args().campaign), indent=2))
