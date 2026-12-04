"""Blocking batched delivery, asynchronous layers, and CUDA-event timings."""
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import statistics
import time
import uuid

import torch

from .workload import active_at, digest, required_decode_seconds


@dataclass(frozen=True)
class RunConfig:
    split: int = 14
    batch: int = 4
    prompt_tokens: int = 128
    output_tokens: int = 256
    condition: str = "healthy"
    matrix_size: int = 1024
    matrix_dtype: str = "bfloat16"
    seed: int = 1234
    trial: int = 0
    warmup: int = 2
    purpose: str = "benchmark"

    def __post_init__(self):
        if self.split not in (12, 14, 16) or self.batch not in (1, 2, 4, 8):
            raise ValueError("Invalid split or batch")
        if self.output_tokens < 2 or self.prompt_tokens < 8 or self.warmup < 1 or self.matrix_size < 1:
            raise ValueError("Invalid output/prompt/warmup/matrix size")
        active_at(self.condition, 0)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def coverage(condition, trace, elapsed):
    affected = [r for r in trace if r["injection_active"]]
    timed = condition in ("brief", "sustained")
    end = max((r.get("inject_gpu_end_s", 0) for r in affected), default=None)
    complete = elapsed >= required_decode_seconds(condition)
    if timed:
        complete = complete and bool(affected) and not trace[-1]["injection_active"] and elapsed - end >= 5
    return {"complete": complete, "affected_decode_steps": len(affected),
            "actual_first_injection_s": min((r.get("inject_gpu_start_s", 0) for r in affected), default=None),
            "actual_last_injection_s": end,
            "recovery_s": elapsed - end if end is not None else None,
            "requested_start_s": 10 if timed else None,
            "requested_duration_s": {"brief": 1, "sustained": 30}.get(condition),
            "gate": "monotonic host time at each synchronized batch step; whole GPU0 block injected",
            "timing_note": "GPU events relative to synchronized GPU0 anchor; see anchor host bracket"}


@torch.inference_mode()
def run(runner, config, workload, provenance, output_dir):
    if not runner.cuda:
        raise RuntimeError("Performance runs require two GPUs; CPU is correctness-only")
    if config.split != runner.split or config.matrix_size != runner.injector.size:
        raise ValueError("Runner/config mismatch")
    if str(runner.injector.dtype) != "torch." + config.matrix_dtype:
        raise ValueError("Injector dtype mismatch")
    if workload["lengths"] != [config.prompt_tokens] * config.batch:
        raise ValueError("Measured workloads require the configured exact token lengths")
    if config.prompt_tokens + config.output_tokens > runner.model.config.max_position_embeddings:
        raise ValueError("Requested context exceeds the model context limit")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", asdict(config))
    write_json(out / "workload.json", workload)
    write_json(out / "metadata.json", provenance)
    ids = torch.tensor(workload["input_ids"], device=runner.devices[0])
    original_mask = torch.tensor(workload["attention_mask"], device=runner.devices[0])
    # Warm both normal layers and the injector, even for healthy controls.
    for _ in range(config.warmup):
        logits, cache, _events = runner.forward(ids, original_mask, timed=False)
        mask = original_mask
        for _ in range(8):
            token = logits.argmax(-1, keepdim=True).to(runner.devices[0])
            mask = torch.cat((mask, torch.ones((config.batch, 1), device=mask.device, dtype=mask.dtype)), -1)
            logits, cache, _events = runner.forward(token, mask, cache, inject=True, timed=False)
    runner.synchronize()
    del cache, logits, token, mask, _events
    gc.collect()
    for device in runner.devices:
        torch.cuda.reset_peak_memory_stats(device)
    baseline = [{"allocated": torch.cuda.memory_allocated(d), "reserved": torch.cuda.memory_reserved(d)} for d in runner.devices]
    calls_before = runner.injector.calls
    started = time.perf_counter()
    logits, cache, prefill_events = runner.forward(ids, original_mask)
    next_ids = logits.argmax(-1, keepdim=True).cpu()
    first_delivery = time.perf_counter()
    # Placement introspection is deferred until after the entire timed run.
    runner.synchronize()
    anchor = torch.cuda.Event(enable_timing=True)
    anchor_lo = time.perf_counter()
    anchor.record(torch.cuda.current_stream(runner.devices[0]))
    anchor.synchronize()
    decode_start = time.perf_counter()
    anchor_uncertainty = decode_start - anchor_lo
    raw, delivered = [], [next_ids.squeeze(-1).tolist()]
    previous_delivery = first_delivery
    mask = original_mask
    for step in range(1, config.output_tokens):
        step_start = time.perf_counter()
        elapsed = step_start - decode_start
        inject = active_at(config.condition, elapsed)
        mask = torch.cat((mask, torch.ones((config.batch, 1), device=mask.device, dtype=mask.dtype)), -1)
        logits, cache, events = runner.forward(next_ids, mask, cache, inject=inject)
        next_ids = logits.argmax(-1, keepdim=True).cpu()
        delivery = time.perf_counter()  # Token ready on host; dependency chain finished.
        tokens = next_ids.squeeze(-1).tolist()
        delivered.append(tokens)
        raw.append(({"decode_step": step, "batch_size": config.batch,
                     "split": f"{config.split}/{28-config.split}",
                     "cached_tokens_before": [config.prompt_tokens + step - 1] * config.batch,
                     "context_tokens_after": [config.prompt_tokens + step] * config.batch,
                     "host_step_start_s": elapsed, "host_delivery_s": delivery - decode_start,
                     "batch_step_ms": (delivery - step_start) * 1000,
                     "per_request_itl_ms": [(delivery - previous_delivery) * 1000] * config.batch,
                     "injection_active": inject, "injected_matmuls": config.split if inject else 0,
                     "token_ids": tokens}, events))
        previous_delivery = delivery
    finished = previous_delivery
    runner.synchronize()
    trace = []
    for row, events in raw:
        row.update(events.resolve(anchor))
        trace.append(row)
    elapsed = finished - decode_start
    covered = coverage(config.condition, trace, elapsed)
    expected_calls = sum(r["injected_matmuls"] for r in trace)
    assert runner.injector.calls - calls_before == expected_calls
    result = {"schema_version": 1, "run_id": uuid.uuid4().hex, "actual_two_gpu_run": True,
              "config": asdict(config), "workload_sha256": workload["sha256"],
              "output_sha256": digest(delivered), "generated_tokens_by_step": delivered,
              "prefill_to_first_token_ms": (first_delivery-started)*1000,
              "prefill_stage_timings": prefill_events.resolve(),
              "per_request_ttft_ms": [(first_delivery-started)*1000] * config.batch,
              "per_request_latency_ms": [(finished-started)*1000] * config.batch,
              "decode_elapsed_s": elapsed,
              "decode_tokens": config.batch * (config.output_tokens-1),
              "decode_tokens_per_second": config.batch * (config.output_tokens-1) / elapsed,
              "throughput_definition": "B*(output_tokens-1) / (last delivery - decode start); prefill first token excluded",
              "timing_setup_gap_ms": (decode_start-first_delivery)*1000,
              "gpu_anchor_host_bracket_s": [-anchor_uncertainty, 0.0],
              "mean_gpu0_stage_ms": statistics.mean(r["gpu0_stage_ms"] for r in trace),
              "mean_gpu1_stage_ms": statistics.mean(r["gpu1_stage_ms"] for r in trace),
              "coverage": covered, "placement": runner.verify_placement(cache),
              "injector": {"size": runner.injector.size, "dtype": str(runner.injector.dtype),
                           "reserved_scratch_bytes": runner.injector.bytes, "matmul_count": expected_calls},
              "memory": [{"device": str(d), "baseline": baseline[i],
                          "peak_allocated_bytes": torch.cuda.max_memory_allocated(d),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(d)}
                         for i, d in enumerate(runner.devices)]}
    with (out / "trace.jsonl").open("w", encoding="utf-8") as f:
        for row in trace:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(out / "result.json", result)
    print(f"{out}: {elapsed:.2f}s decode, complete={covered['complete']}", flush=True)
    return result, trace
