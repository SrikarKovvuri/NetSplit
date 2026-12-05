"""Synthetic configuration-grid tests; these are not GPU measurements."""
import pytest
from netsplit.audit import require_full_grid
from netsplit.checkpoint import cell_keys


def configs():
    keys = {("preview", 4, 128, 14, condition, trial)
            for condition in ("healthy", "brief", "sustained") for trial in range(3)}
    for batch in (1, 2, 4, 8):
        for prompt in (128, 512):
            for purpose in ("healthy_baseline", "timed_sweep"):
                keys |= cell_keys(batch, prompt, purpose)
    fields = ("purpose", "batch", "prompt_tokens", "split", "condition", "trial")
    return [dict(zip(fields, key), output_tokens=256) for key in sorted(keys)]


def test_all_297_configurations_required():
    rows = configs()
    assert len(rows) == 297
    require_full_grid({"status": "sweep_complete"}, rows)
    with pytest.raises(ValueError, match="missing"):
        require_full_grid({"status": "sweep_complete"}, rows[:-1])


def test_duplicate_trial_cannot_replace_missing_trial():
    rows = configs()
    rows[-1] = rows[-2].copy()
    with pytest.raises(ValueError, match="Duplicate"):
        require_full_grid({"status": "sweep_complete"}, rows)


def test_unexpected_trial_cannot_fill_grid():
    rows = configs()
    rows[-1]["trial"] = 3
    with pytest.raises(ValueError, match="unexpected"):
        require_full_grid({"status": "sweep_complete"}, rows)


def test_status_and_healthy_length_are_required():
    rows = configs()
    with pytest.raises(ValueError, match="not completed"):
        require_full_grid({"status": "running"}, rows)
    next(c for c in rows if c["purpose"] == "healthy_baseline")["output_tokens"] = 257
    with pytest.raises(ValueError, match="256"):
        require_full_grid({"status": "sweep_complete"}, rows)


@pytest.mark.parametrize("damage", ["truncated_trace", "changed_output", "cache_position", "coverage", "throughput"])
def test_raw_evidence_damage_is_rejected(tmp_path, damage):
    import json
    from netsplit.audit import verify_run
    from netsplit.benchmark import coverage
    from netsplit.workload import digest

    # Minimal synthetic bookkeeping fixture, not measured performance evidence.
    cfg = {"batch": 1, "split": 14, "prompt_tokens": 128,
           "output_tokens": 2, "condition": "healthy"}
    workload = {"lengths": [128], "input_ids": [[7] * 128]}
    workload["sha256"] = digest(workload)
    (tmp_path / "workload.json").write_text(json.dumps(workload))
    trace = [{"decode_step": 1, "batch_size": 1, "token_ids": [2],
              "cached_tokens_before": [128], "split": "14/14",
              "batch_step_ms": 1., "gpu0_stage_ms": 1., "gpu1_stage_ms": 1.,
              "injection_active": False, "host_delivery_s": 1.}]
    tokens = [[1], [2]]
    result = {"config": cfg, "generated_tokens_by_step": tokens,
              "output_sha256": digest(tokens), "workload_sha256": workload["sha256"],
              "coverage": coverage("healthy", trace, 1.), "decode_elapsed_s": 1.,
              "decode_tokens": 1, "decode_tokens_per_second": 1.}
    verify_run(tmp_path, result, trace)
    if damage == "truncated_trace": trace.clear()
    if damage == "changed_output": result["generated_tokens_by_step"][0][0] = 3
    if damage == "cache_position": trace[0]["cached_tokens_before"] = [127]
    if damage == "coverage": result["coverage"]["complete"] = False
    if damage == "throughput": result["decode_tokens_per_second"] = 2.
    with pytest.raises(ValueError):
        verify_run(tmp_path, result, trace)


@pytest.mark.parametrize("damage", ["request_latency", "token_interval", "batch_interval",
    "layer_timer", "mean_stage", "injector_count", "scratch", "memory", "cache_device", "cache_dtype", "cache_shape"])
def test_required_instrumentation_damage_is_rejected(damage):
    from netsplit.audit import verify_instrumentation

    # Synthetic one-step record; explicitly not a GPU benchmark measurement.
    trace = [{"context_tokens_after": [129], "host_step_start_s": 0., "host_delivery_s": 1.,
              "batch_step_ms": 1000., "per_request_itl_ms": [1001.],
              "gpu0_stage_ms": 400., "gpu1_stage_ms": 400.,
              "layers_13_14_ms": 50., "layers_15_16_ms": 50., "boundary_copy_ms": 1.,
              "injection_active": True, "injected_matmuls": 14}]
    modules = {"embeddings": "cuda:0", "rotary": "cuda:0", "final_norm": "cuda:1", "head": "cuda:1"}
    modules.update({f"layer_{i}": f"cuda:{int(i>14)}" for i in range(1,29)})
    result = {"config": {"batch": 1, "split": 14, "warmup": 2, "matrix_size": 8,
                         "matrix_dtype": "float32", "prompt_tokens": 128, "output_tokens": 2},
              "prefill_to_first_token_ms": 10., "timing_setup_gap_ms": 1., "decode_elapsed_s": 1.,
              "per_request_ttft_ms": [10.], "per_request_latency_ms": [1011.],
              "mean_gpu0_stage_ms": 400., "mean_gpu1_stage_ms": 400.,
              "prefill_stage_timings": {key: 1. for key in
                  ("gpu0_stage_ms", "gpu1_stage_ms", "layers_13_14_ms", "layers_15_16_ms", "boundary_copy_ms")},
              "injector": {"size": 8, "dtype": "torch.float32", "reserved_scratch_bytes": 768, "matmul_count": 14},
              "memory": [{"device": f"cuda:{i}", "baseline": {"allocated": 1000, "reserved": 2000},
                          "peak_allocated_bytes": 3000, "peak_reserved_bytes": 4000} for i in (0,1)],
              "placement": {"modules": modules, "kv_cache": [
                  {"layer": i, "device": f"cuda:{int(i>14)}", "dtype": "torch.float32",
                   "value_dtype": "torch.float32", "shape": [1,2,129,128]} for i in range(1,29)]}}
    verify_instrumentation(result, trace, "float32")
    if damage == "request_latency": result["per_request_latency_ms"][0] -= 10.
    if damage == "token_interval": trace[0]["per_request_itl_ms"][0] = 1000.
    if damage == "batch_interval": trace[0]["batch_step_ms"] = 999.
    if damage == "layer_timer": trace[0]["layers_13_14_ms"] = float("nan")
    if damage == "mean_stage": result["mean_gpu1_stage_ms"] = 401.
    if damage == "injector_count": trace[0]["injected_matmuls"] = 13
    if damage == "scratch": result["injector"]["reserved_scratch_bytes"] = 0
    if damage == "memory": result["memory"][1]["peak_reserved_bytes"] = 2500
    if damage == "cache_device": result["placement"]["kv_cache"][14]["device"] = "cuda:0"
    if damage == "cache_dtype": result["placement"]["kv_cache"][0]["value_dtype"] = "torch.bfloat16"
    if damage == "cache_shape": result["placement"]["kv_cache"][0]["shape"][2] = 128
    with pytest.raises(ValueError, match="Instrumentation"):
        verify_instrumentation(result, trace, "float32")
