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
