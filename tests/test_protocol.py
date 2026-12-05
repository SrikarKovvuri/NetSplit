import json
import pytest
from netsplit.benchmark import RunConfig, coverage
from netsplit.environment import require_allocation
from netsplit.workload import active_at, make_workload, digest
from netsplit.campaign import inspect_pairs
from netsplit.report import load_runs, stats


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1
    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 2 for c in text]


def test_exact_distinct_reproducible_workloads():
    a = make_workload(Tokenizer(), [128]*4, 7)
    b = make_workload(Tokenizer(), [128]*4, 7)
    assert a == b
    assert all(len(r) == 128 for r in a["input_ids"])
    assert len({tuple(r) for r in a["input_ids"]}) == 4
    original_hash = a.pop("sha256")
    assert digest(a) == original_hash


def test_left_padding():
    w = make_workload(Tokenizer(), [13, 24, 37, 49], 7)
    assert [sum(r) for r in w["attention_mask"]] == w["lengths"]
    assert {len(r) for r in w["input_ids"]} == {49}
    assert all(r[-1] == 1 for r in w["attention_mask"])


@pytest.mark.parametrize("condition,duration", [("brief", 1), ("sustained", 30)])
def test_monotonic_gate_boundaries(condition, duration):
    assert not active_at(condition, 9.999999)
    assert active_at(condition, 10)
    assert active_at(condition, 10 + duration - .00001)
    assert not active_at(condition, 10 + duration)
    assert not active_at("healthy", 20)


def row(active, start=10, end=40):
    return {"injection_active": active, "inject_gpu_start_s": start, "inject_gpu_end_s": end}


def test_incomplete_and_recovery_detection():
    assert not coverage("sustained", [row(True)], 46)["complete"]
    assert not coverage("sustained", [row(True), row(False)], 44)["complete"]
    assert coverage("sustained", [row(True), row(False)], 45)["complete"]
    assert not coverage("brief", [row(False)], 46)["complete"]
    assert coverage("healthy", [row(False)], 1)["complete"]


def test_allocation_guard_before_cuda(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Slurm"):
        require_allocation()


def test_bad_run_config():
    with pytest.raises(ValueError):
        RunConfig(output_tokens=1)
    with pytest.raises(ValueError):
        RunConfig(batch=3)
    with pytest.raises(ValueError):
        RunConfig(warmup=0)


def test_report_refuses_non_gpu_results(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"accepted_runs": ["fake"]}))
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake/result.json").write_text(json.dumps({"actual_two_gpu_run": False}))
    with pytest.raises(ValueError, match="two-GPU"):
        load_runs(tmp_path)


def test_sample_variation():
    assert stats([1, 2, 3])["stdev"] == 1
    assert stats([1])["stdev"] is None



def paired_fixture(drift=1.0, same_tokens=True):
    # Synthetic protocol data, never a performance result.
    healthy_trace, injected_trace = [], []
    for i in range(47):
        active = 10 <= i < 40
        h = {"injection_active": False, "host_step_start_s": i,
             "gpu0_stage_ms": 10., "gpu1_stage_ms": 10., "per_request_itl_ms": [1000.]}
        s = dict(h, injection_active=active, gpu0_stage_ms=15. if active else 10.*drift)
        healthy_trace.append(h)
        injected_trace.append(s)
    cfg = {"split": 14, "trial": 0, "condition": "healthy"}
    healthy = {"config": cfg, "output_sha256": "fixture"}
    sustained = {"config": dict(cfg, condition="sustained"),
                 "output_sha256": "fixture" if same_tokens else "different",
                 "coverage": {"actual_first_injection_s": 10., "actual_last_injection_s": 40.}}
    return [("healthy", healthy, healthy_trace), ("sustained", sustained, injected_trace)]


def test_trace_gate_separates_compute_and_recovery():
    result = inspect_pairs(paired_fixture())
    assert result["passed"]
    assert result["checks"][0]["gpu0_active_vs_matched_healthy"] == 1.5
    assert result["checks"][0]["gpu1_active_vs_matched_healthy"] == 1.
    assert not inspect_pairs(paired_fixture(drift=1.5))["passed"]
    assert not inspect_pairs(paired_fixture(same_tokens=False))["passed"]


def test_trace_figure_with_synthetic_data(tmp_path):
    from netsplit.report import trace_figure
    data = []
    for condition, end in (("brief", 11), ("sustained", 40)):
        trace = [{"host_delivery_s": i, "gpu0_stage_ms": 15 if 10 <= i < end else 10,
                  "gpu1_stage_ms": 10, "per_request_itl_ms": [30], "batch_step_ms": 29}
                 for i in range(47)]
        result = {"config": {"split": 14, "condition": condition, "trial": 0, "batch": 4, "prompt_tokens": 128},
                  "coverage": {"actual_first_injection_s": 10, "actual_last_injection_s": end}}
        data.append((tmp_path, result, trace))
    target = tmp_path / "SYNTHETIC-TEST-NOT-MEASUREMENTS.png"
    trace_figure(data, target)
    assert target.stat().st_size > 1000



def test_full_report_on_explicit_synthetic_fixture(tmp_path):
    # Synthetic values test the reporting pipeline, never published as measurements.
    from netsplit.report import report
    accepted = []
    for split in (12, 14, 16):
        for condition in ("healthy", "brief", "sustained"):
            for trial in range(3):
                name = f"synthetic-s{split}-{condition}-t{trial}"
                accepted.append(name)
                folder = tmp_path / name
                folder.mkdir()
                cfg = {"purpose": "timed_sweep", "batch": 4, "prompt_tokens": 128,
                       "split": split, "condition": condition, "trial": trial, "output_tokens": 48}
                end = 11 if condition == "brief" else 40
                trace = []
                for i in range(47):
                    active = condition != "healthy" and 10 <= i < end
                    trace.append({"injection_active": active, "host_step_start_s": i,
                        "host_delivery_s": i+1, "gpu0_stage_ms": 15 if active else 10,
                        "gpu1_stage_ms": 10, "per_request_itl_ms": [1000],
                        "batch_step_ms": (split + trial*.1) if active else 10,
                        "layers_13_14_ms": 1.5 if active else 1})
                result = {"actual_two_gpu_run": True, "coverage": {"complete": True,
                          "actual_first_injection_s": 10, "actual_last_injection_s": end},
                          "config": cfg, "decode_tokens_per_second": 4/(split/1000),
                          "workload_sha256": "SYNTHETIC", "output_sha256": "SYNTHETIC"}
                (folder / "result.json").write_text(json.dumps(result))
                (folder / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in trace))
    (tmp_path / "manifest.json").write_text(json.dumps({"accepted_runs": accepted, "status": "SYNTHETIC TEST"}))
    (tmp_path / accepted[0] / "metadata.json").write_text(json.dumps({
        "gpu_topology": {"stdout": "GPU0 GPU1\nGPU0 X NODE\nGPU1 NODE X\n"}}))
    report(tmp_path)
    assert "pair link=NODE" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    for name in ("summary.json", "placement-savings.json", "active-placement-comparison.json",
                 "slowdown-effects.json", "gaps.json", "REPORT.md",
                 "throughput-by-split.png", "slowdown-recovery.png"):
        assert (tmp_path / name).stat().st_size > 0
    savings = json.loads((tmp_path / "placement-savings.json").read_text(encoding="utf-8"))
    assert len(savings) == 3
    assert all(abs(x["batch_step_ms_saved_14_to_12"]-2) < 1e-9 for x in savings)
    active = json.loads((tmp_path / "active-placement-comparison.json").read_text(encoding="utf-8"))
    assert len(active["summary"]) == 3
    assert all(x["batch_step_ms"]["n"] == 3 for x in active["summary"])

@pytest.mark.parametrize("expected,names,accepted", [
    ("RTX A6000", ["NVIDIA RTX A6000"] * 2, True),
    ("L40S", ["NVIDIA L40S"] * 2, True),
    ("RTX A6000", ["NVIDIA L40S"] * 2, False),
    ("L40S", ["NVIDIA L40"] * 2, False),
    ("L40S", ["NVIDIA L40S", "NVIDIA RTX A6000"], False),
    ("any", ["NVIDIA RTX A6000"] * 2, True),
    ("any", ["NVIDIA L40S"] * 2, True),
    ("any", ["NVIDIA H100 80GB HBM3"] * 2, True),
    ("any", ["NVIDIA L40S", "NVIDIA RTX A6000"], False),
])
def test_allocation_requires_selected_hardware(monkeypatch, expected, names, accepted):
    import torch
    monkeypatch.setenv("SLURM_JOB_ID", "fixture")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: names[i])
    if accepted:
        require_allocation(expected)
        monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
        with pytest.raises(RuntimeError, match="one node"):
            require_allocation(expected)
    else:
        with pytest.raises(RuntimeError, match="Expected two|Two matching"):
            require_allocation(expected)


def test_report_hardware_label():
    from netsplit.report import hardware_label
    assert hardware_label({"gpu_names": ["NVIDIA L40S"] * 2}) == "2 x NVIDIA L40S"
    assert hardware_label({}) == "GPU model not recorded"


def test_report_hardware_label_includes_actual_weight_dtype():
    from netsplit.report import hardware_label
    label = hardware_label({"gpu_names": ["NVIDIA L40S"] * 2, "model_dtype": "torch.float32"})
    assert label == "2 x NVIDIA L40S; weights=float32"
