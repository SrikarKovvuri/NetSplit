"""Synthetic prerequisite-report fixtures; never GPU performance evidence."""
import json
import pytest
from netsplit.audit_gates import verify_calibration_report, verify_correctness_report


def correctness():
    return {"passed": True, "actual_two_gpu_run": True, "model_kind": "Qwen2.5-1.5B checkpoint",
        "logit_tolerance": {"atol": 1e-4, "rtol": 1e-4},
        "reference_row_logit_tolerance": {"atol": 1e-3, "rtol": 1e-4}, "decode_outputs_per_row": 8,
        "cases": [{"case": name, "split": split, "batch": 4,
            "prompt_lengths": [32]*4 if name == "equal" else [13,24,37,49],
            "greedy_agreement": True, "injector_output_exact": True, "reference_row_greedy_agreement": True,
            "max_abs_logit_error": 0., "max_abs_reference_row_error": 0., "token_ids": [[1]*8 for _ in range(4)],
            "injector_timing": {"healthy_gpu0_ms": 1., "injected_gpu0_ms": 2., "ratio": 2., "increased": True}}
            for name in ("equal", "left_padded") for split in (12,14,16)]}


@pytest.mark.parametrize("damage", ["missing_case", "changed_tolerance", "changed_tokens", "injector_changed_output", "bad_timing_ratio", "cpu_fixture"])
def test_correctness_report_damage_rejected(damage):
    report = correctness()
    verify_correctness_report(report)
    if damage == "missing_case": report["cases"].pop()
    if damage == "changed_tolerance": report["logit_tolerance"]["atol"] = .1
    if damage == "changed_tokens": report["cases"][0]["token_ids"][0][0] = 2
    if damage == "injector_changed_output": report["cases"][0]["injector_output_exact"] = False
    if damage == "bad_timing_ratio": report["cases"][0]["injector_timing"]["ratio"] = 3.
    if damage == "cpu_fixture": report["actual_two_gpu_run"] = False
    with pytest.raises(ValueError, match="Prerequisite audit"):
        verify_correctness_report(report)


def calibration(resumed=True):
    rows, measurements = [], {}
    for trial in range(3):
        row = {"trial": trial, "ratio": 1.5, "size": 256}
        for condition, mean in (("healthy", 1.), ("always", 1.5)):
            path = f"{condition}-{trial}"
            row[condition] = {"path": path, "gpu0_ms": mean}
            measurements[path] = {"actual_two_gpu_run": True, "mean_gpu0_stage_ms": mean,
                "workload_sha256": "synthetic-workload", "output_sha256": "synthetic-output",
                "config": {"purpose": "calibration_recheck" if resumed else "calibration",
                    "split": 14, "batch": 4, "prompt_tokens": 128, "output_tokens": 128,
                    "condition": condition, "trial": trial, "matrix_size": 256, "matrix_dtype": "float32"}}
        rows.append(row)
    report = {"passed": True, "matrix_dtype": "float32", "trials": rows,
        "frozen_size": 256, "mean_ratio": 1.5, "chosen_size": 256, "target_ratio": 1.5,
        "accepted_ratio_range": [1.35,1.65], "mean_ratios": {"256": 1.5}}
    return report, measurements


@pytest.mark.parametrize("resumed", [False, True])
def test_initial_and_resumed_calibration_recompute(resumed):
    report, measurements = calibration(resumed)
    assert verify_calibration_report(report, 256, "float32", measurements.__getitem__, resumed=resumed) == 1.5


@pytest.mark.parametrize("damage", ["duplicate_trial", "changed_size", "wrong_workload", "changed_output",
    "reported_stage", "reported_ratio", "reported_mean", "outside_gate", "unsafe_path", "wrong_purpose"])
def test_calibration_flag_cannot_hide_invalid_measurements(damage):
    report, measurements = calibration()
    if damage == "duplicate_trial": report["trials"][2]["trial"] = 1
    if damage == "changed_size": measurements["always-0"]["config"]["matrix_size"] = 128
    if damage == "wrong_workload": measurements["always-0"]["workload_sha256"] = "different"
    if damage == "changed_output": measurements["always-0"]["output_sha256"] = "different"
    if damage == "reported_stage": report["trials"][0]["healthy"]["gpu0_ms"] = 2.
    if damage == "reported_ratio": report["trials"][0]["ratio"] = 1.6
    if damage == "reported_mean": report["mean_ratio"] = 1.6
    if damage == "unsafe_path": report["trials"][0]["healthy"]["path"] = "../outside"
    if damage == "wrong_purpose": measurements["healthy-0"]["config"]["purpose"] = "timed_sweep"
    if damage == "outside_gate":
        report["mean_ratio"] = 1.7
        for row in report["trials"]:
            row["ratio"] = row["always"]["gpu0_ms"] = 1.7
            measurements[row["always"]["path"]]["mean_gpu0_stage_ms"] = 1.7
    with pytest.raises(ValueError, match="Prerequisite audit"):
        verify_calibration_report(report, 256, "float32", measurements.__getitem__, resumed=True)


def session_fixture(root, monkeypatch):
    from netsplit import audit, checkpoint
    # Isolate session association here. Raw evidence validators have their own
    # corruption tests and are additionally exercised on real saved campaigns.
    monkeypatch.setattr(audit, "verify_run", lambda *args: None)
    monkeypatch.setattr(audit, "verify_instrumentation", lambda *args: None)
    monkeypatch.setattr(checkpoint, "validate_identity", lambda *args: None)
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    metadata = {"allocation": {"SLURM_JOB_ID": "synthetic"}}
    report, measurements = calibration(resumed=False)
    save(root/"accepted/metadata.json", metadata)
    save(root/"session-000-metadata.json", metadata)
    save(root/"session-000-correctness.json", correctness())
    save(root/"correctness.json", correctness())
    save(root/"calibration.json", report)
    for name, result in measurements.items():
        result["config"]["seed"] = 1234
        save(root/name/"result.json", result)
        save(root/name/"metadata.json", metadata)
        save(root/name/"trace.jsonl", {"injection_active": result["config"]["condition"] == "always"})
    manifest = {"seed": 1234, "matrix_dtype": "float32", "model_dtype": "torch.float32",
        "calibration": report, "sessions": [{"index": 0, "resumed": False, "allocation": metadata["allocation"]}]}
    return manifest, [(root/"accepted", None, None)]


@pytest.mark.parametrize("damage", ["missing_session", "foreign_calibration", "allocation", "injection_coverage"])
def test_session_association_and_activation_damage_rejected(tmp_path, monkeypatch, damage):
    from netsplit.audit_gates import verify_session_gates
    manifest, runs = session_fixture(tmp_path, monkeypatch)
    assert len(verify_session_gates(tmp_path, manifest, runs)) == 1
    if damage == "missing_session": manifest["sessions"] = []
    if damage == "foreign_calibration": (tmp_path/"always-0/metadata.json").write_text('{"allocation": {"SLURM_JOB_ID": "another-job"}}')
    if damage == "allocation": manifest["sessions"][0]["allocation"] = {"SLURM_JOB_ID": "another-job"}
    if damage == "injection_coverage": (tmp_path/"always-0/trace.jsonl").write_text('{"injection_active": false}')
    with pytest.raises(ValueError, match="Prerequisite audit"):
        verify_session_gates(tmp_path, manifest, runs)


def test_unused_failed_session_does_not_invalidate_accepted_evidence(tmp_path, monkeypatch):
    from netsplit.audit_gates import verify_session_gates
    manifest, runs = session_fixture(tmp_path, monkeypatch)
    manifest["sessions"].append({"index": 1, "resumed": True})
    (tmp_path/"session-001-metadata.json").write_text('{"allocation": {"SLURM_JOB_ID": "unused"}}')
    assert len(verify_session_gates(tmp_path, manifest, runs)) == 1
