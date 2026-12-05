"""Reconcile contributing sessions' prerequisite reports with saved GPU evidence."""
import json
import math
from pathlib import Path
import statistics


def require(ok, message):
    if not ok:
        raise ValueError("Prerequisite audit: " + message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-6)


def verify_correctness_report(report):
    require(report["passed"] and report["actual_two_gpu_run"], "real GPU correctness missing")
    require(report["model_kind"] == "Qwen2.5-1.5B checkpoint", "incorrect correctness model")
    require(report["logit_tolerance"] == {"atol": 1e-4, "rtol": 1e-4} and
            report["reference_row_logit_tolerance"] == {"atol": 1e-3, "rtol": 1e-4}, "changed correctness tolerances")
    require(report["decode_outputs_per_row"] == 8, "correctness decode coverage")
    cases = report["cases"]
    expected = {(name, split) for name in ("equal", "left_padded") for split in (12, 14, 16)}
    require(len(cases) == 6 and {(c["case"], c["split"]) for c in cases} == expected, "correctness case coverage")
    tokens = {}
    for case in cases:
        lengths = [32]*4 if case["case"] == "equal" else [13, 24, 37, 49]
        require(case["batch"] == 4 and case["prompt_lengths"] == lengths, "correctness prompt coverage")
        require(all(case[k] for k in ("greedy_agreement", "injector_output_exact", "reference_row_greedy_agreement")), "correctness agreement")
        # Full logits are not saved: inspect the actual GPU check's report, without
        # pretending max absolute error alone can reconstruct an atol+rtol check.
        require(all(math.isfinite(case[k]) and case[k] >= 0 for k in
                    ("max_abs_logit_error", "max_abs_reference_row_error")), "invalid reported numerical error")
        ids = case["token_ids"]
        require(len(ids) == 4 and all(len(row) == 8 for row in ids), "correctness token shape")
        require(tokens.setdefault(case["case"], ids) == ids, "cross-split correctness tokens")
        timing = case["injector_timing"]
        healthy, injected = timing["healthy_gpu0_ms"], timing["injected_gpu0_ms"]
        require(math.isfinite(healthy) and math.isfinite(injected) and 0 < healthy < injected
                and timing["increased"] and close(timing["ratio"], injected/healthy), "correctness injection timing")


def verify_calibration_report(report, size, dtype, read_result, *, resumed):
    require(report["passed"] and report["matrix_dtype"] == dtype, "calibration gate/dtype")
    if resumed:
        require(report["frozen_size"] == size, "changed frozen injector")
        rows = report["trials"]
        reported_mean = report["mean_ratio"]
    else:
        require(report["chosen_size"] == size and report["target_ratio"] == 1.5 and
                report["accepted_ratio_range"] == [1.35, 1.65], "initial calibration configuration")
        rows = [row for row in report["trials"] if row["size"] == size]
        reported_mean = report["mean_ratios"][str(size)]
    require(len(rows) == 3 and {row["trial"] for row in rows} == {0, 1, 2}, "calibration trial coverage")
    ratios, paths, identities = [], set(), set()
    for row in rows:
        measured = {}
        for condition in ("healthy", "always"):
            entry = row[condition]
            name = entry["path"]
            require(Path(name).name == name and name not in (".", "..") and name not in paths, "unsafe/duplicate calibration path")
            paths.add(name)
            result = read_result(name)
            cfg = result["config"]
            expected = {"purpose": "calibration_recheck" if resumed else "calibration",
                        "split": 14, "batch": 4, "prompt_tokens": 128, "output_tokens": 128,
                        "condition": condition, "trial": row["trial"], "matrix_size": size, "matrix_dtype": dtype}
            require(all(cfg[k] == v for k, v in expected.items()) and result["actual_two_gpu_run"], "calibration measurement configuration")
            measured[condition] = result["mean_gpu0_stage_ms"]
            require(math.isfinite(measured[condition]) and measured[condition] > 0 and
                    close(entry["gpu0_ms"], measured[condition]), "reported calibration stage time")
            identities.add((result["workload_sha256"], result["output_sha256"]))
        ratio = measured["always"] / measured["healthy"]
        require(close(row["ratio"], ratio), "reported calibration trial ratio")
        ratios.append(ratio)
    mean = statistics.mean(ratios)
    require(len(identities) == 1, "calibration workload/output invariance")
    require(close(reported_mean, mean) and 1.35 <= mean <= 1.65, "recomputed calibration mean/gate")
    return mean


def verify_session_gates(root, manifest, runs):
    from .audit import verify_run, verify_instrumentation
    from .checkpoint import validate_identity
    root = Path(root)
    require(bool(runs), "no accepted measurements")
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))
    def signature(metadata):
        return json.dumps(metadata, sort_keys=True)
    accepted_metadata = {signature(read(folder / "metadata.json")) for folder, _, _ in runs}
    matched, checked = set(), []
    for session in manifest["sessions"]:
        index = session["index"]
        prefix = f"session-{index:03d}"
        metadata = read(root / (prefix + "-metadata.json"))
        sig = signature(metadata)
        if sig not in accepted_metadata:
            continue  # Failed/unused allocations do not supply accepted measurements.
        require(sig not in matched, "ambiguous session metadata")
        matched.add(sig)
        require(session["allocation"] == metadata["allocation"], "session allocation mismatch")
        correctness = read(root / (prefix + "-correctness.json"))
        verify_correctness_report(correctness)
        resumed = session["resumed"]
        calibration = read(root / (prefix + "-calibration.json" if resumed else "calibration.json"))
        if not resumed:
            require(calibration == manifest["calibration"] and correctness == read(root / "correctness.json"), "initial prerequisite copies disagree")
        def read_result(name):
            folder = root / name
            result = read(folder / "result.json")
            require(read(folder / "metadata.json") == metadata, "calibration belongs to another session")
            require(result["config"]["seed"] == manifest["seed"], "calibration seed")
            trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
            require(bool(trace) and all(row["injection_active"] == (result["config"]["condition"] == "always")
                                        for row in trace), "calibration injection coverage")
            verify_run(folder, result, trace)
            verify_instrumentation(result, trace, manifest["model_dtype"])
            return result
        reference = read(runs[0][0] / "metadata.json")
        validate_identity(manifest, metadata, reference, manifest["seed"], manifest["matrix_dtype"], manifest["model_dtype"])
        ratio = verify_calibration_report(calibration, manifest["calibration"]["chosen_size"],
                                          manifest["matrix_dtype"], read_result, resumed=resumed)
        checked.append({"session": index, "calibration_mean_ratio": ratio})
    require(matched == accepted_metadata, "accepted measurements lack session prerequisites")
    return checked
