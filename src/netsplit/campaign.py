"""Ordered experiment campaign with calibration and completeness gates."""
from dataclasses import replace
import gc
import math
from pathlib import Path
import random
import statistics

import torch

from .benchmark import RunConfig, run, write_json
from .correctness import check
from .checkpoint import cell_keys, load_checkpoint, run_key
from .runner import FixedSplit, Injector
from .workload import make_workload


def next_matrix_size(means):
    """Propose a new measurement, never infer or report an unmeasured slowdown."""
    best = min(means, key=lambda size: abs(means[size] - 1.5))
    # GEMM work scales approximately as n^3; the proposal is still measured.
    estimate = best * (0.5 / max(0.01, means[best] - 1)) ** (1 / 3)
    proposal = max(128, min(8192, round(estimate / 128) * 128))
    available = [s for s in range(128, 8193, 128) if s not in means]
    if not available:
        raise RuntimeError("All bounded calibration dimensions have been tested")
    return min(available, key=lambda s: abs(s - proposal))


class Campaign:
    def __init__(self, model, tokenizer, metadata, output, seed=1234, matrix_dtype="bfloat16", resume=False):
        self.model, self.tokenizer, self.metadata = model.cpu(), tokenizer, metadata
        self.output = Path(output)
        self.seed, self.matrix_dtype, self.resuming = seed, matrix_dtype, resume
        self.workloads = {}
        if resume:
            self.manifest, self.accepted_keys, self.counter = load_checkpoint(
                self.output, metadata, seed, matrix_dtype, str(next(model.parameters()).dtype))
            self.accepted = self.manifest["accepted_runs"]
        else:
            self.output.mkdir(parents=True, exist_ok=False)
            self.counter, self.accepted, self.accepted_keys = 0, [], set()
            self.manifest = {"status": "running", "accepted_runs": self.accepted, "failed_attempts": [],
                             "planned_splits": [14, 16, 12], "planned_batches": [1, 2, 4, 8],
                             "planned_prompt_tokens": [128, 512], "trials": 3,
                             "seed": seed, "matrix_dtype": matrix_dtype,
                             "gpu_names": metadata["gpu_names"],
                             "model_dtype": str(next(model.parameters()).dtype)}
        sessions = self.manifest.setdefault("sessions", [])
        self.session_index = len(sessions)
        sessions.append({"index": self.session_index, "resumed": resume,
                         "allocation": metadata.get("allocation", {})})
        write_json(self.output / f"session-{self.session_index:03d}-metadata.json", metadata)
        self.manifest["status"] = "running"
        self.manifest.pop("error", None)
        self.save()

    def save(self):
        pending = self.output / ".manifest.next.json"
        write_json(pending, self.manifest)
        pending.replace(self.output / "manifest.json")

    def execute(self, cfg):
        import copy
        key = cfg.batch, cfg.prompt_tokens
        if key not in self.workloads:
            self.workloads[key] = make_workload(self.tokenizer, [cfg.prompt_tokens]*cfg.batch, self.seed)
        name = f"{self.counter:04d}-{cfg.purpose}-s{cfg.split}-b{cfg.batch}-p{cfg.prompt_tokens}-{cfg.condition}-t{cfg.trial}"
        self.counter += 1
        inj = Injector(cfg.matrix_size, getattr(torch, cfg.matrix_dtype), "cuda:0")
        runner = FixedSplit(copy.deepcopy(self.model), cfg.split, injector=inj)
        try:
            result, trace = run(runner, cfg, self.workloads[key], self.metadata, self.output / name)
            return name, result, trace
        finally:
            del runner, inj
            gc.collect()
            torch.cuda.empty_cache()

    def config(self, **kwargs):
        return RunConfig(seed=self.seed, matrix_dtype=self.matrix_dtype, **kwargs)

    def calibrate(self, sizes):
        # Reference: B4, P128, split14, O128. Three pairs for every tested size.
        rows, means = [], {}
        candidates = list(dict.fromkeys(sizes))
        if not candidates or any(s < 1 or s > 8192 for s in candidates):
            raise ValueError("Calibration sizes must be in [1,8192]")
        initial_count = len(candidates)
        for index in range(initial_count + 3):
            size = candidates[index] if index < len(candidates) else next_matrix_size(means)
            if size not in candidates:
                candidates.append(size)
            for trial in range(3):
                order = ["healthy", "always"] if trial % 2 == 0 else ["always", "healthy"]
                values = {}
                for condition in order:
                    name, result, _ = self.execute(self.config(matrix_size=size, trial=trial,
                        output_tokens=128, condition=condition, purpose="calibration"))
                    values[condition] = {"path": name, "gpu0_ms": result["mean_gpu0_stage_ms"]}
                rows.append({"size": size, "trial": trial, **values,
                             "ratio": values["always"]["gpu0_ms"] / values["healthy"]["gpu0_ms"]})
                write_json(self.output / "calibration.json", {"reference": "14/14 B4 P128 O128",
                           "target_ratio": 1.5, "trials": rows})
            means[size] = statistics.mean(r["ratio"] for r in rows if r["size"] == size)
            if index >= initial_count - 1 and any(1.35 <= r <= 1.65 for r in means.values()):
                break
        chosen = min(means, key=lambda s: abs(means[s]-1.5))
        report = {"reference": "14/14 B4 P128 O128", "target_ratio": 1.5,
                  "accepted_ratio_range": [1.35, 1.65], "chosen_size": chosen,
                  "matrix_dtype": self.matrix_dtype, "mean_ratios": means, "trials": rows,
                  "refinement": "At most three measured refinements after the initial grid; max size 8192",
                  "passed": 1.35 <= means[chosen] <= 1.65}
        write_json(self.output / "calibration.json", report)
        if not report["passed"]:
            raise RuntimeError("Calibration missed 35-65% overhead after refinement; inspect calibration.json")
        self.manifest["calibration"] = report
        self.save()
        return chosen

    def recheck_calibration(self, size):
        rows = []
        for trial in range(3):
            values = {}
            order = ["healthy", "always"] if trial % 2 == 0 else ["always", "healthy"]
            for condition in order:
                name, result, _ = self.execute(self.config(matrix_size=size, trial=trial,
                    output_tokens=128, condition=condition, purpose="calibration_recheck"))
                values[condition] = {"path": name, "gpu0_ms": result["mean_gpu0_stage_ms"]}
            rows.append({"trial": trial, **values,
                         "ratio": values["always"]["gpu0_ms"] / values["healthy"]["gpu0_ms"]})
        ratio = statistics.mean(r["ratio"] for r in rows)
        result = {"frozen_size": size, "matrix_dtype": self.matrix_dtype,
                  "mean_ratio": ratio, "trials": rows, "passed": 1.35 <= ratio <= 1.65}
        write_json(self.output / f"session-{self.session_index:03d}-calibration.json", result)
        if not result["passed"]:
            raise RuntimeError("Frozen calibration does not transfer to this allocation; existing runs retained")
        return size

    def pilot_length(self, batch, prompt, size, splits):
        seconds = []
        for split in splits:
            _, r, _ = self.execute(self.config(split=split, batch=batch, prompt_tokens=prompt,
                                    output_tokens=256, matrix_size=size, purpose="pilot"))
            seconds.append(r["decode_elapsed_s"] / 255)
        # Fastest observed placement estimates minimum duration of matched runs.
        return max(256, math.ceil(55 / min(seconds)) + 1)

    def paired(self, batch, prompt, size, splits, purpose):
        length = self.pilot_length(batch, prompt, size, splits)
        for attempt in range(4):
            if length + prompt > self.model.config.max_position_embeddings:
                raise RuntimeError("Long workload exceeds context limit; cannot cover slowdown/recovery")
            group = []
            cells = [(s, c, t) for t in range(3) for s in splits
                     for c in ("healthy", "brief", "sustained")]
            random.Random(self.seed + batch + prompt + attempt).shuffle(cells)
            for split, condition, trial in cells:
                name, result, trace = self.execute(self.config(split=split, batch=batch,
                    prompt_tokens=prompt, output_tokens=length, condition=condition,
                    matrix_size=size, trial=trial, purpose=purpose))
                group.append((name, result, trace))
            complete = all(r["coverage"]["complete"] and r["decode_elapsed_s"] >= 45
                           for _, r, _ in group)
            if complete:
                checks = inspect_pairs(group)
                write_json(self.output / f"trace-check-{purpose}-b{batch}-p{prompt}.json", checks)
                if not checks["passed"]:
                    raise RuntimeError("Paired trace/output validation failed; inspect trace-check JSON before sweep")
                self.accepted.extend(name for name, _, _ in group)
                self.accepted_keys.update(run_key(r["config"]) for _, r, _ in group)
                self.save()
                return group
            self.manifest["failed_attempts"].append({"batch": batch, "prompt": prompt,
                "output_tokens": length, "runs": [name for name, _, _ in group],
                "reason": "At least one incomplete duration/recovery. Entire matched group rerun."})
            self.save()
            length *= 2
        raise RuntimeError("No complete paired workload after four length attempts")

    def run(self, mode, sizes, max_cells=None):
        if (self.resuming or max_cells is not None) and mode != "sweep":
            raise ValueError("Resume and cell limits require sweep mode")
        if max_cells is not None and max_cells < 1:
            raise ValueError("max_cells must be positive")
        size = self.manifest["calibration"]["chosen_size"] if self.resuming else sizes[0]
        try:
            # Required first healthy 14/14 run, then all-placement correctness.
            self.execute(self.config(matrix_size=size, output_tokens=32, purpose="smoke"))
            correctness = check(self.model, {
                "equal": make_workload(self.tokenizer, [32]*4, self.seed),
                "left_padded": make_workload(self.tokenizer, [13, 24, 37, 49], self.seed)},
                devices=("cuda:0", "cuda:1"), matrix_size=max(size, 2048),
                matrix_dtype=getattr(torch, self.matrix_dtype), steps=8)
            write_json(self.output / f"session-{self.session_index:03d}-correctness.json", correctness)
            if not self.resuming:
                write_json(self.output / "correctness.json", correctness)
            if mode == "smoke":
                self.manifest["status"] = "smoke_complete"
                self.save()
                return
            if self.resuming:
                size = self.recheck_calibration(size)
            else:
                size = self.calibrate(sizes)
                # One full paired workload must pass before expansion.
                preview = self.paired(4, 128, size, [14], "preview")
                from .report import hardware_label, trace_figure
                trace_figure([(self.output / n, r, t) for n, r, t in preview],
                             self.output / "preview-traces.png", hardware_label(self.manifest))
            if mode == "sweep":
                completed_here = 0
                for batch in (1, 2, 4, 8):
                    for prompt in (128, 512):
                        healthy_keys = cell_keys(batch, prompt, "healthy_baseline")
                        timed_keys = cell_keys(batch, prompt, "timed_sweep")
                        if (healthy_keys | timed_keys) <= self.accepted_keys:
                            continue
                        if max_cells is not None and completed_here >= max_cells:
                            self.manifest["status"] = "sweep_partial"
                            self.save()
                            return
                        cells = [(s, t) for s in (14, 16, 12) for t in range(3)]
                        random.Random(self.seed + batch + prompt).shuffle(cells)
                        for split, trial in cells:
                            cfg = self.config(split=split, batch=batch, prompt_tokens=prompt,
                                matrix_size=size, trial=trial, purpose="healthy_baseline")
                            key = ("healthy_baseline", batch, prompt, split, "healthy", trial)
                            if key in self.accepted_keys:
                                continue
                            name, _, _ = self.execute(cfg)
                            self.accepted.append(name)
                            self.accepted_keys.add(key)
                            self.save()
                        if not timed_keys <= self.accepted_keys:
                            self.paired(batch, prompt, size, [14, 16, 12], "timed_sweep")
                        completed_here += 1
            self.manifest["status"] = mode + "_complete"
            self.save()
        except Exception as e:
            self.manifest["status"], self.manifest["error"] = "failed", str(e)
            self.save()
            raise


def inspect_pairs(group):
    """Match equal decode indices (same context) to isolate injected compute."""
    results = []
    for name, r, trace in group:
        if r["config"]["condition"] == "healthy":
            continue
        cfg = r["config"]
        _, healthy, ht = next(x for x in group if x[1]["config"]["condition"] == "healthy"
            and x[1]["config"]["split"] == cfg["split"] and x[1]["config"]["trial"] == cfg["trial"])
        active = [i for i, row in enumerate(trace) if row["injection_active"]]
        recovery = [i for i, row in enumerate(trace)
                    if row["host_step_start_s"] >= r["coverage"]["actual_last_injection_s"] + 1]
        normal_before = [i for i, row in enumerate(trace) if 1 <= row["host_step_start_s"] <= 9]
        def ratio(indices, key):
            return statistics.mean(trace[i][key] for i in indices) / statistics.mean(ht[i][key] for i in indices)
        same_tokens = r["output_sha256"] == healthy["output_sha256"]
        g0 = ratio(active, "gpu0_stage_ms")
        recovery_ratio = ratio(recovery, "gpu0_stage_ms")
        before_ratio = ratio(normal_before, "gpu0_stage_ms")
        # Wall gate is quantized by one delivered-token step, plus host/event anchor bracket.
        max_step_s = max(row["per_request_itl_ms"][0] for row in trace) / 1000
        nominal_end = 10 + {"brief": 1, "sustained": 30}[cfg["condition"]]
        start, end = r["coverage"]["actual_first_injection_s"], r["coverage"]["actual_last_injection_s"]
        window_ok = 10 - .01 <= start <= 10 + 2*max_step_s + .05 and abs(end-nominal_end) <= 2*max_step_s + .05
        item = {"run": name, "output_identical": same_tokens, "gpu0_active_vs_matched_healthy": g0,
                "gpu1_active_vs_matched_healthy": ratio(active, "gpu1_stage_ms"),
                "gpu0_before_vs_matched_healthy": before_ratio,
                "gpu0_recovery_vs_matched_healthy": recovery_ratio,
                "actual_window_ok": window_ok,
                "passed": same_tokens and g0 > 1.05 and .8 < before_ratio < 1.2
                          and .8 < recovery_ratio < 1.2 and window_ok}
        results.append(item)
    return {"passed": all(r["passed"] for r in results), "checks": results,
            "gate_note": "Reject >20% before/recovery drift or <=5% injection effect; inspect raw traces."}
