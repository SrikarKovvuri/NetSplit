"""Generate scientific PNGs and summaries from accepted actual two-GPU runs."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
from .benchmark import write_json


def stats(values):
    return {"mean": statistics.mean(values), "stdev": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values), "values": values}


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def load_runs(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    runs = []
    for name in manifest["accepted_runs"]:
        folder = root / name
        r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if not r["actual_two_gpu_run"] or not r["coverage"]["complete"]:
            raise ValueError("Only complete actual two-GPU runs can be reported")
        trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        runs.append((folder, r, trace))
    return manifest, runs


def hardware_label(manifest):
    names = manifest.get("gpu_names", [])
    label = (f"{len(names)} x {names[0]}" if names and len(set(names)) == 1
             else " + ".join(names) if names else "GPU model not recorded")
    if manifest.get("model_dtype"):
        label += "; weights=" + manifest["model_dtype"].removeprefix("torch.")
    return label


def trace_figure(runs, path, hardware="GPU model not recorded"):
    chosen = {}
    for _, r, trace in runs:
        c = r["config"]
        if c["split"] == 14 and c["condition"] in ("brief", "sustained") and c["trial"] == 0:
            chosen.setdefault(c["condition"], (r, trace))
    if set(chosen) != {"brief", "sustained"}:
        raise ValueError("Both representative slowdown traces are required")
    plt = pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col")
    for col, condition in enumerate(("brief", "sustained")):
        r, trace = chosen[condition]
        x = [t["host_delivery_s"] for t in trace]
        for key, label in (("gpu0_stage_ms", "GPU 0 transformer stage"), ("gpu1_stage_ms", "GPU 1 own compute")):
            axes[0, col].plot(x, [t[key] for t in trace], label=label, lw=.8)
        axes[1, col].plot(x, [t["per_request_itl_ms"][0] for t in trace], label="Per-request token interval", lw=.8)
        axes[1, col].plot(x, [t["batch_step_ms"] for t in trace], label="Batch step latency", lw=.7, alpha=.7)
        for ax in axes[:, col]:
            ax.axvspan(10, 11 if condition == "brief" else 40, color="orange", alpha=.15, label="Requested injection")
            for key in ("actual_first_injection_s", "actual_last_injection_s"):
                ax.axvline(r["coverage"][key], color="red", linestyle=":", lw=.8)
            ax.set_ylabel("Milliseconds")
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        c = r["config"]
        axes[0, col].set_title(f"{condition}: 14/14, B{c['batch']}, P{c['prompt_tokens']}, trial 0")
        axes[1, col].set_xlabel("Seconds after decode starts")
    fig.suptitle(f"{hardware}\nGPU 1 stage excludes upstream waiting")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def counterpart(runs, cfg, condition, split):
    return next((x for x in runs if x[1]["config"]["condition"] == condition
        and x[1]["config"]["split"] == split and all(x[1]["config"][k] == cfg[k]
        for k in ("purpose", "batch", "prompt_tokens", "trial", "output_tokens"))), None)



def active_comparison(runs):
    """Compare all splits at identical cached contexts during active injection."""
    cells = defaultdict(dict)
    for _, r, trace in runs:
        c = r["config"]
        if c["purpose"] == "timed_sweep" and c["condition"] == "sustained":
            cells[(c["batch"], c["prompt_tokens"], c["trial"])][c["split"]] = (r, trace)
    rows = []
    for (batch, prompt, trial), placements in sorted(cells.items()):
        if set(placements) != {12, 14, 16}:
            continue
        assert len({r["workload_sha256"] for r, _ in placements.values()}) == 1
        assert len({r["output_sha256"] for r, _ in placements.values()}) == 1
        assert len({len(t) for _, t in placements.values()}) == 1
        common = set.intersection(*(set(i for i, row in enumerate(t) if row["injection_active"])
                                    for _, t in placements.values()))
        if not common:
            continue
        for split, (_, trace) in placements.items():
            rows.append({"batch": batch, "prompt_tokens": prompt, "trial": trial, "split": split,
                         "matched_steps": len(common),
                         "mean_batch_step_ms": statistics.mean(trace[i]["batch_step_ms"] for i in common)})
    groups = defaultdict(list)
    for r in rows:
        groups[(r["batch"], r["prompt_tokens"], r["split"])].append(r["mean_batch_step_ms"])
    return {"trials": rows, "summary": [{"batch": k[0], "prompt_tokens": k[1], "split": k[2],
                                       "batch_step_ms": stats(v)} for k, v in sorted(groups.items())]}

def report(root):
    root = Path(root)
    manifest, runs = load_runs(root)
    hardware = hardware_label(manifest)
    if not runs:
        raise ValueError("No accepted measured runs; no benchmark numbers or figures")
    metadata_path = runs[0][0] / "metadata.json"
    if metadata_path.exists():
        from .checkpoint import pair_link
        hardware += "; pair link=" + pair_link(json.loads(metadata_path.read_text(encoding="utf-8")))
    grouped = defaultdict(list)
    for _, r, _ in runs:
        c = r["config"]
        grouped[(c["purpose"], c["batch"], c["prompt_tokens"], c["split"], c["condition"])].append(r["decode_tokens_per_second"])
    summary = [{"purpose": k[0], "batch": k[1], "prompt_tokens": k[2], "split": k[3],
                "condition": k[4], "decode_tokens_per_second": stats(v)} for k, v in sorted(grouped.items())]
    write_json(root / "summary.json", summary)
    display = [x for x in summary if x["purpose"] == "timed_sweep"] or [x for x in summary if x["purpose"] == "preview"]
    cells = sorted({(x["batch"], x["prompt_tokens"]) for x in display})
    if not cells:
        raise ValueError("No accepted paired workloads yet")
    plt = pyplot()
    columns = 2 if len(cells) >= 4 else 1
    rows = (len(cells) + columns - 1) // columns
    size = (13, rows * 2.8 + 1) if columns == 2 else (8, max(4, rows * 2.6))
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    for unused in axes.ravel()[len(cells):]:
        unused.set_visible(False)
    for ax, (b, p) in zip(axes.flat, cells):
        for condition in ("healthy", "sustained"):
            rows = sorted((x for x in display if (x["batch"], x["prompt_tokens"], x["condition"]) == (b, p, condition)), key=lambda x: x["split"])
            ax.errorbar([r["split"] for r in rows], [r["decode_tokens_per_second"]["mean"] for r in rows],
                        yerr=[r["decode_tokens_per_second"]["stdev"] or 0 for r in rows], marker="o", capsize=4, label=condition)
        ax.set_xticks([12, 14, 16], ["12/16", "14/14", "16/12"])
        ax.set_xlabel("Layer split (GPU 0 / GPU 1)")
        ax.set_title(f"B={b}, prompt={p} tokens")
        ax.set_ylabel("Decode tokens/s")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle(f"{hardware}\nWhole-decode throughput: mean ± sample SD\nHealthy and sustained use matched output lengths", fontsize=11)
    fig.tight_layout()
    fig.savefig(root / "throughput-by-split.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    trace_figure(runs, root / "slowdown-recovery.png", hardware)
    active_report = active_comparison(runs)
    write_json(root / "active-placement-comparison.json", active_report)
    savings, effects = [], []
    for folder, r, trace in runs:
        c = r["config"]
        if c["condition"] not in ("brief", "sustained"):
            continue
        healthy = counterpart(runs, c, "healthy", c["split"])
        if healthy:
            active = [i for i, row in enumerate(trace) if row["injection_active"]]
            effects.append({"run": folder.name, **{k: c[k] for k in ("purpose", "batch", "prompt_tokens", "split", "condition", "trial")},
                **{f"gpu{gpu}_ratio_to_matched_healthy": statistics.mean(trace[i][f"gpu{gpu}_stage_ms"] for i in active) /
                    statistics.mean(healthy[2][i][f"gpu{gpu}_stage_ms"] for i in active) for gpu in (0, 1)}})
        if (c["purpose"], c["split"], c["condition"]) != ("timed_sweep", 14, "sustained"):
            continue
        other = counterpart(runs, c, "sustained", 12)
        if other:
            _, b, tb = other
            assert r["workload_sha256"] == b["workload_sha256"]
            assert r["output_sha256"] == b["output_sha256"]
            common = [i for i in range(len(trace)) if trace[i]["injection_active"] and tb[i]["injection_active"]]
            if common:
                savings.append({"batch": c["batch"], "prompt_tokens": c["prompt_tokens"], "trial": c["trial"],
                    "matched_active_steps": len(common),
                    "batch_step_ms_saved_14_to_12": statistics.mean(trace[i]["batch_step_ms"]-tb[i]["batch_step_ms"] for i in common),
                    "gpu0_ms_saved": statistics.mean(trace[i]["gpu0_stage_ms"]-tb[i]["gpu0_stage_ms"] for i in common),
                    "gpu1_ms_added": statistics.mean(tb[i]["gpu1_stage_ms"]-trace[i]["gpu1_stage_ms"] for i in common),
                    "layers13_14_gpu0_ms": statistics.mean(trace[i]["layers_13_14_ms"] for i in common),
                    "layers13_14_gpu1_ms": statistics.mean(tb[i]["layers_13_14_ms"] for i in common)})
    write_json(root / "placement-savings.json", savings)
    write_json(root / "slowdown-effects.json", effects)
    # Preview and sweep can share B/P/split/trial while using different output
    # lengths. Keep their ratios separate in the publication-safe aggregate.
    effect_groups = defaultdict(list)
    fields = ("purpose", "batch", "prompt_tokens", "split", "condition")
    for effect in effects:
        effect_groups[tuple(effect[k] for k in fields)].append(effect)
    effect_summary = [{**dict(zip(fields, key)), **{
        f"gpu{gpu}_active_stage_ratio": stats([r[f"gpu{gpu}_ratio_to_matched_healthy"] for r in group])
        for gpu in (0, 1)}} for key, group in sorted(effect_groups.items())]
    write_json(root / "slowdown-effects-summary.json", effect_summary)
    expected = {(purpose, b, p, s, condition) for b in (1, 2, 4, 8) for p in (128, 512)
        for s in (12, 14, 16) for purpose, conditions in
        (("healthy_baseline", ["healthy"]), ("timed_sweep", ["healthy", "brief", "sustained"]))
        for condition in conditions}
    missing = [{"purpose": k[0], "batch": k[1], "prompt_tokens": k[2], "split": k[3], "condition": k[4],
                "completed_trials": len(grouped.get(k, []))}
               for k in sorted(expected) if len(grouped.get(k, [])) < 3]
    write_json(root / "gaps.json", missing)
    counts = {purpose: sum(r["config"]["purpose"] == purpose for _, r, _ in runs)
              for purpose in ("healthy_baseline", "timed_sweep", "preview")}
    lines = ["# NetSplit Step 1 measured results", "", f"Hardware: {hardware}.", "",
        f"Campaign: {manifest['status']}. Accepted runs: {len(runs)}. Incomplete configurations: {len(missing)}.",
        f"Accepted trials: A {counts['healthy_baseline']}/72; B {counts['timed_sweep']}/216; preview {counts['preview']}/9.",
        "All included timings are actual two-GPU Slurm runs. Variation is sample SD across trials.", "",
        "![Matched throughput](throughput-by-split.png)", "", "![Recovery](slowdown-recovery.png)", "",
        "Winners use whole-decode throughput, including pre-slowdown and recovery. Active-window effects are separate.", ""]
    for b, p in cells:
        for condition in ("healthy", "sustained"):
            rows = [x for x in display if (x["batch"], x["prompt_tokens"], x["condition"]) == (b, p, condition)]
            if len(rows) != 3 or any(r["decode_tokens_per_second"]["n"] < 3 for r in rows):
                lines.append(f"- B{b}, P{p}, {condition}: split winner unavailable (comparison incomplete).")
                continue
            winner = max(rows, key=lambda x: x["decode_tokens_per_second"]["mean"])
            st = winner["decode_tokens_per_second"]
            lines.append(f"- B{b}, P{p}, {condition}: {winner['split']}/{28-winner['split']} has the highest mean, "
                         f"{st['mean']:.2f} ± {st['stdev']:.2f} tokens/s.")
    lines += ["", "Healthy short-workload winners (256 output tokens):", ""]
    healthy_cells = sorted({(x["batch"], x["prompt_tokens"]) for x in summary if x["purpose"] == "healthy_baseline"})
    for b, p in healthy_cells:
        candidates = [x for x in summary if x["purpose"] == "healthy_baseline" and
                      (x["batch"], x["prompt_tokens"]) == (b, p)]
        if len(candidates) == 3 and all(x["decode_tokens_per_second"]["n"] >= 3 for x in candidates):
            winner = max(candidates, key=lambda x: x["decode_tokens_per_second"]["mean"])
            lines.append(f"- B{b}, P{p}: {winner['split']}/{28-winner['split']} has the highest mean healthy throughput.")
    lines += ["", "During-slowdown winners, matched active cache positions across ALL three splits:", ""]
    active_cells = sorted({(x["batch"], x["prompt_tokens"]) for x in active_report["summary"]})
    for b, p in active_cells:
        candidates = [x for x in active_report["summary"] if (x["batch"], x["prompt_tokens"]) == (b, p)]
        if len(candidates) == 3 and all(x["batch_step_ms"]["n"] >= 3 for x in candidates):
            winner = min(candidates, key=lambda x: x["batch_step_ms"]["mean"])
            st = winner["batch_step_ms"]
            lines.append(f"- B{b}, P{p}: {winner['split']}/{28-winner['split']}, "
                         f"{st['mean']:.3f} ± {st['stdev']:.3f} ms per batch step during slowdown.")
    if not active_cells:
        lines.append("Unavailable: three-placement sustained comparisons have not completed.")
    lines += ["", "Potential savings when already using 12/16 (same active decode indices in both placements):", ""]
    for b, p in sorted({(s["batch"], s["prompt_tokens"]) for s in savings}):
        st = stats([s["batch_step_ms_saved_14_to_12"] for s in savings if (s["batch"], s["prompt_tokens"]) == (b, p)])
        lines.append(f"- B{b}, P{p}: {st['mean']:.3f} ms saved per batch step; SD={st['stdev']}; n={st['n']}.")
    if not savings:
        lines.append("Unavailable until paired 12/16 and 14/14 sustained trials are complete.")
    lines += ["", "Overlapping variation does not establish a reliable winner. No migration cost is measured.",
              "Layer-group timings include injected work on the current owner. See gaps.json for missing cells."]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
