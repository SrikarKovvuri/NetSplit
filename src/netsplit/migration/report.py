"""Charts and summary for Step 2 (measured runs + measured-profile break-even map)."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics

from .simulate import break_even_map

COLORS = {"fixed": "#6b7280", "naive": "#e08a2c", "ours": "#2563eb"}


def link_label(g):
    return "native" if g is None else f"{g:g} Gbps"


def mean_sd(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def read_jsonl(path):
    """Rows of a .jsonl file, or of its committed .jsonl.gz copy."""
    path = Path(path)
    gz = path.with_name(path.name + ".gz")
    if path.exists():
        text = path.read_text(encoding="utf-8")
    elif gz.exists():
        text = gzip.decompress(gz.read_bytes()).decode("utf-8")
    else:
        return None
    return [json.loads(line) for line in text.splitlines() if line]


def load(root):
    root = Path(root)
    profile = json.loads((root / "profile.json").read_text(encoding="utf-8"))
    return profile, read_jsonl(root / "runs.jsonl") or []


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    return pyplot


def fixed_baseline(runs):
    base = defaultdict(list)
    for r in runs:
        if r["policy"] == "fixed":
            base[(r["factor"], r["length"], r["trial"])].append(r["e2e_s"])
    return {k: statistics.mean(v) for k, v in base.items()}


def break_even_figure(profile, runs, path):
    p = plt()
    factors = sorted({float(f) for f in profile["slowdown"]})
    gbps = [10 ** (x / 20) for x in range(-30, 51)]       # 0.03 .. 316 Gbps
    tokens = [10 ** (x / 20) for x in range(20, 91)]       # 10 .. 31623 tokens
    fig, axes = p.subplots(1, len(factors), figsize=(5.2 * len(factors), 4.4), squeeze=False)
    base = fixed_baseline(runs)
    native = profile["native_move_gbps"]
    for ax, f in zip(axes[0], factors):
        grid, saved, nbytes = break_even_map(profile, f, gbps, tokens, profile["prompt_tokens"] + 32)
        ax.contourf(gbps, tokens, [[1 if v > 0 else 0 for v in row] for row in grid],
                    levels=[-.5, .5, 1.5], colors=["#fde2e2", "#dcfce7"])
        ax.contour(gbps, tokens, grid, levels=[0], colors="black", linewidths=1.2)
        ax.axvline(native, color="#374151", ls=":", lw=1)
        ax.text(native, tokens[1], " native GPU link", rotation=90, fontsize=7, va="bottom")
        for r in runs:
            if r["policy"] != "naive" or r["factor"] != f or not r["moves"]:
                continue
            fixed = base.get((r["factor"], r["length"], r["trial"]))
            if fixed is None:
                continue
            x = native if r["gbps"] is None else r["gbps"]
            win = r["e2e_s"] < fixed
            ax.scatter([x], [r["moves"][0]["tokens_left"]], marker="o" if win else "X", s=40,
                       color="#15803d" if win else "#b91c1c", edgecolor="black", linewidth=.5, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Link bandwidth (Gbps)")
        ax.set_ylabel("Tokens left when GPU A slows")
        ax.set_title(f"GPU A {f:g}x slower: saves {saved:.2f} ms/token,\ncopies {nbytes/1e6:.0f} MB "
                     f"({profile['initial_split']}->{profile['min_split']} layers on A)", fontsize=9)
    fig.suptitle("When moving layers pays off  (green: move wins; line: break-even from measured profile;\n"
                 "markers: measured runs that moved, o = beat fixed split, x = lost to fixed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    p.close(fig)


def latency_figure(runs, path, factor):
    p = plt()
    lengths = sorted({r["length"] for r in runs if r["factor"] == factor})
    links = sorted({r["gbps"] for r in runs if r["policy"] != "fixed"}, key=lambda g: -math.inf if g is None else -g)
    if not lengths or not links:
        return
    fig, axes = p.subplots(1, len(lengths), figsize=(5.5 * len(lengths), 4), squeeze=False)
    for ax, length in zip(axes[0], lengths):
        fixed = [r["e2e_s"] for r in runs if r["policy"] == "fixed" and r["factor"] == factor and r["length"] == length]
        if fixed:
            m, sd = mean_sd(fixed)
            ax.axhline(m, color=COLORS["fixed"], lw=1.5, label=f"fixed {m:.1f}s")
        for j, policy in enumerate(("naive", "ours")):
            xs, ms, sds = [], [], []
            for i, g in enumerate(links):
                v = [r["e2e_s"] for r in runs if r["policy"] == policy and r["factor"] == factor
                     and r["length"] == length and r["gbps"] == g]
                if v:
                    m, sd = mean_sd(v)
                    xs.append(i + (j - .5) * .36)
                    ms.append(m)
                    sds.append(sd)
            ax.bar(xs, ms, .34, yerr=sds, color=COLORS[policy], label=policy, capsize=2)
        ax.set_xticks(range(len(links)), [link_label(g) for g in links])
        ax.set_title(f"{length} output tokens, GPU A {factor:g}x slower", fontsize=10)
        ax.set_ylabel("End-to-end request latency (s)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    p.close(fig)


def trace_figure(runs, path, factor, gbps, length=None):
    p = plt()
    pick = {}
    if length is None:
        length = max((r["length"] for r in runs), default=None)
    for r in runs:
        if r["factor"] == factor and r["length"] == length and r["trial"] == 0 and \
                (r["policy"] == "fixed" or r["gbps"] == gbps):
            pick.setdefault(r["policy"], r)
    if not pick:
        return
    fig, ax = p.subplots(figsize=(10, 3.8))
    for policy, r in pick.items():
        ax.plot([t["step"] for t in r["trace"]], [t["itl_ms"] for t in r["trace"]], lw=.8,
                color=COLORS[policy], label=f"{policy}: {r['e2e_s']:.1f}s, {r['n_moves']} move(s)")
        for m in r["moves"]:
            ax.annotate(f"move {m['from']}->{m['to']}\n{m['pause_s']*1000:.0f} ms pause",
                        (m["step"], m["pause_s"] * 1000), fontsize=7, color=COLORS[policy])
    ax.axvline(r["onset"], color="black", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Decode step")
    ax.set_ylabel("Per-token latency (ms, log)")
    ax.set_title(f"GPU A becomes {factor:g}x slower at step {r['onset']}; link {link_label(gbps)}; "
                 f"{length} output tokens", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    p.close(fig)


def summary(profile, runs):
    groups = defaultdict(list)
    for r in runs:
        groups[(r["factor"], r["length"], r["gbps"] if r["policy"] != "fixed" else "-", r["policy"])].append(r)
    base = fixed_baseline(runs)
    h = profile["healthy"]
    lines = ["# Step 2 results", "",
             f"Model {profile['model']} ({profile['n_layers']} layers, {profile['dtype']}), batch {profile['batch']}, "
             f"GPUs {' + '.join(profile['gpu_names'])}. Start split {profile['initial_split']}/"
             f"{profile['n_layers']-profile['initial_split']}; cap {profile['max_split']} layers per GPU.", "",
             f"Healthy per-layer time: GPU A {h['a_ms']:.3f} ms, GPU B {h['b_ms']:.3f} ms; step {h['step_ms']:.2f} ms. "
             f"One layer = {profile['layer_bytes']/1e6:.1f} MB. Native move path {profile['native_move_gbps']:.1f} Gbps.", "",
             "Slowdown calibration (GPU A per-layer time ratio actually achieved): " +
             ", ".join(f"{f}x -> {v['achieved_a_ratio']:.2f}x" for f, v in profile["slowdown"].items()), "",
             "| slowdown | tokens | link | policy | n | e2e s (mean ± sd) | vs fixed | p95 ITL ms | moves | pause s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(groups, key=lambda k: (k[0], k[1], str(k[2]), k[3])):
        rs = groups[k]
        m, sd = mean_sd([r["e2e_s"] for r in rs])
        fixed = [base[(r["factor"], r["length"], r["trial"])] for r in rs if (r["factor"], r["length"], r["trial"]) in base]
        rel = f"{(m / statistics.mean(fixed) - 1) * 100:+.1f}%" if fixed else ""
        lines.append(f"| {k[0]:g}x | {k[1]} | {link_label(k[2]) if k[2] != '-' else '-'} | {k[3]} | {len(rs)} | "
                     f"{m:.2f} ± {sd:.2f} | {rel} | {statistics.mean(r['itl_p95_ms'] for r in rs):.1f} | "
                     f"{statistics.mean(r['n_moves'] for r in rs):.1f} | {statistics.mean(r['pause_s'] for r in rs):.2f} |")
    worse = [r for r in runs if r["policy"] == "ours" and (r["factor"], r["length"], r["trial"]) in base
             and r["e2e_s"] > base[(r["factor"], r["length"], r["trial"])] * 1.02]
    hashes = defaultdict(set)
    for r in runs:
        hashes[(r["length"], r["trial"])].add(r["output_sha256"])
    lines += ["", f"Ours >2% slower than fixed in {len(worse)}/{sum(r['policy']=='ours' for r in runs)} runs.",
              f"Generated tokens identical across all policies/links/slowdowns for "
              f"{sum(len(v) == 1 for v in hashes.values())}/{len(hashes)} (length, trial) groups.",
              "Link speeds below native are emulated by padding the real GPU copy to bytes/bandwidth "
              "while generation is paused. Per-token activation traffic is not emulated (split-independent)."]
    return "\n".join(lines) + "\n"


def report(root):
    root = Path(root)
    profile, runs = load(root)
    break_even_figure(profile, runs, root / "break-even.png")
    factors = sorted({r["factor"] for r in runs})
    main = 2.0 if 2.0 in factors else (factors[0] if factors else None)
    if main is not None:
        latency_figure(runs, root / "latency-by-link.png", main)
        lengths = sorted({r["length"] for r in runs})
        links = {r["gbps"] for r in runs}
        # Slide case: slowest link, shortest request (naive's copy is never repaid; ours stays).
        trace_figure(runs, root / "trace.png", main, 0.1 if 0.1 in links else 1.0,
                     lengths[0] if 0.1 in links and lengths else None)
    (root / "SUMMARY.md").write_text(summary(profile, runs), encoding="utf-8")
    print((root / "SUMMARY.md").read_text(encoding="utf-8"))


DYN_COLORS = {**COLORS, "ours-static": "#7c3aed"}


def dynamic_report(root):
    """Charts + table for scenarios where the link or the slow GPU changes mid-request."""
    root = Path(root)
    runs = read_jsonl(root / "dynamic.jsonl")
    if not runs:
        return
    names = list(dict.fromkeys(r["scenario"] for r in runs))
    policies = [p for p in ("fixed", "naive", "ours-static", "ours") if any(r["policy"] == p for r in runs)]
    p = plt()
    fig, axes = p.subplots(2, len(names), figsize=(5.2 * len(names), 6.2), squeeze=False,
                           gridspec_kw={"height_ratios": [2, 1]}, sharex="col")
    for col, name in enumerate(names):
        top, bottom = axes[0, col], axes[1, col]
        for pol in policies:
            r = next((x for x in runs if x["scenario"] == name and x["policy"] == pol and x["trial"] == 0), None)
            if r is None:
                continue
            steps = [t["step"] for t in r["trace"]]
            top.plot(steps, [t["itl_ms"] for t in r["trace"]], lw=.7, color=DYN_COLORS[pol],
                     label=f"{pol}: {r['e2e_s']:.1f}s, {r['n_moves']} move(s)")
            bottom.step(steps, [t["split"] for t in r["trace"]], where="post", color=DYN_COLORS[pol], lw=1.2)
        sc = next(x for x in runs if x["scenario"] == name)
        for s0, g in sc["link_schedule"][1:]:
            for ax in (top, bottom):
                ax.axvline(s0, color="black", ls="--", lw=.8)
            top.text(s0, .02, f" link -> {link_label(g)}", fontsize=7, rotation=90,
                     va="bottom", transform=top.get_xaxis_transform())
        top.axvspan(sc["onset"], sc.get("slow_a_until") or sc["length"], color="#fde68a", alpha=.35, lw=0)
        if sc.get("slow_b"):
            top.axvspan(*sc["slow_b"], color="#c7d2fe", alpha=.45, lw=0)
        top.set_yscale("log")
        top.set_title(f"{name}  (yellow: GPU A slow; blue: GPU B slow)", fontsize=9)
        top.set_ylabel("Per-token latency (ms, log)")
        top.legend(fontsize=7)
        bottom.set_ylabel("Layers on GPU A")
        bottom.set_xlabel("Decode step")
    fig.tight_layout()
    fig.savefig(root / "dynamic.png", dpi=160)
    p.close(fig)
    base = defaultdict(list)
    for r in runs:
        if r["policy"] == "fixed":
            base[r["scenario"]].append(r["e2e_s"])
    lines = ["# Dynamic scenarios", "",
             "`ours` re-probes the link every 32 tokens and learns from each move; `ours-static` uses "
             "the link speed measured at request start. Probe and move pauses are included in latency.", "",
             "| scenario | policy | n | e2e s | vs fixed | moves (step: from->to) | move pause s | probe s |",
             "|---|---|---|---|---|---|---|---|"]
    for name in names:
        for pol in policies:
            rs = [r for r in runs if r["scenario"] == name and r["policy"] == pol]
            if not rs:
                continue
            m, sd = mean_sd([r["e2e_s"] for r in rs])
            rel = f"{(m / statistics.mean(base[name]) - 1) * 100:+.1f}%" if base[name] else ""
            mv = "; ".join(f"{x['step']}: {x['from']}->{x['to']}" for x in rs[0]["moves"]) or "none"
            lines.append(f"| {name} | {pol} | {len(rs)} | {m:.2f} ± {sd:.2f} | {rel} | {mv} | "
                         f"{statistics.mean(r['pause_s'] for r in rs):.2f} | "
                         f"{statistics.mean(r.get('probe_s', 0) for r in rs):.2f} |")
    (root / "DYNAMIC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
