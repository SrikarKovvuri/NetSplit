"""Figures and summary tables for Step 2 from profile, simulation and live results."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..benchmark import write_json  # noqa: E402
from . import costmodel, simulate  # noqa: E402
from .costmodel import LAYERS, CostModel, layers_on  # noqa: E402

COLORS = {"static-14": "#888888", "static-balanced": "#bbbbbb", "greedy": "#d62728", "petals-gate": "#ff9896",
          "myopic": "#9467bd", "forecast-w5": "#1f77b4", "forecast-w5-m2": "#aec7e8", "breakeven": "#2ca02c",
          "breakeven-m2": "#98df8a", "hysteresis": "#ff7f0e", "lambda-0.5": "#17becf", "randomized": "#8c564b"}
LEVEL_STYLE = {"none": "-", "mild": "--", "strong": ":"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    return name


def condition_label(r):
    parts = [f"gpu{g} {lvl}" for g, lvl in enumerate(r["contend"]) if lvl != "none"]
    if r["alpha_ms"]:
        parts.append(f"alpha {r['alpha_ms']:g} ms")
    return ", ".join(parts) or "healthy"


def profile_figures(profile_dir, out):
    prof = read_json(profile_dir / "profile.json")
    model = costmodel.fit(prof)
    figs = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for g, ax in enumerate(axes):
        for level, style in LEVEL_STYLE.items():
            pts = [(layers_on(r["k"])[g], r["decode"][f"gpu{g}_stage_ms"]) for r in prof["records"]
                   if r["alpha_ms"] == 0 and r["contend"][g] == level and r["contend"][1 - g] == "none"
                   and layers_on(r["k"])[g] > 0]
            if not pts:
                continue
            ax.scatter(*zip(*pts), s=12, alpha=0.6)
            xs = range(1, LAYERS + 1)
            ax.plot(xs, [model.stage_ms("decode", g, n, level) for n in xs], style, label=f"{level} fit")
        ax.set_title(f"GPU {g} decode stage time")
        ax.set_xlabel("layers on this GPU")
        ax.legend()
    axes[0].set_ylabel("ms per decode step")
    figs.append(save(fig, out, "stage_fit.png"))

    by_cond = defaultdict(lambda: defaultdict(list))
    for r in prof["records"]:
        by_cond[(tuple(r["contend"]), r["alpha_ms"])][r["k"]].append(r["latency_s"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, ((contend, alpha), ks) in enumerate(sorted(by_cond.items())):
        xs = sorted(ks)
        line, = ax.plot(xs, [statistics.fmean(ks[k]) for k in xs], "o", ms=4,
                        label=condition_label({"contend": contend, "alpha_ms": alpha}))
        grid = range(LAYERS + 1)
        cond = {"contend": list(contend), "alpha_ms": alpha}
        ax.plot(grid, [model.true_epoch_s(k, cond) for k in grid], "-", color=line.get_color(), lw=1)
    ax.set_xlabel("split k (layers on GPU 0)")
    ax.set_ylabel("request latency (s)")
    ax.set_title("Measured (dots) vs cost model (lines)")
    ax.legend(fontsize=7)
    figs.append(save(fig, out, "latency_vs_split.png"))

    moves = prof.get("moves", [])
    if moves:
        fig, ax = plt.subplots(figsize=(6, 4))
        for with_kv, marker in ((False, "o"), (True, "s")):
            pts = [(m.get("layers", abs(m["from"] - m["to"])), m["seconds"] * 1000) for m in moves
                   if bool(m.get("with_kv")) == with_kv]
            if pts:
                ax.scatter(*zip(*pts), marker=marker, label="weights + KV" if with_kv else "weights only")
        xs = range(0, LAYERS + 1)
        ax.plot(xs, [model.move_s(0, n) * 1000 for n in xs], "k-", lw=1, label="fit c0 + bytes/B")
        ax.set_xlabel("layers moved")
        ax.set_ylabel("migration time (ms)")
        ax.legend()
        figs.append(save(fig, out, "migration_cost.png"))
    return figs, model


def simulation_figures(sim_dir, out):
    rows = read_csv(sim_dir / "compare.csv")
    figs = []
    policies = [p for p in COLORS if any(r["policy"] == p for r in rows)]
    scales = sorted({float(r["scale"]) for r in rows})
    regret = defaultdict(list)
    for r in rows:
        regret[(r["policy"], r["detector"], float(r["scale"]))].append(float(r["regret_s"]) / float(r["oracle_s"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in policies:
        ys = [100 * statistics.fmean(regret[(p, "cusum", s)]) for s in scales]
        ax.plot(scales, ys, "o-", color=COLORS[p], label=p, ms=3)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("migration cost scale (x measured C)")
    ax.set_ylabel("regret vs offline oracle (% of oracle time)")
    ax.set_title("Which rule wins as moves get expensive")
    ax.legend(fontsize=7, ncol=2)
    figs.append(save(fig, out, "regret_vs_migration_cost.png"))

    for scale in (1.0, 100.0):
        if scale not in scales:
            continue
        scen = sorted({r["scenario"] for r in rows})
        data = defaultdict(list)
        for r in rows:
            if float(r["scale"]) == scale and r["detector"] == "cusum":
                data[(r["scenario"], r["policy"])].append(100 * float(r["regret_s"]) / float(r["oracle_s"]))
        fig, ax = plt.subplots(figsize=(11, 4))
        width = 0.8 / len(policies)
        for i, p in enumerate(policies):
            ax.bar([j + i * width for j in range(len(scen))], [statistics.fmean(data[(s, p)]) for s in scen],
                   width, color=COLORS[p], label=p)
        ax.set_xticks([j + 0.4 for j in range(len(scen))], scen, rotation=20, fontsize=8)
        ax.set_ylabel("regret (% of oracle time)")
        ax.set_title(f"Regret by scenario, migration cost x{scale:g}")
        ax.legend(fontsize=6, ncol=4)
        figs.append(save(fig, out, f"regret_by_scenario_x{scale:g}.png"))

    det_path = sim_dir / "detectors.csv"
    if det_path.exists():
        det = read_csv(det_path)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        groups = defaultdict(list)
        for r in det:
            groups[(r["detector"], r["noise_scale"])].append(r)
        table = []
        for (name, noise), rs in sorted(groups.items()):
            delays = [float(r["mean_delay"]) for r in rs if r.get("mean_delay") and not math.isnan(float(r["mean_delay"]))]
            healthy = [r for r in rs if r["scenario"].startswith("healthy")]
            fp = sum(int(r["fp"] or 0) for r in rs if r.get("fp"))
            fn = sum(int(r["fn"] or 0) for r in rs if r.get("fn"))
            tp = sum(int(r["tp"] or 0) for r in rs if r.get("tp"))
            epochs = sum(240 for _ in healthy)
            table.append({"detector": name, "noise_scale": float(noise),
                          "regret_s": statistics.fmean(float(r["regret_s"]) for r in rs),
                          "moves": statistics.fmean(float(r["moves"]) for r in rs),
                          "mean_delay": statistics.fmean(delays) if delays else None,
                          "false_alarms": fp, "missed": fn, "detected": tp,
                          "healthy_false_alarms_per_100": (100 * sum(int(r["fp"] or 0) for r in healthy if r.get("fp"))
                                                           / epochs) if epochs and healthy[0].get("fp") else None})
        for ax, noise in zip(axes, sorted({t["noise_scale"] for t in table})):
            for t in table:
                if t["noise_scale"] == noise:
                    ax.bar(t["detector"], t["regret_s"])
            ax.set_title(f"breakeven + detector, noise x{noise:g}")
            ax.set_ylabel("mean regret (s)")
        figs.append(save(fig, out, "detectors.png"))
        write_json(out / "detector-table.json", table)
    return figs


def live_figures(live_dirs, model, out):
    runs, controllers = [], {}
    for d in live_dirs:
        used = Path(d) / "costmodel.json"
        for path in sorted(Path(d).glob("live-*-*.json")):
            if path.name != "live-summary.json":
                run = read_json(path)
                run["_dir"] = str(d)
                runs.append(run)
        controllers[str(d)] = CostModel.from_json(read_json(used)) if used.exists() else None
    figs, summary, validation = [], [], []
    by_scen = defaultdict(list)
    for run in runs:
        by_scen[(run["_dir"], run["scenario"])].append(run)

    def charged(r):
        """Per-request seconds including between-request moves (mid-request moves are in latency)."""
        return [row["latency_s"] + sum(m["seconds"] for m in row["moves"] if m["when"] != "mid") for row in r["rows"]]

    for (run_dir, scen), rs in sorted(by_scen.items()):
        version = Path(run_dir).name
        fig, (ax, axc, axk) = plt.subplots(3, 1, figsize=(9, 7), sharex=True, height_ratios=[2, 1.3, 1])
        spec = rs[0]["scenario_spec"]
        for t, c in enumerate(spec["epochs"]):
            stressed = any(lvl != "none" for lvl in c["contend"]) or c["alpha_ms"] > 0
            if stressed:
                ax.axvspan(t - 0.5, t + 0.5, color="#f4cccc", lw=0)
            if c["cap"] != spec["epochs"][0]["cap"]:
                axk.axvspan(t - 0.5, t + 0.5, color="#d9ead3", lw=0)
        static = next((r for r in rs if r["policy"] == "static-14"), None)
        base = charged(static) if static else None
        for r in sorted(rs, key=lambda r: r["policy"]):
            color = COLORS.get(r["policy"])
            ax.plot([row["latency_s"] for row in r["rows"]], "-", color=color, label=r["policy"], lw=1.2)
            if base:
                diff, total = [], 0.0
                for mine, ref in zip(charged(r), base):
                    total += mine - ref
                    diff.append(total)
                axc.plot(diff, "-", color=color, lw=1.2)
            axk.step(range(len(r["rows"])), [row["k"] for row in r["rows"]], where="mid", color=color, lw=1.2)
            summary.append({"version": version, "scenario": scen, "policy": r["policy"], "total_s": r["total_s"],
                            "moves": r["moves"],
                            "vs_static_pct": (100 * (r["total_s"] / static["total_s"] - 1) if static else None)})
            if spec.get("interval") is None and model is not None:
                pred, _, _ = simulate.replay(model, spec, r["policy"], scale=r.get("scale", 1.0),
                                             controller_model=controllers.get(r["_dir"]))
                validation.append({"version": version, "scenario": scen, "policy": r["policy"],
                                   "live_s": r["total_s"], "simulated_s": pred["expected_s"],
                                   "live_moves": r["moves"], "simulated_moves": pred["moves"]})
        ax.set_ylabel("request latency (s)")
        ax.set_title(f"Live ({version}): {scen}\nred = slowed GPU or added delay; green = changed memory cap",
                     fontsize=10)
        ax.legend(fontsize=7, ncol=3)
        axc.axhline(0, color="k", lw=0.5)
        axc.set_ylabel("cumulative s vs\nstatic-14 (incl. moves)", fontsize=8)
        axk.set_ylabel("split k")
        axk.set_xlabel("request")
        axk.set_ylim(-1, LAYERS + 1)
        figs.append(save(fig, out, f"live_{scen}.png" if len(live_dirs) == 1 else f"live_{version}_{scen}.png"))
    if validation:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        markers = dict(zip(sorted({v["version"] for v in validation}), "osD^"))
        for version, marker in markers.items():
            vs = [v for v in validation if v["version"] == version]
            ax.scatter([v["simulated_s"] for v in vs], [v["live_s"] for v in vs], marker=marker,
                       c=[COLORS.get(v["policy"], "k") for v in vs])
            ax.scatter([], [], marker=marker, c="k", label=version)
        xs = [v["simulated_s"] for v in validation]
        ys = [v["live_s"] for v in validation]
        lo, hi = min(xs + ys), max(xs + ys)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("simulator prediction (s)")
        ax.set_ylabel("live measurement (s)")
        ax.set_title("Simulator vs live totals (color = policy)")
        ax.legend(fontsize=8)
        figs.append(save(fig, out, "sim_vs_live.png"))
    return figs, summary, validation


def report(out, profile_dir=None, sim_dir=None, live_dirs=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    figs, model, result = [], None, {}
    if profile_dir:
        f, model = profile_figures(Path(profile_dir), out)
        figs += f
        write_json(out / "costmodel.json", model.to_json())
        acc = costmodel.accuracy(read_json(Path(profile_dir) / "profile.json"))
        result["cost_model_accuracy"] = {key: v for key, v in acc.items() if key != "rows"}
        first = Path(profile_dir) / "accuracy.json"
        if first.exists():
            result["cost_model_accuracy_v1"] = {key: v for key, v in read_json(first).items() if key != "rows"}
    if sim_dir:
        figs += simulation_figures(Path(sim_dir), out)
    if live_dirs:
        f, summary, validation = live_figures(live_dirs, model, out)
        figs += f
        result["live_summary"] = summary
        result["sim_vs_live"] = validation
    result["figures"] = figs
    write_json(out / "report.json", result)
    print("\n".join(figs))
