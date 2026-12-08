"""Simulation experiments over the fitted (or synthetic) cost model."""
import csv
import time

from ..benchmark import write_json
from . import costmodel, simulate
from .profile import load


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def simulate_all(profile_dir, out, seeds=5, synthetic=False):
    model = costmodel.fit(costmodel.synthetic_profile()) if synthetic else load(profile_dir)
    started = time.time()
    rows = simulate.compare(model, seeds)
    write_csv(out / "compare.csv", rows)
    print(f"policy comparison: {len(rows)} runs in {time.time() - started:.0f}s", flush=True)
    detectors = simulate.detector_study(model)
    write_csv(out / "detectors.csv", detectors)
    print(f"detector study: {len(detectors)} runs in {time.time() - started:.0f}s", flush=True)
    write_json(out / "simulation.json", {
        "synthetic": synthetic, "seeds": seeds, "cost_model": model.to_json(),
        "excess_by_policy": simulate.summarize(rows, ("policy", "detector", "scale"), "excess_ratio"),
        "regret_by_scenario": simulate.summarize(rows, ("scenario", "policy", "detector", "scale"), "regret_s"),
        "moves_by_scenario": simulate.summarize(rows, ("scenario", "policy", "detector", "scale"), "moves"),
    })
