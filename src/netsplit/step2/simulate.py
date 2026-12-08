"""Trace-driven comparison of repartitioning rules against an offline oracle.

The fitted cost model is the ground truth: each epoch's true cost comes from
the scenario's condition, observations carry the profile's measured noise,
and the controller sees only the GPUs its placement uses. Policies decide at
the end of an epoch for the next one; forced moves happen at the start of an
epoch whose memory cap excludes the current split. The oracle knows every
epoch's condition and solves V_t(k) = c_t(k) + min_j [V_{t-1}(j) + C(j, k)].
"""
import math
import random
import statistics

from . import conditions
from .costmodel import LAYERS, is_split, layers_on
from .detect import DETECTORS
from .placement import feasible
from .policies import Controller, make_policy

DEFAULT_POLICIES = ("static-14", "static-balanced", "greedy", "petals-gate", "myopic", "forecast-w5",
                    "forecast-w5-m2", "breakeven", "breakeven-m2", "hysteresis", "lambda-0.5", "randomized")


def cost_table(model, scenario, steps=None):
    return [[model.true_epoch_s(k, c, steps) if feasible(k, c["cap"]) else math.inf
             for k in range(LAYERS + 1)] for c in scenario["epochs"]]


def oracle(model, table, k0=14, scale=1.0):
    """Minimum total cost and split path over the whole timeline, including migrations."""
    states = range(LAYERS + 1)
    move = [[model.move_s(i, j, scale) for j in states] for i in states]
    values = [table[0][k] + move[k0][k] for k in states]
    back = []
    for row in table[1:]:
        prev, choice = values, []
        values = []
        for k in states:
            j = min(states, key=lambda j: prev[j] + move[j][k])
            choice.append(j)
            values.append(row[k] + prev[j] + move[j][k])
        back.append(choice)
    k = min(states, key=lambda s: values[s])
    total, path = values[k], [k]
    for choice in reversed(back):
        k = choice[k]
        path.append(k)
    return total, path[::-1]


def run(model, scenario, policy, detector="cusum", k0=14, scale=1.0, seed=0, oracle_detector=False,
        steps=None, noise_scale=1.0, table=None, controller_model=None):
    """Simulate one policy; returns summary metrics and the per-epoch trace.
    `model` is the ground truth; the controller may use a different model."""
    rng = random.Random(seed)
    noise = model.p.get("noise", {})
    cv_req, cv_stage = noise.get("request_cv", 0.01) * noise_scale, noise.get("stage_cv", 0.01) * noise_scale

    def jitter(cv):
        return math.exp(rng.gauss(0, cv)) if cv > 0 else 1.0

    table = table or cost_table(model, scenario, steps)
    ctl = Controller(controller_model or model, make_policy(policy, seed), detector, steps, scale, k0,
                     noise_scale or 1.0)
    k, expected, sampled, moves, trace = k0, 0.0, 0.0, [], []

    def move(t, target, forced):
        nonlocal k, expected, sampled
        c = model.move_s(k, target, scale)
        actual = c * jitter(cv_req)
        expected += c
        sampled += actual
        ctl.observe_move(k, target, actual)
        moves.append({"epoch": t, "from": k, "to": target, "seconds": actual, "forced": forced})
        k = target

    for t, c in enumerate(scenario["epochs"]):
        if oracle_detector:
            ctl.estimator.set_truth(model.true_sigma(c), c["alpha_ms"])
        if not feasible(k, c["cap"]):
            target, _ = ctl.decide(k, c["cap"])
            move(t, target, True)
        cost = table[t][k]
        expected += cost
        sampled += cost * jitter(cv_req)
        decode = {}
        for g, n in enumerate(layers_on(k)):
            if n:
                decode[f"gpu{g}_stage_ms"] = model.stage_ms("decode", g, n, c["contend"][g]) * jitter(cv_stage)
        if is_split(k):
            decode["handoff_ms"] = model.p["copy_ms"]["decode"] + c["alpha_ms"]
            decode["return_ms"] = c["alpha_ms"]
        else:
            ctl.estimator.probe(c["alpha_ms"])
        ctl.observe(k, decode)
        trace.append({"epoch": t, "k": k, "cost_s": cost, "condition": c})
        target, forced = ctl.decide(k, c["cap"])
        if target != k:
            move(t, target, forced)
    oscillations = sum(1 for a, b in zip(moves, moves[1:])
                       if b["to"] == a["from"] and b["epoch"] - a["epoch"] <= 3)
    return {"policy": policy, "detector": "oracle" if oracle_detector else detector,
            "expected_s": expected, "sampled_s": sampled, "moves": len(moves),
            "forced_moves": sum(m["forced"] for m in moves), "migration_s": sum(m["seconds"] for m in moves),
            "oscillations": oscillations, "alarms": ctl.estimator.alarms}, trace, moves


def detection(scenario, alarms, tol=5):
    """Match alarms to contention change points per GPU. The first alarm within
    tol epochs of a change is a detection; later ones in that window re-estimate
    the level and are counted separately, not as false alarms."""
    tp = fp = fn = refine = 0
    delays = []
    for g in (0, 1):
        cps = conditions.change_points(scenario["epochs"], g)
        used = set()
        for cp in cps:
            window = [a for a in alarms[g] if cp <= a < cp + tol and a not in used]
            if not window:
                fn += 1
                continue
            tp += 1
            delays.append(window[0] - cp + 1)
            refine += len(window) - 1
            used.update(window)
        fp += len([a for a in alarms[g] if a not in used])
    return {"tp": tp, "fp": fp, "fn": fn, "refinements": refine,
            "mean_delay": statistics.fmean(delays) if delays else math.nan}


def compare(model, seeds=5, scales=(1, 3, 10, 30, 100, 300, 1000), policies=DEFAULT_POLICIES,
            detector="cusum", oracle_policies=("greedy", "breakeven", "hysteresis"), n=40, k0=14):
    """Policy comparison across scenario families and migration-cost scales."""
    rows = []
    for seed in range(seeds):
        for scen in conditions.families(n, seed):
            table = cost_table(model, scen)
            free = sum(min(row) for row in table)
            for scale in scales:
                opt, path = oracle(model, table, k0, scale)
                runs = [(p, False) for p in policies] + [(p, True) for p in oracle_policies]
                for policy, clairvoyant in runs:
                    res, _, _ = run(model, scen, policy, detector, k0, scale, seed, clairvoyant, table=table)
                    rows.append({"scenario": scen["name"], "seed": seed, "scale": scale,
                                 "policy": policy, "detector": res["detector"],
                                 "total_s": res["expected_s"], "oracle_s": opt, "free_s": free,
                                 "regret_s": res["expected_s"] - opt,
                                 "excess_ratio": (res["expected_s"] - free) / (opt - free) if opt - free > 1e-9 else 1.0,
                                 "moves": res["moves"], "forced_moves": res["forced_moves"],
                                 "migration_s": res["migration_s"], "oscillations": res["oscillations"],
                                 "oracle_moves": sum(1 for a, b in zip(path, path[1:]) if a != b)})
    return rows


def detector_scenarios(n=60):
    out = []
    for level in ("x1.05", "x1.1", "x1.2", "x1.5"):
        out.append(conditions.long_slowdown(n, start=15, length=30, level=level, name=f"long-{level}"))
    out.append(conditions.bursts(n, burst=1, gap=4, level="x1.5", name="blips-x1.5"))
    out.append(conditions.healthy(4 * n))
    return out


def detector_study(model, seeds=10, detectors=tuple(DETECTORS), noise_scales=(1, 3), policy="breakeven", n=60):
    """Detection delay, false alarms and regret for each detector at equal noise."""
    rows = []
    for noise_scale in noise_scales:
        for seed in range(seeds):
            for scen in detector_scenarios(n):
                table = cost_table(model, scen)
                opt, _ = oracle(model, table)
                for det in detectors:
                    res, _, _ = run(model, scen, policy, det, seed=seed, noise_scale=noise_scale, table=table)
                    alarm_based = det not in ("raw", "ewma")
                    found = detection(scen, res["alarms"]) if alarm_based else {}
                    rows.append({"scenario": scen["name"], "seed": seed, "noise_scale": noise_scale,
                                 "detector": det, "regret_s": res["expected_s"] - opt, "moves": res["moves"],
                                 **found})
    return rows


def summarize(rows, keys, value):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    return [{**dict(zip(keys, key)), "mean": statistics.fmean(v),
             "sd": statistics.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}
            for key, v in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]


def replay(model, scenario, policy, detector="cusum", k0=14, scale=1.0, controller_model=None):
    """Noise-free prediction of one live run, for validating the simulator."""
    return run(model, scenario, policy, detector, k0, scale, noise_scale=0.0, controller_model=controller_model)
