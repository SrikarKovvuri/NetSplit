"""Run repartitioning policies live on two GPUs under scripted conditions."""
import json
import time

import torch

from ..benchmark import write_json
from . import conditions
from .conditions import Contender, Link, calibrate_sleep
from .placement import LAYERS, MovableSplit, feasible_range
from .policies import Controller, make_policy
from .serve import run_request


def live_scenarios(n):
    return {
        "long": conditions.long_slowdown(n, start=n // 5, length=n // 2),
        "bursts": conditions.bursts(n, burst=2, gap=4),
        "network": conditions.network(n),
        "memory": conditions.memory(n),
        "bursts-slowlink": {**conditions.bursts(n, burst=3, gap=5, name="bursts-slowlink"), "migration_gbps": 2.0},
        "long-mid": {**conditions.long_slowdown(n // 2, start=n // 10, length=n // 4, name="long-mid"),
                     "interval": 16},
    }


def home(cap):
    lo, hi = feasible_range(cap)
    return min(max(LAYERS // 2, lo), hi)


def run_policy(model, split, contender, link, workload, scen, policy, detector, out_tokens, log):
    ids, mask = workload
    interval = scen.get("interval")
    link.migration_gbps = scen.get("migration_gbps")
    first = scen["epochs"][0]
    contender.apply({"contend": ["none", "none"]})
    link.alpha_ms = 0.0
    split.set_cap((LAYERS, LAYERS))
    split.move_to(home(first["cap"]))
    split.set_cap(first["cap"])
    run_request(split, ids, mask, out_tokens)
    scale = 1.0
    if link.migration_gbps:
        typical = model.move_s(14, 8)
        scale = max(1.0, (6 * model.layer_bytes * 8 / (link.migration_gbps * 1e9)) / typical)
    ctl = Controller(model, make_policy(policy), detector, steps=interval, scale=scale, k=split.k)
    rows = []
    for t, c in enumerate(scen["epochs"]):
        contender.apply(c)
        link.alpha_ms = c["alpha_ms"]
        moves = []
        if not split.set_cap(c["cap"]):
            target, _ = ctl.decide(split.k, c["cap"])
            k_from = split.k
            seconds = split.move_to(target)
            ctl.observe_move(k_from, target, seconds)
            moves.append({"from": k_from, "to": target, "seconds": seconds, "forced": True, "when": "start"})

        def hook(segment, cap=c["cap"]):
            ctl.observe(segment["k"], segment)
            target, _ = ctl.decide(split.k, cap)
            return target

        rec = run_request(split, ids, mask, out_tokens, interval, hook if interval else None)
        for m in rec["moves"]:
            ctl.observe_move(m["from"], m["to"], m["seconds"])
            moves.append({**m, "forced": False, "when": "mid"})
        tail = rec["unobserved"] if interval else rec["decode"]
        if tail:
            ctl.observe(rec["k_end"], tail)
        if not 0 < split.k < LAYERS:
            ctl.estimator.probe(link.alpha_ms)
        target, forced = ctl.decide(split.k, c["cap"])
        if target != split.k:
            k_from = split.k
            seconds = split.move_to(target)
            ctl.observe_move(k_from, target, seconds)
            moves.append({"from": k_from, "to": target, "seconds": seconds, "forced": forced, "when": "end"})
        rows.append({"epoch": t, "condition": c, "k": rec["k"], "k_end": rec["k_end"],
                     "latency_s": rec["latency_s"], "ttft_s": rec["ttft_s"], "decode": rec["decode"],
                     "segments": rec["segments"], "moves": moves, "output_sha256": rec["output_sha256"],
                     "sigma_estimate": list(ctl.estimator.sigma), "alpha_estimate_ms": ctl.estimator.alpha_ms})
        log(f"{scen['name']} {policy} t={t} k={rec['k']}->{split.k} {rec['latency_s']:.3f}s "
            f"cond={c['contend']} alpha={c['alpha_ms']} cap={c['cap']} moves={len(moves)}")
    total = sum(r["latency_s"] for r in rows) + sum(m["seconds"] for r in rows for m in r["moves"]
                                                     if m["when"] != "mid")
    return {"scenario": scen["name"], "policy": policy, "detector": detector, "total_s": total,
            "moves": sum(len(r["moves"]) for r in rows), "scale": scale, "rows": rows, "scenario_spec": scen}


def live(model_fit, model, workload, out, scenario_names, policies, detector="cusum", requests=30,
         out_tokens=64, log=print):
    ids = torch.tensor(workload["input_ids"])
    mask = torch.tensor(workload["attention_mask"])
    link = Link()
    split = MovableSplit(model, 14, link=link)
    for device in split.devices:
        calibrate_sleep(device)
    contender = Contender()
    available = live_scenarios(requests)
    summary = []
    try:
        for name in scenario_names:
            scen = available[name]
            for policy in policies:
                started = time.time()
                result = run_policy(model_fit, split, contender, link, (ids, mask), scen, policy,
                                    detector, out_tokens, log)
                write_json(out / f"live-{name}-{policy}.json", result)
                summary.append({k: result[k] for k in ("scenario", "policy", "detector", "total_s", "moves")})
                log(f"DONE {name} {policy}: total {result['total_s']:.2f}s moves {result['moves']} "
                    f"({time.time() - started:.0f}s wall)")
                write_json(out / "live-summary.json", summary)
    finally:
        contender.close()
    digests = {}
    for path in out.glob("live-*-*.json"):
        if path.name == "live-summary.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        digests.setdefault(data["scenario"], set()).update(r["output_sha256"] for r in data["rows"])
    write_json(out / "output-invariance.json", {k: sorted(v) for k, v in digests.items()})
    return summary
