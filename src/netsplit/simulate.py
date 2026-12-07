"""Step simulator driven by measured profile.json values and the real controller code.

This is the proposal's fallback ("measure on one GPU, simulate the rest") and the
source of the dense break-even map. Every input comes from a measured profile;
simulated numbers are always labelled as simulated in reports.
"""
import json

from .controller import POLICIES, Profiler, State, step_ms


def slowed_a(profile, factor):
    a = profile["healthy"]["a_ms"]
    if factor <= 1:
        return a
    return a * profile["slowdown"][str(factor)]["achieved_a_ratio"]


def kv_per_layer(profile, context):
    return profile["kv_bytes_per_token_per_layer"] * context


def simulate(profile, factor, length, onset, policy_name, link_gbps, est_gbps=None):
    """Returns decode seconds, moves and pause for one request (no noise)."""
    h = profile["healthy"]
    n, split = profile["n_layers"], profile["initial_split"]
    est_gbps = est_gbps or link_gbps
    policy = POLICIES[policy_name]()
    profiler = Profiler()
    total, pause, moves = 0.0, 0.0, []
    for step in range(1, length):
        a = slowed_a(profile, factor) if step >= onset else h["a_ms"]
        if policy_name != "fixed" and profiler.ready():
            ea, eb, eo = profiler.estimate()
            ctx = profile["prompt_tokens"] + step
            state = State(split=split, n_layers=n, min_split=profile["min_split"], max_split=profile["max_split"],
                          a_ms=ea, b_ms=eb, overhead_ms=eo, tokens_left=length - step,
                          layer_bytes=profile["layer_bytes"], kv_bytes_per_layer=kv_per_layer(profile, ctx),
                          link_gbps=est_gbps)
            target = policy.decide(state)
            if target is not None:
                nbytes = abs(split - target) * (profile["layer_bytes"] + kv_per_layer(profile, ctx))
                seconds = nbytes * 8 / (link_gbps * 1e9)
                pause += seconds
                moves.append({"step": step, "from": split, "to": target, "pause_s": seconds})
                split = target
                profiler.reset()
        ms = split * a + (n - split) * h["b_ms"] + h["overhead_ms"]
        total += ms / 1000
        profiler.observe(split, n, split * a, (n - split) * h["b_ms"], ms)
    return {"decode_s": total + pause, "pause_s": pause, "moves": moves, "final_split": split}


def break_even_map(profile, factor, gbps_values, tokens_values, onset_context=None):
    """Net seconds gained by moving initial->min split now, with `tokens_left` remaining."""
    h = profile["healthy"]
    a = slowed_a(profile, factor)
    moved = profile["initial_split"] - profile["min_split"]
    saved_ms = moved * (a - h["b_ms"])
    ctx = onset_context or profile["prompt_tokens"]
    nbytes = moved * (profile["layer_bytes"] + kv_per_layer(profile, ctx))
    rows = []
    for t in tokens_values:
        rows.append([t * saved_ms / 1000 - nbytes * 8 / (g * 1e9) for g in gbps_values])
    return rows, saved_ms, nbytes


def simulate_grid(args):
    profile = json.loads((args.output / "profile.json").read_text(encoding="utf-8"))
    native = profile["native_move_gbps"]
    rows = []
    for factor in args.factors:
        for length in args.lengths:
            for gbps in args.links:
                g = native if gbps is None else min(gbps, native)
                for policy in ("fixed", "naive", "ours"):
                    r = simulate(profile, factor, length, args.onset, policy, g)
                    rows.append({"factor": factor, "length": length, "gbps": gbps, "policy": policy,
                                 "simulated": True, **{k: r[k] for k in ("decode_s", "pause_s", "final_split")},
                                 "n_moves": len(r["moves"])})
    (args.output / "simulated.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r)
