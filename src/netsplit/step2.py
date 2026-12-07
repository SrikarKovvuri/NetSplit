"""Step 2 experiments: when does moving layers off a slow GPU pay off?

Commands (GPU commands run inside a two-GPU Slurm allocation):
  profile  measure per-layer times, calibrate slowdown factors, move cost, link probes
  run      one request under one policy
  sweep    the experiment grid (resumable, appends to runs.jsonl)
  report   charts + summary from runs.jsonl and profile.json (CPU only)
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys
import time

DEFAULT_LINKS = [None, 10.0, 1.0, 0.1]          # Gbps; None = native GPU-to-GPU path
DEFAULT_FACTORS = [1.5, 2.0, 3.0]
DEFAULT_LENGTHS = [512, 2048]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def percentile(values, q):
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


# ----------------------------------------------------------------- GPU side
def load(path, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .runner import require_version
    require_version()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=getattr(torch, dtype),
                                                 attn_implementation="sdpa").eval().requires_grad_(False)
    if model.config.model_type != "qwen2":
        raise ValueError("Expected a Qwen2 checkpoint")
    return model, tok


def setup(args):
    import torch
    from .migrate import DynamicSplit
    from .workload import make_workload
    if args.devices == "cuda" and torch.cuda.device_count() < 2:
        sys.exit("Two visible CUDA GPUs are required")
    devices = ("cuda:0", "cuda:1") if args.devices == "cuda" else ("cpu", "cpu")
    model, tok = load(args.model, args.dtype)
    n = model.config.num_hidden_layers
    initial = args.initial_split or round(n * 16 / 28)
    cap = args.max_layers_per_gpu or initial
    runner = DynamicSplit(model, initial, devices, max_layers_per_gpu=cap,
                          slowdown_kind=getattr(args, "slowdown_kind", "sleep"))
    workload = make_workload(tok, [args.prompt_tokens] * args.batch, args.seed)
    return runner, workload, initial


def tensors(runner, workload):
    import torch
    ids = torch.tensor(workload["input_ids"], device=runner.devices[0])
    mask = torch.tensor(workload["attention_mask"], device=runner.devices[0])
    return ids, mask


def warm(runner, ids, mask, steps=8):
    import torch
    for slow in (False, True):
        logits, cache, _ = runner.forward(ids, mask, timed=False)
        m = mask
        for _ in range(steps):
            t = logits.argmax(-1, keepdim=True)
            m = torch.cat((m, torch.ones((m.shape[0], 1), device=m.device, dtype=m.dtype)), -1)
            logits, cache, _ = runner.forward(t, m, cache, slow=slow, timed=False)
    runner.sync()


def generate(runner, workload, length, onset, extra_ms, policy, link, link_gbps_est, initial,
             fixed_move_s=0.0, keep_cache=False, slow_a_until=None, slow_b=None, link_schedule=None,
             live_link=False, probe_every=32):
    """One request. GPU A is slowed for decode steps [onset, slow_a_until); optionally GPU B for
    steps [slow_b[0], slow_b[1]). link_schedule [[step, gbps|None], ...] changes the real
    (emulated) link mid-request. With live_link the profiler re-probes the link every
    probe_every steps and learns from each move; probe and move pauses count as latency."""
    import torch
    from .controller import Profiler, State
    from .migrate import Link, probe_link, resolve
    runner.reset(initial)
    runner.slowdown.extra_ms = 0.0
    runner.slowdown_b.set(extra_ms if slow_b else 0.0)
    runner.slowdown_b.cycles_per_ms = runner.slowdown.cycles_per_ms
    schedule = sorted(link_schedule or [[0, link.gbps]], key=lambda x: x[0])

    def link_at(step):
        return Link([g for s0, g in schedule if s0 <= step][-1])

    dynamic = policy.name != "fixed"
    probes = []
    ids, mask = tensors(runner, workload)
    warm(runner, ids, mask)
    profiler = Profiler()
    start = time.perf_counter()
    logits, cache, _ = runner.forward(ids, mask)
    token = logits.argmax(-1, keepdim=True).cpu()
    first = time.perf_counter()
    delivered, trace, moves = [token.squeeze(-1).tolist()], [], []
    previous = first
    for step in range(1, length):
        t0 = time.perf_counter()
        slow = step >= onset and (slow_a_until is None or step < slow_a_until)
        is_b_slow = slow_b is not None and slow_b[0] <= step < slow_b[1]
        runner.slowdown.extra_ms = extra_ms if slow else 0.0
        link = link_at(step)
        pause = 0.0
        if dynamic and live_link and (step == 1 or step % probe_every == 0):
            # Size the probe to ~20 ms at the current estimate so slow links stay cheap.
            nbytes = int(max(64 * 1024, min(4 * 1024 * 1024, link_gbps_est * 1e9 / 8 * 0.02)))
            probe = probe_link(runner, link, nbytes)
            link_gbps_est = probe["gbps"]
            probes.append({"step": step, "gbps": probe["gbps"], "seconds": probe["seconds"]})
            pause += probe["seconds"]
        if dynamic and profiler.ready():
            a, b, o = profiler.estimate()
            state = State(split=runner.split, n_layers=runner.n, min_split=runner.min_split,
                          max_split=runner.max_split, a_ms=a, b_ms=b, overhead_ms=o,
                          tokens_left=length - step, layer_bytes=runner.layer_bytes,
                          kv_bytes_per_layer=runner.kv_bytes(cache, [0]), link_gbps=link_gbps_est,
                          fixed_move_s=fixed_move_s, floor_ms=profiler.floor_ms)
            target = policy.decide(state)
            if target is not None:
                record = runner.move(target, cache, link)
                record.update(step=step, tokens_left=length - step,
                              predicted_saving_ms=(state.split - target) * (a - b),
                              estimate={"a_ms": a, "b_ms": b, "overhead_ms": o})
                record["link_estimate_gbps"] = link_gbps_est
                moves.append(record)
                pause += record["pause_s"]
                if live_link:  # every move is also a bandwidth measurement
                    link_gbps_est = (record["weight_bytes"] + record["kv_bytes"]) * 8 / record["pause_s"] / 1e9
                profiler.reset()
        split = runner.split
        mask = torch.cat((mask, torch.ones((mask.shape[0], 1), device=mask.device, dtype=mask.dtype)), -1)
        logits, cache, events = runner.forward(token, mask, cache, slow=slow, slow_b=is_b_slow)
        token = logits.argmax(-1, keepdim=True).cpu()
        delivery = time.perf_counter()
        delivered.append(token.squeeze(-1).tolist())
        timing = resolve(events)
        compute_ms = (delivery - t0 - pause) * 1000
        if timing:
            profiler.observe(split, runner.n, timing["gpu_a_ms"], timing["gpu_b_ms"], compute_ms)
        else:  # CPU logic tests: no CUDA events, apportion host time by layer count
            profiler.observe(split, runner.n, compute_ms * split / runner.n,
                             compute_ms * (runner.n - split) / runner.n, compute_ms)
        trace.append({"step": step, "split": split, "slow": slow, "slow_b": is_b_slow,
                      "link_gbps": link.gbps, "link_estimate_gbps": link_gbps_est,
                      "itl_ms": (delivery - previous) * 1000,
                      "compute_ms": compute_ms, "pause_ms": pause * 1000, **timing})
        previous = delivery
    end = previous
    runner.verify(cache)
    itl = [r["itl_ms"] for r in trace]
    tokens_hash = hashlib.sha256(json.dumps(delivered).encode()).hexdigest()
    result = {"ttft_ms": (first - start) * 1000, "e2e_s": end - start, "decode_s": end - first,
              "itl_p50_ms": percentile(itl, .5), "itl_p95_ms": percentile(itl, .95),
              "itl_p99_ms": percentile(itl, .99), "itl_max_ms": max(itl),
              "moves": moves, "n_moves": len(moves), "pause_s": sum(m["pause_s"] for m in moves),
              "probes": probes, "probe_s": sum(x["seconds"] for x in probes),
              "final_split": runner.split, "output_sha256": tokens_hash, "trace": trace}
    if not keep_cache:
        del cache
    return result


def median_stage(runner, workload, steps, extra_ms, initial):
    """Healthy or slowed per-layer medians at the initial split (profiling only)."""
    from .controller import Fixed
    from .migrate import Link
    r = generate(runner, workload, steps + 1, onset=1 if extra_ms else steps + 2, extra_ms=extra_ms,
                 policy=Fixed(), link=Link(), link_gbps_est=1.0, initial=initial)
    rows = r["trace"][8:]
    a = statistics.median(x["gpu_a_ms"] for x in rows) / initial
    b = statistics.median(x["gpu_b_ms"] for x in rows) / (runner.n - initial)
    o = statistics.median(x["compute_ms"] - x["gpu_a_ms"] - x["gpu_b_ms"] for x in rows)
    return a, b, o, statistics.median(x["compute_ms"] for x in rows)


def calibrate_factors(runner, workload, initial, a, factors, out):
    """Bisection on the per-layer delay. The response is not linear: at batch 1 the
    GPU idles between kernel launches, so small delays are absorbed entirely."""
    for f in factors:
        history = []

        def measure(extra):
            sa, _, _, sstep = median_stage(runner, workload, 64, extra, initial)
            h = {"extra_ms": extra, "achieved_a_ratio": sa / a, "step_ms": sstep}
            history.append(h)
            return h["achieved_a_ratio"]

        matmul = runner.slowdown.kind == "matmul"
        lo, hi = (0, 512) if matmul else (0.0, max(0.1, (f - 1) * a))
        limit = 16384 if matmul else 50 * a  # matrix size vs ms per layer
        while measure(hi) < f and hi < limit:
            lo, hi = hi, hi * 2
        for _ in range(7):
            mid = 32 * round((lo + hi) / 64) if matmul else (lo + hi) / 2
            if matmul and mid in (lo, hi):
                break
            r = measure(mid)
            if abs(r - f) < 0.02 * f:
                break
            lo, hi = (mid, hi) if r < f else (lo, mid)
        best = min(history, key=lambda h: abs(h["achieved_a_ratio"] - f))
        out["slowdown"][str(f)] = {**best, "history": history, "method": "bisection",
                                     "kind": runner.slowdown.kind,
                                     "level_meaning": "matrix size" if matmul else "extra ms per layer"}
        print("slowdown", f, {k: best[k] for k in ("extra_ms", "achieved_a_ratio", "step_ms")}, flush=True)


def recalibrate(args):
    """Re-measure only the given factors into an existing profile.json."""
    path = args.output / "profile.json"
    out = json.loads(path.read_text(encoding="utf-8"))
    runner, workload, initial = setup(args)
    runner.slowdown.calibrate()
    out["sleep_cycles_per_ms"] = runner.slowdown.cycles_per_ms
    a = median_stage(runner, workload, 96, 0.0, initial)[0]
    out.setdefault("recalibrations", []).append({"factors": args.factors, "healthy_a_ms": a,
        "previous": {str(f): out["slowdown"].get(str(f)) for f in args.factors}})
    calibrate_factors(runner, workload, initial, a, args.factors, out)
    write_json(path, out)


def profile(args):
    import torch
    from .migrate import Link, probe_link
    runner, workload, initial = setup(args)
    runner.slowdown.calibrate()
    a, b, o, step = median_stage(runner, workload, 96, 0.0, initial)
    out = {"slowdown_kind": runner.slowdown.kind, "model": args.model, "dtype": args.dtype, "batch": args.batch, "prompt_tokens": args.prompt_tokens,
           "n_layers": runner.n, "initial_split": initial, "min_split": runner.min_split,
           "max_split": runner.max_split, "layer_bytes": runner.layer_bytes,
           "gpu_names": [torch.cuda.get_device_name(i) for i in (0, 1)] if runner.cuda else ["cpu", "cpu"],
           "healthy": {"a_ms": a, "b_ms": b, "overhead_ms": o, "step_ms": step},
           "sleep_cycles_per_ms": runner.slowdown.cycles_per_ms, "slowdown": {}}
    print("healthy", out["healthy"], flush=True)
    calibrate_factors(runner, workload, initial, a, args.factors, out)
    # Native move cost with a realistic KV cache, both directions, three repeats.
    ids, mask = tensors(runner, workload)
    moves = []
    for _ in range(3):
        runner.reset(initial)
        _, cache, _ = runner.forward(ids, mask, timed=False)
        moves.append(runner.move(runner.min_split, cache, Link()))
        moves.append(runner.move(initial, cache, Link()))
        del cache
    rate = [m["weight_bytes"] + m["kv_bytes"] for m in moves]
    secs = [m["measured_copy_s"] for m in moves]
    out["native_moves"] = moves
    out["native_move_gbps"] = statistics.median(r * 8 / s / 1e9 for r, s in zip(rate, secs))
    out["link_probes"] = {Link(g).label(): probe_link(runner, Link(g), 16 * 1024 * 1024)
                          for g in args.links}
    out["kv_bytes_per_token_per_layer"] = (2 * runner.model.config.num_key_value_heads *
        (runner.model.config.hidden_size // runner.model.config.num_attention_heads) *
        torch.tensor([], dtype=getattr(torch, args.dtype)).element_size() * args.batch)
    write_json(args.output / "profile.json", out)
    print("native move Gbps", out["native_move_gbps"], flush=True)


def link_estimate(profile, gbps):
    """Profiler's effective bandwidth: the slower of the probe and the native move path."""
    from .migrate import Link
    native = profile["native_move_gbps"]
    probe = profile["link_probes"].get(Link(gbps).label(), {}).get("gbps", native)
    return min(native, probe)


def run_one(runner, workload, profile, spec, initial):
    from .controller import POLICIES
    from .migrate import Link
    extra = profile["slowdown"][str(spec["factor"])]["extra_ms"] if spec["factor"] > 1 else 0.0
    policy = POLICIES[spec["policy"]]()
    r = generate(runner, workload, spec["length"], spec["onset"], extra, policy, Link(spec["gbps"]),
                 link_estimate(profile, spec["gbps"]), initial)
    return {**spec, **r}


def grid(args):
    specs = []
    for trial in range(args.trials):
        for f, length in itertools.product(args.factors, args.lengths):
            base = {"factor": f, "length": length, "onset": args.onset, "trial": trial}
            specs.append({**base, "policy": "fixed", "gbps": None})
            for gbps, policy in itertools.product(args.links, ("naive", "ours")):
                specs.append({**base, "policy": policy, "gbps": gbps})
    return specs


def key(spec):
    return json.dumps({k: spec[k] for k in ("factor", "length", "onset", "trial", "policy", "gbps")},
                      sort_keys=True)


def sweep(args):
    profile_data = json.loads((args.output / "profile.json").read_text(encoding="utf-8"))
    args.slowdown_kind = profile_data.get("slowdown_kind", "sleep")  # sweep uses the profiled injector
    runner, workload, initial = setup(args)
    runner.slowdown.cycles_per_ms = profile_data["sleep_cycles_per_ms"]
    path = args.output / "runs.jsonl"
    done = set()
    if path.exists():
        done = {key(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line}
    specs = [s for s in grid(args) if key(s) not in done]
    print(f"{len(specs)} runs to do ({len(done)} already done)", flush=True)
    for i, spec in enumerate(specs):
        result = run_one(runner, workload, profile_data, spec, initial)
        result["model"], result["batch"] = args.model, args.batch
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(f"[{i+1}/{len(specs)}] {spec} e2e={result['e2e_s']:.2f}s moves={result['n_moves']} "
              f"pause={result['pause_s']:.2f}s final={result['final_split']}", flush=True)


def single(args):
    profile_data = json.loads((args.output / "profile.json").read_text(encoding="utf-8"))
    args.slowdown_kind = profile_data.get("slowdown_kind", "sleep")  # sweep uses the profiled injector
    runner, workload, initial = setup(args)
    runner.slowdown.cycles_per_ms = profile_data["sleep_cycles_per_ms"]
    spec = {"factor": args.factors[0], "length": args.lengths[0], "onset": args.onset, "trial": 0,
            "policy": args.policy, "gbps": args.links[0]}
    r = run_one(runner, workload, profile_data, spec, initial)
    write_json(args.output / f"single-{args.policy}.json", r)
    print({k: v for k, v in r.items() if k != "trace"})


# Conditions that change mid-request. Steps are decode steps; gbps None = native path.
SCENARIOS = {
    # The link degrades just before GPU A slows: a start-of-request estimate says "move".
    "link-drop": {"length": 512, "onset": 32, "link_schedule": [[0, 10.0], [24, 0.1]]},
    # The link is slow when GPU A slows, then recovers: moving becomes worth it later.
    "link-recovers": {"length": 2048, "onset": 32, "link_schedule": [[0, 0.1], [400, 10.0]]},
    # GPU A slows, recovers at 1024, then GPU B slows: the best split flips back.
    "gpu-shift-10G": {"length": 2048, "onset": 32, "slow_a_until": 1024, "slow_b": [1024, 2048],
                      "link_schedule": [[0, 10.0]]},
    "gpu-shift-1G": {"length": 2048, "onset": 32, "slow_a_until": 1024, "slow_b": [1024, 2048],
                     "link_schedule": [[0, 1.0]]},
}
SCENARIO_POLICIES = ("fixed", "naive", "ours-static", "ours")


def scenarios(args):
    from .controller import POLICIES
    from .migrate import Link
    profile_data = json.loads((args.output / "profile.json").read_text(encoding="utf-8"))
    args.slowdown_kind = profile_data.get("slowdown_kind", "sleep")
    runner, workload, initial = setup(args)
    runner.slowdown.cycles_per_ms = profile_data["sleep_cycles_per_ms"]
    factor = args.factors[0]
    extra = profile_data["slowdown"][str(factor)]["extra_ms"]
    path = args.output / "dynamic.jsonl"
    done = set()
    if path.exists():
        done = {(r["scenario"], r["policy"], r["trial"]) for r in map(json.loads, path.read_text().splitlines()) if r}
    names = args.scenarios or list(SCENARIOS)
    todo = [(n, pol, t) for t in range(args.trials) for n in names for pol in SCENARIO_POLICIES
            if (n, pol, t) not in done]
    print(f"{len(todo)} scenario runs to do", flush=True)
    for i, (name, pol, trial) in enumerate(todo):
        sc = SCENARIOS[name]
        first_gbps = sc["link_schedule"][0][1]
        r = generate(runner, workload, sc["length"], sc["onset"], extra, POLICIES[pol](), Link(first_gbps),
                     link_estimate(profile_data, first_gbps), initial, slow_a_until=sc.get("slow_a_until"),
                     slow_b=sc.get("slow_b"), link_schedule=sc["link_schedule"], live_link=(pol == "ours"))
        row = {"scenario": name, "policy": pol, "trial": trial, "factor": factor, **sc, **r,
               "model": args.model, "batch": args.batch}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(todo)}] {name} {pol} t{trial}: e2e={r['e2e_s']:.2f}s moves="
              f"{[(m['step'], m['from'], m['to']) for m in r['moves']]} pause={r['pause_s']:.2f}s "
              f"probes={r['probe_s']:.2f}s", flush=True)


def parse_links(values):
    return [None if v in ("native", "none") else float(v) for v in values]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["profile", "recalibrate", "run", "sweep", "scenarios", "report", "simulate"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--devices", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--initial-split", type=int, help="Layers on GPU A at start (default 16/28 of depth)")
    p.add_argument("--max-layers-per-gpu", type=int, help="Emulated memory cap (default = initial split)")
    p.add_argument("--factors", type=float, nargs="+", default=DEFAULT_FACTORS)
    p.add_argument("--links", nargs="+", default=["native", "10", "1", "0.1"])
    p.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    p.add_argument("--onset", type=int, default=32, help="Decode step at which GPU A slows down")
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--policy", default="ours", choices=["fixed", "naive", "ours"])
    p.add_argument("--scenarios", nargs="+", choices=sorted(SCENARIOS))
    p.add_argument("--slowdown-kind", default="sleep", choices=["sleep", "matmul"],
                   help="sleep: calibrated delay kernel; matmul: Step 1 style matrix-multiply contention")
    p.add_argument("--seed", type=int, default=1234)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.links = parse_links(args.links)
    if args.command == "report":
        from .step2_report import dynamic_report, report
        report(args.output)
        dynamic_report(args.output)  # no-op without scenario results
    elif args.command == "simulate":
        from .simulate import simulate_grid
        simulate_grid(args)
    elif args.command == "profile":
        profile(args)
    elif args.command == "scenarios":
        scenarios(args)
        from .step2_report import dynamic_report
        dynamic_report(args.output)
    elif args.command == "recalibrate":
        recalibrate(args)
    elif args.command == "sweep":
        sweep(args)
    else:
        single(args)


if __name__ == "__main__":
    main()
