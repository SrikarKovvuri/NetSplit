"""Step 2 CLI: CPU checks, GPU profiling, live policy runs, simulation and report."""
import argparse
import json
from pathlib import Path

LIVE_POLICIES = ["static-14", "greedy", "forecast-w5", "breakeven", "hysteresis"]
LIVE_SCENARIOS = ["long", "bursts", "network", "memory", "bursts-slowlink", "long-mid"]


def parser():
    p = argparse.ArgumentParser(prog="python -m netsplit.step2", description=__doc__)
    p.add_argument("command", choices=["cpu-check", "profile", "live", "simulate", "report"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", help="Local Qwen2.5-1.5B-Instruct checkpoint directory")
    p.add_argument("--profile", type=Path, help="Profile directory (profile.json, costmodel.json)")
    p.add_argument("--synthetic", action="store_true", help="Simulate with the synthetic CPU profile")
    p.add_argument("--gpu-model", choices=["RTX A6000", "L40S", "any"], default="any")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--scenarios", nargs="+", default=LIVE_SCENARIOS)
    p.add_argument("--policies", nargs="+", default=LIVE_POLICIES)
    p.add_argument("--detector", default="cusum")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--live", type=Path, nargs="*", default=[], help="Live result directories for the report")
    p.add_argument("--sim", type=Path, help="Simulation directory for the report")
    p.add_argument("--seed", type=int, default=1234)
    return p


def gpu_setup(args):
    import torch
    from ..environment import load_model, metadata, require_allocation
    from ..benchmark import write_json
    from ..workload import make_workload
    require_allocation(args.gpu_model)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer, identity = load_model(args.model, None, "float32", False)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "metadata.json", metadata(identity))
    workload = make_workload(tokenizer, [args.prompt_tokens] * args.batch, args.seed)
    write_json(args.output / "workload.json", workload)
    return model, workload


def log_to(path):
    handle = path.open("a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        handle.write(message + "\n")
        handle.flush()
    return log


def main(argv=None):
    args = parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "cpu-check":
        from .checks import cpu_check
        cpu_check(args.output)
    elif args.command == "profile":
        from .profile import profile
        model, workload = gpu_setup(args)
        profile(model, workload, args.output, args.reps, args.output_tokens, log_to(args.output / "progress.log"))
    elif args.command == "live":
        from .live import live
        from .profile import load
        from ..benchmark import write_json
        fit = load(args.profile)
        model, workload = gpu_setup(args)
        write_json(args.output / "costmodel.json", fit.to_json())
        live(fit, model, workload, args.output, args.scenarios, args.policies, args.detector,
             args.requests, args.output_tokens, log_to(args.output / "progress.log"))
    elif args.command == "simulate":
        from .experiments import simulate_all
        simulate_all(args.profile, args.output, args.seeds, args.synthetic)
    else:
        from .report import report
        report(args.output, args.profile, args.sim, args.live)


if __name__ == "__main__":
    main()
