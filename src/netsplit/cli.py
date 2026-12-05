"""CLI: single runs, CPU correctness, or ordered Slurm campaigns."""
import argparse
import copy
from pathlib import Path
import sys

import torch

from .benchmark import RunConfig, run, write_json
from .campaign import Campaign
from .correctness import check, tiny_model, tiny_workloads
from .environment import MODEL_ID, load_model, metadata, require_allocation
from .runner import FixedSplit, Injector
from .workload import make_workload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "correctness", "cpu-check", "smoke", "paired", "sweep", "report"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--resume", action="store_true", help="Continue a validated saved sweep")
    p.add_argument("--max-cells", type=int, help="Stop successfully after this many complete batch/prompt cells")
    p.add_argument("--revision")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--gpu-model", choices=["RTX A6000", "L40S", "any"], default="RTX A6000",
                   help="Require the selected GPU model, or any matching pair; recorded in run metadata")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--split", type=int, choices=[12, 14, 16], default=14)
    p.add_argument("--batch", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--condition", choices=["healthy", "brief", "sustained"], default="healthy")
    p.add_argument("--matrix-size", type=int, default=1024)
    p.add_argument("--matrix-sizes", type=int, nargs="+", default=[256, 512, 768, 1024, 1536, 2048, 3072])
    p.add_argument("--matrix-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--trial", type=int, default=0)
    return p


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if (args.resume or args.max_cells is not None) and args.command != "sweep":
        cli.error("--resume and --max-cells require sweep")
    if args.max_cells is not None and args.max_cells < 1:
        cli.error("--max-cells must be positive")
    if args.command == "report":
        from .report import report
        report(args.output)
        return
    if args.command == "cpu-check":
        torch.set_num_threads(2)
        result = check(tiny_model(args.seed), tiny_workloads(args.seed),
                       matrix_size=64, matrix_dtype=torch.float32)
        write_json(args.output / "correctness.json", result)
        print("CPU fixture passed all three splits, equal/unequal lengths, and injector output checks.")
        return
    require_allocation(args.gpu_model)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer, identity = load_model(args.model, args.revision, args.dtype, args.allow_download)
    provenance = metadata(identity)
    if args.command in ("smoke", "paired", "sweep"):
        campaign = Campaign(model, tokenizer, provenance, args.output, args.seed, args.matrix_dtype, resume=args.resume)
        campaign.run(args.command, args.matrix_sizes, max_cells=args.max_cells)
        if args.command != "smoke":
            from .report import report
            report(args.output)
    elif args.command == "correctness":
        result = check(model, {
            "equal": make_workload(tokenizer, [32]*4, args.seed),
            "left_padded": make_workload(tokenizer, [13, 24, 37, 49], args.seed)},
            devices=("cuda:0", "cuda:1"), matrix_size=args.matrix_size,
            matrix_dtype=getattr(torch, args.matrix_dtype), steps=8)
        write_json(args.output / "correctness.json", result)
        write_json(args.output / "metadata.json", provenance)
    else:
        inj = Injector(args.matrix_size, getattr(torch, args.matrix_dtype), "cuda:0")
        runner = FixedSplit(model, args.split, injector=inj)
        cfg = RunConfig(split=args.split, batch=args.batch, prompt_tokens=args.prompt_tokens,
                        output_tokens=args.output_tokens, condition=args.condition,
                        matrix_size=args.matrix_size, matrix_dtype=args.matrix_dtype,
                        seed=args.seed, trial=args.trial, warmup=args.warmup)
        result, _ = run(runner, cfg, make_workload(tokenizer, [args.prompt_tokens]*args.batch, args.seed),
                        provenance, args.output)
        if not result["coverage"]["complete"]:
            sys.exit("INCOMPLETE: rerun ALL matched conditions/placements with a longer output length.")


if __name__ == "__main__":
    main()
