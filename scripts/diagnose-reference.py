"""Measure reference batch sensitivity without relaxing any campaign gate."""
import argparse
import copy
from contextlib import nullcontext
from torch.nn.attention import sdpa_kernel, SDPBackend
import gc
import json
import os
from pathlib import Path
import torch
from netsplit.correctness import reference, tolerance
from netsplit.environment import load_model
from netsplit.workload import make_workload

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
p.add_argument("--gpu-model", choices=["L40S", "any"], default="L40S")
p.add_argument("--sdpa-backend", choices=["auto", "math"], default="auto")
p.add_argument("--single-device", choices=["same", "cpu"], default="same")
p.add_argument("--dtypes", nargs="+", choices=["float32", "bfloat16"], default=["float32", "bfloat16"])
args = p.parse_args()
if not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Diagnostic requires a Slurm allocation")
if args.device == "cuda":
    if torch.cuda.device_count() != 1:
        raise RuntimeError("GPU diagnostic requires exactly one Slurm-visible GPU")
    if args.gpu_model != "any" and torch.cuda.get_device_name(0).removeprefix("NVIDIA ") != args.gpu_model:
        raise RuntimeError(f"Diagnostic requires {args.gpu_model}")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
torch.manual_seed(1234)
if args.device == "cuda":
    torch.cuda.manual_seed_all(1234)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
args.output.mkdir(parents=True, exist_ok=False)
report = {"diagnostic_only": True, "device": args.device,
          "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
          "torch": torch.__version__, "sdpa_backend": args.sdpa_backend, "single_device": args.single_device, "cases": []}

def save():
    (args.output / "reference-diagnostic.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")

def predict(model, ids, mask, steps):
    context = sdpa_kernel(SDPBackend.MATH) if args.sdpa_backend == "math" else nullcontext()
    with context:
        return reference(model, ids, mask, steps)

try:
    for dtype in args.dtypes:
        model, tokenizer, _ = load_model(args.model, dtype=dtype)
        single_model = copy.deepcopy(model) if args.single_device == "cpu" else model
        model.to(args.device)
        atol, rtol = tolerance(next(model.parameters()).dtype)
        for case, lengths in (("equal", [32]*4), ("left_padded", [13, 24, 37, 49])):
            workload = make_workload(tokenizer, lengths, 1234)
            ids = torch.tensor(workload["input_ids"])
            mask = torch.tensor(workload["attention_mask"])
            batched, batch_tokens = predict(model, ids, mask, 8)
            for row, length in enumerate(lengths):
                single_ids = ids[row:row+1, -length:]
                single, single_tokens = predict(single_model, single_ids, torch.ones_like(single_ids), 8)
                per_step = []
                for step, (a, b) in enumerate(zip(batched, single)):
                    a = a[row:row+1]
                    per_step.append({"step": step,
                        "shared_generated_prefix": torch.equal(batch_tokens[row:row+1, :step], single_tokens[:, :step]),
                        "max_abs_error": (a-b).abs().max().item(),
                        "failed_elements": int((~torch.isclose(a, b, atol=atol, rtol=rtol)).sum()),
                        "greedy_equal": bool(batch_tokens[row, step] == single_tokens[0, step])})
                report["cases"].append({"dtype": dtype, "case": case, "row": row,
                    "atol": atol, "rtol": rtol, "steps": per_step,
                    "batch_tokens": batch_tokens[row].tolist(),
                    "single_tokens": single_tokens[0].tolist()})
                save()
                print(json.dumps(report["cases"][-1]), flush=True)
        del model, single_model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    report["status"] = "completed"
except Exception as exc:
    report["status"] = "failed"
    report["error"] = repr(exc)
    raise
finally:
    save()
