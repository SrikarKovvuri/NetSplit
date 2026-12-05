"""Reference comparisons on CPU fixtures or real Qwen weights inside Slurm."""
import copy
import gc
import statistics

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from .runner import FixedSplit, Injector


def tiny_model(seed=1234):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                     num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=2,
                     max_position_embeddings=256, tie_word_embeddings=True,
                     sliding_window=None, use_sliding_window=False, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).eval().requires_grad_(False)


@torch.inference_mode()
def reference(model, ids, mask, steps):
    device = next(model.parameters()).device
    ids, mask = ids.to(device), mask.to(device)
    cache, logits_list, tokens = DynamicCache(), [], []
    for _ in range(steps):
        pos = mask.cumsum(-1) - 1
        pos.masked_fill_(mask == 0, 0)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos[:, -ids.shape[1]:],
                    past_key_values=cache, use_cache=True, num_logits_to_keep=1)
        cache = out.past_key_values
        logits = out.logits[:, -1, :].float()
        logits_list.append(logits.cpu())
        ids = logits.argmax(-1, keepdim=True)
        tokens.append(ids.cpu())
        mask = torch.cat((mask, torch.ones((len(ids), 1), device=device, dtype=mask.dtype)), -1)
    return logits_list, torch.cat(tokens, -1)


@torch.inference_mode()
def split_decode(runner, ids, mask, steps, inject):
    cache, logits_list, tokens, timings = None, [], [], []
    mask = mask.to(runner.devices[0])
    for step in range(steps):
        logits, cache, events = runner.forward(ids, mask, cache, inject=inject and step > 0)
        ids = logits.argmax(-1, keepdim=True).cpu()
        logits_list.append(logits.cpu())
        tokens.append(ids)
        timings.append(events)
        mask = torch.cat((mask, torch.ones((len(ids), 1), device=mask.device, dtype=mask.dtype)), -1)
    runner.synchronize()
    return logits_list, torch.cat(tokens, -1), runner.verify_placement(cache), [
        e.resolve() for e in timings]


def tolerance(dtype):
    return {"torch.float32": (1e-4, 1e-4), "torch.float16": (2e-2, 2e-2),
            "torch.bfloat16": (1e-1, 2e-2)}[str(dtype)]


@torch.inference_mode()
def check(model, workloads, devices=("cpu", "cpu"), matrix_size=256, matrix_dtype=torch.bfloat16, steps=5):
    """Model is moved between runs only. Every measured run has a fixed split."""
    dtype = next(model.parameters()).dtype
    atol, rtol = tolerance(dtype)
    # Different batch shapes can choose different reduction kernels even in
    # the unsplit reference. Real-checkpoint FP32 diagnostics measured up to
    # 2.25e-4 cross-shape error with identical greedy tokens. Keep the split
    # comparison stricter; this allowance applies ONLY to independent rows.
    row_atol, row_rtol = (1e-3, 1e-4) if dtype == torch.float32 else (atol, rtol)
    reports = []
    # Retain CPU model; only reference OR split copy resides on GPUs.
    model = model.cpu()
    for case, workload in workloads.items():
        ids = torch.tensor(workload["input_ids"])
        mask = torch.tensor(workload["attention_mask"])
        ref = copy.deepcopy(model).to(devices[0])
        expected, expected_tokens = reference(ref, ids, mask, steps)
        max_row_error = 0.0
        # Independent unpadded request references expose padding/row-order bugs.
        for row, length in enumerate(workload["lengths"]):
            single = ids[row:row+1, -length:]
            single_logits, single_tokens = reference(ref, single, torch.ones_like(single), steps)
            for a, b in zip(expected, single_logits):
                torch.testing.assert_close(a[row:row+1], b, atol=row_atol, rtol=row_rtol)
                max_row_error = max(max_row_error, (a[row:row+1]-b).abs().max().item())
            assert torch.equal(expected_tokens[row:row+1], single_tokens), "Batched/single greedy mismatch"
        del ref
        gc.collect()
        if devices[0] != "cpu":
            torch.cuda.empty_cache()
        for split in (14, 16, 12):
            inj = Injector(matrix_size, matrix_dtype, devices[0])
            runner = FixedSplit(copy.deepcopy(model), split, devices, inj)
            # Warmup makes correctness timing checks useful, though not reportable benchmarks.
            split_decode(runner, ids, mask, steps, False)
            split_decode(runner, ids, mask, steps, True)
            normal, actual_tokens, placement, timings = split_decode(runner, ids, mask, steps, False)
            slowed, slow_tokens, _, slow_timings = split_decode(runner, ids, mask, steps, True)
            max_error = 0.0
            for expected_logit, normal_logit, slow_logit in zip(expected, normal, slowed):
                torch.testing.assert_close(normal_logit, expected_logit, atol=atol, rtol=rtol)
                torch.testing.assert_close(slow_logit, normal_logit, atol=0, rtol=0)
                max_error = max(max_error, (normal_logit-expected_logit).abs().max().item())
            assert torch.equal(expected_tokens, actual_tokens), "Split greedy tokens differ from reference"
            assert torch.equal(slow_tokens, actual_tokens), "Injector changed greedy outputs"
            timing = None
            if runner.cuda:
                normal_ms = statistics.mean(t["gpu0_stage_ms"] for t in timings[1:])
                slow_ms = statistics.mean(t["gpu0_stage_ms"] for t in slow_timings[1:])
                assert slow_ms > normal_ms, "Injector did not measurably increase GPU0 stage time"
                timing = {"healthy_gpu0_ms": normal_ms, "injected_gpu0_ms": slow_ms,
                          "ratio": slow_ms/normal_ms, "increased": slow_ms > normal_ms}
            reports.append({"case": case, "split": split, "batch": len(ids),
                            "prompt_lengths": workload["lengths"], "max_abs_logit_error": max_error,
                            "greedy_agreement": True, "injector_output_exact": True,
                            "max_abs_reference_row_error": max_row_error,
                            "reference_row_greedy_agreement": True,
                            "token_ids": actual_tokens.tolist(), "placement": placement,
                            "injector_timing": timing})
            del runner, inj
            gc.collect()
            if devices[0] != "cpu":
                torch.cuda.empty_cache()
    return {"passed": True, "actual_two_gpu_run": devices[0] != "cpu",
            "model_kind": "tiny random Qwen2 fixture" if model.config.hidden_size == 32 else "Qwen2.5-1.5B checkpoint",
            "logit_tolerance": {"atol": atol, "rtol": rtol},
            "reference_row_logit_tolerance": {"atol": row_atol, "rtol": row_rtol},
            "decode_outputs_per_row": steps,
            "cases": reports}


def tiny_workloads(seed=1234):
    g = torch.Generator().manual_seed(seed)
    result = {}
    for name, lengths in (("equal", [11]*4), ("left_padded", [5, 8, 11, 15])):
        rows = [torch.randint(1, 97, (n,), generator=g).tolist() for n in lengths]
        width = max(lengths)
        result[name] = {"lengths": lengths, "input_ids": [[0]*(width-len(r))+r for r in rows],
                        "attention_mask": [[0]*(width-len(r))+[1]*len(r) for r in rows]}
    return result
