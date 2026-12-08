"""Serve one batched greedy request on a MovableSplit, with per-step timings."""
import statistics
import time

import torch

from ..workload import digest

STAT_KEYS = ("gpu0_stage_ms", "gpu1_stage_ms", "handoff_ms", "return_ms")


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def stats(rows):
    """Mean host step time and CUDA-event stage times over decode steps at one split."""
    return {"k": rows[0]["k"], "steps": len(rows), "step_ms": mean(r["step_ms"] for r in rows),
            **{key: mean(r.get(key) for r in rows) for key in STAT_KEYS}}


def tensors(workload):
    return (torch.tensor(workload["input_ids"]), torch.tensor(workload["attention_mask"]))


@torch.inference_mode()
def run_request(split, ids, mask, out_tokens, interval=None, hook=None):
    """Prefill plus out_tokens - 1 cached decode steps (EOS ignored).

    Every `interval` decode steps, hook(stats of the steps since the last
    decision) may return a new split; the moved layers take their KV entries.
    """
    k_start = split.k
    split.synchronize()
    started = time.perf_counter()
    logits, cache, prefill_events = split.forward(ids, mask)
    next_ids = logits.argmax(-1, keepdim=True).cpu()
    ttft = time.perf_counter() - started
    tokens, raw, moves, since = [next_ids.squeeze(-1).tolist()], [], [], 0
    ones = torch.ones((ids.shape[0], 1), dtype=mask.dtype)
    for step in range(1, out_tokens):
        step_start = time.perf_counter()
        mask = torch.cat((mask, ones), -1)
        logits, cache, events = split.forward(next_ids, mask, cache)
        next_ids = logits.argmax(-1, keepdim=True).cpu()
        raw.append((split.k, (time.perf_counter() - step_start) * 1000, events))
        tokens.append(next_ids.squeeze(-1).tolist())
        since += 1
        if hook is not None and interval and since >= interval and step < out_tokens - 1:
            segment = stats([{"k": k, "step_ms": ms, **ev.resolve()} for k, ms, ev in raw[-since:]])
            target = hook(segment)
            since = 0
            if target is not None and target != split.k:
                nbytes, k_from = split.move_bytes(target, cache), split.k
                seconds = split.move_to(target, cache)
                moves.append({"step": step, "from": k_from, "to": target, "layers": abs(target - k_from),
                              "seconds": seconds, "bytes": nbytes, "with_kv": True})
    latency = time.perf_counter() - started
    rows = [{"k": k, "step_ms": ms, **ev.resolve()} for k, ms, ev in raw]
    segments, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]["k"] != rows[start]["k"]:
            segments.append(stats(rows[start:i]))
            start = i
    return {"k": k_start, "k_end": split.k, "latency_s": latency, "ttft_s": ttft,
            "prefill": {key: prefill_events.resolve().get(key) for key in STAT_KEYS},
            "decode": segments[-1], "segments": segments, "moves": moves,
            "unobserved": stats(rows[-since:]) if since else None,
            "step_ms_trace": [round(r["step_ms"], 3) for r in rows],
            "output_sha256": digest(tokens)}
