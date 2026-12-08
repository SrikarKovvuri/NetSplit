"""Measure step times, link crossings and migration costs on two real GPUs."""
import copy
import gc
import itertools
import json
from pathlib import Path
import time

import torch

from ..benchmark import write_json
from ..correctness import reference
from . import costmodel
from .conditions import Contender, Link, calibrate_sleep, _CYCLES_PER_MS
from .placement import LAYERS, MovableSplit
from .serve import run_request

PROFILE_KS = (0, 4, 8, 12, 14, 16, 20, 24, 28)
PROFILE_CONDITIONS = ((("none", "none"), 0.0), (("mild", "none"), 0.0), (("strong", "none"), 0.0),
                      (("none", "mild"), 0.0), (("none", "strong"), 0.0),
                      (("none", "none"), 2.0), (("none", "none"), 6.0))
MOVE_SIZES = (1, 2, 4, 8, 14)


@torch.inference_mode()
def split_decode(split, ids, mask, steps, moves=None):
    """Greedy decode returning per-step logits; moves maps step -> new split (with KV)."""
    logits_list, tokens, cache = [], [], None
    ones = torch.ones((ids.shape[0], 1), dtype=mask.dtype)
    for step in range(steps):
        if moves and step in moves:
            split.move_to(moves[step], cache)
        logits, cache, _ = split.forward(ids, mask, cache, timed=False)
        logits_list.append(logits.cpu())
        ids = logits.argmax(-1, keepdim=True).cpu()
        tokens.append(ids)
        mask = torch.cat((mask, ones), -1)
    split.verify_placement(cache)
    return logits_list, torch.cat(tokens, -1)


def correctness(model, split, ids, mask, steps=12):
    """Split, single-GPU and mid-generation-moved outputs against the unsplit model."""
    ref_model = copy.deepcopy(model).to(split.devices[0])
    ref_logits, ref_tokens = reference(ref_model, ids, mask, steps)
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()
    cases = [(f"split-{k}", k, None) for k in (0, 8, 14, 20, LAYERS)]
    cases += [("moved-14-6-22", 14, {4: 6, 8: 22}), ("moved-0-28", 0, {3: LAYERS})]
    report = []
    for name, k, moves in cases:
        split.move_to(k)
        logits, tokens = split_decode(split, ids, mask, steps, moves)
        err = max((a - b).abs().max().item() for a, b in zip(logits, ref_logits))
        close = all(torch.allclose(a, b, atol=1e-4, rtol=1e-4) for a, b in zip(logits, ref_logits))
        report.append({"case": name, "max_abs_logit_error": err, "within_1e-4": close,
                       "greedy_agreement": torch.equal(tokens, ref_tokens)})
    return {"passed": all(r["within_1e-4"] and r["greedy_agreement"] for r in report), "cases": report}


def profile(model, workload, out, reps=3, out_tokens=64, log=print):
    ids = torch.tensor(workload["input_ids"])
    mask = torch.tensor(workload["attention_mask"])
    link = Link()
    split = MovableSplit(model, 14, link=link)
    check = correctness(model, split, ids[:2], mask[:2])
    write_json(out / "correctness.json", check)
    log(f"correctness passed={check['passed']}")
    if not check["passed"]:
        raise RuntimeError("Movable placement does not match the unsplit model")
    for device in split.devices:
        calibrate_sleep(device)
    contender = Contender()
    records, moves = [], []
    try:
        for contend, alpha in PROFILE_CONDITIONS:
            contender.apply({"contend": list(contend)})
            link.alpha_ms = alpha
            time.sleep(0.5)
            for k in PROFILE_KS:
                split.move_to(k)
                run_request(split, ids, mask, out_tokens)
                for rep in range(reps):
                    rec = run_request(split, ids, mask, out_tokens)
                    rec.update(contend=list(contend), alpha_ms=alpha, rep=rep)
                    records.append(rec)
                log(f"{contend} alpha={alpha} k={k} step={rec['decode']['step_ms']:.2f}ms "
                    f"gpu0={rec['decode']['gpu0_stage_ms']} gpu1={rec['decode']['gpu1_stage_ms']}")
        contender.apply({"contend": ["none", "none"]})
        link.alpha_ms = 0.0
        for d in MOVE_SIZES:
            for rep in range(reps + 2):
                for a, b in ((14, 14 - d), (14 - d, 14), (14, 14 + d), (14 + d, 14)):
                    split.move_to(a)
                    nbytes = split.move_bytes(b)
                    moves.append({"from": a, "to": b, "layers": d, "bytes": nbytes,
                                  "seconds": split.move_to(b), "with_kv": False})
            log(f"move {d} layers: {moves[-1]['seconds']*1000:.1f} ms")
        split.move_to(14)
        targets = itertools.cycle([8, 14, 20, 14])
        for _ in range(reps):
            rec = run_request(split, ids, mask, out_tokens, interval=12, hook=lambda seg: next(targets))
            moves += rec["moves"]
    finally:
        contender.close()
    data = {"workload": {"batch": len(workload["input_ids"]), "prompt_tokens": len(workload["input_ids"][0]),
                         "output_tokens": out_tokens},
            "layer_bytes": split.layer_bytes[0], "records": records, "moves": moves,
            "sleep_cycles_per_ms": {str(k): v for k, v in _CYCLES_PER_MS.items()},
            "peer_access": [torch.cuda.can_device_access_peer(0, 1), torch.cuda.can_device_access_peer(1, 0)]}
    write_json(out / "profile.json", data)
    model_fit = costmodel.fit(data)
    write_json(out / "costmodel.json", model_fit.to_json())
    acc = costmodel.accuracy(data)
    write_json(out / "accuracy.json", acc)
    log(f"cost model: decode step MAPE {acc['affine_step_mape']:.2f}%, request MAPE {acc['affine_request_mape']:.2f}%")
    return data


def load(path):
    """Cost model for a profile directory, refit from the raw profile with the current code."""
    path = Path(path)
    if path.is_dir() and (path / "profile.json").exists():
        return costmodel.fit(json.loads((path / "profile.json").read_text(encoding="utf-8")))
    if path.is_dir():
        path = path / "costmodel.json"
    return costmodel.CostModel.from_json(json.loads(path.read_text(encoding="utf-8")))
