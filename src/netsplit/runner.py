"""Explicit Qwen2 blocks using the pinned Transformers 4.46.3 layer API.

Report layers are one-based. Split s means Python layers[:s] on device 0,
layers[s:] on device 1. Groups 13-14 and 15-16 are indices [12:14], [14:16].
DynamicCache holds one K/V pair per original layer index on its owner device.
"""
import copy
from contextlib import nullcontext

import torch
import transformers
from transformers.cache_utils import DynamicCache


def require_version():
    if transformers.__version__ != "4.46.3":
        raise RuntimeError("NetSplit requires transformers==4.46.3 (private Qwen layer API)")


class Events:
    def __init__(self, devices, enabled):
        self.enabled, self.devices, self.events = enabled, devices, {}

    def mark(self, name, owner):
        if self.enabled:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.devices[owner]))
            self.events[name] = event

    def ms(self, start, end):
        return self.events[start].elapsed_time(self.events[end]) if self.enabled else None

    def resolve(self, anchor=None):
        if not self.enabled:
            return {}
        result = {f"gpu{i}_stage_ms": self.ms(f"stage{i}_start", f"stage{i}_end") for i in (0, 1)}
        result.update({f"layers_{a}_{b}_ms": self.ms(f"group{a}_start", f"group{a}_end")
                       for a, b in ((13, 14), (15, 16))})
        result["boundary_copy_ms"] = self.ms("copy_start", "copy_end")
        if "inject_start" in self.events and anchor is not None:
            result["inject_gpu_start_s"] = anchor.elapsed_time(self.events["inject_start"]) / 1000
            result["inject_gpu_end_s"] = anchor.elapsed_time(self.events["inject_end"]) / 1000
        return result


class Injector:
    """Three fixed buffers; torch.mm(out=...) executes on the layer's stream."""
    def __init__(self, size, dtype, device):
        if size < 1:
            raise ValueError("Matrix size must be positive, including in healthy controls")
        self.size, self.dtype, self.device = size, dtype, torch.device(device)
        self.a = torch.full((size, size), 0.01, device=device, dtype=dtype)
        self.b = torch.full_like(self.a, 0.02)
        self.out = torch.empty_like(self.a)
        self.bytes = sum(t.numel() * t.element_size() for t in (self.a, self.b, self.out))
        self.calls = 0

    def run(self):
        torch.mm(self.a, self.b, out=self.out)
        self.calls += 1


class FixedSplit:
    def __init__(self, model, split=14, devices=("cuda:0", "cuda:1"), injector=None):
        require_version()
        if split not in (12, 14, 16) or len(model.model.layers) != 28:
            raise ValueError("Expected 28 layers and split 12, 14, or 16")
        self.model = model.eval().requires_grad_(False)
        self.split = split
        self.devices = tuple(torch.device(d) for d in devices)
        self.cuda = all(d.type == "cuda" for d in self.devices)
        if self.cuda and self.devices[0] == self.devices[1]:
            raise ValueError("Two different CUDA devices required")
        self.injector = injector
        self.was_tied = model.lm_head.weight is model.model.embed_tokens.weight
        if self.was_tied:
            # A frozen identical replica on GPU1 avoids moving the embeddings
            # through their shared Parameter. Placement is fixed in every run.
            model.lm_head = copy.deepcopy(model.lm_head)
        model.model.embed_tokens.to(self.devices[0])
        model.model.rotary_emb.to(self.devices[0])
        for i, layer in enumerate(model.model.layers):
            layer.to(self.devices[int(i >= split)])
        model.model.norm.to(self.devices[1])
        model.lm_head.to(self.devices[1])
        self.verify_placement()
        if self.was_tied and not torch.equal(model.lm_head.weight.cpu(), model.model.embed_tokens.weight.cpu()):
            raise AssertionError("Tied head replica differs from embeddings")

    def context(self, owner):
        return torch.cuda.device(self.devices[owner]) if self.cuda else nullcontext()

    def synchronize(self):
        if self.cuda:
            for d in self.devices:
                torch.cuda.synchronize(d)

    def verify_placement(self, cache=None):
        layout = {}
        modules = [("embeddings", self.model.model.embed_tokens, 0),
                   ("rotary", self.model.model.rotary_emb, 0),
                   ("final_norm", self.model.model.norm, 1), ("head", self.model.lm_head, 1)]
        modules += [(f"layer_{i+1}", layer, int(i >= self.split))
                    for i, layer in enumerate(self.model.model.layers)]
        for name, module, owner in modules:
            tensors = list(module.parameters()) + list(module.buffers())
            assert all(t.device == self.devices[owner] for t in tensors), name
            layout[name] = str(self.devices[owner])
        kv = []
        if cache is not None:
            assert len(cache.key_cache) == 28
            for i, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
                device = self.devices[int(i >= self.split)]
                assert k.device == v.device == device, f"KV layer {i+1}"
                kv.append({"layer": i+1, "device": str(device), "dtype": str(k.dtype),
                           "value_dtype": str(v.dtype), "shape": list(k.shape)})
        return {"modules": layout, "kv_cache": kv, "original_weights_tied": self.was_tied,
                "head_policy": "frozen independent head on GPU1; identical replica when tied"}

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask, cache=None, inject=False, timed=True):
        cache = DynamicCache() if cache is None else cache
        m = self.model.model
        ev = Events(self.devices, timed and self.cuda)
        with self.context(0):
            ids = input_ids.to(self.devices[0])
            mask = attention_mask.to(self.devices[0])
            x = m.embed_tokens(ids)
            seen = cache.get_seq_length()
            cp = torch.arange(seen, seen + ids.shape[1], device=self.devices[0])
            pos = mask.long().cumsum(-1) - 1
            pos.masked_fill_(mask == 0, 0)
            pos = pos[:, -ids.shape[1]:]
            causal = m._update_causal_mask(mask, x, cp, cache, False)
            rope = m.rotary_emb(x, pos)
            ev.mark("stage0_start", 0)
            first_injection = True
            for i in range(self.split):
                if i in (12, 14):
                    ev.mark(f"group{i+1}_start", 0)
                x = m.layers[i](x, attention_mask=causal, position_ids=pos,
                                past_key_value=cache, use_cache=True,
                                cache_position=cp, position_embeddings=rope)[0]
                if inject:
                    if self.injector is None:
                        raise RuntimeError("Missing injector")
                    if first_injection:
                        ev.mark("inject_start", 0)
                        first_injection = False
                    self.injector.run()
                    if i == self.split - 1:
                        ev.mark("inject_end", 0)
                if i in (13, 15):
                    ev.mark(f"group{i}_end", 0)
            ev.mark("stage0_end", 0)
        with self.context(1):
            if self.cuda:
                # Explicit dependency plus PyTorch cross-device copy ordering.
                stream = torch.cuda.current_stream(self.devices[1])
                if ev.enabled:
                    stream.wait_event(ev.events["stage0_end"])
                else:
                    stream.wait_stream(torch.cuda.current_stream(self.devices[0]))
            ev.mark("copy_start", 1)
            x = x.to(self.devices[1], non_blocking=True)
            causal = causal.to(self.devices[1], non_blocking=True) if causal is not None else None
            pos, cp = pos.to(self.devices[1], non_blocking=True), cp.to(self.devices[1], non_blocking=True)
            rope = tuple(r.to(self.devices[1], non_blocking=True) for r in rope)
            ev.mark("copy_end", 1)
            # GPU1 timing starts only after all of its inputs are ready.
            ev.mark("stage1_start", 1)
            for i in range(self.split, 28):
                if i in (12, 14):
                    ev.mark(f"group{i+1}_start", 1)
                x = m.layers[i](x, attention_mask=causal, position_ids=pos,
                                past_key_value=cache, use_cache=True,
                                cache_position=cp, position_embeddings=rope)[0]
                if i in (13, 15):
                    ev.mark(f"group{i}_end", 1)
            ev.mark("stage1_end", 1)
            logits = self.model.lm_head(m.norm(x[:, -1:, :]))[:, -1, :].float()
        return logits, cache, ev
