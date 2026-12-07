"""Movable contiguous placement of Qwen2 decoder layers on two devices.

Layers [:k] run on device 0 and [k:] on device 1, for any k in 0..28. The
embeddings, rotary tables, final norm and head are replicated on both devices,
so k=0 and k=28 are single-device placements with no handoff. A split
placement crosses the link twice per forward: the hidden state from device 0
to device 1, and the sampled token back to device 0 for the next step.
Weights move only through move_to(); passing the live cache also moves the
KV entries of every moved layer, which allows repartitioning mid-generation.
"""
import copy
from contextlib import nullcontext
import time

import torch
from transformers.cache_utils import DynamicCache

from ..runner import require_version

LAYERS = 28


class StageEvents:
    """CUDA events bracketing each device's layer stage and both link crossings."""

    def __init__(self, devices, enabled):
        self.devices, self.enabled, self.events = devices, enabled, {}

    def mark(self, name, owner):
        if self.enabled:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.devices[owner]))
            self.events[name] = event

    def ms(self, start, end):
        if start in self.events and end in self.events:
            return self.events[start].elapsed_time(self.events[end])
        return None

    def resolve(self):
        if not self.enabled:
            return {}
        return {"gpu0_stage_ms": self.ms("stage0_start", "stage0_end"),
                "gpu1_stage_ms": self.ms("stage1_start", "stage1_end"),
                "handoff_ms": self.ms("copy_start", "copy_end"),
                "return_ms": self.ms("return_start", "return_end")}


def feasible(k, cap):
    return 0 <= k <= LAYERS and k <= cap[0] and LAYERS - k <= cap[1]


def feasible_range(cap):
    """Smallest and largest feasible k under a per-device decoder-layer cap."""
    lo, hi = max(0, LAYERS - cap[1]), min(LAYERS, cap[0])
    if lo > hi:
        raise ValueError(f"Cap {cap} cannot hold {LAYERS} layers")
    return lo, hi


class MovableSplit:
    def __init__(self, model, k=14, devices=("cuda:0", "cuda:1"), cap=(LAYERS, LAYERS), link=None):
        require_version()
        if len(model.model.layers) != LAYERS:
            raise ValueError("Expected 28 decoder layers")
        self.model = model.eval().requires_grad_(False)
        self.devices = tuple(torch.device(d) for d in devices)
        self.cuda = all(d.type == "cuda" for d in self.devices)
        if self.cuda and self.devices[0] == self.devices[1]:
            raise ValueError("Two different CUDA devices required")
        self.cap, self.link = tuple(cap), link
        if not feasible(k, self.cap):
            raise ValueError(f"Split {k} violates cap {self.cap}")
        m = model.model
        tied = model.lm_head.weight is m.embed_tokens.weight
        self.embed, self.rotary, self.norm, self.head = [], [], [], []
        for device in self.devices:
            embed = copy.deepcopy(m.embed_tokens).to(device)
            head = copy.deepcopy(model.lm_head).to(device)
            if tied:
                head.weight = embed.weight
            self.embed.append(embed)
            self.head.append(head)
            self.rotary.append(copy.deepcopy(m.rotary_emb).to(device))
            self.norm.append(copy.deepcopy(m.norm).to(device))
        self.k = k
        for i, layer in enumerate(m.layers):
            layer.to(self.devices[self.owner(i)])
        self.layer_bytes = [sum(p.numel() * p.element_size() for p in layer.parameters())
                            for layer in m.layers]

    def owner(self, i, k=None):
        return int(i >= (self.k if k is None else k))

    def feasible(self, k):
        return feasible(k, self.cap)

    def set_cap(self, cap):
        """Change the per-device layer cap; returns whether the current split still fits."""
        feasible_range(cap)
        self.cap = tuple(cap)
        return self.feasible(self.k)

    def context(self, owner):
        return torch.cuda.device(self.devices[owner]) if self.cuda else nullcontext()

    def synchronize(self):
        if self.cuda:
            for d in self.devices:
                torch.cuda.synchronize(d)

    def move_bytes(self, k_new, cache=None):
        moved = range(min(self.k, k_new), max(self.k, k_new))
        total = sum(self.layer_bytes[i] for i in moved)
        if cache is not None:
            total += sum(cache.key_cache[i].numel() * cache.key_cache[i].element_size() * 2
                         for i in moved if i < len(cache.key_cache))
        return total

    def move_to(self, k_new, cache=None):
        """Move the layers between the old and new split; returns elapsed seconds."""
        if not self.feasible(k_new):
            raise ValueError(f"Split {k_new} violates cap {self.cap}")
        if k_new == self.k:
            return 0.0
        target = self.devices[0 if k_new > self.k else 1]
        nbytes = self.move_bytes(k_new, cache)
        self.synchronize()
        started = time.perf_counter()
        for i in range(min(self.k, k_new), max(self.k, k_new)):
            self.model.model.layers[i].to(target)
            if cache is not None and i < len(cache.key_cache):
                cache.key_cache[i] = cache.key_cache[i].to(target)
                cache.value_cache[i] = cache.value_cache[i].to(target)
        self.synchronize()
        if self.link is not None:
            remaining = self.link.migration_s(nbytes) - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)
        self.k = k_new
        return time.perf_counter() - started

    def verify_placement(self, cache=None):
        for i, layer in enumerate(self.model.model.layers):
            device = self.devices[self.owner(i)]
            assert all(t.device == device for t in list(layer.parameters()) + list(layer.buffers())), f"layer {i+1}"
        if cache is not None:
            for i, (key, value) in enumerate(zip(cache.key_cache, cache.value_cache)):
                device = self.devices[self.owner(i)]
                assert key.device == value.device == device, f"KV layer {i+1}"
        return {"k": self.k, "cap": list(self.cap),
                "layers": [str(self.devices[self.owner(i)]) for i in range(LAYERS)]}

    def _handoff(self, src, dst, x, causal, pos, cp, rope, ev):
        target = self.devices[dst]
        with self.context(dst):
            if self.cuda:
                torch.cuda.current_stream(target).wait_stream(torch.cuda.current_stream(self.devices[src]))
            ev.mark("copy_start", dst)
            x = x.to(target, non_blocking=True)
            causal = causal.to(target, non_blocking=True) if causal is not None else None
            pos, cp = pos.to(target, non_blocking=True), cp.to(target, non_blocking=True)
            rope = tuple(r.to(target, non_blocking=True) for r in rope)
            if self.link is not None:
                self.link.transfer(target, x.numel() * x.element_size())
            ev.mark("copy_end", dst)
        return x, causal, pos, cp, rope

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask, cache=None, timed=True):
        cache = DynamicCache() if cache is None else cache
        m = self.model.model
        first, last = int(self.k == 0), int(self.k < LAYERS)
        ev = StageEvents(self.devices, timed and self.cuda)
        device = self.devices[first]
        with self.context(first):
            if first != last and self.link is not None:
                ev.mark("return_start", first)
                self.link.transfer(device, input_ids.numel() * input_ids.element_size())
                ev.mark("return_end", first)
            ids, mask = input_ids.to(device), attention_mask.to(device)
            x = self.embed[first](ids)
            seen = cache.get_seq_length()
            cp = torch.arange(seen, seen + ids.shape[1], device=device)
            pos = mask.long().cumsum(-1) - 1
            pos.masked_fill_(mask == 0, 0)
            pos = pos[:, -ids.shape[1]:]
            causal = m._update_causal_mask(mask, x, cp, cache, False)
            rope = self.rotary[first](x, pos)
            ev.mark(f"stage{first}_start", first)
        current = first
        for i, layer in enumerate(m.layers):
            owner = self.owner(i)
            if owner != current:
                ev.mark(f"stage{current}_end", current)
                x, causal, pos, cp, rope = self._handoff(current, owner, x, causal, pos, cp, rope, ev)
                current = owner
                ev.mark(f"stage{current}_start", current)
            with self.context(owner):
                x = layer(x, attention_mask=causal, position_ids=pos, past_key_value=cache,
                          use_cache=True, cache_position=cp, position_embeddings=rope)[0]
        with self.context(current):
            ev.mark(f"stage{current}_end", current)
            logits = self.head[current](self.norm[current](x[:, -1:, :]))[:, -1, :].float()
        return logits, cache, ev
