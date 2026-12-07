"""Step 2 runtime: a two-GPU contiguous split whose boundary can move mid-generation.

Unlike the frozen Step 1 runner, this module supports any Qwen2 depth (0.5B has 24
layers, 1.5B has 28), moves boundary layers' weights and KV cache between devices
while generation is paused, and emulates a slower interconnect for those copies.

GPU A is device 0 (first layers + embeddings); GPU B is device 1 (last layers +
norm/head). The slowdown models GPU A becoming slower: a GPU-side delay kernel
runs after every layer currently owned by device 0, so moving layers off GPU A
really removes slowed work.
"""
from contextlib import nullcontext
import copy
import time

import torch
from transformers.cache_utils import DynamicCache


def module_bytes(module):
    return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))


class Link:
    """Emulated interconnect for migration copies.

    gbps=None means the native GPU-to-GPU path (measured, not padded). Otherwise a
    copy of n bytes takes at least latency + 8n / (gbps * 1e9) seconds: the real
    copy runs, then the host waits out the remainder while generation is paused.
    """
    def __init__(self, gbps=None, latency_ms=0.0):
        if gbps is not None and gbps <= 0:
            raise ValueError("Link bandwidth must be positive")
        self.gbps, self.latency_s = gbps, latency_ms / 1000

    def seconds(self, nbytes):
        if self.gbps is None:
            return 0.0
        return self.latency_s + nbytes * 8 / (self.gbps * 1e9)

    def label(self):
        return "native" if self.gbps is None else f"{self.gbps:g} Gbps"


class Slowdown:
    """Extra per-layer work on GPU A, on the layer's own stream.

    kind="sleep":  calibrated spin kernel; level = extra ms per layer.
    kind="matmul": Step 1 style contention; level = square matrix size, one
                   torch.mm(out=...) on preallocated bf16 buffers per layer.
    """
    def __init__(self, device, kind="sleep"):
        if kind not in ("sleep", "matmul"):
            raise ValueError("Slowdown kind must be sleep or matmul")
        self.device = torch.device(device)
        self.kind = kind
        self.level = 0.0
        self.cycles_per_ms = None
        self.buffers = None

    @property
    def extra_ms(self):
        return self.level

    @extra_ms.setter
    def extra_ms(self, value):
        self.set(value)

    def set(self, level):
        self.level = level
        if self.kind == "matmul" and level > 0:
            size = int(level)
            if self.buffers is None or self.buffers[0].shape[0] != size:
                a = torch.full((size, size), 0.01, dtype=torch.bfloat16, device=self.device)
                self.buffers = (a, torch.full_like(a, 0.02), torch.empty_like(a))

    def calibrate(self):
        if self.device.type != "cuda":
            return
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            torch.cuda._sleep(1000)  # warm the kernel
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            cycles = 20_000_000
            start.record(stream)
            torch.cuda._sleep(cycles)
            end.record(stream)
            end.synchronize()
            self.cycles_per_ms = cycles / start.elapsed_time(end)

    def apply(self):
        if self.level <= 0:
            return
        if self.kind == "matmul":
            a, b, out = self.buffers
            torch.mm(a, b, out=out)
        elif self.device.type == "cuda":
            if self.cycles_per_ms is None:
                self.calibrate()
            torch.cuda._sleep(int(self.extra_ms * self.cycles_per_ms))
        else:
            time.sleep(self.extra_ms / 1000)


class DynamicSplit:
    def __init__(self, model, split, devices=("cuda:0", "cuda:1"), max_layers_per_gpu=None,
                 slowdown_kind="sleep"):
        self.model = model.eval().requires_grad_(False)
        self.layers = model.model.layers
        self.n = len(self.layers)
        self.devices = tuple(torch.device(d) for d in devices)
        self.cuda = all(d.type == "cuda" for d in self.devices)
        self.max_layers = max_layers_per_gpu or self.n
        self.min_split, self.max_split = self.n - self.max_layers, self.max_layers
        if not self.min_split <= split <= self.max_split or not 1 <= split < self.n:
            raise ValueError(f"Split {split} infeasible for {self.n} layers, cap {self.max_layers}")
        if model.lm_head.weight is model.model.embed_tokens.weight:
            model.lm_head = copy.deepcopy(model.lm_head)  # frozen replica on GPU B
        model.model.embed_tokens.to(self.devices[0])
        model.model.rotary_emb.to(self.devices[0])
        model.model.norm.to(self.devices[1])
        model.lm_head.to(self.devices[1])
        self.split = split
        for i, layer in enumerate(self.layers):
            layer.to(self.owner(i))
        self.layer_bytes = module_bytes(self.layers[0])
        self.slowdown = Slowdown(self.devices[0], slowdown_kind)
        self.slowdown_b = Slowdown(self.devices[1], slowdown_kind)  # dynamic scenarios only
        self.sync()

    def owner(self, i):
        return self.devices[int(i >= self.split)]

    def sync(self):
        if self.cuda:
            for d in self.devices:
                torch.cuda.synchronize(d)

    def context(self, index):
        return torch.cuda.device(self.devices[index]) if self.cuda else nullcontext()

    def verify(self, cache=None):
        for i, layer in enumerate(self.layers):
            want = self.owner(i)
            assert all(p.device == want for p in layer.parameters()), f"layer {i} weights"
            if cache is not None and len(cache.key_cache) > i:
                assert cache.key_cache[i].device == cache.value_cache[i].device == want, f"layer {i} KV"
        return True

    def kv_bytes(self, cache, indices):
        if cache is None:
            return 0
        return sum(cache.key_cache[i].numel() * cache.key_cache[i].element_size() * 2
                   for i in indices if len(cache.key_cache) > i)

    def reset(self, split):
        """Return to an initial placement between requests (not timed)."""
        self.move(split, cache=None, link=Link())

    @torch.inference_mode()
    def move(self, new_split, cache, link):
        """Pause generation, copy boundary layers (+KV) to the other GPU, resume."""
        if new_split == self.split:
            return None
        if not self.min_split <= new_split <= self.max_split:
            raise ValueError(f"Split {new_split} violates the per-GPU layer cap")
        lo, hi = sorted((self.split, new_split))
        indices = list(range(lo, hi))
        dst = self.devices[1] if new_split < self.split else self.devices[0]
        weight_bytes = sum(module_bytes(self.layers[i]) for i in indices)
        kv = self.kv_bytes(cache, indices)
        self.sync()
        start = time.perf_counter()
        for i in indices:
            self.layers[i].to(dst)
            if cache is not None and len(cache.key_cache) > i:
                cache.key_cache[i] = cache.key_cache[i].to(dst)
                cache.value_cache[i] = cache.value_cache[i].to(dst)
        old = self.split
        self.split = new_split
        self.sync()
        measured = time.perf_counter() - start
        emulated = link.seconds(weight_bytes + kv)
        if emulated > measured:
            time.sleep(emulated - measured)
        pause = time.perf_counter() - start
        if self.cuda:
            for d in self.devices:
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()
        self.verify(cache)
        return {"from": old, "to": new_split, "layers": [i + 1 for i in indices],
                "direction": "A->B" if dst == self.devices[1] else "B->A",
                "weight_bytes": weight_bytes, "kv_bytes": kv,
                "measured_copy_s": measured, "emulated_link_s": emulated, "pause_s": pause,
                "link": link.label()}

    @torch.inference_mode()
    def forward(self, input_ids, attention_mask, cache=None, slow=False, timed=True, slow_b=False):
        cache = DynamicCache() if cache is None else cache
        m = self.model.model
        events = {}
        timed = timed and self.cuda

        def mark(name, index):
            if timed:
                e = torch.cuda.Event(enable_timing=True)
                e.record(torch.cuda.current_stream(self.devices[index]))
                events[name] = e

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
            mark("a_start", 0)
            for i in range(self.split):
                x = self.layers[i](x, attention_mask=causal, position_ids=pos, past_key_value=cache,
                                   use_cache=True, cache_position=cp, position_embeddings=rope)[0]
                if slow:
                    self.slowdown.apply()
            mark("a_end", 0)
        with self.context(1):
            if self.cuda:
                stream = torch.cuda.current_stream(self.devices[1])
                if timed:
                    stream.wait_event(events["a_end"])
                else:
                    stream.wait_stream(torch.cuda.current_stream(self.devices[0]))
            mark("copy_start", 1)
            x = x.to(self.devices[1], non_blocking=True)
            causal = causal.to(self.devices[1], non_blocking=True) if causal is not None else None
            pos, cp = pos.to(self.devices[1], non_blocking=True), cp.to(self.devices[1], non_blocking=True)
            rope = tuple(r.to(self.devices[1], non_blocking=True) for r in rope)
            mark("b_start", 1)
            for i in range(self.split, self.n):
                x = self.layers[i](x, attention_mask=causal, position_ids=pos, past_key_value=cache,
                                   use_cache=True, cache_position=cp, position_embeddings=rope)[0]
                if slow_b:
                    self.slowdown_b.apply()
            mark("b_end", 1)
            logits = self.model.lm_head(m.norm(x[:, -1:, :]))[:, -1, :].float()
        return logits, cache, events


def resolve(events):
    """Stage times in ms; call only after the step's token reached the host."""
    if not events:
        return {}
    return {"gpu_a_ms": events["a_start"].elapsed_time(events["a_end"]),
            "gpu_b_ms": events["b_start"].elapsed_time(events["b_end"]),
            "boundary_copy_ms": events["copy_start"].elapsed_time(events["b_start"])}


@torch.inference_mode()
def probe_link(runner, link, nbytes=64 * 1024 * 1024):
    """Profiler's network measurement: time one transfer over the (emulated) link."""
    src, dst = runner.devices
    t = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=src)
    runner.sync()
    start = time.perf_counter()
    t.to(dst)
    runner.sync()
    measured = time.perf_counter() - start
    emulated = link.seconds(nbytes)
    if emulated > measured:
        time.sleep(emulated - measured)
    elapsed = time.perf_counter() - start
    del t
    return {"bytes": nbytes, "seconds": elapsed, "measured_native_s": measured,
            "gbps": nbytes * 8 / elapsed / 1e9}
