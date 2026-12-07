"""Emulated link, GPU contention and per-request condition timelines.

The link delay runs as a calibrated spin kernel on the receiving stream, so it
delays the dependent GPU work without forcing a host synchronization. Cluster
nodes give no root access, so this replaces kernel-level traffic shaping.
Contention comes from a separate process per GPU issuing matrix multiplies;
the driver time-slices it against the inference process.
"""
import math
import multiprocessing
import random
import statistics
import time

import torch

_CYCLES_PER_MS = {}


def calibrate_sleep(device, reps=5):
    """Spin-kernel cycles per millisecond on one device (GPU clocks vary by node)."""
    with torch.cuda.device(device):
        torch.cuda._sleep(1000)
        rates = []
        for _ in range(reps):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            torch.cuda._sleep(20_000_000)
            end.record()
            end.synchronize()
            rates.append(20_000_000 / start.elapsed_time(end))
    _CYCLES_PER_MS[torch.device(device).index] = statistics.median(rates)
    return _CYCLES_PER_MS[torch.device(device).index]


def gpu_sleep(device, seconds):
    index = torch.device(device).index
    if index not in _CYCLES_PER_MS:
        calibrate_sleep(device)
    torch.cuda._sleep(int(seconds * 1000 * _CYCLES_PER_MS[index]))


def spin(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


class Link:
    """Per-crossing delay alpha + bytes/beta; optional bandwidth floor for weight moves."""

    def __init__(self, alpha_ms=0.0, beta_gbps=None, migration_gbps=None):
        self.alpha_ms, self.beta_gbps, self.migration_gbps = alpha_ms, beta_gbps, migration_gbps

    def delay_s(self, nbytes):
        bandwidth = nbytes * 8 / (self.beta_gbps * 1e9) if self.beta_gbps else 0.0
        return self.alpha_ms / 1000 + bandwidth

    def migration_s(self, nbytes):
        return nbytes * 8 / (self.migration_gbps * 1e9) if self.migration_gbps else 0.0

    def transfer(self, device, nbytes):
        seconds = self.delay_s(nbytes)
        if seconds <= 0:
            return
        if torch.device(device).type == "cuda":
            gpu_sleep(device, seconds)
        else:
            spin(seconds)


# Contention levels: (matrix size, duty cycle within each period).
LEVELS = {"none": (0, 0.0), "mild": (2048, 0.35), "strong": (4096, 1.0)}
PERIOD_S = 0.02


def _contend(index, size, duty, stop, ready):
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    mats = {n: (torch.randn(n, n, device=device), torch.randn(n, n, device=device), torch.empty(n, n, device=device))
            for n in sorted({s for s, _ in LEVELS.values() if s})}
    torch.cuda.synchronize(device)
    ready.set()
    while not stop.is_set():
        n, d = int(size.value), duty.value
        if n == 0 or d <= 0:
            time.sleep(0.002)
            continue
        a, b, out = mats[n]
        start = time.perf_counter()
        while time.perf_counter() - start < d * PERIOD_S:
            torch.mm(a, b, out=out)
            torch.cuda.synchronize(device)
        if d < 1:
            time.sleep((1 - d) * PERIOD_S)


class Contender:
    """One background process per GPU; set(gpu, level) switches its load."""

    def __init__(self, gpus=(0, 1)):
        ctx = multiprocessing.get_context("spawn")
        self.stop, self.levels, self.procs, self.state = ctx.Event(), {}, [], {}
        for g in gpus:
            size, duty, ready = ctx.Value("i", 0), ctx.Value("d", 0.0), ctx.Event()
            p = ctx.Process(target=_contend, args=(g, size, duty, self.stop, ready), daemon=True)
            p.start()
            if not ready.wait(120):
                raise RuntimeError(f"Contender on GPU {g} failed to start")
            self.levels[g], self.state[g] = (size, duty), "none"
            self.procs.append(p)

    def set(self, gpu, level):
        size, duty = self.levels[gpu]
        size.value, duty.value = LEVELS[level]
        self.state[gpu] = level

    def apply(self, condition):
        for g, level in enumerate(condition["contend"]):
            if self.state.get(g) != level:
                self.set(g, level)

    def close(self):
        self.stop.set()
        for p in self.procs:
            p.join(10)
            if p.is_alive():
                p.terminate()


def condition(contend=("none", "none"), alpha_ms=0.0, cap=(28, 28)):
    return {"contend": list(contend), "alpha_ms": float(alpha_ms), "cap": list(cap)}


def scenario(name, epochs, **info):
    return {"name": name, "epochs": epochs, **info}


def slow(gpu, level):
    return ("none", level) if gpu else (level, "none")


def long_slowdown(n=40, start=8, length=20, gpu=0, level="strong", cap=(20, 20), name=None):
    epochs = [condition(slow(gpu, level) if start <= t < start + length else ("none", "none"), cap=cap)
              for t in range(n)]
    return scenario(name or f"long-{level}", epochs)


def bursts(n=40, burst=2, gap=4, gpu=0, level="strong", cap=(20, 20), name=None):
    epochs = [condition(slow(gpu, level) if t % (burst + gap) >= gap else ("none", "none"), cap=cap)
              for t in range(n)]
    return scenario(name or f"bursts-{burst}", epochs)


def alternating(n=40, period=10, level="strong", cap=(20, 20)):
    epochs = [condition(slow((t // period) % 2, level), cap=cap) for t in range(n)]
    return scenario("alternating", epochs)


def network(n=40, alpha_ms=4.0, cap=(20, 20)):
    """Delay appears, the cap lifts so one GPU suffices, then delay ends and the cap returns."""
    epochs = []
    for t in range(n):
        delayed = n // 5 <= t < 4 * n // 5
        lifted = 2 * n // 5 <= t < 3 * n // 5
        epochs.append(condition(alpha_ms=alpha_ms if delayed else 0.0, cap=(28, 28) if lifted else cap))
    return scenario("network", epochs)


def memory(n=40, level="strong"):
    """A co-tenant takes GPU 0 memory (forced move), then GPU 0 frees up while GPU 1 is slowed."""
    epochs = []
    for t in range(n):
        cap = (8, 28) if n // 4 <= t < n // 2 else (20, 20)
        contend = slow(1, level) if 5 * n // 8 <= t < 7 * n // 8 else ("none", "none")
        epochs.append(condition(contend, cap=cap))
    return scenario("memory", epochs)


def random_episodes(n=200, mean_healthy=10, mean_slow=6, dist="exp", cap=(20, 20), seed=0):
    """Alternating healthy/slow episodes with exponential or heavy-tailed (Lomax) lengths."""
    rng = random.Random(seed)

    def length(mean):
        if dist == "exp":
            return max(1, round(rng.expovariate(1 / mean)))
        shape = 1.5  # Lomax mean = scale / (shape - 1)
        return max(1, round(mean * (shape - 1) * ((1 - rng.random()) ** (-1 / shape) - 1)))

    epochs, slowed = [], False
    while len(epochs) < n:
        if slowed:
            contend = slow(rng.randrange(2), rng.choice(["mild", "strong"]))
            epochs += [condition(contend, cap=cap)] * length(mean_slow)
        else:
            epochs += [condition(cap=cap)] * length(mean_healthy)
        slowed = not slowed
    return scenario(f"random-{dist}", epochs[:n], seed=seed)


def healthy(n=40, cap=(20, 20)):
    return scenario("healthy", [condition(cap=cap) for _ in range(n)])


def families(n=40, seed=0):
    """Scenario families for policy comparison; random ones vary with the seed."""
    return [long_slowdown(n), long_slowdown(n, level="mild"), bursts(n, burst=1, gap=3),
            bursts(n, burst=4, gap=4), alternating(n), network(n), memory(n),
            random_episodes(5 * n, dist="exp", seed=seed), random_episodes(5 * n, dist="lomax", seed=seed)]


def change_points(epochs, gpu):
    """Indices where the contention level on one GPU changes."""
    return [t for t in range(1, len(epochs)) if epochs[t]["contend"][gpu] != epochs[t - 1]["contend"][gpu]]
