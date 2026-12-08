"""Profiler and split policies. Pure Python, so it is shared by GPU runs and the simulator.

Per-token time model (sequential two-stage decode, one batch in flight):
    T(s) = max(floor, s * a + (n - s) * b + overhead)
where a, b are GPU A / GPU B per-layer times observed by the profiler and floor is the
lowest step time observed (the CPU kernel-launch floor). At batch 1 the GPUs can idle
between launches, so a slower GPU stage need not slow the step, and moving layers cannot
beat the launch floor. Found experimentally on Qwen2.5-0.5B: a 1.47x GPU A slowdown left
the step time unchanged, and the floor-free model predicted savings that did not exist. Activation
traffic between the GPUs is one small message per token regardless of s, so it is
inside the split-independent overhead.

Moving from split s to s' copies |s - s'| layers' weights plus their KV cache:
    copy(s -> s') = |s - s'| * (layer_bytes + kv_bytes_per_layer) / link_bandwidth + fixed

Cost-aware rule (ours): move iff tokens_left * (T(s) - T(s')) > margin * copy(s -> s').
Naive: move whenever T(s') is faster per token, ignoring copy time.
Both share the same minimum relative gain and cooldown, so only copy awareness differs.
"""
from collections import deque
from dataclasses import dataclass
import statistics


class Profiler:
    """Rolling median of per-layer times; reset after every move."""
    def __init__(self, window=16, min_samples=8):
        self.window, self.min_samples = window, min_samples
        self.samples = deque(maxlen=window)
        self.floor_ms = float("inf")  # survives reset(): a property of the host, not the split

    def reset(self):
        self.samples.clear()

    def observe(self, split, n_layers, gpu_a_ms, gpu_b_ms, step_ms):
        overhead = max(0.0, step_ms - gpu_a_ms - gpu_b_ms)
        self.samples.append((gpu_a_ms / split, gpu_b_ms / (n_layers - split), overhead, step_ms))
        if self.ready():
            self.floor_ms = min(self.floor_ms, statistics.median(x[3] for x in self.samples))

    def ready(self):
        return len(self.samples) >= self.min_samples

    def estimate(self):
        a, b, o, _ = zip(*self.samples)
        return statistics.median(a), statistics.median(b), statistics.median(o)


@dataclass
class State:
    split: int
    n_layers: int
    min_split: int
    max_split: int
    a_ms: float          # GPU A per-layer time (includes any slowdown)
    b_ms: float          # GPU B per-layer time
    overhead_ms: float
    tokens_left: int
    layer_bytes: int
    kv_bytes_per_layer: int
    link_gbps: float     # profiler's measured effective bandwidth
    fixed_move_s: float = 0.0
    floor_ms: float = 0.0  # lowest observed step time (launch floor); 0 disables


def step_ms(state, split):
    return max(state.floor_ms, split * state.a_ms + (state.n_layers - split) * state.b_ms + state.overhead_ms)


def copy_s(state, split):
    moved = abs(split - state.split)
    if moved == 0:
        return 0.0
    nbytes = moved * (state.layer_bytes + state.kv_bytes_per_layer)
    return nbytes * 8 / (state.link_gbps * 1e9) + state.fixed_move_s


def candidates(state):
    return [s for s in range(state.min_split, state.max_split + 1) if s != state.split]


class Fixed:
    name = "fixed"

    def decide(self, state):
        return None


class Naive:
    """Moves whenever another split is faster per token; ignores copy time."""
    name = "naive"

    def __init__(self, min_gain=0.03):
        self.min_gain = min_gain

    def decide(self, state):
        now = step_ms(state, state.split)
        best = min(candidates(state), key=lambda s: step_ms(state, s), default=None)
        if best is not None and now - step_ms(state, best) > self.min_gain * now:
            return best
        return None


class CostAware:
    """Ours: moves only when the remaining tokens repay the copy, with a margin."""
    name = "ours"

    def __init__(self, min_gain=0.03, margin=1.25):
        self.min_gain, self.margin = min_gain, margin

    def net_gain_s(self, state, split):
        saved_ms = step_ms(state, state.split) - step_ms(state, split)
        return state.tokens_left * saved_ms / 1000 - self.margin * copy_s(state, split)

    def decide(self, state):
        now = step_ms(state, state.split)
        good = [s for s in candidates(state)
                if now - step_ms(state, s) > self.min_gain * now and self.net_gain_s(state, s) > 0]
        return max(good, key=lambda s: self.net_gain_s(state, s), default=None)


class CostAwareStatic(CostAware):
    """Ours, but the link estimate is measured once at request start (no live updates)."""
    name = "ours-static"


POLICIES = {"fixed": Fixed, "naive": Naive, "ours": CostAware, "ours-static": CostAwareStatic}


def break_even_tokens(saved_ms_per_token, copy_seconds):
    """Tokens left needed before a move pays for itself."""
    return float("inf") if saved_ms_per_token <= 0 else copy_seconds * 1000 / saved_ms_per_token
