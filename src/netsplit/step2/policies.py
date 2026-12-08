"""Repartitioning decision rules and the controller that feeds them.

Decisions happen once per epoch (a request, or a fixed number of decode steps
in mid-request mode). Every rule sees predicted epoch costs for a few
candidate splits and the predicted cost of moving to each. With
delta_j = cost(k) - cost(j):

  greedy       move to argmin cost whenever it is cheaper (ignores C)
  myopic       move if cost(j) + C_j < cost(k)                 (next epoch only)
  forecast     move if W delta_j > m C_j + margin              (W-epoch forecast)
  breakeven    move once sum of positive delta_j >= m C_j      (ski rental, 2-competitive)
  hysteresis   D_j <- clip(D_j + delta_j, -C_j, C_j), move at C_j  (work function)
  lambda       breakeven threshold lam m C_j if forecast says long, else m C_j / lam
  randomized   breakeven threshold drawn from e^x/(e-1) on [0, 1] times m C_j
"""
import math
import random

from .costmodel import LAYERS, is_split, layers_on
from .detect import make as make_detector
from .placement import feasible, feasible_range


def best(k, costs):
    return min(costs, key=lambda j: (costs[j], abs(j - k)))


class Policy:
    name = "policy"

    def reset(self, k):
        self.moved(k)

    def moved(self, k, forced=False):
        pass

    def decide(self, k, costs, move_cost):
        return k


class Static(Policy):
    """Keep a home split; return to it whenever the cap allows."""

    def __init__(self, home=14):
        self.home, self.name = home, f"static-{home}"

    def decide(self, k, costs, move_cost):
        return self.home if self.home in costs else k


class Balanced(Static):
    """Pick the cheapest split at the first decision, then keep it as home."""
    name = "static-balanced"

    def __init__(self):
        super().__init__(None)
        self.name = "static-balanced"

    def decide(self, k, costs, move_cost):
        if self.home is None:
            self.home = best(k, costs)
        return super().decide(k, costs, move_cost)


class Greedy(Policy):
    def __init__(self, min_gain=0.0, name="greedy"):
        self.min_gain, self.name = min_gain, name

    def decide(self, k, costs, move_cost):
        j = best(k, costs)
        return j if costs[j] < costs[k] * (1 - self.min_gain) - 1e-12 else k


class Myopic(Policy):
    name = "myopic"

    def decide(self, k, costs, move_cost):
        return min(costs, key=lambda j: (costs[j] + move_cost(j), abs(j - k)))


class Forecast(Policy):
    def __init__(self, window=5, m=1, margin=0.0):
        self.window, self.m, self.margin = window, m, margin
        self.name = f"forecast-w{window}" + (f"-m{m}" if m != 1 else "")

    def decide(self, k, costs, move_cost):
        j = best(k, costs)
        if j != k and self.window * (costs[k] - costs[j]) > self.m * move_cost(j) + self.margin:
            return j
        return k


class BreakEven(Policy):
    def __init__(self, m=1, margin=0.0):
        self.m, self.margin = m, margin
        self.name = "breakeven" + (f"-m{m}" if m != 1 else "")

    def moved(self, k, forced=False):
        self.acc = {}

    def threshold(self, j, delta, move_cost):
        return self.m * move_cost(j) + self.margin

    def decide(self, k, costs, move_cost):
        ready = {}
        for j in costs:
            if j == k:
                continue
            delta = costs[k] - costs[j]
            self.acc[j] = self.acc.get(j, 0.0) + delta if delta > 0 else 0.0
            if delta <= 0:
                self.forget(j)
            limit = self.threshold(j, delta, move_cost)
            if self.acc[j] > 0 and self.acc[j] >= limit:
                ready[j] = self.acc[j] / max(limit, 1e-12)
        return max(ready, key=ready.get) if ready else k

    def forget(self, j):
        pass


class LambdaRule(BreakEven):
    """Purohit, Svitkina & Kumar's robust use of a duration forecast."""

    def __init__(self, lam=0.5, window=5, m=1):
        super().__init__(m)
        self.lam, self.window, self.name = lam, window, f"lambda-{lam}"

    def threshold(self, j, delta, move_cost):
        c = self.m * move_cost(j)
        return self.lam * c if self.window * delta >= c else c / self.lam


class Randomized(BreakEven):
    """Randomized ski rental: e/(e-1)-competitive against an oblivious adversary."""

    def __init__(self, m=1, seed=0):
        super().__init__(m)
        self.rng, self.draws, self.name = random.Random(seed), {}, "randomized"

    def moved(self, k, forced=False):
        super().moved(k, forced)
        self.draws = {}

    def forget(self, j):
        self.draws.pop(j, None)

    def threshold(self, j, delta, move_cost):
        if j not in self.draws:
            self.draws[j] = math.log(1 + self.rng.random() * (math.e - 1))
        return self.draws[j] * self.m * move_cost(j)


class Hysteresis(Policy):
    """Work-function counter; for two splits it is 3-competitive (optimal)."""
    name = "hysteresis"

    def moved(self, k, forced=False):
        self.d = {}

    def decide(self, k, costs, move_cost):
        ready = {}
        for j in costs:
            if j == k:
                continue
            c = max(move_cost(j), 1e-12)
            d = self.d.get(j, -c) + costs[k] - costs[j]
            self.d[j] = min(max(d, -c), c)
            if self.d[j] >= c:
                ready[j] = self.d[j] / c
        return max(ready, key=ready.get) if ready else k


POLICIES = {
    "static-14": lambda seed: Static(14),
    "static-balanced": lambda seed: Balanced(),
    "greedy": lambda seed: Greedy(),
    "petals-gate": lambda seed: Greedy(0.2, "petals-gate"),
    "myopic": lambda seed: Myopic(),
    "forecast-w5": lambda seed: Forecast(5),
    "forecast-w5-m2": lambda seed: Forecast(5, m=2),
    "breakeven": lambda seed: BreakEven(),
    "breakeven-m2": lambda seed: BreakEven(m=2),
    "hysteresis": lambda seed: Hysteresis(),
    "lambda-0.5": lambda seed: LambdaRule(0.5),
    "randomized": lambda seed: Randomized(seed=seed),
}


def make_policy(name, seed=0):
    return POLICIES[name](seed)


class Estimator:
    """Online per-GPU slowdown factors and link delay from observed stage times."""

    def __init__(self, model, detector="cusum", noise_scale=1.0):
        self.model = model
        self.noise = model.p.get("noise", {}).get("stage_cv", 0.01) * noise_scale
        self.detectors = [make_detector(detector, self.noise) for _ in (0, 1)]
        self.alpha_ms, self.alarms = 0.0, [[], []]
        self.epoch, self.truth = 0, None

    @property
    def sigma(self):
        if self.truth is not None:
            return self.truth[0]
        return tuple(math.exp(d.level) for d in self.detectors)

    def observe(self, k, decode):
        """decode: mean per-step stage/handoff milliseconds for the last epoch at split k."""
        for g, n in enumerate(layers_on(k)):
            stage = decode.get(f"gpu{g}_stage_ms")
            if n and stage:
                y = math.log(self.model.sigma_from_stage(g, n, stage))
                # Removing the fixed intercept magnifies relative stage noise in log sigma.
                a, b = self.model.p["stage"]["decode"][str(g)]["none"]
                self.detectors[g].sigma = max(self.noise * (a + b * n) / (b * n), 1e-4)
                if self.detectors[g].update(y):
                    self.alarms[g].append(self.epoch)
        if is_split(k) and decode.get("return_ms") is not None and "return_ms" in self.model.p:
            # The handoff also waits for a time-sliced GPU 0; the return hop does not.
            self.alpha_ms = max(0.0, decode["return_ms"] - self.model.p["return_ms"]["decode"])
        elif is_split(k) and decode.get("handoff_ms") is not None:
            ret = decode.get("return_ms") or 0.0
            self.alpha_ms = max(0.0, (decode["handoff_ms"] - self.model.p["copy_ms"]["decode"] + ret) / 2)
        self.epoch += 1

    def probe(self, alpha_ms):
        self.alpha_ms = alpha_ms

    def set_truth(self, sigma, alpha_ms):
        self.truth = (tuple(sigma), alpha_ms)
        self.alpha_ms = alpha_ms


class Controller:
    def __init__(self, model, policy, detector="cusum", steps=None, scale=1.0, k=14, noise_scale=1.0):
        self.model, self.policy, self.steps, self.scale = model, policy, steps, scale
        self.estimator = Estimator(model, detector, noise_scale)
        self.move_ratio = 1.0
        policy.reset(k)

    def candidates(self, k, cap):
        lo, hi = feasible_range(cap)
        cands = {lo, hi}
        if lo <= LAYERS // 2 <= hi:
            cands.add(LAYERS // 2)
        if feasible(k, cap):
            cands.add(k)
        return sorted(cands)

    def costs(self, cands):
        e = self.estimator
        return {j: self.model.epoch_s(j, self.steps, alpha_ms=e.alpha_ms, sigma=e.sigma) for j in cands}

    def move_cost(self, k, j):
        return self.move_ratio * self.model.move_s(k, j, self.scale)

    def observe(self, k, decode):
        self.estimator.observe(k, decode)

    def observe_move(self, k_from, k_to, seconds):
        predicted = self.model.move_s(k_from, k_to, self.scale)
        if predicted > 0 and seconds > 0:
            self.move_ratio = 0.5 * self.move_ratio + 0.5 * seconds / predicted

    def decide(self, k, cap):
        """Return (target split, forced) for the next epoch."""
        cands = self.candidates(k, cap)
        costs = self.costs(cands)
        if not feasible(k, cap):
            target = min(cands, key=lambda j: (costs[j] + self.move_cost(k, j), abs(j - k)))
            self.policy.moved(target, forced=True)
            return target, True
        target = self.policy.decide(k, costs, lambda j: self.move_cost(k, j))
        if target != k:
            self.policy.moved(target)
        return target, False
