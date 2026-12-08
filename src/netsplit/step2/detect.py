"""Online detectors deciding when a GPU's per-layer slowdown level has changed.

Each detector consumes y = log(sigma), the log per-layer slowdown factor of one
GPU per epoch, and keeps an accepted `level`. update() returns True when it
accepts a new level. sigma_noise is the per-epoch standard deviation of y
under steady conditions, taken from the healthy profile.
"""
import math
import statistics

import numpy as np


class Detector:
    name = "base"

    def __init__(self, sigma_noise=0.02, level=0.0):
        self.sigma = max(sigma_noise, 1e-4)
        self.reset(level)

    def reset(self, level=0.0):
        self.level = level

    def accept(self, level):
        self.reset(level)
        return True


class Raw(Detector):
    """No filtering: every observation becomes the estimate."""
    name = "raw"

    def update(self, y):
        changed = abs(y - self.level) > 1e-12
        self.level = y
        return changed


class Ewma(Detector):
    """Exponentially weighted estimate; no alarm, the estimate drifts continuously."""
    name = "ewma"

    def __init__(self, sigma_noise=0.02, level=0.0, lam=0.3):
        self.lam = lam
        super().__init__(sigma_noise, level)

    def update(self, y):
        self.level = self.lam * y + (1 - self.lam) * self.level
        return True


class RunRule(Detector):
    """Draft rule: n consecutive observations beyond a ratio threshold in one direction."""
    name = "run-rule"

    def __init__(self, sigma_noise=0.02, level=0.0, n=3, ratio=1.2):
        self.n, self.threshold = n, math.log(ratio)
        super().__init__(sigma_noise, level)

    def reset(self, level=0.0):
        self.level, self.run = level, []

    def update(self, y):
        d = y - self.level
        if abs(d) <= self.threshold or (self.run and (self.run[-1] - self.level) * d < 0):
            self.run = [y] if abs(d) > self.threshold else []
            return False
        self.run.append(y)
        if len(self.run) >= self.n:
            return self.accept(statistics.median(self.run))
        return False


class SlidingMedian(Detector):
    """Median of the last w observations beyond a ratio threshold (fires on 3 of 5)."""
    name = "median"

    def __init__(self, sigma_noise=0.02, level=0.0, w=5, ratio=1.2):
        self.w, self.threshold = w, math.log(ratio)
        super().__init__(sigma_noise, level)

    def reset(self, level=0.0):
        self.level, self.window = level, []

    def update(self, y):
        self.window = (self.window + [y])[-self.w:]
        if len(self.window) == self.w:
            m = statistics.median(self.window)
            if abs(m - self.level) > self.threshold:
                return self.accept(m)
        return False


class Cusum(Detector):
    """Two-sided tabular CUSUM on standardized deviations (Page 1954).

    k is the allowance and h the decision threshold, both in noise standard
    deviations; k = 0.5, h = 5 gives an in-control ARL near 465 epochs.
    The new level is the mean of observations since the alarming sum left zero.
    """
    name = "cusum"

    def __init__(self, sigma_noise=0.02, level=0.0, k=0.5, h=5.0):
        self.k, self.h = k, h
        super().__init__(sigma_noise, level)

    def reset(self, level=0.0):
        self.level, self.hi, self.lo, self.hi_run, self.lo_run = level, 0.0, 0.0, [], []

    def update(self, y):
        z = (y - self.level) / self.sigma
        self.hi = max(0.0, self.hi + z - self.k)
        self.lo = max(0.0, self.lo - z - self.k)
        self.hi_run = self.hi_run + [y] if self.hi > 0 else []
        self.lo_run = self.lo_run + [y] if self.lo > 0 else []
        if self.hi > self.h:
            return self.accept(statistics.fmean(self.hi_run))
        if self.lo > self.h:
            return self.accept(statistics.fmean(self.lo_run))
        return False


class Bocpd(Detector):
    """Bayesian online change-point detection (Adams & MacKay 2007), Gaussian
    observations with known noise and a Normal prior on each segment mean.

    With a constant hazard the posterior mass at run length zero equals the
    hazard, so the alarm uses the mass on short runs (r <= w) instead, plus a
    verification that the new segment mean differs by more than min_shift.
    """
    name = "bocpd"

    def __init__(self, sigma_noise=0.02, level=0.0, hazard=1 / 50, w=2, threshold=0.6,
                 prior_sd=0.5, min_shift=math.log(1.05), max_run=200):
        self.hazard, self.w, self.threshold = hazard, w, threshold
        self.prior_var, self.min_shift, self.max_run = prior_sd ** 2, min_shift, max_run
        super().__init__(sigma_noise, level)

    def reset(self, level=0.0):
        self.level = level
        # Long steady history before the first observation: the current
        # segment starts with mean `level` known well.
        self.probs = np.array([1.0])
        self.means = np.array([level])
        self.vars = np.array([self.sigma ** 2 / 50])
        self.history = []

    def update(self, y):
        noise = self.sigma ** 2
        pred_var = self.vars + noise
        like = np.exp(-0.5 * (y - self.means) ** 2 / pred_var) / np.sqrt(2 * np.pi * pred_var)
        growth = self.probs * like * (1 - self.hazard)
        new_like = math.exp(-0.5 * (y - self.level) ** 2 / (self.prior_var + noise)) / math.sqrt(
            2 * math.pi * (self.prior_var + noise))
        change = float((self.probs * self.hazard).sum() * new_like)
        probs = np.concatenate(([change], growth))
        total = probs.sum()
        if not np.isfinite(total) or total <= 0:
            probs = np.zeros_like(probs)
            probs[0] = 1.0
        else:
            probs /= total
        post_var = 1 / (1 / np.concatenate(([self.prior_var], self.vars)) + 1 / noise)
        post_mean = post_var * (np.concatenate(([self.level], self.means)) /
                                np.concatenate(([self.prior_var], self.vars)) + y / noise)
        self.probs, self.means, self.vars = probs[:self.max_run], post_mean[:self.max_run], post_var[:self.max_run]
        self.probs /= self.probs.sum()
        self.history.append(y)
        short = float(self.probs[:self.w + 1].sum())
        if short > self.threshold and len(self.history) > self.w:
            new = statistics.fmean(self.history[-(self.w + 1):])
            if abs(new - self.level) > self.min_shift:
                return self.accept(new)
        return False


DETECTORS = {cls.name: cls for cls in (Raw, Ewma, RunRule, SlidingMedian, Cusum, Bocpd)}


def make(name, sigma_noise):
    return DETECTORS[name](sigma_noise)


def run_rule_arl(p, n=3):
    """Expected epochs until n consecutive exceedances when each has probability p."""
    return (1 - p ** n) / (p ** n * (1 - p)) if 0 < p < 1 else (n if p == 1 else math.inf)
