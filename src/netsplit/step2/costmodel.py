"""Placement cost model fitted from measured requests.

Per phase (prefill, decode) the step time of split k is

    T(k) = o(kind, l_first, l_last) + sum_g [n_g > 0] (a_g,l + b_g,l n_g) + [0 < k < 28] (h + L(alpha))

with n_0 = k, n_1 = 28 - k. Contention level l on GPU g has its own fitted
(a, b). o is the time outside the timed stages for a split or single-device
placement, given the contention levels of the GPUs holding the embedding
(first) and the head (last); time-slicing makes it grow on a contended GPU.
h is the base handoff copy and L(alpha) the measured extra time for an
emulated per-crossing delay alpha (two crossings, partly hidden). A request
costs T_prefill(k) + (out_tokens - 1) T_decode(k). Moving between splits costs
C = c0 + bytes / bandwidth.
"""
import math
import statistics

LAYERS = 28
PHASES = ("prefill", "decode")
LEVEL_NAMES = ("none", "mild", "strong")


def layers_on(k):
    return (k, LAYERS - k)


def is_split(k):
    return 0 < k < LAYERS


def least_squares(points):
    """Intercept and slope of y = a + b x; needs at least two distinct x values."""
    xs, ys = zip(*points)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("Need two distinct layer counts to fit a stage model")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return [my - b * mx, b]


def touch_key(k, levels):
    """Overhead table key: a split always starts on GPU 0 and ends on GPU 1;
    a single-GPU placement names its GPU."""
    if is_split(k):
        return f"split:{levels[0]}:{levels[1]}"
    g = int(k == 0)
    return f"single{g}:{levels[g]}"


def phase_ms(record, phase):
    """Host-measured milliseconds for one prefill or one mean decode step."""
    return record["ttft_s"] * 1000 if phase == "prefill" else record["decode"]["step_ms"]


class CostModel:
    def __init__(self, params, out_tokens):
        self.p, self.out_tokens = params, out_tokens

    @property
    def layer_bytes(self):
        return self.p["layer_bytes"]

    def stage_ms(self, phase, g, n, level=None, sigma=1.0):
        if n == 0:
            return 0.0
        fits = self.p["stage"][phase][str(g)]
        if level is not None and level in fits:
            a, b = fits[level]
            return a + b * n
        if level is not None and level.startswith("x"):
            sigma = float(level[1:])  # Synthetic level: healthy slope scaled, e.g. "x1.1".
        a, b = fits["none"]
        return a + sigma * b * n

    def level_sigma(self, g, level, phase="decode", n=14):
        return self.sigma_from_stage(g, n, self.stage_ms(phase, g, n, level), phase)

    def level_of(self, g, sigma, phase="decode"):
        """Nearest fitted contention level for an estimated per-layer slowdown.
        Levels whose slowdown is within 5% of a milder one cannot be told apart
        from stage times and are skipped (mild contention on GPU 0 is like this)."""
        kept = []
        for level in sorted(self.p["stage"][phase][str(g)], key=lambda lv: self.level_sigma(g, lv, phase)):
            s = self.level_sigma(g, level, phase)
            if not kept or s > 1.05 * kept[-1][1]:
                kept.append((level, s))
        return min(kept, key=lambda ls: abs(math.log(max(sigma, 1e-3)) - math.log(ls[1])))[0]

    def overhead_ms(self, phase, k, levels=None):
        """Host overhead plus waits outside the timed stages. Time-slicing a
        contended GPU adds a per-step penalty to any placement that touches it."""
        o = self.p["overhead"][phase]
        kind = "split" if is_split(k) else "single"
        table = o.get("touch")
        if not table or levels is None:
            return o[kind]
        first, last = int(k == 0), int(k < LAYERS)
        for key in (touch_key(k, levels), f"{kind}:{levels[first]}:{levels[last]}"):  # current, then older format
            if key in table:
                return table[key]
        extra = sum(table[role] - o["split"] for role in (f"split:{levels[first]}:none", f"split:none:{levels[last]}")
                    if role in table)
        return o[kind] + extra

    def link_ms(self, phase, alpha_ms):
        """Measured extra step time for a per-crossing delay alpha (two crossings).
        Below 2 alpha because the host queues the next stage's kernels during the wait."""
        points = self.p.get("link", {}).get(phase)
        if not points or alpha_ms <= 0:
            return 2 * max(alpha_ms, 0.0) if not points else 0.0
        xs, ys = [0.0] + [x for x, _ in points], [0.0] + [y for _, y in points]
        for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:]):
            if alpha_ms <= x1:
                return y0 + (y1 - y0) * (alpha_ms - x0) / (x1 - x0)
        return ys[-1] + 2 * (alpha_ms - xs[-1])

    def step_ms(self, phase, k, alpha_ms=0.0, levels=None, sigma=(1.0, 1.0)):
        touch = levels
        if touch is None and self.p["overhead"][phase].get("touch"):
            touch = [self.level_of(g, sigma[g]) for g in (0, 1)]
        t = self.overhead_ms(phase, k, touch)
        for g, n in enumerate(layers_on(k)):
            t += self.stage_ms(phase, g, n, levels[g] if levels else None, sigma[g])
        if is_split(k):
            t += self.p["copy_ms"][phase] + self.link_ms(phase, alpha_ms)
        return t

    def epoch_s(self, k, steps=None, **cond):
        """Seconds for one request, or for `steps` decode steps when given."""
        if steps is not None:
            return steps * self.step_ms("decode", k, **cond) / 1000
        return (self.step_ms("prefill", k, **cond) + (self.out_tokens - 1) * self.step_ms("decode", k, **cond)) / 1000

    def true_epoch_s(self, k, condition, steps=None):
        return self.epoch_s(k, steps, alpha_ms=condition["alpha_ms"], levels=condition["contend"])

    def move_s(self, k_from, k_to, scale=1.0):
        if k_from == k_to:
            return 0.0
        c0, per_byte = self.p["migration"]
        return scale * (c0 + abs(k_from - k_to) * self.layer_bytes * per_byte)

    def sigma_from_stage(self, g, n, stage_ms, phase="decode"):
        """Per-layer slowdown factor relative to the healthy fit, from one stage time."""
        a, b = self.p["stage"][phase][str(g)]["none"]
        return max(stage_ms - a, 0.05 * b * n) / (b * n)

    def true_sigma(self, condition, phase="decode", n=14):
        return tuple(self.sigma_from_stage(g, n, self.stage_ms(phase, g, n, level), phase)
                     for g, level in enumerate(condition["contend"]))

    def to_json(self):
        return {"params": self.p, "out_tokens": self.out_tokens}

    @classmethod
    def from_json(cls, data):
        return cls(data["params"], data["out_tokens"])


def fit(profile, exclude_k=None):
    """Fit the cost model from a profile's request records and moves."""
    records = [r for r in profile["records"] if r["k"] != exclude_k]
    base = [r for r in records if r["alpha_ms"] == 0]
    stage = {phase: {} for phase in PHASES}
    for phase in PHASES:
        for g in (0, 1):
            fits = {}
            for level in LEVEL_NAMES:
                # Only records whose other GPU is healthy: a contended GPU 0 also
                # changes GPU 1's stage time (its kernels queue up during the wait).
                points = [(layers_on(r["k"])[g], r[phase][f"gpu{g}_stage_ms"]) for r in base
                          if r["contend"][g] == level and r["contend"][1 - g] == "none"
                          and layers_on(r["k"])[g] > 0 and r[phase][f"gpu{g}_stage_ms"] is not None]
                if len({x for x, _ in points}) >= 2:
                    fits[level] = least_squares(points)
            stage[phase][str(g)] = fits
    params = {"stage": stage, "overhead": {}, "copy_ms": {}, "return_ms": {}, "link": {},
              "layer_bytes": profile["layer_bytes"]}
    healthy = [r for r in base if r["contend"] == ["none", "none"]]
    for phase in PHASES:
        split_healthy = [r for r in healthy if is_split(r["k"])]
        params["copy_ms"][phase] = statistics.fmean(r[phase]["handoff_ms"] for r in split_healthy)
        params["return_ms"][phase] = statistics.fmean(r[phase]["return_ms"] or 0.0 for r in split_healthy)
        touch = {}
        fitted = CostModel({"stage": stage}, None)
        for r in base:
            try:
                stages = sum(fitted.stage_ms(phase, g, n, r["contend"][g]) for g, n in enumerate(layers_on(r["k"])))
            except KeyError:
                continue
            copy = params["copy_ms"][phase] if is_split(r["k"]) else 0.0
            touch.setdefault(touch_key(r["k"], r["contend"]), []).append(phase_ms(r, phase) - stages - copy)
        touch = {key: statistics.fmean(v) for key, v in touch.items()}
        singles = [touch[key] for key in ("single0:none", "single1:none") if key in touch]
        params["overhead"][phase] = {"split": touch.get("split:none:none", 0.0),
                                     "single": statistics.fmean(singles) if singles else 0.0, "touch": touch}
        at_zero = {}
        for r in split_healthy:
            at_zero.setdefault(r["k"], []).append(phase_ms(r, phase))
        points = []
        for alpha in sorted({r["alpha_ms"] for r in records if r["alpha_ms"] > 0}):
            delayed = {}
            for r in records:
                if r["alpha_ms"] == alpha and r["contend"] == ["none", "none"] and r["k"] in at_zero:
                    delayed.setdefault(r["k"], []).append(phase_ms(r, phase))
            if delayed:
                points.append([alpha, statistics.fmean(statistics.fmean(v) - statistics.fmean(at_zero[k])
                                                       for k, v in delayed.items())])
        params["link"][phase] = points
    moves = [m for m in profile.get("moves", []) if not m.get("with_kv")]
    if len({m["bytes"] for m in moves}) >= 2:
        params["migration"] = least_squares([(m["bytes"], m["seconds"]) for m in moves])
    else:
        params["migration"] = [0.01, 1 / 10e9]
    params["noise"] = noise(healthy)
    return CostModel(params, profile["workload"]["output_tokens"])


def noise(records):
    """Pooled (root-mean-square) coefficient of variation across repeated requests at
    the same split; a median of 3-sample deviations would understate the noise."""
    groups = {}
    for r in records:
        groups.setdefault(r["k"], []).append(r)

    def cv(values):
        return statistics.stdev(values) / statistics.fmean(values) if len(values) > 1 else 0.0

    request = [cv([r["latency_s"] for r in g]) for g in groups.values() if len(g) > 1]
    stage = [cv([r["decode"][f"gpu{i}_stage_ms"] for r in g]) for g in groups.values() if len(g) > 1
             for i in (0, 1) if all(r["decode"][f"gpu{i}_stage_ms"] for r in g)]
    def pooled(cvs):
        return math.sqrt(statistics.fmean(c * c for c in cvs))

    return {"request_cv": pooled(request) if request else 0.01,
            "stage_cv": pooled(stage) if stage else 0.01}


def ratio_model_ms(profile_records, k_ref, k, phase="decode"):
    """Draft model: per-layer times measured at one split, scaled with no intercept."""
    ref = [r for r in profile_records if r["k"] == k_ref and r["alpha_ms"] == 0]
    n_ref = layers_on(k_ref)
    t = [statistics.fmean(r[phase][f"gpu{g}_stage_ms"] for r in ref) / n_ref[g] for g in (0, 1)]
    h = statistics.fmean((r[phase]["handoff_ms"] or 0.0) + (r[phase]["return_ms"] or 0.0) for r in ref)
    n = layers_on(k)
    return n[0] * t[0] + n[1] * t[1] + (h if is_split(k) else 0.0)


def accuracy(profile):
    """Leave-one-split-out prediction error of host decode step and request latency."""
    rows = []
    ks = sorted({r["k"] for r in profile["records"]})
    for k in ks:
        model = fit(profile, exclude_k=k)
        for r in profile["records"]:
            if r["k"] != k:
                continue
            cond = {"contend": r["contend"], "alpha_ms": r["alpha_ms"]}
            try:
                step = model.step_ms("decode", k, alpha_ms=r["alpha_ms"], levels=r["contend"])
                request = model.true_epoch_s(k, cond)
            except KeyError:
                continue
            rows.append({"k": k, "contend": r["contend"], "alpha_ms": r["alpha_ms"],
                         "measured_step_ms": r["decode"]["step_ms"], "predicted_step_ms": step,
                         "measured_request_s": r["latency_s"], "predicted_request_s": request})
    healthy = [r for r in profile["records"] if r["contend"] == ["none", "none"] and r["alpha_ms"] == 0]
    stage_sum = []
    for r in healthy:
        if r["k"] == 14:
            continue
        predicted = ratio_model_ms(healthy, 14, r["k"])
        measured = sum(r["decode"][f"gpu{g}_stage_ms"] or 0.0 for g in (0, 1)) + (
            (r["decode"]["handoff_ms"] or 0.0) + (r["decode"]["return_ms"] or 0.0) if is_split(r["k"]) else 0.0)
        stage_sum.append(abs(predicted - measured) / measured)

    def mape(pairs):
        return 100 * statistics.fmean(abs(p - m) / m for p, m in pairs) if pairs else math.nan

    return {"rows": rows,
            "affine_step_mape": mape([(r["predicted_step_ms"], r["measured_step_ms"]) for r in rows]),
            "affine_request_mape": mape([(r["predicted_request_s"], r["measured_request_s"]) for r in rows]),
            "ratio_gpu_time_mape": 100 * statistics.fmean(stage_sum) if stage_sum else math.nan}


def synthetic_profile(out_tokens=64, seed=0):
    """Plausible two-A6000 numbers for CPU development and tests; not measurements."""
    import random
    rng = random.Random(seed)
    slope = {"none": 0.62, "mild": 0.78, "strong": 1.05}
    records = []
    for contend in (["none", "none"], ["mild", "none"], ["strong", "none"], ["none", "mild"], ["none", "strong"]):
        for alpha in ((0.0, 3.0) if contend == ["none", "none"] else (0.0,)):
            for k in (0, 4, 8, 12, 14, 16, 20, 24, 28):
                for rep in range(3):
                    rec = {"k": k, "contend": contend, "alpha_ms": alpha, "rep": rep}
                    for phase, scale in (("prefill", 2.4), ("decode", 1.0)):
                        stages = []
                        for g, n in enumerate(layers_on(k)):
                            stages.append((0.3 + slope[contend[g]] * scale * n) * rng.gauss(1, 0.01) if n else None)
                        rec[phase] = {"gpu0_stage_ms": stages[0], "gpu1_stage_ms": stages[1],
                                      "handoff_ms": 0.05 + alpha if is_split(k) else None,
                                      "return_ms": alpha if is_split(k) else None}
                        total = 2.0 * scale + sum(s or 0 for s in stages) + (0.05 + 2 * alpha if is_split(k) else 0)
                        if phase == "prefill":
                            rec["ttft_s"] = total / 1000
                        else:
                            rec["decode"]["step_ms"] = total
                    rec["latency_s"] = rec["ttft_s"] + (out_tokens - 1) * rec["decode"]["step_ms"] / 1000
                    records.append(rec)
    layer = 187_191_296
    moves = [{"from": 14, "to": 14 - d, "layers": d, "bytes": d * layer, "seconds": 0.02 + d * layer / 11e9,
              "with_kv": False} for d in (1, 2, 4, 8, 14)]
    return {"synthetic": True, "workload": {"batch": 4, "prompt_tokens": 128, "output_tokens": out_tokens},
            "layer_bytes": layer, "records": records, "moves": moves}
