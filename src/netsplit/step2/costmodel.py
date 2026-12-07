"""Placement cost model fitted from measured requests.

Per phase (prefill, decode) the step time of split k is

    T(k) = o + sum_g [n_g > 0] (a_g + b_g n_g) + [0 < k < 28] (h + 2 alpha)

with n_0 = k, n_1 = 28 - k, o a host overhead that differs for split and
single-device placements, h the base handoff copy time and alpha the emulated
per-crossing link delay (hidden state forward, token back). Contention level
l on GPU g has its own fitted (a_g, b_g). A request costs
T_prefill(k) + (out_tokens - 1) T_decode(k). Moving between splits costs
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

    def step_ms(self, phase, k, alpha_ms=0.0, levels=None, sigma=(1.0, 1.0)):
        t = self.p["overhead"][phase]["split" if is_split(k) else "single"]
        for g, n in enumerate(layers_on(k)):
            t += self.stage_ms(phase, g, n, levels[g] if levels else None, sigma[g])
        if is_split(k):
            t += self.p["copy_ms"][phase] + 2 * alpha_ms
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
                points = [(layers_on(r["k"])[g], r[phase][f"gpu{g}_stage_ms"]) for r in base
                          if r["contend"][g] == level and layers_on(r["k"])[g] > 0
                          and r[phase][f"gpu{g}_stage_ms"] is not None]
                if len({x for x, _ in points}) >= 2:
                    fits[level] = least_squares(points)
            stage[phase][str(g)] = fits
    params = {"stage": stage, "overhead": {}, "copy_ms": {}, "layer_bytes": profile["layer_bytes"]}
    healthy = [r for r in base if r["contend"] == ["none", "none"]]
    for phase in PHASES:
        params["copy_ms"][phase] = statistics.fmean(r[phase]["handoff_ms"] for r in healthy if is_split(r["k"]))
        overhead = {"split": [], "single": []}
        for r in healthy:
            stages = sum(r[phase][f"gpu{g}_stage_ms"] or 0.0 for g in (0, 1))
            link = (r[phase]["handoff_ms"] or 0.0) + (r[phase]["return_ms"] or 0.0) if is_split(r["k"]) else 0.0
            extra = phase_ms(r, phase) - stages - link
            overhead["split" if is_split(r["k"]) else "single"].append(extra)
        params["overhead"][phase] = {key: statistics.fmean(v) if v else 0.0 for key, v in overhead.items()}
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
