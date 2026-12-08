# Detecting sustained GPU slowdowns and network degradation from noisy per-stage latencies, and modeling GPU contention (NetSplit)

Context for the report writer: NetSplit (Columbia COMS 6998, Fall 2026) splits Qwen2.5-1.5B (FP32, 28 layers) across two GPUs in one node. Each decode step runs GPU0's k layers, copies the hidden state to GPU1, then runs GPU1's 28−k layers. CUDA events give per-step stage times (about 20 ms/step at batch 1). The controller uses `T(k) = k·t0 + (28−k)·t1 + h` and may move k between requests. The draft detector flags a slowdown when GPU0's per-layer time exceeds about 1.2× its healthy baseline for 3 consecutive requests. In each section, "Cited Findings" were verified against the linked source in this session. "Inferences" are my own derivations or recommendations: "derived" means algebra on cited equations, and "hypothesis" means the claim still needs measurement. Project-internal facts cite repository files by relative path.

## 1. Online change-point detection for latency streams: CUSUM, Page-Hinkley, EWMA charts, BOCPD

### Takeaway
CUSUM and EWMA control charts are the best-characterized online detectors. For both, the trade-off between detection delay and false alarms is published as average run length (ARL). For example, a two-sided CUSUM with reference value k=0.5σ and decision interval h=5σ has an in-control ARL of 465 samples and an ARL of 10.4 samples at a 1σ shift. Those tables assume independent normal samples, so NetSplit should run the charts on per-request, log-transformed aggregates (or on per-step residuals normalized for token position) and re-calibrate thresholds by replaying healthy traces. BOCPD provides a full run-length posterior. FALCON's production recipe pairs BOCD with a 0.9 change-probability threshold and a before/after verification step (changes under 10% are treated as jitter), which removes most jitter-induced false alarms.

### Cited Findings

#### CUSUM (Page 1954; tabular form)
- Two-sided tabular CUSUM: `S_hi(i) = max(0, S_hi(i−1) + x_i − μ̂0 − k)`, `S_lo(i) = max(0, S_lo(i−1) + μ̂0 − k − x_i)`, with `S_hi(0) = S_lo(0) = 0`; the process is out of control when either statistic exceeds h. h and k can be in data units or σ units. — [NIST/SEMATECH e-Handbook 6.3.2.3](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm)
- Rule of thumb (attributed to Montgomery): choose k as half the shift δ you want to detect (k = 0.5 for a 1σ shift) and h around 4 or 5. — [NIST 6.3.2.3](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm)
- α/β design (adapted from Montgomery 2000): `k = δσ/2`, `d = (2/δ²)·ln((1−β)/α)`, `h = d·k`. NIST's worked example uses α = 0.0027 (equivalent to a 3σ Shewhart chart), β = 0.01, δ = 1. With σ_x̄ = 0.635 this gives h = 4.1959 and k = 0.3175 in data units. — [NIST 6.3.2.3](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm)
- CUSUM charts beat Shewhart charts for detecting mean shifts of 2σ or less. — [NIST 6.3.2.3](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm)
- ARL of the two-sided CUSUM with k = 0.5 and no head start (Lucas & Crosier). Shift is in σ of the monitored statistic: — [Technometrics reprint, "Fast Initial Response for CUSUM", Table 1](https://www.stat.cmu.edu/technometrics/90-00/vol-42-01/v4201102.pdf); same h=4/h=5 rows in [Riaz et al. 2011, Table I](https://pure.uva.nl/ws/files/1299990/106288_344056.pdf); ARL0 168/465 also stated in [ggchangepoint docs](https://pursuitofdatascience.github.io/ggchangepoint/reference/cpt_monitor.html)

| shift (σ) | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| h=4 | 168 | 74.2 | 26.6 | 13.3 | 8.38 | 4.75 | 3.34 | 2.62 | 2.19 | 1.31 |
| h=5 | 465 | 139 | 38.0 | 17.0 | 10.4 | 5.75 | 4.01 | 3.11 | 2.57 | 1.69 |

- Fast initial response (FIR) head start S0 = h/2: for h=4, in-control ARL falls 168 → 149 and ARL at 1σ falls 8.38 → 5.29. For h=5, in-control ARL falls 465 → 430 and ARL at 1σ falls 10.4 → 6.35. — [Technometrics FIR Table 1](https://www.stat.cmu.edu/technometrics/90-00/vol-42-01/v4201102.pdf)
- Conflict: NIST's ARL page tabulates one-sided values (in-control ARL 336 for h=4, 930 for h=5) and puts a 3σ Shewhart chart at ARL 44.0 for a 1σ shift. Its h=5 entry at 0.5σ is 30.0, which disagrees with Lucas & Crosier's 38.0, and its usage note about adding 0.5 to the shift column is internally confusing. — [NIST 6.3.2.3.1](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc3231.htm); contradicted by [Technometrics FIR](https://www.stat.cmu.edu/technometrics/90-00/vol-42-01/v4201102.pdf)
- ARL definition: the average number of samples taken before an action signal. We want a high ARL (L0) when in control and a low ARL (L1) after a shift. A Shewhart chart's ARL is 1/p. — [NIST 6.3.2.3.1](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc3231.htm)
- Original reference: E. S. Page, "Continuous Inspection Schemes," Biometrika 41(1/2):100–115, 1954. — [river PageHinkley references](https://riverml.xyz/latest/api/drift/PageHinkley/)

#### Page-Hinkley (river implementation; directly usable in Python)
- Update from river's source: `x̄_t` is the running mean since the last reset and `dev_t = x_t − x̄_t`. The increase statistic is `m⁺_t = α·m⁺_{t−1} + dev_t − δ` with running minimum `M⁺_t = min m⁺`; it alarms if `m⁺_t − M⁺_t > λ`. The decrease statistic is `m⁻_t = α·m⁻_{t−1} + dev_t + δ` with running maximum; it alarms if `max m⁻ − m⁻_t > λ`. Tests are evaluated only after `min_instances` samples, and the detector resets after an alarm. — [river page_hinkley.py](https://raw.githubusercontent.com/online-ml/river/main/river/drift/page_hinkley.py)
- Defaults: `min_instances=30`, `delta=0.005`, `threshold (λ)=50`, `alpha (forgetting)=0.9999`, `mode="both"`. river describes the detector as implementing the CUSUM control chart. — [river PageHinkley docs](https://riverml.xyz/latest/api/drift/PageHinkley/)

#### EWMA control chart
- `EWMA_t = λ·Y_t + (1−λ)·EWMA_{t−1}`, where EWMA_0 is the historical target and 0 < λ ≤ 1. λ = 1 reduces to a Shewhart chart. λ is "usually set between 0.2 and 0.3 (Hunter, 1986)", though the choice is somewhat arbitrary. — [NIST 6.3.2.4](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)
- Asymptotic variance `s²_ewma = [λ/(2−λ)]·s²`. Limits are `EWMA_0 ± k·s_ewma`, with k = 3 or taken from the Lucas & Saccucci tables. The tables assume independent, normal data. Monitoring requires a Phase I database that truly represents in-control behavior. — [NIST 6.3.2.4](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)
- Exact (time-varying) variance: `σ²(Z_t) = [λ/(2−λ)]·[1 − (1−λ)^{2t}]·σ²`. — [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)
- Zero-state ARL from Table 3. L is chosen so that the in-control ARL is 500. — [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf); λ=0.10 row independently recomputed (10.33 at 1σ) by [Conyso](https://conyso.com/ewma-average-run-length.html)

| λ (L) | 0 | 0.25σ | 0.5σ | 0.75σ | 1σ | 1.5σ | 2σ | 3σ | 4σ |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 (2.615) | 500 | 84.1 | 28.8 | 16.4 | 11.4 | 7.12 | 5.23 | 3.50 | 2.69 |
| 0.10 (2.814) | 500 | 106 | 31.3 | 15.9 | 10.3 | 6.09 | 4.36 | 2.87 | 2.19 |
| 0.20 (2.962) | 500 | 150 | 41.8 | 18.2 | 10.5 | 5.50 | 3.74 | 2.38 | 1.86 |
| 0.25 (2.998) | 500 | 170 | 48.2 | 20.1 | 11.1 | 5.46 | 3.61 | 2.26 | 1.73 |
| 0.40 (3.054) | 500 | 224 | 71.2 | 28.4 | 14.3 | 5.88 | 3.52 | 2.02 | 1.44 |
| 1.00 Shewhart (3.090) | 500 | 374 | 201 | 103 | 54.6 | 17.9 | 7.26 | 2.15 | 1.22 |

- Except at small run lengths, the in-control run-length distribution is nearly geometric, so the ARL characterizes it. Zero-state and steady-state ARLs differ by less than 2% (in-control ARL 5000) up to about 10% (in-control ARL 100). — [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)
- Enhancements: FIR (two one-sided EWMAs with about a 50% head start) is most useful for λ ≤ 0.25. A combined Shewhart–EWMA works well with Shewhart limits of 4.0–4.5σ on an EWMA with in-control ARL 500. With λ=0.25 and L=3.0, a 1σ shift is detected in 10.9 samples on average versus 54.6 for a Shewhart chart with the same in-control ARL. — [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)
- The EWMA can be written as `Z_t = Z_{t−1} + λ(Y_t − Z_{t−1})` and read as a one-step-ahead forecast (Hunter). — [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)

#### Bayesian online changepoint detection (Adams & MacKay 2007)
- State: run length r_t, the time since the last changepoint. Algorithm 1:
  - Initialize with `P(r_0=0)=1` and prior sufficient statistics (ν_prior, χ_prior).
  - Predictive: `π_t^(r) = P(x_t | ν_t^(r), χ_t^(r))`.
  - Growth: `P(r_t=r_{t−1}+1, x_{1:t}) = P(r_{t−1}, x_{1:t−1})·π_t^(r)·(1−H(r_{t−1}))`.
  - Changepoint: `P(r_t=0, x_{1:t}) = Σ_{r_{t−1}} P(r_{t−1}, x_{1:t−1})·π_t^(r)·H(r_{t−1})`.
  - Evidence: `P(x_{1:t}) = Σ_{r_t} P(r_t, x_{1:t})`. Posterior: `P(r_t | x_{1:t}) = P(r_t, x_{1:t}) / P(x_{1:t})`.
  - Sufficient statistics: `ν_{t+1}^(0)=ν_prior`, `χ_{t+1}^(0)=χ_prior`, `ν_{t+1}^(r+1)=ν_t^(r)+1`, `χ_{t+1}^(r+1)=χ_t^(r)+u(x_t)`.
  - Prediction: `P(x_{t+1}|x_{1:t}) = Σ_{r_t} P(x_{t+1}|x_t^(r), r_t)·P(r_t|x_{1:t})`.

  — [Adams & MacKay 2007, arXiv:0710.3742](https://arxiv.org/abs/0710.3742)
- Hazard: `H(τ) = P_gap(g=τ) / Σ_{t≥τ} P_gap(g=t)`. With geometric gaps of timescale λ, the hazard is constant at `H = 1/λ`. Their experiments used λ_gap = 250 (well-log and Dow Jones data) and λ_gap = 1000 (coal-mine data). — [Adams & MacKay 2007](https://arxiv.org/abs/0710.3742)
- Cost control: discard run-length hypotheses whose tail mass is below a threshold such as 10⁻⁴. This yields constant average cost per step, on the order of E[r]. — [Adams & MacKay 2007](https://arxiv.org/abs/0710.3742)
- Normal model with unknown mean and precision (Normal-Gamma prior), suitable as the BOCPD likelihood for latencies: `μ_n = (κ0·μ0 + n·x̄)/(κ0+n)`, `κ_n = κ0+n`, `α_n = α0+n/2`, `β_n = β0 + ½Σ(x_i−x̄)² + κ0·n·(x̄−μ0)²/(2(κ0+n))`. The one-sample posterior predictive is Student-t: `t_{2α_n}(x | μ_n, β_n(κ_n+1)/(α_n κ_n))`. — [Murphy 2007, "Conjugate Bayesian analysis of the Gaussian distribution", eqs. 85–89, 100](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf)
- FALCON (fail-slow detection on a production cluster of more than 10,000 GPUs) feeds per-worker iteration times into BOCD and reports t as a change point when the likelihood of `r_t = 0` exceeds 0.9. It then verifies each change point by comparing mean iteration time before and after it, treating differences under 10% as jitter. FALCON cites Agudelo-España et al. (UAI 2020) for its BOCD algorithm. — [FALCON, arXiv:2410.12588](https://arxiv.org/html/2410.12588)
- FALCON results against human-labeled traces: BOCD plus verification reached 100% accuracy, 0% false-positive rate (FPR), and 0% false-negative rate (FNR) on computation fail-slows. On communication fail-slows it reached 99.1% accuracy, 0% FPR, and 2.3% FNR, with misses caused by consecutive degradations under 10%. Plain BOCD had high FPR. A sliding-window baseline (alarm on a >10% change from the window's current median) was less accurate. — [FALCON](https://arxiv.org/html/2410.12588)

#### Calibration caveat
- Calibrating control limits treats the baseline mean and SD as exact, so a short baseline shortens the in-control run length; "a few hundred observations is a reasonable minimum". With a 5,000-observation baseline and a target in-control ARL of 100, the measured first false alarm came after 99.4 samples (CUSUM) and 99.8 (EWMA). — [ggchangepoint cpt_monitor docs](https://pursuitofdatascience.github.io/ggchangepoint/reference/cpt_monitor.html)
- Project evidence of baseline instability: one healthy control had "unusually slow early GPU stages", and the related comparisons failed the pre-injection drift gate (ratio about 0.706; allowed range 0.8–1.2), cause unknown. The same 1664-square FP32 injector produced reference stage ratios of 1.44–1.56 across four allocations. — [results/sweep/README.md](../../results/sweep/README.md)

### Inferences

#### What to feed the detectors in NetSplit
- **Per-request statistic (recommended primary input).** For each request j, compute `y_j = ln(median_steps(stage0_ms) / k) − ln(t0_base)`, and likewise for GPU1 and h. Logs turn the multiplicative 1.2× threshold into an additive shift `δ = ln 1.2 = 0.182`, which matches the shift-in-mean model behind the CUSUM and EWMA tables. Medians over many decode steps make y_j close to normal and much less autocorrelated (the batch-means idea), so the iid ARL tables become approximately valid. (derived)
- **Per-step statistic (faster, but riskier).** Decode-step time drifts upward with cached-token position, and the project already compares ratios "at the same cached token positions" ([results/sweep/README.md](../../results/sweep/README.md)). Per-step detection therefore needs a healthy position profile `b(pos)` and a residual `ln(x_step / b(pos))`. Per-step residuals are autocorrelated and lumpy under GPU time-slicing (Section 4), so the iid tables will overstate in-control ARL. Calibrate by replaying healthy traces. (hypothesis)
- **Convert ARL to wall-clock time.** At 50 steps/s, a per-step CUSUM with in-control ARL 465 false-alarms about every 9 s. For a per-step detector, target an in-control ARL of 10⁵–10⁶ steps (about 0.5–5.5 h). At about 5 s per request (256 tokens × 20 ms), a per-request in-control ARL of 465 means a false alarm every ~39 min. (derived)

#### Persistence ("sustained vs transient") written into each detector (derived from the recursions)
- **CUSUM.** A transient of standardized size Δ that lasts m samples adds about `m(Δ−k)` to S_hi. It alarms only if `m(Δ−k) > h`, so the minimum alarming duration is `m_min ≈ h/(Δ−k)`. A single sample alarms if `Δ > h+k` (4.5σ for k=0.5, h=4). To guarantee that no event shorter than m samples can alarm, winsorize the standardized input at `c = k + h/m`. Each sample then adds at most h/m, and S does not hard-reset when one healthy sample is interleaved, unlike a strict consecutive-run rule.
- **EWMA chart.** With λ=0.2 and L=2.962, the asymptotic limit is `2.962·sqrt(0.2/1.8)σ = 0.99σ`, so one spike larger than about 4.9σ alarms on its own. With λ=0.1 and L=2.814 the limit is 0.646σ and the single-spike threshold is about 6.5σ. Clip outliers before the EWMA if transients must be ignored (Section 2).
- **Team's consecutive-run rule.** Transients shorter than 3 requests can never alarm, but a single healthy-looking sample resets the count.

#### The draft "3 consecutive requests > 1.2× baseline" rule, quantified (derived)
- Let p be the per-request probability that `t0_req > 1.2·t0_base`. The expected number of requests until 3 consecutive exceedances is `E = (1−p³)/(p³(1−p))` (run formula from [Riggle 2018, Thm 4.1.2](https://digitalcommons.wku.edu/cgi/viewcontent.cgi?article=3455&context=theses)). The in-control ARL uses p0 and the detection ARL uses p1:
  - p = 0.01 → 1.0×10⁶; p = 0.05 → 8,420; p = 0.10 → 1,110; p = 0.20 → 155 requests.
  - p = 0.5 → 14; p = 0.9 → 3.7; p = 1 → 3 requests.
- Assume per-request ratios are lognormal with CV σ. At σ = 0.05, a 1.2× threshold sits 3.65σ above the baseline, so p0 ≈ 1.3×10⁻⁴ and false alarms are effectively impossible. At σ = 0.10 the in-control ARL is about 2.6×10⁴, and at σ = 0.15 about 800.
- Detection depends heavily on the true slowdown s:
  - At s = 1.2× exactly, p1 = 0.5, so the average delay is 14 requests whatever σ is.
  - At s = 1.3× and σ = 0.05, the average delay is about 3.4 requests.
  - At s = 1.1×, the rule almost never fires.
  - At the project's injector magnitude (GPU0 ratios 1.61–1.75, [slowdown-effects-summary.json](../../results/sweep/slowdown-effects-summary.json)), the delay is exactly 3 requests.
- Conclusion: the rule is conservative against noise and fine for large slowdowns, but slow near threshold, blind below it, and sensitive to baseline drift. A 10% drift moves the effective threshold to 1.32× or 1.09×.
- **CUSUM comparison (derived, iid assumption).** Use Siegmund's approximation as given in Montgomery's SPC textbook: `ARL ≈ (e^{−2Δb} + 2Δb − 1)/(2Δ²)` with `b = h + 1.166`. Δ = μ_shift − k for the one-sided chart; in control, Δ = −k. Two-sided charts combine as `1/ARL = 1/ARL⁺ + 1/ARL⁻` (the combination used by [Conyso's CUSUM table](https://conyso.com/cusum-average-run-length.html)). I recalled the Siegmund formula rather than fetching it, but it reproduces the cited Lucas & Crosier values: one-sided in-control ARL 338 vs 336 and ARL 8.34 vs 8.38 at 1σ, for h=4 and k=0.5.
  - Per-request example (assumed σ_y = 0.05): k = 1.82σ, h = 2σ give a one-sided (upper) in-control ARL of about 1.5×10⁴ requests and an ARL of about 1.6 requests at exactly 1.2×, versus 14 for the run rule.
  - Per-step example (assumed σ = 0.07): k = 1.3σ, h = 4σ give a one-sided in-control ARL of about 2×10⁵ steps (~68 min) and an ARL of about 3.7 steps (~75 ms) at 1.2×.
  - These are illustrations only. The team must measure σ.

#### BOCPD implementation notes
- In Algorithm 1 as written, with a constant hazard, the summed growth mass is `(1−H)·S` and the changepoint mass is `H·S`, where `S = Σ_r P(r_{t−1}, x_{1:t−1})·π_t^(r)`. So `P(r_t=0 | x_{1:t}) = H` identically (derived). A rule like "alarm if P(r_t = 0) > 0.9" can never fire in that formulation. Practical alternatives: alarm when `P(r_t ≤ w | x_{1:t}) > 0.5–0.9` for a small w (3–5 samples, which builds in a detection lag of about w), or when the MAP run length collapses. Some implementations instead score the r_t = 0 branch with the prior predictive, which makes it data-dependent. I have not verified exactly what FALCON computes, given that it cites a different BOCD variant (Agudelo-España 2020).
- Suggested settings for NetSplit (hypothesis):
  - Run on per-request log-ratios y_j with a Normal-Gamma likelihood and Student-t predictive.
  - Priors: μ0 = 0 (healthy), κ0 = 1, α0 = 1–2, and β0 set so the prior-predictive scale is about 1–2× the healthy SD.
  - Hazard λ = expected requests between condition changes (e.g., 100–250).
  - Prune hypotheses with tail mass below 10⁻⁴.
  - Add FALCON-style verification: act only if the mean (or median) before and after the change point differs by ≥10% (or by the cost-model break-even fraction).

#### Implementation effort (about one week, Python)
- Run rule, sliding-median rule, two-sided CUSUM, and EWMA chart: about 20–60 lines each, a few hours total including unit tests.
- Page-Hinkley: `pip install river`, then `drift.PageHinkley(delta=…, threshold=…)`. Rescale `delta` and `threshold`, because the defaults are in raw data units.
- BOCPD with the Normal-Gamma model: about 100–150 lines of NumPy, roughly a day including debugging.
- All of these should consume the same per-request (and optionally per-step) trace so they can be compared on identical replays (Section 6).

### Gaps
- I did not fetch Montgomery's textbook. The Siegmund ARL approximation above comes from memory and was checked only by reproducing published table values.
- I found no ARL tables for Page-Hinkley with river's running-mean and forgetting-factor variant, so its in-control ARL must be obtained by simulation or replay.
- I could not confirm exactly how FALCON computes "the likelihood of r_t = 0" (it cites Agudelo-España et al. 2020, not Adams & MacKay).
- NetSplit's per-step and per-request noise level (CV, autocorrelation) was not available in the files I read. The repository reports only across-trial SDs of aggregate ratios (under 0.01), which is not the quantity needed to set h and k.

## 2. Smoothing and estimating per-layer / per-stage latency (EWMA, sliding median/percentiles, Kalman, outliers)

### Takeaway
The steady-state Kalman filter for a "level + noise" model is exactly an EWMA, with α set by the signal-to-noise ratio q: `α = (−q + sqrt(q²+4q))/2`. A robust EWMA (outliers clipped with the median ± 2.5–3·MAD rule) is therefore the natural t0/t1/h estimator. TCP's RTT estimator (α = 1/8, β = 1/4, K = 4) is a field-proven template for tracking both the level and the spread of a noisy latency. Any slow smoother lags a step change, so the controller should freeze the baseline during suspected changes and re-estimate from post-change data once a change is confirmed.

### Cited Findings
- EWMA definition and asymptotic variance λ/(2−λ)·σ² are given in Section 1. — [NIST 6.3.2.4](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm); [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)
- TCP RTT estimator (RFC 6298):
  - On the first measurement R: `SRTT ← R`, `RTTVAR ← R/2`.
  - On each later measurement R′, update in this order: `RTTVAR ← (1−β)·RTTVAR + β·|SRTT − R′|`, then `SRTT ← (1−α)·SRTT + α·R′`, with α = 1/8 and β = 1/4 (per Jacobson & Karels 1988).
  - Timeout: `RTO ← SRTT + max(G, K·RTTVAR)` with K = 4, where G is the clock granularity.

  — [RFC 6298](https://www.rfc-editor.org/rfc/rfc6298)
- Local-level model: `y_t = μ_t + ε_t`, `μ_t = μ_{t−1} + η_t`, with `q = σ²_η/σ²_ε`. The steady-state Kalman gain is `K∞ = (−q + sqrt(q²+4q))/2`, and the steady-state filter `μ̂_t = (1−K∞)μ̂_{t−1} + K∞·y_t` is simple exponential smoothing with α = K∞. Both sources below are course notes (secondary); the classical primary references are Muth 1960 and Harvey's state-space texts. — [ECON-5371 notes, ch. 11](https://ncachanosky.github.io/ECON-5371/chapters/11/chapter_11.html); [ML_Timeseries notes](https://bthek1.github.io/ML_Timeseries/03_Classical/state_space_kalman.html)
- Robust scale: `MAD = b·median_i(|x_i − median_j(x_j)|)`, with b = 1.4826 under normality (b = 1/Q(0.75) in general). Leys et al. recommend median ± 2.5·MAD as the default outlier cutoff. Miller's options are 3 (very conservative), 2.5 (moderately conservative), and 2 (poorly conservative). The MAD's breakdown point is 0.5, versus 0.25 for the IQR. — [Leys et al. 2013](https://dipot.ulb.ac.be/dspace/bitstream/2013/139499/1/Leys_MAD_final-libre.pdf) ([DOI](https://doi.org/10.1016/j.jesp.2013.03.013))
- Choice of central tendency in a production straggler analysis: idealized durations used the mean for computation operations (because computational straggling mostly comes from partition imbalance, so the mean amounts to re-balancing) and the median for communication operations (because those straggle from external flapping). — [arXiv:2505.05713, "Understanding Stragglers in Large Model Training Using What-if Analysis"](https://arxiv.org/html/2505.05713)
- In straggling jobs, per-step slowdown normalized by job slowdown has median 1.0 and p90 1.06. The authors conclude that stragglers come from persistent rather than transient causes and that sampling a few steps is enough to profile them. — [arXiv:2505.05713](https://arxiv.org/html/2505.05713)
- NetSplit measurement facts: CUDA-event stage times can include host launch bubbles. Events are recorded only at stage, group, and injection-envelope boundaries, never per layer. One host token delivery per decode step closes the two-GPU dependency chain. — [docs/METHODOLOGY.md](../../docs/METHODOLOGY.md)

### Inferences
- **Recommended estimator pipeline (hypothesis, about 1–2 days of work):**
  1. Per step, log stage0, stage1, and h in ms.
  2. Per request, drop warm-up steps, apply a Hampel clip (rolling window of 7–11 steps; replace points outside median ± 3·1.4826·MAD), and take the median, or p50 and p90 if tail behavior matters.
  3. Per-layer estimates: `t0 = med(stage0)/k`, `t1 = med(stage1)/(28−k)`; h = median handoff.
  4. Baseline: an EWMA of per-request values, updated only while the detector reports in-control. Freeze it while any detector statistic exceeds about half its threshold.
  5. After a confirmed change, re-initialize the estimate from post-change requests only (median of the last m requests since the change point). For Kalman, inflate P instead.
- **Choosing α (derived).** Equal mean data age gives `α = 2/(N+1)` for an N-sample moving-average equivalent, and the half-life is `ln 0.5/ln(1−α)`: about 3.1 samples at α = 0.2, 5.2 at α = 1/8, and 6.6 at α = 0.1. From the Kalman relation, `K∞ ≈ sqrt(q)` when q ≪ 1. If between-request drift is 1% of the level and per-request noise is 3%, then q = 0.11 and α ≈ 0.28.
- **Lag (derived).** After a step change, the EWMA has covered a fraction `1−(1−α)^n` of it after n samples. With α = 0.2 that is 49% after 3 samples and 89% after 10. A cost model fed by a slow EWMA would under-react for many requests, which is another reason to separate detection from estimation and re-estimate after detection.
- **RTT template (derived).** For normal noise, `E|X−μ| ≈ 0.80σ`, so `SRTT + 4·RTTVAR ≈ μ + 3.2σ`. Applied to per-request stage times, this gives a self-calibrating upper threshold and a variance estimate that needs no Phase I.
- **Sliding-window median rule as a robust consecutive-run rule (derived).** "Median of the last W requests > 1.2× baseline" fires once ⌈W/2⌉ of the last W requests are slow. With W = 5 it needs 3 slow requests out of 5, so it ignores ≤2-request transients like the team's rule but tolerates one interleaved healthy sample. Its delay is about ⌈W/2⌉ requests.
- **Affine stage model (hypothesis).** Because stage events include launch bubbles and other per-step fixed costs, per-layer time computed as stage/k is biased when k changes. Fit `stage0(k) = a0 + b0·k` and `stage1(k) = a1 + b1·(28−k)` from healthy profiling at ≥3 split points, then put a0 and a1 into T(k).
- **Kalman beyond the EWMA.** Use a joint state such as [t0, t1, h] only if the team wants principled uncertainty, for example to require that the predicted gain from moving k exceed 2–3 standard errors. Otherwise three independent robust EWMAs suffice.

### Gaps
- I did not fetch the pandas `ewm` documentation (span/halflife conventions); the α–span and half-life relations above are derived.
- The Kalman–EWMA equivalence is sourced from course notes rather than Muth 1960 or Harvey 1989. I checked the algebra myself: the steady-state condition reduces to `K² + qK − q = 0`.
- I found no published recommendation specific to GPU stage-time smoothing parameters; α and window sizes must be tuned on NetSplit traces.

## 3. Straggler / slow-device detection in distributed ML: ratio thresholds, z-scores, consecutive-violation rules in practice (2019–2026)

### Takeaway
Production systems flag degradation at about 1.1× a reference (median of peers, or before vs. after a change point), and they suppress jitter with a verification step or a persistence window. Minder requires the same machine to stay anomalous for 4 minutes, versus fault durations mostly over 5 minutes. Expensive actions use much larger multipliers: Spark 4.0 speculates only on tasks 3× slower than the median after 90% of tasks complete. NetSplit has no peer group, so its baseline is temporal (its own history). That makes baseline drift the main false-alarm risk.

### Cited Findings
- **FALCON:**
  - Fail-slows on a cluster of more than 10,000 GPUs lasted from tens of seconds to nearly ten hours and delayed average job completion time by 1.34×.
  - One case: a GPU running 20% slower than its peers at about 70 °C (thermal throttling).
  - Communication groups whose data-transfer time exceeds 1.1× the median are classified as suspicious.
  - The ACF threshold for iteration-period detection is 0.95.
  - BOCD reports a change at likelihood 0.9, followed by the 10% before/after verification.

  — [FALCON, arXiv:2410.12588](https://arxiv.org/html/2410.12588)
- **What-if straggler study:**
  - Slowdown is defined as `S = T/T_ideal` (simulated JCT vs. a straggler-free simulation). A job is "straggling" if `S > 1.1` (elsewhere written `S ≥ 1.1`).
  - 42.5% of jobs are at least 10% slower because of stragglers, and at the tail stragglers waste 45% of allocated resources.
  - Traces with simulation error ≥5% are discarded.
  - Worker-level attribution `S_w = T_ideal^{−w}/T_ideal`: problematic workers explain more than 50% of slowdown in only 1.7% of straggling jobs.

  — [arXiv:2505.05713](https://arxiv.org/html/2505.05713)
- The same study slowed rank 0 with a background process that periodically ran 10K×10K MatMuls. Varying the launch interval gave measured slowdowns of 1.16, 1.40, and 2.03, against simulated 1.21, 1.42, and 1.98. — [arXiv:2505.05713](https://arxiv.org/html/2505.05713)
- **Minder (NSDI 2025):**
  - Per time window, a machine is a candidate if its normalized dissimilarity score (sum of embedding distances to the other machines) exceeds a similarity threshold. It is declared faulty only if it stays the candidate in consecutive windows (stride 1) for more than 4 minutes.
  - Most fault-induced abnormal patterns last more than 5 minutes.
  - With continuity, precision/recall/F1 are 0.904/0.883/0.893; without it, 0.757/0.777/0.767. Average reaction time is 3.6 s.

  — [Minder, NSDI 2025](https://www.usenix.org/system/files/nsdi25-deng.pdf); [arXiv HTML](https://arxiv.org/html/2411.01791)
- **Spark speculative execution:**
  - Spark 4.0 defaults: `spark.speculation.multiplier = 3` ("how many times slower a task is than the median to be considered") and `spark.speculation.quantile = 0.9` (fraction of tasks that must finish first). The interval is 100 ms and `minTaskRuntime` is 100 ms.
  - Legacy defaults were 1.5 and 0.75.
  - A reviewer on the change reported internal use of 4, 0.9, and `minTaskRuntime = 30s`.

  — [Spark 4.0 configuration](https://downloads.apache.org/spark/docs/4.0.0/configuration.html); [Spark migration guide](https://archive.apache.org/dist/spark/docs/4.0.3/core-migration-guide.html); [SPARK-47720 PR](https://github.com/apache/spark/pull/45858)
- **Consecutive-failure persistence rules in operations:** Kubernetes probes default to `failureThreshold = 3` with `periodSeconds = 10` (and `successThreshold = 1`). A container is acted on only after 3 consecutive probe failures. — [Kubernetes probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/); [Red Hat OpenShift docs](https://docs.redhat.com/en/documentation/openshift_container_platform/4.17/html/building_applications/application-health); [ngrok blog](https://ngrok.com/blog/probes)
- **Co-location slowdown magnitudes in cluster schedulers:**
  - Gandiva: two co-located LM jobs each slowed by 19%, while ResNet-50 was unaffected by an LM neighbor. Across servers, ResNet-50 slowed up to 47%, InceptionV3 30%, and DeepSpeech 5%. — [Gandiva, OSDI 2018](https://www.usenix.org/system/files/osdi18-xiao.pdf)
  - AntMan: naive packing slowed ESPnet 5.23× when co-located with ResNet-50, while adaptive scaling matched dedicated-GPU performance. — [AntMan, OSDI 2020](https://www.usenix.org/sites/default/files/cdn/osdi20-xiao.pdf); [AntMan slides](https://www.usenix.org/sites/default/files/cdn/osdi20_slides_xiao.pdf)

### Inferences
- **Two-tier thresholds for NetSplit (hypothesis):**
  1. Detect or label at about 1.1–1.2× with persistence, using a CUSUM or run rule, as FALCON and the What-if study do at 1.1×.
  2. Act (move k) only when `T(k_current) − T(k_best)`, accumulated over the expected remaining duration of the condition, exceeds the cost of moving layers. This is the same logic as Spark's high multiplier for an expensive action.
  3. Add hysteresis: require a predicted gain of ≥5–10% to move, and a separate improvement detector before moving back.
- **Persistence window sizing (hypothesis).** Following Minder's reasoning, make the window shorter than the slowdowns you want to act on but longer than common transients. At about 5 s per request, 3 requests is about 15 s. The project's "brief" injection condition is the natural transient for testing rejection.
- **No peer baseline.** Data-parallel systems compare against the median of peers. NetSplit's two stages are heterogeneous, so it must compare each GPU to its own history. The project's drift-gate failure (ratio 0.706) and the 1.44–1.56 spread of reference injector ratios across allocations show that baselines must be re-learned per allocation and per session ([results/sweep/README.md](../../results/sweep/README.md)).
- **Cross-GPU check for attribution (hypothesis).** If GPU0's ratio rises while GPU1's stays near 1.0, contention is local to GPU0. If both rise, the cause is systemic (host or CPU launch-bound, thermal, clocks). In project data under injection, GPU1's active-stage ratio was 0.81–1.00, so GPU1 is not a fixed reference either ([slowdown-effects-summary.json](../../results/sweep/slowdown-effects-summary.json)).
- **Z-scores.** No cited system used plain z-score thresholds as its primary rule. The log-ratio CUSUM or EWMA of Section 1 is the principled z-score-based alternative.

### Gaps
- MegaScale (NSDI 2024), SuperBench, and other production validators were not fetched, so their straggler thresholds are not included.
- I found no published straggler or fail-slow detector for pipeline-split inference on two GPUs in one node. All thresholds above come from training jobs, distributed analytics, or operations practice.

## 4. GPU interference when co-locating workloads (time-slicing, MPS, multiple streams): multiplicative or additive, prediction models, victim batch-size dependence

### Takeaway
The interference model depends on the sharing mechanism:
- **Default time-slicing** (separate processes, no MPS): roughly round-robin slices of about 2 ms, so a victim competing with an always-busy aggressor slows about 2× overall (inference measured at 2.10×). The inflation is concentrated in operators that span slice boundaries rather than spread uniformly, so it is not exactly multiplicative per kernel.
- **Streams and MPS** (spatial sharing): queueing behind the aggressor's thread blocks ("compounded delay") can inflate small inference kernels 1.75–4× and tail latency by more than 10×.
- **Same-stream injection** (NetSplit's current per-layer GEMM injector): a purely additive per-layer cost, so the slowdown ratio shrinks as the victim's batch or per-layer time grows.

The best interference predictors (iGniter, Parallax) are hybrids. They combine additive per-kernel scheduling delay, multiplicative inflation of active time from cache and bandwidth contention, and a global frequency (power-cap) factor, and they reach 1.5–9% error.

### Cited Findings
- **Time-slicing semantics:**
  - Separate processes share a GPU by time-slicing by default, and kernels from different processes never run at the same time.
  - Slices were empirically fixed at about 2 ms and assigned round-robin; slice length and priority are not configurable (except on Jetson).
  - Time-slicing gave the most predictable turnaround for inference with low baseline turnaround, because there is no SM contention and preemption is coarse-grained but available.
  - The main driver of turnaround is the number of concurrent GPU applications.

  — [Characterizing Concurrency Mechanisms for NVIDIA GPUs under DL Workloads, arXiv:2110.00459](https://arxiv.org/html/2110.00459)
- **Priority streams and compounded delay.** Thread blocks cannot be preempted, so high-priority inference kernels wait behind training blocks that occupy SMs between inference kernels. Turnaround was about 2×, 3×, 4×, and 1.75× baseline for ResNet-50, ResNet-152, VGG-19, and DenseNet-201. Long-running training kernels caused more compounded delay. MPS has no priorities and shows similar effects at a 100% thread limit. — [arXiv:2110.00459](https://arxiv.org/html/2110.00459)
- **Parallax (ACM TACO) on time-slicing:**
  - Under 1-training/1-inference co-execution, completion times rose to 176.11 ms (1.36×) for training and 84.13 ms (2.10×) for inference. The makespan was only 3.63% above sequential.
  - A "uniform stretching" model fails: most operators stay near solo latency while a small subset is disproportionately inflated by slice fragmentation and context-switch gaps.
  - The TSPM simulator uses FIFO within a process and round-robin across processes. It grants a virtual slice S, then advances time by S + O (O = switching overhead).

  — [Parallax, ACM TACO](https://dl.acm.org/doi/full/10.1145/3827621)
- **Parallax calibrated (S, O) and accuracy:**
  - RTX A6000: (2.40 ms, 0.01 ms) for CNN workloads and (2.00 ms, 0.095 ms) for BERT/NLP workloads.
  - A100: (2.15, 0.01) and (2.10, 0.08). T4: (2.35, 0.095) and (1.60, 0.095).
  - TSPM MAPE: 4.33% (A6000), 6.58% (A100), 8.89% (T4).
  - MPS predictor errors: about 3.5–6.5%, against a gpulets linear-regression baseline of about 7.8–12.6%.
  - Under time-slicing, predicted inference service time is roughly linear in micro-batch size b, with a slope that steepens as co-runners are added.

  — [Parallax](https://dl.acm.org/doi/full/10.1145/3827621)
- **iGniter (IEEE TPDS) analytical model for MPS co-location:**
  - `t_inf = t_load + t_gpu + t_feedback`, with `t_gpu = (t_sch + t_act)/(f/F)`.
  - Scheduling delay `t_sch = (k_sch + Δ_sch)·n_k`, where n_k is the kernel count and `Δ_sch = α_sch·(#co-located) + β_sch`. This term is additive per kernel.
  - Active time `t_act = k_act·(1 + α_cache·Σ_{others} c_i·v_i)`, where c_i is a co-runner's L2 utilization. This term is multiplicative.
  - Frequency `f = F + α_f·(p_demand − P)` once total power demand exceeds the cap P.
  - Prediction error was 1.53–5.02% with four co-located workloads.

  — [iGniter, arXiv:2211.01713](https://arxiv.org/html/2211.01713); [NSF PAR copy](https://par.nsf.gov/servlets/purl/10431787)
- **iGniter measurements on V100 with MPS:**
  - Latency rose 0.83%–34.98% as co-located workloads went from 2 to 5 and co-runner batch went from 1 to 32.
  - Scheduling delay grew roughly linearly with the number of co-located workloads.
  - Active time is inversely related to L2 hit ratio.
  - Changing co-runner batch from 1 to 32 changed ResNet-50 latency by 6.36–13.93%. Over that range, AlexNet's L2 utilization rose 11.1% → 18.4% and its power 108 → 156 W.

  — [iGniter](https://arxiv.org/html/2211.01713)
- **Orion (EuroSys 2024):**
  - Kernels last tens to hundreds of µs for inference and hundreds to thousands of µs for training.
  - Kernels are classified compute-bound or memory-bound when compute or memory utilization exceeds 60% (Nsight roofline).
  - Two co-located compute-bound Conv2d kernels effectively run sequentially; in the toy experiment, Conv2d took 1.35 ms using 100% of SMs at batch 32 and BN2d took 0.93 ms using 40%.
  - A best-effort kernel is admitted only if no high-priority kernel is running, or if it is small enough in SM demand and has the opposite resource profile.
  - Results: p99 latency within 14–15% of dedicated, 2.3–3× lower than REEF, with up to 7.3× (inference–inference) and 2.3× (inference–training) aggregate throughput.

  — [Orion, EuroSys 2024](https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf)
- **REEF (OSDI 2022):**
  - With plain GPU streams, real-time tail latency rose from about 4 ms to about 50 ms (more than 10×) when co-running best-effort work, on an AMD MI50.
  - Wait-based preemption can cost several ms. Inter-stream dispatch delay is 20–40 µs. VGG kernels last 10–255 µs.
  - Reset-based preemption plus dynamic kernel padding gave less than 2% latency overhead and up to 7.7× throughput.

  — [REEF, OSDI 2022](https://www.usenix.org/system/files/osdi22-han.pdf)
- **AntMan.** Interference between packed jobs comes mainly from GPU kernel queueing delay and PCIe contention, and jobs slow differently depending on the partner. AntMan's GpuOpManager throttles an opportunistic job's kernel-launch frequency. — [AntMan, OSDI 2020](https://www.usenix.org/sites/default/files/cdn/osdi20-xiao.pdf)
- **Gandiva.** Packing is efficient only when combined demand fits and jobs don't interfere; if they do, it can be much worse than suspend-resume time-slicing. Gandiva profiles packed jobs and unpacks them on adverse impact, and states that analytically modeling packing performance is hard. — [Gandiva, OSDI 2018](https://www.usenix.org/system/files/osdi18-xiao.pdf)
- **Training collocation.** Three-way collocation with MPS or MIG increased time per epoch by 50–110% while running three jobs (search-result abstract excerpt only). — [An Analysis of Collocation on GPUs for DL Training (DOI)](https://doi.org/10.1145/3642970.3655827)
- **NetSplit's current injector.** When the injection gate is active, every GPU0 layer in that step receives an extra GEMM. The calibrated matrix dimension targets a GPU0 stage ratio near 1.5 (accepted range 1.35–1.65). Measured ratios "need not equal the short calibration reference ratio, because the fixed matrix workload has different relative overhead across workloads and placements." Measured GPU0 active-stage ratios were 1.61–1.75 across batch-1/4 configurations, with across-trial SD at most about 0.009. — [docs/METHODOLOGY.md](../../docs/METHODOLOGY.md); [results/sweep/README.md](../../results/sweep/README.md); [slowdown-effects-summary.json](../../results/sweep/slowdown-effects-summary.json)

### Inferences
- **Three slowdown models, by injection mechanism (hypotheses to validate):**
  - **(a) Same-stream, per-layer GEMM (current Step-1 injector).** The cost is additive per layer: `t0' = t0 + g`. Because every GPU0 layer gets the GEMM, `stage0(k) = k(t0 + g)`, so T(k) stays exactly linear in k once t0' is re-measured. The ratio `1 + g/t0(B, context)` shrinks as batch or context grows, so a fixed 1.2× threshold has different sensitivity in different workload cells. This matches the project's own caveat quoted above.
  - **(b) Separate background process (time-slicing).**
    - With an always-busy aggressor, the victim gets about 1/2 of GPU time, so stage time ≈ 2× solo plus switching overheads (Parallax: 2.10× for inference; What-if: up to 2.03×).
    - With aggressor duty cycle d, a first-order guess is about 1 + d.
    - Slice quantization adds a roughly additive wait each time the victim's work arrives (mean about S/2 ≈ 1 ms if the aggressor holds the GPU), which matters when the stage is only a few slices long.
    - Rough model: `stage0(k) ≈ s·k·t0 + c`, with s ≈ 1 + d and c ≈ S/2 + n_switch·O. For k·t0 = 1.4 ms this gives about 1.7×; for 10 ms, about 2×.
    - So per-layer t0' measured at one k mispredicts other k by a few percent to about 15%. Fit s and c from ≥2 split points under contention.
  - **(c) Same process, different stream, or MPS (spatial sharing).** A big GEMM fills all SMs, so small batch-1 decode kernels queue behind its blocks (compounded delay). Expect larger, more variable slowdowns that depend on aggressor kernel length.
- **Batch-size dependence (hypothesis).** Under (a), the ratio falls with B. Under (b), the ratio is roughly independent of B once stages span many slices, with quantization effects largest at small B and small k. Under (c), batch-1 decode (memory-bound, low occupancy) suffers queueing, and larger B makes victim kernels more compute-bound, so they contend directly with a compute-bound GEMM; per Orion, kernels with the same profile serialize. iGniter shows the aggressor's batch size matters too (6–14% in its MPS setup).
- **Per-kernel additive costs can matter for decode.** A 28-layer decode step launches hundreds of small kernels. If each picks up tens of µs of extra dispatch or scheduling delay (REEF: 20–40 µs inter-stream dispatch; iGniter: scheduling delay ∝ kernel count × co-runners), the result can be several ms on a 20 ms step. (hypothesis)
- **Global multiplicative effects.** Thermal throttling (FALCON's 20%-slower GPU) and power-cap frequency drops (iGniter's f/F term) scale all kernels uniformly. An aggressor on GPU0 can trigger these on top of time-sharing effects.
- **Recommendation for the team:** state which mechanism the contention generator uses (same-stream injection vs. separate process). Report slowdown ratios at several (B, k) points, and test whether T(k) predicts measured stage times under contention with the multiplicative per-layer model versus an affine `s·k·t0 + c` model, using MAPE (Section 6).

### Gaps
- I found no source that directly measures how time-slicing slowdown depends on the victim's batch size for LLM decode, or on stages of only a few ms.
- I did not find documentation on whether NVIDIA time-slicing is work-conserving when the victim context is idle (for example, between decode steps or while GPU0 waits on the host). The ~S/2 arrival-wait term above is a hypothesis.
- Time-slice length was measured on RTX 3090 / Ampere (about 2 ms) and calibrated by Parallax on A6000, A100, and T4 (1.6–2.4 ms). H100 behavior was not verified.
- Whether MPS can be started without root on the course cluster was not checked.

## 5. Emulating network delay and bandwidth limits without root

### Takeaway
Use an application-level Hockney (α–β) model on the GPU0→GPU1 handoff: `delay(m) = α_emu + m/B_emu`. A batch-1 decode hidden state is only kilobytes, so the latency term α dominates; bandwidth limits mostly bite on prefill or large batches. Because CUDA is asynchronous, a plain `time.sleep` on the host is partly or fully hidden unless the host first synchronizes on the copy event. Sleeps also overshoot by tens to hundreds of µs (Linux timer slack defaults to 50 µs), so busy-wait for sub-millisecond precision. Userland shapers such as trickle act only on socket calls, and intra-node CUDA peer copies never touch sockets.

### Cited Findings
- **Hockney model:** `T(m) = α + β·m`, where α is per-message latency and β is reciprocal bandwidth. Parameters are measured from ping-pong round trips, `RTT(m) = 2(α + mβ)`, fitted by least squares. Thakur et al. found fixed α and β not accurate enough, and concluded they should depend on message size and process count. — [arXiv:2004.11062](https://arxiv.org/html/2004.11062); [ACM Computing Surveys communication-model survey](https://dl.acm.org/doi/fullHtml/10.1145/3284358)
- **Token bucket (RFC 2697 srTCM):**
  - Token counts start full (Tc(0) = CBS) and are incremented CIR times per second up to CBS (overflow goes to a second bucket E up to EBS).
  - A packet of B bytes conforms ("green") if `Tc − B ≥ 0`, after which Tc is decremented by B.
  - The RFC recommends CBS ≥ the largest packet.

  — [RFC 2697](https://www.rfc-editor.org/info/rfc2697/)
- **Trickle.** A userland shaper that interposes on the BSD socket API via `LD_PRELOAD` and delays or truncates socket I/O. It rate-limits TCP connections "without requiring administrator privileges". Preloading does not work for set-UID or set-GID binaries. — [Trickle, USENIX ATC 2005](https://www.usenix.org/legacy/publications/library/proceedings/usenix05/tech/freenix/full_papers/eriksen/eriksen_html/index.html)
- **Python `time.sleep` on Unix** uses `clock_nanosleep()` (1 ns resolution) when available, and has done since Python 3.11. "The suspension time may be longer than requested by an arbitrary amount" because of other system activity. — [Python time docs](https://docs.python.org/3/library/time.html)
- **Measured overshoot.** For 200 ms sleeps on Oracle Linux 8.4, mean overshoot was 284.7 µs (SD 24.0) under Python 3.6 and 139.0 µs (SD 10.8) under the 3.11 `clock_nanosleep` implementation. — [CPython PR #28111](https://github.com/python/cpython/pull/28111)
- **Linux timer slack.** Timer expirations for `nanosleep`, `clock_nanosleep`, `select`, `poll`, `futex`, and related calls may be up to the thread's current slack late (never early). Slack is inherited from init at 50,000 ns (50 µs). A thread can lower its own slack with `prctl(PR_SET_TIMERSLACK, ns)`. Slack does not apply to real-time-policy threads. — [PR_SET_TIMERSLACK(2const)](https://man7.org/linux/man-pages/man2/PR_SET_TIMERSLACK.2const.html)
- **PyTorch async semantics.** GPU operations are asynchronous: they are queued and executed later. Timing without synchronization is inaccurate; use `torch.cuda.synchronize()` or `torch.cuda.Event(enable_timing=True)` with `elapsed_time`. `to()` and `copy_()` accept `non_blocking`. Ops on different streams can run in any relative order without explicit synchronization. — [PyTorch CUDA semantics (2.15)](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- **NetSplit runner facts.** One host token delivery per decode step establishes completion. The injection gate is sampled once at each host step start "to avoid per-layer host synchronization and prevent unbounded asynchronous queue lag". — [docs/METHODOLOGY.md](../../docs/METHODOLOGY.md)

### Inferences
- **Payload arithmetic (derived; assumes hidden size 1536 from the public Qwen2.5-1.5B config, not verified this session).**
  - Decode handoff per step = B × 1536 × 4 bytes = 6 KB at B = 1. That takes about 49 µs at 1 Gb/s, 0.49 ms at 100 Mb/s, and 4.9 ms at 10 Mb/s.
  - At B = 8 the payload is 49 KB, about 3.9 ms at 100 Mb/s.
  - Prefill of 512 tokens at B = 1 is about 3.1 MB, about 25 ms at 1 Gb/s.
  - Conclusion: sweep α_emu (e.g., 0.1, 0.5, 1, 2, 5 ms) for decode experiments, and use B_emu mainly for prefill or large-batch experiments.
- **Recommended implementation, Option A (host-synchronous, simplest and exact; hypothesis):**
  1. Enqueue the GPU0 stage and the copy, then record event `e_copy`.
  2. Call `e_copy.synchronize()` and note `t = perf_counter_ns()`.
  3. Wait until `t + delay(m)`: `time.sleep(delay − ~0.2 ms)` followed by a spin on `perf_counter_ns`, or a pure spin for delays under 1 ms.
  4. Enqueue GPU1's layers.

  This adds one host sync per step, but the runner already syncs once per step for token delivery.
- **Option B (device-side; hypothesis):** enqueue a calibrated spin kernel on GPU1's stream before its layers. This keeps the pipeline asynchronous with no host sync. PyTorch has an internal, undocumented `torch.cuda._sleep(cycles)` that is commonly used in tests (not verified in docs this session). Its duration is in clock cycles, so calibrate cycles per ms at startup, and remember that it drifts if clocks change under contention.
- **Wrong approach:** sleeping on the host before enqueuing the copy, without synchronizing. While the host sleeps, the GPU drains already-queued GPU0 kernels, so the emulated delay overlaps real work and is under-applied by an amount that depends on queue depth. (derived from the async semantics above)
- **Measuring h consistently.** The cost model's h must include the emulated delay. Either measure h as host wall time between the copy-complete sync and GPU1 enqueue (Option A), or bracket the spin kernel with events on GPU1's own stream (Option B). Do not compute elapsed time between events on different devices or streams without checking that it is valid in your PyTorch/CUDA version. (hypothesis)
- **Token bucket vs α–β.** A token bucket models average-rate policing with bursts. With a bucket of at least one 6 KB message, refills between 20 ms steps mean a decode stream is rarely throttled unless `rate × 20 ms < message size`. For per-message serialization delay, use α–β; reserve token buckets for emulating a shared link with competing traffic. (derived)
- **Noise.** Start with constant delays so the detectors see clean shifts. Add randomized delay (e.g., lognormal jitter) only in robustness tests, because jitter directly raises the noise σ that sets detector thresholds.
- Socket-level tools (trickle) and kernel qdiscs do not apply to intra-node CUDA peer-to-peer copies, so application-level emulation is the only option for the handoff. (inference)

### Gaps
- `tc`/netem privilege requirements and Mahimahi's needs were not re-verified this session; the course cluster's lack of root was taken from the assignment.
- `torch.cuda._sleep` and the validity of cross-stream or cross-device `Event.elapsed_time` were not confirmed from official docs.
- Qwen2.5-1.5B's hidden size (1536) was not verified from its `config.json` in this session.

## 6. How to evaluate detectors (detection delay, false-positive rate, ARL) and cost-model prediction accuracy (MAPE and similar)

### Takeaway
Compare detectors at a matched false-alarm level: the same in-control ARL, or false alarms per hour on healthy and "brief" transient traces. Then compare detection delay (ARL1, or measured delay distributions) on sustained slowdowns of several magnitudes, as Lucas & Saccucci did by tuning every scheme to an in-control ARL of 500. Score change-point timing with one-to-one matching inside a tolerance window (TCPDBench uses M = 5 observations), and report precision, recall, and F1, as FALCON and Minder do. Report cost-model accuracy as MAPE, which is safe here because latencies are far from zero, plus signed bias and decision regret.

### Cited Findings
- ARL is the average number of samples before an action signal. L0 (in control) should be high and L1 (shifted) low. — [NIST 6.3.2.3.1](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc3231.htm)
- Lucas & Saccucci compare schemes by fixing in-control ARL at 500 (other tables at 100–5,000) and comparing out-of-control ARLs. The in-control run length is nearly geometric, so the per-sample false-alarm probability is about 1/ARL0. — [Lucas & Saccucci 1990](https://www.stat.cmu.edu/technometrics/90-00/vol-32-01/v3201001.pdf)
- **TCPDBench metrics:**
  - `F_β = (1+β²)PR/(β²P + R)` with a margin of error around true change points (M = 5 in their experiments), avoiding double counting so that only one detection within the margin is a true positive.
  - Covering metric: `C(G, G′) = (1/T)·Σ_{A∈G} |A|·max_{A′∈G′} J(A, A′)`, with Jaccard index `J = |A∩A′|/|A∪A′|`.

  — [van den Burg & Williams, arXiv:2003.06222](https://arxiv.org/html/2003.06222v3)
- **Production detector reporting:** FALCON reports accuracy, FPR, and FNR against human-labeled traces (100%/0%/0% for computation; 99.1%/0%/2.3% for communication). Minder reports precision, recall, and F1 (0.904/0.883/0.893) plus mean reaction time (3.6 s). — [FALCON](https://arxiv.org/html/2410.12588); [Minder](https://www.usenix.org/system/files/nsdi25-deng.pdf)
- **Forecast-accuracy definitions:**
  - `MAE = mean(|e_t|)`, `RMSE = sqrt(mean(e_t²))`, and `MAPE = mean(|100·e_t/y_t|)`.
  - MAPE is infinite or undefined at y = 0, extreme near 0, assumes a meaningful zero, and penalizes negative errors more heavily than positive ones.
  - sMAPE is not recommended (Hyndman & Koehler 2006).
  - MASE scales errors by the in-sample MAE of a naïve forecast; a value below 1 means better than naïve.

  — [Hyndman & Athanasopoulos, FPP3 §5.8](https://otexts.com/fpp3/accuracy.html)
- **MAPE in GPU interference work:** Parallax calibrates by minimizing `MAPE(S,O) = (1/M)·Σ|T_actual − T_pred|/T_actual` over a grid and reports MAPE (4.33% for time-slicing on A6000). iGniter reports 1.53–5.02% error. The What-if study discards traces whose simulation error is ≥5%. — [Parallax](https://dl.acm.org/doi/full/10.1145/3827621); [iGniter](https://par.nsf.gov/servlets/purl/10431787); [arXiv:2505.05713](https://arxiv.org/html/2505.05713)
- A short baseline lowers the realized in-control ARL; use a few hundred baseline observations at minimum. — [ggchangepoint docs](https://pursuitofdatascience.github.io/ggchangepoint/reference/cpt_monitor.html)

### Inferences
- **Evaluation protocol for NetSplit (about 1–2 days on top of existing traces; hypothesis):**
  1. **Record once, replay many.** Log per-step stage0, stage1, and h with ground-truth injection on/off timestamps; the methodology already records injection flags and envelopes. Replay every detector over identical traces. Use healthy-only, "brief" (transient), and "sustained" traces, plus milder injections (smaller matrix sizes, e.g., 256–1024, giving about 1.1–1.3×) to map the delay versus false-alarm curve. The calibrated 1.5× injector makes detection trivially easy.
  2. **False alarms.** Report alarms per hour of healthy operation and empirical in-control ARL in requests and in steps. Report the transient false-alarm rate: the fraction of "brief" events that trigger an alarm when the policy is to ignore transients. Estimate tail ARL by block-bootstrapping healthy segments, which preserves autocorrelation.
  3. **Detection delay.** `D = t_alarm − t_onset` in requests, steps, and seconds, as mean, p50, and p95, conditional on detection. Also report a missed-detection rate within a deadline (e.g., 10 requests), and recovery-detection delay for moving back.
  4. **Change-point matching.** One-to-one matching with tolerance M = 5 requests (or a step count matching the injection-edge tolerance) to compute precision, recall, and F1 over onsets and recoveries.
  5. **Fair comparison.** Tune each detector's threshold (CUSUM h, EWMA L, PH λ, BOCPD probability, run length r) to the same in-control ARL (e.g., 1 false alarm per 1,000 requests), then compare delays at 1.1×, 1.2×, 1.5×, and 2× slowdowns and at several α_emu values.
- **Cost-model accuracy.**
  - For each condition and target k, predict `T̂(k) = k·t̂0 + (28−k)·t̂1 + ĥ` from measurements at k_current. After moving, compute `APE = |T̂(k) − T(k)|/T(k)` and report MAPE, max APE, and signed mean percentage error (bias).
  - Also report decision regret `(T(k_chosen) − T(k*))/T(k*)` and the fraction of decisions that picked the true best k. Regret is what matters to the controller.
  - Compare the per-layer multiplicative model against the affine `stage(k) = a + b·k` model (Sections 2 and 4).
  - MAPE is well-defined because T ≈ 20 ms ≫ 0. Add MASE against a naïve "T(k) unchanged since last measurement" predictor to show the model beats doing nothing.
- **Suggested detector shortlist to implement and compare:**
  1. The team's run rule (3 consecutive > 1.2×).
  2. Sliding-median-of-5 > 1.2×.
  3. Two-sided CUSUM on per-request log ratio with input winsorizing.
  4. EWMA chart (λ = 0.2, L tuned for the target ARL; 2.962 gives ARL0 = 500 under iid).
  5. river Page-Hinkley with rescaled δ and λ.
  6. BOCPD (Normal-Gamma) with the short-run-length posterior and 10% verification.

  Run 1–5 on per-request statistics; optionally run 3 and 4 per step as well for the speed comparison.

### Gaps
- No standard benchmark for latency-regime detection in GPU inference was found; TCPDBench is general-purpose time series. Ground truth comes from NetSplit's own injection logs.
- No published guidance was found on acceptable MAPE for split-point cost models specifically. The 2–9% errors reported by interference predictors (iGniter, Parallax) are the closest reference point.
