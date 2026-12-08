# Online switching theory for NetSplit: when to repartition a 28-layer LLM across two GPUs

Conventions used in these notes: **Cited Findings** contain only statements I checked in the linked source text (PDF or HTML read during this session). **Inferences** contain my translations into NetSplit variables and my own derivations, each tagged **[Own translation]**, **[Own derivation]**, or **[Own estimate]**. NetSplit notation used in every translation (my convention, not taken from any source):

- `K` = discrete candidate split set, `n = |K|`, `k ∈ {0,…,28}` = layers on GPU A (k = 0 or 28 is single-GPU).
- Decisions happen only at request boundaries `t = 1, 2, …`; `n_t` = decode steps served in interval t.
- `T_t(k)` = per-decode-step time of split k under the conditions in force during interval t (from the team's predictor or from profiling); `c_t(k) = n_t·T_t(k)` (+ prefill if modeled).
- `k_cur` = current split, `k_alt` = best alternative; `Δ_t = T_t(k_cur) − T_t(k_alt)` = per-step saving from moving.
- `C` or `C(k,k′)` = migration stall in seconds; `m ∈ {1,2}` = migrations charged to one slowdown episode; `margin ≥ 0`.
- `N̂` = predicted remaining decode steps before conditions change; `s` = decode steps elapsed since the current slowdown began; `L` = realized slowdown length in steps.
- `b = m·C/Δ` = break-even length in steps ("buy price ÷ rent rate").

---

## 1. Ski rental / rent-or-buy: deterministic break-even, randomized e/(e−1), and learning-augmented ski rental (Purohit, Svitkina & Kumar, NeurIPS 2018)

### Takeaway
Ski rental yields three directly implementable rule families. (i) The deterministic break-even rule keeps paying the per-step excess until the total equals the switching cost, then switches; it is (2 − 1/b)-competitive and optimal among deterministic rules. (ii) A randomized threshold drawn from an exponential-shaped distribution is e/(e−1) ≈ 1.58-competitive against an oblivious adversary and optimal among randomized rules. (iii) Purohit–Svitkina–Kumar's λ-rule uses a duration prediction to switch early (after λ·b) or late (after b/λ), giving (1+λ)-consistency and (1+1/λ)-robustness, a trade-off that Wei & Zhang proved cannot be beaten. In NetSplit units b = m·C/Δ steps, so break-even means "migrate once the slowdown has cost m·C seconds of excess". The team's draft rule `N̂·Δ > m·C + margin` is exactly PSK's Algorithm 1: optimal when N̂ is right, and with no worst-case bound when N̂ underestimates.

### Cited Findings
#### Classic deterministic and randomized ski rental
- Problem statement used by the learning-augmented literature: renting costs 1 per day, buying costs b, x = actual (unknown) number of ski days, y = predicted days, prediction error η = |y − x|, and the offline optimum is OPT = min{b, x} — [Purohit, Svitkina & Kumar, NeurIPS 2018, §2](https://proceedings.neurips.cc/paper_files/paper/2018/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf)
- Deterministic break-even: with rent 1/day and integer purchase price b ≥ 2, the optimal deterministic strategy "rents for b−1 days and buys at the beginning of day b, if skiing continues. Its competitive ratio is 2−1/b, which approaches 2 as b increases." The rule is attributed to Karlin, Manasse, Rudolph & Sleator, "Competitive snoopy caching," Algorithmica 3(1):79–119 (1988), and Mathieu's Brown lecture notes — [Wikipedia: Ski rental problem](https://en.wikipedia.org/wiki/Ski_rental_problem)
- Continuous version (spin-block: spinning costs time; blocking costs a context switch C). "Have the process spin for an amount of time equal to the cost of a context switch" costs at most twice the offline optimum. Theorem 6: no deterministic algorithm is c-competitive for c < 2 against a strong adversary — [Karlin, Manasse, McGeoch & Owicki, SODA 1990](https://courses.csail.mit.edu/6.895/fall03/handouts/papers/karlin.pdf)
- Optimal randomized rule: choose day i with `p_i = ((b−1)/b)^(b−i) · 1/(b·(1 − (1 − 1/b)^b))` for i ≤ b (p_i = 0 for i > b), rent i−1 days, and buy on the morning of day i if still skiing. Expected cost is at most e/(e−1) ≈ 1.58 × OPT as b → ∞, and "No randomized algorithm can do better." The analysis assumes an oblivious adversary, i.e., the duration is independent of the algorithm's coin flips — [Wikipedia: Ski rental problem](https://en.wikipedia.org/wiki/Ski_rental_problem) (attributing the algorithm to Karlin et al. SODA 1990 / Algorithmica 1994)
- Theorem 7: a randomized spin-block algorithm is strongly e/(e−1)-competitive against a weak (oblivious) adversary. Theorem 8: if durations come from a time-independent distribution P, the deterministic algorithm A* that minimizes expected cost under P satisfies E[cost(A*)] ≤ e/(e−1)·E[cost(OPT)]. An algorithm that estimates P from sample statistics "converges to e/(e−1) competitive behavior" — [Karlin et al. 1990](https://courses.csail.mit.edu/6.895/fall03/handouts/papers/karlin.pdf)
- Adaptive "last-value" rule: if the lock was last held for τ < C, spin for C; otherwise block immediately. This rule is 3-competitive against a strong adversary — [Karlin et al. 1990](https://courses.csail.mit.edu/6.895/fall03/handouts/papers/karlin.pdf)
- Multi-shop ski rental (Ai et al., SIGMETRICS 2014) adds a choice among providers with different rent and buy prices. Variants add costs for entering a shop or switching between providers — [Wikipedia: Ski rental problem](https://en.wikipedia.org/wiki/Ski_rental_problem)
- Turning off a single idle server is 2-competitive (deterministic) and asymptotically e/(e−1)-competitive (randomized). Both results extend to several sleep states with different power and transition costs (Irani et al.). When the costs of "buy" and "rent" change arbitrarily over time, "problems with this sort of dynamics typically have competitive ratios greater than 2" — [Lin, Wierman, Andrew & Thereska, INFOCOM 2011, related work](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)

#### Learning-augmented ski rental (Purohit, Svitkina & Kumar 2018, "PSK")
- Definitions: an algorithm is γ-robust if its competitive ratio c(η) ≤ γ for all η, and β-consistent if c(0) = β — [PSK](https://proceedings.neurips.cc/paper_files/paper/2018/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf)
- Algorithm 1 (naive): if y ≥ b, buy on the first day; else rent for all skiing days. Lemma 2.1: ALG ≤ OPT + η. It is 1-consistent but not robust: "its competitive ratio can be unbounded if the prediction y is small but x ≫ b" — [PSK](https://proceedings.neurips.cc/paper_files/paper/2018/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf)
- Algorithm 2 (deterministic, λ ∈ (0,1)): if y ≥ b, buy at the start of day ⌈λb⌉; else buy at the start of day ⌈b/λ⌉. Theorem 2.2: competitive ratio ≤ min{(1+λ)/λ, (1+λ) + η/((1−λ)·OPT)}, i.e., (1 + 1/λ)-robust and (1+λ)-consistent. "Greater trust in the predictor suggests setting λ close to zero… setting λ close to one is conservative" — [PSK](https://proceedings.neurips.cc/paper_files/paper/2018/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf)
- Algorithm 3 (randomized, λ ∈ (1/b, 1)):
  - If y ≥ b: let k = ⌊λb⌋ and `q_i = ((b−1)/b)^(k−i) · 1/(b·(1 − (1 − 1/b)^k))` for 1 ≤ i ≤ k.
  - Else: let ℓ = ⌈b/λ⌉ and `r_i = ((b−1)/b)^(ℓ−i) · 1/(b·(1 − (1 − 1/b)^ℓ))` for 1 ≤ i ≤ ℓ.
  - Sample day j from that distribution and buy at the start of day j.
  - Theorem 2.3: competitive ratio ≤ min{1/(1 − e^(−(λ − 1/b))), (λ/(1 − e^(−λ)))·(1 + η/OPT)}, i.e., robustness 1/(1 − e^(−(λ−1/b))) and consistency λ/(1 − e^(−λ)) — [PSK](https://proceedings.neurips.cc/paper_files/paper/2018/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf)
- PSK note that the randomized trade-off dominates the deterministic one: it always guarantees smaller consistency for a given robustness — [PSK](https://proceedings.neurips.cc/paper_files/paper/2018/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf)

#### Optimality of the PSK trade-offs (Wei & Zhang, NeurIPS 2020)
- Theorem 1.1: any (1+λ)-consistent deterministic ski-rental algorithm with predictions is at least (1 + 1/λ)-robust (also shown in Gollapudi–Panigrahi 2019 and Angelopoulos et al. 2020) — [Wei & Zhang, arXiv:2010.11443](https://arxiv.org/abs/2010.11443)
- Theorem 1.2: any randomized ski-rental algorithm with robustness γ has consistency β ≥ γ·log(1 + 1/(γ − 1)). The authors describe these lower bounds as tight and matching PSK's algorithmic results — [Wei & Zhang](https://arxiv.org/abs/2010.11443)

### Inferences
#### Mapping to NetSplit [Own translation]
- **Rent** = staying at `k_cur` while conditions favor `k_alt`, paying Δ per decode step. **Buy** = migrating, paying C one-way, or m·C if the return trip is charged up front.
- Ski days x ↔ realized slowdown length L in steps. Break-even `b = m·C/Δ` steps.
- PSK's y ↔ the predicted *total* slowdown length, made once at onset (y = N̂ at s = 0).
- Example arithmetic, not a measurement: C = 2 s and Δ = 4 ms/step give b = 500 steps (m = 1) or 1000 steps (m = 2).
- "Buy at the start of day j" ↔ migrate at the first request boundary after the slowdown has lasted j−1 steps. Restricting migrations to request boundaries adds at most one interval's excess, n_t·Δ, to ALG (additive slack).
- Time-varying Δ (e.g., contention intensity changes mid-slowdown): replace step counts by the accumulated excess `E(s) = Σ_{u≤s} Δ_u`. **[Own derivation]** Reparametrizing time by accumulated rent leaves the one-episode argument intact: if the rule buys, ALG ≤ 2·m·C and OPT = m·C; if it does not buy, ALG = OPT.
- Substituting γ = 1/(1 − e^(−λ)) into Wei & Zhang's bound gives β ≥ λ/(1 − e^(−λ)), exactly PSK's randomized consistency, so PSK's randomized rule sits on the optimal frontier. **[Own algebra]**

#### Candidate ski-rental rules in NetSplit variables
- **R0 – Greedy (migration-oblivious):** `k ← argmin_k T_t(k)` at every boundary. This is "buy on day 1" whenever the alternative looks better. **[Own derivation]** Suppose a slowdown lasts one request of n_t steps and conditions then revert. Greedy pays ≈ 2C (out and back) while OPT pays n_t·Δ, so the ratio is ≈ 2C/(n_t·Δ), unbounded as C/(n_tΔ) grows. Greedy is safe only when C ≪ n_t·Δ.
- **R1 – Team draft rule:** migrate iff `N̂·Δ > m·C + margin`.
  - With margin = 0 this is PSK Algorithm 1 with b = mC/Δ and y = N̂, so ALG ≤ OPT + Δ·|N̂ − L|.
  - It is perfect when N̂ is right. It is unbounded when N̂ underestimates a long slowdown, because it then never migrates.
  - A positive margin is equivalent to inflating b to (mC + margin)/Δ. **[Own translation of PSK Lemma 2.1]**
- **R2 – Break-even (accumulated excess):** migrate when `E(s) ≥ m·C`; with constant Δ, after s = ⌈mC/Δ⌉ steps. Ratio ≤ 2 − Δ/(mC) per one-way episode. **[Own translation]**
- **R3 – Randomized break-even:** at onset, draw a threshold s* with P(s* = i) = p_i (the formula above with b = ⌈mC/Δ⌉); migrate if the slowdown is still on after s* steps.
  - Continuous form: density `p(s) = e^(s/b) / (b·(e − 1))` on [0, b] (the limit of p_i; my algebra).
  - Expected ratio ≤ e/(e−1) ≈ 1.582, provided condition changes do not react to the controller's coin flip (plausible for an injected competing workload).
- **R4 – PSK deterministic:** at onset, if `N̂ ≥ b` migrate after ⌈λb⌉ slowdown steps (accumulated excess ≥ λ·mC); else migrate after ⌈b/λ⌉ steps (excess ≥ mC/λ). Ratio ≤ min{(1+λ)/λ, (1+λ) + η/((1−λ)OPT)} with η = |N̂ − L|.
  - Unlike R1, when N̂ says "short" this rule still migrates eventually.
- **R5 – PSK randomized:** sample j from q_i (prediction "long", over ⌊λb⌋ steps) or r_i (prediction "short", over ⌈b/λ⌉ steps), and migrate once the slowdown has lasted j steps.
- **R6 – Karlin last-value rule:** if the previous slowdown lasted < b steps, wait b steps (break-even); otherwise migrate immediately at onset. 3-competitive against a strong adversary per Karlin et al.'s spin-block analysis. **[Own translation]**
- General threshold x·b ("migrate after x·b steps of slowdown"): worst-case ratio = 1 + max(x, 1/x), read off PSK's proof cases (buy late, x ≥ 1: (b + xb)/b; buy early, x ≤ 1: (b + xb)/(xb)). **[Own derivation]**

| λ | PSK deterministic: consistency / robustness | PSK randomized (large b): consistency / robustness |
|---|---|---|
| 1 (plain break-even) | 2 / 2 | 1.582 / 1.582 |
| 0.5 | 1.5 / 3 | 1.271 / 2.541 |
| 0.25 | 1.25 / 5 | 1.130 / 4.521 |
| 0.1 | 1.1 / 11 | 1.051 / 10.51 |

(These values come from plugging λ into PSK's Theorems 2.2 and 2.3 with 1/b → 0. **[Own arithmetic]**)

#### Round trips and the meaning of m [Own derivation]
- If the controller will certainly return to the original split when the slowdown ends, OPT for one episode ≈ min{L·Δ, 2C}, which is a ski rental with buy price 2C.
  - Threshold 2C/Δ (m = 2) is then 2-competitive on the episode.
  - Threshold C/Δ (m = 1) can pay C (excess) + 2C (out and back) = 3C when L barely exceeds C/Δ, while OPT pays ≈ C (ratio ≈ 3).
- If the slowdown never ends, m = 2 pays 2C + C = 3C against OPT = C (ratio 3), while m = 1 is 2-competitive.
- So no fixed m beats 3 in the worst case across "returns happen" and "returns don't happen". This matches the 2n − 1 = 3 lower bound for two-state metrical task systems (Section 2). The work-function counter in Section 2 achieves 3 without knowing in advance whether a return will occur.
- The return itself is a second ski rental. Once the slowdown ends, staying at k_alt costs `Δ′ = T_normal(k_alt) − T_normal(k_orig)` per step, so the return leg has b′ = C/Δ′.

#### Implementation notes [Own estimate]
- R0–R6 are each under one day of code once two pieces exist: an onset/offset detector (Section 3) and Δ from the team's T(k) predictor.
- For R3 and R5, fix and log RNG seeds, and average results over ≥ 30 seeds when evaluating.

### Gaps
- PSK's guarantees assume one prediction made at the start. I found no source analyzing ski rental when the prediction N̂ is re-issued at every request boundary, which is what a NetSplit controller would naturally do.
- Ski-rental guarantees cover one episode with an absorbing "buy". Repeated slowdowns with returns need the MTS analysis (Section 2).
- I did not retrieve the original 1988 snoopy-caching paper; the break-even attribution comes via Wikipedia and Karlin et al. 1990.
- I did not retrieve Irani et al.'s multi-sleep-state algorithm. It is the natural source for choosing among several candidate splits with different (C(k,k′), Δ) pairs inside one slowdown; its deterministic-2 / randomized-e/(e−1) results are known here only through Lin et al.'s citation.

---

## 2. Metrical task systems and smoothed online convex optimization with switching costs: WFA, LCP, RHC/AFHC/CHC, OBD

### Takeaway
For a small discrete split set with migration costs, the right abstraction is a metrical task system (MTS). The work-function algorithm (WFA) is (2n−1)-competitive, and no deterministic algorithm does better (n = number of splits). With two splits, the WFA reduces to a clipped cumulative-cost counter with a hysteresis band of ±C (ratio 3, optimal).

If per-step cost is convex in k and migration cost is linear in layers moved, the problem matches "dynamic right-sizing": Lazy Capacity Provisioning (LCP) is 3-competitive for any number of splits (optimal for deterministic algorithms in the discrete setting), and randomized rounding achieves 2.

Prediction-window controllers (Receding Horizon Control/MPC, Averaging Fixed Horizon Control, Committed Horizon Control) approach 1 + O(1/w) with perfect lookahead. Plain RHC can lose that guarantee in heterogeneous settings by oscillating. Online Balanced Descent targets continuous, high-dimensional action spaces and fits NetSplit poorly.

### Cited Findings
#### MTS basics and the work-function algorithm (WFA)
- MTS model: a metric space M of states with initial state x0. At each time t a cost function ℓ_t arrives; the algorithm either stays at x_{t−1} and pays ℓ_t(x_{t−1}), or moves to x_t and pays dist(x_{t−1}, x_t) + ℓ_t(x_t) — [Antoniadis et al., ICML 2020](https://arxiv.org/abs/2003.02144)
- Borodin–Linial–Saks (JACM 1992): the competitive ratio is w(S,d) = 2|S| − 1 for every task system with symmetric d, and O(|S|²) for every task system. For the uniform metric, the randomized ratio is O(log |S|). "w-competitive" means cost within an additive constant of w × OPT — [Borodin, Linial & Saks 1992](https://www.cs.toronto.edu/~bor/Papers/optimal-online-algorithm-for-metrical-task-systems.pdf)
- Work function / offline DP: `w_{i+1}(s) = min_x { w_i(x) + d(x,s) + r_{i+1}(s) }`.
  - WFA: `s_{i+1} = argmin_{s′} { w_{i+1}(s′) + d(s_i, s′) }`, subject to `w_{i+1}(s_{i+1}) = w_i(s_{i+1}) + r_{i+1}(s_{i+1})`.
  - "The online WFA for an MTS with N states is ρ = 2N − 1 competitive"; a "cruel adversary" (always charging the algorithm's current state) forces ρ ≥ 2N − 1, so 2N − 1 is the optimal deterministic ratio. There is a polylog(N) randomized algorithm for every MTS — [Borodin, CSC2421 lecture notes](http://www.cs.toronto.edu/~bor/2421f19/lectures/W3.pdf)
- Same definitions with the serve-then-move convention: `W_t[s] = min_{s′} W_{t−1}[s′] + Cost(r_t, s′) + d(s′, s)`, W_0[s] = 0; computable offline by DP with OPT = min_s W_n[s] and the schedule recovered by backtracking. Theorem: the WFA is (2n−1)-competitive — [Chau, ANU Advanced Algorithms lecture 9](https://users.cecs.anu.edu.au/~sid.chau/teaching/algo/lect9.pdf)
- Analysis uses the potential Φ_t = w_t(i_t) + 2·Σ_{i≠i_t} w_t(i), yielding ALG ≤ (2N − 1)(OPT + D), where D = metric diameter. The lower bound only needs "elementary" tasks (cost ε on one state) — [Wisconsin CS880 lecture 21 notes](https://pages.cs.wisc.edu/~shuchi/courses/880-F19/scribe-notes/lecture21-draft.pdf)
- BLS's simpler "traversal" algorithms stay in each state until the processing cost there equals the transition cost to the next state, and incur exactly 2·Σ d(s_{i−1}, s_i) per cycle. Their "good traversal" algorithm achieves 8(n − 1); the optimal 2n−1 needs a more refined algorithm — [Borodin, Linial & Saks 1992](https://www.cs.toronto.edu/~bor/Papers/optimal-online-algorithm-for-metrical-task-systems.pdf)
- As cited by Lin et al. (2012), a prediction window of w can improve the performance of an MTS by a factor of at most 2w — [Lin, Liu, Wierman & Andrew, IGCC 2012](https://doi.org/10.1109/igcc.2012.6322266)

#### Lazy Capacity Provisioning (Lin, Wierman, Andrew & Thereska, INFOCOM 2011)
- Model (homogeneous right-sizing): minimize `Σ_t x_t·f(λ_t/x_t) + β·Σ_t (x_t − x_{t−1})^+` subject to x_t ≥ λ_t (a convex problem) — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)
- Bounds:
  - x^L_τ = last element of the solution to the prefix problem over times 1..τ that charges β for each server turned **on**.
  - x^U_τ = the same, but charging β for each server turned **off**.
  - Lemma 1: x^L_τ ≤ x*_τ ≤ x^U_τ.
  - Projection operator: (x)^b_a = max(min(x, b), a) — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)
- Offline optimum (Theorem 1), a backward recurrence: x*_τ = 0 for τ ≥ T, and `x*_τ = (x*_{τ+1}) projected onto [x^L_τ, x^U_τ]` for τ ≤ T − 1. The optimum "lazily" stays put unless the bounds force the smallest possible change — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)
- LCP(w), a forward recurrence: `x^{LCP(w)}_τ = (x^{LCP(w)}_{τ−1}) projected onto [x^{L,w}_τ, x^{U,w}_τ]`, where the refined bounds use arrivals known through τ + w (Lemma 2: x^L_τ ≤ x^{L,w}_τ ≤ x*_τ ≤ x^{U,w}_τ ≤ x^U_τ) — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)
- Theorem 2: LCP(w) is 3-competitive, and for any finite w and ε > 0 some instance makes it cost more than (3 − ε)·OPT. The ratio is independent of w, β, and f; "even the 'myopic' LCP(0) is 3-competitive". On real traces LCP(w) "is far better than 3-competitive, incurring nearly the optimal cost" — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf); tightness also in [Lin et al., Allerton 2011](https://doi.org/10.1109/allerton.2011.6120298)
- Computation: the bounds only need history since the most recent point at which both bound solutions are increasing or both decreasing — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)

#### Discrete setting (Albers & Quedenfeld, SPAA 2018, extended version)
- Discrete right-sizing: x_t ∈ {0,…,m} integer; convex f_t; switching cost β(x_t − x_{t−1})^+, with "a cost of powering down servers… folded into this cost"; x_0 = x_{T+1} = 0 — [Albers & Quedenfeld, arXiv:1807.05112](https://arxiv.org/abs/1807.05112)
- Results:
  - The offline problem is solvable in polynomial time, O(T log m), by binary search in a layered graph; the straightforward graph approach takes O(T·m).
  - LCP extended to the discrete setting is 3-competitive, and no deterministic online algorithm can do better than 3.
  - A randomized algorithm (Bansal et al.'s continuous 2-competitive algorithm plus randomized rounding) is 2-competitive against an oblivious adversary, and 2 is a lower bound for randomized algorithms.
  - In the continuous setting, 2 is a lower bound, matching Bansal et al. (also shown by Antoniadis & Schewior) — [Albers & Quedenfeld](https://arxiv.org/abs/1807.05112)
- Prior work as summarized there:
  - Bansal et al. gave a 2-competitive continuous algorithm and a 3-competitive memoryless algorithm (best possible for deterministic memoryless algorithms), with an original lower bound of 1.86.
  - Andrew et al. showed O(1)-competitiveness and sublinear regret cannot be achieved simultaneously — [Albers & Quedenfeld](https://arxiv.org/abs/1807.05112)

#### Prediction-window algorithms: RHC, FHC, AFHC, CHC
- RHC (= model predictive control): at time τ, solve the cost minimization over the window (τ, τ+w) given the starting state x_{τ−1}, and implement only the first decision: `x_{RHC,τ} = X^τ_τ(x_{RHC,τ−1})` — [Lin, Liu, Wierman & Andrew, IGCC 2012](https://doi.org/10.1109/igcc.2012.6322266)
- RHC guarantees and failure mode:
  - Theorem 1: in the homogeneous setting (scalar x), RHC is (1 + β/((w+1)·e_0))-competitive, where e_0 is the cost of running an idle server.
  - Theorem 3: in the heterogeneous setting (S ≥ 2), RHC is no better than (1 + max_s β_s/e_{0,s})-competitive for any w, i.e., more lookahead does not help in the worst case.
  - Cause: RHC "may change provisioning due to (wrongly) assuming that the switching cost would get paid off within the prediction window" — [IGCC 2012](https://doi.org/10.1109/igcc.2012.6322266)
- FHC(k): version k re-plans only at times τ ≡ k mod (w+1) and commits to all w+1 decisions of each window. AFHC averages the w+1 versions: `x_{AFHC,t} = Σ_{n=1}^{w+1} x^{(n)}_t / (w+1)`.
  - Theorem 4: in the homogeneous setting, cost(RHC) ≤ cost(AFHC).
  - Theorem 6: in both settings, AFHC is (1 + max_s β_s/((w+1)·e_{0,s}))-competitive — [IGCC 2012](https://doi.org/10.1109/igcc.2012.6322266)
- With noisy predictions: achieving sublinear regret and a constant competitive ratio requires an unbounded prediction window in adversarial settings, but under stochastic prediction-error models AFHC achieves both in expectation with a constant-size window, and its performance is tightly concentrated — [Chen, Agarwal, Wierman, Barman & Andrew, SIGMETRICS 2015, arXiv:1504.06681](https://arxiv.org/abs/1504.06681)
- Committed Horizon Control (CHC) commits to v steps of each w-step plan: v = 1 is RHC and v = w is AFHC. RHC's non-commitment "makes RHC susceptible to switching costs", while AFHC is "entirely dependent on the accuracy of predictions". The optimal commitment level depends on prediction-noise variance and correlation — [Chen, Comden, Liu, Gandhi & Wierman, SIGMETRICS 2016](https://doi.org/10.1145/2896377.2901464)

#### Online Balanced Descent (OBD) and successors
- OBD: `x_t = Π^Φ_{K_l}(x_{t−1})`, the Bregman projection of the previous point onto the sublevel set K_l = {x : f_t(x) ≤ l}. The "primal balance" chooses l so that ‖x(l) − x_{t−1}‖ = β·l, or x(l) = argmin f_t with ‖x(l) − x_{t−1}‖ < β·l. It is memoryless and achieves a dimension-free ratio of 3 + O(1/α) for α-locally-polyhedral costs; any SOCO algorithm has an Ω(√d) lower bound in general — [Chen, Goel & Wierman, COLT 2018](https://arxiv.org/abs/1803.10366)
- For m-strongly convex hitting costs with squared-ℓ2 movement: no algorithm achieves o(m^(−1/2)) as m → 0; OBD is Ω(m^(−2/3)); G-OBD and R-OBD achieve O(m^(−1/2)), and R-OBD also has sublinear regret — [Goel, Lin, Sun & Wierman, NeurIPS 2019](https://arxiv.org/abs/1905.12776)

#### MTS with learned predictions
- Action predictions p_t (the state an offline algorithm would occupy), with error η = Σ_t dist(p_t, o_t). Follow-the-Prediction: `x_t ← argmin_x { ℓ_t(x) + 2·dist(x, p_t) }`, with cost(FtP) ≤ cost(Off) + 4·Σ_t η_t (Lemma 17).
  - Theorem 1: combining FtP with any deterministic α-competitive MTS algorithm yields a deterministic 9·min{α, 1 + 4η/Off}-competitive algorithm.
  - Theorem 2: the randomized version costs (1+ε)·min{α, 1 + 4η/Off}·Off + O(D/ε).
  - The combination uses Fiat et al. (1994) and Blum & Burch (2000) — [Antoniadis, Coester, Eliáš, Polak & Simon, ICML 2020](https://arxiv.org/abs/2003.02144)

### Inferences
#### Two splits = two-state MTS; the WFA is a hysteresis counter [Own derivation]
- Let A = k (best under normal conditions), B = k′ (best during the slowdown), and d(A,B) = C.
- With the serve-then-move work function, let a_t = w_{t−1}(A) + c_t(A) and b_t = w_{t−1}(B) + c_t(B). Then w_t(A) = min{a_t, b_t + C} and w_t(B) = min{b_t, a_t + C}.
- Checking the three cases (a_t − b_t inside [−C, C], above C, below −C) gives, for `D_t := w_t(A) − w_t(B)`:

  `D_t = clip( D_{t−1} + n_t·(T_t(k) − T_t(k′)), −C, +C )`, with D_0 = −C when starting at k (w_0(A) = 0, w_0(B) = C).

- **WFA decision rule** (the support constraint breaks ties): at k, migrate to k′ exactly when the update hits the +C clip; at k′, migrate back exactly when it hits −C; otherwise stay.
- Properties:
  - (a) It is a hysteresis band of width 2C in accumulated-cost space.
  - (b) In a fresh slowdown with constant Δ (the counter sits at −C after a long normal period), the first migration happens after 2C/Δ steps. The team's m = 2 appears automatically, but applied to *observed* rather than predicted excess.
  - (c) After migrating, the counter must fall by 2C, i.e., 2C/Δ′ steps of normal conditions with Δ′ = T_normal(k′) − T_normal(k), before the controller returns.
  - (d) Short flaps leave "memory": a partial slowdown raises D, and the next slowdown triggers sooner.
  - (e) Worst-case guarantee 3 = 2n − 1 from the WFA bound, and BLS's lower bound says no deterministic two-split rule can beat 3.
  - (f) Cost is O(1) per request, but it needs the counterfactual T_t for both splits at every boundary (from the predictor).

#### Information timing caveat [Own derivation]
- In the MTS model, task t's cost vector is revealed *before* the algorithm picks the state that serves it. A NetSplit controller deciding at boundary t only knows conditions up to t−1.
- The practical implementation feeds the most recently observed c_{t−1}(·) (or the predictor's estimate of c_t) into the counter or work function, i.e., "serve, then optionally migrate". Avin et al. note that this reordering costs nothing extra in their repartitioning model.
- In general MTS the lag can add up to one interval's cost difference (≤ n_t·max_k |T_t(k) − T_t(k_cur)|) per migration: an additive term, small when requests are short relative to b.

#### Threshold choice under the "cruel" adversary [Own derivation]
- Consider the rule "switch when the cost accumulated in the current state since arriving reaches θ·C", against an adversary that always charges the current state.
- ALG pays (2θ + 2)·C per cycle; OPT pays min{θ, 2}·C per cycle (sit still, or dodge with two moves).
- Ratio = (2θ + 2)/min{θ, 2}, minimized at θ = 2 (ratio 3).
- θ = 1, i.e., one-way ski rental applied in both directions with a reset after each move, gives ratio 4.

#### Do not reset the counter when conditions flip [Own derivation]
- A per-episode ski-rental counter that resets whenever the slowdown ends can be driven to *never* migrate. The adversary uses slowdowns lasting just under b steps, separated by one-request normal phases.
- ALG then pays ≈ m·C per cycle, while OPT migrates once and pays ≈ n_t·Δ′ per cycle: unbounded ratio.
- The WFA counter instead decays at the observed reverse advantage, which is why it stays 3-competitive.

#### Two splits as discrete right-sizing with m = 1 [Own derivation]
- With x ∈ {0, 1}, any pair (f_t(0), f_t(1)) is convex (its linear interpolation).
- Charging β = 2C on up-moves only is equivalent to charging C per move in each direction when the start and end states coincide (Albers & Quedenfeld fold power-down costs into β the same way).
- So Albers & Quedenfeld's randomized 2-competitive discrete algorithm, and discrete LCP (3), apply to the two-split case.
- I did not check whether their randomized lower bound of 2 needs m > 1.

#### More than two candidate splits [Own translation]
- **n-split WFA:** `w_t(k) = min_{j∈K} [ w_{t−1}(j) + c_t(j) + C(j,k) ]`. Move to argmin_k [w_t(k) + C(k_{t−1}, k)] among k satisfying w_t(k) = w_{t−1}(k) + c_t(k).
  - O(n²) per boundary, trivial for n ≤ 29.
  - The guarantee 2n − 1 (+ additive diameter term) is weak: 9 for 5 splits, 57 for 29. Restrict K to a few candidates (e.g., the best split per condition level).
- **Discrete LCP** applies when (i) T_t(k) is convex in k over K and (ii) migration cost is `c_layer·|k − k′|` with no fixed overhead. Then:
  - Maintain two work functions with one-sided switching cost β = 2·c_layer: W^L charges only increases in k, W^U only decreases.
  - Set x^L_t = argmin_k W^L_t(k), x^U_t = argmin_k W^U_t(k), and `k_t = min( max(k_{t−1}, x^L_t), x^U_t )`.
  - Guarantee: 3 for any n (Albers & Quedenfeld, discrete). Cost: O(n²) per boundary.
  - Caveats: break ties consistently. Convexity can fail at the single-GPU endpoints if they skip the inter-GPU transfer: if `T(k) = k·t_A + (28−k)·t_B + t_comm·1{0<k<28}`, the second difference at k = 1 is −t_comm < 0. In that case apply LCP to interior splits only or fall back to the WFA.
  - Any fixed per-migration overhead (e.g., NCCL setup) breaks LCP's linear switching-cost assumption but is still a valid MTS metric (WFA applies).
- **Asymmetric migration costs** (k→k′ ≠ k′→k): MTS theory assumes a symmetric metric. Over any closed cycle only the round-trip sum matters, so symmetrize as `C_sym = (C(k,k′) + C(k′,k))/2`.

#### Prediction-window control in NetSplit [Own translation]
- **RHC/MPC:**
  - At each boundary, build a forecast of c_{t..t+w}(k), e.g., "current conditions persist for N̂ steps, then revert".
  - Run a (w+1)-stage DP from k_{t−1}, O(w·n²), and apply only the first decision.
  - Watch for the Theorem 3 failure mode: oscillation whenever the forecast claims a switch "pays back within the window".
- **FHC/AFHC with discrete K:** averaging splits is impossible. One alternative picks a uniformly random FHC phase offset at start-up. Its expected cost equals the average of the FHC copies' costs, which is the quantity AFHC's analysis bounds (if the proof goes through that average via convexity). **Verify against the proof before claiming the bound.**
- **CHC:** commit to v decisions per plan; v trades responsiveness against switching.
- Translating `1 + β/((w+1)·e_0)` to NetSplit gives roughly C relative to (w+1) × (minimum per-interval cost). The window must cover served time many times larger than C before lookahead makes RHC/AFHC near-optimal. This is only a loose analogy, because NetSplit's cost is not "per active server".

#### OBD/R-OBD [Own assessment]
- These are designed for continuous convex action spaces with norm-based movement costs. NetSplit's action set is small and discrete, and T(k) may be non-convex.
- Relaxing k to [0, 28] and rounding voids the guarantees. Not worth implementing in a two-week project.

#### Learning-augmented MTS in NetSplit [Own translation]
- Predicted split p_t: for example, the oracle's choice on similar past traces, or a classifier on measured conditions.
- FtP: `k_t = argmin_{k∈K} [ c_t(k) + 2·C(k, p_t) ]`. Robustify it by running the WFA alongside and switching between the two with the Fiat et al. / Blum–Burch combiner, giving 9·min{2n−1, 1 + 4η/OPT}.
- FtP alone is ~1 day of work; the combiner is the hard part (3+ days) and optional. **[Own estimate]**

### Gaps
- Exact randomized competitive ratio of a general two-state MTS (beyond the right-sizing mapping above): not verified.
- RHC/AFHC/CHC bounds are proven for continuous convex settings; I found no source proving them for a discrete configuration set.
- I did not read Bansal et al. (APPROX 2015) directly; its 2-competitive continuous algorithm is known here only through Albers & Quedenfeld and the OBD paper.
- No source retrieved on MTS with asymmetric (non-metric) switching costs.

---

## 3. Hysteresis/threshold policies, dwell times, MDP/optimal-stopping formulations, and Bayesian remaining-duration estimates

### Takeaway
Production systems prevent flapping with hysteresis bands, stabilization windows, cooldowns, and "k-of-n sustained violation" filters. Control theory formalizes these as (average) dwell-time constraints, and MDP models of migration with switching costs yield threshold (band) policies.

For one slowdown with a known duration distribution, the expected-cost-optimal rule is an optimal-stopping threshold set by the hazard rate: migrate once the per-step probability that the slowdown ends falls to Δ/(m·C). That means "decide at onset" (the draft rule) for memoryless or increasing-hazard durations, and "wait, then migrate" for heavy-tailed durations. A Gamma prior on an exponential end-rate gives a Lomax (Pareto II) remaining-duration predictive whose mean grows linearly with elapsed time.

### Cited Findings
- **Kubernetes HPA:**
  - It skips scaling if the desired/current metric ratio is within a tolerance of 1.0 (default 10%).
  - Scale-down uses a stabilization window (default 300 s) that picks the highest recommendation within the window. By default there is no stabilization window for scale-up, which may add up to 4 pods or 100% every 15 s.
  - The docs describe flapping prevention as "similar to the concept of hysteresis in cybernetics" — [Kubernetes HPA docs](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)
- **AWS EC2 Auto Scaling:** after launching or terminating instances, the group waits for a cooldown (default 300 s) before further simple-scaling activity, "to let your Auto Scaling group stabilize". AWS now recommends target-tracking or step scaling over simple scaling with cooldowns, and suggests shorter policy-specific cooldowns for scale-in — [AWS docs](https://docs.aws.amazon.com/autoscaling/ec2/userguide/ec2-auto-scaling-scaling-cooldowns.html)
- **Dwell time (Hespanha & Morse):**
  - Fixed dwell time τ_D: consecutive switches are at least τ_D apart.
  - Average dwell time: `N_σ(t, τ) ≤ N_0 + (t − τ)/τ_D` for all t ≥ τ ≥ 0, where N_σ counts switches in (τ, t) and N_0 is the "chatter bound".
  - Switching among stable linear systems is exponentially stable if switching is "slow-on-the-average" (τ_D large enough) — [Hespanha & Morse, CDC 1999](https://web.ece.ucsb.edu/~hespanha/published/avedwell.pdf)
- **Sandpiper (VM migration):**
  - A hotspot is flagged only if at least k of the n most recent observations *and* the next predicted value exceed a threshold. The defaults are 3 of 5 readings and a 75% threshold, and the predictor is AR(1): `û_{k+1} = μ + φ(u_k − μ)`.
  - Small k means aggressive detection; large k or larger n means conservative detection.
  - A CPU-intensive Apache server's throughput "can drop by more than 50% during a migration" — [Wood et al., NSDI 2007](https://www.usenix.org/legacy/event/nsdi07/tech/full_papers/wood/wood.pdf)
- **Service migration as an MDP (mobile edge clouds):**
  - Minimize the discounted cost `E[Σ_t γ^t C_{π(s_t)}(s_t)]`, where the state is the user–service offset and the one-slot cost is 0, β (transmission only), 1 (migration only), or β + 1 (both).
  - For 1-D random-walk mobility there is an optimal threshold policy (k1, k2): do not migrate when k1 ≤ s ≤ k2, and migrate otherwise. A polynomial-time algorithm finds the thresholds — [Wang et al., arXiv:1503.05141](https://arxiv.org/abs/1503.05141)
  - The general formulation uses non-decreasing migration cost c_m(x) and transmission cost c_d(x) — [Wang et al., IFIP Networking 2015](https://shiqiang.wang/papers/WS_Networking2015.pdf)
- **CUSUM (Page 1954):** `S_0 = 0`, `S_{n+1} = max(0, S_n + x_{n+1} − ω_n)`, and a change is declared when S exceeds a threshold (a min-version detects decreases). It differs from SPRT by using zero as a holding barrier. Performance is measured by average run length, which captures both false-alarm expense and detection delay — [Wikipedia: CUSUM](https://en.wikipedia.org/wiki/CUSUM)
- **Learned rent-to-buy (Krishnan, Long & Vitter):** for sequential rent-to-buy with i.i.d. durations from an unknown distribution, the straightforward approach uses "that cutoff b for the current round which would have had the lowest total cost had we used it in the past". It converges to the best fixed cutoff but needs O(t) space and time. Their algorithm uses O(√t) space and converges at rate O(√(log t / t)); an O(1)-space variant is within O(min{M, c}/s) of optimal. On HP disk traces it beat the nonadaptive 2-competitive algorithm — [Krishnan, Long & Vitter, Algorithmica 1999](https://ittc.ku.edu/~jsv/Papers/KLV95.learningOfficial.pdf)
- Karlin et al. Theorem 8: the expected-cost-optimal threshold for a known duration distribution costs at most e/(e−1) times the offline optimum in expectation — [Karlin et al. 1990](https://courses.csail.mit.edu/6.895/fall03/handouts/papers/karlin.pdf)
- **Lomax (Pareto II):**
  - If the rate λ ~ Gamma(shape k, scale θ) and X | λ ~ Exponential(rate λ), then X ~ Lomax(shape k, scale 1/θ).
  - CDF `1 − (1 + x/λ)^(−α)`; mean λ/(α−1) for α > 1; median λ(2^(1/α) − 1) — [Wikipedia: Lomax distribution](https://en.wikipedia.org/wiki/Lomax_distribution)
- **Lindy's law:** `E[T − t | T > t] = p·t`, equivalent to Pareto survival (c/t)^ε with ε = 1 + 1/p and hazard ε/t. Only exponents 1 < ε < ∞ give finite-mean lifetimes satisfying the law, and "mortality rate decreases with time" — [Wikipedia: Lindy effect](https://en.wikipedia.org/wiki/Lindy_effect)

### Inferences
#### Optimal stopping with a known slowdown-duration distribution [Own derivation]
- A slowdown of random length L has survival S, density f, and hazard h = f/S. Threshold τ means: migrate at elapsed τ if still slowed (m·C charged if migrating). Expected cost:

  `J(τ) = Δ·E[min(L, τ)] + m·C·P(L > τ)`, so `J′(τ) = S(τ)·(Δ − m·C·h(τ))`.

- **Constant hazard (exponential, mean μ):** the sign of J′ never changes, so τ* = 0 if μ·Δ > m·C, else τ* = ∞. This is exactly the draft rule with N̂ = μ and margin 0: the draft rule is Bayes-optimal under memoryless durations with a known mean.
- **Increasing hazard (IFR, e.g., competing jobs of roughly fixed length):** J rises, then falls, so only τ = 0 or τ = ∞ can be optimal. Compare J(0) = m·C with J(∞) = Δ·E[L]; again the draft rule, with N̂ = E[L] at onset.
- **Decreasing hazard (DFR, heavy tails):** J falls while h(τ) > Δ/(mC) and rises afterwards, so migrate at the τ* where `h(τ*) = Δ/(m·C)`.
  - Lomax(α, λ): h(s) = α/(λ + s), so `τ* = α·m·C/Δ − λ` (or 0 if negative).
  - Pareto/Lindy (hazard ε/s): `τ* = ε·m·C/Δ`. In the "lasts as long as it already has" case (p = 1, ε = 2), τ* = 2·m·C/Δ.
- **Expected-cost vs. worst-case thresholds:**
  - Under heavy tails, the draft rule's "expected remaining × Δ vs. cost" comparison is not the expected-cost optimum. It reacts to the mean residual life, which the tail inflates; the optimum reacts to the hazard.
  - Example, Pareto ε = 2 with minimum duration c ≤ B = mC/Δ: J(B) = 2cΔ, while J(2B) = (2c − c²/(4B))Δ, so the gap is at most 12.5% of expected cost.
  - The worst-case-optimal (ski-rental) threshold is B and the Bayes-optimal one is 2B. Expect the competitive-ratio and average-case rankings of the rules to differ by trace family.

#### Bayesian remaining duration [Own derivation from the sourced Gamma–exponential mixture]
- Assume slowdown lengths are exponential with unknown end-rate μ, with prior μ ~ Gamma(shape a, rate b₀).
- After n completed slowdowns of lengths L₁…L_n, with the current one alive for s steps, conjugacy gives posterior Gamma(a + n, b₀ + ΣL_i + s). The censored current episode contributes exposure s but no event.
- The remaining duration is therefore Lomax(a + n, b₀ + ΣL_i + s):
  - `E[remaining] = (b₀ + ΣL_i + s)/(a + n − 1)` (needs a + n > 1). Use this as N̂ in the draft rule. It grows linearly in s (Lindy-like) with slope 1/(a + n − 1), and the slope vanishes as n grows, recovering the memoryless estimate ≈ sample mean.
  - Expected-cost stopping rule: migrate once `(a + n)/(b₀ + ΣL_i + s) ≤ Δ/(m·C)`, i.e., `s ≥ (a + n)·m·C/Δ − b₀ − ΣL_i`. As n → ∞ this collapses to "immediately" if the mean episode exceeds mC/Δ, and "practically never" otherwise.
- Use the same machinery, with its own prior and Δ′, for the move-back decision after the slowdown ends.
- Weakly-informative prior suggestion: a = 2, b₀ = (a − 1) × (guessed mean slowdown length).

#### MDP formulation for NetSplit [Own translation]
- State = (current split k, regime r ∈ {normal, slow}), or (k, belief π_t = P(slow)) when the regime is only observed through noisy step-time measurements.
- Action = target split. Per-interval cost = c_t(k) + C(k, k′).
- Model the regime as a 2-state Markov chain with per-step switch probabilities (q_on, q_off) estimated from traces. Value iteration over |K| × 2 states (or a belief grid) is cheap.
- With a fully observed regime and geometric durations, the stationary policy is "migrate at onset or never" per regime (the memoryless case above). By analogy with Wang et al.'s threshold proof, the partially observed version should yield a band (hysteresis) policy in π; not proven here.

#### Dwell times, stabilization, and detection front-ends [Own translation]
- **Minimum dwell τ_min between migrations** caps the fraction of time spent migrating at C/τ_min (e.g., τ_min = 20·C caps it at 5%). The average-dwell version allows N₀ bursts: #migrations in any window Θ ≤ N₀ + Θ/τ_D.
- **Asymmetric stabilization (HPA-like):** react quickly when the alternative split is much faster (no window), but require a stabilization window before moving back, or the reverse, depending on which mistake is costlier.
- **k-of-n filter (Sandpiper-like):** start a ski-rental counter only once k of the last n step-time samples exceed T_normal(k_cur)·(1 + tolerance), and optionally once an AR(1) forecast agrees.
- **CUSUM onset/offset detection:** use residuals x = measured step time − T_normal(k_cur) and S ← max(0, S + x − ω); declare onset when S > h. The two-split WFA counter in Section 2 has the same clipped-cumulative-sum form, with cost differences in place of log-likelihood ratios.

### Gaps
- No source retrieved proving threshold/hysteresis structure for a POMDP with switching costs (the belief-band claim above is by analogy).
- Dixit-style real-options hysteresis (entry/exit with sunk costs) was not retrieved.
- No survival-analysis (e.g., Kaplan–Meier hazard estimation) source retrieved; the hazard-estimation recipe above is standard but unsourced here.

---

## 4. Estimating the horizon N (expected remaining duration of current conditions)

### Takeaway
"It will last as long as it already has" is both Lindy's law with proportion p = 1 (Pareto lifetimes) and Gott's Copernican median estimate. Plugging `N̂ = s` (elapsed) into the draft rule makes it fire exactly at the ski-rental break-even s = m·C/Δ, so the draft rule with a Lindy estimator *is* the 2-competitive deterministic ski-rental rule.

Exponential durations make the remaining time constant, so decide at onset. Heavy tails make it grow with age, so wait, then move. Uncertainty about the rate alone produces Lindy-like growth early on. Cheap learned alternatives are Karlin's last-value rule and Krishnan–Long–Vitter's empirically best cutoff over past episodes.

### Cited Findings
- Lindy's law: `E[T − t | T > t] = p·t` ⇔ Pareto survival `(c/t)^ε` with ε = 1 + 1/p and hazard ε/t. It applies to "non-perishable" things, for which mortality decreases with time — [Wikipedia: Lindy effect](https://en.wikipedia.org/wiki/Lindy_effect)
- Mandelbrot's version: "However long a person's past collected works, it will on the average continue for an equal additional amount" — [Wikipedia: Lindy effect](https://en.wikipedia.org/wiki/Lindy_effect)
- Gott's Copernican/"delta-t" argument, applied to elapsed time: for humanity at n = 200,000 years, the 97.5% upper bound is N ≤ 40n and the lower bound is N ≥ 200,000 × 40/39. This gives "95% confidence that humans will go extinct between 5,100 and 7.8 million years in the future", i.e., a remaining duration between t_past/39 and 39·t_past. Gott tested the formulation on the Berlin Wall and Broadway/off-Broadway plays — [Wikipedia: Doomsday argument](https://en.wikipedia.org/wiki/Doomsday_argument)
- Gamma-mixed exponentials are Lomax; Lomax mean λ/(α−1) — [Wikipedia: Lomax distribution](https://en.wikipedia.org/wiki/Lomax_distribution)
- Last-value adaptation (if the last duration τ < C, wait C; else act immediately) is 3-competitive against a strong adversary. Estimating the duration distribution from history converges to e/(e−1)-competitive behavior — [Karlin et al. 1990](https://courses.csail.mit.edu/6.895/fall03/handouts/papers/karlin.pdf)
- "Best past cutoff" rule and its efficient approximation (Krishnan–Long–Vitter) — [Krishnan, Long & Vitter](https://ittc.ku.edu/~jsv/Papers/KLV95.learningOfficial.pdf)
- Disk spin-down practice: "Usage patterns change over time, so a single fixed threshold may not be appropriate at all times" (abstract) — [Douglis, Krishnan & Bershad, Computing Systems 1995](https://static.usenix.org/publications/compsystems/1995/fall_douglis.pdf)
- AR(1) one-step forecast used before migration decisions: `û_{k+1} = μ + φ(u_k − μ)` — [Wood et al., NSDI 2007](https://www.usenix.org/legacy/event/nsdi07/tech/full_papers/wood/wood.pdf)

### Inferences
#### Estimator menu for N̂ [Own translation]
- **E1 – Fixed mean (memoryless):** N̂ = mean of past episode lengths, constant in s. With the draft rule this decides once at onset. Bayes-optimal if durations are exponential or IFR (Section 3).
- **E2 – Lindy/Gott:** `N̂ = p·s` (p = 1: "as long as it already has"; also Gott's median, since P(t_future > t_past) = ½ under a uniform position in the lifetime).
  - The draft rule fires when `p·s·Δ > m·C + margin`, i.e., at s = (m·C + margin)/(p·Δ). With p = 1 and margin = 0 this is exactly break-even ski rental, ratio 2.
  - Gott's 50% interval (s/3, 3s) follows from the same uniform assumption. Using its ends gives thresholds x = 3 or x = 1/3, ratio 1 + max(x, 1/x) = 4 either way.
  - "Doubling" estimators that reset N̂ to 2× its previous value whenever it is exceeded behave like E2 sampled at powers of two.
- **E3 – Bayesian Lomax:** `N̂ = (b₀ + ΣL_i + s)/(a + n − 1)` (Section 3). Use it in the draft rule, or better, use the hazard threshold s ≥ (a + n)·mC/Δ − b₀ − ΣL_i.
- **E4 – Empirical best cutoff (KLV):** `s* = argmin_τ Σ_i [ Δ·min(L_i, τ) + m·C·1{L_i > τ} ]` over recorded episodes. Candidates τ ∈ {0} ∪ {L_i}; O(#episodes²) naively, which is fine for hundreds of episodes.
- **E5 – Last-value (Karlin):** if L_prev < b, wait b; else migrate at onset.
- **E6 – Exogenous knowledge:** in NetSplit experiments the team controls slowdown injection (competing GPU job, `tc netem`-style link delay). If a scheduler or the injection script exposes the remaining duration, N̂ is near-perfect; then use PSK with small λ (e.g., 0.2–0.25) to keep a robustness backstop (5×).

#### Diagnostic to pick an estimator [Own translation]
- Compute the empirical mean residual life `m̂(s) = mean_{i: L_i > s}(L_i − s)` from recorded episodes.
  - Flat: exponential, use E1/onset decision.
  - Increasing: heavy-tailed, use E2/E3 with a waiting threshold.
  - Decreasing: IFR (fixed-length interference), use E1 with N̂ = E[L].
- Because the team designs the injection process, evaluate every rule on exponential, heavy-tailed (Lomax/Pareto), and near-deterministic episode lengths. Rule rankings should flip across these families (Section 3 derivation).
- Keep units consistent: if episode lengths are measured in seconds, convert to decode steps using the throughput at the current split before forming b = mC/Δ.

### Gaps
- Gott's original Nature (1993) paper was not retrieved; the numbers come from Wikipedia.
- I found no source on the empirical duration distribution of GPU-contention or network-delay episodes in shared clusters. NetSplit must measure it or treat it as an experimental parameter.

---

## 5. Computing the offline optimal (oracle) policy from recorded traces

### Takeaway
With known future costs, the optimal switching schedule over a discrete split set is a Viterbi/shortest-path dynamic program over (decision epoch × split): `V_t(k) = c_t(k) + min_j [V_{t−1}(j) + C(j,k)]`. It costs O(T·n²) time and runs in seconds in NumPy for 10⁵ requests × 29 splits. The same "work function" drives the online WFA.

Lin et al. characterize the continuous optimum as a backward "lazy" projection; Albers & Quedenfeld solve the discrete 1-D case in O(T log m); Parcae uses the same DP over predicted intervals, with migration overhead, for DNN training on spot instances. The hard part for NetSplit is not the DP but obtaining counterfactual per-split costs T_t(k) for every k at every time.

### Cited Findings
- DP and backtracking: `W_t[s] = min_{s′} W_{t−1}[s′] + Cost(r_t, s′) + d(s′, s)`, W_0[s] = 0; Cost[Opt] = min_s W_n[s]; the optimal schedule is recovered by backtracking from argmin_s W_n[s] — [ANU lecture 9](https://users.cecs.anu.edu.au/~sid.chau/teaching/algo/lect9.pdf)
- "There is an optimal dynamic program for computing the optimal solution to a request sequence": `w_{i+1}(s) = min_x { w_i(x) + d(x,s) + r_{i+1}(s) }` — [Borodin, CSC2421 notes](http://www.cs.toronto.edu/~bor/2421f19/lectures/W3.pdf)
- Continuous right-sizing: the offline optimum is computable by convex optimization and satisfies the backward projection recurrence onto [x^L_τ, x^U_τ]. The paper's practical benchmark is a "static" policy that "chooses a constant number of servers that minimizes the costs incurred based on full knowledge of the entire workload" — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)
- Discrete right-sizing: the offline optimum takes O(T log m) via binary search in a layered graph, versus O(T·m) for the direct graph approach — [Albers & Quedenfeld](https://arxiv.org/abs/1807.05112)
- Parcae (DNN training on preemptible instances) maximizes "liveput" over a sequence of I predicted intervals with a DP: F(i+1, D_{i+1}, P_{i+1}) is the maximal number of committed samples when using configuration (D, P), and the objective accounts for effective training time after migrations (T_eff) and migration overhead (T_mig).
  - A 12-interval look-ahead optimizes in < 0.3 s on one CPU.
  - Its "ideal case" baseline knows all future preemptions, and Parcae reached 89% of it on GPT-2 — [Duan et al., NSDI 2024 (arXiv HTML)](https://arxiv.org/html/2403.14097)
- Competitive bounds hold up to additive constants (BLS: "within an additive constant"; WFA: ALG ≤ (2N−1)(OPT + D)), which matters for short traces — [BLS 1992](https://www.cs.toronto.edu/~bor/Papers/optimal-online-algorithm-for-metrical-task-systems.pdf); [Wisconsin CS880](https://pages.cs.wisc.edu/~shuchi/courses/880-F19/scribe-notes/lecture21-draft.pdf)

### Inferences
#### Exact NetSplit oracle [Own translation]
```
# c[t, k]  = cost of serving interval t at split k (seconds) = n_t * T_t(k) (+ prefill)
# Cmig[j,k] = migration stall from j to k (0 on diagonal)
V[0, :] = Cmig[k_init, :] + c[0, :]          # or 0 for k_init, +inf elsewhere, if no move before t=0
for t in 1..T-1:
    M = V[t-1, :, None] + Cmig                # shape (n, n): come from j to k
    arg[t, :] = M.argmin(axis=0)
    V[t, :] = M.min(axis=0) + c[t, :]
k_T = V[T-1].argmin(); backtrack with arg[]  # OPT = V[T-1].min()
```
- O(T·n²) time and O(T·n) memory; for T = 10⁵ and n = 29 this is ~10⁸ cheap ops, seconds in NumPy.
- **Counterfactual costs:** the oracle needs T_t(k) for every k at every t, not just for the split actually run.
  - Option (a): profile every candidate split under every injected condition level (contention intensity, link delay) and look them up from the condition timeline in the trace.
  - Option (b): use the team's T(k) predictor (oracle quality is then limited by predictor error).
  - Recommended: record the condition timeline (start/end of each injected slowdown, intensity) and replay it, so every rule and the oracle see identical conditions.
- **Variants worth reporting:**
  - (i) OPT with migrations only between requests (the fair comparator).
  - (ii) OPT allowed to migrate mid-request (lower bound).
  - (iii) Static hindsight-best split (Lin et al.'s benchmark).
  - (iv) Free-switching bound `B = Σ_t min_k c_t(k)`, so OPT ≥ B.
  - (v) "Regime-clairvoyant online": knows current conditions exactly but not the future, which separates detection error from decision error.
  - (vi) Idle-gap-aware migrations: if migration can overlap idle time g_t before request t, use a time-varying cost d_t(j,k) = max(0, C(j,k) − g_t). The DP is unchanged.
- **Reporting:** raw totals are dominated by baseline decode time, so ALG/OPT ≈ 1 for every rule. Report regret ALG − OPT in seconds, and the excess-normalized ratio `(ALG − B)/(OPT − B)`, which is the scale on which ski-rental/MTS ratios are meaningful (ski rental's baseline cost is 0).

#### Consolidated rule menu for the comparison harness [Own synthesis; guarantees marked (src) are from Sections 1–2, (own) are my derivations]

| ID | Rule | NetSplit decision equation | Worst-case guarantee | Inputs | Effort [Own estimate] |
|---|---|---|---|---|---|
| G | Greedy (migration-oblivious) | `k_t = argmin_k T_t(k)` | none; ≈ 2C/(n_t·Δ) per flap (own) | T_t(k) | 0.5 day |
| D | Team draft | migrate iff `N̂·Δ > m·C + margin` | ALG ≤ OPT + Δ·η; not robust (src: PSK Alg 1) | N̂, Δ, C | 0.5 day + estimator |
| BE | Break-even | migrate when `Σ_{since onset} Δ_u ≥ m·C` | 2 − 1/b per one-way episode (src) | Δ, C, onset detector | 1 day |
| RBE | Randomized break-even | draw s* ~ `e^{s/b}/(b(e−1))` on [0,b] at onset | e/(e−1) per episode, oblivious (src) | same | +0.5 day |
| PSK-D | λ-rule | if `N̂ ≥ b`: migrate at s = ⌈λb⌉, else at ⌈b/λ⌉ | min{(1+λ)/λ, (1+λ)+η/((1−λ)OPT)} (src) | N̂ at onset | 1 day |
| PSK-R | randomized λ-rule | sample j per PSK Alg 3 | min{1/(1−e^{−(λ−1/b)}), λ/(1−e^{−λ})(1+η/OPT)} (src) | N̂ at onset | 1 day |
| LV | Last-value | wait b if previous L < b, else migrate at onset | 3 vs strong adversary (src, spin-block analog) | previous episode | 0.5 day |
| WFA2 | Two-split hysteresis | `D ← clip(D + n_t(T_t(k)−T_t(k′)), −C, C)`; move at ±C | 3, optimal deterministic (src bound, own reduction) | T_t for both splits | 1 day |
| WFA | n-split work function | `w_t(k) = min_j[w_{t−1}(j) + c_t(j) + C(j,k)]`; WFA move | 2n−1 (+D) (src) | T_t(k) ∀k | 1–2 days |
| LCP | Lazy projection | `k_t = clamp(k_{t−1}, argmin W^L_t, argmin W^U_t)` | 3 if T convex in k, C ∝ \|Δk\| (src) | T_t(k) ∀k | 2 days |
| RHC | MPC | DP over forecast window w from k_{t−1}; apply first move | 1+β/((w+1)e₀) homogeneous only; can oscillate (src) | w-step forecast | 2–3 days |
| AFHC/CHC | Committed horizon | FHC with commitment v; random phase for discrete K | 1+O(1/w) continuous, perfect predictions (src) | w-step forecast | +1 day |
| BH | Bayes hazard threshold | migrate when `ĥ(s) ≤ Δ/(m·C)`; Lomax: s ≥ (a+n)mC/Δ − b₀ − ΣL_i | Bayes-optimal if model right; none worst-case (own) | episode history | 1–2 days |
| KLV | Empirical best cutoff | `s* = argmin_τ Σ_i [Δ·min(L_i,τ) + mC·1{L_i>τ}]` | converges to best fixed cutoff, i.i.d. (src) | episode history | 1 day |
| FtP | Follow predicted split | `k_t = argmin_k [c_t(k) + 2·C(k, p_t)]` (+ WFA combiner) | 9·min{2n−1, 1+4η/OPT} with combiner (src) | predicted split p_t | 1 day / 3+ days |
| OPT | Offline DP | `V_t(k) = c_t(k) + min_j[V_{t−1}(j) + C(j,k)]` | exact | full trace, T ∀k | 1 day + cost tables |

- Suggested trace families [Own translation]:
  - (1) One long slowdown (rewards early migration).
  - (2) Rapid flaps shorter than b (punishes Greedy and per-episode counters that reset).
  - (3) Exponential episode lengths (draft rule should be near-OPT with a good mean).
  - (4) Heavy-tailed (Lomax/Pareto) lengths (break-even, Lindy, and Bayes-hazard rules should win).
  - (5) Fixed-length episodes (onset decision wins).
  - Sweep C/Δ over at least one order of magnitude.

### Gaps
- If a migration stall delays queued requests, per-request additive costs undercount the true latency impact. I found no source on DP oracles that model queueing coupling. A first-order fix is to weight the stall by the number of requests waiting (my suggestion, unvalidated).

---

## 6. Examples of these rules in computer systems

### Takeaway
The same rent-or-buy, MTS, and hysteresis logic appears throughout systems. Examples include data-center right-sizing (LCP, 3-competitive and near-optimal on traces; AutoScale's 120 s idle timer; "wait ≈ 10 × setup time"); VM migration (Sandpiper's k-of-n sustained-hotspot filter); autoscaling (300 s cooldowns and stabilization windows, explicitly framed as hysteresis); edge service migration (MDP with an optimal threshold band); disk spin-down, snoopy caching, spin-vs-block, and TCP acks (classic ski rental); and online graph repartitioning (migration cost α vs. communication cost, O(k log k)-competitive). The closest LLM precedents, SpotServe and Parcae, reconfigure parallelism on availability events or with a predictive DP that charges migration overhead, but neither uses ski-rental or MTS amortization rules.

### Cited Findings
#### Data-center right-sizing and power management
- LCP evaluation on Hotmail and MSR traces: nearly optimal cost. With peak-to-mean ratio > 3, toggling cost under a few hours of server cost, and < 40% background load, right-sizing savings are conservatively > 15% — [Lin et al. 2011](https://www.microsoft.com/en-us/research/wp-content/uploads/2011/04/capacity_provision.pdf)
- AutoScale: an idle server sets a timer of t_wait (120 s in experiments) before turning off, and returns to busy with zero setup cost if a request arrives. Results were "largely insensitive to t_wait in the range 60s to 260s". Single-server timers had been proposed before; AutoScale adds packing-based routing so that unneeded servers time out — [Gandhi, Harchol-Balter, Raghunathan & Kozuch, ACM TOCS 2012](https://www.cs.cmu.edu/~harchol/Papers/tocs12.pdf)
- DelayedOff: heuristic optimal timer `t*_wait = 10·t_setup`, justified by energy balance (`140·t_wait = 200·t_setup`); at ~70% utilization the best ratio rose to ~100 — [Gandhi & Harchol-Balter, Allerton 2011](https://www.cs.cmu.edu/~harchol/Papers/Allerton11.pdf)
- With t_setup = 250 s, the best t_wait cut response time by up to 83% (80 s → 13.5 s) and power by up to 40% (3000 W → 1800 W) versus t_wait = 0 — [Gandhi et al., Open Cirrus 2011](https://www.cs.cmu.edu/~harchol/Papers/OpenCirrus11.pdf)
- Disk spin-down as rent-to-buy (spinning = rent; spin-down + spin-up energy = buy). Adaptive learned thresholds beat the nonadaptive 2-competitive rule on HP traces — [Krishnan, Long & Vitter](https://ittc.ku.edu/~jsv/Papers/KLV95.learningOfficial.pdf)

#### VM migration and autoscaling
- Sandpiper's hotspot rule (k of n plus prediction; 3 of 5; 75% threshold), the >50% throughput drop during migration, and the guidance to set thresholds to absorb migration overhead — [Wood et al., NSDI 2007](https://www.usenix.org/legacy/event/nsdi07/tech/full_papers/wood/wood.pdf)
- Kubernetes HPA's 10% tolerance and 300 s downscale stabilization (hysteresis framing) — [Kubernetes docs](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)
- AWS's 300 s default cooldown — [AWS docs](https://docs.aws.amazon.com/autoscaling/ec2/userguide/ec2-auto-scaling-scaling-cooldowns.html)

#### Service/replica placement and caching
- Mobile edge service migration as an MDP with migration vs. transmission costs; an optimal threshold policy (k1, k2) for 1-D mobility; evaluated with San Francisco taxi traces in the Networking 2015 version — [Wang et al. 2015](https://shiqiang.wang/papers/WS_Networking2015.pdf); [arXiv:1503.05141](https://arxiv.org/abs/1503.05141)
- Two-cache, one-block snoopy caching "is just the ski rental problem" (update cost per write vs. invalidation penalty p). TCP acknowledgment batching reduces to ski rental on "basis inputs" (Karlin, Kenyon & Randall) — [Wikipedia: Ski rental problem](https://en.wikipedia.org/wiki/Ski_rental_problem)
- Spin-vs-block on locks — [Karlin et al. 1990](https://courses.csail.mit.edu/6.895/fall03/handouts/papers/karlin.pdf)

#### Network/distributed repartitioning
- Online Balanced RePartitioning: n nodes in ℓ clusters of size k. A communication request between nodes in different clusters costs 1; migrating a node costs α (a swap costs 2α without augmentation).
  - Any deterministic algorithm is at least k-competitive, even with significant augmentation.
  - Crep is O(k log k)-competitive with constant augmentation, and a constant-competitive algorithm exists for k = 2 (online matching variant) — [Avin, Bienkowski, Loukas, Pacut & Schmid, SIAM J. Discrete Math 2020](https://schmiste.github.io/sidma19.pdf)
- The authors explicitly frame the problem as a "rent" or "buy" trade-off between communication and migration — [Avin et al., DISC 2016](https://schmiste.github.io/disc16repartition.pdf)
- pCrep achieves the same O(k log k) ratio in polynomial time by monitoring the connectivity of communication requests — [Pacut et al., APOCS 2021](https://schmiste.github.io/apocs21repartition.pdf)

#### LLM / DNN parallelism reconfiguration
- SpotServe (ASPLOS 2024):
  - Parallel configuration C = (D, P, M, B), i.e., data/pipeline/tensor parallel degrees and max batch size.
  - Proactive reconfiguration on preemption/acquisition notifications. The optimizer minimizes end-to-end latency l_req(C) subject to throughput φ(C) ≥ arrival rate α_t, with α_t estimated over a short past window (~30 s).
  - It reuses parameters and KV cache via device mapping to cut migration cost, since loading a 120B-parameter GPT model from storage takes >2 minutes on AWS — [Miao et al., arXiv:2311.15566](https://arxiv.org/abs/2311.15566)
- Parcae (NSDI 2024):
  - Proactive "liveput" optimization with an availability predictor and DP over future intervals, including migration overhead. Pipeline migration (repartitioning into a different number of stages) "involves significant migration overheads".
  - Results: 2.4× over Bamboo/Varuna for GPT-2 on 32 spot V100s, up to 9.9×/10.8×, and 89% of the clairvoyant ideal — [Duan et al., arXiv:2403.14097](https://arxiv.org/html/2403.14097)

### Inferences
#### Lessons for NetSplit [Own translation]
- **Production rules are break-even rules with safety multipliers.** DelayedOff's "10 × setup time" and AutoScale's 120 s timer are ski-rental timers scaled up by a factor. NetSplit's `margin` (or PSK's λ > 1-style lateness) plays that role; tune it on traces rather than fixing it at 0.
- **Asymmetric hysteresis is standard.** HPA scales up immediately but scales down after a 300 s window. For NetSplit, decide which error is costlier (staying slow vs. thrashing during a short blip), and give the two migration directions different thresholds or windows. The two-split WFA counter is the principled symmetric version.
- **Sustained-violation filters are cheap and effective.** Gate any counter on a Sandpiper-style k-of-n (or CUSUM) detector so measurement noise in per-step times does not start migrations.
- **Graph repartitioning shows multi-split worst cases degrade with size** (lower bound k). Keep NetSplit's candidate set small.
- **SpotServe/Parcae show LLM reconfiguration costs are large** (minutes for cold loads). Reusing resident weights (only moving the |k − k′| boundary layers) is the key engineering lever for shrinking C, and a smaller C shrinks every threshold above linearly.
- **Parcae is the systems analogue of RHC/MPC** with a predicted horizon. For NetSplit an MPC baseline needs a forecast of the condition timeline (e.g., from E3 in Section 4).

### Gaps
- I found no published system that repartitions LLM layers between two GPUs using ski-rental or MTS decision rules. The closest precedents (SpotServe, Parcae) are event-triggered or predictive-DP reconfigurators, not amortization rules with competitive guarantees.
- Black & Sleator page migration and other replica-placement competitive results (e.g., 3-competitive page migration) were not retrieved this session, so they are not cited.
