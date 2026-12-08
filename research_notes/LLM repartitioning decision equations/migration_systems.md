# Repartitioning and migration decision rules in DNN/LLM inference systems (2018–2026): triggers, migration-cost models, and anti-flapping

Method and legend: every paper below was read in full text (arXiv or author PDF). For Llumnix, Petals, and the Kafetzis et al. simulator, the GitHub code was cloned and grepped (Dec 2026 snapshot), so code defaults are quoted from source files. "Cited Findings" means verified against the cited paper section, equation, or code file. "Inferences" means my own reasoning or arithmetic for NetSplit. Venue labels were verified in the PDF text only for SPINN (MobiCom 2020), Edgent (IEEE TWC), and FlexPipe (EuroSys '26). The other venue labels (Llumnix/ServerlessLLM/DistServe OSDI'24, SpotServe ASPLOS'24, LoongServe SOSP'24, Splitwise ISCA'24, AlpaServe OSDI'23, Petals NeurIPS'23, DéjàVu ICML'24, DynamoLLM HPCA'25, Mooncake FAST'25) come from background knowledge; all analysis used the linked arXiv versions. The team's draft rule referenced throughout is: move from split k to k' only if `N·(T(k) − T(k')) > m·C + margin`, where m = 2 if a return move is expected.

## Q1. Kafetzis, Khalili & Koutsopoulos (arXiv:2505.02533, v1, 5 May 2025): decision rule, update period, objective, migration-cost terms

### Takeaway
At every interval of λ tokens (λ = 1, i.e. every token, in all reported experiments), a centralized controller myopically picks the head-level placement that minimizes *that interval's* inference delay plus migration delay. Migrating a block costs `m_i(τ−1)/R_{j,k}(τ)`, i.e. the block's bytes (including that head's KV cache) divided by link bandwidth. There is no amortization horizon, no return-move term, and no margin. The only anti-flapping device is a cap of at most one migration per attention head per interval. The published heuristic, and the public simulator code, choose devices by a resource-ratio score that contains no migration term. Results are simulation-only, with no measured migration overheads.

### Cited Findings
- **Setting.** A single-layer decoder-only Transformer. The block set is B = H ∪ {ffn} ∪ {proj}, and each attention head is co-located with its K/V cache. At each interval τ a controller node collects available memory M_j(τ), max compute W_j, available compute C_j(τ) ≤ W_j (reduced by background processes), and link bandwidths R_{j,k}(τ) in bytes/s. These are assumed constant within an interval, "or … represent the average predictions for the interval" (§III-B). — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Update period.** "The inference steps are divided into intervals of size λ ≥ 1 … the number of tokens generated per interval" (§III-B). §IV says λ is "chosen so each interval is on the order of a few seconds, thus allowing enough time for migrations to occur". Yet the evaluation uses λ = 1, re-deciding at every token, which the authors call "a worst-case scenario in terms of migration overhead" (§V). — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Migration cost, Eq. (2).** `D_mig^i(j→k, τ) = m_i(τ−1) / R_{j,k}(τ)`, where m_i(τ−1) is block i's memory footprint at the previous interval, including its K/V cache if i is a head. **Eq. (7):** `D_mig^total(τ) = Σ_{i∈B} D_mig^i(d(τ−1,i) → d(τ,i), τ)`, "assuming migrations happen sequentially or that no two or more blocks migrate over the same link simultaneously" (§III-D, §III-G). — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Anti back-and-forth rule.** "We generally allow at most one migration per attention head per-interval to avoid back-and-forth overhead" (§III-D-2a). — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Objective (§III-G-a).** At each τ, choose A(τ) to minimize `D_T(τ) + D_mig^total(τ)` subject to the memory constraint Eq. (1), `Σ_i m_i(τ)·x_ij(τ) ≤ M_j(τ)`. At τ = 1 the objective is D_T(1) only. — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
  - D_T(τ), Eq. (6), = max over heads of (input transfer + head compute + head→proj transfer) + proj→ffn transfer.
  - Compute delay, Eq. (5): `D_ij = b_i(τ)/C_j(τ)`.
  - Communication delays, Eqs. (3)–(4): `W/R_{j,k}(τ)`.
  - Transmissions sharing a link are assumed serialized.
- **Myopic by design.** The controller "performs the migration that gives the best cost (migration plus inference) as perceived at the next interval". A full-foresight schedule X(1..T) is described but not pursued. Future work is to add "limited foresight … predict resource availability ahead of time" (§III-G, §VI). — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Heuristic, Algorithm 1 (§IV).**
  - Score: `S(i,j,τ) = max{ m_i(τ)/M_j(τ), b_i(τ)/C_j(τ), CommFactor(i,j,τ) }`. A device is "individually feasible" if S ≤ 1.
  - Blocks are sorted by descending memory or compute demand. Each block goes to `j* = argmin_j S`; "If j* ≠ j_old, we incur a migration cost D_mig^i(j_old → j*, τ)", and a migration counter is incremented.
  - Overload handling: ResolveResourceOverload migrates other blocks; BacktrackForResourceViolations removes a minimal set of blocks.
  - Stopping rules: a time limit T_max and an iteration bound U = |B|×|V|; exceeding either returns INFEASIBLE.
  - Worst-case complexity is O(|B|²|V|).
  - Source: [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Code check (public simulator, cloned Dec 2026).** — [Kafetzis simulator code](https://github.com/Dimitrios-Kafetzis/DistributedTransformerInferenceSimulator)
  - `ResourceAwareDistributor._find_best_device` (`src/algorithms/resource_aware.py`) picks the lowest ratio score, or estimated latency if `use_partial_latency_check` is set.
  - The helper `estimate_migration_cost` (`src/algorithms/utils.py`; block bytes + cache over `network.calculate_transfer_time`) has no call sites in the repo.
  - The resource-aware result is returned with `migrations=[]`, and `estimated_latency` comes from `_compute_latency_and_comm`.
  - `MetricsCollector.record_migration` is called only in tests.
  - `migration_threshold = 0.9` is used only as the 90% memory/compute utilization threshold of the "Dynamic" baseline (`DynamicMigrationDistributor`, whose docstring calls itself a placeholder).
- **Resource formulas, Table I** (one token per interval; d = D/h; b = bytes per parameter):
  - Attention head: memory `3·L_τ·d·b + 3·D·d·b`; compute `3·L_τ·D·d + L_τ²·d`.
  - K/V cache: `m_i^cache(τ) = τ·D·b`.
  - proj: memory `L_τ·D·b`; compute `L_τ·D²`.
  - FFN: memory `4·L_τ·D·b`; compute `8·L_τ·D²`.
  - Source: [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **Evaluation (custom discrete-event Python simulator).** — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
  - Small scale (3–5 devices, N = 4 tokens): within 15–20% of an exhaustive optimum. Greedy and Round-Robin lag by 40–60%.
  - Medium scale: 25 devices with 2–8 GB memory and 5–50 GFLOPS (log-normal), links 1–10 Gbps, h = 32, D = 2048, L0 = 64, N up to 1000, with injected background load.
  - Latency at the last token: EdgeShard >1000 s, Galaxy ~400–600 s, theirs <200 s ("up to 9–10×").
  - Memory: EdgeShard and Galaxy exceed 7 GB by n = 100, versus ~6 GB for theirs.
- **Baselines include no-migration options.** "Static" makes one initial assignment and never migrates. "Dynamic" re-checks every step but treats a whole layer as one block (§V-A). The paper does not report migration counts or migration-time totals separately. — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)

### Inferences
- **Mapping to the draft rule.** The exact objective is equivalent to the team's rule with N = λ (one token in their experiments), m = 1, and margin = 0. A block moves only if the next interval's delay drops by more than its full transfer time. That is very conservative about cost, since nothing is amortized over future intervals, but it gives no protection against oscillation beyond the per-head cap. In practice, migrations in their setting are driven mainly by feasibility (growing KV caches overflowing M_j, background load on C_j), not by marginal-gain tests.
- **Cost model limits.** C is pure bytes/bandwidth. It has no fixed setup term, no stall or synchronization time, no allocation overhead, and no contention between migration traffic and inference traffic.
- **Fit to NetSplit.** Medium.
  - Eq. (2) transfers directly to NetSplit's C as `Δlayers × 187.2 MB / effective inter-GPU bandwidth` (see Q4), including emulated bandwidth limits.
  - Granularity (attention heads spread across many edge devices) and timing (in-flight, every token) differ from a contiguous 2-GPU layer split moved between requests.
  - For the in-flight stretch goal, their m_i(τ−1) including the KV cache is the right cost form. For Qwen2.5-1.5B, KV is small relative to weights (Q4).
- **Positioning.** This is the closest published "LLM partition plus migration-cost" formulation for NetSplit to cite. The team's rule is strictly richer: it has an amortization horizon N, a return factor m, and a margin. The public code does not actually use the migration term in its device choice, so it is effectively closer to a cost-oblivious feasibility-driven policy.

### Gaps
- No hardware measurement of migration time, number of migrations, or sensitivity to λ is reported.
- CommFactor(i,j,τ) is not given in closed form.
- arXiv v1 preprint; I did not find a peer-reviewed venue or a later version that adds the migration term to the scoring function.

## Q2. Adaptive DNN partitioning under dynamic bandwidth for edge inference (Edgent, DADS, JointDNN, SPINN, others; 2018–2026): triggers, switching cost, hysteresis

### Takeaway
The classic edge split-inference systems re-solve the split whenever their bandwidth or load estimate changes, and treat switching as free because the full model is resident on both sides. These are Edgent (2018/2020), DADS (2019), JointDNN (2018), and SPINN (2020). Their anti-flapping lives entirely in the trigger:
- Edgent uses Bayesian online change-point detection.
- SPINN re-runs only when profiled inputs change by more than 5% over a 3-sample moving average, and offers an exponential back-off option.

Explicit switching or migration cost appears only in a minority:
- IONN (2018) puts layer *upload time* on graph edges and pre-copies layers incrementally.
- A 2025 IEEE TMC bandit paper adds a constant switching cost τ·1{switch} and limits switches to O(T^{1/3}) by blocking.
- Jellyfish (2024) measures model-swap costs of "hundreds of milliseconds" for 130–216 MB models.

### Cited Findings
- **Edgent** (Li, Zeng, Zhou, Chen; IEEE TWC; arXiv Oct 2019).
  - In a dynamic network, Edgent builds an offline "configuration map" from historical bandwidth traces. The map records the optimal (exit point, partition point) per bandwidth state, scored by a reward function (Algorithm 2). A bandwidth state is the mean client throughput.
  - At runtime (Algorithm 3), the optimizer calls a change-point function D(B_1..t) to detect a "distributional state change of the underlying bandwidth dynamics". "When the sampling distribution of the bandwidth measurement has changed significantly", it records a change point and a state transition, then looks up `find(state)`.
  - Ref [44] for change-point detection is Adams & MacKay, *Bayesian Online Changepoint Detection* (2007).
  - Source: [Edgent](https://arxiv.org/abs/1910.05316)
- **Edgent has no switching-cost term.** I found none in Edgent's text: decisions are table lookups, with no cost or hysteresis parameter. — [Edgent](https://arxiv.org/abs/1910.05316)
- **DADS** (Hu, Bao, Wang, Liu; INFOCOM 2019), Algorithm 3 (§III-D), runs `while true`:
  - If the video task is active, measure bandwidth (`B ← monitor-net()`, implemented with iperf).
  - Run DSL, a min e–c cut minimizing Te + Tt + Tc.
  - If `max{Te, Tt, Tc} > 1/Q` (Q = frame sampling rate), the system is in heavy mode and runs DSH, which minimizes the max stage time with a 3-approximation.
  - If still `Tmax > 1/Q`, call `inform-decrease()` to ask the sender to lower the sampling rate.
  - The prototype "store[s] a full DNN model on the edge device" (§IV), so repartitioning moves no weights. No switching cost or hysteresis is described.
  - Reported gains: latency up to 6.45× and 8.08× versus edge-only and cloud-only; throughput up to 8.31× and 14.01×.
  - Source: [DADS](https://wangdan.people.ust.hk/Publication/INFOCOM19-Edge.pdf)
- **JointDNN** (Eshratifar, Abrishami, Pedram; arXiv 2018). Layer placement between mobile and cloud is a shortest-path/ILP problem over latency or energy. Its "switching" terms are the cost of moving activations when execution changes location *within* a forward pass, plus the transfer of updated weights in online training. I found no repartition trigger, decision cost, or hysteresis in the text. — [JointDNN](https://arxiv.org/abs/1801.08618)
- **SPINN** (Laskaridis et al.; MobiCom 2020).
  - **Profiler.** Transfer time is `L + D_s/B` for split s. Two moving averages are kept: a real-time estimate (L_rt, B_rt), used only if transfers happened "within the last minutes", and a historical per-network-type estimate (L_hist, B_hist) (§3.4).
  - **Scheduler gating.** "SPINN only re-evaluates the candidate configurations when the outputs of the profiler change by more than a predefined threshold. For highly transient workloads, we can switch from a moving average to an exponential back-off threshold model for mitigating too many scheduler calls" (§3.5).
  - Source: [SPINN](https://arxiv.org/abs/2008.06402)
- **SPINN parameter values** (§4.3.2, Belgian 4G/LTE traces). "Employing an averaging historical window of three values and a difference threshold of 5%, the scheduler is invoked 1/3 of the total bandwidth changes across traces." Small bandwidth changes "do not cause significant alterations to the split and early-exit strategies". Below 5 Mbps it falls back to device-only. The scheduler runs in at most 14 ms (11 ms geometric mean) on a Jetson CPU (§4.3.1). — [SPINN](https://arxiv.org/abs/2008.06402)
- **IONN** (Jeong et al.; SoCC 2018) prices weight movement explicitly.
  - Edges of the "NN execution graph" include "the time to upload the DNN layers executed at the server". The shortest path gives the first partition to upload.
  - IONN then repeatedly scales layer-upload-time weights by K < 1 toward 0 and re-solves, producing an ordered uploading plan in which query performance increases monotonically.
  - Uploads run in a background thread while queries execute collaboratively on the partially uploaded model.
  - Source: [IONN](https://cse.buffalo.edu/faculty/tkosar/cse710_spring19/jeong-socc18.pdf)
- **Path + partition bandit** (IEEE TMC 2025; arXiv 2410.01857).
  - Switching cost: `Q(g^t, g^{t−1}) = τ·1{g^t ≠ g^{t−1}}`, attributed to "reloading and setting up the DNN on the nodes of the new path".
  - Objective (Eq. 3): `max Σ_t [r^t(g^t, f^t) − Q(g^t, g^{t−1})]`.
  - B-EXPUCB keeps the same path within blocks of length B = T^{2/3}. The number of switches is `S_T = ⌈T/B⌉ = O(T^{1/3})`, and reward regret is O(T^{3/4}·√log T).
  - Source: [Path+partition bandit, TMC 2025](https://arxiv.org/abs/2410.01857)
- **Jellyfish** (Real-Time Systems 2024). "The DNN switching cost in terms of time can be quite high (hundreds of milliseconds)" when swapping 16 static DNN variants (132.66–215.94 MB of parameters) between CPU and GPU on an RTX 2080 Ti over PCIe 3.0 x16 (~16 GB/s theoretical). A weight-shared "dynamic DNN" switches in 0.17 ms. Mitigations are prefetching neighboring variants, or embedding all variants in one dynamic DNN. — [Jellyfish](https://link.springer.com/article/10.1007/s11241-024-09418-4)

### Inferences
- **Dominant edge pattern: replicate weights, make switching free.** Every Neurosurgeon-lineage system here assumes the model is resident on both sides, so repartitioning is a routing decision with C ≈ 0, and the only control problem is filtering noisy triggers. For NetSplit, replicating all 28 FP32 layers on both GPUs (≈5.24 GB per GPU, computed in Q4) would make between-request split moves weight-copy-free. That is worth evaluating as an alternative design or extra baseline, if GPU memory allows.
- **These triggers are proxies for N.** SPINN's 5%/3-sample gate and Edgent's change-point gate act only on *persistent* changes. BOCPD's run-length posterior could be used directly to estimate the team's N, the expected number of decode steps before conditions change. This is my suggestion; no surveyed system does it.
- **Raw transfer time understates C.** Jellyfish's "hundreds of ms" for ~130–216 MB swaps is much larger than raw PCIe 3.0 transfer time. At 16 GB/s, 216 MB is ~13.5 ms. This suggests allocation and framework overheads dominate. NetSplit should measure C end-to-end (allocate, copy, rebind modules, synchronize) rather than use bytes/bandwidth alone.
- **Fit and difference versus the draft rule:**
  - **Edgent, DADS, JointDNN, SPINN:** these are effectively the team's "migration-cost-oblivious dynamic policy" baseline. Edgent and SPINN add trigger filtering, a useful extra ablation. None has a C, m, or margin term.
  - **IONN:** includes C as an additive graph weight and hides it with background incremental pre-copy. The NetSplit analog is copying the new layers to the destination GPU in the background before flipping the split. The remaining cost is then PCIe or copy-engine contention, not a stall.
  - **TMC 2025 bandit:** a constant C (τ) per switch, controlled by fixed blocking (a forced dwell time) rather than a gain test.

### Gaps
- Neurosurgeon (ASPLOS 2017) predates the window and was not analyzed.
- PerDNN (ICDCS 2020) reportedly pre-migrates server-side layers to the predicted next edge server, but I saw only an aggregator snippet and did not verify the paper.
- I found no edge-partitioning paper using a two-threshold hysteresis band on bandwidth.
- Edgent's change-point hyperparameters (hazard rate, detection threshold) are not given in the text I read.
- JointDNN's final venue and year were not verified here.

## Q3. LLM serving systems with migration or reconfiguration (Llumnix, SpotServe, ServerlessLLM, DejaVu, LoongServe, AlpaServe, and others, 2023–2026): cost models and decision criteria

### Takeaway
Production-style LLM servers mostly avoid an explicit "gain > cost" inequality, in three ways:
- **Make migration nearly free.** Llumnix's multi-stage KV pre-copy has ~20–30 ms downtime. Splitwise and DistServe use layer-wise or NVLink KV transfer.
- **Decide on performance alone, then minimize bytes moved.** SpotServe and DynamoLLM pick the new configuration, then use bipartite max-weight matching to keep weights and KV in place.
- **Separate time scales.** AlpaServe re-places every ~24 h, DistServe replans on a "significant pattern shift", and DynamoLLM uses 30 min / 5 min / 5 s epochs.

The systems that do write a cost-benefit test are:
- **LoongServe:** Gain vs. Cost, with Cost = KV volume / (avg_bandwidth · input_len).
- **SpotServe JIT:** migrate context only if `T_mig < l_exe(S_t|C_t)`; otherwise reroute.
- **ServerlessLLM:** pick the server with the minimum estimated startup time, from load time `q + n/b` and migration resume time `a·(t_in+t_out) + b`.
- **DejaVu:** disaggregation pays off only if the streaming overhead factor m < 2.
- **Mooncake:** a TTFT estimate that includes transfer time, plus a ratio threshold.

None uses a return-trip multiplier like the team's m = 2.

### Cited Findings
- **Llumnix (OSDI 2024): live KV migration mechanism (§4.2).**
  - It exploits the append-only KV cache. In stage 0 the source copies KV blocks of completed iterations while decoding continues. Later stages copy the blocks generated meanwhile. In the final stage the request is drained from the batch and the last iteration's KV is copied.
  - "The downtime for the request is only the period of copying the KV cache generated by one iteration."
  - A handshake (pre-allocate → ACK/ABORT) runs before each stage. Migration aborts if the destination lacks memory or the request completes or is preempted.
  - Source: [Llumnix](https://arxiv.org/abs/2406.03243)
- **Llumnix decision policy (§4.4.3, Algorithm 1).**
  - Freeness `F = (M − ΣV)/B`: total memory M, virtual usages V, batch size B. It means "how many iterations the batch can still run for".
  - Dispatch goes to the instance with maximum F.
  - "Llumnix triggers the migration policy periodically. In each round, Llumnix selects the candidate sets of source and destination instances by choosing those with freeness values smaller or greater than given thresholds, respectively." Instances are paired lowest-with-highest repeatedly.
  - The source migrates continuously while it stays in the source state, preferring lower-priority, shorter-sequence requests. "In the next round, if an instance during migration is no longer beyond the thresholds, Llumnix will unset the migration state."
  - Virtual usage rules: a queued head-of-line request counts at its full demand; a terminating instance gets a fake request of usage ∞; high-priority requests reserve headroom.
  - There is no migration-cost term in the decision; the paper's rationale is near-zero downtime.
  - Source: [Llumnix](https://arxiv.org/abs/2406.03243)
- **Llumnix auto-scaling.** It keeps average freeness in [x, y], adding or terminating instances when freeness is "smaller than x or greater than y for a period". The default is [10, 60] decode steps (§6.4). A sweep of [t, t+50] shows similar P99 prefill latency (~5 s) at 36% lower cost than INFaaS++. — [Llumnix](https://arxiv.org/abs/2406.03243)
- **Llumnix code defaults** (`llumnix/config/default.py`, main branch, cloned Dec 2026). — [Llumnix default.py](https://github.com/AlibabaPAI/llumnix/blob/main/llumnix/config/default.py)
  - `POLLING_INTERVAL = 0.05` (s; "to update instance info and pair migration")
  - `PAIR_MIGRATION_FREQUENCY = 1`
  - `PAIR_MIGRATION_POLICY = 'defrag'`
  - `MIGRATE_OUT_THRESHOLD = -3.0`
  - `SCALING_INTERVAL = 10`
  - `SCALE_UP_THRESHOLD = -10`, `SCALE_DOWN_THRESHOLD = -60`
  - `MIGRATION_MAX_STAGES = 3` ("Drop migration if the number of stages > migration_max_stages")
  - `MIGRATION_LAST_STAGE_MAX_BLOCKS = 16`
  - `MAX_MIGRATION_CONCURRENCY = 1`
  - `MIGRATION_BACKEND = "gloo"`
  - `ENABLE_ROUTINE_MIGRATION = False` (opt-in)
- **Llumnix threshold logic in code.**
  - `LoadFilter` marks an instance as a source if `num_killed_requests > 0 or load > migrate_out_threshold`, and as a destination if `num_killed_requests == 0 and load < threshold`. — [migration_filter.py](https://github.com/AlibabaPAI/llumnix/blob/main/llumnix/global_scheduler/migration_filter.py)
  - The non-default `Balanced` policy adds "constrains to reduce unnecessary migrations". It skips a pair if the destination's load after migration would exceed the threshold, and migrates only if `0 < load_diff_after < load_diff_before`. The default `Defrag` policy pairs sorted sources and destinations without this check. — [migration_policy.py](https://github.com/AlibabaPAI/llumnix/blob/main/llumnix/global_scheduler/migration_policy.py)
- **SpotServe (ASPLOS 2024): configuration optimizer (Algorithm 1).**
  - If some configuration C has φ(C) ≥ α_t and enough instances exist, `C_{t+1} = argmin_{C: φ(C) ≥ α_t} l_req(C)`, breaking ties toward fewer instances. Otherwise `C_{t+1} = argmax_{C|N_t} φ(C)`.
  - The arrival rate α_t is estimated from "a short past duration (e.g., 30s)".
  - It keeps "few addition instances (e.g., two …) as a candidate pool for smoother instance substitution" "to alleviate the impacts of frequent disturbance".
  - The optimizer takes <1 s because latency estimates are profiled offline.
  - Source: [SpotServe](https://arxiv.org/abs/2311.15566)
- **SpotServe device mapper and migration planner.**
  - Device mapper: a bipartite graph of GPUs × logical positions (d, p, m). Edge weight is the size of reusable parameters plus KV cache. Kuhn–Munkres maximum-weight matching "minimizes total data transmission", with a two-step intra-node/inter-node matching for NVLink.
  - Migration planner (Algorithm 2): progressive migration sends the KV cache first, then layer weights in order. A pipeline stage starts serving once its context arrives, so "ideally … overheads could be reduced into the cost of a single stage's context transferring".
  - A memory-optimized ordering bounds the peak buffer at U_max.
  - Source: [SpotServe](https://arxiv.org/abs/2311.15566)
- **SpotServe just-in-time arrangement (§4).**
  - Preemption: `S_t = argmax_{0≤S≤S_out} { l_exe(S|C_t) < T⁻ − T_mig }`.
  - Acquisition: `S_t = argmin_{0≤S≤S_out} { l_exe(S|C_t) ≥ T⁺ }`.
  - Both "should also guarantee that the arrangement will not increase the request's latency (i.e., T_mig < l_exe(S_t|C_t))". "If the left time is only able to generate few tokens, simply rerouting might be better as it doesn't add context migration overheads."
  - Underestimated migration cost (e.g., network vibration) falls back to dropping cache context and migrating only model context.
  - Ablation: the interruption arranger cuts tail latency by 29% on one trace; all optimizations together give 1.61× and 3.41× tail-latency reductions on two traces; the memory-efficient planner lowers GPT-20B's minimum GPU count from 16 to 12.
  - Source: [SpotServe](https://arxiv.org/abs/2311.15566)
- **ServerlessLLM (OSDI 2024): estimators (§6.1–6.2).**
  - **Load time** = `q + n/b`. Here q is the queueing time accumulated from previous estimates, n is the model or partition bytes, and b is the bandwidth of the slowest tier ("because of ServerlessLLM's pipeline loading design"). It is continuously refined from monitored load latencies.
  - **Migration time** is the model resuming time, `a·(t_in + t_out) + b`. Here a and b depend on the model and batch, and `t_out = d/t` (inference duration ÷ average per-token time). Token transfer (milliseconds) is ignored relative to resume (seconds).
  - Source: [ServerlessLLM](https://arxiv.org/abs/2401.14351)
- **ServerlessLLM mechanism and decision (§5.3, §6.3).**
  - It migrates *tokens* ("typically 10–100s KB") instead of KV cache ("typically 1–10s GB"); the destination recomputes the KV. "Time to recompute the KV-Cache for 1000 tokens equals to the time to generate about 100 new tokens" (citing [70]).
  - Migration is multi-round until the gap is small.
  - The scheduler evaluates all servers and picks "the lowest estimated startup time". Dynamic programming chooses the migration target to minimize migration time.
  - Source: [ServerlessLLM](https://arxiv.org/abs/2401.14351)
- **DéjàVu (ICML 2024): disaggregation planner (§4.2.1).**
  - Baseline inverse throughput, Eq. (3): `I_c = (D−1)(Y−t)/D + Y + N·t` (Y = prompt time per microbatch, t = per-token step time, N = new tokens, D = machines).
  - Disaggregated: `I_t = N·D·t/D_t` and `I_p = m·D·Y/D_p`, "where m is the additional overhead due to cache streaming (m ≥ 1)". `I_dis = max(I_t, I_p)`.
  - Eq. (4): `I_dis < I_c ⟺ Y/t > (D−1)/(D·(2−m) − 1)`, which "holds if m ∈ [1, 2)".
  - Eq. (5): `D_t = D·N·t/(m·Y + N·t)`. Eq. (6): `D_p = D·m·Y/(m·Y + N·t)`.
  - "If the streaming overhead is too high (i.e. m ≥ 2), there will be no benefits from disaggregation."
  - Source: [DéjàVu](https://arxiv.org/abs/2403.01876)
- **LoongServe (SOSP 2024): explicit gain-versus-cost tests.** — [LoongServe](https://arxiv.org/abs/2404.09526)
  - **§5.1.** Add new requests R′ to a prefill batch if `Gain (Eq. 2) = Σ_{r∈R′} (AvgLat_d − min(B.exec_time))⁺ / r.input_len` exceeds `Cost (Eq. 1) = Σ_{r∈B} T(R_p ∪ R′, E_p ∪ G)/r.output_len`.
  - **§5.2.** Greedily give instance e_min to the prefill batch while `Gain (Eq. 3) = Σ_{r∈R_p} [T(R_p,E_p) − T(R_p, E_p ∪ e_min)] / r.input_len` is at least `Cost (Eq. 4) = Σ_{r∈R_p} V(e_min) / (avg_bandwidth · r.input_len)`. V(e_min) is the existing KV volume on e_min. It "repeatedly allocates e_min to R_p until the gain is less than the cost".
  - **Eq. (7):** `T(R) = α + β·Σ input_len + γ·Σ input_len²`, fitted by least squares per parallel strategy.
  - **Scaling.** Optional decode-phase scale-down is used "only … when its benefits outweigh the overhead". Scale-up triggers when batch size exceeds a profiled threshold.
- **LoongServe on reactive KV migration.** For a 1M-token request on a 7B model, KV exceeds 488 GB. "Migrating a single request still spans several seconds, significantly longer than a decoding step" even over NVLink or InfiniBand (§4.1). Its proactive scale-down reuses existing communication and adds no migration. — [LoongServe](https://arxiv.org/abs/2404.09526)
- **AlpaServe (OSDI 2023).** Placement is computed with a simulator of SLO attainment, assuming the arrival process over "hours or days" is predictable. There is no swapping. "The placement of models in AlpaServe can be updated in the periodic re-placement (e.g., every 24 hours)." — [AlpaServe](https://arxiv.org/abs/2302.11665)
- **DistServe (OSDI 2024).**
  - Replanning: "periodic replanning. A workload profiler monitors key parameters such as the average input and output length of the requests, the average arrival rate, etc. If a significant pattern shift is detected, DistServe will trigger a rerun of the placement algorithm … the proposed algorithm runs in seconds … and reloading LLM weights can be completed within minutes — far shorter than the hourly scale at which real-world workload variations tend to occur."
  - Bandwidth sizing: KV for a 512-token OPT-66B request is ≈1.13 GB. At 10 rps this needs 11.3 GB/s (90 Gbps) "to render the overhead invisible". The A100 NVLink peak is 600 GB/s, so placement keeps corresponding prefill and decode stages on the same node.
  - Source: [DistServe](https://arxiv.org/abs/2401.09670)
- **Splitwise (ISCA 2024).** KV transfer is serialized for small prompts (<512 tokens on H100) and layer-wise asynchronous for larger ones. The choice is made at batch start because "the number of tokens in a batch is already known" (§IV-C). — [Splitwise](https://arxiv.org/abs/2311.18677)
- **DynamoLLM (HPCA 2025): hierarchical controllers (§IV-B).**
  - Scale-out/in "at every epoch (e.g., 30 minutes)"; shard-up/down "every 5 minutes"; GPU frequency "every epoch (e.g., 5s)".
  - "DynamoLLM stores the transitioning overheads (scale-out/in, shard-up/down) in an Overhead Table … controllers evaluate whether the energy savings gained from re-configuring justify the associated overheads and downtime."
  - "Staggered reconfiguration": a subset of instances is reconfigured at a time, "higher potential energy savings" first.
  - Re-sharding uses maximum-weight bipartite matching to keep weights stationary, plus parallel NVLink P2P transfers.
  - Source: [DynamoLLM](https://arxiv.org/abs/2408.00741)
- **FlexPipe (EuroSys 2026; arXiv 2510.11938).**
  - Granularity g = (stage count η, batch b), scored by `S_k = [α·T_k/T_max + (1−α)·L_min/L_k] · exp(−|ν_t − ν_k|/σ)` (Eq. 4).
  - Algorithm 1: "if g* ≠ g_current" → parameter migration with KV consistency `C(t) = ∪_i KV_i(t) ⊗ M_valid` (Eq. 10). KV transfers run asynchronously while inference continues on the old pipeline, then the system "wait[s] until next optimization interval". Decision latency is <5 ms.
  - The decision has no migration-cost or hysteresis term.
  - Eq. 4 defines ν_t as the CV of inter-arrival times, while Algorithm 1 line 3 calls it "characteristic velocity ∂λ_t/∂t", an internal inconsistency.
  - Source: [FlexPipe](https://arxiv.org/abs/2510.11938)
- **Mooncake (FAST 2025), Algorithm 1.**
  - For each prefill instance: if `best_prefix_len / prefix_len < kvcache_balancing_threshold`, TTFT = T_queue + T_prefill using the local prefix. Otherwise TTFT = T_transfer + T_queue + T_prefill using the best remote prefix.
  - Pick the minimum TTFT, and reject if the TTFT or TBT SLO would be violated. If `best_prefix_len / p.prefix_len > threshold`, transfer the KV (hot-spot migration).
  - "This threshold is currently adjusted manually". Transfer time is hard to predict because it depends on network status and congestion.
  - Source: [Mooncake](https://arxiv.org/abs/2407.00079)
- **Petals (NeurIPS 2023).** Servers hold contiguous spans of Transformer blocks and periodically rebalance using a ≥p% throughput-gain rule; details are under Q5. — [Petals](https://arxiv.org/abs/2312.08361)

### Inferences
Fit to NetSplit's two-GPU, between-request split, and difference from the draft rule `N·ΔT > m·C + margin`:
- **LoongServe: high conceptual fit.** It is the closest published analog. Gain is the latency reduction from a resource change; Cost is migrated bytes / bandwidth; the greedy stop is "gain < cost". Two differences:
  - Gains and costs are normalized per request token and evaluated per scheduling iteration, rather than amortized over an expected N future steps.
  - There is no return factor or margin.
- **SpotServe: medium fit.** The configuration choice ignores C entirely, and C is minimized afterward by matching and progressive migration. Its JIT clause `T_mig < l_exe(S_t|C_t)` is exactly an in-flight "only move state if it is cheaper than redoing the work" test, the right shape for NetSplit's stretch goal (copy KV vs. recompute or reroute). Reconfiguration is forced by preemption rather than chosen.
- **ServerlessLLM: medium fit.** It provides a ready template for estimating C online: `q + n/b` with b learned from observed copies. It also offers a template for recompute-based KV migration: `a·(t_in + t_out) + b`. The decision is argmin of estimated startup time, with no persistence horizon.
- **Llumnix: low fit for the split decision, high fit for the stretch-goal mechanism.** The decision is threshold-driven load balancing across replicas with no cost term. The multi-stage pre-copy plus final-iteration stop-and-copy is the canonical way to move active KV with near-constant downtime.
- **DynamoLLM: medium-high fit.**
  - Its NVLink re-shard (weights moved GPU-to-GPU in the background, matching to minimize bytes) is the closest datacenter analog to moving a layer boundary between two GPUs.
  - Its epochs act as cooldowns, its overhead table is a C lookup, and staggering is a damping mechanism.
  - Its objective is energy, not per-step latency.
- **DistServe and AlpaServe: low-medium fit.** They justify ignoring C by time-scale separation (reconfiguration in minutes vs. workload variation in hours). This is the regime where `N·ΔT ≫ C`. NetSplit's emulated contention may change on second-scale periods, which is why the team needs an explicit N.
- **DejaVu: low-medium fit.** It is a steady-state throughput break-even in which migration or streaming overhead enters multiplicatively (m). The analog for NetSplit is that per-step stage-to-stage transfer overhead must stay below the compute imbalance it fixes.
- **FlexPipe: medium fit.** It is a cost-oblivious periodic argmax switcher (like the team's cost-oblivious baseline) that hides cost with asynchronous migration.
- **Mooncake: low fit.** It is a KV-transfer-vs-recompute decision with a manual ratio threshold.
- **Common cost form across systems.** C is a fixed term plus bytes/bandwidth: Kafetzis Eq. 2, LoongServe Eq. 4, ServerlessLLM `q + n/b`, DistServe's bandwidth sizing. A reasonable NetSplit model is `C(Δ) = c0 + Δ·187.2 MB / B_eff`, with c0 and B_eff fitted online from observed moves, ServerlessLLM-style.

### Gaps
- Llumnix's paper does not publish its migration thresholds. Code defaults may differ from the paper's experiments, and the units of `SCALING_INTERVAL` (likely seconds) were not verified.
- SpotServe's closed-form latency model l_req(C) was not found in the main text; it is profiled offline.
- DynamoLLM gives no explicit inequality for "justify the associated overheads".
- Not analyzed: BlitzScale (OSDI 2025), Seesaw (2025), Gyges, KunServe, Aegaeon, Infinite-LLM's debtor/creditor KV-borrowing policy (skimmed; no explicit migration inequality extracted), and MoE expert re-placement systems (FlexMoE, SmartMoE, DeepSeek EPLB).

## Q4. Published measurements of layer/weight migration time between GPUs (PCIe vs NVLink), KV-cache migration overhead, and break-even analyses

### Takeaway
Measurements exist mainly for large models on datacenter fabrics:
- NVLink re-sharding of 1/8 of Llama2-70B takes ≈50 ms (DynamoLLM).
- KV live-migration downtime is ≈20–30 ms regardless of length (Llumnix, Gloo across machines).
- Layer-wise KV handoff leaves ≈5–8 ms un-overlapped (Splitwise, InfiniBand).
- KV handoff is <30 ms for 95% of requests when placed on NVLink (DistServe).
- Naive stop–reload–restart paths take minutes.

I found no published measurement of moving one decoder layer between two GPUs in one machine for a ~1.5B model. NetSplit must measure its own C, and Jellyfish suggests framework overhead can far exceed bytes/bandwidth.

Explicit break-even analyses:
- DejaVu: m < 2.
- SpotServe: `T_mig < l_exe`.
- LoongServe: Gain ≥ Cost.
- Llumnix: recomputing an 8k context equals ≈54 decode steps.

### Cited Findings
- **NetSplit model constants.** Qwen2.5-1.5B-Instruct has hidden size 1536, intermediate size 8960, 28 layers, 12 attention heads, 2 KV heads, official dtype bfloat16, tied embeddings, and vocabulary 151,936. — [Qwen2.5-1.5B-Instruct config](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
  - Computed from that config (my arithmetic): 46.80M parameters per layer, i.e. **187.2 MB (178.5 MiB) per layer in FP32**, matching the team's ~187 MB.
  - FP32 KV is 2 (K,V) × 2 KV heads × 128 head-dim × 4 B = **2,048 B per token per layer**, or 57,344 B per token across all 28 layers.
- **Nominal interconnect figures quoted in primary sources.**
  - PCIe 3.0 x16: "approximately 16GB/s" theoretical. — [Jellyfish](https://link.springer.com/article/10.1007/s11241-024-09418-4)
  - An 8-GPU PCIe 5.0 server: "aggregated bandwidth of 512 GB/s between the host memory and GPUs". — [ServerlessLLM](https://arxiv.org/abs/2401.14351)
  - A100 NVLink: "peak bandwidth between A100 GPUs is 600 GB/s". — [DistServe](https://arxiv.org/abs/2401.09670)
  - DGX H100: "300GB/s NVLink bandwidth" used in DynamoLLM's estimate. — [DynamoLLM](https://arxiv.org/abs/2408.00741)
- **Measured P2P behavior** (P100/V100 DGX-1, DGX-2). NVLink-V1/V2 unidirectional bandwidth "starts to saturate at about 2²² = 4MB … one needs at least 4MB data to transmit at a time" for optimal sustainable bandwidth. GPUs sharing the same PCIe switch "exhibit lower bandwidth" (NUMA effects). — [Li et al. 2019, GPU interconnect evaluation](https://arxiv.org/abs/1903.04611)
- **Weight movement: DynamoLLM.** — [DynamoLLM](https://arxiv.org/abs/2408.00741)
  - Re-sharding TP4→TP8 sends 1/8 of the weights in parallel, "around 50ms". TP4→TP2 sends 1/4, "around 100ms".
  - Table VI transitions range from 0 to 4T, with T = 50 ms (1/8 of Llama2-70B over 300 GB/s NVLink on DGX H100).
  - The naive path (stop the engine, unload, reload from host, restart) takes "around 1-2 minutes". New-VM scale-out takes "even a few minutes". Setting GPU frequency takes ~50–80 ms.
- **Weight movement: other sources.**
  - FlexPipe (OPT-66B, 120 GB, A100, sequence 4096). Parameter load time is 47.14 / 13.05 / 9.19 / 5.43 s for 4 / 8 / 16 / 32 stages. Per-stage compute is 69.94 / 36.63 / 18.67 / 9.67 ms, and inter-stage communication is 6.3 / 14.7 / 31.5 / 65.1 ms. — [FlexPipe](https://arxiv.org/abs/2510.11938)
  - DistServe: reloading weights takes "within minutes". — [DistServe](https://arxiv.org/abs/2401.09670)
  - Jellyfish: "hundreds of milliseconds" for 132–216 MB CPU↔GPU swaps on PCIe 3.0. — [Jellyfish](https://link.springer.com/article/10.1007/s11241-024-09418-4)
  - ServerlessLLM's loader is 3.6–8.2× faster than baseline loaders. — [ServerlessLLM](https://arxiv.org/abs/2401.14351)
- **KV migration: Llumnix (§6.2).** Setup: 1-GPU LLaMA-7B and 4-GPU LLaMA-30B, two instances on two machines, Gloo via CPU buffers. — [Llumnix](https://arxiv.org/abs/2406.03243)
  - Downtime is "nearly constant with increasing sequence lengths (roughly 20-30 ms), even shorter than a single decode step". Baselines (recompute, or blocking copy) take up to 111× longer.
  - "Recomputing an 8k sequence for LLaMA-30B takes 3.5s, which translates to a service stall similar to 54 decode steps."
  - Decode slowdown during migration is ≤1%. All tested lengths needed only 2 stages.
  - Naive approaches reach "over 50× of the decoding cost".
  - Block fusion: a FP16 LLaMA-7B KV block is 128 KB (16 tokens, one layer, K or V); 1k tokens is 4k blocks.
- **KV migration: Splitwise (§VI-A).** Visible transfer is <7% of prompt computation. Optimized per-layer transfer leaves "a constant non-overlapped transfer time of around 8ms for the A100 and around 5ms for the H100" (200 vs. 400 Gbps InfiniBand). End-to-end impact: serialized transfer is up to 3%, Splitwise 0.8%. Second-token latency rises 16.5%, versus 64% for serialized transfer. — [Splitwise](https://arxiv.org/abs/2311.18677)
- **KV migration: DistServe.** For OPT-175B, "KV Cache transmission only accounts for less than 0.1% of the total latency". ">95% of requests experience a delay of less than 30ms" on a 25 Gbps cross-node testbed, because placement keeps KV transfer on intra-node NVLink. — [DistServe](https://arxiv.org/abs/2401.09670)
- **KV migration: other sources.**
  - DéjàVu: KV-streaming slowdown "within 2%" (local SSD or remote CPU memory). Buffered copies are 95× faster than naive; the other optimizations add a further 1.4×. — [DéjàVu](https://arxiv.org/abs/2403.01876)
  - LoongServe: >488 GB of KV for 1M tokens on a 7B model; migrating one such request takes "several seconds". — [LoongServe](https://arxiv.org/abs/2404.09526)
  - ServerlessLLM: tokens are 10–100s KB versus KV at 1–10s GB; recomputing 1000 tokens ≈ generating 100 tokens. — [ServerlessLLM](https://arxiv.org/abs/2401.14351)
- **Break-even formulas in the literature:**
  - DéjàVu Eq. (4): `Y/t > (D−1)/(D(2−m) − 1)`, requiring m ∈ [1, 2). — [DéjàVu](https://arxiv.org/abs/2403.01876)
  - SpotServe: `T_mig < l_exe(S_t|C_t)`, else reroute. — [SpotServe](https://arxiv.org/abs/2311.15566)
  - LoongServe: Eq. (3) ≥ Eq. (4). — [LoongServe](https://arxiv.org/abs/2404.09526)
  - Kafetzis: one-interval `D_T + D_mig` (Q1). — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)

### Inferences
- **Illustrative copy time per layer for NetSplit** (187.2 MB ÷ bandwidth; theoretical peaks, so real copies will be slower):

  | Link | Bandwidth | Time per layer |
  |---|---|---|
  | PCIe 3.0 x16 | 16 GB/s | ≈11.7 ms |
  | PCIe 4.0 x16 | 32 GB/s (standard figure, not sourced above) | ≈5.9 ms |
  | PCIe 5.0, per GPU | 64 GB/s (512 GB/s ÷ 8 GPUs) | ≈2.9 ms |
  | NVLink, DynamoLLM figure | 300 GB/s | ≈0.62 ms |
  | NVLink, A100 | 600 GB/s | ≈0.31 ms |

  - Moving the split by Δ layers costs Δ times this, plus fixed overhead.
  - Consumer GPUs without P2P must stage through host memory, roughly 2 hops. I did not verify this for the team's hardware.
  - Jellyfish's measurement suggests end-to-end switch cost can be an order of magnitude above raw transfer time.
- **Break-even horizon.** `N* = (m·C + margin)/ΔT`. With illustrative values C ≈ 6 ms per layer, ΔT = 1 ms/step, and m = 2, N* ≈ 12 decode steps, which is small next to typical generation lengths.
  - So on one machine, weight-copy cost alone rarely blocks a beneficial move.
  - Estimation error and noise in T(k) matter more, especially under emulated delay or jitter. The margin is better sized from measured variance of ΔT than set to a constant.
  - If the team emulates a bandwidth cap on the inter-GPU path, C should use the emulated bandwidth, as Kafetzis's R_{j,k}(τ) does.
- **KV for the stretch goal.** For a 1,000-token context, one layer's FP32 KV is ≈2 MB, about 1% of that layer's weight bytes. In-flight moves are dominated by weights unless weights are replicated. Llumnix-style multi-stage pre-copy (stop-and-copy only the last iteration's KV) or ServerlessLLM-style recompute are both viable. At 2 KB per token per layer, copying KV is likely cheaper than recompute for this model.
- **Overhead is roughly constant once overlapped.** Measured overheads in Llumnix, Splitwise, and DistServe are near-constant because copies overlap compute. If NetSplit pre-copies weights in the background (IONN/SpotServe/DynamoLLM style) before flipping the split, effective C becomes a short stall plus PCIe contention, which also needs measuring.

### Gaps
- No published per-layer GPU-to-GPU copy time for a ~1.5B model on a single host (PCIe P2P vs. host-staged) was found.
- Exact GB/s values in Li et al. 2019 live in figures and were not extracted.
- I found no measurement of copy-engine interference with decode kernels for small models; Llumnix's ≤1% applies to KV copies across machines.

## Q5. Explicit "when not to repartition" analyses and anti-flapping mechanisms: cooldowns, minimum-gain thresholds, hysteresis; parameter values

### Takeaway
Anti-flapping mechanisms exist but are simple:
- **Relative minimum-gain thresholds.** Petals requires p = 20% (paper), while its code's `balance_quality = 0.75` implies ≈33%. Mooncake uses a manual ratio threshold.
- **Change-detection gates.** SPINN uses 5% over 3 samples; Edgent uses Bayesian online change-point detection.
- **Threshold bands with persistence.** Llumnix scales on a [10, 60] freeness band "for a period", and migrates out at a load threshold of −3.0.
- **A no-overshoot rule.** Llumnix's Balanced policy.
- **Jittered checks.** Petals checks at a uniformly random interval in [0, 2×mean], with mean 60–120 s.
- **Time-scale separation as cooldown.** DynamoLLM uses 30 min / 5 min / 5 s epochs, AlpaServe 24 h, DistServe "hourly" variation.
- **Structural caps.** Kafetzis allows ≤1 migration per head per interval; Llumnix allows ≤3 stages and concurrency 1.
- **Forced dwell.** The TMC 2025 bandit blocks decisions with B = T^{2/3}.

Only Petals explicitly argues that its threshold prevents oscillation and quantifies the trade-off; lower p makes replacements too frequent and each "resets attention caches". No surveyed system uses a return-trip multiplier (m = 2) or a formal two-sided hysteresis band on predicted per-step latency.

### Cited Findings
- **Petals paper, Appendix D.** "Each server periodically looks for a segment of blocks that is more appropriate … simulates how the rest of the servers would behave … If the eventual throughput is at least p% better, the server commits to the change." — [Petals](https://arxiv.org/abs/2312.08361)
  - "We use p = 20% since it gives a reasonable trade-off between the swarm throughput and the frequency of block replacements … a lower value of p leads to block replacements happening too often, which negatively affects the inference latency since each block replacement resets attention caches for this block."
  - Stability: "does not cause oscillations since a series of block replacements is executed only if it leads to eventually increasing throughput by at least p%. Once a 'good enough' throughput is achieved, servers do not change their blocks anymore."
- **Petals code, `should_choose_other_blocks`.** — [block_selection.py](https://github.com/bigscience-workshop/petals/blob/main/src/petals/server/block_selection.py)
  - Swarm throughput is the minimum over blocks of summed server throughputs.
  - The server simulates its own move, then iterated greedy moves by all servers in random order.
  - It returns `actual_quality < balance_quality − eps` with `actual_quality = initial_throughput / new_throughput`.
  - It refuses moves that would disconnect the swarm (minimum throughput ≤ 0).
  - Subtracting its own throughput × (1 + eps), eps = 1e-3, "makes _choose_best_start() prefer the previous server position in case of other things being almost equal" and avoids "excess block replacements".
  - `balance_quality > 1.0` forces rebalancing on every check (debugging).
- **Petals code defaults.** — [server.py](https://github.com/bigscience-workshop/petals/blob/main/src/petals/server/server.py), [run_server.py](https://github.com/bigscience-workshop/petals/blob/main/src/petals/cli/run_server.py)
  - `balance_quality = 0.75` in both the Server class and the CLI.
  - `mean_balance_check_period = 120` s (Server class) or 60 s (CLI default).
  - The wait between checks is `random.random() × 2 × mean_balance_check_period`.
  - On imbalance, the server logs "Swarm is imbalanced, server will load other blocks" and restarts with new blocks.
- **Llumnix.** — [Llumnix](https://arxiv.org/abs/2406.03243); [default.py](https://github.com/AlibabaPAI/llumnix/blob/main/llumnix/config/default.py); [migration_policy.py](https://github.com/AlibabaPAI/llumnix/blob/main/llumnix/global_scheduler/migration_policy.py)
  - The migration state is unset once an instance is "no longer beyond the thresholds".
  - Scaling acts only when average freeness is outside [x, y] "for a period" (default [10, 60]).
  - Code: migrate-out threshold −3.0, polling 0.05 s, scaling interval 10, scale thresholds −10/−60, max 3 migration stages (else drop), last stage ≤16 blocks, migration concurrency 1.
  - The `Balanced` policy migrates only if `0 < diff_after < diff_before` and the destination will not exceed the threshold.
- **SPINN.** The scheduler re-runs only on profiler changes above a threshold: a 5% difference over a 3-value averaging window, which invokes it for 1/3 of bandwidth changes. An "exponential back-off threshold model" is available "for mitigating too many scheduler calls". — [SPINN](https://arxiv.org/abs/2008.06402)
- **Edgent.** It acts only when Bayesian online change-point detection flags a significant distribution change in bandwidth. — [Edgent](https://arxiv.org/abs/1910.05316)
- **DynamoLLM.** Controllers run on different time scales "as each operational change involves distinct overheads": 30 min, 5 min, and 5 s epochs. An Overhead Table is consulted, and reconfiguration is staggered. — [DynamoLLM](https://arxiv.org/abs/2408.00741)
- **AlpaServe.** Periodic re-placement, e.g. every 24 hours. — [AlpaServe](https://arxiv.org/abs/2302.11665)
- **DistServe.** It replans only on a "significant pattern shift", justified by planning in seconds plus reload in minutes against "hourly" workload variation. — [DistServe](https://arxiv.org/abs/2401.09670)
- **SpotServe.** It keeps two spare instances "to alleviate the impacts of frequent disturbance", estimates α_t over ~30 s, and reroutes instead of migrating when T_mig ≥ l_exe. — [SpotServe](https://arxiv.org/abs/2311.15566)
- **Kafetzis et al.** At most one migration per attention head per interval "to avoid back-and-forth overhead", plus an iteration bound U = |B|·|V| and a time limit T_max. — [Kafetzis et al. 2025](https://arxiv.org/abs/2505.02533)
- **TMC 2025 bandit.** Blocks of length B = T^{2/3} give S_T = O(T^{1/3}) switches. — [Path+partition bandit](https://arxiv.org/abs/2410.01857)
- **Mooncake.** It moves KV only if the remote prefix exceeds the local one by `kvcache_balancing_threshold`, which is "currently adjusted manually". — [Mooncake](https://arxiv.org/abs/2407.00079)
- **Systems with no damping.** FlexPipe switches whenever the argmax granularity changes at each optimization interval. DADS re-solves on every bandwidth sample. — [FlexPipe](https://arxiv.org/abs/2510.11938); [DADS](https://wangdan.people.ust.hk/Publication/INFOCOM19-Edge.pdf)

Parameter summary (all values verified in the cited sources):

| System (year) | Mechanism | Values | Source |
|---|---|---|---|
| Petals (2023) | Relative minimum-gain on bottleneck throughput; ε tie-break toward current position; jittered periodic check | p = 20% (paper); `balance_quality` 0.75 (code); check mean 120 s (Server) / 60 s (CLI), uniform in [0, 2×mean]; ε = 1e-3 | [paper](https://arxiv.org/abs/2312.08361), [code](https://github.com/bigscience-workshop/petals/blob/main/src/petals/server/block_selection.py) |
| Llumnix (2024) | Load thresholds; scaling band with persistence; stage cap; optional no-overshoot | migrate-out −3.0; scaling [10, 60] (paper) / −10, −60 (code); polling 0.05 s; max stages 3; last stage ≤16 blocks | [paper](https://arxiv.org/abs/2406.03243), [code](https://github.com/AlibabaPAI/llumnix/blob/main/llumnix/config/default.py) |
| SPINN (2020) | Change threshold on profiler outputs | 5% over 3-sample window → invoked for 1/3 of changes | [paper](https://arxiv.org/abs/2008.06402) |
| DynamoLLM (2025) | Time-scale separation, overhead table, staggering | 30 min / 5 min / 5 s | [paper](https://arxiv.org/abs/2408.00741) |
| AlpaServe (2023) | Periodic re-placement | e.g., 24 h | [paper](https://arxiv.org/abs/2302.11665) |
| SpotServe (2024) | Spare pool; arrival window; migrate-vs-reroute test | 2 spare instances; 30 s window; `T_mig < l_exe` | [paper](https://arxiv.org/abs/2311.15566) |
| Kafetzis et al. (2025) | Per-head migration cap | ≤1 migration per head per interval; λ = 1 token | [paper](https://arxiv.org/abs/2505.02533) |
| TMC bandit (2025) | Blocked decisions | B = T^{2/3}; O(T^{1/3}) switches | [paper](https://arxiv.org/abs/2410.01857) |
| Splitwise (2024) | Transfer-mode threshold | <512 prompt tokens (H100) → serialized | [paper](https://arxiv.org/abs/2311.18677) |

### Inferences
- **Most relevant to NetSplit.** Petals is a close structural analog: servers own contiguous layer spans, as NetSplit's two GPUs own contiguous layer groups. Its relative-gain threshold, ε "prefer current" tie-break, and post-move simulation are directly portable. Its own data shows the cost of moves comes from KV loss, which also matters for NetSplit's stretch goal.
- **Gaps in the draft rule relative to these systems.**
  - **Damping.** Add a minimum dwell time or cooldown, Llumnix- or DynamoLLM-style, so repeated moves cannot occur faster than ~C × some factor.
  - **Persistence filter for N.** Use a SPINN-style window and threshold, or BOCPD run length, instead of a fixed guess.
  - **Overshoot check.** Port Llumnix's Balanced condition: after the move, the bottleneck should not flip to the other GPU. That condition is the deterministic version of the m = 2 return-trip hedge.
- **The m = 2 factor is novel here.** It resembles competitive (ski-rental-style) hedging, but no surveyed system uses it. Report it as a novel element and ablate it: m ∈ {1, 2} and margin ∈ {0, relative x%}.
- **Evaluation metrics.** Report the number of moves, cumulative migration time, oscillations (k→k'→k within a window), and tail latency during moves. Petals tuned p by trading swarm throughput against replacement frequency (App. E).

### Gaps
- I found no system with an explicitly named "cooldown" timer for layer splits, and none with a two-threshold hysteresis band on predicted latency.
- Llumnix's paper does not give the length of "for a period".
- The values of Petals' Appendix E sweep over p were not extracted.
- The discrepancy between Petals' paper (p = 20%) and code default (0.75, i.e. a ≈33% gain) is unexplained in the sources.
