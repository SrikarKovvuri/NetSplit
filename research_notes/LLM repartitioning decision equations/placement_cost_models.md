# Cost models for evaluating a candidate layer partition (latency, throughput, memory) in split-inference and pipeline-parallel DNN/LLM systems

**Project context (for the reader).** NetSplit (Columbia COMS 6998 Networks for AI, Fall 2026) splits Qwen2.5-1.5B-Instruct (28 decoder layers, FP32) into two contiguous layer groups on two GPUs in one machine. On each decode step, GPU 0 runs layers [0,k), the hidden state is copied to GPU 1, and GPU 1 runs layers [k,28). The stages run sequentially (no pipelining, no micro-batching), and each GPU keeps the KV cache for its own layers. A controller changes k *between requests* as conditions change: compute contention from a co-tenant workload on one GPU, and emulated delay/bandwidth limits on the hidden-state handoff. The team's draft model is $T(k)=k\,t_0+(28-k)\,t_1+h$, where $h=0$ when $k\in\{0,28\}$.

**Verification legend.**
- **[V]**: the equation was transcribed from the paper's own LaTeX source (arXiv e-print, latest version) or from the authors' full-text PDF. Equation numbers refer to that version; where the source only has labels, I counted the numbered environments to get the number.
- **[V-code]**: verified in the released source code.
- **[R]**: my own reconstruction or specialization to NetSplit. These appear only under "Inferences".

**Model constants used below [R].** These are computed from the official Qwen2.5-1.5B-Instruct config: hidden_size 1536, intermediate_size 8960, 12 attention heads, 2 KV heads, 28 layers, vocab 151936, tied embeddings — [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json).
- head_dim = 128.
- Parameters per decoder layer = 46,797,824, which is 187.2 MB in FP32 and matches the team's ≈187 MB.
- Tied embedding/LM-head matrix = 233.4 M parameters = 933.5 MB in FP32. Whole model ≈ 6.17 GB in FP32.
- Hidden state per token = 1536 × 4 B = **6,144 B**.
- KV cache per token per layer = 2 (K and V) × 2 KV heads × 128 × 4 B = **2,048 B**.
- Arithmetic intensity of batch-1 FP32 decode ≈ 2 FLOP / 4 B = **0.5 FLOP/B**.

---

## Q1. What latency/throughput objectives and equations do EdgeShard, Petals, Kafetzis–Khalili–Koutsopoulos, and Neurosurgeon use to evaluate a partition?

### Takeaway
All four score a candidate placement with additive estimates: per-layer (or per-block) compute times plus bytes-over-bandwidth transfer times.
- EdgeShard and Neurosurgeon minimize a **sequential end-to-end sum**. EdgeShard also has a pipelined **min–max (bottleneck)** throughput objective.
- Petals routes each client along a **shortest path**. Edge weights are RTT/2 plus a fixed overhead per network hop, and 1/throughput per block. Servers separately rebalance to **maximize the minimum per-block throughput**, with a 20% improvement threshold.
- Kafetzis et al. minimize **inference delay + migration delay** in each interval, using FLOPs divided by *time-varying available* FLOP/s.

Only Petals (in code) includes a latency/RTT term. None of the four reports a prediction-error metric for its cost model; Neurosurgeon reports only decision quality (within 98.5% of optimal).

### Cited Findings

#### EdgeShard — M. Zhang, J. Cao, X. Shen, Z. Cui (arXiv:2405.14371v1, May 2024; the user cites the IEEE IoT-J 2025 version)
Verified from the arXiv v1 LaTeX (the only arXiv version). All equations are in §IV, "Optimize LLM Inference."
- **Notation [V]:**
  - N layers; $O_i$ = activation (output) size of layer i; $Req_i$ = memory consumption of layer i.
  - M devices; $Mem_j$ = memory budget of device j; $B_{k,j}$ = bandwidth between devices k and j.
  - Source node 0 holds the input tokens.
  - Binary $X_{i,j}$ means layer i is on device j, with $\sum_j X_{i,j}=1$.
  
  — [EdgeShard §IV](https://arxiv.org/abs/2405.14371)
- **Eq. (1), communication [V]:** $t_{comm}^{i-1,k,j}=\frac{O_{i-1}}{B_{k,j}}$ if $k\neq j$, otherwise 0. There is no latency/propagation term. — [EdgeShard §IV-A](https://arxiv.org/abs/2405.14371)
- **Eq. (2), total sequential inference time [V]:**
  $$T_{tol}=\sum_{i=0}^{N-1}\sum_{j=0}^{M-1}X_{i,j}\,t_{comp}^{i,j}+\sum_{i=1}^{N-1}\sum_{j=0}^{M-1}\sum_{k=0}^{M-1}X_{i-1,k}X_{i,j}\,t_{comm}^{i-1,k,j}$$
  The problem is Eq. (3) $\min T_{tol}$, subject to Eq. (4) (privacy: $X_{0,0}=1$, so the first layer stays on the source) and Eq. (5) (memory: $\sum_{i}X_{i,j}Req_i\le Mem_j$). — [EdgeShard §IV-A](https://arxiv.org/abs/2405.14371)
- **Eq. (6), dynamic program [V]:**
  - For $1\le i<N-1$: $DP(i,j)=\min_{k}\big(DP(i-1,k)+t_{comp}^{i,j}+t_{comm}^{i-1,k,j}\big)$.
  - For $i=N-1$, add $t_{comm}^{i,j,0}$, because "the generated token needs to be sent back to the source node for next iteration."
  - Eq. (7) initializes $DP(0,0)=t^{0,0}_{comp}$; Eq. (8) takes $\min_j DP(N-1,j)$. Complexity is $O(NM^2)$.
  
  — [EdgeShard §IV-A](https://arxiv.org/abs/2405.14371)
- **Eq. (9), per-device period in pipeline mode [V]:** $T^{j}_{latency}=\max\{t_{comp}^{i\to m,j},\ t_{comm}^{i-1,k,j}\}$, justified by "the computation time and communication time can be overlapped."
  - Eq. (10) is printed as $\min\{T^j_{latency}\mid j\in S\}$, but the text says the goal is "minimizing the latency of the slowest device."
  - **Eq. (11), DP:** $g(m,S',j)=\min_{0\le i<m\le N-1,\ j\in M\setminus S}\max\{g(i,S,k),\ t^{i-1,k,j}_{comm},\ t^{i\to m,j}_{comp}\}$, with $S'=S\cup\{j\}$.
  - Eq. (12) is the memory constraint $Req_{i\to m}\le Mem_j$; Eq. (13) initializes $g(1,1,0)=t^{0,0}_{comp}$. Complexity is $O(N^2 2^M M^2)$.
  
  — [EdgeShard §IV-B](https://arxiv.org/abs/2405.14371)
- **Profiling assumptions [V]:**
  - Profiling is offline and "only needs to be done once."
  - Per-layer time is profiled per device as follows: "we profile the time to generate a token in the prefill stage and autoregressive stage, respectively, and take the average."
  - Activation sizes, per-layer memory, device memory, and bandwidths are also profiled.
  - KV-cache space is pre-allocated on each device.
  
  — [EdgeShard §III](https://arxiv.org/abs/2405.14371)
- The discussion section admits that "the designed dynamic programming algorithm does not consider the influence of batch size." — [EdgeShard §VII](https://arxiv.org/abs/2405.14371)
- **Modes [V]:**
  - Sequential inference is "suitable for serving a single user"; pipeline-parallel inference with micro-batches improves utilization.
  - Autoregressive dependencies create pipeline bubbles, which motivates "EdgeShard-No-bubbles."
  
  — [EdgeShard §III, §IV-B](https://arxiv.org/abs/2405.14371)
- **Experiments:**
  - Setup: Llama2-7B/13B/70B in FP32, 32 input / 96 output tokens. Linux tc was used to vary both bandwidth and latency.
  - Llama2-7B: 75.88 ms/token for EdgeShard vs 140.34 for Edge-Solo; 52.45 vs 24.36 tokens/s (Table IV).
  - With a 1 Mbps cloud link, the two-device "Cloud-Edge-Opt" DP chose purely local execution, which "is the same as Edge-Solo."
  
  — [EdgeShard §V](https://arxiv.org/abs/2405.14371)
- I found no cost-model prediction-error validation in the paper source. — [EdgeShard](https://arxiv.org/abs/2405.14371)
- **Provenance note [V]:** EdgeShard's Eqs. (9) and (11) are structurally identical to EdgePipe's Eqs. (2)–(3) (arXiv:2110.14895, 2021). Both sources even share the LaTeX labels `T_Period` and `transistion_equation` (sic). EdgeShard's bibliography (main.bbl) has no EdgePipe/PipeEdge entry. — [EdgeShard source](https://arxiv.org/abs/2405.14371); [EdgePipe §3.3](https://arxiv.org/abs/2110.14895)

#### Neurosurgeon — Kang et al. (ASPLOS 2017)
- **Per-layer performance prediction [V]:**
  - For each layer type, the system varies the configurable parameters, measures latency and power, and fits a regression. The regression is "either a logarithmic or linear function"; the log form models "the performance plateau as the computation requirement of the layer approaches the limit of the available hardware resources." The metric is GFLOPS.
  - Regression variables: convolution uses (#features in the input feature maps, (filter size/stride)² × #filters); local/pooling layers use input and output feature-map sizes; fully connected layers use #input and #output neurons; activation and normalization layers use #neurons.
  - Profiling is one-time per hardware platform and needs no per-application profiling.
  
  — [Neurosurgeon §5.1](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **Algorithm 1, partition decision [V]** (transcribed from the PDF text):
  - Inputs: N layers $L_i$, data sizes $D_i$, regression models $f,g$, current datacenter load level $K$, uplink bandwidth $B$, uplink power $P_U$.
  - For each i: $TM_i\leftarrow f_{mobile}(L_i)$, $TC_i\leftarrow f_{cloud}(L_i,K)$, $PM_i\leftarrow g_{mobile}(L_i)$, $TU_i\leftarrow D_i/B$.
  - Latency target: $\arg\min_{j=1..N}\big(\sum_{i=1}^{j}TM_i+\sum_{k=j+1}^{N}TC_k+TU_j\big)$.
  - Energy target: $\arg\min_{j}\big(\sum_{i=1}^{j}TM_i\times PM_i+TU_j\times P_U\big)$.
  
  — [Neurosurgeon §5.2, Algorithm 1](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **Execution design [V]:** both the mobile and server sides "host complete DNN models, and partition points are enforced by" the runtime. There is exactly one partition point, and the final result is sent back to the mobile device. — [Neurosurgeon §5.3](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **Dynamics:**
  - Server load is obtained "by periodically pinging the server." As load rises, the chosen split moves from cloud-only to partitioned to mobile-only.
  - Under rising load, status-quo latency grows from 105 to 753 ms, while Neurosurgeon stays below 380 ms.
  - The paper also evaluates network variation using measured LTE traces.
  
  — [Neurosurgeon §6.4–6.5](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **Decision quality:** "On average, Neurosurgeon achieves within 98.5% of the optimal performance." Most selections are endpoints ("input" = all-cloud, "argmax" = all-mobile). Interior points (e.g., pool5, fc3) appear where per-layer data size shrinks. — [Neurosurgeon Table 4, Fig. 5](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)

#### Petals — Borzunov et al. (NeurIPS 2023; arXiv:2312.08361)
- **Bottleneck analysis [V]:**
  - Training an n-layer model on t tokens needs O(n) communication rounds; generating t tokens needs O(n·t) rounds, "making it more susceptible to network latency."
  - With a server-side KV cache, each round sends "activations for a single token, i.e. several kilobytes." Example: one 12288-dimensional FP16 embedding is 24 KiB.
  
  — [Petals §3.1–3.2](https://arxiv.org/abs/2312.08361)
- **Routing as described in the paper:** the client keeps per-stage heaps of servers ordered by measured network latency. It "runs a beam-search-like procedure to find a sequence of servers that results in the least total inference time under our performance model." No equation is given. — [Petals §3.2](https://arxiv.org/abs/2312.08361)
- **Routing as implemented [V-code]:** a Dijkstra shortest path over a graph with these edges:
  - client → first server: $\min(\mathrm{RTT}/2,5\,\mathrm{s})+0.018\,\mathrm{s}$, where 0.018 s is commented "Serialization overhead (empirically measured)." A 10 s penalty is added if the server lacks cache space.
  - server → next server: RTT/2 + 0.018 s.
  - last server → client: RTT/2.
  - per block hosted on a server: $1/\mathrm{inference\_rps}$ (default 300 if unknown).
  - Unknown RTT defaults to 0.15 s. The log prints expected speed as 1/path cost in steps/s.
  - Equivalently: $T_{route}=\sum_{\text{hops}}(\mathrm{RTT}/2+o)+\sum_{\text{blocks}}1/\mathrm{rps}_{server}$, with $o=18$ ms. (This formula is a direct transcription of the code; it is not stated in the paper.)
  
  — [petals/client/routing/sequence_manager.py](https://github.com/bigscience-workshop/petals/blob/main/src/petals/client/routing/sequence_manager.py)
- **Load balancing [V]:**
  - Each server measures network throughput and GPU throughput in tokens/s; "the minimum of these values becomes the overall server throughput."
  - Servers hold *consecutive* blocks. $t_i$ is the total throughput of servers holding block i. A server that can hold K of the L blocks picks $start=\arg\min_{i=1}^{L-K+1}\mathrm{sorted}([t_i,\dots,t_{i+K-1}])$, compared lexicographically (equation `eqn:load_balancing`), because "the overall throughput is the minimum of throughputs among model blocks."
  - A server rebalances only if the simulated throughput improves by at least p%, with p = 20%, since "each block replacement resets attention caches."
  - The greedy assignment reaches 90–100% of the optimal throughput in their computational experiments.
  
  — [Petals Appendix "Details of the server load balancing algorithms"](https://arxiv.org/abs/2312.08361)
- **Empirical:** with bandwidth and latency controlled via `tc qdisc`, "For inference, performance does not depend much on bandwidth or sequence length but degrades with higher latency." — [Petals §4](https://arxiv.org/abs/2312.08361)

#### Kafetzis, Khalili, Koutsopoulos (arXiv:2505.02533, May 2025; the arXiv source file is named `wiopt2025.tex`)
- **Scope:**
  - The model covers a *single* decoder layer. Blocks are the attention heads (each with its KV cache), `proj`, and `ffn`.
  - The decision is re-run every λ tokens (λ = 1 in the evaluation).
  - Evaluation is simulation-only, using a custom discrete-event Python simulator.
  
  — [Kafetzis et al. §III, §V](https://arxiv.org/abs/2505.02533)
- **State per interval τ [V]:** available memory $M_j(\tau)$; maximum compute $W_j$ in FLOP/s; available compute $C_j(\tau)\le W_j$ "due to concurrent background processes"; and link bandwidths $R_{j,k}(\tau)$ in bytes/s. All are assumed constant within an interval. — [Kafetzis et al. §III-B](https://arxiv.org/abs/2505.02533)
- **Eq. (1), memory [V]:** $\sum_{i\in\mathcal B}m_i(\tau)\,x_{ij}(\tau)\le M_j(\tau)$. — [§III-D](https://arxiv.org/abs/2505.02533)
- **Eq. (2), migration delay [V]:** $D^i_{mig}(j\to k,\tau)=\frac{m_i(\tau-1)}{R_{j,k}(\tau)}$, where $m_i$ includes the block's KV cache. — [§III-D](https://arxiv.org/abs/2505.02533)
- **Eqs. (3)–(4), communication [V]:** $D^i_{j\to k}(\tau)=\frac{W_{i\to proj}(\tau)}{R_{j,k}(\tau)}$ and $D^{proj}_{k\to\ell}(\tau)=\frac{W_{proj\to ffn}(\tau)}{R_{k,\ell}(\tau)}$. Transmissions sharing a link are serialized. — [§III-E](https://arxiv.org/abs/2505.02533)
- **Eq. (5), processing [V]:** $D_{ij}(\tau)=\frac{b_i(\tau)}{C_j(\tau)}$, where $b_i$ is in FLOPs. Co-located blocks are processed sequentially (their demands are summed). — [§III-E](https://arxiv.org/abs/2505.02533)
- **Eq. (6), total inference delay [V]:**
  $$D_T(\tau)=\max_{i\in\mathcal H}\{D^{in}_{in\to d(\tau,i)}(\tau)+D_{i,d(\tau,i)}(\tau)+D^{i}_{d(\tau,i)\to d(\tau,proj)}(\tau)\}+D^{proj}_{d(\tau,proj)\to d(\tau,ffn)}(\tau)$$
  — [§III-F](https://arxiv.org/abs/2505.02533)
- **Eq. (7) and objective [V]:**
  - Eq. (7): $D^{total}_{mig}(\tau)=\sum_{i\in\mathcal B}D^i_{mig}(d(\tau-1,i)\to d(\tau,i),\tau)$.
  - Objective (unnumbered): minimize $D_T(\tau)+D^{total}_{mig}(\tau)$ subject to Eq. (1). At τ = 1 there is no migration term. The policy is "myopic."
  
  — [§III-G](https://arxiv.org/abs/2505.02533)
- **Heuristic score (unnumbered) [V]:** $\mathcal S(i,j,\tau)=\max\{m_i(\tau)/M_j(\tau),\ b_i(\tau)/C_j(\tau),\ \mathrm{CommFactor}(i,j,\tau)\}$. A device is feasible if $\mathcal S\le1$. CommFactor is only described as approximating data-transfer time. — [§IV-A](https://arxiv.org/abs/2505.02533)
- **Table I [V]** (per-step resource formulas; b = bytes per parameter, d = D/h):

  | Block | Memory | Compute (FLOPs) |
  |---|---|---|
  | Attention head | $3L_\tau db+3Ddb$ | $3L_\tau Dd+L_\tau^2d$ |
  | K/V cache | $\tau Db$ | — |
  | proj | $L_\tau Db$ | $L_\tau D^2$ |
  | FFN | $4L_\tau Db$ | $8L_\tau D^2$ |

  — [§V-B](https://arxiv.org/abs/2505.02533)
- **Results (simulated):** within 15–20% of an exact solver on 3–5 devices; up to 9–10× faster than EdgeShard and Galaxy on 25 devices with N = 1000 generated tokens. Simulated devices have 5–50 GFLOPS and links have 1–10 Gbps. — [§V](https://arxiv.org/abs/2505.02533)

### Inferences
- **EdgeShard Eq. (2)/(6) latency objective: fits NetSplit directly** (M = 2, contiguous cut, re-run between requests). Specialized [R]:
  $$T(k)=\sum_{i<k}t^{i,0}_{comp}+\sum_{i\ge k}t^{i,1}_{comp}+\mathbb 1[0<k<28]\,\frac{O_{k-1}}{B_{0,1}}+t_{ret}$$
  - Over T(k), it adds per-layer (rather than per-GPU-constant) times, a handoff that scales with emulated bandwidth, and EdgeShard's return term for the sampled token.
  - It lacks a latency term α, so it would not respond to NetSplit's emulated delay unless one is added.
- **EdgeShard Eqs. (9)–(11): do not fit.** They require pipelining with several items in flight. They are useful only as a "what-if pipelined" contrast.
- **EdgeShard Eq. (5): fits** as a feasibility constraint.
- **Neurosurgeon Algorithm 1 is the closest structural match to NetSplit**: two devices, a single cut, re-decided per query. Specialized [R]: $\hat k=\arg\min_k\big(\sum_{i<k}TM_i+\sum_{i\ge k}TC_i(K)+TU_k\big)$.
  - It adds (a) a load-dependent prediction $f(L_i,K)$ for the contended side, (b) regression-based per-layer prediction, and (c) the "both sides hold the full model" design, which makes changing k free.
  - Unlike CNNs, a transformer has a constant hidden-state size at every cut, so $TU_k$ does not vary across interior k.
- **Petals routing cost: fits** (a sequential chain). It adds the explicit per-hop latency term (RTT/2) plus a fixed per-message overhead (18 ms in their stack) — exactly the α term that the draft h lacks. Its per-block $1/\mathrm{rps}$ term is the same idea as per-layer time.
  - Petals' max–min load balancing does not fit a single request on two GPUs.
  - Its p = 20% hysteresis rule does fit NetSplit's controller (see Q5).
- **Kafetzis et al.:**
  - Eq. (5) with $C_j(\tau)$ fits contention modeling: per-layer time scales as $W_g/C_g(\tau)$.
  - Eqs. (2)/(7) plus the "inference + migration" objective fit between-request switching if weights would have to move.
  - Eq. (6)'s max over parallel heads does not fit layer-level splitting.
  - Its FLOPs/(FLOP/s) processing model misfits NetSplit's memory-bound decode (see Q4).
- **The draft model always picks an endpoint [R].** For $0<k<28$, $T(k)=28t_1+k(t_0-t_1)+h$ is affine in k, so its interior minimum is at k = 1 or k = 27.
  - $T(27)-T(28)=t_1-t_0+h>0$ whenever $t_0<t_1$; symmetrically, $T(1)-T(0)=t_0-t_1+h>0$ whenever $t_1<t_0$.
  - So under the draft model — or any additive sequential model with uniform per-layer costs, including EdgeShard Eq. (2) — the latency-optimal choice is always $k\in\{0,28\}$ unless memory forbids it.
  - An interior k can only win with (i) a memory limit, (ii) layer-dependent cost ratios or cut-dependent transfer sizes (Neurosurgeon's CNN case), or (iii) a pipelined/throughput objective.
  - This is consistent with EdgeShard's two-device baseline collapsing to local execution, and with Neurosurgeon's mostly-endpoint choices.
- **Return path [R]:** EdgeShard ($t^{N-1,j,0}_{comm}$) and Petals (server → client RTT/2) both charge a per-step return transfer. If NetSplit sends the sampled token from GPU 1 back to GPU 0 over the emulated path, each decode step pays two traversals (roughly 2α).

### Gaps
- I did not access the IEEE IoT-J 2025 version of EdgeShard (paywalled), so its equation and section numbers may differ from arXiv v1.
- The Petals paper gives no routing equation. The code I read is the current `main` branch and may differ from the 2023 implementation.
- Neurosurgeon's text does not state how $K$ enters $f_{cloud}$, and it reports no per-layer regression error.
- Kafetzis et al. never define CommFactor. The venue (WiOpt 2025?) is inferred only from the source file name.

---

## Q2. How do sequential latency formulations differ from pipelined throughput formulations, and when does each apply?

### Takeaway
- **Sequential** formulations sum stage compute and every cut's transfer. They apply when one request (or one micro-batch) is in flight and stages take turns being idle.
- **Pipelined** formulations score a partition by its *period*: the max over stages of compute (and of communication, if overlapped). Throughput is 1/period, and balanced stages are rewarded.
- Two formulations link them:
  - the **pipeline makespan**, Σ stage times + (m−1) × slowest stage (LLM-PQ; GPipe's bubble analysis);
  - the **M/D/1 waiting time** under Poisson arrivals, $D_s+\lambda D_m^2/(2(1-\lambda D_m))$ (AlpaServe, DistServe).
- NetSplit (one request at a time, no micro-batching) is squarely in the sequential regime.

### Cited Findings
- **EdgeShard** uses the sequential sum (Eq. 2) for a single user and the pipelined max (Eqs. 9–11) for micro-batched throughput. It notes that autoregressive decoding causes bubbles: "The computation of the current token cannot start until it gets the previously generated token." — [EdgeShard §III, §IV-B](https://arxiv.org/abs/2405.14371)
- **EdgePipe** (arXiv:2110.14895, 2021) [V]:
  - Eq. (1): $T_{comm}(u,v,P_j)=P_j/b_{u,v}$.
  - Assumes "computation time and communication time are perfectly overlapped."
  - Eq. (2): $T_{period}(l,u,v,P_j)=\max\{T_{comp}(l,u),\,T_{comm}(u,v,P_j)\}$. Maximal throughput means minimizing $T_{opt}$, the largest $T_{period}$.
  - Eq. (3): $h(j,\mathbb S',v)=\min_{0\le i<j\le L,\ u,v\in\mathbb D\setminus\mathbb S}\max\{h(i,\mathbb S,u),\,T_{comm}(u,v,P_j),\,T_{comp}(\{i\to j\},u)\}$.
  
  — [EdgePipe §3.3](https://arxiv.org/abs/2110.14895)
- **PipeDream** (Harlap, Narayanan et al., arXiv:1806.03377, 2018; later SOSP 2019) [V]:
  - Profiles per layer: $T_l$ (forward+backward compute), $a_l$ (output activation size), $w_l$ (parameters).
  - $C_l$ = time to send activations from layer l to l+1, estimated as data / bandwidth. Data-parallel weight-sync traffic is $4(m-1)|w_l|/m$, which gives $W^m_l$.
  - Stage time: $T(i\to j,m)=\frac1m\max\big(\sum_{l=i}^jT_l,\ \sum_{l=i}^jW^m_l\big)$.
  - DP: $A(j,m)=\min_{1\le i<j}\min_{1\le m'<m}\max\{A(i,m-m'),\,2C_i,\,T(i+1\to j,m')\}$. The factor 2 covers activations plus gradients in training.
  - "Maximizing throughput... equivalent to minimizing the time taken by the slowest stage."
  
  — [PipeDream §3.2 "Partitioning Layers Across Machines"](https://arxiv.org/abs/1806.03377)
- **GPipe** (arXiv:1811.06965, 2018) [V]: the bubble overhead is $O(\frac{K-1}{M+K-1})$ for K partitions and M micro-batches, and is "negligible when $M\ge4\times K$." — [GPipe Sec. 2](https://arxiv.org/abs/1811.06965)
- **AlpaServe** (arXiv:2302.11665, OSDI 2023) [V]:
  - For inference only (no backward pass), it minimizes the maximal stage latency: $F(s,k)=\min_{1\le i\le k}\{\max\{F(s-1,i-1),\ \mathit{latency}(i,k)\}\}$, with *profiled* stage latency. — [AlpaServe §4.1](https://arxiv.org/abs/2302.11665)
  - Queueing analysis (M/D/1 with deterministic service): $L_Q=\frac{\lambda_0D}{2(1-\lambda_0D)}$ and $W=D+\frac{\lambda_0D^2}{2(1-\lambda_0D)}$.
  - For a pipeline, $W_{pipeline}=D_s+\frac{\lambda D_m^2}{2(1-\lambda D_m)}$, where $D_s$ is single-input latency and $D_m$ is the maximum stage latency. With no model-parallel overhead, $D_s=2D_m=D$.
  
  — [AlpaServe §3.4](https://arxiv.org/abs/2302.11665)
- **DistServe** (arXiv:2401.09670, 2024) [V]:
  - Eq. (1): $Avg\_TTFT=D+\frac{RD^2}{2(1-RD)}$.
  - Eq. (2), 2-way inter-op (pipeline) parallelism: $Avg\_TTFT_{inter}=D_s+\frac{RD_m^2}{2(1-RD_m)}=D+\frac{RD^2}{4(2-RD)}$, assuming $D\approx D_s\approx2D_m$ "due to negligible inter-layer activation communication."
  - Eq. (3), intra-op parallelism with speedup $1<K<2$: $\frac DK+\frac{RD^2}{2K(K-RD)}$.
  
  — [DistServe §3.1](https://arxiv.org/abs/2401.09670)
- **LLM-PQ** (arXiv:2403.01136, 2024) [V]:
  - **Eq. (4), objective:**
    $$\min_{\mathbb Z}\ \big(\lceil\tfrac B\eta-1\rceil T^{pre}_{max}+\lceil\tfrac B\xi-1\rceil(n-1)T^{dec}_{max}+T_{pre}+T_{dec}\big)+\theta\sum z_{i,j,b}\,\omega_{i,b}$$
  - Constraints:
    - Eq. (5): $T^{pre}_{max}\ge T_{pre,j}=\sum_i\sum_b z_{i,j,b}\,l^{s,0}_{i,j,b}$.
    - Eq. (6): $T^{dec}_{max}\ge T_{dec,j}=\sum_i\sum_b z_{i,j,b}\,l^{s,n/2}_{i,j,b}$.
    - Eq. (7), asynchronous communication: $T^{pre}_{max}\ge P_{pre}/f_j$ and $T^{dec}_{max}\ge P_{dec}/f_j$.
    - Eq. (8): $T_{pre}=\sum_jT_{pre,j}$ and $T_{dec}=\sum_jT_{dec,j}$.
    - Eqs. (12)–(13), memory: $\sum_i\sum_bz_{i,j,b}M^{s+n}_{i,b}\le M_j$, plus $M_{emb}$ on device 1.
  - Symbols: B = global batch; η, ξ = prefill/decode micro-batch sizes; n = tokens to generate; $f_j$ = bandwidth to the next device.
  - Decode cost is evaluated at past length n/2 "since decode cost increases linearly with each additional token."
  
  — [LLM-PQ §"Optimizer"](https://arxiv.org/abs/2403.01136)
- **HexGen** (arXiv:2311.11514, ICML 2024) [V]:
  - The per-pipeline cost is a *sequential sum*: $C^i_{comp}+C^i_{comm}=\sum_{j=1}^{S_i}C^{i,j}_{comp}+\sum_{j=1}^{S_i}C^{i,j}_{comm\text{-}tp}+\sum_{j=1}^{S_i-1}C^{i,j}_{comm\text{-}pp}$, subject to per-GPU memory (Eq. `eq:e2e_cost`).
  - The global objective is $\sigma^*=\arg\max_{\sigma}\mathbb E_{T\sim\mathcal P}[\mathrm{SLO}(C_{comm}(\sigma)+C_{comp}(\sigma))]$ subject to $C^d_{mem}(\sigma)\le M_d$.
  - The DP over GPU-type count vectors is $DP[j;\tau]=\min\{DP[j-1;\tau-\tau_ke_k]+C^{i,j}_{comp}+C^{i,j}_{comm}\}$.
  
  — [HexGen §"Optimizing the Layout of a Pipeline"](https://arxiv.org/abs/2311.11514)
- **Helix** (arXiv:2406.01566, ASPLOS 2025) [V] evaluates throughput as a **max-flow**:
  - Each node's internal edge capacity is "the minimum of the node's compute and network throughput" (profiled, in tokens/s).
  - Coordinator ↔ node edges have capacity = bandwidth / token size ("a few bytes"). Node → node edges have capacity = bandwidth / activation size ("tens of kilobytes").
  - The MILP places contiguous layers $[s_i,e_i)$ with $e_i=s_i+\sum_j j\,b_i^j$, plus flow conservation.
  - Constraint-3: $\sum_uf_{ui}\le\sum_{j=1}^k b^j_iT_j$, where $T_j$ is the profiled tokens/s when a node holds j layers. Constraint-5: $f_{i,j}\le d_{i,j}S_{i,j}$.
  - The objective is $\max\sum_if_{source,i}$.
  - Helix calls the common "weakest stage" metric (Petals/SWARM), $\min_i\sum_j\mathrm{capacity}(j)\cdot1_{i\in\Psi(j)}$, sub-optimal for heterogeneous clusters.
  
  — [Helix §4.1, §4.3–4.4](https://arxiv.org/abs/2406.01566)
- **Galaxy** (arXiv:2405.17245, 2024) [V] prices tensor-parallel blocks *within* a layer by their straggler, then sums the blocks:
  - Eq. (4): $\mathcal L(\mathrm{MHA},\mathcal A)=\max_dL(\mathrm{MHA},\mathcal A_d,d)$, and likewise for MLP and the connective block.
  - Eq. (5): $\min(\mathcal L_{MHA}+\mathcal L_{MLP}+\mathcal L_{CON})$ subject to $l\cdot(M_{att}\frac{a_d}{\sum\mathcal A}+M_{mlp}\frac{b_d}{\sum\mathcal B})<\mathrm{Budget}_d$.
  
  — [Galaxy §III-C](https://arxiv.org/abs/2405.17245)
- **SpotServe** (arXiv:2311.15566, ASPLOS 2024) [V]:
  - The controller picks $C_{t+1}=\arg\min_{C\mid\phi(C)\ge\alpha_t}l_{req}(C)$: minimum latency, subject to throughput at least the arrival rate observed over a recent window (e.g., 30 s).
  - Reconfiguration must satisfy $T_{mig}<l_{exe}(S_t\mid C_t)$.
  
  — [SpotServe §3.2, §4.1](https://arxiv.org/abs/2311.15566)

### Inferences
- **When each formulation applies [R]:**
  - **Sequential sum:** one work item in flight. This is NetSplit's regime; here minimizing latency and maximizing throughput are the same objective (throughput = 1/T).
  - **Bottleneck max:** requires at least two independent items in flight (micro-batches, concurrent requests, or sequences) and assumes compute/communication overlap (EdgePipe, EdgeShard).
  - **Makespan:** with a single micro-batch (m = 1), LLM-PQ's Eq. (4) collapses to $T_{pre}+T_{dec}$, i.e., the sequential sum. It is the right tool if the team ever adds micro-batching.
  - **M/D/1:** use when requests arrive stochastically. NetSplit's non-pipelined design keeps both GPUs busy for the whole service time S(k), so $D_m=D_s=S(k)$ and $W(k)=S(k)+\frac{\lambda S(k)^2}{2(1-\lambda S(k))}$. This ranks k the same way as S(k) does but predicts the blow-up near saturation. Pipelining would give $D_m<D_s$ and less queueing (AlpaServe's argument).
- **The bottleneck model behaves very differently [R].** $P(k)=\max(k t_0,(28-k)t_1,h)$ is minimized near $k^*=28t_1/(t_0+t_1)$: an interior split that shifts toward the uncontended GPU as contention grows. This is the opposite of the sequential model's endpoint behavior (Q1). It is a good *contrast curve* in the evaluation, labeled "if NetSplit pipelined two requests," but not a predictor of NetSplit's measured latency.
- **Candidate equations for NetSplit's evaluation [R].**
  - Notation: N = 28. $t^{dec}_{g,i}(L)$ = time of layer i on GPU g at context length L. $S_{dec}=6144\,b$ bytes and $S_{pre}=6144\,b\,s_{in}$ bytes are the handoff sizes. α, β are handoff latency and bandwidth. $\mathbb 1_k=\mathbb 1[0<k<N]$. $c_{head,g}$ = LM-head time on the GPU that runs the last stage. $\sigma_g$ = contention slowdown factor of GPU g.

| Label | Formula (NetSplit notation) | Source family | Fits 2-GPU, sequential, between-request? | Adds over $T(k)=kt_0+(28-k)t_1+h$ |
|---|---|---|---|---|
| M0 | $kt_0+(N-k)t_1+\mathbb 1_kh$ | team draft | yes | baseline |
| M1 | $\sum_{i<k}t_{0,i}+\sum_{i\ge k}t_{1,i}+\mathbb 1_k(S/B+t_{ret})$ | EdgeShard Eqs. 2/6; Neurosurgeon Alg. 1 | yes | per-layer/endpoint effects (embedding, LM head), bandwidth-scaled handoff, return trip |
| M2 | $T_{req}=\big[\sum_{i<k}t^{pre}_{0,i}+\sum_{i\ge k}t^{pre}_{1,i}+\mathbb 1_k(\alpha+S_{pre}/\beta)\big]+\sum_{j=1}^{s_{out}}\big[\sum_{i<k}t^{dec}_{0,i}(s_{in}+j)+\sum_{i\ge k}t^{dec}_{1,i}(s_{in}+j)+\mathbb 1_k(\alpha+S_{dec}/\beta)\big]$ | HexGen `eq:comm_pp` + SpotServe Eq. 1 | yes (**primary alternative**) | separates delay (α) from bandwidth (β), prefill from decode, and TTFT from per-token time |
| M3 | $t^{dec}_g\approx W_\ell/m_g+F_\ell/c_g$ (HexGen), $\max(W_\ell/m_g,F_\ell/c_g)$ (roofline), or $C_{4,g}+C_{5,g}L$ (DistServe/LLM-PQ fit) | HexGen, roofline, DistServe, LLM-PQ | yes, as a sub-model for $t_0,t_1$ | predicts t from hardware specs/contention; context dependence |
| M4 | $t_g(\tau)=\sigma_g(\tau)\,t_g^{iso}$, with $\sigma_g=W_g/C_g(\tau)$ or a measured load map $f(\cdot,K)$ | Kafetzis Eq. 5; Neurosurgeon $f_{cloud}(L_i,K)$; Petals re-measurement | yes | time-varying contention; online re-estimation |
| M5 | choose $k'$ to minimize $\hat n\,T(k')+C_{mig}(k\to k')$, with hysteresis $T(k')\le(1-p)T(k)$ | Kafetzis Eqs. 2, 7 + objective; Petals p = 20%; SpotServe $T_{mig}<l_{exe}$ | yes | switching cost and controller stability |
| M6 | $n_gW_\ell+n_gL_{max}b\cdot2048+\mathbb 1[\text{head on }g]\cdot933.5\,\mathrm{MB}+\mathrm{ws}\le M_g(\tau)$ | EdgeShard Eq. 5; HexGen `eq:mem`; LLM-PQ Eqs. 12–13; Kafetzis Eq. 1 | yes (constraint) | the only mechanism (in sequential mode) that can make an interior k optimal |
| M7 | $P(k)=\max(\sum_{i<k}t_{0,i},\sum_{i\ge k}t_{1,i},\alpha+S/\beta)$; throughput $=1/P$ | EdgeShard Eqs. 9–11; EdgePipe Eqs. 2–3; PipeDream; AlpaServe $F(s,k)$ | **no** (needs ≥2 items in flight) | "what-if pipelined" contrast; interior balanced $k^*$ |
| M8 | $\sum_{\text{stages}}+(m-1)\max_{\text{stage}}$ | LLM-PQ Eq. 4; GPipe bubble | reduces to M1 at m = 1 | size of the micro-batching opportunity |
| M9 | $W(k)=D_s+\frac{\lambda D_m^2}{2(1-\lambda D_m)}$, with $D_m=D_s=S(k)$ | AlpaServe §3.4; DistServe Eqs. 1–3 | yes, if requests arrive stochastically | latency under load / queueing |
| M10 | $\Theta(k)=\min(1/T_{comp}(k),\ \beta/S_{dec})$ tokens/s | Petals min(GPU, network); Helix capacities | partially | bandwidth-saturation bound; rarely binding at 6 KB/token |

- **Ranking for NetSplit [R]:**
  - M2 is the most meaningful replacement for M0, because it directly exposes both emulated-network knobs and the prefill/decode split.
  - M4 and M3 are the natural ways to model the contention scenario.
  - M6 matters only if a co-tenant shrinks the memory available to NetSplit.
  - M7 and M8 are contrasts, not predictors. M9 is for arrival-rate experiments.
  - M10 binds only under severe throttling: 6,144 B per token at 10 Mbit/s still supports ≈203 handoffs/s, and ≈20/s at 1 Mbit/s.

### Gaps
- I found no paper that models exactly a single-machine, two-GPU, *non-pipelined* split with an emulated network on the activation handoff. The closest are Neurosurgeon (two devices, one cut), EdgeShard's two-device baseline, and Petals' tc-emulated experiments.
- AlpaServe's $\mathit{latency}(i,k)$ is profiled and has no closed form. GPipe's bubble formula comes from training.

---

## Q3. How do papers model inter-device communication (alpha–beta/Hockney), activation size at a cut point, and per-device memory constraints (weights + KV cache)?

### Takeaway
- **Communication:** most partitioners use a bandwidth-only model (bytes / bandwidth): EdgeShard, EdgePipe, Neurosurgeon, PipeDream, LLM-PQ, Kafetzis, and Helix's capacities.
  - HexGen is the clearest LLM example of the full Hockney α–β form, with separate prefill (one transfer of $b\,s_{in}H\,B_{type}$ bytes) and decode ($s_{out}$ transfers of $b\,H\,B_{type}$ bytes each) terms.
  - Petals' router charges RTT/2 plus 18 ms per hop.
  - Petals finds empirically that inference is latency-sensitive, not bandwidth-sensitive.
- **Activation at a cut:** for a transformer, the activation at any cut is one hidden vector per token, so its size does not depend on where the cut is.
- **Memory:** constraints are weights + KV cache reserved for the maximum sequence length + activation workspace (HexGen, LLM-PQ), or profiled per-layer requirements (EdgeShard), with KV growing token by token (Kafetzis).

### Cited Findings
- **Hockney model:**
  - $T(m)=\alpha+m\beta$, where α is network latency and β is the reciprocal of bandwidth; "an adequate election of these parameters is essential." — [Rico-Gallego et al., ACM Computing Surveys 2019](https://dl.acm.org/doi/fullHtml/10.1145/3284358)
  - The original is Hockney's 1994 paper in Parallel Computing 20(3). — [ACM DL](https://dl.acm.org/doi/10.1016/S0167-8191%2806%2980021-9)
  - Equivalent form $t_{i,j}(m)=L_{i,j}+m/B_{i,j}$; when latency is negligible, the "linear divisible" model is $m/B_{i,j}$. Parameters must be benchmarked through the whole middleware stack, and "round-trip time has a huge impact on the bandwidth." — [Legrand, Parallel Algorithms lecture notes](https://polaris.imag.fr/arnaud.legrand/teaching/2011/PC_02_parallel_algorithms.pdf)
  - Example fit from the original COMMS1 data (Meiko CS-2, 1994): startup = 99.071 µs, $r_\infty$ = 38.030 MB/s, $n_{1/2}$ = 3767.7 B. — [netlib PARKBENCH COMMS1 data](https://netlib.org/parkbench/gbis/benchmark_results/COMMS1/MEIKO/CS-2_23.MAR.94_TIME)
- **HexGen pipeline-parallel communication (`eq:comm_pp`) [V]:**
  $$C^{i,j}_{comm\text{-}pp}=\min_{d\in\mathbf d_{i,j},d'\in\mathbf d_{i,j+1}}\Big(\alpha_{d,d'}+\frac{b_ts^{in}_tHB_{type}}{\beta_{d,d'}}\Big)+\min_{d,d'}\Big(\alpha_{d,d'}+\frac{b_tHB_{type}}{\beta_{d,d'}}\Big)\cdot s^{out}_t$$
  The first term is the prefill transfer and the second the per-token decode transfers, using "the fastest link between these two stages." — [HexGen Appendix "Modeling the Generative Inference Cost"](https://arxiv.org/abs/2311.11514)
- **HexGen tensor-parallel communication (`eq:comm_tp`) [V]:**
  $$\max_d\sum_{d'\ne d}\Big(\alpha_{d,d'}+\frac{b_ts^{in}_tHB_{type}}{|\mathbf d_{i,j}|\beta_{d,d'}}\Big)\cdot4l_{i,j}+\max_d\sum_{d'\ne d}\Big(\alpha_{d,d'}+\frac{b_tHB_{type}}{|\mathbf d_{i,j}|\beta_{d,d'}}\Big)\cdot4s^{out}_tl_{i,j}$$
  This is zero when a stage uses one GPU. — [HexGen Appendix](https://arxiv.org/abs/2311.11514)
- **HexGen memory (`eq:mem`) [V]:**
  $$C^d_{mem}=\Big(\frac{12H^2B_{type}}{|\mathbf d_{i,j}|}+\frac{2b_t(s^{in}_t+s^{out}_t)HB_{type}}{|\mathbf d_{i,j}|}\Big)\times l_{i,j}+4b_t(s^{in}_t+s^{out}_t)HB_{type}$$
  The terms are parameters, KV for each layer, and 4 reusable activation buffers. — [HexGen Appendix](https://arxiv.org/abs/2311.11514)
- **EdgeShard:** communication is $O_{i-1}/B_{k,j}$ with no α term (Eq. 1). Memory uses profiled per-layer $Req_i$ (Eqs. 5, 12). — [EdgeShard §IV](https://arxiv.org/abs/2405.14371)
- **EdgePipe:** $T_{comm}=P_j/b_{u,v}$ (Eq. 1). — [EdgePipe §3.3](https://arxiv.org/abs/2110.14895)
- **Neurosurgeon:** $TU_i=D_i/B$. For CNNs, per-layer output data size varies sharply (it grows after convolutions and shrinks after pooling), which is why interior cuts can win. — [Neurosurgeon §4.2, §5.2](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **PipeDream:** communication consists of GPU→CPU, network, and CPU→GPU steps, and is estimated as "the amount of data that needs to be transferred divided by the network bandwidth." — [PipeDream §3.2](https://arxiv.org/abs/1806.03377)
- **LLM-PQ communication [V]:** $P_{pre}/f_j$ and $P_{dec}/f_j$ (Eq. 7). — [LLM-PQ §Optimizer](https://arxiv.org/abs/2403.01136)
- **LLM-PQ memory [V]:**
  - Decoder-layer weights: $(4h_1^2+2h_1h_2)\times\frac{4\cdot bit}{32}+6h_1$ bytes (or $+4h_1$ for RMSNorm).
  - Embeddings and LM head: $(vocab_s d_t+d_ph_1+2h_1d_t+vocab_s d_t)\times2$.
  - KV cache, reserved for maximum length: $2\,v(s+n)h_1\times\frac{4\cdot bit_{kv}}{32}$.
  - Plus worst-case peak temporary memory.
  
  — [LLM-PQ §Cost Model](https://arxiv.org/abs/2403.01136)
- **Kafetzis et al.:**
  - Communication and migration are bytes / $R_{j,k}(\tau)$ (Eqs. 2–4).
  - KV memory grows as $\tau Db$ (Table I).
  - Memory capacity $M_j(\tau)$ varies over time (Eq. 1).
  
  — [Kafetzis et al. §III, §V-B](https://arxiv.org/abs/2505.02533)
- **Helix:** link capacity = bandwidth / bytes per token. Tokens are "a few bytes" and activations "tens of kilobytes." Helix uses the profiled *average* bandwidth. — [Helix §4.3](https://arxiv.org/abs/2406.01566)
- **Petals:**
  - Per-step transfer is "several kilobytes."
  - Dynamic blockwise quantization of hidden states "halves the bandwidth requirements."
  - The KV cache of a 2048-token GPT-3/OPT-175B sequence takes 9.6 GB in FP16.
  - Inference "degrades with higher latency" but depends little on bandwidth.
  
  — [Petals §3.1, §3.5, §4](https://arxiv.org/abs/2312.08361)
- **EdgeShard's testbed** varies both bandwidth and latency with Linux tc, even though its model (Eq. 1) contains no latency term. — [EdgeShard §V-A](https://arxiv.org/abs/2405.14371)

### Inferences
- **NetSplit handoff [R]:** $h=\mathbb 1[0<k<28]\,(\alpha+S/\beta)$.
  - $S_{dec}=6{,}144\,b$ bytes per decode step and $S_{pre}=6{,}144\,b\,s_{in}$ bytes for prefill. Neither depends on k, unlike CNN cut points.
  - Worked numbers:

    | Bandwidth | Decode handoff | 512-token prefill handoff |
    |---|---|---|
    | 100 Mbit/s | α + 0.49 ms | α + 252 ms |
    | 1 Gbit/s | α + 0.049 ms | α + 25 ms |
    | 10 Gbit/s | α + 0.005 ms | α + 2.5 ms |

  - So the emulated delay α dominates decode cost (consistent with Petals' latency sensitivity), while bandwidth dominates prefill. A single constant h conflates the two; HexGen's split form (M2 in Q2) separates them.
- **Return transfer [R]:** add $\alpha_{ret}+S_{tok}/\beta$ if the sampled token ID travels back over the same emulated path (EdgeShard's $t^{N-1,j,0}_{comm}$; Petals' server → client RTT/2).
- **Fitting α and β [R]:** fit them by least squares of measured handoff time against payload size (the COMMS1/Hockney method). Measure through NetSplit's actual copy path and emulator, not from nominal link specs, per Legrand's advice.
- **Per-GPU memory [R]:** $M_g(k)\approx n_g\cdot187.2\,\mathrm{MB}+n_g\,L_{max}\,b\cdot2{,}048\,\mathrm{B}+\mathbb 1[\text{embedding/LM head on }g]\cdot933.5\,\mathrm{MB}+\mathrm{workspace}$, with $n_0=k$ and $n_1=28-k$.
  - At 2,048 tokens the KV cache is 4 MiB per layer (112 MiB for all 28 layers), against 187 MB of weights per layer, so weights dominate.
  - HexGen's formulas misestimate Qwen2.5-1.5B: $12H^2$ = 28.3 M parameters vs 46.8 M actual (≈19.8 H², because of the SwiGLU FFN with intermediate size 8960). Its $2H$-per-token KV term assumes standard multi-head attention, so it overestimates Qwen's grouped-query KV cache by 6×. Use measured per-layer bytes instead.
  - The whole FP32 model is ≈6.2 GB, so memory constraints bind only if a co-tenant reduces the memory available to NetSplit. In that case a Kafetzis-style $M_g(\tau)$ can force an interior k.
- **Switching cost [R]:**
  - If each GPU holds only its own layers, moving the cut by Δ layers copies |Δ| × 187.2 MB (a Kafetzis Eq. 2-style $m/R$ cost). For example, at an *assumed* effective 25 GB/s GPU-to-GPU copy rate, that is ≈7.5 ms per layer.
  - If both GPUs hold full replicas (Neurosurgeon's design; ≈6.2 GB each), switching between requests is essentially free.
  - KV caches never migrate, because switching happens between requests.

### Gaps
- None of the LLM papers I read validates its communication sub-model in isolation; HexGen validates only total prefill/decode time.
- I did not read Hockney (1994) directly (paywalled); I relied on the ACM survey, lecture notes, and the netlib raw data.
- The effective PCIe/NVLink copy bandwidth on the team's machine is unknown.

---

## Q4. How do papers model per-layer compute cost for transformer prefill versus decode?

### Takeaway
There are two families:
- **Profiling-based:** per-layer, per-device tables or regressions — Neurosurgeon, Edgent, EdgeShard, Galaxy, Helix, LLM-PQ, Splitwise, Vidur.
- **Analytical:** FLOP and byte counts combined with hardware peaks or fitted coefficients — HexGen, DistServe, FlexGen, the roofline survey, Kafetzis.

The LLM papers agree on the physics:
- **Prefill** is compute-bound. Its cost is proportional to FLOPs, grows linearly with tokens, and grows quadratically with length for attention.
- **Small-batch decode** is memory-bound. Its cost is roughly weight bytes / memory bandwidth, plus a term linear in context length for reading the KV cache.
- **Request latency** = prefill + the sum of per-token decode steps.

### Cited Findings
- **DistServe Appendix A [V]:**
  - Symbols: h = hidden size, n = #heads, s = head size ($h=ns$), m = FFN intermediate size, B = batch size, $l_i$ = request lengths, $t=\sum l_i$, $t_2=\sum l_i^2$, b = FlashAttention block size.
  - Prefill GEMMs have arithmetic intensity O(t) and are compute-bound (on A100, compute-bound when AI > 156): $T_1=C_1(4th^2+2thm)$.
  - Prefill attention is memory-bound: $T_2=C_2\cdot\frac{3ht_2}{b}$.
  - $T_{Prefill}=C_1(4th^2+2thm)+C_2\frac{3ht_2}{b}+C_3$, where $C_3$ captures "other overheads like Python Runtime, system noise."
  - Decode GEMMs are memory-bound (total reads/writes $8Bh+4h^2+2hm+2Bm$): $T_3=C_4(4h^2+2hm)$. Decode attention: $T_4=C_5\cdot3ht$.
  - $T_{Decoding}=C_4(4h^2+2hm)+C_5\cdot3ht$. The constants are obtained via "profiling and interpolation."
  
  — [DistServe Appendix A](https://arxiv.org/abs/2401.09670)
- **HexGen computation cost (`eq:comp_i_j`) [V]:**
  $$C^{i,j}_{comp}=\max_{d\in\mathbf d_{i,j}}\Big(\frac{12H^2B_{type}s^{out}_t}{|\mathbf d_{i,j}|\,m_d}\Big)\,l_{i,j}+\max_{d}\Big(\frac{24b_t(s^{in}_t+s^{out}_t)H^2}{|\mathbf d_{i,j}|\,c_d}\Big)\,l_{i,j}$$
  - The first term is a memory scan: parameters are read $s^{out}$ times, at device memory bandwidth $m_d$. The second term is FLOPs at device peak $c_d$.
  - It explicitly ignores attention scanning and "other potential dynamic factors."
  
  — [HexGen Appendix](https://arxiv.org/abs/2311.11514)
- **LLM-PQ latency model [V]:**
  - Ridge example: a V100 has arithmetic intensity 139 (125 TFLOPS / 900 GB/s). Decode AI is 48 (OPT-175b) and 43 (OPT-30b) at batch 32 and prompt length 512; prefill AI is 9553 and 6354.
  - Prefill time is a regression on FLOP-related features v, s, vs, vs². Decode time is a regression on memory-access (MOPs) features v, v(t+s), (t+s).
  - These are fitted per decoder layer and per precision, by "interpolation among the sample points to obtain a linear regression model." Shard latency is the sum over its layers.
  
  — [LLM-PQ §Cost Model](https://arxiv.org/abs/2403.01136)
- **SpotServe [V]:**
  - Eq. (1): $l_{exe}(S_{out}|S_{in})=t_{exe}(S_{in})+\sum_{i=1}^{S_{out}}t_{exe}(S_{in}+i)$.
  - Eq. (2): $\approx t_{exe}(S_{in})+S_{out}\times t_{exe}(1)$.
  
  — [SpotServe §2.1](https://arxiv.org/abs/2311.15566)
- **FlexGen [V]:**
  - $T=T_{pre}\cdot l+T_{gen}\cdot(n-1)\cdot l$.
  - Assuming perfect overlap, $T_{pre}=\max(ctog^p,gtoc^p,dtoc^p,ctod^p,comp^p)$, with $comp^p=\frac{linear\_layer^p}{mm\_flops}+\frac{att^p}{bmm\_flops}$. $T_{gen}$ has the same form.
  
  — [FlexGen §4 and Appendix](https://arxiv.org/abs/2303.06865)
- **Roofline method** ("LLM Inference Unveiled," arXiv:2402.16363, 2024) [V]:
  - Plot peak OPS and peak memory bandwidth. Arithmetic intensity = OPs / bytes accessed; a layer's maximum performance is read off at its arithmetic intensity.
  - Llama-2-7b on an A6000 (sequence length 2048, batch 1), prefill: q/k/v/o projections have AI 1024 and the MLP projections 1215 (compute-bound); qk/sv matmuls have AI 114, softmax 1.25, norm 1.75, add 0.25 (memory-bound).
  
  — [LLM Inference Unveiled §2 "Roofline Model"](https://arxiv.org/abs/2402.16363)
- **Kafetzis:** processing time = FLOPs / available FLOP/s (Eq. 5), with the FLOP counts of Table I. — [Kafetzis et al.](https://arxiv.org/abs/2505.02533)
- **Neurosurgeon:** per-layer-type log/linear regressions (see Q1). — [Neurosurgeon §5.1](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **Edgent** (arXiv:1910.05316, 2019) [V]:
  - Per-layer-type regression models predict device latency $ED_j$ and server latency $ES_j$.
  - In a "static" bandwidth environment it uses the regressions; under fast-changing bandwidth, change-point detection maps the bandwidth state to a precomputed configuration.
  - "The curve of predicted latency and the measured latency is nearly overlapping."
  
  — [Edgent](https://arxiv.org/abs/1910.05316)
- **EdgeShard:** profiled per-layer, per-device time averaged over the prefill and decode token times. — [EdgeShard §III](https://arxiv.org/abs/2405.14371)
- **Galaxy:** a profiler runs inference on a calibration dataset on the physical devices to record runtime profiles. — [Galaxy §III-C](https://arxiv.org/abs/2405.17245)
- **Helix:** $T_j$ = profiled tokens/s when holding j layers. — [Helix §4.4](https://arxiv.org/abs/2406.01566)
- **Vidur** (arXiv:2405.05465, MLSys 2024) [V]:
  - Operators fall into three buckets: token-level, sequence-level (attention, which depends on request history), and communication.
  - Prefill and decode attention are profiled separately. During decode, "the MLP layer would take the same amount of compute irrespective of the number of input or output tokens processed previously."
  - Vidur collects limited data points and uses "small machine-learning models to interpolate the runtimes."
  
  — [Vidur §3](https://arxiv.org/abs/2405.05465)
- **Splitwise:** a "piece-wise linear performance model" built from profiles at various batch sizes, input sizes, and output sizes. — [Splitwise §5 "Methodology"](https://arxiv.org/abs/2311.18677)

### Inferences
- **NetSplit decode is memory-bound [R].** Batch-1 FP32 decode has arithmetic intensity ≈ 0.5 FLOP/B — two orders of magnitude below the ridge points quoted by LLM-PQ (139) and DistServe (156).
  - So per-layer decode time ≈ 187.2 MB / effective HBM bandwidth, plus a per-layer launch/framework overhead (a DistServe $C_3$-type term).
  - KV reads per layer per step are 2,048 B × L: 4 MiB at L = 2,048 (≈2% of the weight bytes) and 64 MiB at L = 32,768 (≈36%). Context dependence is therefore small for chat-length contexts. A DistServe/LLM-PQ-style $t^{dec}_g(L)=a_g+b_gL$ captures it.
- **The LM head should be an explicit term [R].** The tied LM-head matrix is 933.5 MB — about 5 layers' worth of weight traffic per decode step — and it runs on whichever GPU hosts the final stage. T(k) silently folds it into $t_1$ (or into $t_0$ when k = 28). It should be an explicit $c_{head,g}$ that moves with the last stage.
- **Prefill needs its own model [R]:** per layer, $t^{pre}_g(s)\approx c_g+d_gs+e_gs^2$ (LLM-PQ's features with v = 1; the shape of DistServe's $T_{Prefill}$). Its handoff $S_{pre}$ also grows with s.
- **Request level [R]:** $T_{req}(k)=T_{pre}(k,s_{in})+\sum_{i=1}^{s_{out}}T_{dec}(k,s_{in}+i)$ (SpotServe Eq. 1), or LLM-PQ's average-context shortcut $s_{out}\,T_{dec}(k,s_{in}+s_{out}/2)$.
- **Profiling vs analytical [R]:** profiling $t_0$, $t_1$ per GPU and per contention level (the EdgeShard/Neurosurgeon/Helix approach) is cheap and accurate for 2 GPUs × 28 identical layers. Analytical forms (roofline/HexGen) are mainly useful to *explain* how contention changes t, as a reduced effective bandwidth or FLOP rate.

### Gaps
- No source provides measured FP32 per-layer timings for Qwen2.5-1.5B.
- No source quantifies framework/launch overhead for small models run eagerly; DistServe only names it ($C_3$).
- DistServe does not report its fitted $C_1$–$C_5$ values.

---

## Q5. How do papers represent device heterogeneity or contention, and how do they validate cost-model accuracy?

### Takeaway
- **Heterogeneity** is represented either by per-device *measured profiles* (EdgeShard $t^{i,j}_{comp}$, EdgePipe $T_{comp}(l,u)$, Galaxy $\mathcal V_d$, Helix $T_j$, LLM-PQ $l_{i,j,b}$, Petals throughput) or by per-device *hardware constants* in analytical formulas (HexGen $c_d$, $m_d$, $\alpha_{d,d'}$, $\beta_{d,d'}$).
- **Contention** appears as:
  - time-varying available capacity $C_j(\tau)\le W_j$ (Kafetzis);
  - a load-level input to the server-side regression, $f_{cloud}(L_i,K)$ (Neurosurgeon);
  - periodic re-measurement (Petals).
- **Validation**, where reported, uses percentage error or MAPE of predicted vs measured latency:
  - Splitwise < 3% MAPE; LLM-PQ < 6%; Helix < 5%; Vidur < 9%; HexGen ≈2.7% (prefill) / 5.4% (decode), computed from its table; AlpaServe and DistServe < 2% SLO-attainment error.
  - Alternatively, decision quality: Neurosurgeon within 98.5% of optimal.
  - EdgeShard and Kafetzis report no cost-model accuracy.

### Cited Findings
- **Galaxy Eq. (6) [V]:** a device's computing capacity is $\mathcal V_d=\big(L(\mathrm{MHA},\sum\mathcal A,d)+L(\mathrm{MLP},\sum\mathcal B,d)\big)^{-1}$, used by the offline heterogeneity- and memory-aware workload planning. — [Galaxy §III-C](https://arxiv.org/abs/2405.17245)
- **HexGen:** per-device $c_d$ (FLOPS) and $m_d$ (memory bandwidth), and per-pair $\alpha_{d,d'}$, $\beta_{d,d'}$, inside the cost formulas. — [HexGen Appendix](https://arxiv.org/abs/2311.11514)
- **Kafetzis:** $C_j(\tau)\le W_j$ "due to concurrent background processes." The evaluation "inject[s] background tasks to emulate fluctuating compute load," and device capacities are drawn from log-normal distributions. — [Kafetzis et al. §III-B, §V](https://arxiv.org/abs/2505.02533)
- **Neurosurgeon:** $TC_i\leftarrow f_{cloud}(L_i,K)$, where K is the current datacenter load level, obtained by periodically pinging the server. — [Neurosurgeon §5.2, §6.5](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf)
- **Petals:** server throughput = min(network, GPU) in tokens/s, measured and announced to a DHT. Clients ping servers for RTT. Rebalancing happens only if throughput improves by at least p = 20%. — [Petals Appendix](https://arxiv.org/abs/2312.08361); [sequence_manager.py](https://github.com/bigscience-workshop/petals/blob/main/src/petals/client/routing/sequence_manager.py)
- **EdgeShard and Helix** profile once and treat the profile as static: EdgeShard's profiling "only needs to be done once"; Helix uses "a one-time profiling" with average bandwidth. — [EdgeShard §III](https://arxiv.org/abs/2405.14371); [Helix §4.3](https://arxiv.org/abs/2406.01566)
- **SpotServe** estimates the arrival rate over a short past window (≈30 s). Its offline profiler/cost model accounts for under-utilization effects (small batches, single input tokens, small communication volumes). — [SpotServe §3.2, §5](https://arxiv.org/abs/2311.15566)
- **Validation results:**
  - **Splitwise:** "mean absolute percentage error (MAPE) of less than 3% when evaluated with a 80:20 train:test dataset split." — [Splitwise §5 "Methodology"](https://arxiv.org/abs/2311.18677)
  - **LLM-PQ:** memory-model error "almost negligible"; latency-model average error "less than 6%." — [LLM-PQ §Evaluation "Fidelity of Cost Models"](https://arxiv.org/abs/2403.01136)
  - **Helix:** simulator decode-throughput average error "lower than 5%." — [Helix §6](https://arxiv.org/abs/2406.01566)
  - **Vidur:** request-level latency "under 9% error rate"; tail (P95) latency "with upto 3.33% error" on static workloads; "< 5% error" on dynamic workloads at 85% of capacity. — [Vidur §1, §5](https://arxiv.org/abs/2405.05465)
  - **AlpaServe and DistServe:** simulator-vs-real SLO-attainment error "less than 2% in all cases." — [AlpaServe §6](https://arxiv.org/abs/2302.11665); [DistServe §6](https://arxiv.org/abs/2401.09670)
  - **HexGen:** a table of benchmarked vs estimated prefill/decode times for TP/PP configurations (e.g., PP=8, 512/64 decode: 12.4 s measured vs 11.2 s estimated). From its 8 rows I computed a MAPE of **2.68%** for prefill (max 9.9%) and **5.44%** for decode (max 9.7%). — [HexGen Appendix, "Performance alignment" table](https://arxiv.org/abs/2311.11514)
  - **Decision quality:** Neurosurgeon within 98.5% of the optimal partition; Petals' greedy assignment at 90–100% of optimal; Kafetzis' heuristic within 15–20% of an exact solver. — [Neurosurgeon Table 4](https://www.jhauswald.com/assets/pubs/kang17neuro.pdf); [Petals Appendix](https://arxiv.org/abs/2312.08361); [Kafetzis et al. §V](https://arxiv.org/abs/2505.02533)
  - **Edgent:** only a qualitative statement that predicted and measured curves are "nearly overlapping." — [Edgent](https://arxiv.org/abs/1910.05316)

### Inferences
- **Contention for NetSplit [R]:** estimate a per-GPU slowdown factor $\sigma_g(\tau)=t_g(\tau)/t_g^{iso}$ online, e.g., as an exponential moving average of per-layer times observed during the previous request or a short probe. Then
  $$T(k;\tau)=\sigma_0(\tau)\sum_{i<k}t^{iso}_{0,i}+\sigma_1(\tau)\sum_{i\ge k}t^{iso}_{1,i}+h(\tau)$$
  - This is equivalent to Kafetzis' $W_g/C_g(\tau)$ scaling, and to Neurosurgeon's $f(L_i,K)$ with K taken from a load signal (e.g., the co-tenant's GPU utilization).
  - Because the model stays affine in k, contention only flips which endpoint wins (k = 0 vs k = 28, after accounting for the head term). Interior k requires the memory or pipelining mechanisms from Q1/Q2.
- **Controller rule [R]:** switch k → k' between requests only if
  $$\hat n_{out}\,\big(T(k)-T(k')\big)>C_{switch}(k\to k')\quad\text{and}\quad T(k')\le(1-p)\,T(k).$$
  The first condition follows SpotServe ($T_{mig}<l_{exe}$) and Kafetzis' "inference + migration" objective; the second is Petals' p (they use p = 0.2).
- **Validation plan for the team's comparison [R]:**
  1. **Prediction accuracy:** MAPE and P95 absolute percentage error of each candidate model's T(k) against measured per-token latency, over k ∈ {0,…,28} × contention levels × (delay, bandwidth) grid. Use a held-out split (Splitwise's 80:20), and report prefill and decode separately.
  2. **Decision quality:** regret $T(\hat k)/T(k^{oracle})-1$, analogous to Neurosurgeon's "% of optimal."
  3. **Controller stability:** number of switches and oscillations for different values of p.

### Gaps
- None of the four core papers studies GPU co-tenancy (time-slicing or MPS) specifically, and I found no source with a *validated* model of co-tenant slowdown.
- Neurosurgeon reports no accuracy or functional form for its load model; Kafetzis' contention model is only simulated.
- EdgeShard, Kafetzis, Galaxy, and Petals report no prediction-error metric for their cost models.
