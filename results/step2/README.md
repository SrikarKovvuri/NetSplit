# NetSplit Step 2: when should a split model move layers?

Qwen2.5-1.5B-Instruct (FP32, 28 layers) runs split across two A6000 GPUs on one
Insomnia node. Layers 0..k-1 sit on GPU 0, layers k..27 on GPU 1. Step 2 asks:
when conditions change, should the system move layers, and when?

## Two complementary studies

Step 2 has two parts that answer the question at different time scales. This
page is the **between-request** study; [migration/](migration/README.md) is the
**mid-request** study.

| | Between requests (this page) | Mid-request ([migration/](migration/README.md)) |
| --- | --- | --- |
| Question | Which split, and when to switch, as conditions change across requests | Should a long answer move layers while it is generating, given link speed and tokens left |
| Model | Qwen2.5-1.5B, FP32 | Qwen2.5-1.5B and 0.5B, bf16 |
| Workload | Batch 4, 64-token answers, 30-request runs | Batch 1, 512 or 2048-token answers |
| Slowdown | A second process time-slicing the GPU (mild, strong) | Calibrated delay on GPU A (1.5x, 2x, 3x), checked against Step 1's matmul injector |
| Network | 2-6 ms delay per crossing; moves over PCIe, plus one 2 Gbit/s case | Moves over native (191-255 Gbit/s), 10, 1 and 0.1 Gbit/s links |
| Also covers | Memory caps, 9 decision rules vs an offline oracle, 6 detectors | Break-even map (link speed x tokens left), live link re-measurement, launch floor |
| Code | `netsplit.step2` | `netsplit.migration` |

**Where they agree**

- **Cheap moves pay off.** Between requests, adaptive rules finished 3-10% faster than static-14. Within one request at 2-3x slowdown, moving was 15-23% faster than a fixed split.
- **Greedy moving is dangerous on slow links, and savings-based rules fix it.** Greedy lost 21-133% at 2 Gbit/s; naive lost 39-207% at 0.1 Gbit/s. In both studies the cost-aware rules stayed within 1% of never moving.
- **The move cost was measured independently and matches.** 7.6 ms per FP32 layer is about 25 GB/s. The bf16 native move path is 191 Gbit/s, about 24 GB/s.
- **Small slowdowns are hard to act on.** Mild time-slicing on GPU 0 barely changes stage times. A 1.5x per-layer delay at batch 1 is mostly hidden by the CPU kernel-launch floor (gains within ±3%).
- **Outputs never changed.** Every live run in both studies, including moves with KV cache mid-request, produced identical tokens.

**What each adds**

- **Between requests:** which rule to use. Forecast, lambda and break-even are within 0.7% of the oracle, and greedy blows up as moves get expensive. Also how to detect a change: CUSUM finds 97% in about 1.5 requests. Also that a shared GPU costs a fixed "touch" penalty, and how memory caps force moves.
- **Mid-request:** where the move/no-move boundary lies as tokens left x saved time per token versus copy time, measured down to 0.1 Gbit/s on two model sizes. The rule moves on the slowest link when enough tokens remain (0.5B, 3x, 2048 tokens: -7.3%). Re-measuring the link while generating wins when the link recovers (-11.2%) and avoids a 30 s copy when it drops. Its rule is the forecast rule with the horizon known exactly: the tokens left in the answer.
- **Shared limit:** neither controller sees the future. A slowdown that ends or moves to the other GPU right after a move costs extra: up to +5.3% mid-request at 1 Gbit/s.

## Short answer

- **Yes, move, and move fast.** On one node, moving a layer takes 7.6 ms
  (about 25 GB/s). Moving 6 layers off a strongly slowed GPU pays for itself
  in about a tenth of a request. Live, adaptive rules finished 30-request runs
  3-10% faster than a fixed 14/14 split.
- **Plain greedy is dangerous.** When moves are expensive (slow link), greedy
  was 21-133% slower live; break-even, forecast and hysteresis correctly stayed put.
- **Best rules overall:** forecast (5 requests) and the lambda rule, then
  break-even. They stay within about 1% of the offline oracle at the measured
  move cost and stop moving when moves get expensive.
- **Detection:** CUSUM finds 97% of slowdowns within about 1.5 requests. The
  draft "3 in a row above 1.2x" rule misses about 90% of simulated 5-50% slowdowns.
- **A shared GPU costs a fixed penalty just for being used** (time-slicing),
  so the best response is to stop using it entirely when memory allows.
- **Outputs never changed:** all live runs (every policy, every move, including
  moves mid-request with KV cache) produced identical tokens.

## Measurements (2 x RTX A6000, one Insomnia node, batch 4, 128-token prompts, 64 output tokens)

Profile job [14285354](profile/), 8 minutes. Correctness: splits 0, 8, 14, 20,
28 and two mid-generation move sequences match the unsplit model within
3.8e-6 with identical greedy tokens ([correctness.json](profile/correctness.json)).

| Condition | 14/14 split | best split allowed by a 20/20 cap | one GPU only |
| --- | --- | --- | --- |
| healthy | 18.7 ms/step | 18.6-18.7 (any) | 18.5 |
| GPU 0 strong | 36.1 | 29.7 (k=8) | 18.5 (k=0) |
| GPU 1 strong | 27.8 | 24.4 (k=20) | 18.7 (k=28) |
| GPU 0 or 1 mild | 20.5-20.8 | about the same | 18.4-18.7 |
| delay 2 ms per crossing | 21.1 | 20.7 (k=4-8) | 18.5 |
| delay 6 ms per crossing | 29.2 | 28.5 (k=4) | 18.6 |

- Healthy GPUs: every split costs the same; splitting adds only 0.2 ms per step.
- Contention (a second process sharing the GPU by time-slicing) adds a fixed
  wait for using that GPU at all plus a per-layer slowdown. Strong on GPU 0
  (where each step starts): about 10 ms per step fixed, 1.5x per layer.
  Strong on GPU 1: about 1 ms fixed, 1.9x per layer. Mild on either: about
  2 ms per step, little per-layer slowdown. See `figures/latency_vs_split.png`.
- Network delay alpha costs less than 2 alpha per step (2.6 ms at 2 ms, 10.7 ms
  at 6 ms): the host queues the next GPU's kernels while it waits.
- Migration: 7.6 ms per layer, linear (`figures/migration_cost.png`); 6 layers
  with their KV cache mid-request: 46 ms.

**Cost model accuracy** (leave one split out, 252 requests): the final model
predicts decode step time within 2.1% and request latency within 2.0% (mean
absolute error). The first model (constant overhead, delay charged at 2 alpha,
stage fits mixed across conditions) was off by 8.2%; the first live job used it.

## Simulation (fitted model as ground truth, 5 seeds, 9 scenario families)

Regret = extra time versus the offline oracle, as a percentage of the oracle's
time (`figures/regret_vs_migration_cost.png`, `figures/regret_by_scenario_x1.png`).

| Rule | move cost x1 (measured) | x10 | x100 | x1000 |
| --- | --- | --- | --- | --- |
| static-14 (never adapt) | 4.4% | 3.0% | 0.5% | 4.7% |
| greedy | 2.2% | 8.3% | 77% | 775% |
| petals-gate (20%) | 3.5% | 2.6% | 3.5% | 39% |
| myopic | 0.8% | 3.3% | 0.0% | 0.0% |
| forecast-w5 | 0.7% | 0.8% | 0.0% | 0.0% |
| lambda-0.5 | 0.7% | 1.4% | 0.0% | 0.0% |
| breakeven | 0.7% | 2.1% | 0.1% | 0.0% |
| hysteresis | 0.9% | 3.6% | 0.0% | 0.0% |
| randomized | 1.0% | 1.5% | 2.4% | 2.2% |

- At the measured move cost, adapting removes most of the loss of a fixed split.
- Greedy and the 20% gate react to tiny predicted gains and flap as moves get
  expensive. Savings-based rules learn to stop moving.
- Between about x10 and x30, every rule pays roughly 1-3%: slowdowns there
  last about as long as a move takes to pay off, so no rule can be sure.

**Detectors** (break-even rule, slowdowns of 5-50%, `figures/detectors.png`):

| Detector | changes found | mean delay | false alarms per 100 healthy requests | regret |
| --- | --- | --- | --- | --- |
| CUSUM | 97% | 1.5 requests | 2.1 | 0.09 s |
| raw (no filter) | n/a | n/a | n/a | 0.09 s |
| EWMA | n/a | n/a | n/a | 0.12 s |
| BOCPD | 58% (misses 5% shifts) | 2.0 | 0 | 0.15 s |
| run rule (3 above 1.2x) | 10% | 3.2 | 0 | 0.79 s |
| sliding median (1.2x) | 11% | 3.6 | 0 | 0.72 s |

Measurement noise is tiny (0.3% of stage time), so even unfiltered estimates
work. The draft 20% thresholds are the problem, not the noise. CUSUM's false
alarms rarely cause moves because the decision rules need savings to add up.

## Live runs (30 requests per run, same two GPUs)

Two live jobs on ins094: [first model](live-v1/) (job 14285356) and
[final model](live-v2/) (job 14285393), 23 and 22 minutes. Each cell is total
time versus never adapting (static-14), including move time; moves in brackets.
First model / final model. Static-14 repeated within 0.2-1.5% between jobs.

| Scenario | static-14 | greedy | forecast-w5 | breakeven | hysteresis |
| --- | --- | --- | --- | --- | --- |
| long slowdown (GPU 0 strong for 15 requests) | 54.4 s | -9.3% (3) / -9.6% (3) | -8.7% (3) / -10.1% (1) | -7.9% (3) / -10.0% (1) | -9.0% (3) / -9.5% (1) |
| long slowdown, decisions every 16 tokens (moves carry KV) | 26.8 s | -9.4% (3) / -9.7% (3) | -9.7% (1) / -10.5% (1) | -9.1% (3) / -10.4% (1) | -9.5% (1) / -10.4% (1) |
| bursts (2 slow, 4 healthy, repeating) | 48.7 s | -2.3% (10) / -7.3% (2) | -1.2% (10) / -7.9% (1) | -1.2% (10) / -7.7% (1) | -7.3% (2) / -7.7% (1) |
| bursts + slow migration link (2 Gbit/s, about 4.5-9 s per move) | 48.5 s | +133% (8) / +21% (2) | +0.3% (0) / +0.4% (0) | +0.5% (0) / +0.3% (0) | +0.3% (0) / +0.2% (0) |
| memory cap shrinks to 8 layers on GPU 0, later GPU 1 slows | 42.7 s | -4.0% (5) / -4.0% (5) | -4.4% (3) / -4.9% (2) | -4.4% (3) / -4.1% (4) | -2.6% (4) / -2.7% (3) |
| 4 ms network delay, memory cap lifted midway | 44.1 s | -3.5% (7) / -4.5% (4) | -4.0% (5) / -4.4% (3) | -3.5% (5) / -4.3% (3) | -3.2% (4) / -4.6% (3) |

- **Adapting pays:** about 3-10% faster whenever a GPU slows or the network
  gets slower, with 1-4 moves for the savings-based rules.
- **The first model caused flapping.** Its healthy-GPU fit was skewed by the
  contended runs, so GPU 1 looked 8-16% slow when healthy. Rules kept moving
  toward k=20 (more on GPU 0), right where the bursts hit, then back. The
  final model fixed this: bursts went from 1-2% to 7-8% faster with one move
  (`figures/live_live-v1_bursts-2.png` vs `figures/live_live-v2_bursts-2.png`).
- **Expensive moves:** greedy lost 21-133% on the slow link; the savings-based
  rules never moved, which was right (a burst saves about 1.2 s, a move costs 4.5-9 s).
- **Same answers:** all 300 live runs produced the same tokens.
- **Simulator vs live** (`figures/sim_vs_live.png`): excluding greedy, the
  simulator predicts live totals within about 2% (worst 3.7%) and the exact
  number of moves in 33 of 40 runs. Greedy's moves hinge on 0.1% predicted
  differences between splits, so noise decides them and no model can predict them.

## Caveats

- One node: the "network" is PCIe plus an emulated delay, not a real link.
  Migration at 25 GB/s is why moves are cheap; the slow-link scenario and the
  simulator's cost scaling cover slower links.
- Contention is time-slicing against one synthetic process; other co-tenants
  (memory-bandwidth heavy, MPS) could behave differently.
- One model, batch 4, 64-token outputs. The memory cap is pretend, not real
  memory pressure.
- Mild contention on GPU 0 barely changes stage times, so a stage-time
  detector cannot see it (it costs about 2 ms per step).
- The live controller decides once per request (or every 16 tokens); a
  slowdown shorter than that cannot be reacted to.

## What was built

| Piece | What it does | Code |
| --- | --- | --- |
| Movable split | Any k from 0 to 28; moves layers (and their KV cache, mid-request) between GPUs; outputs match the unsplit model | `src/netsplit/step2/placement.py` |
| Conditions | GPU slowdown (a second process sharing the GPU), added network delay per crossing, and a pretend memory cap on layers per GPU that changes during a run | `conditions.py` |
| Cost model | Per-GPU stage time = a + b x layers for each slowdown level, plus fixed overhead, handoff copy and 2 x network delay; migration time = c0 + bytes / bandwidth | `costmodel.py` |
| Decision rules | static, greedy, PETALS-style 20% gate, myopic, forecast, break-even (ski rental), hysteresis (work function), lambda rule, randomized break-even | `policies.py` |
| Detectors | raw, EWMA, run rule (3 in a row), sliding median, CUSUM, Bayesian change point (BOCPD) | `detect.py` |
| Simulator + oracle | Replays condition timelines on the fitted cost model; the oracle knows the future and solves the best move schedule exactly (dynamic programming) | `simulate.py` |
| Live runs | Same rules on the real GPUs, between requests and mid-request | `live.py`, `serve.py` |

Why a memory cap: on one node, one GPU running all 28 layers is always fastest
(no handoff). The cap makes splitting necessary, as it would be for a model too
big for one GPU, and it can shrink or grow mid-run, forcing a move.

## Decision rules compared

C is the measured time to move the layers; delta is the measured or predicted
time saved per request by the better split.

| Rule | Moves when | Source |
| --- | --- | --- |
| greedy | any split is predicted faster | baseline |
| petals-gate | predicted gain is at least 20% | PETALS (Borzunov et al. 2023) |
| myopic | one request's saving exceeds C | Kafetzis et al. 2023 style |
| forecast-w5 | 5 x delta > C (the slowdown is assumed to last 5 more requests) | "tokens left x saving > copy time" |
| breakeven | savings since the change add up to C | ski rental, 2-competitive |
| hysteresis | a signed savings counter goes from -C to +C | work function, 3-competitive |
| lambda-0.5 | savings reach C/2 if a forecast says the slowdown lasts, else 2C | Purohit, Svitkina, Kumar 2018 |
| randomized | savings reach a random fraction of C | e/(e-1)-competitive |
| oracle | best schedule in hindsight | dynamic programming |

## Reproduce

```bash
# CPU checks (tiny random Qwen2): placements 0..28, mid-request moves, oracle bound
python -m netsplit.step2 cpu-check --output /tmp/step2-cpu
pytest tests/test_step2_*.py

# On Insomnia (2 x A6000, account edu, burst QoS)
sbatch scripts/step2.sbatch profile
sbatch scripts/step2.sbatch live --profile $BASE/results/profile-<job>

# Locally, from the pulled results
python -m netsplit.step2 simulate --profile results/step2/profile --output results/step2/sim
python -m netsplit.step2 report --output results/step2/figures --profile results/step2/profile \
    --sim results/step2/sim --live results/step2/live-v1 results/step2/live-v2
```
