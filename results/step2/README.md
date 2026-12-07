# NetSplit Step 2: when should a split model move layers?

Qwen2.5-1.5B-Instruct (FP32, 28 layers) runs split across two A6000 GPUs on one
Insomnia node. Layers 0..k-1 sit on GPU 0, layers k..27 on GPU 1. Step 2 asks:
when conditions change, should the system move layers, and when?

## Short answer

- **Yes, move, and move fast.** On one node, moving a layer takes 7.6 ms
  (about 25 GB/s). Moving 6 layers off a strongly slowed GPU pays for itself
  in about a tenth of a request. Live, adaptive rules finished 30-request runs
  3-10% faster than a fixed 14/14 split.
- **Plain greedy is dangerous.** When moves are expensive (slow link), greedy
  was 133% slower live; break-even, forecast and hysteresis correctly stayed put.
- **Best rules overall:** forecast (5 requests) and the lambda rule, then
  break-even. They stay within about 1% of the offline oracle at the measured
  move cost and stop moving when moves get expensive.
- **Detection:** CUSUM finds 97% of slowdowns within about 1.5 requests. The
  draft "3 in a row above 1.2x" rule misses about 90% of real (5-50%) slowdowns.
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

## Live runs (30 requests per run, same GPUs)

LIVE_PLACEHOLDER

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
    --sim results/step2/sim --live results/step2/live
```
