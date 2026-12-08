# Step 2 slides outline (adaptive repartitioning)

1. **Question.** A model split across two GPUs: when one GPU slows down, the
   network gets slower, or memory shrinks, should we move layers, and when?
2. **Setup.** Qwen2.5-1.5B FP32 (28 layers), 2 x RTX A6000 on one Insomnia node,
   batch 4, 128-token prompts, 64 output tokens (about 1.25 s per request).
   Conditions: a second process sharing a GPU (mild / strong), added delay per
   crossing (2 / 4 / 6 ms), and a pretend memory cap on layers per GPU.
3. **Correctness.** Any split 0..28 and moves during generation (with KV cache)
   match the unsplit model to 3.8e-6; same greedy tokens. Figure: none needed.
4. **What it costs to run a split** (`figures/latency_vs_split.png`).
   Healthy: about 18.6 ms per step at every split; splitting adds about 0.2 ms.
   Sharing a GPU costs a fixed "touch" penalty for using it at all
   (strong: about 9-15 ms per step) plus a per-layer slowdown (1.5-1.9x).
5. **What it costs to move** (`figures/migration_cost.png`). 7.6 ms per layer
   (about 25 GB/s); 6 layers with their KV cache in 46 ms, under 4% of one request.
   Moving off a strongly slowed GPU pays for itself within one request.
6. **Cost model** (`figures/stage_fit.png`). Per-GPU a + b x layers per slowdown
   level, plus a per-level touch overhead and a measured delay curve.
   Leave-one-split-out error: 8.2% (first model) to 2.1% (final).
7. **Decision rules.** Table from the README: greedy, PETALS 20% gate, myopic,
   forecast, break-even, hysteresis, lambda rule, randomized, offline oracle.
8. **Simulation: which rule wins** (`figures/regret_vs_migration_cost.png`).
   At the measured move cost, forecast / lambda / break-even are within about
   0.7% of the oracle; never moving loses 4.4% (5.8% in long slowdowns).
   As moves get 30-1000x more expensive, greedy blows up (up to 775% extra);
   the cautious rules learn to stop moving.
9. **Detectors** (`figures/detectors.png`). CUSUM finds 97% of changes in
   about 1.5 requests with the lowest regret; the draft "3 in a row above 1.2x"
   rule misses about 90% of changes and has about 8x the regret.
10. **Live runs** (`figures/live_live-v2_*.png`, `figures/sim_vs_live.png`).
    Adaptive rules 3-10% faster than never adapting, usually with one move
    (long slowdown -10%, mid-request with KV -10.5%, bursts -8%, delay -4.5%).
    Slow migration link: greedy +21% to +133%, savings-based rules correctly stay put.
    Simulator predicts live totals within about 2%. All 300 runs: identical tokens.
    Story slide: the first cost model was slightly biased and made rules flap
    (bursts: 10 moves, -1%); fixing the model gave 1 move and -8%
    (`figures/live_live-v1_bursts-2.png` vs `figures/live_live-v2_bursts-2.png`).
11. **Takeaways.** Moving is cheap on one node, so react fast; avoid touching a
    shared GPU at all when memory allows; use a savings-based rule (break-even
    or forecast), never plain greedy; detect with CUSUM, not fixed 20% thresholds.
12. **Limits / next.** One node (PCIe, not a real network); emulated delay;
    one model and workload; contention is time-slicing only.
