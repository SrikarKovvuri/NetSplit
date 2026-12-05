# H100 partial campaign: one of eight workload cells

This independent campaign ran on two NVIDIA H100 NVL GPUs with a SYS
interconnect, FP32 weights/KV caches, and a fixed 1664-square FP32 injector.
It completed on December 5, 2026, at 02:58 Eastern and was retrieved and
independently audited after cluster access resumed that afternoon.

**Incomplete:** A 9/72, B 27/216, preview 9/9. All three splits and all three
trials at B1/P128 are present. The remaining seven workload cells are unfinished.
These measurements are separate from the [A6000 campaign](../sweep/README.md).
They are not combined toward the 297-run completion requirement.

All six real two-GPU correctness cases passed. Three calibration pairs gave
mean GPU0 reference stage-time ratio 1.45884x, within the unchanged 1.35-1.65 gate.
All 45 accepted runs passed the independent raw-data audit of output/workload
hashes, trace lengths, timing coverage, runtime identity, request timings,
injector counts, memory and cache placement. All 24 matched slowdown/control
checks passed (18 timed-sweep checks and six preview checks).

The throughput figure uses the accepted B1/P128 long workloads. The recovery
figure shows the separate B4/P128 prerequisite preview at 14/14, trial 0;
it does not imply completion of the full B4/P128 sweep. Increasing latency
with context is retained in the traces; recovery checks compare matched cached
token positions against healthy controls.

[Throughput](summary.json), [matched active-window measurements](active-placement-comparison.json),
[placement savings](placement-savings.json), [observed slowdown ratios](slowdown-effects-summary.json),
and [unfinished configurations](gaps.json) contain sanitized measured data.
Raw traces and complete provenance are backed up privately. Frozen benchmark
source: 2db7a1153a12. See the [measurement contract](../../docs/METHODOLOGY.md).

Hardware: 2 x NVIDIA H100 NVL; weights=float32.

Campaign: sweep_partial. Accepted runs: 45. Incomplete configurations: 84.
Accepted trials: A 9/72; B 27/216; preview 9/9.
All included timings are actual two-GPU Slurm runs. Variation is sample SD across trials.

![Matched throughput](throughput-by-split.png)

![Recovery](slowdown-recovery.png)

Winners use whole-decode throughput, including pre-slowdown and recovery. Active-window effects are separate.

- B1, P128, healthy: 14/14 has the highest mean, 63.96 ± 0.13 tokens/s.
- B1, P128, sustained: 12/16 has the highest mean, 59.58 ± 0.04 tokens/s.

Healthy short-workload winners (256 output tokens):

- B1, P128: 12/16 has the highest mean healthy throughput.

During-slowdown winners, matched active cache positions across ALL three splits:

- B1, P128: 12/16, 15.959 ± 0.012 ms per batch step during slowdown.

Potential savings when already using 12/16 (same active decode indices in both placements):

- B1, P128: 0.540 ms saved per batch step; SD=0.023748541556202464; n=3.

Overlapping variation does not establish a reliable winner. No migration cost is measured.
Layer-group timings include injected work on the current owner. See gaps.json for missing cells.
