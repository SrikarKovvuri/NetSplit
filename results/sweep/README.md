# NetSplit Step 1 partial measured results

**Incomplete snapshot: four of eight healthy cells and three of eight timed
cells have finished.** Captured December 5, 2026, 00:28 Eastern. The remaining
timed cells are B2/P512, B4/P128, B4/P512, B8/P128 and B8/P512.

The throughput figure uses the accepted long workloads at B1/P128, B1/P512 and
B2/P128. The recovery figure uses trial 0 of this campaign's prerequisite
B4/P128 preview; it does not imply that the full B4 sweep has finished.
Both figures come from actual two-GPU runs on one campaign hardware profile.

All 126 captured accepted runs passed independent workload/output/trace,
runtime-identity and instrumentation audits. All 54 accepted timed slowdown/control
checks passed. Each of the four allocations passed six correctness cases and
three calibration pairs. The fixed 1664-square FP32 injector produced reference
stage-time ratios of 1.56258, 1.44933, 1.56227 and 1.43773 in those allocations.

**Rejected timed attempt:** B2/P512's split14/trial1 healthy control had unusually
slow early GPU stages. Both corresponding slowdown comparisons failed the
pre-injection drift gate (ratios about 0.706; allowed range 0.8-1.2), despite
matching outputs and recovery. The cause is not established. The entire timed
attempt was stopped and excluded; 21 finished runs and one interrupted run are
retained privately. All 27 timed trials will be repeated under unchanged gates.
The separate nine-run healthy baseline for B2/P512 passed and is included.

[Throughput summaries](summary.json), [matched active-window comparisons](active-placement-comparison.json),
[placement savings](placement-savings.json), and [unfinished configurations](gaps.json)
contain sanitized accepted measurements. Preview trials are separately identified
by purpose. Raw traces, all rejected attempts and full provenance remain backed
up locally and on cluster storage.

[Observed slowdown ratios](slowdown-effects-summary.json) report mean and
sample SD across three trials for each completed configuration. Each ratio
compares a GPU's own active-stage time to its healthy control at the same cached
token positions; 1.5 means 50% longer. GPU1 ratios exclude upstream waiting.
Preview and full-sweep groups remain separate. These measured ratios need not
equal the short calibration reference ratio, because the fixed matrix workload
has different relative overhead across workloads and placements.

See [the measurement contract](../../docs/METHODOLOGY.md) for timing,
output matching, warmup, calibration and interpretation limits.

Hardware: 2 x NVIDIA RTX A6000; weights=float32.

Campaign: sweep_partial. Accepted runs: 126. Incomplete configurations: 57.
Accepted trials: A 36/72; B 81/216; preview 9/9.
All included timings are actual two-GPU Slurm runs. Variation is sample SD across trials.

![Matched throughput](throughput-by-split.png)

![Recovery](slowdown-recovery.png)

Winners use whole-decode throughput, including pre-slowdown and recovery. Active-window effects are separate.

- B1, P128, healthy: 14/14 has the highest mean, 47.88 ± 0.06 tokens/s.
- B1, P128, sustained: 12/16 has the highest mean, 43.70 ± 0.01 tokens/s.
- B1, P512, healthy: 16/12 has the highest mean, 45.17 ± 0.17 tokens/s.
- B1, P512, sustained: 12/16 has the highest mean, 40.95 ± 0.44 tokens/s.
- B2, P128, healthy: 14/14 has the highest mean, 86.78 ± 0.05 tokens/s.
- B2, P128, sustained: 12/16 has the highest mean, 79.45 ± 0.15 tokens/s.

Healthy short-workload winners (256 output tokens):

- B1, P128: 14/14 has the highest mean healthy throughput.
- B1, P512: 14/14 has the highest mean healthy throughput.
- B2, P128: 14/14 has the highest mean healthy throughput.
- B2, P512: 14/14 has the highest mean healthy throughput.

During-slowdown winners, matched active cache positions across ALL three splits:

- B1, P128: 12/16, 23.556 ± 0.004 ms per batch step during slowdown.
- B1, P512: 12/16, 25.173 ± 0.046 ms per batch step during slowdown.
- B2, P128: 12/16, 25.818 ± 0.034 ms per batch step during slowdown.

Potential savings when already using 12/16 (same active decode indices in both placements):

- B1, P128: 1.116 ms saved per batch step; SD=0.01825765006902139; n=3.
- B1, P512: 1.043 ms saved per batch step; SD=0.0627475462221748; n=3.
- B2, P128: 1.040 ms saved per batch step; SD=0.05532225217600126; n=3.

Overlapping variation does not establish a reliable winner. No migration cost is measured.
Layer-group timings include injected work on the current owner. See gaps.json for missing cells.
