# A6000/NODE partial campaign: five of eight workload cells

Captured December 6, 2026, 00:52 Eastern. This independent campaign uses two
NVIDIA RTX A6000 GPUs with a NODE interconnect, FP32 weights/KV caches, and a
fixed 1536-square FP32 injector.

**Incomplete:** A 45/72, B 135/216, preview 9/9. All three splits and all three
trials for batches 1 and 2 at both prompt lengths, plus batch 4 at 128 tokens,
are present. B4/P512 and both B8 prompt lengths remain incomplete in this
snapshot. These data are separate from the [A6000/NV4 campaign](../sweep/README.md)
and [H100/SYS campaign](../h100/README.md); they are not combined toward the
297-run completion requirement.

All 189 accepted runs passed the independent raw-data audit of workload/output
hashes, trace lengths, timing coverage, runtime identity, request timings,
injector counts, memory and KV placement. All 96 matched comparisons passed
(90 timed-sweep checks and six preview checks). All six contributing allocations'
six correctness cases passed; their raw three-pair calibration evidence
recomputed to mean reference stage-time ratios 1.35725, 1.35308, 1.36411,
1.37784, 1.36567 and 1.37819, within the unchanged 1.35-1.65 gate. Injector
size and precision stayed fixed.

An intervening continuation failed its calibration prerequisite at 1.34194.
It contributed no experiment runs; its six raw calibration runs and correctness
report are preserved. The next matching allocation passed without changing
settings and completed B4/P128 in 41m58s. Its automatic successor started four
seconds after completion; the snapshot status is running because that successor
had begun prerequisites. Its new runs are not included in this dated snapshot.

An earlier allocation reached its time limit after the preview and first A cell.
Its 14 finished and one interrupted B runs remain excluded; the entire 27-run
group was repeated successfully. The five completed timed cells used successful
allocations of 32m55s, 36m25s, 37m16s, 39m57s and 41m58s.

At B4/P128, already using 12/16 saved **0.447 +/- 0.003 ms per batch step**
versus 14/14 during sustained slowdown (mean and sample SD, three trials,
matched active cache positions). For the full decode, 14/14 had the highest
mean sustained throughput, while 16/12 had the highest mean healthy throughput.
These are different measurement windows: the active-window result does not
establish a whole-decode winner. No migration cost was measured, and these
partial results do not establish a conclusion for the remaining workload cells.

The throughput figure uses the five accepted long-workload cells. The recovery
figure retains the B4/P128 prerequisite preview at 14/14, trial 0; it is not a
new sweep trace. Context-dependent latency growth is retained; recovery checks
compare matching cached-token positions. Both generated figures were visually
checked after report generation finished.

[Throughput](summary.json), [active-window comparisons](active-placement-comparison.json),
[placement savings](placement-savings.json), [observed slowdown ratios](slowdown-effects-summary.json),
and [unfinished configurations](gaps.json) contain sanitized measured data.
Raw traces and complete provenance are backed up privately. Frozen benchmark
source: 2db7a1153a12. See the [measurement contract](../../docs/METHODOLOGY.md).

Hardware: 2 x NVIDIA RTX A6000; weights=float32; pair link=NODE.

Campaign: running. Accepted runs: 189. Incomplete configurations: 36.
Accepted trials: A 45/72; B 135/216; preview 9/9.
All included timings are actual two-GPU Slurm runs. Variation is sample SD across trials.

![Matched throughput](throughput-by-split.png)

![Recovery](slowdown-recovery.png)

Winners use whole-decode throughput, including pre-slowdown and recovery. Active-window effects are separate.

- B1, P128, healthy: 16/12 has the highest mean, 47.80 ± 0.09 tokens/s.
- B1, P128, sustained: 12/16 has the highest mean, 44.83 ± 0.03 tokens/s.
- B1, P512, healthy: 12/16 has the highest mean, 44.95 ± 0.01 tokens/s.
- B1, P512, sustained: 12/16 has the highest mean, 42.11 ± 0.08 tokens/s.
- B2, P128, healthy: 14/14 has the highest mean, 86.07 ± 0.14 tokens/s.
- B2, P128, sustained: 12/16 has the highest mean, 81.19 ± 0.14 tokens/s.
- B2, P512, healthy: 12/16 has the highest mean, 79.61 ± 0.03 tokens/s.
- B2, P512, sustained: 12/16 has the highest mean, 75.60 ± 0.08 tokens/s.
- B4, P128, healthy: 16/12 has the highest mean, 151.94 ± 0.14 tokens/s.
- B4, P128, sustained: 14/14 has the highest mean, 143.13 ± 0.07 tokens/s.

Healthy short-workload winners (256 output tokens):

- B1, P128: 14/14 has the highest mean healthy throughput.
- B1, P512: 16/12 has the highest mean healthy throughput.
- B2, P128: 14/14 has the highest mean healthy throughput.
- B2, P512: 14/14 has the highest mean healthy throughput.
- B4, P128: 12/16 has the highest mean healthy throughput.

During-slowdown winners, matched active cache positions across ALL three splits:

- B1, P128: 12/16, 21.967 ± 0.012 ms per batch step during slowdown.
- B1, P512: 12/16, 23.646 ± 0.027 ms per batch step during slowdown.
- B2, P128: 12/16, 24.175 ± 0.057 ms per batch step during slowdown.
- B2, P512: 12/16, 26.019 ± 0.017 ms per batch step during slowdown.
- B4, P128: 12/16, 26.560 ± 0.015 ms per batch step during slowdown.

Potential savings when already using 12/16 (same active decode indices in both placements):

- B1, P128: 0.612 ms saved per batch step; SD=0.016256265680946357; n=3.
- B1, P512: 0.568 ms saved per batch step; SD=0.08261246244804574; n=3.
- B2, P128: 0.661 ms saved per batch step; SD=0.04321444646641248; n=3.
- B2, P512: 0.626 ms saved per batch step; SD=0.018962351111114658; n=3.
- B4, P128: 0.447 ms saved per batch step; SD=0.0028569896505860216; n=3.

Overlapping variation does not establish a reliable winner. No migration cost is measured.
Layer-group timings include injected work on the current owner. See gaps.json for missing cells.
