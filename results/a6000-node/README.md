# A6000/NODE partial campaign: four of eight workload cells

Captured December 5, 2026, 18:24 Eastern. This independent campaign uses two
NVIDIA RTX A6000 GPUs with a NODE interconnect, FP32 weights/KV caches, and a
fixed 1536-square FP32 injector.

**Incomplete:** A 36/72, B 108/216, preview 9/9. All three splits and all three
trials for batches 1 and 2 at both 128- and 512-token prompts are present.
These data are separate from the [earlier A6000/NV4 campaign](../sweep/README.md)
and [H100/SYS campaign](../h100/README.md). They are not combined toward the
297-run completion requirement. Batches 4 and 8 remain unfinished.

All 153 accepted runs passed the independent raw-data audit of workload/output
hashes, trace lengths, timing coverage, runtime identity, request timings,
injector counts, memory and KV placement. All 78 matched comparisons passed
(72 timed-sweep checks and six preview checks). All five contributing allocations'
six correctness cases passed; their raw three-pair calibration evidence
recomputed to mean reference stage-time ratios 1.35725, 1.35308, 1.36411,
1.37784 and 1.36567, within the unchanged 1.35-1.65 gate. Injector size and
precision stayed fixed.

The latest continuation failed its prerequisite calibration: its mean ratio
was 1.34194, below the required 1.35 minimum. It contributed no experiment
runs. Its six raw calibration runs and correctness report are preserved.
The reported campaign status therefore says failed, while the accepted four-cell
snapshot remains valid. A fresh matching allocation has been requested without
changing the injector or thresholds; its start time is not established.

An earlier allocation reached its time limit after completing the preview and
first A cell. Its 14 finished and one interrupted B runs remain excluded. The
entire 27-run timed group was repeated and accepted in the next allocation.
The four completed timed cells used successful allocations of 32m55s, 36m25s,
37m16s and 39m57s, each followed by an automatic continuation request.

During sustained slowdown, 12/16 saved **0.612 +/- 0.016 ms** versus 14/14 at
B1/P128, **0.568 +/- 0.083 ms** at B1/P512, **0.661 +/- 0.043 ms** at B2/P128,
and **0.626 +/- 0.019 ms** at B2/P512, per batch step (means and sample SDs,
three trials each, matched active cache positions). These measure the benefit
of already using the placement; they do not include migration cost or establish
a conclusion for batches 4 and 8.

The throughput figure uses the four accepted long-workload cells. The recovery
figure uses the B4/P128 prerequisite preview at 14/14, trial 0; it does not imply
that the full B4/P128 sweep is complete. Context-dependent latency growth is
retained; recovery checks compare matching cached-token positions.

[Throughput](summary.json), [active-window comparisons](active-placement-comparison.json),
[placement savings](placement-savings.json), [observed slowdown ratios](slowdown-effects-summary.json),
and [unfinished configurations](gaps.json) contain sanitized measured data.
Raw traces and complete provenance are backed up privately. Frozen benchmark
source: 2db7a1153a12. See the [measurement contract](../../docs/METHODOLOGY.md).

Hardware: 2 x NVIDIA RTX A6000; weights=float32; pair link=NODE.

Campaign: failed. Accepted runs: 153. Incomplete configurations: 48.
Accepted trials: A 36/72; B 108/216; preview 9/9.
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

Healthy short-workload winners (256 output tokens):

- B1, P128: 14/14 has the highest mean healthy throughput.
- B1, P512: 16/12 has the highest mean healthy throughput.
- B2, P128: 14/14 has the highest mean healthy throughput.
- B2, P512: 14/14 has the highest mean healthy throughput.

During-slowdown winners, matched active cache positions across ALL three splits:

- B1, P128: 12/16, 21.967 ± 0.012 ms per batch step during slowdown.
- B1, P512: 12/16, 23.646 ± 0.027 ms per batch step during slowdown.
- B2, P128: 12/16, 24.175 ± 0.057 ms per batch step during slowdown.
- B2, P512: 12/16, 26.019 ± 0.017 ms per batch step during slowdown.

Potential savings when already using 12/16 (same active decode indices in both placements):

- B1, P128: 0.612 ms saved per batch step; SD=0.016256265680946357; n=3.
- B1, P512: 0.568 ms saved per batch step; SD=0.08261246244804574; n=3.
- B2, P128: 0.661 ms saved per batch step; SD=0.04321444646641248; n=3.
- B2, P512: 0.626 ms saved per batch step; SD=0.018962351111114658; n=3.

Overlapping variation does not establish a reliable winner. No migration cost is measured.
Layer-group timings include injected work on the current owner. See gaps.json for missing cells.
