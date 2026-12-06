# NetSplit Step 1: complete two-A6000 results

**Both experiments are complete and independently validated:** A 72/72,
B 216/216, and preview 9/9, with no missing configurations. All measurements
come from actual two-GPU Slurm runs of Qwen2.5-1.5B-Instruct on matching RTX
A6000 GPUs on one node, NODE interconnect, FP32 weights/KV caches, and fixed
1536-square FP32 injector matrices. The final job finished December 6, 2026,
06:16 Eastern; the complete archive was collected and audited later that day.

The [full audit](audit.json) passed all 297 accepted runs, 150 matched
slowdown/control checks, and the correctness/calibration evidence for nine
contributing allocations. [Provenance](provenance.json) records model and source
revisions, runtime versions, hashes, and the private raw archive checksum.
The local and cluster archive checksums match. [Completion evidence](../../docs/STEP1_COMPLETION.md)
connects the original requirements to the implementation and measured artifacts.

During sustained injection, **12/16 had the lowest mean batch-step latency in
all eight batch/prompt combinations**, compared at the same active cached-token
positions across all three splits. Relative to already using 14/14, savings
ranged from **0.382 to 0.661 ms per batch step**. Means and sample SDs for all
eight workloads appear below; each uses three trials. This is a fixed-placement
benefit. Migration cost and net migration benefit were not measured.

For the complete long decode, the highest mean sustained throughput was 12/16
at batches 1 and 2, 14/14 at batch 4, and 16/12 at batch 8, for both prompt
lengths. Healthy long-decode throughput favored 16/12 at batches 4 and 8;
smaller batches varied. The short 256-token Experiment A rankings also change
with prompt length. Thus the chosen timing window, batch size, and prompt size
matter; the active-slowdown winner is not always the whole-decode winner.
Small mean differences with overlapping variation do not establish a reliable
ranking. All reported winners are descriptive sample means.

Reference calibration tried dimensions 1664 and 1536, measuring ratios 1.65460
and 1.35725. The former missed the unchanged 1.35-1.65 acceptance range; 1536
was selected and frozen. Contributing allocation rechecks ranged from 1.35308
to 1.38683. The actual reference overhead was therefore about 35-39%, not
exactly 50%. With fixed matrices, mean GPU0 stage ratios during the sweep's
brief/sustained windows varied from 1.26687 to 1.53599 across workload/split
configurations. [Measured severity by configuration](slowdown-effects-summary.json)
also reports GPU1's own compute ratios and trial variation.

One continuation failed calibration at 1.34194 and contributed no experiment
runs. An earlier interrupted timed group (14 finished runs and one interrupted
run) was excluded and repeated in full. Both are preserved in the private raw
archive. Earlier [A6000/NV4](../sweep/README.md) and [H100/SYS](../h100/README.md)
partial campaigns remain separate and contribute no measurements to these totals.

The first figure shows all eight long-workload healthy/sustained comparisons,
with mean and sample SD across three trials. The second retains the B4/P128,
14/14, trial-zero prerequisite preview, showing both brief and sustained
slowdowns and recovery. It is explicitly a representative preview trace.
Context-dependent latency growth remains visible; recovery checks use matched
cached-token positions. Both final figures were visually inspected.

[Throughput and short healthy baselines](summary.json), [active-window comparisons](active-placement-comparison.json),
[placement savings](placement-savings.json), [slowdown ratios](slowdown-effects-summary.json),
and [empty gap list](gaps.json) are machine-readable sanitized results. Exact
workloads, per-run JSON, per-step traces, allocation records, and full metadata
remain preserved locally and on the cluster. See [reproduction commands](../../README.md)
and the [measurement contract](../../docs/METHODOLOGY.md).

Hardware: 2 x NVIDIA RTX A6000; weights=float32; pair link=NODE.

Campaign: sweep_complete. Accepted runs: 297. Incomplete configurations: 0.
Accepted trials: A 72/72; B 216/216; preview 9/9.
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
- B4, P512, healthy: 16/12 has the highest mean, 140.82 ± 0.09 tokens/s.
- B4, P512, sustained: 14/14 has the highest mean, 133.36 ± 0.11 tokens/s.
- B8, P128, healthy: 16/12 has the highest mean, 212.62 ± 0.04 tokens/s.
- B8, P128, sustained: 16/12 has the highest mean, 205.13 ± 0.06 tokens/s.
- B8, P512, healthy: 16/12 has the highest mean, 207.98 ± 0.09 tokens/s.
- B8, P512, sustained: 16/12 has the highest mean, 199.72 ± 0.06 tokens/s.

Healthy short-workload winners (256 output tokens):

- B1, P128: 14/14 has the highest mean healthy throughput.
- B1, P512: 16/12 has the highest mean healthy throughput.
- B2, P128: 14/14 has the highest mean healthy throughput.
- B2, P512: 14/14 has the highest mean healthy throughput.
- B4, P128: 12/16 has the highest mean healthy throughput.
- B4, P512: 16/12 has the highest mean healthy throughput.
- B8, P128: 16/12 has the highest mean healthy throughput.
- B8, P512: 16/12 has the highest mean healthy throughput.

During-slowdown winners, matched active cache positions across ALL three splits:

- B1, P128: 12/16, 21.967 ± 0.012 ms per batch step during slowdown.
- B1, P512: 12/16, 23.646 ± 0.027 ms per batch step during slowdown.
- B2, P128: 12/16, 24.175 ± 0.057 ms per batch step during slowdown.
- B2, P512: 12/16, 26.019 ± 0.017 ms per batch step during slowdown.
- B4, P128: 12/16, 26.560 ± 0.015 ms per batch step during slowdown.
- B4, P512: 12/16, 28.693 ± 0.021 ms per batch step during slowdown.
- B8, P128: 12/16, 33.347 ± 0.032 ms per batch step during slowdown.
- B8, P512: 12/16, 36.859 ± 0.017 ms per batch step during slowdown.

Potential savings when already using 12/16 (same active decode indices in both placements):

- B1, P128: 0.612 ms saved per batch step; SD=0.016256265680946357; n=3.
- B1, P512: 0.568 ms saved per batch step; SD=0.08261246244804574; n=3.
- B2, P128: 0.661 ms saved per batch step; SD=0.04321444646641248; n=3.
- B2, P512: 0.626 ms saved per batch step; SD=0.018962351111114658; n=3.
- B4, P128: 0.447 ms saved per batch step; SD=0.0028569896505860216; n=3.
- B4, P512: 0.448 ms saved per batch step; SD=0.018568885067324566; n=3.
- B8, P128: 0.382 ms saved per batch step; SD=0.06197552306159581; n=3.
- B8, P512: 0.426 ms saved per batch step; SD=0.020099894749719033; n=3.

Overlapping variation does not establish a reliable winner. No migration cost is measured.
Layer-group timings include injected work on the current owner. See gaps.json for missing cells.
