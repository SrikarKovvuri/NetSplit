# Validated two-A6000 preview

**This is prerequisite validation, not the completed A/B sweep.** It covers
14/14, four requests, 128-token prompts, and three trials per condition.
Every run generated 2847 tokens per request with FP32 weights/KV and FP32 injector matrices.

All three splits passed the separate equal/unequal-prompt correctness cases.
The nine preview runs produced identical tokens and passed timing/recovery checks.

Calibration selected 1664x1664 matrices: GPU0's stage was 51.2% slower at the short reference workload.

Whole-decode throughput below excludes prefill and includes pre-injection and recovery intervals. Values are mean ± sample SD across three measured trials.

- healthy: 157.30 ± 0.37 aggregate tokens/s.
- brief: 156.64 ± 0.26 aggregate tokens/s.
- sustained: 143.63 ± 0.07 aggregate tokens/s.

![Measured slowdown and recovery](slowdown-recovery.png)

Recovery is assessed against healthy runs at the same cached-token positions.
Latency increases as context grows, so recovery need not return to the initial
latency. The isolated spike is retained in the raw measurements and figure.

The frozen matrix size gives different relative overhead at the longer preview
contexts. GPU0 active-stage ratios and GPU1 own-compute ratios are in
[summary.json](summary.json). This preview does not establish a winning split.
The complete 72-trial A and 216-trial B grid is still required.

Raw traces, full provenance and validation evidence are retained locally and
on cluster storage. This directory contains only the sanitized measured summary
and figure.
