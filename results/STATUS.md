# NetSplit Step 1 status

**Complete and independently validated on December 6, 2026.**

- Experiment A: 72/72 healthy trials, all three splits, four batch sizes, two prompt lengths, three trials each.
- Experiment B: 216/216 matched healthy/brief/sustained trials over the full grid.
- Prerequisite preview: 9/9 trials.
- Independent full-grid audit: passed all 297 runs and 150 matched checks; no gaps.
- Correctness and frozen calibration: all nine contributing allocations passed, with 54 correctness cases and 54 raw calibration runs audited.
- Final Slurm completion: 06:16:05 Eastern. No remaining jobs or continuation were queued at collection.

The automated continuation chain finished the remaining workloads during the
local monitoring interruption. Restored access confirmed successful Slurm exits
and the complete manifest. The final raw archive was downloaded; its checksum
matches the cluster copy, and all ten allocation directories are preserved.
The failed calibration allocation and the interrupted, repeated timed group
remain excluded from accepted measurements.

[Complete results and figures](a6000-node/README.md), [audit](a6000-node/audit.json),
[provenance](a6000-node/provenance.json), and [completion evidence](../docs/STEP1_COMPLETION.md)
contain the deliverables. Earlier partial hardware campaigns remain separate.

The completed campaign uses two same-node RTX A6000 GPUs, NODE interconnect,
Qwen2.5-1.5B-Instruct, FP32 weights/KV caches, and fixed 1536-square FP32 injector
matrices. During sustained injection, 12/16 had the lowest mean batch-step
latency across all eight workloads. Savings versus 14/14 range from 0.382 to
0.661 ms per batch step. Whole-decode winners depend on batch size and the
measurement window; no migration cost or net migration benefit is claimed.
