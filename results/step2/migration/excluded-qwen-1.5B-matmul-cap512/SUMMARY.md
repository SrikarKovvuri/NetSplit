# Step 2 results

Model /insomnia001/depts/edu/users/skn2134/models/Qwen2.5-1.5B-Instruct (28 layers, bfloat16), batch 1, GPUs NVIDIA RTX A6000 + NVIDIA RTX A6000. Start split 16/12; cap 16 layers per GPU.

Healthy per-layer time: GPU A 0.664 ms, GPU B 0.661 ms; step 19.86 ms. One layer = 93.6 MB. Native move path 312.7 Gbps.

Slowdown calibration (GPU A per-layer time ratio actually achieved): 2.0x -> 1.07x

| slowdown | tokens | link | policy | n | e2e s (mean ± sd) | vs fixed | p95 ITL ms | moves | pause s |
|---|---|---|---|---|---|---|---|---|---|
| 2x | 512 | - | fixed | 2 | 10.79 ± 0.06 | +0.0% | 21.6 | 0.0 | 0.00 |
| 2x | 512 | 0.1 Gbps | naive | 2 | 10.66 ± 0.06 | -1.2% | 21.5 | 0.0 | 0.00 |
| 2x | 512 | 0.1 Gbps | ours | 2 | 10.72 ± 0.05 | -0.7% | 21.6 | 0.0 | 0.00 |
| 2x | 512 | 1 Gbps | naive | 2 | 10.74 ± 0.07 | -0.5% | 21.6 | 0.0 | 0.00 |
| 2x | 512 | 1 Gbps | ours | 2 | 10.65 ± 0.09 | -1.3% | 21.5 | 0.0 | 0.00 |
| 2x | 512 | 10 Gbps | naive | 2 | 10.79 ± 0.11 | -0.0% | 21.7 | 0.0 | 0.00 |
| 2x | 512 | 10 Gbps | ours | 2 | 10.59 ± 0.02 | -1.8% | 21.3 | 0.0 | 0.00 |
| 2x | 512 | native | naive | 2 | 10.60 ± 0.02 | -1.8% | 21.2 | 0.0 | 0.00 |
| 2x | 512 | native | ours | 2 | 10.66 ± 0.02 | -1.2% | 21.5 | 0.0 | 0.00 |
| 2x | 2048 | - | fixed | 2 | 42.73 ± 0.12 | +0.0% | 21.6 | 0.0 | 0.00 |
| 2x | 2048 | 0.1 Gbps | naive | 2 | 42.73 ± 0.01 | -0.0% | 21.6 | 0.0 | 0.00 |
| 2x | 2048 | 0.1 Gbps | ours | 2 | 42.83 ± 0.15 | +0.2% | 21.6 | 0.0 | 0.00 |
| 2x | 2048 | 1 Gbps | naive | 2 | 42.64 ± 0.10 | -0.2% | 21.5 | 0.0 | 0.00 |
| 2x | 2048 | 1 Gbps | ours | 2 | 42.83 ± 0.06 | +0.2% | 21.6 | 0.0 | 0.00 |
| 2x | 2048 | 10 Gbps | naive | 2 | 42.91 ± 0.08 | +0.4% | 21.7 | 0.0 | 0.00 |
| 2x | 2048 | 10 Gbps | ours | 2 | 42.80 ± 0.07 | +0.2% | 21.6 | 0.0 | 0.00 |
| 2x | 2048 | native | naive | 2 | 42.71 ± 0.11 | -0.1% | 21.5 | 0.0 | 0.00 |
| 2x | 2048 | native | ours | 2 | 42.72 ± 0.07 | -0.0% | 21.6 | 0.0 | 0.00 |

Ours >2% slower than fixed in 0/16 runs.
Generated tokens identical across all policies/links/slowdowns for 4/4 (length, trial) groups.
Link speeds below native are emulated by padding the real GPU copy to bytes/bandwidth while generation is paused. Per-token activation traffic is not emulated (split-independent).
