# Step 2 results

Model /insomnia001/depts/edu/users/skn2134/models/Qwen2.5-1.5B-Instruct (28 layers, bfloat16), batch 1, GPUs NVIDIA RTX A6000 + NVIDIA RTX A6000. Start split 16/12; cap 16 layers per GPU.

Healthy per-layer time: GPU A 0.670 ms, GPU B 0.661 ms; step 19.96 ms. One layer = 93.6 MB. Native move path 191.3 Gbps.

Slowdown calibration (GPU A per-layer time ratio actually achieved): 2.0x -> 2.03x

| slowdown | tokens | link | policy | n | e2e s (mean ± sd) | vs fixed | p95 ITL ms | moves | pause s |
|---|---|---|---|---|---|---|---|---|---|
| 2x | 512 | - | fixed | 2 | 13.44 ± 0.15 | +0.0% | 26.9 | 0.0 | 0.00 |
| 2x | 512 | 0.1 Gbps | naive | 2 | 41.40 ± 0.02 | +208.2% | 22.4 | 1.0 | 30.01 |
| 2x | 512 | 0.1 Gbps | ours | 2 | 13.40 ± 0.02 | -0.3% | 26.8 | 0.0 | 0.00 |
| 2x | 512 | 1 Gbps | naive | 2 | 14.42 ± 0.03 | +7.3% | 22.6 | 1.0 | 3.00 |
| 2x | 512 | 1 Gbps | ours | 2 | 13.48 ± 0.03 | +0.3% | 27.0 | 0.0 | 0.00 |
| 2x | 512 | 10 Gbps | naive | 2 | 11.70 ± 0.05 | -12.9% | 22.5 | 1.0 | 0.30 |
| 2x | 512 | 10 Gbps | ours | 2 | 11.71 ± 0.03 | -12.8% | 22.5 | 1.0 | 0.30 |
| 2x | 512 | native | naive | 2 | 11.41 ± 0.06 | -15.0% | 22.5 | 1.0 | 0.02 |
| 2x | 512 | native | ours | 2 | 11.41 ± 0.06 | -15.0% | 22.5 | 1.0 | 0.02 |
| 2x | 2048 | - | fixed | 2 | 55.60 ± 0.05 | +0.0% | 28.1 | 0.0 | 0.00 |
| 2x | 2048 | 0.1 Gbps | naive | 2 | 76.70 ± 0.01 | +37.9% | 23.5 | 1.0 | 30.01 |
| 2x | 2048 | 0.1 Gbps | ours | 2 | 55.77 ± 0.01 | +0.3% | 28.1 | 0.0 | 0.00 |
| 2x | 2048 | 1 Gbps | naive | 2 | 49.94 ± 0.01 | -10.2% | 23.6 | 1.0 | 3.00 |
| 2x | 2048 | 1 Gbps | ours | 2 | 49.92 ± 0.00 | -10.2% | 23.6 | 1.0 | 3.00 |
| 2x | 2048 | 10 Gbps | naive | 2 | 47.19 ± 0.00 | -15.1% | 23.6 | 1.0 | 0.30 |
| 2x | 2048 | 10 Gbps | ours | 2 | 47.19 ± 0.01 | -15.1% | 23.6 | 1.0 | 0.30 |
| 2x | 2048 | native | naive | 2 | 46.93 ± 0.01 | -15.6% | 23.6 | 1.0 | 0.02 |
| 2x | 2048 | native | ours | 2 | 46.91 ± 0.00 | -15.6% | 23.6 | 1.0 | 0.02 |

Ours >2% slower than fixed in 0/16 runs.
Generated tokens identical across all policies/links/slowdowns for 4/4 (length, trial) groups.
Link speeds below native are emulated by padding the real GPU copy to bytes/bandwidth while generation is paused. Per-token activation traffic is not emulated (split-independent).
