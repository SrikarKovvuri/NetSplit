# NetSplit Step 1 status

As of December 3, 2026, 11:15 p.m. Eastern:

- Both full experiments are queued on two L40S GPUs on one node.
- Experiment A: 72 healthy trials across all splits, batch sizes and prompts.
- Experiment B: 216 matched healthy/brief/sustained trials across the same grid.
- The previous pending A6000 campaign has been canceled.
- All 25 CPU tests passed locally and in the actual cluster container.
  The cluster runtime uses PyTorch 2.8.0+cu128 and Transformers 4.46.3.
- The requested Qwen2.5-1.5B checkpoint is staged at an immutable revision.
- The actual queued job currently estimates December 4 at 9:06 a.m. Eastern.
  Earlier dry-run estimates were optimistic. This remains a changing queue
  estimate, not a guaranteed start or completion time.
- Actual two-GPU benchmark runs completed: **0**.

The full campaign runs healthy14 smoke, real-checkpoint correctness on all
three splits, fresh hardware-specific calibration and three-trial paired trace
checks before expanding. It stops if a gate fails. Both experiments retain
the original workloads and timing protocol; the measured injector size stays
fixed throughout the L40S campaign. Manifests, figures and reports identify
the actual GPU names. These will be L40S results, not A6000 measurements.

Validated campaign code: ec73c4244e0bf0592f43d903b4dab0a2980ef034.
CPU tests cover placement logic, unequal prompt lengths, KV-cache ownership,
injector output invariance, report generation, measured calibration refinement,
and selection of the exact GPU model. CPU tests do not validate GPU transfers,
CUDA timings or real-model outputs.

The full timed experiment alone requires at least 162 minutes of decode,
plus experiment A, setup, calibration, validation and possible retries.
A submitted Slurm job can start and run without an active laptop SSH session.

Detailed cluster logs, checkpoint identity and accounting evidence are preserved
locally and on cluster storage. They are excluded from GitHub because automatic
approval review rejected publishing internal paths and job/account metadata.

No GPU throughput figures, split winners, calibrated severity or placement
savings are available yet. Those require the queued GPU execution.
