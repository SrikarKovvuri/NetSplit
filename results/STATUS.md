# NetSplit Step 1 status

As of December 3, 2026, Eastern time:

- Implementation and launch tooling are committed on main.
- The requested Qwen2.5-1.5B checkpoint is staged at an immutable revision.
- All 19 CPU tests passed in the actual cluster container using PyTorch
  2.8.0+cu128 and Transformers 4.46.3.
- The two-A6000 campaign is queued and its validation dependencies have passed.
- The scheduler currently estimates December 5 at 9:10 a.m. Eastern.
  This is a queue estimate, not a guaranteed start.
- Actual two-GPU benchmark runs completed: **0**.

The queued campaign runs healthy14 smoke, real-checkpoint correctness,
calibration, and three-trial paired trace checks before the full sweep.
It stops if a gate fails. A submitted Slurm job does not need an active laptop
SSH session to start.

Validated campaign code: a3f552faabd9d557179774fbcb0967382c12f1a9.
The tests include all placements, unequal prompt lengths, KV-cache ownership
logic, injector output invariance, report generation, and measured calibration
refinement. CPU tests do not validate GPU transfers, CUDA timings or real-model
outputs.

Detailed cluster logs, checkpoint identity and accounting evidence are preserved
locally and on cluster storage. They are excluded from GitHub because automatic
approval review rejected publishing internal paths and job/account metadata.

No GPU throughput figures, split winners, calibrated severity or placement
savings are available yet. Those require the queued GPU execution.
