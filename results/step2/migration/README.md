# Step 2b: moving layers mid-request, across link speeds

Step 1 measured fixed splits. This study builds the proposal's **profiler**,
**controller** and **runtime** for one long request: it moves boundary layers
off a slowed GPU *while the answer is generating*, and only when the tokens left
repay the copy. It complements the [between-request repartitioning study](../README.md)
(policies, detectors, real GPU sharing, memory caps): see the combined summary
there. Code: `src/netsplit/migration/` (`python -m netsplit.migration ...`).

## Components

| Part | Code | What it does |
|---|---|---|
| Runtime | `migration/migrate.py` | Two-GPU contiguous split for any Qwen2 depth (0.5B: 24 layers, 1.5B: 28). `move()` pauses generation, copies the boundary layers' weights **and KV cache** to the other GPU, verifies placement, and resumes. |
| Slowdown | `migrate.Slowdown` | GPU A (device 0) gets extra work after every layer it owns, calibrated by bisection so its per-layer time becomes 1.5x/2x/3x. Default: a GPU delay kernel (`--slowdown-kind sleep`); `--slowdown-kind matmul` uses Step 1's `torch.mm` injector instead. Moving layers off GPU A really removes slowed work. |
| Link emulation | `migrate.Link` | Slower interconnects for migration copies: the real GPU copy runs, then generation stays paused until `bytes / bandwidth` has elapsed (proposal risk fallback "add the delay in our own code"). |
| Profiler | `controller.Profiler`, `migrate.probe_link` | Rolling median of per-layer GPU A/B times from CUDA events every token, plus the lowest observed step time (the CPU kernel-launch floor: predicted step time never goes below it). Link probe measures effective bandwidth; `ours` re-probes every 32 tokens and learns from each move, `ours-static` probes once. |
| Controller | `migration/controller.py` | `fixed` never moves; `naive` moves whenever another split is faster per token; `ours` moves only if `tokens_left x time_saved_per_token > 1.25 x copy_time`. Same 3% minimum gain for both dynamic policies, so the only difference is copy awareness. |
| Experiments | `migration/experiments.py` | `profile`, `recalibrate`, `sweep` (resumable), `scenarios` (link or slow GPU changes mid-request), `run`, `report`, `simulate`. |
| Simulator | `migration/simulate.py` | Same controller code driven by measured profile numbers; dense break-even map and the fallback if GPUs are unavailable. Always labelled simulated. |

Memory caps are emulated as a maximum number of layers per GPU (default: the
initial 16 of 28, so the controller can move 16/12 -> 12/16, as in the proposal).
Weights and KV cache are bf16.

## Experiment grid (default)

Slowdown 1.5x/2x/3x starting at decode step 32 and lasting to the end; output
length 512 and 2048 tokens; links native, 10, 1, 0.1 Gbps; policies naive and
ours on every link plus fixed; batch 1; 2 trials. Measured: end-to-end latency,
TTFT, per-token latency p50/p95/p99, number of moves, copy/pause time, and the
generated tokens (checked identical across policies).

## Running on Insomnia

    bash scripts/migration-setup.sh             # login node, once: venv + both models on scratch
    sbatch scripts/migration.sbatch 1.5B        # profile + sweep + report
    sbatch scripts/migration.sbatch 0.5B --factors 2

Results go to `/insomnia001/depts/edu/users/$USER/step2/qwen-<size>/`:
`profile.json`, `runs.jsonl`, `SUMMARY.md`, `break-even.png`,
`latency-by-link.png`, `trace.png` (and `dynamic.jsonl`, `DYNAMIC.md`,
`dynamic.png` for `--scenarios`).

## Results (two RTX A6000, bf16, batch 1, 2 trials per cell)

| Directory | What |
|---|---|
| `qwen-1.5B/` | Full grid (1.5x/2x/3x x 4 links x 512/2048 tokens) and the four changing-condition scenarios (`DYNAMIC.md`, `dynamic.png`). |
| `qwen-0.5B/` | Full grid for Qwen2.5-0.5B. |
| `qwen-1.5B-matmul/` | Cross-check: 1.5B 2x grid with Step 1's matmul slowdown (size 4224 -> 2.03x). Within 1 point of the delay-kernel results. |

Headline: on fast links ours is 15-17.5% (1.5B) and 18-23% (0.5B) faster than
fixed; on a 0.1 Gbps link naive is 39-207% slower than fixed while ours stays
within 1%; at 2x/3x ours was never more than 2% slower than fixed (0/64). Ours
moves even on 0.1 Gbps when enough tokens remain (0.5B, 3x, 2048 tokens: -7.3%).
With a live link estimate, ours wins when the link recovers mid-request (-11.2%
vs +0.3% for ours-static) and avoids the copy when it drops (+4.7% probe cost vs
+207%). It loses (+5.3%) when the slow GPU switches from A to B after a 1 Gbps move.
At 1.5x all policies are within about 3% (worst case for ours +2.1%).

Raw per-token logs are committed gzipped (`*.jsonl.gz`); `python -m
netsplit.migration report --output <dir>` regenerates the summaries and charts from
them. Files named `excluded-*` are kept for the record and are not in any
summary: 1.5B 1.5x runs whose first calibration reached only 1.04x, 0.5B 1.5x
runs from before the launch-floor fix, and a matmul run whose calibration search
stopped at size 512 (1.07x). All three were re-run.

Locally (CPU): `python -m pytest tests/test_migration.py`.
