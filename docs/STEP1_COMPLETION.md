# Step 1 completion evidence

Verified December 6, 2026 against the original Step 1 request. The user's later
instruction permitted whichever matching two GPUs finished fastest; the completed
campaign uses the originally requested two same-node RTX A6000 GPUs. The other
hardware campaigns were not combined with it.

1. **Environment and identity.** All 297 accepted runs are actual Slurm two-GPU
   measurements on one compatible A6000/NODE profile. Metadata preserves model
   file hashes, revision, weight/KV dtype, runtime, GPU identities/topology and
   source hashes. All ten allocation records have the same container checksum.
   [Public provenance](../results/a6000-node/provenance.json) contains sanitized
   reproduction metadata; raw records remain in the private archive. The existing
   TokenFlow Apptainer image and Slurm setup were reused; explicit layer placement
   is implemented independently of vLLM tensor parallelism.

2. **Fixed placement and batching.** [runner.py](../src/netsplit/runner.py) implements
   Python layers[:s]/layers[s:] for s=12,14,16, an explicit hidden-state boundary
   copy, local per-layer KV caches, GPU0 embeddings/rotary and GPU1 norm/head.
   Tied head weights are replicated and checked equal. Runtime placement and
   all 28 cache shapes/devices/dtypes passed the raw audit. Batch rows start
   together, use distinct saved tokenized prompts, and greedily generate fixed
   lengths with EOS ignored. No dynamic migration is implemented or measured.

3. **Both full experiments.** The final auditor verifies the exact unique
   configuration/trial set: A=72 with 256 outputs, B=216 across three conditions,
   plus nine preview runs. All eight batch/prompt cells have all three splits
   and three trials. [gaps.json](../results/a6000-node/gaps.json) is empty.
   Paired inputs, generated outputs and output lengths match across placements,
   conditions and trials; token/workload hashes and raw traces were recomputed.

4. **Injector and windows.** Three equal scratch matrices are preallocated even
   for healthy controls. The unchanged runner executes torch.mm(out=...) after
   each GPU0 layer on its compute stream. Dimensions 1664 and 1536 were measured;
   1536 was frozen after passing the documented 1.35-1.65 calibration range.
   Nine contributing sessions' three-pair calibrations were independently
   recomputed. Six additional raw initial-candidate runs were also checked.
   All 150 matched checks passed output invariance, injection coverage, measured
   slowdown, pre-injection drift and recovery. Every accepted timed run includes
   the requested window and at least five seconds of recovery. The fixed severity
   varies by workload; [slowdown summaries](../results/a6000-node/slowdown-effects-summary.json)
   report that variation instead of assuming an exact 50% overhead.

5. **Instrumentation.** [audit.py](../src/netsplit/audit.py) reconciles per-request
   latency/TTFT/ITL with monotonic host timestamps, prefill/decode separation,
   B*(N-1)/decode-time throughput, cache positions, GPU stages, layer groups
   13-14 and 15-16, copies, injection counts, and baseline/peak memory. Source
   review confirms CUDA events on the owning streams, GPU1 timing after input
   readiness, injected work inside layer/group timers, and no per-layer timing
   synchronization. The five measured core source files remain unchanged from
   frozen revision 2db7a1153a12871e52ea8680f5b17f546030444a.

6. **Correctness and execution order.** Each contributing allocation has six
   actual-checkpoint cases: three splits with equal and left-padded unequal
   four-row prompts, compared against unsplit and individual-row references.
   All 54 cases passed stated logit tolerances, exact greedy agreement and
   bitwise injector invariance. The initial smoke, correctness, calibration,
   three-trial paired preview and trace checks preceded the full sweep. At least
   two warmups precede every accepted run. The archive preserves the initial
   preview evidence, all continuation prerequisites and excluded attempts.

7. **Deliverables and limits.** [README](../README.md) provides configurable CLI,
   smoke/full-sweep Slurm commands and setup instructions. Per-run JSON, exact
   workloads and per-step traces are preserved locally and remotely with matching
   archive SHA256. The [final report](../results/a6000-node/README.md) includes
   eight-cell throughput with sample SD, representative brief/sustained recovery
   traces, healthy and slowed rankings, batch/prompt dependence, and measured
   14/14-to-12/16 savings. Both final figures were visually inspected. The 72
   active-window trial rows and 24 aggregate rows are complete. There is no
   migration-cost estimate, cross-hardware speedup claim, or significance claim
   based only on the highest mean.

The [machine-readable final audit](../results/a6000-node/audit.json) was produced
by the strict full-grid audit, not by the partial-progress checker. Reproduce it
with the private campaign directory available:

```bash
python -m netsplit.audit /absolute/path/to/campaign
python -m netsplit.cli report --output /absolute/path/to/campaign
```

These commands verify saved evidence and regenerate reports; they do not replace
the real GPU correctness and performance runs. The final data audit passed after
all jobs completed. Earlier software checks passed for the frozen benchmark
(47 tests), prerequisite/final-audit logic (43), selector/continuation (18), report
logic (5), and launch-directory/WSL scenarios (10); these are separate historical
checks, not a newly claimed combined test-suite run.
