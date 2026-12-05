# NetSplit Step 1 status

As checked December 4, 2026, evening Eastern:

- Real two-GPU correctness passed on two matching NVIDIA RTX A6000 GPUs.
- All three splits passed equal-length and unequal-length four-request cases.
- Split versus unsplit maximum absolute logit error: 0.00000572205, under the
  unchanged strict (atol=1e-4, rtol=1e-4) comparison.
- Greedy tokens matched exactly, and the injector preserved logits bitwise.
- Correctness-case injection measurably increased GPU0 stage time in all six
  cases. Those uncalibrated timings are validation evidence, not sweep results.
- Calibration passed: fixed 1664 x 1664 FP32 injector, measured reference
  GPU0 stage-time ratio 1.51171.
- All nine matched healthy/brief/sustained preview runs passed output equality,
  timing coverage and recovery checks. See [the measured preview](preview/README.md).
- The first sweep continuation rejected an interconnect mismatch before adding
  measurements. Its dependent jobs were canceled. The long reservation was
  superseded by a flexible-duration allocation on another A6000 pair.
- That new allocation is running a separate campaign. Its correctness and
  calibration passed (1664 x 1664 FP32, measured ratio 1.56258). All nine matched
  preview trials passed, and their raw evidence and figure were independently
  checked locally. The full sweep is running, with a continuation queued.
  Results from different campaign hardware are kept separate.
- The 47 tests in the frozen benchmark source passed locally and in the
  cluster container. All nine final-audit tests pass locally, including damaged
  traces and inconsistent saved outputs. The raw-evidence audit also passed
  all nine actual GPU trials in the saved prerequisite preview.
- Accepted experiment A trials: **9 / 72**, covering all three splits and
  three trials at B1/P128. Experiment B is running its first matched group;
  **0 / 216** B trials are accepted until that whole group passes.
  No full-grid split winners or placement savings are claimed yet.

## Fixed configuration and scope

The user authorized whichever suitable two GPUs become available first.
Every run still requires two matching GPUs on one node. Actual GPU names and
precision are recorded in the manifest, per-run evidence and figures.

This baseline explicitly uses FP32 model weights, FP32 KV caches and FP32
injector matrices. The injector dimension is frozen at 1664 for this campaign.
The validated pair has an NV4 interconnect; continuation jobs must match it.
Slurm allocation estimates are provisional, and no completion time is promised.

The full scope remains A: 72 short healthy trials, and B: 216 matched
healthy/brief/sustained trials over splits 14/14, 16/12, 12/16; batches 1,2,4,8;
and prompt lengths 128,512. Full validation, calibration, time-window coverage,
recovery and output invariance must pass before results are accepted.

## Resolved reference-check failure

The original BF16 L40S campaign completed a smoke run, then failed the unsplit
batched-versus-single reference check before either experiment began.
Independent CPU and A6000 diagnostics found BF16 greedy-token disagreements.
FP32 preserved all tested greedy outputs, with reference-only cross-batch
logit differences up to approximately 2.25e-4 across attention implementations.

The independent-row FP32 self-check therefore has a separate documented
(atol=1e-3, rtol=1e-4) numerical allowance. The split-versus-unsplit comparison
retains its original stricter threshold; greedy equality and exact injector
invariance remain mandatory. See docs/METHODOLOGY.md for the protocol.

Validated GPU campaign source: 5abc384e7c28.
Raw traces, diagnostics, checkpoint identity and internal accounting evidence
remain local and on cluster storage. They are excluded from GitHub; published
status contains only sanitized validation summaries.
