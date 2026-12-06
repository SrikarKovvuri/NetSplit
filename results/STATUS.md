# NetSplit Step 1 status

Latest check: December 6, 2026, 00:16 Eastern. The matching two-A6000/NODE
continuation started at 00:09 after 5h44m in the queue, with a one-hour grant.
Its unchanged 1536-square FP32 calibration recheck passed at ratio 1.37819.
The independently audited snapshot is now **A 45/72, B 108/216, preview 9/9**:
four complete workload cells plus the B4/P128 healthy baseline. All 162 accepted
runs passed raw-trace, identity and instrumentation checks; all 78 matched
preview/timed comparisons passed. All six contributing sessions' correctness
cases and raw calibration evidence passed. B4/P128 timed trials are running;
those unfinished comparisons are not included in the accepted totals.

The [A6000/NODE figures and measured comparisons](a6000-node/README.md) remain
the explicitly dated four-cell, 153-run snapshot until the next full timed cell
passes. The latest raw snapshot is preserved locally with all seven allocation
directories. Both experiments and the independent full-grid audit remain incomplete.

The previous continuation stopped at its calibration prerequisite: ratio 1.34194
missed the unchanged 1.35 minimum. No experiment runs were accepted from that
allocation; its raw evidence is preserved separately. The new allocation passed
without changing the frozen injector or gates. Other hardware campaigns remain
separate. Further queue time is unknown; one successful partial allocation queues
a strict continuation for the remaining cells.

Measured 14/14-to-12/16 active-window savings are 0.612 +/- 0.016 ms for B1/P128,
0.568 +/- 0.083 ms for B1/P512, 0.661 +/- 0.043 ms for B2/P128, and
0.626 +/- 0.019 ms for B2/P512, per batch step (three trials each). Both prompt
lengths for batches 4 and 8 remain incomplete. The actual four-cell throughput
figure was regenerated and visually checked in its two-column layout.

The preceding one-hour allocation spent more than 27 minutes unpacking its SIF.
A direct-mount helper opened the same image in a one-second launch probe, and the
allocation then completed the preview and first A cell. Slurm stopped it at the
wall-time limit with 14 finished and one interrupted B run; none of that incomplete
27-run group was accepted. Raw evidence is preserved locally and on the cluster.
The normal resume path recorded the abandoned group, then repeated all 27 runs successfully.

The first continuation attempt exited before model execution because its original
submission directory differed from its execution source directory. The corrected
submission started immediately on the same hardware profile with a 45-minute grant.
The launcher now honors the execution directory or an explicit NETSPLIT_SOURCE_ROOT
and validates it before starting. Three directory regression cases and the seven
existing WSL launcher scenarios passed. The pinned mount-helper installer also
passed fresh-install, cached-byte verification and modified-helper rejection checks.
These launch changes do not alter the checkpoint, benchmark core or result gates.

The H100 allocation completed successfully in 54m29s within a one-hour grant.
Its separate campaign has 45 accepted runs (A 9/72, B 27/216, preview 9/9), all
independently audited. [H100 results and figures](h100/README.md) remain separate.
Its reference calibration ratio was 1.45884, with all correctness, preview,
timing, output-invariance and instrumentation checks passing.

The cluster-side launcher queues one strict, same-node dependent successor after
successful partial progress. Failed validation, no progress and ambiguous
submission responses stop the chain. It never merges hardware campaigns.
Eighteen selector/continuation tests passed previously. All remaining experiment
cells and the final full-grid audit are still required.

The prerequisite audit now independently reconciles accepted runs with their
contributing sessions, all six correctness cases, and the raw three-pair calibration
evidence. All eleven contributing sessions across the three saved campaign snapshots
passed, including 66 raw calibration runs. The failed calibration allocation is
not a contributing session and is retained separately. Forty-three audit tests pass, including
missing sessions, foreign calibration records, incorrect injector activity, changed
outputs and inconsistent reported ratios. This is additional partial-evidence
validation; it does not establish full-grid completion.

The following A6000 snapshot was captured December 5, 2026, 00:28 Eastern:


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
- That new allocation started a separate campaign. Its correctness and
  calibration passed (1664 x 1664 FP32, measured ratio 1.56258). All nine matched
  preview trials passed, and their raw evidence and figure were independently
  checked locally. This campaign has partial accepted sweep results.
  Results from different campaign hardware are kept separate.
- The 47 tests in the frozen benchmark source passed locally and in the
  cluster container. All 43 final-audit tests pass locally, including damaged
  traces, inconsistent outputs, request timings, injector counts, memory and KV placement. The raw-evidence audit also passed
  all nine actual GPU trials in the saved prerequisite preview.
- Audited experiment A trials in this snapshot: **36 / 72**, covering all three splits and
  three trials at B1/P128, B1/P512, B2/P128 and B2/P512.
- Audited experiment B trials: **81 / 216**, covering all three splits, all
  three conditions and three trials at B1/P128, B1/P512 and B2/P128. All 54
  slowdown/control checks passed, including output equality, injection timing
  and recovery drift.
- All 126 captured accepted runs (including nine preview trials) passed an independent
  local audit of workload/output hashes, trace lengths, timings and identity.
  The expanded instrumentation audit also passed all 126 runs: per-request
  latency, layer-group timers, memory peaks, injector counts and cache placement.
- The fourth allocation passed all prerequisites (latest frozen-size calibration
  ratio 1.43773) and completed the B2/P512 healthy baseline. Its timed comparison
  was stopped early after two matched checks failed the pre-injection drift gate.
  Both failures used the same unusually slow healthy control; their before ratios
  were about 0.706, outside the required 0.8-1.2 range. Outputs and recovery passed.
- The entire timed attempt is excluded: 21 finished runs and one interrupted run
  are retained with the diagnostic evidence. All 27 timed trials will be repeated
  under unchanged settings and gates when this campaign resumes. The pinned
  requests were superseded by one flexible request for two matching GPUs.
  It will resume a compatible saved campaign, or begin an independent campaign
  with all prerequisites repeated. No complete-grid conclusion is claimed.

## Fixed configuration and scope

The user authorized whichever suitable two GPUs become available first.
Every run still requires two matching GPUs on one node. Actual GPU names and
precision are recorded in the manifest, per-run evidence and figures.

This baseline explicitly uses FP32 model weights, FP32 KV caches and FP32
injector matrices. The earlier A6000/NV4 campaign freezes the injector dimension at 1664.
The H100/SYS campaign also uses 1664; the newer A6000/NODE campaign uses 1536.
Each continuation must match its own saved hardware and frozen configuration.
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

Earlier prerequisite-preview source: 5abc384e7c28. Current resumable sweep
source: 2db7a1153a12; dispatch helpers are versioned separately.
Raw traces, diagnostics, checkpoint identity and internal accounting evidence
remain local and on cluster storage. They are excluded from GitHub; published
status contains only sanitized validation summaries.

## First accepted workload comparisons (partial results)

The [audited partial figures and machine-readable summaries](sweep/README.md)
cover the same captured snapshot below.

For B1/P128, 12/16 saved **1.116 +/- 0.018 ms per batch step** versus 14/14
during sustained slowdown (mean and sample SD across three trials). Comparisons
use the same active decode indices and identical outputs. Whole-decode sustained
throughput was 43.70 tokens/s at 12/16 versus about 43.00 at 14/14.

At B1/P512, the corresponding active-window saving was **1.043 +/- 0.063 ms
per batch step**, also across three trials. 12/16 had the lowest mean active
step latency among the three placements at both prompt lengths.

At B2/P128, 12/16 saved **1.040 +/- 0.055 ms per batch step** versus 14/14
during sustained slowdown, across three trials. It also had the lowest mean
active step latency among the three placements in this cell.

Healthy placements were close relative to trial variation. P512 whole-decode
throughput had more variation, including higher post-injection latency in one
12/16 sustained trial; all trials are retained. Highest whole-run means should
not be treated as reliable winners when variation overlaps. The other five
timed workload cells remain unfinished. No migration cost is included; this
measures the benefit of already using the placement.
