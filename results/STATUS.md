# NetSplit Step 1 status

Latest independently audited snapshot: December 6, 2026, 00:56 Eastern.
**A 54/72, B 135/216, preview 9/9** are validated: five complete workload
cells plus the B4/P512 healthy baseline. All 198 accepted runs passed raw-trace,
identity and instrumentation checks; all 96 matched preview/timed comparisons
passed. Seven contributing sessions' correctness cases and raw calibration
evidence passed, including the latest frozen-size recheck ratio 1.36341.
The [five-cell results and figures](a6000-node/README.md) remain the explicitly
dated 189-run snapshot until the sixth timed group is independently verified.

The B4/P128 allocation completed successfully in 41m58s. Its strict successor
started four seconds later on the same two A6000 GPUs with another one-hour
grant. That successor passed prerequisites and finished nine additional A runs.
At the last live check, 00:59 Eastern, its B4/P512 timed group was running.
A later monitoring interruption prevents verification of the subsequent cluster
outcome. Neither failure nor completion is inferred from that loss of access.
The existing automatic continuation chain must be inspected before any resubmission.

The audited snapshot still lacks the B4/P512 timed group and both B8 prompt
lengths. Full-grid completion and its independent audit remain required.
Other hardware campaigns remain separate.

The earlier failed calibration ratio 1.34194 remains excluded, with raw evidence
preserved. The new allocation passed without changing injector size or gates.
At B4/P128, 12/16 saved 0.447 +/- 0.003 ms per batch step versus 14/14 during
sustained slowdown (three trials at matched active cache positions). Whole-decode
sustained throughput instead had its highest mean at 14/14. These windows answer
different questions; neither includes migration cost. The updated five-panel
throughput and preview recovery figures were regenerated and visually checked.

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
evidence. All twelve contributing sessions across the three saved campaign snapshots
passed, including 72 raw calibration runs. The failed calibration allocation is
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
