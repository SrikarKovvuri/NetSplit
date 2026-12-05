# NetSplit Step 1 status

As checked December 4, 2026, at approximately 7:40 p.m. Eastern:

- The two-L40S campaign started at 3:17 a.m. and failed at 3:19 a.m. Eastern.
- A two-GPU healthy smoke run completed. This is not a completed experiment.
- Correctness validation stopped on the unsplit reference model's batched versus
  individual-request logit comparison, before the split-model comparisons.
- The failing comparison had 644 of 151936 elements outside the existing
  tolerance; its maximum absolute difference was 0.21875.
- Neither experiment A nor experiment B began. No split winners or placement
  savings can be reported.
- All 25 CPU tests had passed locally and in the cluster container. Those
  checks did not catch this real-checkpoint GPU validation failure.

The correctness thresholds remain unchanged. A separate single-L40S diagnostic
compares batched and individual reference inference in BF16 and FP32, records
per-step logit errors and greedy agreement, and identifies divergent generated
prefixes. It does not accept benchmark runs or replace the campaign gate.

The intended full scope remains experiment A (72 healthy trials) and experiment
B (216 matched healthy/brief/sustained trials), after successful validation and
hardware-specific calibration. A full campaign must be resubmitted after the
validation failure is understood and resolved.

Detailed cluster evidence remains local and on cluster storage; raw internal
paths and job/account metadata are excluded from GitHub. Benchmark numbers
will not be inferred from diagnostic or CPU fixture output.
