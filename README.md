# NetSplit — Step 1

Fixed contiguous transformer-layer placement for Qwen2.5-1.5B-Instruct on two
matching CUDA GPUs on one Columbia Insomnia Slurm node. No migration, controller,
serving API, tensor parallelism, or crash recovery.

**Complete and independently validated:** Experiment A 72/72, Experiment B
216/216, and nine preview runs on two matching RTX A6000 GPUs with a NODE
interconnect and FP32 weights/KV caches. The final Slurm job completed
December 6, 2026, 06:16 Eastern. The strict full-grid audit passed all 297 runs,
150 matched slowdown/control checks, and nine contributing allocations'
correctness/calibration evidence. No configurations are missing.

During sustained slowdown, 12/16 had the lowest mean batch-step latency at
matched active cache positions for all eight workloads, saving 0.382-0.661 ms
per batch step versus 14/14. Whole-decode rankings vary with batch size and
timing window. Migration cost is not measured.

See the [complete results and two figures](results/a6000-node/README.md),
[machine-readable audit](results/a6000-node/audit.json),
[reproducibility metadata](results/a6000-node/provenance.json), and
[requirement-by-requirement completion evidence](docs/STEP1_COMPLETION.md).
Raw results and full provenance are preserved locally and on the cluster.
The earlier [A6000/NV4](results/sweep/README.md), [H100/SYS](results/h100/README.md),
and [preview](results/preview/README.md) results remain separate historical
campaigns. No hardware profiles were merged. CPU fixtures are software tests,
not measurements of Qwen 1.5B accuracy or GPU performance.

Step 2 has two complementary studies; see [Step 2 results](results/step2/README.md)
for both and how they fit together. Between-request repartitioning (movable
splits, decision rules, detectors, simulator and live runs) is in
`src/netsplit/step2`. Mid-request migration across link speeds (cost-aware
controller, live link estimate, break-even map on Qwen2.5-1.5B and 0.5B) is in
`src/netsplit/migration`; see [its results](results/step2/migration/README.md).

## Entry points

Python 3.10+, CUDA-enabled PyTorch 2.5 or later, and **Transformers 4.46.3**.
The explicit layer runner uses that pinned version's Qwen2/cache interface.
The local CPU validation used PyTorch 2.5.1+cpu. Cluster PyTorch compatibility
must pass the GPU smoke/correctness gates before a sweep is accepted.

With dependencies available:

    python -m pip install -e ".[test]"
    python -m netsplit.cli cpu-check --output results/cpu-check
    python -m pytest -q

The packaged HPC path uses PYTHONPATH=src instead of installing the project.
A single run, **inside the two-GPU Slurm allocation**, is:

    python -m netsplit.cli run --model "$NETSPLIT_MODEL" --output results/single-14 \
      --split 14 --batch 4 --prompt-tokens 128 --output-tokens 256 \
      --condition healthy --matrix-size 1024 --matrix-dtype float32 --dtype float32 --seed 1234

The 1024 matrix here is an uncalibrated smoke parameter, not a claimed severity.
Options also include --dtype, --trial, --warmup, and --revision.
Existing local checkpoint directories and locally cached hub snapshots are
preferred. Downloads are disabled unless --allow-download and --revision are
explicitly provided. GPU commands require SLURM_JOB_ID, one node, and exactly
two visible GPUs matching --gpu-model (default "RTX A6000"; also "L40S" or "any").

## Insomnia: copy-paste workflow

For an attended campaign, use the [WSL SSH socket workflow](docs/WSL_ACCESS.md)
so uploads, Slurm submission and monitoring reuse one password/Duo login.
[Current campaign status](results/STATUS.md) records actual job progress.

These Slurm defaults come from the accessible TokenFlow scripts, not a new
validation of current cluster policy: account edu, partition burst, QoS burst,
gres gpu:A6000:2, Apptainer module apptainer/1.4.5. Override sbatch flags if the
account's current allocation requires it.

From a local PowerShell terminal, complete password/Duo yourself when prompted:

    .\scripts\package-hpc.ps1 -Login srk2211@insomnia.rcs.columbia.edu
    ssh srk2211@insomnia.rcs.columbia.edu

The packager prints the exact mkdir/tar/cd command for its source snapshot.
Run that command on the login node, then:

    bash scripts/probe-hpc.sh
    # Run setup inside an allocation; the preparation job also stages weights.
    campaign="/insomnia001/depts/edu/users/$USER/netsplit-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$campaign"
    prep=$(sbatch --parsable scripts/prepare.sbatch "$campaign")
    sbatch --dependency=afterok:$prep scripts/campaign.sbatch "$campaign" sweep --dtype float32 --matrix-dtype float32

For the L40S campaign, override the Slurm GPU resource and the runtime guard together:

    sbatch --gres=gpu:l40s:2 --mem=24G scripts/campaign.sbatch "$campaign" sweep --gpu-model L40S --dtype float32 --matrix-dtype float32

To take the first available matching pair, use:

    sbatch --gres=gpu:2 --mem=24G scripts/campaign.sbatch "$campaign" sweep --gpu-model any --dtype float32 --matrix-dtype float32

The runtime still requires two matching GPU models on one node. Actual GPU
names and weight dtype are recorded in manifests and figure titles. Keep a
complete campaign on one hardware/precision configuration.

When existing validated campaigns are available, the flexible launcher can use
the first matching GPU pair offered by Slurm while preserving compatible work:

    sbatch scripts/opportunistic-resume.sbatch "$campaign" /absolute/prior/campaign /absolute/other/campaign

Submit from the source tree, use `sbatch --chdir=/absolute/source`, or export
`NETSPLIT_SOURCE_ROOT=/absolute/source`. The launcher validates the execution
source directory and passes it to downstream scripts; Slurm's original submission
directory may differ when `--chdir` is used. Run `bash tests/check-launch-directory.sh`
for the synthetic directory-handling regression checks.

It prefers the saved campaign with the most accepted runs on the allocated
hostname, GPU models and interconnect. Full source, model and runtime identity
checks still run inside the container. If none matches, it creates an independent
campaign and repeats all prerequisites; results from different hardware are not
merged. The FP32 launcher uses the granted wall time to cap work, and interrupted
comparison groups remain unaccepted and restart as a whole. For an immutable
older source snapshot, set NETSPLIT_SELECTOR to the uploaded select-resume.py path.

To keep a partial campaign moving across laptop disconnections, also export
`NETSPLIT_CHAIN_HELPER` (the absolute uploaded `queue-continuation.py` path) and
`NETSPLIT_CHAIN_LAUNCHER` (the immutable uploaded `opportunistic-resume.sbatch`
path) when submitting the flexible launcher. Its default request is eight hours,
with a one-hour minimum for backfill. After a successful partial sweep that
finishes at least one whole workload cell, it submits one dependent continuation
on the same node, preserving the successful allocation's partition and QoS.
The continuation requires the same saved hardware profile and
repeats all frozen runtime, correctness and calibration checks. A failed gate,
no progress, an ambiguous scheduler response, or a complete grid stops the chain.
Submission records live in the private campaign directory. Each successor waits
for its predecessor to finish successfully, so the chain uses at most two GPUs.
Inspect these records and Slurm before manually submitting a duplicate. A complete
grid still requires the independent final audit and report before claiming success.

This runs both full experiments: A (72 healthy trials) and B (216 matched
healthy/brief/sustained trials), plus calibration and validation. The injector
is calibrated afresh on the selected hardware; its measured matrix size stays
fixed throughout that campaign. Actual GPU names label the manifest, report,
and figures. L40S measurements are a separate hardware baseline, not A6000 results.

Preparation uses a CPU-only allocation. Wait for NETSPLIT_ASSETS_READY in its log;
the dependent two-GPU campaign then performs smoke/correctness before expansion. The model path is saved
in $campaign/manifests/model-path.txt. Then set NETSPLIT_RUNTIME=$campaign/runtime,
NETSPLIT_RESULTS=$campaign/runs, and NETSPLIT_MODEL to the saved model path.

If Apptainer reports `squashfuse not found` and converts the SIF to a temporary
sandbox, large images can consume much of a short allocation before Python starts.
`scripts/setup-squashfuse.sh` stages the official Apptainer 1.4.5 helper and Rocky
Linux 8 libfuse3 in a user-owned directory, verifying pinned package SHA-256 hashes.
It extracts only the helper and its library; the SIF and benchmark stay unchanged.
The private library path applies only to the helper process.

```bash
bash scripts/setup-squashfuse.sh "$NETSPLIT_RUNTIME/squashfuse-1.4.5"
export PATH="$NETSPLIT_RUNTIME/squashfuse-1.4.5/bin:$PATH"
# Inside a Slurm allocation, with apptainer/1.4.5 loaded:
apptainer exec --cleanenv "$NETSPLIT_SIF" /bin/true
```

The probe must succeed without `Converting SIF file to temporary sandbox`.
Ensure the helper remains on PATH in batch jobs and their continuations. On the
Insomnia A6000 allocation, a direct-mount probe opened the existing image in one
second; unpacking had already consumed over 27 minutes. This is a launch-time
check, not an inference performance result. The compute node must permit FUSE
and supply the helper's remaining libraries (`ldd` can verify them).

The setup reuses $HOME/vllm-runtime/containers/vllm.sif and creates an isolated
venv over its existing PyTorch. It installs the pinned Transformers interface
without modifying the SIF or TokenFlow's serving environment. Internet/wheel
access is needed for this one-time dependency setup. NETSPLIT_SIF and
NETSPLIT_RUNTIME can override those paths.

Inspect the probe's config.json candidates. The old TokenFlow model is **14B**;
it is not a substitute for this experiment. Set the verified 1.5B checkpoint:

    export NETSPLIT_MODEL="$HOME/vllm-runtime/models/qwen2.5-1.5b-instruct"
    test -r "$NETSPLIT_MODEL/config.json"

That is a candidate path, not a remotely verified existing directory.
If absent, obtain an immutable Qwen/Qwen2.5-1.5B-Instruct snapshot first
(roughly 3 GB of bfloat16 weights plus tokenizer/config files). A native
Hugging Face snapshots/COMMIT directory is supported, with its blobs directory
mounted too. All weight and config hashes are logged, including local copies
that lack revision metadata.

Smoke run (healthy 14/14 first, then real-checkpoint correctness for all splits):

    sbatch --time=00:30:00 scripts/step1.sbatch smoke --dtype float32 --matrix-dtype float32

Full ordered sweep (also repeats smoke and correctness before calibration):

    sbatch --time=06:00:00 scripts/step1.sbatch sweep --dtype float32 --matrix-dtype float32

For only calibration plus the first three-trial healthy/brief/sustained group:

    sbatch --time=02:00:00 scripts/step1.sbatch paired --dtype float32 --matrix-dtype float32

A full sweep contains 72 short healthy trials and 216 timed paired trials,
plus correctness, calibration, pilots, and a nine-run preview. Runtime depends
on measured speed, queue availability and reruns; six hours is a request, not
a guaranteed completion time. Results persist under results/job-JOBID/campaign.
A failed or timed-out job does not erase completed runs.

Inspect:

    squeue -u "$USER"
    tail -f slurm-JOBID.out

Generate the report again after copying results to a machine with dependencies:

    python -m netsplit.cli report --output results/job-JOBID/campaign

## What is measured

- Python indices [:14]/[14:], [:16]/[16:], and [:12]/[12:] implement the report's
  one-based 14/14, 16/12, and 12/16 splits.
- Embeddings/rotary preparation stay on GPU 0; normalization/head stay on GPU 1.
  A tied head is cloned into an equal frozen weight replica on GPU 1.
- Every layer retains its K/V tensors on its owner. Runtime parameter/buffer
  placement and all 28 cache devices/dtypes are verified and logged.
- Distinct tokenized prompts are saved exactly and reused across paired runs.
  EOS is ignored; every row generates exactly the configured number of tokens.
  The first token comes from prefill; the remaining N-1 are cached decode steps.
- Both GPUs execute sequential stages for each batch. A batch of B is B active
  requests, not B independent benchmark runs or a pipeline of microbatches.
- Healthy controls allocate the same injector scratch buffers. When active, one
  preallocated torch.mm(out=...) executes after every GPU 0 layer on its stream.
- Decode begins after warmup and prefill. Brief and sustained gates use a host
  monotonic clock at each synchronized token step: [10,11) and [10,40) seconds.
  CUDA events record the first and last actual injected operations. Whole-step
  gating can cross a requested boundary by about one batch step; logs expose it.
- GPU 1 timing starts after boundary/metadata copies finish. Its compute metric
  excludes waiting for GPU 0. Layers 13–14 and 15–16 have group event boundaries;
  injected work is included. There is no per-layer timing synchronization.
- Host token delivery synchronizes once per batch step so queued GPU work cannot
  drift away from the wall-clock injection schedule. Trace event times are
  resolved after the timed run. Token delivery means token IDs ready in host
  memory, not network serving or text detokenization.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for metric intervals, calibration,
matching, tolerances, output schema and interpretation.

## Deliverables produced by a successful campaign

Each run preserves config.json, workload.json, metadata.json, result.json and
trace.jsonl. The campaign also preserves correctness.json, calibration.json,
trace-check JSON, a manifest of accepted/abandoned runs, and gaps.json.

The report writes throughput-by-split.png (mean ± sample SD across three trials)
and slowdown-recovery.png (both brief and sustained traces). summary.json,
slowdown-effects.json, active-placement-comparison.json and placement-savings.json support comparison by batch,
prompt size, split, condition and trial. REPORT.md states which split had the
highest observed mean and the matched milliseconds saved by already using
12/16 instead of 14/14. No figures or winners are fabricated if GPU data is absent.

## Continue in shorter allocations

After a complete paired preview has passed, continue the same campaign with
one complete batch/prompt cell per allocation. Both experiments still cover
the full original grid; a cell contains nine healthy A trials and 27 matched
B trials. Keep allocations on the original node and GPU model.

    export NETSPLIT_RESUME_ROOT="/absolute/path/to/validated/campaign"
    sbatch --partition=short --qos=free --nodelist=ORIGINAL_NODE \
      --gres=gpu:A6000:2 --mem=24G --time=01:00:00 scripts/campaign.sbatch \
      "$campaign" sweep --resume --max-cells 1 --dtype float32 --matrix-dtype float32

Submit later cells with --dependency=afterok:PREVIOUS_JOB and
--kill-on-invalid-dep=yes. There are eight batch/prompt cells. The last
successful continuation reports sweep_complete; earlier ones report
sweep_partial and retain explicit gaps.

Resume checks model file hashes, precision, node, GPU models, interconnect,
driver/runtime, seed and unchanged benchmark/runner/correctness code.
Orchestration/report code may evolve without silently changing measured kernels.
Every allocation reruns real correctness and rechecks the frozen matrix size
with three calibration pairs. The injector is never resized on resume.
Incomplete paired groups restart wholly; partial healthy groups also restart.
The Slurm wrapper takes an exclusive lock and manifest replacement is atomic.

## Final evidence audit

After a completed full sweep, run `python -m netsplit.audit /path/to/campaign`.
The read-only audit requires all 72 experiment A trials, all 216 experiment B
trials, and the nine prerequisite preview trials. It rechecks saved identity,
workload/output hashes, trace lengths and timing coverage, matched outputs,
and the three-placement active-window comparison. Each accepted run must also
map to a saved allocation session whose six correctness cases pass. The audit
recomputes that session's three calibration-pair ratios from the raw measurements,
checks injection activity and frozen configuration, and rejects missing or
mismatched prerequisite evidence. It inspects the actual correctness run's saved
report; it does not reconstruct unsaved logits or replace the GPU check.
A partial campaign cannot pass this command. Review the figures and interpretation alongside the audit.

For flexible Slurm reservations, `scripts/resume-cells.sbatch` takes the campaign
directory and existing output directory, followed by normal benchmark options.
It reads the granted allocation end time and caps the number of complete cells
at one per 50 minutes, with a three-minute setup allowance. The estimate is
provisional; measured coverage and identity checks still determine acceptance.
It requests up to six hours with a one-hour minimum, so short backfill slots can
make progress without routinely beginning another whole group near the deadline.

To back up a live campaign without racing manifest updates, run:

    python3 scripts/snapshot-results.py "$NETSPLIT_RESUME_ROOT" \
      "$campaign/manifests/results-snapshot.tar.gz" --logs "$campaign/logs"

The archive captures the committed manifest, finished run files, known abandoned
attempts, allocation metadata, and available log prefixes. Accepted runs without
a complete result or trace cause an error. Archives contain private cluster and
workload metadata: retain them locally or on cluster storage, outside Git.
