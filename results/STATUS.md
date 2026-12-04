# Execution status — December 3, 2026

No actual two-GPU run was performed. No GPU performance numbers, measured split
winner, calibration severity, or placement savings are available yet. The
two requested scientific figures will be generated from accepted cluster runs;
no placeholder measurements are included.

Verified locally:
- Existing repository was empty (no commits or files).
- CPU PyTorch 2.5.1+cpu and Transformers 4.46.3 were available.
- Tiny random 28-layer Qwen2: all three splits, four distinct rows, equal and
  unequal lengths, unsplit and independent-row comparisons, greedy outputs,
  tied head replication, and output invariance with actual CPU dummy GEMMs.
- Initial float32 check: six cases passed; maximum absolute logit difference
  8.940696716308594e-08. This is fixture correctness, not real model accuracy.
- Final suite: 17 tests passed (two existing dependency warnings), including
  bfloat16 and synthetic reporting-pipeline tests. Bash syntax and the public CPU
  CLI passed. See local-validation/validation.json and pytest.xml.

Accessible TokenFlow inspected under OneDrive/Desktop/TokenFlow:
scripts/hpc-job.sh, scripts/two-gpu-sweep-job.sh, scripts/package-hpc.ps1,
src/tokenflow/provisioner/slurm.py, docs/HPC_SETUP.md, docs/HPC_LOCAL.md,
docs/HPC_14B.md, and docs/PROVIDERS.md.

Reused: source snapshot upload, Slurm edu/burst/burst with gpu:A6000:2,
Apptainer1.4.5, and the existing candidate SIF path
$HOME/vllm-runtime/containers/vllm.sif. Its availability/version has not been
remotely verified this session. TokenFlow's ordinary GPU-count setting is
tensor parallelism, so its inference worker was not reused.

Access:
- Configured spoc host rejected unattended authentication.
- TokenFlow's documented srk2211@insomnia.rcs.columbia.edu was reachable, but
  BatchMode SSH returned permission denied (publickey/gssapi/keyboard-interactive).
- Its runbook records interactive password/Duo. No credentials were requested
  in chat, no Slurm allocation was created, and no GPU computations ran locally.
- The local workstation has one RTX4060 laptop GPU, no Slurm, and CPU-only torch.
- No model was present in the local Hugging Face cache. Cluster 1.5B checkpoint
  availability remains unknown; the documented TokenFlow checkpoint is 14B.

Missing prerequisites: complete interactive Insomnia SSH/Duo; inspect the
existing SIF and local 1.5B checkpoint; prepare the pinned Transformers venv;
obtain the two-A6000 Slurm allocation. README contains the exact packaging,
smoke, paired and full-sweep commands.

Local storage: C: reached zero free bytes while implementing. A verified
task-specific source staging copy was made at D:\NetSplit-step1-staging.
No unrelated files were deleted. Consult the final response for whether the
verified source was successfully copied back to the original workspace.


## Workspace moved

The complete project now lives at D:\NetSplit, including its original Git metadata
and the verified staged implementation. Source hashes were checked after the move.
The original C: directory is empty but remains locked by the running app; no
junction was created. Older differing files are preserved under
D:\NetSplit-step1-staging\original-workspace-backup.
