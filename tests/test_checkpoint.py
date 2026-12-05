"""Synthetic checkpoint fixtures test bookkeeping, never GPU measurements."""
import json
from pathlib import Path
import pytest
from netsplit.checkpoint import CORE_FILES, cell_keys, load_checkpoint, run_key, validate_identity


def metadata():
    return {"gpu_names": ["NVIDIA RTX A6000"] * 2, "hostname": "SYNTHETIC-NODE",
            "torch": "test", "transformers": "test", "cuda_runtime": "test", "cudnn": 1,
            "attention": "sdpa", "tf32_matmul": False, "peer_access": [True, True],
            "gpu_topology": {"stdout": "GPU0 GPU1\nGPU0 X NV4\nGPU1 NV4 X"},
            "model": {"files": [{"name": "fixture", "sha256": "synthetic"}],
                      "weight_dtypes": ["torch.float32"]},
            "source_sha256": {"src/netsplit/" + name: "fixed" for name in CORE_FILES}}


def manifest():
    return {"status": "paired_complete", "accepted_runs": [], "failed_attempts": [],
            "seed": 1234, "matrix_dtype": "float32", "model_dtype": "torch.float32",
            "gpu_names": ["NVIDIA RTX A6000"] * 2,
            "planned_splits": [14, 16, 12], "planned_batches": [1, 2, 4, 8],
            "planned_prompt_tokens": [128, 512], "trials": 3,
            "calibration": {"passed": True, "chosen_size": 1664}}


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def add_run(root, m, key, number):
    purpose, batch, prompt, split, condition, trial = key
    name = f"{number:04d}-{purpose}-s{split}-b{batch}-p{prompt}-{condition}-t{trial}"
    cfg = dict(zip(("purpose", "batch", "prompt_tokens", "split", "condition", "trial"), key))
    cfg.update(seed=1234, matrix_size=1664, matrix_dtype="float32", output_tokens=256)
    write(root / name / "result.json", {"config": cfg, "actual_two_gpu_run": True,
          "coverage": {"complete": True}, "decode_elapsed_s": 55})
    write(root / name / "metadata.json", metadata())
    (root / name / "trace.jsonl").write_text("{}\n")
    m["accepted_runs"].append(name)
    return name


def fixture(root):
    m = manifest()
    for condition in ("healthy", "brief", "sustained"):
        for trial in range(3):
            add_run(root, m, ("preview", 4, 128, 14, condition, trial), len(m["accepted_runs"]))
    write(root / "manifest.json", m)
    write(root / "correctness.json", {"passed": True, "actual_two_gpu_run": True})
    write(root / "trace-check-preview-b4-p128.json", {"passed": True})
    return m


@pytest.mark.parametrize("change", ["weights", "code", "precision", "hardware", "runtime", "node", "link", "driver"])
def test_resume_rejects_incompatible_comparisons(change):
    m, old, new = manifest(), metadata(), metadata()
    if change == "weights": new["model"]["files"][0]["sha256"] = "different"
    if change == "code": new["source_sha256"]["src/netsplit/runner.py"] = "different"
    if change == "precision": new["model"]["weight_dtypes"] = ["torch.bfloat16"]
    if change == "hardware": new["gpu_names"] = ["NVIDIA L40S"] * 2
    if change == "runtime": new["torch"] = "different"
    if change == "driver": new["gpu_inventory"] = {"stdout": "index,driver_version\n0,different"}
    if change == "node": new["hostname"] = "another-node"
    if change == "link": new["gpu_topology"]["stdout"] = "GPU0 GPU1\nGPU0 X PHB\nGPU1 PHB X"
    with pytest.raises(ValueError):
        validate_identity(m, old, new, 1234, "float32", "torch.float32")


def test_resume_keeps_complete_cells_and_never_reuses_run_directory(tmp_path):
    m = fixture(tmp_path)
    expected = cell_keys(1, 128, "healthy_baseline") | cell_keys(1, 128, "timed_sweep")
    for key in sorted(expected):
        add_run(tmp_path, m, key, len(m["accepted_runs"]))
    (tmp_path / "0099-interrupted").mkdir()
    write(tmp_path / "manifest.json", m)
    restored, keys, counter = load_checkpoint(tmp_path, metadata(), 1234, "float32", "torch.float32")
    assert expected <= keys
    assert len(restored["accepted_runs"]) == 45
    assert counter == 100


def test_resume_restarts_interrupted_healthy_group(tmp_path):
    m = fixture(tmp_path)
    name = add_run(tmp_path, m, ("healthy_baseline", 1, 128, 14, "healthy", 0), 9)
    write(tmp_path / "manifest.json", m)
    restored, keys, counter = load_checkpoint(tmp_path, metadata(), 1234, "float32", "torch.float32")
    assert len(restored["accepted_runs"]) == 9
    assert not cell_keys(1, 128, "healthy_baseline") & keys
    assert (tmp_path / name / "result.json").exists()
    assert restored["failed_attempts"][-1]["runs"] == [name]
    assert counter == 10


def test_resume_rejects_partially_accepted_paired_group(tmp_path):
    m = fixture(tmp_path)
    add_run(tmp_path, m, ("timed_sweep", 1, 128, 14, "healthy", 0), 9)
    write(tmp_path / "manifest.json", m)
    with pytest.raises(ValueError, match="Partially accepted"):
        load_checkpoint(tmp_path, metadata(), 1234, "float32", "torch.float32")


def test_resume_requires_passed_preview(tmp_path):
    fixture(tmp_path)
    write(tmp_path / "trace-check-preview-b4-p128.json", {"passed": False})
    with pytest.raises(ValueError, match="preview"):
        load_checkpoint(tmp_path, metadata(), 1234, "float32", "torch.float32")


def test_cell_limit_continues_next_cell_without_repeating_accepted_work(tmp_path, monkeypatch):
    from dataclasses import asdict
    import netsplit.campaign as implementation
    from netsplit.correctness import tiny_model

    fixture(tmp_path)
    executed = []

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1
        def encode(self, text, add_special_tokens=False):
            return [ord(c) + 2 for c in text]

    def execute(self, cfg):
        executed.append((cfg.purpose, cfg.batch, cfg.prompt_tokens))
        name = f"{self.counter:04d}-{cfg.purpose}-s{cfg.split}-b{cfg.batch}-p{cfg.prompt_tokens}-{cfg.condition}-t{cfg.trial}"
        self.counter += 1
        result = {"config": asdict(cfg), "actual_two_gpu_run": True,
                  "coverage": {"complete": True}, "decode_elapsed_s": 55}
        write(self.output / name / "result.json", result)
        write(self.output / name / "metadata.json", metadata())
        (self.output / name / "trace.jsonl").write_text("{}\n")
        return name, result, []

    def paired(self, batch, prompt, size, splits, purpose):
        group = []
        for key in sorted(cell_keys(batch, prompt, purpose)):
            _, _, _, split, condition, trial = key
            group.append(self.execute(self.config(batch=batch, prompt_tokens=prompt,
                matrix_size=size, split=split, condition=condition, trial=trial, purpose=purpose)))
        self.accepted.extend(n for n, _, _ in group)
        self.accepted_keys.update(run_key(r["config"]) for _, r, _ in group)
        self.save()
        return group

    monkeypatch.setattr(implementation, "check", lambda *a, **kw: {"passed": True, "actual_two_gpu_run": True})
    monkeypatch.setattr(implementation.Campaign, "execute", execute)
    monkeypatch.setattr(implementation.Campaign, "paired", paired)
    monkeypatch.setattr(implementation.Campaign, "recheck_calibration", lambda self, size: size)
    first = implementation.Campaign(tiny_model(), Tokenizer(), metadata(), tmp_path,
                                    matrix_dtype="float32", resume=True)
    first.run("sweep", [256], max_cells=1)
    assert first.manifest["status"] == "sweep_partial"
    assert len(first.accepted) == 45
    before = len(executed)
    second = implementation.Campaign(tiny_model(), Tokenizer(), metadata(), tmp_path,
                                     matrix_dtype="float32", resume=True)
    second.run("sweep", [256], max_cells=1)
    assert second.manifest["status"] == "sweep_partial"
    assert len(second.accepted) == 81
    measured = [(b, p) for purpose, b, p in executed[before:] if purpose != "smoke"]
    assert len(measured) == 36
    assert set(measured) == {(1, 512)}


def test_resume_records_unaccepted_interrupted_runs(tmp_path):
    m = fixture(tmp_path)
    name = add_run(tmp_path, m, ("timed_sweep", 1, 128, 14, "healthy", 0), 9)
    m["accepted_runs"].remove(name)
    write(tmp_path / "manifest.json", m)
    restored, keys, counter = load_checkpoint(tmp_path, metadata(), 1234, "float32", "torch.float32")
    assert len(restored["accepted_runs"]) == 9
    assert restored["failed_attempts"][-1]["runs"] == [name]
    assert (tmp_path / name / "result.json").exists()
    assert counter == 10
