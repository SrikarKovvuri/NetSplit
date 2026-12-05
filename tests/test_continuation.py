"""Synthetic scheduler fixtures; these are not benchmark measurements."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

spec = importlib.util.spec_from_file_location("continuation", Path(__file__).parents[1] / "scripts/queue-continuation.py")
chain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chain)


def saved(root, cells=1, status="sweep_partial"):
    root.mkdir()
    names = []
    configurations = []
    for batch, prompt in [(b, p) for b in (1, 2, 4, 8) for p in (128, 512)][:cells]:
        for purpose in ("healthy_baseline", "timed_sweep"):
            for split in (12, 14, 16):
                for condition in (("healthy",) if purpose == "healthy_baseline" else ("healthy", "brief", "sustained")):
                    for trial in range(3):
                        configurations.append((purpose, batch, prompt, split, condition, trial))
    configurations += [("preview", 4, 128, 14, c, t)
                       for c in ("healthy", "brief", "sustained") for t in range(3)]
    for i, config in enumerate(configurations):
        name = f"fixture-{i}"
        folder = root / name
        folder.mkdir()
        result = {"actual_two_gpu_run": True, "coverage": {"complete": True},
                  "config": dict(zip(("purpose", "batch", "prompt_tokens", "split", "condition", "trial"), config))}
        (folder / "result.json").write_text(json.dumps(result))
        names.append(name)
    (root / "manifest.json").write_text(json.dumps({"status": status, "accepted_runs": names}))
    return root


def submit(root, before=0):
    return chain.queue(root, "/assets", "/launcher", "/selector", "123", "node-a", before)


def test_partial_queues_one_strict_dependent_job(tmp_path, monkeypatch):
    root = saved(tmp_path / "run")
    commands = []
    monkeypatch.setenv("SLURM_JOB_PARTITION", "burst")
    monkeypatch.setenv("SLURM_JOB_QOS", "burst")
    def call(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="456;cluster\n")
    monkeypatch.setattr(chain.subprocess, "run", call)
    assert submit(root) == "456"
    command = commands[0]
    assert "--dependency=afterok:123" in command
    assert "--nodelist=node-a" in command
    assert "--partition=burst" in command
    assert "--qos=burst" in command
    exports = next(arg for arg in command if arg.startswith("--export="))
    assert "NETSPLIT_STRICT_RESUME=" + str(root.resolve()) in exports
    assert command[-1] == str(root.resolve())
    with pytest.raises(FileExistsError):
        submit(root)
    assert len(commands) == 1
    assert json.loads((root / "continuation-after-123.json").read_text())["job_id"] == "456"


@pytest.mark.parametrize("status,before", [("failed", 0), ("sweep_partial", 1)])
def test_failure_or_no_progress_stops(tmp_path, monkeypatch, status, before):
    root = saved(tmp_path / "run", status=status)
    monkeypatch.setattr(chain.subprocess, "run", lambda *a, **k: pytest.fail("must not submit"))
    with pytest.raises(ValueError, match="successful progress"):
        submit(root, before)


def test_complete_grid_does_not_submit(tmp_path, monkeypatch):
    root = saved(tmp_path / "run", cells=8, status="sweep_complete")
    monkeypatch.setattr(chain.subprocess, "run", lambda *a, **k: pytest.fail("must not submit"))
    assert submit(root) is None


def test_incomplete_complete_claim_stops(tmp_path):
    with pytest.raises(ValueError, match="full grid"):
        submit(saved(tmp_path / "run", status="sweep_complete"))


def test_uncertain_response_does_not_allow_retry(tmp_path, monkeypatch):
    root = saved(tmp_path / "run")
    monkeypatch.setattr(chain.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="ambiguous"))
    with pytest.raises(ValueError, match="scheduler response"):
        submit(root)
    assert json.loads((root / "continuation-after-123.json").read_text())["state"] == "submission_uncertain"
    with pytest.raises(FileExistsError):
        submit(root)


def test_partial_cell_is_not_progress(tmp_path):
    root = saved(tmp_path / "run")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["accepted_runs"].pop(0)
    path.write_text(json.dumps(manifest))
    assert chain.progress(root)[1] == 0
    with pytest.raises(ValueError, match="successful progress"):
        submit(root)
