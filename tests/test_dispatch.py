"""Synthetic dispatch checks; no GPU benchmark runs are launched."""
import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("select_resume", Path(__file__).parents[1] / "scripts/select-resume.py")
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


def candidate(root, count=9, hostname="node-a", link="NV4"):
    root.mkdir()
    (root / "first").mkdir()
    manifest = {"accepted_runs": ["first"] + [f"run-{n}" for n in range(count-1)],
                "gpu_names": ["GPU X", "GPU X"], "model_dtype": "torch.float32",
                "matrix_dtype": "float32", "calibration": {"passed": True}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "correctness.json").write_text(json.dumps({"passed": True, "actual_two_gpu_run": True}))
    (root / "trace-check-preview-b4-p128.json").write_text(json.dumps({"passed": True}))
    (root / "first/metadata.json").write_text(json.dumps({"hostname": hostname,
        "gpu_topology": {"stdout": f"GPU0 GPU1\nGPU0 X {link}\nGPU1 {link} X\n"}}))
    return root


def test_preserves_most_progress_on_matching_hardware(tmp_path):
    small = candidate(tmp_path / "small")
    large = candidate(tmp_path / "large", count=36)
    other = candidate(tmp_path / "other", count=72, hostname="node-b")
    assert selector.select_resume([other, small, large], "node-a", ["GPU X"]*2, "NV4") == str(large.resolve())


@pytest.mark.parametrize("hostname,names,link", [("node-b", ["GPU X"]*2, "NV4"),
    ("node-a", ["GPU Y"]*2, "NV4"), ("node-a", ["GPU X"]*2, "NODE")])
def test_different_hardware_starts_independent_campaign(tmp_path, hostname, names, link):
    root = candidate(tmp_path / "candidate")
    assert selector.select_resume([root], hostname, names, link) is None


@pytest.mark.parametrize("names", [["GPU X"], ["GPU X", "GPU Y"], ["GPU X"]*3])
def test_requires_exactly_two_matching_gpus(names):
    with pytest.raises(ValueError, match="two matching"):
        selector.select_resume([], "node-a", names, "NV4")


def test_failed_preview_cannot_be_resumed(tmp_path):
    root = candidate(tmp_path / "candidate")
    (root / "trace-check-preview-b4-p128.json").write_text('{"passed": false}')
    assert selector.select_resume([root], "node-a", ["GPU X"]*2, "NV4") is None


def test_unvalidated_precision_is_not_resumed(tmp_path):
    root = candidate(tmp_path / "candidate")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()); manifest["model_dtype"] = "torch.bfloat16"
    path.write_text(json.dumps(manifest))
    assert selector.select_resume([root], "node-a", ["GPU X"]*2, "NV4") is None


def test_unsafe_accepted_path_is_rejected(tmp_path):
    root = candidate(tmp_path / "candidate")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()); manifest["accepted_runs"][0] = "../outside"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsafe"):
        selector.select_resume([root], "node-a", ["GPU X"]*2, "NV4")


def test_topology_parser_handles_color_and_requires_gpu_row():
    assert selector.pair_link("\x1b[4mGPU0 GPU1\x1b[0m\nGPU0 X NV4\n") == "NV4"
    with pytest.raises(ValueError, match="topology"):
        selector.pair_link("GPU0 GPU1")
