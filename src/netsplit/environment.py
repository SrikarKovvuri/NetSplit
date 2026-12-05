"""Local-first model resolution and reproducible environment provenance."""
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from .runner import require_version

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def command(args):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=20)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}


def require_allocation(gpu_model="RTX A6000"):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU execution requires a Slurm allocation (SLURM_JOB_ID missing)")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Exactly two Slurm-visible CUDA GPUs are required")
    if gpu_model not in ("RTX A6000", "L40S", "any"):
        raise ValueError(f"Unsupported GPU model: {gpu_model}")
    names = [torch.cuda.get_device_name(i) for i in (0, 1)]
    if gpu_model == "any" and len(set(names)) != 1:
        raise RuntimeError(f"Two matching GPU models are required; found {names}")
    if gpu_model != "any" and any(name.removeprefix("NVIDIA ") != gpu_model for name in names):
        raise RuntimeError(f"Expected two NVIDIA {gpu_model} GPUs; found {names}")
    if os.environ.get("SLURM_JOB_NUM_NODES", "1") != "1":
        raise RuntimeError("Both GPUs must be on one node")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_model(model, revision, allow_download):
    if Path(model).is_dir():
        return Path(model).resolve()
    if model != MODEL_ID:
        raise ValueError("Supply the Qwen model ID or an existing local checkpoint directory")
    try:
        return Path(snapshot_download(model, revision=revision, local_files_only=True))
    except Exception as e:
        if not allow_download:
            raise RuntimeError("Qwen 1.5B snapshot missing. Stage it or use --allow-download with a revision") from e
        if not revision:
            raise ValueError("Downloads require explicit --revision; use an immutable commit")
        return Path(snapshot_download(model, revision=revision))


def load_model(model, revision=None, dtype="bfloat16", allow_download=False):
    require_version()
    path = resolve_model(model, revision, allow_download)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    loaded = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        torch_dtype=getattr(torch, dtype), attn_implementation="sdpa").eval().requires_grad_(False)
    c = loaded.config
    if (c.model_type, c.num_hidden_layers, c.hidden_size, c.vocab_size) != ("qwen2", 28, 1536, 151936):
        raise ValueError("Checkpoint does not match Qwen2.5-1.5B architecture")
    files = sorted(p for p in path.rglob("*") if p.is_file() and
                   (p.suffix in (".safetensors", ".bin", ".json") or p.name == "merges.txt"))
    identity = {"requested_model": model, "requested_revision": revision,
                "resolved_snapshot": str(path), "config_commit": getattr(c, "_commit_hash", None),
                "files": [{"name": str(p.relative_to(path)), "bytes": p.stat().st_size,
                           "sha256": sha256_file(p)} for p in files],
                "weight_dtypes": sorted({str(p.dtype) for p in loaded.parameters()}), "config": c.to_dict()}
    return loaded, tokenizer, identity


def metadata(identity):
    root = Path(__file__).resolve().parents[2]
    return {"model": identity, "python": platform.python_version(), "platform": platform.platform(),
            "hostname": platform.node(), "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "attention": "sdpa", "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "gpu_names": [torch.cuda.get_device_name(i) for i in (0, 1)],
            "peer_access": [torch.cuda.can_device_access_peer(0, 1), torch.cuda.can_device_access_peer(1, 0)],
            "gpu_inventory": command(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,pci.bus_id,driver_version", "--format=csv"]),
            "gpu_topology": command(["nvidia-smi", "topo", "-m"]),
            "allocation": {k: v for k, v in os.environ.items() if k.startswith("SLURM_") or k == "CUDA_VISIBLE_DEVICES"},
            "git_commit": command(["git", "rev-parse", "HEAD"]),
            "source_sha256": {str(p.relative_to(root)): sha256_file(p) for p in (root / "src").rglob("*.py")}}
