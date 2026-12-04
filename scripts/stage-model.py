"""Resolve and stage one immutable Qwen 1.5B snapshot inside the runtime mount."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

repo = "Qwen/Qwen2.5-1.5B-Instruct"
revision = HfApi().model_info(repo).sha
if not revision or len(revision) != 40:
    raise RuntimeError("An immutable model revision is required")
snapshot = snapshot_download(repo, revision=revision, cache_dir="/runtime/models/hub")
config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
if (config["num_hidden_layers"], config["hidden_size"], config["vocab_size"]) != (28, 1536, 151936):
    raise RuntimeError("Unexpected checkpoint architecture")
record = {"repo_id": repo, "revision": revision, "container_snapshot": snapshot}
Path("/runtime/checkpoint.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(json.dumps(record), flush=True)
