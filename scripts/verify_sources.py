"""Verify expected files are nonempty and compile all Python source."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parents[1]
files = list((root / "src").rglob("*.py")) + list((root / "tests").rglob("*.py"))
for p in files:
    data = p.read_text(encoding="utf-8-sig")
    assert data.strip(), f"Empty file: {p}"
    ast.parse(data, filename=str(p))
for name in ("README.md", "pyproject.toml", "scripts/step1.sbatch", "scripts/setup-runtime.sh"):
    assert (root / name).stat().st_size > 0, name
print(f"Parsed {len(files)} Python files; required artifacts present.")
