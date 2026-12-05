"""Synthetic configuration-grid tests; these are not GPU measurements."""
import pytest
from netsplit.audit import require_full_grid
from netsplit.checkpoint import cell_keys


def configs():
    keys = {("preview", 4, 128, 14, condition, trial)
            for condition in ("healthy", "brief", "sustained") for trial in range(3)}
    for batch in (1, 2, 4, 8):
        for prompt in (128, 512):
            for purpose in ("healthy_baseline", "timed_sweep"):
                keys |= cell_keys(batch, prompt, purpose)
    fields = ("purpose", "batch", "prompt_tokens", "split", "condition", "trial")
    return [dict(zip(fields, key), output_tokens=256) for key in sorted(keys)]


def test_all_297_configurations_required():
    rows = configs()
    assert len(rows) == 297
    require_full_grid({"status": "sweep_complete"}, rows)
    with pytest.raises(ValueError, match="missing"):
        require_full_grid({"status": "sweep_complete"}, rows[:-1])


def test_duplicate_trial_cannot_replace_missing_trial():
    rows = configs()
    rows[-1] = rows[-2].copy()
    with pytest.raises(ValueError, match="Duplicate"):
        require_full_grid({"status": "sweep_complete"}, rows)


def test_unexpected_trial_cannot_fill_grid():
    rows = configs()
    rows[-1]["trial"] = 3
    with pytest.raises(ValueError, match="unexpected"):
        require_full_grid({"status": "sweep_complete"}, rows)


def test_status_and_healthy_length_are_required():
    rows = configs()
    with pytest.raises(ValueError, match="not completed"):
        require_full_grid({"status": "running"}, rows)
    next(c for c in rows if c["purpose"] == "healthy_baseline")["output_tokens"] = 257
    with pytest.raises(ValueError, match="256"):
        require_full_grid({"status": "sweep_complete"}, rows)
