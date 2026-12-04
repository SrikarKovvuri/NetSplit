"""Synthetic protocol tests; these values are not GPU measurements."""
import json
from netsplit.campaign import Campaign, next_matrix_size


def test_calibration_refines_a_grid_that_misses_target(tmp_path):
    campaign = Campaign.__new__(Campaign)
    campaign.output, campaign.seed, campaign.matrix_dtype = tmp_path, 1234, "bfloat16"
    campaign.manifest = {}
    def execute(cfg):
        ratio = 1 + .5 * (cfg.matrix_size / 2560) ** 3
        ms = 10 * ratio if cfg.condition == "always" else 10
        return f"synthetic-{cfg.matrix_size}-{cfg.condition}-{cfg.trial}", {"mean_gpu0_stage_ms": ms}, []
    campaign.execute = execute
    chosen = campaign.calibrate([2048, 3072])
    result = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert result["passed"]
    assert chosen not in (2048, 3072)
    assert 1.35 <= result["mean_ratios"][str(chosen)] <= 1.65
    assert len([r for r in result["trials"] if r["size"] == chosen]) == 3


def test_refinement_is_bounded_and_never_repeats():
    for means in ({3072: 1.01}, {256: 4.0}, {2048: 1.5}):
        size = next_matrix_size(means)
        assert 128 <= size <= 8192
        assert size % 128 == 0
        assert size not in means
