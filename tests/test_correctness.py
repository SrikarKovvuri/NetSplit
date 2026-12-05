import copy
import torch
import pytest
from netsplit.correctness import check, tiny_model, tiny_workloads
from netsplit.runner import FixedSplit, Injector

torch.set_num_threads(2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_splits_against_reference_and_individual_rows(dtype):
    report = check(tiny_model().to(dtype), tiny_workloads(), matrix_size=32, matrix_dtype=dtype)
    assert report["passed"]
    assert not report["actual_two_gpu_run"]
    assert len(report["cases"]) == 6
    assert all(c["greedy_agreement"] and c["injector_output_exact"] for c in report["cases"])


def test_untied_head_and_cache_grow_for_each_layer():
    model = tiny_model()
    model.lm_head = copy.deepcopy(model.lm_head)
    with torch.no_grad():
        model.lm_head.weight.normal_(std=.02)
    injector = Injector(16, torch.float32, "cpu")
    runner = FixedSplit(model, 12, ("cpu", "cpu"), injector)
    assert not runner.was_tied
    ids = torch.tensor([[4, 5, 6], [7, 8, 9]])
    mask = torch.ones_like(ids)
    _, cache, _ = runner.forward(ids, mask, inject=True)
    assert injector.calls == 12
    assert all(k.shape[-2] == 3 for k in cache.key_cache)
    _, cache, _ = runner.forward(torch.tensor([[10], [11]]), torch.ones(2, 4, dtype=torch.long), cache)
    assert all(k.shape[-2] == 4 for k in cache.key_cache)
    assert len(runner.verify_placement(cache)["kv_cache"]) == 28


def test_tied_weights_replicated_without_parameter_alias():
    model = tiny_model()
    runner = FixedSplit(model, 16, ("cpu", "cpu"))
    assert runner.was_tied
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)


def test_invalid_split_rejected():
    with pytest.raises(ValueError):
        FixedSplit(tiny_model(), 13, ("cpu", "cpu"))


@pytest.mark.parametrize("row_offset,passes", [(5e-4, True), (1e-2, False)])
def test_cross_batch_roundoff_allowance_is_bounded(monkeypatch, row_offset, passes):
    import netsplit.correctness as correctness
    original = correctness.reference
    def reference_with_roundoff(model, ids, mask, steps):
        logits, tokens = original(model, ids, mask, steps)
        if len(ids) == 1:
            logits = [x + row_offset for x in logits]
        return logits, tokens
    monkeypatch.setattr(correctness, "reference", reference_with_roundoff)
    workloads = {"equal": tiny_workloads()["equal"]}
    if passes:
        report = check(tiny_model(), workloads, matrix_size=8, steps=2)
        assert report["logit_tolerance"] == {"atol": 1e-4, "rtol": 1e-4}
        assert all(c["reference_row_greedy_agreement"] for c in report["cases"])
    else:
        with pytest.raises(AssertionError):
            check(tiny_model(), workloads, matrix_size=8, steps=2)


def test_split_comparison_keeps_stricter_tolerance(monkeypatch):
    import netsplit.correctness as correctness
    original = correctness.split_decode
    def biased_split(*args, **kwargs):
        logits, tokens, placement, timing = original(*args, **kwargs)
        return [x + 5e-4 for x in logits], tokens, placement, timing
    monkeypatch.setattr(correctness, "split_decode", biased_split)
    with pytest.raises(AssertionError):
        check(tiny_model(), {"equal": tiny_workloads()["equal"]}, matrix_size=8, steps=2)
