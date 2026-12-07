import pytest
import torch

from netsplit.correctness import tiny_model, tiny_workloads
from netsplit.step2.placement import LAYERS, MovableSplit, feasible, feasible_range
from netsplit.step2.profile import correctness, split_decode


@pytest.mark.parametrize("case", ["equal", "left_padded"])
def test_movable_splits_and_mid_generation_moves_match_reference(case):
    workload = tiny_workloads(1234)[case]
    model = tiny_model(1234)
    split = MovableSplit(model, 14, devices=("cpu", "cpu"))
    ids, mask = torch.tensor(workload["input_ids"]), torch.tensor(workload["attention_mask"])
    report = correctness(model, split, ids, mask, steps=6)
    assert report["passed"], report
    assert {c["case"] for c in report["cases"]} >= {"split-0", "split-28", "moved-14-6-22"}


def test_moves_track_kv_and_bytes():
    workload = tiny_workloads(1234)["equal"]
    split = MovableSplit(tiny_model(1234), 14, devices=("cpu", "cpu"))
    ids, mask = torch.tensor(workload["input_ids"]), torch.tensor(workload["attention_mask"])
    _, cache = split.forward(ids, mask, timed=False)[:2]
    assert split.move_bytes(10) == sum(split.layer_bytes[10:14])
    assert split.move_bytes(10, cache) > split.move_bytes(10)
    split.move_to(10, cache)
    assert split.k == 10 and split.verify_placement(cache)["layers"].count("cpu") == LAYERS
    logits, tokens = split_decode(split, ids, mask, 3, {1: 20})
    assert split.k == 20 and len(logits) == 3


def test_memory_cap():
    assert feasible_range((20, 20)) == (8, 20)
    assert feasible_range((28, 28)) == (0, 28)
    assert not feasible(4, (20, 20)) and feasible(8, (20, 20))
    with pytest.raises(ValueError):
        feasible_range((10, 10))
    split = MovableSplit(tiny_model(1234), 14, devices=("cpu", "cpu"), cap=(20, 20))
    with pytest.raises(ValueError):
        split.move_to(4)
    assert not split.set_cap((8, 28)) and split.feasible(8)
