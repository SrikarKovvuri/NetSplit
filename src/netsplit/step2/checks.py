"""CPU fixture checks for the movable placement and the simulator."""
import torch

from ..benchmark import write_json
from ..correctness import tiny_model, tiny_workloads
from . import costmodel, simulate
from .placement import MovableSplit
from .profile import correctness


def cpu_check(out):
    torch.set_num_threads(2)
    results = {}
    for name, workload in tiny_workloads(1234).items():
        model = tiny_model(1234)
        split = MovableSplit(model, 14, devices=("cpu", "cpu"))
        ids, mask = torch.tensor(workload["input_ids"]), torch.tensor(workload["attention_mask"])
        results[name] = correctness(model, split, ids, mask, steps=6)
        if not results[name]["passed"]:
            raise AssertionError(f"Movable placement mismatch on {name}: {results[name]}")
    model = costmodel.fit(costmodel.synthetic_profile())
    table = simulate.cost_table(model, simulate.conditions.long_slowdown(40))
    opt, _ = simulate.oracle(model, table)
    runs = {p: simulate.run(model, simulate.conditions.long_slowdown(40), p, table=table)[0]["expected_s"]
            for p in simulate.DEFAULT_POLICIES}
    if any(total < opt - 1e-9 for total in runs.values()):
        raise AssertionError("A policy beat the offline oracle")
    write_json(out / "cpu-check.json", {"passed": True, "model_kind": "tiny random Qwen2 fixture",
                                        "correctness": results, "synthetic_oracle_s": opt, "synthetic_policy_s": runs})
    print("CPU fixture passed: movable splits 0-28, mid-generation moves with KV, oracle bound.")
