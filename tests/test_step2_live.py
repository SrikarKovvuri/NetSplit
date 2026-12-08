import torch

from netsplit.correctness import tiny_model, tiny_workloads
from netsplit.step2 import costmodel, live
from netsplit.step2.conditions import Link
from netsplit.step2.placement import MovableSplit, feasible


class NoContention:
    def apply(self, condition):
        self.condition = condition

    def close(self):
        pass


def test_live_loop_on_cpu_moves_without_changing_outputs():
    model = costmodel.fit(costmodel.synthetic_profile(out_tokens=12))
    workload = tiny_workloads(1234)["left_padded"]
    ids, mask = torch.tensor(workload["input_ids"]), torch.tensor(workload["attention_mask"])
    link = Link()
    split = MovableSplit(tiny_model(1234), 14, devices=("cpu", "cpu"), link=link)
    scenarios = live.live_scenarios(8)
    scenarios["long-mid"]["interval"] = 4
    digests = set()
    for name in ("memory", "long-mid", "network", "bursts-slowlink"):
        scen = scenarios[name]
        result = live.run_policy(model, split, NoContention(), link, (ids, mask), scen, "greedy", "cusum",
                                 12, log=lambda message: None)
        assert len(result["rows"]) == len(scen["epochs"])
        for row in result["rows"]:
            assert feasible(row["k"], row["condition"]["cap"])
        digests.update(r["output_sha256"] for r in result["rows"])
        if name == "memory":
            assert any(m["forced"] for r in result["rows"] for m in r["moves"])
    assert len(digests) == 1
