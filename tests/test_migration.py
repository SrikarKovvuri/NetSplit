"""Step 2 CPU checks: controller rules, simulator, and mid-generation layer moves."""
import json

import pytest

from netsplit.migration.controller import CostAware, Fixed, Naive, Profiler, State, break_even_tokens, copy_s, step_ms
from netsplit.migration.simulate import break_even_map, simulate


def state(**kw):
    base = dict(split=16, n_layers=28, min_split=12, max_split=16, a_ms=1.0, b_ms=0.5, overhead_ms=2.0,
                tokens_left=1000, layer_bytes=94_000_000, kv_bytes_per_layer=0, link_gbps=10.0)
    base.update(kw)
    return State(**base)


def test_time_model_and_copy():
    s = state()
    assert step_ms(s, 16) == pytest.approx(16 + 6 + 2)
    assert step_ms(s, 12) == pytest.approx(12 + 8 + 2)
    assert copy_s(s, 12) == pytest.approx(4 * 94e6 * 8 / 10e9)
    assert break_even_tokens(2.0, 0.3) == pytest.approx(150)


def test_policies_differ_only_by_copy_cost():
    fast = state(link_gbps=100.0)
    slow = state(link_gbps=0.1, tokens_left=200)   # 30 s copy vs 0.4 s saved
    assert Fixed().decide(fast) is None
    assert Naive().decide(fast) == 12 and Naive().decide(slow) == 12
    assert CostAware().decide(fast) == 12
    assert CostAware().decide(slow) is None


def test_no_move_without_real_gain():
    balanced = state(a_ms=0.5, b_ms=0.5)
    assert Naive().decide(balanced) is None and CostAware().decide(balanced) is None


def test_profiler_median_and_reset():
    p = Profiler(window=4, min_samples=2)
    assert not p.ready()
    p.observe(16, 28, 16.0, 6.0, 24.0)
    p.observe(16, 28, 32.0, 6.0, 40.0)
    assert p.ready()
    a, b, o = p.estimate()
    assert (a, b, o) == (1.5, 0.5, 2.0)
    p.reset()
    assert not p.ready()


PROFILE = {"healthy": {"a_ms": 0.5, "b_ms": 0.5, "overhead_ms": 3.0, "step_ms": 17.0},
           "slowdown": {"2.0": {"achieved_a_ratio": 2.0, "extra_ms": .5}}, "n_layers": 28,
           "initial_split": 16, "min_split": 12, "max_split": 16, "layer_bytes": 94_000_000,
           "prompt_tokens": 128, "kv_bytes_per_token_per_layer": 1024, "native_move_gbps": 100.0}


def test_simulator_matches_policy_intent():
    fixed = simulate(PROFILE, 2.0, 2048, 32, "fixed", 100.0)
    fast = simulate(PROFILE, 2.0, 2048, 32, "ours", 100.0)
    assert fast["decode_s"] < fixed["decode_s"] and fast["final_split"] == 12
    naive_slow = simulate(PROFILE, 2.0, 512, 32, "naive", 0.1)
    ours_slow = simulate(PROFILE, 2.0, 512, 32, "ours", 0.1)
    fixed_short = simulate(PROFILE, 2.0, 512, 32, "fixed", 0.1)
    assert naive_slow["decode_s"] > fixed_short["decode_s"]          # copy never repaid
    assert ours_slow["moves"] == [] and ours_slow["decode_s"] == pytest.approx(fixed_short["decode_s"])
    grid, saved, nbytes = break_even_map(PROFILE, 2.0, [0.1, 100.0], [10, 100000])
    assert saved == pytest.approx(2.0) and grid[0][0] < 0 < grid[1][1]


torch = pytest.importorskip("torch")


def test_moving_layers_mid_generation_keeps_outputs(tmp_path):
    from netsplit.correctness import tiny_model
    from netsplit.migration.migrate import DynamicSplit, Link
    from netsplit.migration.experiments import generate

    def workload():
        ids = [[5 + (r * 7 + i) % 80 for i in range(16)] for r in range(2)]
        return {"input_ids": ids, "attention_mask": [[1] * 16 for _ in ids]}

    class MoveAt:
        name = "scripted"

        def __init__(self):
            self.done = False

        def decide(self, s):
            if not self.done:
                self.done = True
                return 12
            return None

    results = {}
    for name, policy in (("fixed", Fixed()), ("moved", MoveAt())):
        runner = DynamicSplit(tiny_model(), 16, ("cpu", "cpu"), max_layers_per_gpu=16)
        results[name] = generate(runner, workload(), 24, onset=4, extra_ms=0.0, policy=policy,
                                 link=Link(1.0), link_gbps_est=1.0, initial=16)
    moved = results["moved"]
    assert moved["n_moves"] == 1 and moved["final_split"] == 12
    m = moved["moves"][0]
    assert m["layers"] == [13, 14, 15, 16] and m["kv_bytes"] > 0
    # The 1 Gbps link is emulated: pause covers bytes / bandwidth.
    assert m["pause_s"] >= (m["weight_bytes"] + m["kv_bytes"]) * 8 / 1e9
    assert moved["output_sha256"] == results["fixed"]["output_sha256"]
    json.dumps({k: v for k, v in moved.items()})


def test_cap_rejects_infeasible_split():
    from netsplit.correctness import tiny_model
    from netsplit.migration.migrate import DynamicSplit, Link
    runner = DynamicSplit(tiny_model(), 16, ("cpu", "cpu"), max_layers_per_gpu=16)
    with pytest.raises(ValueError):
        runner.move(10, None, Link())


def test_matmul_slowdown_slows_cpu_layers():
    from netsplit.migration.migrate import Slowdown
    s = Slowdown("cpu", "matmul")
    s.set(64)
    assert s.buffers[0].shape == (64, 64)
    s.apply()
    assert torch.equal(s.buffers[2], s.buffers[0] @ s.buffers[1])
    s.set(0)
    s.apply()  # disabled: no work, buffers kept
    with pytest.raises(ValueError):
        Slowdown("cpu", "spin")


def test_live_link_estimate_tracks_mid_request_change():
    from netsplit.correctness import tiny_model
    from netsplit.migration.migrate import DynamicSplit, Link
    from netsplit.migration.experiments import generate

    class Watch:  # dynamic (gets probes) but never moves
        name = "watch"

        def decide(self, s):
            return None

    runner = DynamicSplit(tiny_model(), 16, ("cpu", "cpu"), max_layers_per_gpu=16)
    wl = {"input_ids": [[5 + i for i in range(16)]], "attention_mask": [[1] * 16]}
    r = generate(runner, wl, 20, onset=4, extra_ms=0.0, policy=Watch(), link=Link(10.0), link_gbps_est=10.0,
                 initial=16, slow_a_until=10, slow_b=[10, 20], link_schedule=[[0, 10.0], [8, 0.1]],
                 live_link=True, probe_every=4)
    est = {t["step"]: t["link_estimate_gbps"] for t in r["trace"]}
    assert est[4] == pytest.approx(10.0, rel=.2) and est[8] == pytest.approx(0.1, rel=.2)
    assert [t["slow_b"] for t in r["trace"]][8:11] == [False, True, True]
    assert r["probe_s"] > 0 and len(r["probes"]) == 5


def test_static_policy_variant_shares_rule():
    from netsplit.migration.controller import POLICIES
    s = state(link_gbps=0.1, tokens_left=200)
    assert POLICIES["ours-static"]().decide(s) is None and POLICIES["ours-static"].name == "ours-static"


def test_launch_floor_blocks_phantom_savings():
    # 0.5B measurement: GPU A stage slower, GPU B looks fast, but the step sits on the launch floor.
    s = state(split=14, n_layers=24, min_split=10, max_split=14, a_ms=0.98, b_ms=0.23, overhead_ms=1.1,
              tokens_left=471, link_gbps=1.0, floor_ms=16.9)
    assert step_ms(s, 10) == 16.9 and step_ms(s, 14) - 16.9 < 0.03 * step_ms(s, 14)  # <3% left to win
    assert Naive().decide(s) is None and CostAware().decide(s) is None
    p = Profiler(window=4, min_samples=2)
    for _ in range(4):
        p.observe(14, 24, 9.0, 6.5, 16.9)
    p.reset()
    assert p.floor_ms == pytest.approx(16.9)
