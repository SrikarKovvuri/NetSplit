"""Synthetic numbers only; these are not measurements."""
import itertools
import math
import random

from netsplit.step2 import conditions, costmodel, detect, simulate
from netsplit.step2.policies import BreakEven, Forecast, Greedy, Hysteresis, LambdaRule, Randomized, Static


def drive(policy, deltas, c=1.0, k=14, j=8):
    """Feed per-epoch savings of moving k -> j; return the epoch of the first move."""
    policy.reset(k)
    for t, delta in enumerate(deltas):
        costs = {k: 1.0 + delta, j: 1.0}
        if policy.decide(k, costs, lambda target: c if target != k else 0.0) == j:
            return t
    return None


def test_greedy_moves_on_any_saving_and_static_never():
    assert drive(Greedy(), [0.0, 0.01]) == 1
    assert drive(Static(14), [5.0] * 10) is None


def test_breakeven_waits_until_savings_cover_move_cost():
    assert drive(BreakEven(), [0.3] * 10) == 3       # 4 x 0.3 >= 1
    assert drive(BreakEven(m=2), [0.3] * 10) == 6    # 7 x 0.3 >= 2
    assert drive(BreakEven(), [0.3, 0.3, -0.1] + [0.3] * 10) == 6   # episode reset


def test_forecast_and_lambda_rules():
    assert drive(Forecast(window=5), [0.3]) == 0     # 5 x 0.3 > 1
    assert drive(Forecast(window=2), [0.3] * 5) is None
    assert drive(LambdaRule(0.5, window=5), [0.3] * 10) == 1   # long forecast: 0.5 C
    assert drive(LambdaRule(0.5, window=1), [0.3] * 10) == 6   # short forecast: 2 C


def test_hysteresis_needs_two_c_from_rest_and_does_not_flap():
    assert drive(Hysteresis(), [0.25] * 20) == 7     # from -C to +C at 0.25 per epoch
    flapping = [0.5, -0.5] * 20
    assert drive(Hysteresis(), flapping) is None
    assert drive(Greedy(), flapping) == 0


def test_randomized_threshold_within_breakeven():
    for seed in range(20):
        t = drive(Randomized(seed=seed), [0.1] * 20)
        assert t is not None and t <= 9


def test_oracle_matches_brute_force():
    model = costmodel.fit(costmodel.synthetic_profile())
    scen = conditions.scenario("tiny", [conditions.condition(c, cap=(28, 28)) for c in
                                        (("none", "none"), ("strong", "none"), ("strong", "none"), ("none", "none"))])
    table = simulate.cost_table(model, scen)
    total, path = simulate.oracle(model, table, k0=14, scale=50.0)
    states = (0, 14, 28)
    brute = min(sum(table[t][k] for t, k in enumerate(p)) + sum(model.move_s(a, b, 50.0) for a, b in zip((14,) + p, p))
                for p in itertools.product(states, repeat=4))
    assert total <= brute + 1e-9
    assert math.isclose(total, sum(table[t][k] for t, k in enumerate(path)) +
                        sum(model.move_s(a, b, 50.0) for a, b in zip([14] + path, path)))


def test_detectors_find_shift_and_stay_quiet_on_noise():
    rng = random.Random(0)
    for name in ("run-rule", "median", "cusum", "bocpd"):
        quiet = detect.make(name, 0.02)
        # CUSUM (k=0.5, h=5) has an in-control ARL near 465, so allow one alarm.
        assert sum(quiet.update(rng.gauss(0, 0.02)) for _ in range(200)) <= 1, name
        shifted = detect.make(name, 0.02)
        alarms = [shifted.update(math.log(1.5) + rng.gauss(0, 0.02)) for _ in range(10)]
        assert any(alarms) and abs(shifted.level - math.log(1.5)) < 0.05, name
    assert detect.run_rule_arl(0.5) == 14


def test_simulated_policies_never_beat_oracle():
    model = costmodel.fit(costmodel.synthetic_profile())
    rows = simulate.compare(model, seeds=1, scales=(1, 100), n=24)
    assert rows and all(r["regret_s"] >= -1e-9 for r in rows)
    static = [r for r in rows if r["policy"] == "static-14" and r["scenario"].startswith("long")]
    assert all(r["moves"] == 0 for r in static)
