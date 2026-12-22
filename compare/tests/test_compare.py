import itertools
import logging
import math
import multiprocessing
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

from uplift_compare import compare, resample
from uplift_compare.example import example, rct
from uplift_compare.metrics import OWN

MODELS = {"A": ["a0", "a1", "a2"], "B": ["b0", "b1", "b2"], "C": ["c0", "c1", "c2"]}


@pytest.fixture(scope="module")
def data():
    return example(rows=1500, seed=3)


def run(data, models=MODELS, **kwargs):
    return compare(data, "w", "y", models, **({"mu0": "mu0", "mu1": "mu1", "replicates": 20} | kwargs))


def many(n_models, k, rows=1000, seed=4):
    _, w, y, mu0, mu1 = rct(rows, seed)
    rng = np.random.default_rng(seed)
    data = {"w": w, "y": y, "mu0": mu0, "mu1": mu1}
    for m in range(n_models):
        for s in range(k):
            data[f"m{m}s{s}"] = mu1 - mu0 + 0.02 * (m + 1) * rng.normal(size=rows)
    models = {f"model {m}": [f"m{m}s{s}" for s in range(k)] for m in range(n_models)}
    return pd.DataFrame(data), models


@pytest.mark.parametrize("n_models", [2, 12])
def test_every_pair_of_every_version(n_models):
    data, models = many(n_models, 2)
    out = run(data, models)
    names = list(models)
    for v in OWN:
        pairs = out["families"][v]["pairs"]
        assert [(p["a"], p["b"]) for p in pairs] == [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        for p in pairs:
            assert p["difference"] == out["values"][v][p["a"]] - out["values"][v][p["b"]]
            assert p["low"] <= p["difference"] <= p["high"]
            assert p["MDD"] == 2.80 * p["se"] and p["MDD_sim"] == (out["families"][v]["c"] + 0.84) * p["se"]
            assert p["seed rule"] == bool(np.all(np.sign(p["seed values"]) == np.sign(p["seed values"][0])))


def test_a_0_1_outcome_keeps_c_star(data, monkeypatch):
    kept, shares = [], []
    replicate_values = resample.replicate_values
    monkeypatch.setattr(resample, "replicate_values", lambda *args: shares.extend(list(model.top) for model in args[0]) or
                        kept.append(replicate_values(*args)) or kept[0])
    out = run(data, top=(0.2, 0.5), cost=0.1, seed=3)  # a seed at which no part of the last family has its c*
    assert shares == [[0.2, 0.5]] * 3  # the value of everybody comes without a share of its own
    pairs = [(0, 1), (0, 2), (1, 2)]
    columns = {v: [OWN.index(v)] for v in OWN} | {"top": [len(OWN), len(OWN) + 1]}
    for name, at in columns.items():
        family = out["top"] if name == "top" else out["families"][name]
        point = np.array([p["difference"] for p in family["pairs"]])
        values = np.array([kept[0][:, a, s] - kept[0][:, b, s] for s in at for a, b in pairs]).T
        assert family["c"] == resample.critical_value(point, values)[0]
    against, top, everybody = out["top"]["against"], kept[0][..., len(OWN):-1], kept[0][..., -1:]
    values = np.stack([top, top - everybody], axis=2).reshape(20, -1)  # by model, then against nobody and everybody
    point = np.array([p["difference"] for p in against["pairs"]]) + 0.1 * np.array(3 * [0.2, 0.5, -0.8, -0.5])
    assert against["c"] == pytest.approx(resample.critical_value(point, values)[0], rel=1e-9)


def test_one_seed_column_has_no_seed_rule(data):
    out = run(data, {m: c[0] for m, c in MODELS.items()})
    assert out["seed columns"] == 1
    for v in OWN:
        for p in out["families"][v]["pairs"]:
            assert p["seed rule"] is None and len(p["seed values"]) == 1
            assert p["separated"] == int(p["low"] > 0) - int(p["high"] < 0)
    assert out["values"] == {v: run(data)["values"][v] for v in out["values"]}


def test_separation_needs_the_seed_rule(data):
    def a_c(frame):
        return next(p for p in run(frame, replicates=50)["families"]["V3"]["pairs"] if (p["a"], p["b"]) == ("A", "C"))

    assert a_c(data)["separated"] == 1
    flipped = a_c(data.assign(a2=-data["a2"]))  # seed 2 of A ranks the rows in reverse
    assert flipped["low"] > 0 and not flipped["seed rule"] and flipped["separated"] == 0


def test_identical_models_are_identical_with_se_zero(data):
    out = run(data, {"A": MODELS["A"], "copy of A": MODELS["A"], "B": MODELS["B"]})
    for v in OWN:
        p = out["families"][v]["pairs"][0]
        assert (p["a"], p["b"], p["difference"], p["se"], p["identical"], p["separated"]) == ("A", "copy of A", 0, 0, True, 0)


@pytest.mark.parametrize("value", [0, 0.7])
def test_a_constant_score_is_a_model_that_ranks_at_random(data, value):
    """Its V3 is 0 in every half-sample, so a model's difference from it is the model's V3 with the SE of that V3."""
    frame = data.assign(constant=value, noise=np.random.default_rng(8).normal(size=len(data)))
    out = run(frame, {"A": "a0", "noise": "noise", "random": "constant", "again": "constant"}, replicates=200, primary="V3")
    assert out["values"]["V3"]["random"] == 0
    pairs = {(p["a"], p["b"]): p for p in out["families"]["V3"]["pairs"]}
    assert (pairs["random", "again"]["se"], pairs["random", "again"]["identical"]) == (0, True)
    for m, separated in (("A", 1), ("noise", 0)):
        p = pairs[m, "random"]
        assert (p["difference"], p["separated"]) == (out["values"]["V3"][m], separated) and p["se"] > 0


def test_detectable_differences_at_planned_sizes():
    data, models = many(3, 2, rows=1000)
    data["g"] = np.arange(1000) // 10  # 100 groups
    out = run(data, models, group="g", sizes=[400, 1_000_000])
    assert out["groups"] == 100
    for p in out["families"]["V6"]["pairs"]:
        half, small = p["at sizes"]
        assert (half["size"], half["MDD"], half["MDD_sim"]) == (400, p["MDD"] / 2, p["MDD_sim"] / 2)
        assert small["MDD"] == pytest.approx(p["MDD"] / 100, rel=1e-12)


def test_group_labels_are_renumbered_by_first_row(data):
    groups = np.random.default_rng(1).integers(0, 400, len(data))
    relabelled = [f"group {(7 * g) % 400}" for g in groups]  # a bijection whose sorted order differs
    first = run(data.assign(g=groups), group="g")
    assert first == run(data.assign(g=relabelled), group="g") == run(data.assign(g=pd.factorize(groups)[0]), group="g")
    assert first["groups"] == len(set(groups)) and first != run(data)


def test_model_order_does_not_change_a_pair(data):
    out = run(data)
    swapped = run(data, {"C": MODELS["C"], "B": MODELS["B"], "A": MODELS["A"]})
    for v in OWN:
        assert out["families"][v]["c"] == swapped["families"][v]["c"]
        before = {(p["a"], p["b"]): p for p in out["families"][v]["pairs"]}
        for p in swapped["families"][v]["pairs"]:
            q = before[(p["b"], p["a"])]
            assert (p["difference"], p["low"], p["high"], p["separated"]) == (-q["difference"], -q["high"], -q["low"], -q["separated"])
            assert (p["se"], p["MDD"], p["MDD_sim"], p["seed rule"]) == (q["se"], q["MDD"], q["MDD_sim"], q["seed rule"])
            assert p["seed values"] == [-x for x in q["seed values"]]
        assert out["values"][v] == swapped["values"][v]


def test_without_outcome_predictions_v6_and_v11_use_ipw_scores(data):
    without = run(data, mu0=None, mu1=None)
    zero = run(data.assign(zero=0.0), mu0="zero", mu1="zero")
    assert not without["outcome predictions"] and zero["outcome predictions"]
    assert {k: v for k, v in without.items() if k != "outcome predictions"} == {k: v for k, v in zero.items() if k != "outcome predictions"}
    assert without["values"]["V6"] != run(data)["values"]["V6"]


def test_a_named_version_gives_only_its_values_and_family(data):
    every = own(run(data, top=[0.2]))
    for v in OWN:
        assert run(data, primary=v, top=[0.2]) == every | {"values": {v: every["values"][v]}, "families": {v: every["families"][v]}}


@pytest.mark.parametrize("primary", [None, *OWN])
def test_a_half_sample_without_an_outcome_of_1_stops_whatever_the_version(data, primary):
    with pytest.raises(ValueError, match="a half-sample of 750 of the 1500 groups lacks treated rows, control rows or outcomes of 1"):
        run(data.assign(y=(data.index < 1).astype(int)), primary=primary)


def test_an_unknown_version_names_the_versions(data):
    with pytest.raises(ValueError) as error:
        run(data, primary="V7")
    assert str(error.value) == "primary must be one of V2*, V3, V4, V5, V6, V9, V10, V11; got 'V7'"


def test_top_shares_give_each_models_value_and_one_family_over_pairs_and_shares(data):
    out = run(data, top=[0.1, 0.5, 1], cost=0.02)
    top = out.pop("top")
    assert out == run(data)
    assert (top["shares"], top["cost"], list(top["values"])) == ([0.1, 0.5, 1.0], 0.02, list(MODELS))
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    assert [(p["a"], p["b"], p["share"]) for p in top["pairs"]] == [(a, b, k) for k in (0.1, 0.5, 1.0) for a, b in pairs]
    for p in top["pairs"]:
        k = top["shares"].index(p["share"])
        assert p["difference"] == pytest.approx(top["values"][p["a"]][k] - top["values"][p["b"]][k], abs=1e-15)
        assert p["low"] <= p["difference"] <= p["high"] and p["MDD_sim"] == (top["c"] + 0.84) * p["se"]
        assert p["identical"] == (p["share"] == 1)  # every model treats every row
    w, y, mu0, mu1 = (data[c].to_numpy() for c in ("w", "y", "mu0", "mu1"))
    gamma = mu1 - mu0 + w * (y - mu1) / w.mean() - (1 - w) * (y - mu0) / (1 - w.mean())
    assert top["values"]["A"][2] == pytest.approx(gamma.mean() - 0.02, abs=1e-15)
    # the cost moves every model's value at a share by the same amount and leaves the differences as they are
    free = run(data, top=[0.1, 0.5, 1])["top"]
    assert (free["pairs"], free["c"]) == (top["pairs"], top["c"])
    for m in MODELS:
        assert free["values"][m] == pytest.approx([v + 0.02 * k for v, k in zip(top["values"][m], top["shares"])], abs=1e-15)
    alone = run(data, top=[0.1], primary="V6")["top"]  # c* holds for every pair at every share at once
    assert alone["pairs"][0]["se"] == top["pairs"][0]["se"] and alone["c"] <= top["c"]


def test_top_shares_give_each_models_difference_from_treating_nobody_and_everybody(data):
    shares, cost = [0.1, 0.5, 1.0], 0.02
    top = run(data, top=shares, cost=cost)["top"]
    pairs = top["against"]["pairs"]
    assert [(p["a"], p["b"], p["share"]) for p in pairs] == [(m, b, k) for m in MODELS for b in ("nobody", "everybody") for k in shares]
    w, y, mu0, mu1 = (data[c].to_numpy() for c in ("w", "y", "mu0", "mu1"))
    gamma = mu1 - mu0 + w * (y - mu1) / w.mean() - (1 - w) * (y - mu0) / (1 - w.mean())
    assert top["everybody"] == pytest.approx(gamma.mean() - cost, abs=1e-15)
    for p in pairs:
        value = top["values"][p["a"]][shares.index(p["share"])]
        assert p["difference"] == pytest.approx(value - (top["everybody"] if p["b"] == "everybody" else 0), abs=1e-15)
        assert p["low"] <= p["difference"] <= p["high"] and p["MDD_sim"] == (top["against"]["c"] + 0.84) * p["se"]
        assert p["seed values"][0] == p["difference"] and len(p["seed values"]) == 3
        assert p["identical"] == (p["b"] == "everybody" and p["share"] == 1), p  # the top 100% are everybody
    # a cost C per treated row takes C x share off the difference from nobody, adds C x (1 - share) to that from
    # everybody, and leaves the standard errors and c* as they are
    free = run(data, top=shares)["top"]["against"]
    assert free["c"] == pytest.approx(top["against"]["c"], rel=1e-9)
    for p, q in zip(free["pairs"], pairs):
        shift = cost * p["share"] if p["b"] == "nobody" else -cost * (1 - p["share"])
        assert q["difference"] == pytest.approx(p["difference"] - shift, abs=1e-15) and q["se"] == pytest.approx(p["se"], rel=1e-9)
    assert run(data, top=shares, cost=cost, primary="V4")["top"] == top  # whichever version is computed


def no_outcome_below_the_cut(rows=2000):
    """A trial whose outcomes of 1 all lie in the top half by the score a, and a second score b that spreads them."""
    r = np.random.default_rng(5)
    a, w = r.normal(size=rows), r.integers(0, 2, rows)
    return pd.DataFrame({"w": w, "y": ((r.random(rows) < 0.04) & (a > 0)).astype(int), "a": a, "b": r.normal(size=rows)})


def test_a_difference_that_no_half_sample_changes_has_se_zero_and_leaves_c_star_as_it_is(monkeypatch):
    """No outcome lies below a's cuts at 0.6 and 0.9, so everybody earns what the top shares do in every half-sample."""
    kept, replicate_values = [], resample.replicate_values
    monkeypatch.setattr(resample, "replicate_values", lambda *args: kept.append(replicate_values(*args)) or kept[-1])
    top = compare(no_outcome_below_the_cut(), "w", "y", {"a": "a", "b": "b"}, replicates=200, top=[0.6, 0.9])["top"]
    against = {(p["a"], p["b"], p["share"]): p for p in top["against"]["pairs"]}
    for share in (0.6, 0.9):
        p = against["a", "everybody", share]
        assert (p["difference"], p["se"], p["separated"]) == (0, 0, 0)
    value, everybody = kept[0][..., len(OWN):-1], kept[0][..., -1:]
    changing = np.concatenate([value.reshape(200, -1), (value - everybody)[:, 1]], axis=1)
    point = np.array([p["difference"] for key, p in against.items() if key[1] == "nobody" or key[0] == "b"])
    assert top["against"]["c"] == pytest.approx(resample.critical_value(point, changing)[0], rel=1e-9)


def test_a_difference_with_se_zero_is_not_separated():
    """With a cost, the share left out earns the cost in every half-sample: 0.1 x 0.003, with an interval of width 0."""
    pairs = compare(no_outcome_below_the_cut(), "w", "y", {"a": "a", "b": "b"}, replicates=200, top=[0.9], cost=0.003)["top"][
        "against"]["pairs"]
    p = next(p for p in pairs if (p["a"], p["b"]) == ("a", "everybody"))
    assert p["low"] == p["high"] == p["difference"] == pytest.approx(0.0003, abs=1e-15)
    assert (p["se"], p["separated"], p["identical"]) == (0, 0, False)


MODULE = sys.modules["uplift_compare.compare"]


def test_a_share_treats_the_first_rows_and_a_place_is_the_average_over_the_shares():
    """Against both written out: rows with a higher score go first, and those of its own score share."""
    rng = np.random.default_rng(6)
    w, y = rng.integers(0, 2, 60), rng.integers(0, 2, 60)

    def part(score, share):
        return [min(max((share * 60 - sum(score > s)) / sum(score == s), 0), 1) for s in score]

    for score in (rng.normal(size=60), rng.integers(0, 3, 60).astype(float), np.zeros(60)):
        model = resample.Ranked(score, w, y, np.zeros(60), np.zeros(60), np.arange(60), None, (0.1,))
        for share in (0.1, 0.333, 0.5, 1.0):
            np.testing.assert_allclose(model.treated_part(share), part(score, share), atol=1e-12)
        average = np.mean([part(score, share) for share in (np.arange(600) + 0.5) / 600], axis=0)
        np.testing.assert_allclose(1 - MODULE._position(score), average, atol=1e-3)


@pytest.mark.parametrize("rows, unequal", [(1, False), (1, True), (2, True)])
def test_the_skewness_is_that_of_new_draws_of_the_treatments(rows, unequal):
    """Against every draw of ten treatments, each for a group of `rows` rows: the root mean square of the sum of the cubed
    contributions to the difference, over their mean sum of squares to the power 1.5."""
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(10), rows)
    e = (rng.uniform(0.1, 0.95, 10) if unequal else np.full(10, 0.8))[groups]
    w = np.where(groups < 5, 1, 0)
    y, part = rng.lognormal(size=len(w)) + 3 * w, rng.choice([-1, 0, 0.4, 1], len(w))
    outcome = y - np.where(w == 1, np.median(y[w == 1]), np.median(y[w == 0]))
    squares = cubes = 0
    for draw in itertools.product((0, 1), repeat=10):
        treated = np.array(draw)[groups]
        probability = np.prod(np.where(treated == 1, e, 1 - e)[::rows])
        each = np.bincount(groups, part * outcome * np.where(treated == 1, 1 / e, -1 / (1 - e)))
        squares += probability * np.sum(each**2)
        cubes += probability * np.sum(each**3)**2
    assert MODULE._skewness(part, np.zeros(len(w)), MODULE._terms(y, w, e), groups) == pytest.approx(np.sqrt(cubes / squares**3))
    assert MODULE._skewness(part, part, MODULE._terms(y, w, e), groups) is None


def test_misses_is_the_exact_error_on_one_side_for_many_equal_outcomes():
    """Of k purchases each is a treated one with probability 0.9. The chance that the mean difference lies more than c standard
    errors above 0, over the normal one, averaged over c near 2 as the number of purchases of the control group is whole."""
    k, e = 3000, 0.9
    control = np.arange(k + 1)
    log = [math.lgamma(k + 1) - math.lgamma(i + 1) - math.lgamma(k - i + 1) + i * math.log(1 - e) + (k - i) * math.log(e) for i in control]
    difference = (k - control) / e - control / (1 - e)
    t = difference / np.sqrt((k - control) / e**2 + control / (1 - e)**2)
    skewness = (2 * e - 1) / math.sqrt(k * e * (1 - e))
    levels = np.linspace(1.8, 2.2, 201)
    exact = [np.exp(log)[t > c].sum() / (math.erfc(c / math.sqrt(2)) / 2) for c in levels]
    assert np.mean(exact) == pytest.approx(np.mean([MODULE._misses(skewness, c) for c in levels]), rel=0.03)
    assert np.mean(exact) > 1.15 and MODULE._misses(0, 2) == 1
    # a c* from two replicates can be above 100, where the normal tail is 0 as a float
    assert MODULE._misses(0.1, 30) == pytest.approx(MODULE._misses(0.1, 29.99), rel=0.01) and MODULE._misses(0.1, 100) < math.inf


def small_control(seed, rows=12_500):
    """No effect, 2% purchases, 95% of the rows treated: about 1.25 purchases of the control arm in a tenth of the rows."""
    r = np.random.default_rng(seed)
    w = (r.random(rows) < 0.95).astype(int)
    return pd.DataFrame({"w": w, "y": (r.random(rows) < 0.02).astype(int), "a": r.normal(size=rows), "constant": 0, "e": w.mean()})


def test_a_difference_whose_interval_misses_too_often_gets_no_verdict(monkeypatch):
    call = lambda: compare(small_control(18), "w", "y", {"a": "a", "constant": "constant"}, replicates=100, propensity="e",
                           primary="V3", top=[0.1, 0.9])
    monkeypatch.setattr(MODULE, "MISSES", math.inf)
    without = call()
    monkeypatch.setattr(MODULE, "MISSES", 3)
    out = call()
    families = [(f["families"]["V3"], f["top"], f["top"]["against"]) for f in (without, out)]
    first = families[1][2]["pairs"][0]
    assert (first["a"], first["b"], first["share"]) == ("a", "nobody", 0.1)
    assert families[0][2]["pairs"][0]["separated"] == 1  # a wrong verdict, as nothing has an effect
    assert (first["separated"], first["few"]) == (0, True) and first["misses"] > 3
    for before, after in zip(*families):
        assert "note" not in before and before["c"] == after["c"]
        for p, q in zip(before["pairs"], after["pairs"]):
            assert q["few"] == (q["misses"] > 3) and not p["few"]
            assert q == p | {"few": q["few"], "separated": 0 if q["few"] else p["separated"]}
    every = [p["few"] for p in families[1][2]["pairs"]]
    assert any(every) and not all(every)
    named = [f"{p['a']} - {p['b']} at {p['share']:g} ({p['misses']:.1f})" for p in families[1][2]["pairs"] if p["few"]]
    assert families[1][2]["note"] == ("few: the outcomes that decide these differences are too few or too skewed for a verdict, as the "
                                      f"interval misses on one side more than 3 times as often as it says: {', '.join(named)}")


def test_the_two_designs_that_a_count_of_outcomes_misses_are_few():
    """5% purchases with probabilities of 0.5 and 0.95, and a profit with cents in every row and 90% treated, where more than 20
    outcomes of each arm decide each difference. With equal arms no difference of the same outcomes is few."""
    r = np.random.default_rng(1)

    def few(n, e, profit):
        buy, e = r.random(n) < 0.05, np.where(r.random(n) < 0.5, *e)
        data = pd.DataFrame({"w": (r.random(n) < e).astype(int), "y": buy.astype(int), "a": r.normal(size=n), "b": r.normal(size=n), "e": e})
        assert min(np.count_nonzero(buy & (data["w"] == 0) & side) for side in (data["a"] > 0, data["a"] < 0)) > 20
        if profit:
            data["y"] = buy * r.lognormal(3, 1, n) + np.round(r.normal(0, 0.5, n), 2)
        out = compare(data, "w", "y", {"a": "a", "b": "b"}, replicates=100, propensity="e", primary="V3", top=[0.5])
        return {p["few"] for p in out["top"]["against"]["pairs"]}

    assert few(5000, (0.5, 0.95), False) == few(20_000, (0.9, 0.9), True) == {True}
    assert few(5000, (0.5, 0.5), False) == few(20_000, (0.5, 0.5), True) == {False}


def test_the_rows_of_a_group_count_as_one():
    """Every row twice, each pair a group, says what every row once does."""
    data = small_control(18, 3000)
    call = lambda frame, **options: compare(frame, "w", "y", {"a": "a", "constant": "constant"}, replicates=50, propensity="e",
                                            primary="V3", top=[0.5], **options)
    once, twice = call(data), call(pd.concat([data, data]).assign(g=[*range(3000)] * 2), group="g")
    for table in (lambda out: out["families"]["V3"], lambda out: out["top"]["against"]):
        assert [p["misses"] for p in table(twice)["pairs"]] == pytest.approx([p["misses"] for p in table(once)["pairs"]], rel=1e-6)


def test_leaving_out_rows_without_an_outcome_is_few_and_not_identical():
    """No outcome lies below a's cuts at 0.6 and 0.9, so the difference from everybody is 0 in every half-sample; the two
    treat different rows all the same."""
    top = compare(no_outcome_below_the_cut(), "w", "y", {"a": "a", "b": "b"}, replicates=50, top=[0.6, 0.9, 1])["top"]
    a = [p for p in top["against"]["pairs"] if (p["a"], p["b"]) == ("a", "everybody")]
    assert [(p["difference"], p["se"], p["misses"]) for p in a] == [(0, 0, None)] * 3
    assert [(p["identical"], p["few"]) for p in a] == [(False, True), (False, True), (True, False)]
    assert "a - everybody at 0.6 (no outcome), a - everybody at 0.9 (no outcome)" in top["against"]["note"]


def test_only_equal_rankings_are_identical():
    """`same` ranks as a does, with other scores. `swapped` changes the places of two rows of one arm without an outcome that
    follow each other, which changes no value of the first table and no half-sample's."""
    data = no_outcome_below_the_cut()
    last = data["a"].argsort()[:200]
    first, second = next((i, j) for i, j in itertools.pairwise(last) if data["w"][i] == data["w"][j])
    data["same"], data["swapped"] = data["a"] ** 3, data["a"]
    data.loc[[first, second], "swapped"] = data["a"][[second, first]].to_numpy()
    out = compare(data, "w", "y", {"a": "a", "same": "same", "swapped": "swapped"}, replicates=50, primary="V3", top=[0.5])
    for table in (out["families"]["V3"], out["top"]):
        same, swapped, _ = table["pairs"]
        assert (same["b"], same["identical"], same["few"]) == ("same", True, False)
        assert (swapped["b"], swapped["difference"], swapped["se"]) == ("swapped", 0, 0)
    assert not out["families"]["V3"]["pairs"][1]["identical"]  # another ranking
    assert out["top"]["pairs"][1]["identical"]  # the same half of the rows


def test_a_cost_written_into_the_outcome_gives_the_misses_and_verdicts_of_cost():
    """Treated rows without a purchase then have a negative outcome, the most common one of their arm."""
    r = np.random.default_rng(2)
    a, w = r.normal(size=4000), r.integers(0, 2, 4000)
    y = (r.random(4000) < 0.02 * np.exp(a - 0.5) + 0.01 * w).astype(int)
    data = pd.DataFrame({"w": w, "y": y, "net": y - 0.003 * w, "a": a, "b": r.normal(size=4000), "e": 0.5})
    call = lambda outcome, cost: compare(data, "w", outcome, {"a": "a", "b": "b"}, replicates=100, primary="V3", top=[0.3, 0.9],
                                         cost=cost)["top"]
    given, written = call("y", 0.003), call("net", 0)
    keys = ("a", "b", "share", "few", "separated")
    for before, after in ((given, written), (given["against"], written["against"])):
        assert [[p[k] for k in keys] for p in before["pairs"]] == [[p[k] for k in keys] for p in after["pairs"]]
        assert [p["misses"] for p in before["pairs"]] == pytest.approx([p["misses"] for p in after["pairs"]], rel=0.02)
    assert any(p["few"] for p in given["against"]["pairs"]) and not all(p["few"] for p in given["against"]["pairs"])


def test_a_cost_above_every_effect_puts_every_share_below_nobody_and_above_everybody(data):
    for p in run(data, top=[0.2, 0.6], cost=1)["top"]["against"]["pairs"]:
        assert p["separated"] == (-1 if p["b"] == "nobody" else 1)


def test_a_share_that_a_seed_reverses_is_not_separated_from_nobody():
    """Seed 2 of A ranks the rows in reverse, so that its top fifth loses the cost that the top fifth of seeds 0 and 1 earns."""
    data = example(rows=6000, seed=3)
    first = lambda frame: run(frame, replicates=100, top=[0.2], cost=0.1)["top"]["against"]["pairs"][0]
    kept, reversed_ = first(data), first(data.assign(a2=-data["a2"]))
    assert (kept["a"], kept["b"], kept["seed rule"], kept["separated"]) == ("A", "nobody", True, 1)
    assert reversed_["low"] == kept["low"] > 0 > reversed_["seed values"][2]
    assert (reversed_["seed rule"], reversed_["separated"]) == (False, 0)


def test_planned_sizes_of_the_top_shares_count_groups(data):
    top = run(data.assign(g=np.arange(len(data)) // 10), group="g", sizes=[600], top=[0.3])["top"]  # 150 groups
    for p in top["pairs"] + top["against"]["pairs"]:
        assert p["se"] > 0 and p["at sizes"] == [{"size": 600, "MDD": p["MDD"] / 2, "MDD_sim": p["MDD_sim"] / 2}]


def capped(seed, rows=3000):
    d = example(rows=rows, seed=seed)
    d["capped"] = np.minimum(d["a0"], d["a0"].quantile(0.9))  # a0 with its top tenth tied at the cap
    return d


@pytest.mark.parametrize("seed", [0, 3])
def test_two_models_that_treat_the_same_rows_at_a_share_below_one_are_identical(seed):
    """At share 0.3 A and Acap put the same rows above the cut in every half-sample (Acap only ties A's top tenth), so
    their values are equal, as all models' values are at share 1, and the pair does not enter c*."""
    out = compare(capped(seed), "w", "y", {"A": "a0", "Acap": "capped", "C": "c0"}, "mu0", "mu1", replicates=200,
                  top=[0.1, 0.3])["top"]
    p = next(p for p in out["pairs"] if (p["a"], p["b"], p["share"]) == ("A", "Acap", 0.3))
    assert p["identical"], (p["difference"], p["se"], out["c"])


def test_processes_give_the_same_replicates(data, monkeypatch):
    if "forkserver" in multiprocessing.get_all_start_methods():
        assert run(data, processes=2) == run(data)
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    with pytest.raises(ValueError, match="processes=2 needs the forkserver start method"):
        run(data, processes=2)


def test_processes_do_not_fork_a_process_with_threads(data):
    """Python 3.12 and later warn that fork() in a process with threads, such as a service, may deadlock the child."""
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        with warnings.catch_warnings(record=True) as caught:  # an "error" filter does not raise this warning
            warnings.simplefilter("always")
            out = run(data, processes=2)
    finally:
        stop.set()
        thread.join()
    assert [str(w.message) for w in caught if w.category is DeprecationWarning and "fork" in str(w.message)] == []
    assert out == run(data)


SCRIPT = """
import pandas as pd
from uplift_compare import compare
from uplift_compare.example import example
{guard}
    out = compare(example(rows=600, seed=1), "w", "y", {{"A": "a0", "B": "b0"}}, "mu0", "mu1", replicates=8,
                  processes=2)
    print("done")
"""


def test_a_script_given_on_stdin_stops_before_starting_workers(tmp_path):
    """The fork server imports the calling script from its file; a script read from stdin has none."""
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    script = SCRIPT.format(guard='if __name__ == "__main__":')
    run = subprocess.run([sys.executable, "-"], input=script, text=True, capture_output=True, cwd=tmp_path, timeout=120, check=False)
    last = run.stderr.strip().splitlines()[-1]
    assert run.returncode == 1 and last == ("ValueError: processes=2 starts workers from a fork server, which imports "
                                            "the calling script from its file, and '<stdin>' is not a file; run the "
                                            "script from a file or use processes=1"), last


def test_an_unguarded_script_stops_with_a_runtime_error(tmp_path):
    """The fork server runs the script's top level, whose call of compare() cannot start processes there."""
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    path = tmp_path / "unguarded.py"
    path.write_text(textwrap.dedent(SCRIPT.format(guard="if True:")))
    run = subprocess.run([sys.executable, str(path)], text=True, capture_output=True, cwd=tmp_path, timeout=120, check=False)
    errors = [line for line in run.stderr.splitlines() if re.match(r"[\w.]+(Error|Pool): ", line)]  # not warnings
    assert run.returncode == 1 and errors[-1].startswith("RuntimeError: the worker processes did not start"), errors


def test_a_script_whose_top_level_fails_in_the_fork_server_is_named_as_the_cause(tmp_path):
    """The fork server runs the script's top level again, here a line after the guard that uses compare()'s result."""
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    path = tmp_path / "after.py"
    path.write_text(textwrap.dedent(SCRIPT.format(guard='if __name__ == "__main__":')) + 'print(out["rows"])\n')
    run = subprocess.run([sys.executable, str(path)], text=True, capture_output=True, cwd=tmp_path, timeout=120, check=False)
    errors = [line for line in run.stderr.splitlines() if re.match(r"[\w.]+(Error|Pool): ", line)]
    assert run.returncode == 1 and errors[-1] == (
        "RuntimeError: the worker processes did not start; the usual cause is the calling script's top level, which the "
        "fork server runs again: put all of the script's work, such as reading data, calling compare() and using its "
        'result, under `if __name__ == "__main__":`'), errors


def test_concurrent_calls_give_the_results_of_serial_calls():
    inputs = [example(rows=1000, seed=s) for s in (5, 6)]
    serial = [run(d, replicates=100) for d in inputs]
    start = threading.Barrier(len(inputs))

    def call(frame):
        start.wait()
        return run(frame, replicates=100)

    with ThreadPoolExecutor(len(inputs)) as pool:
        out = list(pool.map(call, inputs))
    assert serial[0] != serial[1]
    assert out == serial


def stratified(n, shares, seed):
    """A trial in two strata of rows treated with probabilities `shares`, with the same effect everywhere.

    Model A scores the stratum and model B noise, so neither ranks the effect and every version's true
    difference between them is 0. Column e holds each row's probability of treatment."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, n)
    e = np.where(s == 1, shares[1], shares[0])
    w = (rng.random(n) < e).astype(int)
    base = 0.05 + 0.10 * s
    y = (rng.random(n) < base + 0.02 * w).astype(int)
    return pd.DataFrame({"w": w, "y": y, "a": s + 0.01 * rng.random(n), "b": rng.random(n), "e": e,
                         "mu0": base, "mu1": base + 0.02})


@pytest.mark.parametrize("seed", [1, 2])
def test_a_treated_share_that_varies_with_a_score_stops_the_comparison(seed):
    data = stratified(200_000, (0.2, 0.8), seed)
    with pytest.raises(ValueError, match=r"the treated share differs between deciles of model A's score \(p = 0 < [\d.e-]+\): "
                                         r"(0\.[78]\d\d, ){5}(0\.[12]\d\d, ){4}0\.[12]\d\d from the highest scores to the lowest"):
        compare(data, "w", "y", {"A": "a", "B": "b"}, replicates=20)


def own(out):
    """`out` without the library versions, which a propensity leaves out."""
    return out | {"values": {v: out["values"][v] for v in OWN},
                  "software": {k: out["software"][k] for k in ("uplift-compare", "numpy", "pandas")}}


@pytest.mark.parametrize("seed", [1, 2])
def test_one_treated_share_gives_the_results_of_its_propensity(seed):
    data = stratified(200_000, (0.5, 0.5), seed)
    default = compare(data, "w", "y", {"A": "a", "B": "b"}, replicates=20)
    given = compare(data.assign(e=data["w"].mean()), "w", "y", {"A": "a", "B": "b"}, replicates=20, propensity="e")
    assert not default.pop("treatment probabilities") and given.pop("treatment probabilities")
    assert own(default) == given


def test_a_propensity_equal_to_the_treated_share_changes_nothing(data):
    data = data.assign(g=np.arange(len(data)) // 2, p=data["w"].mean())
    default, given = run(data, group="g"), run(data, group="g", propensity="p")
    assert not default.pop("treatment probabilities") and given.pop("treatment probabilities")
    assert own(default) == given


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("mu", [None, "mu"])
def test_the_true_propensity_separates_no_version(seed, mu):
    data = stratified(200_000, (0.2, 0.8), seed)
    out = compare(data, "w", "y", {"A": "a", "B": "b"}, mu0=mu and "mu0", mu1=mu and "mu1", replicates=50, propensity="e")
    assert out["treatment probabilities"]
    assert {v: f["pairs"][0]["separated"] for v, f in out["families"].items()} == {v: 0 for v in OWN}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_distinct_scores_above_one_tie_block_stop_the_comparison(seed):
    """5% of rows, treated with probability 0.9, have distinct scores; the other rows, treated with probability 0.5,
    tie at the lowest score. The tie block starts in the first decile and lies mostly in the others."""
    rng = np.random.default_rng(seed)
    top = rng.random(200_000) < 0.05
    w = (rng.random(200_000) < np.where(top, 0.9, 0.5)).astype(int)
    y = (rng.random(200_000) < 0.1 + 0.02 * w).astype(int)
    data = pd.DataFrame({"w": w, "y": y, "a": np.where(top, 1 + rng.random(200_000), 0.0), "b": rng.random(200_000)})
    with pytest.raises(ValueError, match=r"the treated share differs between deciles of model A's score \(p = 0 <"):
        compare(data, "w", "y", {"A": "a", "B": "b"}, replicates=20)


def few_groups(groups, rows=100, seed=5):
    """`groups` groups of `rows` rows, ranked by group in A's score; each row treated with probability 0.5."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), rows)
    w = (rng.random(len(g)) < 0.5).astype(int)
    return pd.DataFrame({"g": g, "w": w, "y": (rng.random(len(g)) < 0.1 + 0.02 * w).astype(int),
                         "a": g + rng.random(len(g)), "b": rng.random(len(g))})


def test_a_treated_share_that_varies_between_twenty_groups_stops_the_comparison():
    data = few_groups(20)
    data["w"] = (data["g"] >= 10).astype(int)  # the groups of the higher scores are treated as a whole
    with pytest.raises(ValueError, match=r"the treated share differs between deciles of model A's score \(p = [\d.e-]+ <"
                                         r" [\d.e-]+\): (1\.000, ){5}(0\.000, ){4}0\.000 from"):
        compare(data, "w", "y", {"A": "a", "B": "b"}, group="g", replicates=20)


def test_fewer_groups_than_deciles_stop_the_comparison():
    with pytest.raises(ValueError, match="model A's score falls in 10 deciles and the rows in 8 resampling groups, too few "
                                         "to test whether the treated share is the same in every decile"):
        compare(few_groups(8), "w", "y", {"A": "a", "B": "b"}, group="g", replicates=20)
    out = compare(few_groups(8).assign(e=0.5), "w", "y", {"A": "a", "B": "b"}, group="g", replicates=20, propensity="e")
    assert out["groups"] == 8


def test_the_share_test_level_is_divided_by_the_number_of_models(data, monkeypatch):
    monkeypatch.setattr(resample, "share_test", lambda score, w, group: (np.full(10, 0.5), 0.004))
    run(data, {"A": "a0", "B": "b0"})  # p = 0.004 is not below 0.005 / 2
    monkeypatch.setattr(resample, "share_test", lambda score, w, group: (np.full(10, 0.5), 0.002))
    with pytest.raises(ValueError, match=r"model A's score \(p = 0.002 < 0.0025\)"):
        run(data, {"A": "a0", "B": "b0"})


@pytest.mark.parametrize("groups", [2, 7, 40])
def test_each_group_is_in_about_half_of_the_replicates(groups):
    group = np.repeat(np.arange(groups), 3)
    drawn = np.sum([resample.replicate_rows(group, 0, r) for r in range(1000)], axis=0)[::3] / 1000
    half = (groups // 2) / groups
    assert np.all(np.abs(drawn - half) < 5 * np.sqrt(half * (1 - half) / 1000)), drawn


@pytest.mark.parametrize("x, d1, d2, p", [(3.0, 1, 1, 0.33333333333333337), (2.5, 9, 11, 0.07709862728634104),
                                          (4.0, 9, 31, 0.001793238348611134), (1.0, 3, 5, 0.4648547899936351),
                                          (0.2, 9, 30, 0.9923015901259362), (50.0, 9, 3558203, 2.9073840245827037e-91),
                                          (12.0, 1, 100, 0.0007847827245154137), (1e-3, 4, 7, 0.9999974339516879)])
def test_the_f_tail(x, d1, d2, p):
    assert resample.f_tail(x, d1, d2) == pytest.approx(p, rel=1e-10)  # values of scipy.stats.f


def two_strata(shares, seed, n=1_000_000):
    """V2* of a model that ranks two strata with effects 0.30 and 0.02, treated with probabilities `shares`."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, n)
    e = np.where(s == 1, shares[0], shares[1])
    w = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < np.where(s == 1, 0.40 + 0.30 * w, 0.05 + 0.02 * w)).astype(int)
    zeros = np.zeros(n)
    ranked = resample.Ranked(s.astype(float), w, y, zeros, zeros, np.arange(n), None if shares == (0.5, 0.5) else e)
    return resample.point_values([ranked])[0][resample.STATISTICS.index("V2*")]


def test_v2_star_with_a_propensity_estimates_the_v2_star_of_one_treated_share():
    constant = two_strata((0.5, 0.5), 1)
    assert abs(constant - 0.1376) < 0.001
    for shares in ((0.8, 0.2), (0.2, 0.8)):
        assert abs(two_strata(shares, 2) - constant) < 0.0015, shares


def test_a_propensity_leaves_out_the_library_versions(data):
    pytest.importorskip("sklift.metrics")
    out = run(data.assign(e=0.5), propensity="e")
    assert list(out["values"]) == list(OWN) and set(out["software"]) == {"uplift-compare", "numpy", "pandas"}


def test_the_rows_of_a_group_count_once_in_the_share_test():
    data = stratified(4000, (0.45, 0.55), 3)
    score, w = data["a"].to_numpy(), data["w"].to_numpy()
    shares, p = resample.share_test(score, w, np.arange(4000))
    twice = resample.share_test(np.r_[score, score], np.r_[w, w], np.r_[np.arange(4000), np.arange(4000)])
    assert np.array_equal(twice[0], shares) and twice[1] == pytest.approx(p, rel=1e-9)
    assert 0 < resample.share_test(np.r_[score, score], np.r_[w, w], np.arange(8000))[1] < p / 1e6 < 1e-12  # rows apart


def test_v2_star_equals_scikit_uplift(data):
    sklift = pytest.importorskip("sklift.metrics")
    out = run(data)
    assert out["software"]["scikit-uplift"] == version("scikit-uplift")
    for m, columns in MODELS.items():
        library = sklift.qini_auc_score(data["y"], data[columns[0]], data["w"], negative_effect=True)
        assert abs(out["values"]["V2*"][m] - library) <= 1e-12
        assert out["values"]["V2"][m] == library


def test_the_log_level_of_causalml_is_restored(data):
    pytest.importorskip("causalml.metrics")
    log = logging.getLogger("causalml")
    before = log.level
    log.setLevel(logging.INFO)
    try:
        assert "V12" in run(data)["values"] and log.level == logging.INFO
    finally:
        log.setLevel(before)


def margins(data, seed=0):
    """`data` with a real-valued outcome in y: 0 without a purchase, lognormal with one, less 1 on a treated purchase."""
    return data.assign(y=data["y"] * (np.random.default_rng(seed).lognormal(0.5, 1.0, len(data)) - data["w"]))


REAL = [v for v in OWN if v not in ("V2*", "V5")]
REASONS = {"V2*": "its perfect ranking needs an outcome of 0 or 1",
           "V5": "it divides by q(1), which such an outcome can put near or below 0"}


def first_other(y):
    """The row, counted from 0, and the value of the first value of `y` other than 0 and 1."""
    row = next(i for i, x in enumerate(y) if x not in (0, 1))
    return {"row": row, "value": float(y[row])}


def test_a_real_valued_outcome_leaves_out_v2_star_and_v5_with_their_reasons(data):
    out = run(margins(data))
    assert list(out["values"])[:len(REAL)] == list(out["families"]) == REAL
    assert {v: out["left out"][v] for v in REASONS} == REASONS
    assert out["first value other than 0 and 1"] == first_other(margins(data)["y"])
    assert "left out" not in run(data) and "first value other than 0 and 1" not in run(data)


@pytest.mark.parametrize("version", ["V2*", "V5"])
def test_naming_a_version_left_out_of_a_real_valued_outcome_stops(data, version):
    with pytest.raises(ValueError) as error:
        run(margins(data), primary=version)
    first = first_other(margins(data)["y"])
    assert str(error.value) == (f"version {version} is not defined for outcome column 'y', which has values other than "
                                f"0 and 1 (the first is {first['value']!r} at row {first['row']}): {REASONS[version]}")


def test_a_named_version_of_a_real_valued_outcome_gives_its_values_and_family(data):
    every, named = run(margins(data)), run(margins(data), primary="V6")
    assert named == every | {
        "values": {"V6": every["values"]["V6"]}, "families": {"V6": every["families"]["V6"]},
        "software": {k: every["software"][k] for k in ("uplift-compare", "numpy", "pandas")}, "left out": REASONS}


def bad(data, column, value, row=5):
    data = data.copy()
    data[column] = data[column].astype(object)
    data.loc[row, column] = value
    return data


@pytest.mark.parametrize("change, message", [
    (lambda d: (bad(d, "w", 2), {}), "treatment column 'w' has value 2 at row 5; expected 0 or 1"),
    (lambda d: (bad(d, "w", "yes"), {}), "treatment column 'w' has value 'yes' at row 5; expected 0 or 1"),
    (lambda d: (d.assign(w=1), {}), "treatment column 'w' has only the value 1; both arms are needed"),
    (lambda d: (bad(d, "y", np.nan), {}), "outcome column 'y' has value nan at row 5; expected 0 or 1"),
    (lambda d: (d.assign(y=0), {}), "outcome column 'y' has only the value 0; both outcomes are needed"),
    (lambda d: (d.assign(y=d["y"].where(d.index != 5)), {}), "outcome column 'y' has value nan at row 5; expected 0 or 1"),
    (lambda d: (d.assign(y=(d.index < 1).astype(int)), {}), "a half-sample of 750 of the 1500 groups lacks treated rows"),
    (lambda d: (bad(margins(d), "y", np.nan), {}), "outcome column 'y' has value nan at row 5; expected a finite number"),
    (lambda d: (bad(margins(d), "y", np.inf), {}), "outcome column 'y' has value inf at row 5; expected a finite number"),
    (lambda d: (bad(margins(d), "y", "x"), {}), "outcome column 'y' has value 'x' at row 5; expected a finite number"),
    (lambda d: (d.assign(y=2.5), {}), "outcome column 'y' has only the value 2.5; two values are needed"),
    (lambda d: (margins(d).assign(g=d["w"], e=0.5), {"group": "g", "propensity": "e"}),
     "a half-sample of 1 of the 2 groups lacks treated rows or control rows, so"),
    (lambda d: (d.assign(g=d["w"], e=0.5), {"group": "g", "propensity": "e"}), "a half-sample of 1 of the 2 groups lacks treated rows"),
    (lambda d: (bad(d, "b1", np.inf), {}), "score of model B: column 'b1' has value inf at row 5; expected a finite number"),
    (lambda d: (bad(d, "a0", None), {}), "score of model A: column 'a0' has value None at row 5; expected a finite number"),
    (lambda d: (bad(d, "mu1", np.nan), {}), "mu1 column 'mu1' has value nan at row 5"),
    (lambda d: (d, {"mu1": None}), "give both mu0 and mu1, or neither"),
    (lambda d: (bad(d.assign(p=0.5), "p", 1.0), {"propensity": "p"}),
     "propensity column 'p' has value 1.0 at row 5; expected a number above 0 and below 1"),
    (lambda d: (bad(d.assign(p=0.5), "p", "half"), {"propensity": "p"}), "propensity column 'p' has value 'half' at row 5"),
    (lambda d: (d, {"propensity": "zz"}), "propensity column 'zz' is not in the data"),
    (lambda d: (bad(d.assign(g=np.arange(len(d)) // 3), "g", None), {"group": "g"}), "group column 'g' has value None at row 5"),
    (lambda d: (d.assign(g=1), {"group": "g"}), "at least two resampling groups are needed; got 1"),
    (lambda d: (d, {"models": {"A": MODELS["A"]}}), ("compare needs at least two models; got 1; to test a model "
     "against ranking at random, give a column of one constant value, such as 0 in every row, as the second model")),
    (lambda d: (d, {"models": {"A": MODELS["A"], "B": ["b0"]}}), "every model needs the same number of score columns"),
    (lambda d: (d, {"models": {"A": MODELS["A"], "B": []}}), "every model needs the same number of score columns"),
    (lambda d: (d, {"models": {"A": "a0", "B": "zz"}}), "score of model B: column 'zz' is not in the data"),
    (lambda d: (d, {"replicates": 1}), "replicates must be a whole number of at least 2; got 1"),
    (lambda d: (d, {"seed": -1}), "seed must be a whole number of at least 0; got -1"),
    (lambda d: (d, {"processes": 0}), "processes must be a whole number of at least 1; got 0"),
    (lambda d: (d, {"sizes": [1000, 0.5]}), "a planned test size must be a whole number of at least 1; got 0.5"),
    (lambda d: (d, {"top": [0.1, 0]}), "a top share must be above 0 and at most 1; got 0"),
    (lambda d: (d, {"top": [1.5]}), "a top share must be above 0 and at most 1; got 1.5"),
    (lambda d: (d, {"top": [0.1], "cost": -0.01}), "cost must be a finite number of at least 0; got -0.01"),
    (lambda d: (d, {"cost": 0.5}), "cost 0.5 needs at least one top share to apply to"),
])
def test_bad_input_names_the_column_and_value(data, change, message):
    frame, kwargs = change(data)
    models = kwargs.pop("models", MODELS)
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        run(frame, models, **kwargs)


def test_top_takes_a_list_of_shares(data):
    with pytest.raises(TypeError, match=r"top takes a list of shares, such as \[0.1\]; got 0.1"):
        run(data, top=0.1)


def call(data, **kwargs):
    return compare(data, "w", "y", {"A": ["a0", "a1"], "B": ["b0", "b1"], "C": ["c0", "c1"]}, "mu0", "mu1",
                   replicates=40, top=[0.1, 0.5, 1], **kwargs)


def test_calls_in_threads_with_worker_processes_give_the_results_of_serial_calls(tmp_path, monkeypatch):
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    inputs = [example(rows=rows, seed=s) for rows, s in ((1200, 5), (1800, 6), (1200, 7))]
    serial = [call(d) for d in inputs]
    start = threading.Barrier(len(inputs))

    def run_one(frame):
        start.wait()
        return call(frame, processes=2)

    with ThreadPoolExecutor(len(inputs)) as pool:
        out = list(pool.map(run_one, inputs))
    assert out == serial
    assert list(tmp_path.glob("uplift-compare-*")) == []


def test_calls_one_after_another_with_the_fork_server_running_give_serial_results(tmp_path, monkeypatch):
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    a, b = example(rows=1500, seed=8), example(rows=1500, seed=9)  # same shapes, other values
    first, second, again = call(a, processes=3), call(b, processes=3), call(a, processes=2)
    assert (first, second, again) == (call(a), call(b), call(a))
    assert list(tmp_path.glob("uplift-compare-*")) == []


def test_groups_propensity_ties_and_top_shares_give_serial_results_bit_for_bit():
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    d = example(rows=2000, seed=11)
    d["g"] = np.arange(2000) // 3
    d["e"] = np.where(d["c0"] > 0, 0.45, 0.55)
    d["t"] = np.round(d["b0"], 2)
    models = {"A": "a0", "B": "t", "C": "c0"}
    kw = {"group": "g", "propensity": "e", "replicates": 30, "top": [0.05, 0.37, 1], "cost": 0.01}
    assert compare(d, "w", "y", models, "mu0", "mu1", processes=3, **kw) == compare(d, "w", "y", models, "mu0", "mu1", **kw)


def test_the_directory_is_removed_when_writing_the_files_fails(tmp_path, monkeypatch):
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    save, calls = np.save, []

    def failing(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 3:
            raise OSError(28, "No space left on device")
        return save(*args, **kwargs)

    monkeypatch.setattr(np, "save", failing)
    with pytest.raises(OSError):
        call(example(rows=600, seed=1), processes=2)
    assert len(calls) == 3 and list(tmp_path.glob("uplift-compare-*")) == []
