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
import tracemalloc
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

from uplift_compare import compare, resample
from uplift_compare import draws as draws_module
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
            assert p["MDD"] <= p["MDD_sim"] == (max(out["families"][v]["c"]) + 0.84) * p["se"]
            assert p["seed rule"] == bool(np.all(np.sign(p["seed values"]) == np.sign(p["seed values"][0])))


def slow_quantile(values):
    """The 97.5th percentile of the values: the one at place 0.975 (n + 1), on a straight line between two of them, and a
    hundred-thousandth more, by which a tie is no verdict."""
    ranked, at = sorted(values), 0.975 * (len(values) + 1)
    return (ranked[int(at) - 1] + (at - int(at)) * (ranked[int(at)] - ranked[int(at) - 1])) * (1 + 1e-5)


def slow_more(own, other, size, among):
    """What an arm adds to a squared standard error by D049, with `among` people of the whole arm. `own` and `other`: for each group with an outcome in
    the arm and in the other one the amount that the difference counts, the amount, and how often the group is there."""
    counted = lambda of: sum(times * (part / amount)**2 for part, amount, times in of)
    square = lambda of: sum(times * part**2 for part, _, times in of)
    mean = lambda of: sum(times * amount**2 for _, amount, times in of) / sum(times for *_, times in of) if of else 0
    scale = ((square(other) / mean(other) if other else 0) + among) / (counted(other) + among)
    return max(0, (counted(own) + 1) * (square(own) + among * scale * mean(own)) / (counted(own) + among) - square(own)) / size**2


def slow_draws(sides, y, rest, gain, w, e, groups, draws, seed, cost=None, beside=0):
    """draws.draw() row by row, from the text of D029, and with a `cost` from those of D049 and D055: the standard error of each difference,
    and each difference over its own in each draw. `sides`: for each difference, the part of each row that the first side treats less that of the second."""
    n, block, held, chance = len(w), draws_module.BLOCK, draws_module.HELD, {1: e, 0: 1 - e}
    amount = [y[i] - np.median(y[w == w[i]]) for i in range(n)]
    bought = [i for i in range(n) if amount[i] != 0]
    among = 20 * len(bought) * sum(amount[i]**2 for i in bought) / sum(abs(amount[i]) for i in bought)**2 if bought else 20
    of_group = [[i for i in range(n) if groups[i] == g] for g in sorted(set(groups))]
    whole = [group for group in of_group if len({w[i] for i in group}) == len({e[i] for i in group}) == 1]
    single = [group for group in of_group if group not in whole]
    added = n * cost / np.average([abs(amount[i]) for i in bought], weights=[1 / chance[w[i]][i] for i in bought]) if cost else 0  # the outcomes that earn the cost
    left = np.array([min(1, added / sum(1 / e[j] for j in bought if w[j])) if added and w[i] and amount[i] != 0 else 0 for i in range(n)])
    for group in whole:
        left[group] = max(left[group])

    # The units drawn in turn: as many groups as a whole as a block holds, then the rows of as many of the others, all of one size
    turns = [[whole[at:at + block]] for at in range(0, len(whole), block)]
    for size in sorted({len(group) for group in single}):
        of_size, step = [group for group in single if len(group) == size], max(1, block // max(size, 2 * (len(sides) + beside) + 2))
        for some in (of_size[at:at + step] for at in range(0, len(of_size), step)):
            turns.append([[[i] for group in some for i in group[low:low + block]] for low in range(0, size, block)])
    rng, treated = np.random.default_rng([20261115, 5, seed]), np.empty((draws, n), int)  # -1 for a row that is left out
    for turn in turns:
        for at in range(0, draws, held):
            for units in turn:
                uniform = rng.random((min(held, draws - at), len(units)), dtype=np.float32)
                for unit, u in zip(units, uniform.T):
                    treated[at:at + held, unit] = (u < e[unit[0]])[:, None]
                may_leave = [unit for unit in units if left[unit[0]] or left.any() and unit not in whole]
                for unit, u in zip(may_leave, rng.random((len(uniform), len(may_leave)), dtype=np.float32).T):
                    treated[at:at + held, unit] = np.where((u >= left[unit[0]])[:, None], treated[at:at + held, unit], -1)
    who, extra, times = [], [], np.zeros((draws, 0), int)  # people taken at random, who add, if treated, the amount of another one
    if added:
        who, extra = rng.integers(0, n, block), rng.choice(np.abs(amount)[bought], block)
        times = np.vstack([rng.poisson(added / block * e[who], (min(held, draws - at), block)) for at in range(0, draws, held)])

    def one(a, treated, times=(), known=[0] * n):
        """The difference of the two weighted means and its squared standard error. `known`: what the predictions say of each row."""
        of = {arm: [[sum(f(i) / chance[arm][i] for i in group if treated[i] == arm) for f in (
            lambda i: a[i] * rest[i], lambda i: 1, lambda i: a[i] * amount[i], lambda i: abs(amount[i]))] + [1] for group in of_group] for arm in (0, 1)}
        of[1] += [[a[i] * x / e[i], 1 / e[i], a[i] * x / e[i], x / e[i], c] for i, x, c in zip(who, extra, times)]
        size = {arm: sum(c * weight for _, weight, *_, c in of[arm]) for arm in (0, 1)}
        mean = {arm: sum(c * x for x, *_, c in of[arm]) / size[arm] for arm in (0, 1)}
        error = {arm: [(x - mean[arm] * weight) / size[arm] for x, weight, *_ in of[arm]] for arm in (0, 1)}
        square = sum((treat - control + sum(known[i] for i in group))**2 for treat, control, group in zip(error[1], error[0], of_group))
        square += sum(c * x**2 for x, c in zip(error[1][len(of_group):], times))
        if cost is not None and any(a[i] * amount[i] for i in range(n)):
            counted = {arm: [row[2:] for row in of[arm] if row[3] and row[4]] for arm in (0, 1)}
            square += sum(slow_more(counted[arm], counted[1 - arm], size[arm], among) for arm in (0, 1))
        return mean[1] - mean[0], square

    se, t = [], []
    for a in sides:
        effect = np.multiply(a, gain)
        se.append(math.sqrt(one(a, w, known=(effect - np.mean(effect)) / n)[1]))
    stay = sum(1 - left)
    middle = [(sum(a * rest * (1 - left)) + added * (np.mean([a[i] * x for i, x in zip(who, extra)]) if added else 0)) / (stay + added)
              - sum(a * rest * (1 - left)) / stay for a in map(np.array, sides)]  # the mean of the draws, 0 without a cost
    for draw, c in zip(treated.tolist(), times.tolist()):
        if not {0, 1} <= set(draw):  # one of the arms is empty
            t.append([0.0] * len(sides))
            continue
        made = [one(a, draw, c) for a in sides]
        t.append([(d - m) / math.sqrt(square) if square > 1e-20 else 0.0 for (d, square), m in zip(made, middle)])  # no verdict without a standard error
    return se, t


@pytest.mark.parametrize("design", ["one share", "propensity", "groups", "groups, propensity", "rows of groups",
                                    "rows of groups, propensity"])
def test_the_critical_values_are_those_of_new_draws_written_out(design, monkeypatch):
    """Skewed amounts, a small control group, three models and two shares, one with a tie at the cut. Each family's two critical
    values, the standard errors at the shares, the intervals and the detectable differences against the draws row by row."""
    monkeypatch.setattr(draws_module, "BLOCK", 48)  # in which the rows of three groups are drawn at a time for one table, and of one for two
    r = np.random.default_rng(8)
    n, person = 80, r.permutation(np.repeat(np.arange(40), r.permutation([1, 2, 2, 3] * 10)))
    e = np.where(r.random(n) < 0.5, 0.6, 0.9) if "propensity" in design else np.full(n, 0.8)
    if design == "groups, propensity":
        e = e[person]
    w = ((r.random(40) < 0.6)[person] if design.startswith("groups") else r.random(n) < e).astype(int)
    data = pd.DataFrame({"w": w, "y": r.lognormal(0, 1, n), "mu0": r.random(n), "mu1": r.random(n) + 0.2, "a": r.normal(size=n),
                         "b": r.integers(0, 6, n).astype(float), "c": r.normal(size=n), "e": e, "person": person})
    options = ({"group": "person"} if "groups" in design else {}) | ({} if "one share" in design else {"propensity": "e"})
    monkeypatch.setattr(resample, "share_test", lambda *args: (np.zeros(1), 1.0))  # too few rows for it
    out = compare(data, "w", "y", {m: m for m in "abc"}, "mu0", "mu1", replicates=20, seed=5, top=[0.2, 0.55], cost=0.1, **options)

    ahead = {m: [(sum(data[m] > s), sum(data[m] == s)) for s in data[m]] for m in "abc"}
    part = {(m, k): [min(max((k * n - before) / size, 0), 1) for before, size in ahead[m]] for m in "abc" for k in (0.2, 0.55)}
    part |= {("nobody", k): [0] * n for k in (0.2, 0.55, 1)} | {("everybody", k): [1] * n for k in (0.2, 0.55, 1)}
    places = {m: [sum(np.arange(before + 1, before + size + 1)) / size / n for before, size in ahead[m]] for m in "abc"}
    sums = {m: [np.mean([sum(1 / k for k in range(place, n + 1)) for place in range(before + 1, before + size + 1)])
                for before, size in ahead[m]] for m in "abc"}
    y, mu0, mu1, groups = (data[c].to_numpy() for c in ("y", "mu0", "mu1", "person"))
    if "groups" not in design:
        groups = np.arange(n)
    groups = pd.factorize(groups)[0]
    e = e if options.get("propensity") else np.full(n, w.mean())
    less = lambda x, y, sign=1: [sign * (p - q) for p, q in zip(x, y)]
    mean = {arm: np.average(y[w == arm], weights=1 / (e if arm else 1 - e)[w == arm]) for arm in (0, 1)}
    centred, rest = [v - mean[arm] for v, arm in zip(y, w)], y - np.where(w == 1, mu1, mu0)
    of, apart = lambda family: [(p["a"], p["b"], p.get("share")) for p in family["pairs"]], []
    against = len(out["top"]["against"]["pairs"])
    for family, side, outcomes, options in (
            (out["top"], lambda a, b, k: less(part[a, k], part[b, k]), (rest, mu1 - mu0), {"beside": against}),
            (out["top"]["against"], lambda a, b, k: less(part[a, k], part[b, k]), (rest, mu1 - mu0), {"cost": 0.1}),
            (out["families"]["V3"], lambda a, b, k: less(places[a], places[b], -1), (centred, [0] * n), {}),
            (out["families"]["V6"], lambda a, b, k: less(places[a], places[b], -1), (rest, mu1 - mu0), {}),
            (out["families"]["V11"], lambda a, b, k: less(sums[a], sums[b]), (rest, mu1 - mu0), {})):
        se, t = slow_draws([side(*label) for label in of(family)], y, *outcomes, w, e, groups, 100, 5, **options)
        assert family["c"] == pytest.approx([slow_quantile([max(x) for x in t]), slow_quantile([-min(x) for x in t])], rel=1e-9)
        apart.append(abs(family["c"][0] - family["c"][1]))
        for p, own, each in zip(family["pairs"], se, zip(*t)):
            if "share" in p:
                assert p["se"] == pytest.approx(own, rel=1e-9)
            alone = max(slow_quantile(each), slow_quantile([-x for x in each]))
            assert p["MDD"] == pytest.approx((alone + 0.84) * p["se"], rel=1e-9)
            assert (p["low"], p["high"]) == (p["difference"] - family["c"][0] * p["se"], p["difference"] + family["c"][1] * p["se"])
    assert max(apart) > 0.1  # the two are far enough apart to tell which is which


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
        assert out["families"][v]["c"] == swapped["families"][v]["c"][::-1]  # below for one is above for the other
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
        named = run(data, primary=v, top=[0.2])
        assert f"({v})" in named["answer"].splitlines()[1]
        assert named == every | {"values": {v: every["values"][v]}, "families": {v: every["families"][v]}, "answer": named["answer"]}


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
    top, answer, alone = out.pop("top"), out.pop("answer"), run(data)
    assert answer.splitlines()[1] == alone.pop("answer").splitlines()[0] and out == alone
    assert (top["shares"], top["cost"], list(top["values"])) == ([0.1, 0.5, 1.0], 0.02, list(MODELS))
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    assert [(p["a"], p["b"], p["share"]) for p in top["pairs"]] == [(a, b, k) for k in (0.1, 0.5, 1.0) for a, b in pairs]
    for p in top["pairs"]:
        k = top["shares"].index(p["share"])
        assert p["difference"] == pytest.approx(top["values"][p["a"]][k] - top["values"][p["b"]][k], abs=1e-15)
        assert p["low"] <= p["difference"] <= p["high"] and p["MDD_sim"] == (max(top["c"]) + 0.84) * p["se"]
        assert p["identical"] == (p["share"] == 1)  # every model treats every row
    w, y, mu0, mu1 = (data[c].to_numpy() for c in ("w", "y", "mu0", "mu1"))
    gamma = mu1 - mu0 + w * (y - mu1) / w.mean() - (1 - w) * (y - mu0) / (1 - w.mean())
    assert top["values"]["A"][2] == pytest.approx(gamma.mean() - 0.02, abs=1e-15)
    # the cost moves every model's value at a share by the same amount and leaves the differences as they are
    free = run(data, top=[0.1, 0.5, 1])["top"]
    assert (free["pairs"], free["c"]) == (top["pairs"], top["c"])
    for m in MODELS:
        assert free["values"][m] == pytest.approx([v + 0.02 * k for v, k in zip(top["values"][m], top["shares"])], abs=1e-15)
    alone = run(data, top=[0.1], primary="V6")["top"]  # the critical values hold for every pair at every share at once
    assert alone["pairs"][0]["se"] == top["pairs"][0]["se"] and all(np.less_equal(alone["c"], top["c"]))


def test_top_shares_give_each_models_difference_from_treating_nobody_and_everybody(data):
    shares, cost = [0.1, 0.5, 1.0], 0.02
    top = run(data, top=shares, cost=cost)["top"]
    pairs = top["against"]["pairs"]
    assert [(p["a"], p["b"], p["share"]) for p in pairs] == [(m, b, k) for m in MODELS for b in ("nobody", "everybody") for k in shares] + [("everybody", "nobody", 1.0)]
    w, y, mu0, mu1 = (data[c].to_numpy() for c in ("w", "y", "mu0", "mu1"))
    gamma = mu1 - mu0 + w * (y - mu1) / w.mean() - (1 - w) * (y - mu0) / (1 - w.mean())
    assert top["everybody"] == pytest.approx(gamma.mean() - cost, abs=1e-15)
    for p in pairs:
        value = top["everybody"] if p["a"] == "everybody" else top["values"][p["a"]][shares.index(p["share"])]
        assert p["difference"] == pytest.approx(value - (top["everybody"] if p["b"] == "everybody" else 0), abs=1e-15)
        assert p["low"] <= p["difference"] <= p["high"] and p["MDD_sim"] == (max(top["against"]["c"]) + 0.84) * p["se"]
        assert p["seed values"][0] == p["difference"] and len(p["seed values"]) == 3
        assert p["identical"] == (p["b"] == "everybody" and p["share"] == 1), p  # the top 100% are everybody
    # a cost C per treated row takes C x share off the difference from nobody, adds C x (1 - share) to that from
    # everybody, and leaves the standard errors as they are; the critical values are those of draws in which a treatment earns it (D049)
    free = run(data, top=shares)["top"]["against"]
    assert free["c"] != top["against"]["c"]
    for p, q in zip(free["pairs"], pairs):
        shift = cost * p["share"] if p["b"] == "nobody" else -cost * (1 - p["share"])
        assert q["difference"] == pytest.approx(p["difference"] - shift, abs=1e-15) and q["se"] == p["se"]
    assert run(data, top=shares, cost=cost, primary="V4")["top"] == top  # whichever version is computed


def no_outcome_below_the_cut(rows=2000):
    """A trial whose outcomes of 1 all lie in the top half by the score a, and a second score b that spreads them."""
    r = np.random.default_rng(5)
    a, w = r.normal(size=rows), r.integers(0, 2, rows)
    return pd.DataFrame({"w": w, "y": ((r.random(rows) < 0.04) & (a > 0)).astype(int), "a": a, "b": r.normal(size=rows)})


def test_a_difference_that_no_outcome_decides_has_se_zero_and_leaves_the_critical_values_as_they_are(monkeypatch):
    """No outcome lies below a's cuts at 0.6 and 0.9, so everybody earns what the top shares do in every draw."""
    kept, draw = [], draws_module.draw
    monkeypatch.setattr(draws_module, "draw", lambda *args, **options: kept.append(draw(*args, **options)) or kept[-1])
    top = compare(no_outcome_below_the_cut(), "w", "y", {"a": "a", "b": "b"}, replicates=50, top=[0.6, 0.9])["top"]
    against = [(p["a"], p["b"]) for p in top["against"]["pairs"]]
    for key, p in zip(against, top["against"]["pairs"]):
        assert ((p["difference"], p["se"], p["separated"]) == (0, 0, 0)) == (key == ("a", "everybody"))
    t = kept[-1][-1][:, [key != ("a", "everybody") for key in against]]
    assert top["against"]["c"] == draws_module.critical(t, np.full(t.shape[1], True))[0]


def test_a_difference_with_se_zero_is_few_and_has_no_interval():
    """With a cost, the share left out earns the cost in every draw: 0.1 x 0.003."""
    pairs = compare(no_outcome_below_the_cut(), "w", "y", {"a": "a", "b": "b"}, replicates=200, top=[0.9], cost=0.003,
                    sizes=[100])["top"]["against"]["pairs"]
    p = next(p for p in pairs if (p["a"], p["b"]) == ("a", "everybody"))
    assert p["difference"] == pytest.approx(0.0003, abs=1e-15)
    assert (p["se"], p["few"], p["separated"], p["identical"]) == (0, True, 0, False)
    assert p["low"] is p["high"] is p["MDD"] is p["MDD_sim"] is None and p["at sizes"] == [{"size": 100, "MDD": None, "MDD_sim": None}]


def known(share):
    """Outcome predictions that equal the outcome in the top `share` of the rows by the score a and miss it by some noise in the others."""
    r = np.random.default_rng(4)
    a, w, effect = r.normal(size=2000), r.integers(0, 2, 2000), 3 * r.normal(size=2000)
    y = w * effect + np.where(a >= np.quantile(a, 1 - share), 0, r.normal(size=2000))
    return pd.DataFrame({"w": w, "y": y, "mu0": 0.0, "mu1": effect, "a": a, "b": r.normal(size=2000), "e": 0.5})


def test_a_difference_that_no_draw_gives_a_standard_error_is_few():
    """The predictions leave no error in the top 60% by a, which c ranks the other way round. So every draw gives the top halves of the two the
    difference 0, and its critical values would be 0. The data's standard error is that of the predicted effects."""
    data = known(0.6)
    first = data["a"].argsort()[::-1][:1200]
    data["c"] = data["a"]
    data.loc[first, "c"] = data["a"][first[::-1]].to_numpy()
    top = compare(data, "w", "y", {"a": "a", "b": "b", "c": "c"}, "mu0", "mu1", replicates=50, propensity="e", primary="V3", top=[0.5])["top"]
    a_b, a_c, b_c = top["pairs"]
    assert (a_c["b"], a_c["few"], a_c["separated"], a_c["low"]) == ("c", True, 0, None) and a_c["se"] > 0.02
    assert not any(p["few"] for p in (a_b, b_c, *top["against"]["pairs"]))


def test_a_difference_with_se_zero_is_few_although_an_outcome_decides_it():
    """`swapped` changes the places of two purchases of one arm that follow each other, which changes no value and no half-sample's. A new
    draw can put the two in different arms."""
    data = no_outcome_below_the_cut()
    first, second = next((i, j) for i, j in itertools.pairwise(data["a"].argsort()[1000:]) if data["w"][i] == data["w"][j])
    data["swapped"] = data["a"]
    data.loc[[first, second], "swapped"], data.loc[[first, second], "y"] = data["a"][[second, first]].to_numpy(), 1
    p = compare(data, "w", "y", {"a": "a", "swapped": "swapped"}, replicates=50, primary="V3")["families"]["V3"]["pairs"][0]
    assert (p["difference"], p["se"], p["few"], p["identical"], p["low"]) == (0, 0, True, False, None)


def test_predictions_equal_to_the_outcome_stop_the_call():
    data = known(1)
    for y in (data["y"], data["y"] * (1 + 1e-14)):  # and up to rounding
        with pytest.raises(ValueError, match="mu0 column 'mu0' and mu1 column 'mu1', equal outcome column 'y' in every row, so they were made"):
            compare(data.assign(y=y), "w", "y", {"a": "a", "b": "b"}, "mu0", "mu1", replicates=2, propensity="e")


def test_a_share_treats_the_first_rows_and_a_place_is_the_average_over_the_shares():
    """Against both written out: rows with a higher score go first, and those of its own score share."""
    rng = np.random.default_rng(6)

    def part(score, share):
        return [min(max((share * 60 - sum(score > s)) / sum(score == s), 0), 1) for s in score]

    for score in (rng.normal(size=60), rng.integers(0, 3, 60).astype(float), np.zeros(60)):
        model = draws_module.Placed(score)
        for share in (0.1, 0.333, 0.5, 1.0):
            np.testing.assert_allclose(model.part(share), part(score, share), atol=1e-12)
        average = np.mean([part(score, share) for share in (np.arange(600) + 0.5) / 600], axis=0)
        np.testing.assert_allclose(1 + model.weight("places"), average, atol=1e-3)
    part = draws_module.Placed(-np.arange(1700.0)).part(0.07)  # 0.07 * 1700 is 119.00000000000001
    assert (part[118], part[119]) == (1, 0)


def small_control(seed, rows=12_500):
    """No effect, 2% purchases, 95% of the rows treated: about 1.25 purchases of the control arm in a tenth of the rows."""
    r = np.random.default_rng(seed)
    w = (r.random(rows) < 0.95).astype(int)
    return pd.DataFrame({"w": w, "y": (r.random(rows) < 0.02).astype(int), "a": r.normal(size=rows), "constant": 0, "e": w.mean()})


def test_a_control_group_without_a_purchase_in_a_share_gives_no_verdict():
    """The top tenth holds 27 purchases, all of treated rows, which happens in a quarter of the draws. The interval of the difference reaches below 0."""
    data = small_control(18)
    inside = data[(data["a"] >= data["a"].quantile(0.9)) & (data["y"] == 1)]
    p = compare(data, "w", "y", {"a": "a", "constant": "constant"}, replicates=100, propensity="e", primary="V3",
                top=[0.1, 0.9])["top"]["against"]["pairs"][0]
    assert (p["a"], p["b"], p["share"], inside["w"].min()) == ("a", "nobody", 0.1, 1)
    assert p["difference"] > p["se"] and p["low"] < 0 and (p["separated"], p["few"]) == (0, False)


def test_amounts_that_are_alike_count_twenty_people(monkeypatch):
    """An outcome of 0 or 1, with probabilities of treatment and people of several rows: 20 count to the last bit, in the data and in the draws."""
    r, more, given = np.random.default_rng(6), draws_module.more, set()
    monkeypatch.setattr(draws_module, "more", lambda own, other, n, among: given.add(among) or more(own, other, n, among))
    e = r.choice([0.3, 0.7], 5000)
    data = pd.DataFrame({"w": (r.random(5000) < e) * 1, "y": (r.random(5000) < 0.2) * 1, "a": r.random(5000), "b": 0, "e": e, "person": r.integers(0, 3000, 5000)})
    compare(data, "w", "y", {"a": "a", "b": "b"}, propensity="e", group="person", top=[0.2], cost=0.01, replicates=20)
    assert given == {20}


def test_a_tie_between_the_data_and_the_draws_is_no_verdict():
    """Of a difference of as many standard errors in the data as in half of the draws, up to the rounding of the draws, the interval
    reaches 0."""
    for t in np.linspace(2, 4, 101):
        c, _ = draws_module.critical(np.tile([[t], [-t]], (50, 1)) * (1 - 1e-6), np.array([True]))
        d = np.array([t * 0.1])
        assert resample.family(d, np.array([0.1]), c, d[None])["separated"] == 0 and c[0] < 1.001 * t


@pytest.mark.parametrize("by_row", [True, False])
def test_a_few_large_groups_are_drawn_a_block_at_a_time(by_row, monkeypatch):
    """Four groups that each hold several blocks of rows, treated by row or as a whole, against the draws row by row; and on 200 times
    the rows the draws hold what a block needs, 4 MB by row and 2 as a whole, where all rows and draws at once need 35 and 7."""
    def inputs(n):
        r = np.random.default_rng(2)
        groups = r.integers(0, 4, n)
        w = r.integers(0, 2, n) if by_row else np.array([1, 0, 1, 0])[groups]
        parts = np.array([r.random(n) < 0.5, r.choice([-1, 0, 0.3, 1], n)], float)
        return parts, r.lognormal(size=n), r.random(n), w, r.uniform(0.3, 0.7, 4)[groups], groups

    parts, y, gain, w, e, groups = inputs(200)
    monkeypatch.setattr(draws_module, "BLOCK", 16)
    se, _, _, t = draws_module.draw(lambda rows: parts[:, rows], 2, y, y, gain, w, e, groups, 100, 1)
    slow_se, slow_t = slow_draws(parts, y, y, gain, w, e, groups, 100, 1)
    np.testing.assert_allclose(se, slow_se)
    np.testing.assert_allclose(t, slow_t, rtol=1e-9, atol=1e-12)
    monkeypatch.undo()
    parts, y, gain, w, e, groups = inputs(40_000)
    tracemalloc.start()
    draws_module.draw(lambda rows: parts[:, rows], 2, y, y, gain, w, e, groups, 200, 1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < (6e6 if by_row else 4e6), peak


def test_the_predicted_effects_are_in_the_standard_error_of_the_data_and_in_no_draw():
    """A new draw of the treatments leaves the rows and their predictions as they are."""
    r = np.random.default_rng(3)
    parts, y, gain, w = r.choice([-1.0, 0, 1], (3, 400)), r.normal(size=400), 3 * r.normal(size=400), r.integers(0, 2, 400)
    call = lambda gain: draws_module.draw(lambda rows: parts[:, rows], 3, y, y, gain, w, np.full(400, 0.5), np.arange(400), 100, 1)
    (se, *_, t), (se_without, *_, t_without) = call(gain), call(0 * gain)
    assert np.all(se > 1.3 * se_without)
    np.testing.assert_array_equal(t, t_without)


def stores(by_row=False, seed=2):
    """No effect. 12 stores of 25 rows, each with a level of its own, treated by row or as a whole but for one row."""
    r = np.random.default_rng(seed)
    store = np.repeat(np.arange(12), 25)
    w = r.integers(0, 2, 300) if by_row else (store % 2 + (np.arange(300) == 7)) % 2
    return pd.DataFrame({"w": w, "y": 3 * r.normal(size=12)[store] + r.normal(size=300), "a": r.normal(size=300), "constant": 0,
                         "store": store, "e": 0.5})


def values_of(data, table="against", **options):
    """The critical values of the top half against nobody and everybody, or with "top" against the other model's, from 4,000 draws."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(draws_module, "DRAWS", 200)
        top = compare(data, "w", "y", {"a": "a", "constant": "constant"}, replicates=20, propensity="e", primary="V3", top=[0.5],
                      **{"group": "store"} | options)["top"]
    return (top["against"] if table == "against" else top)["c"]


@pytest.mark.parametrize("by_row", [True, False])
def test_a_draw_has_the_standard_error_of_its_groups(by_row):
    """Over the standard error of 300 rows a draw is close to normal, and over that of 12 stores it has the tails of a t with 11 degrees
    of freedom, also when one of the stores has a row in the other arm."""
    data = stores(by_row)
    assert min(values_of(data, "top")) > 1.05 * max(values_of(data, "top", group=None))  # 2.20 and 1.96 are their quantiles


@pytest.mark.parametrize("design", ["a whole", "rows", "rows with probabilities of their own"])
def test_the_order_of_the_rows_changes_nothing(design):
    """Stores as a whole with a probability each, and rows of stores, some of which lie in one arm by chance."""
    data = stores(by_row=design != "a whole")
    if design == "a whole":
        data["w"], data["e"] = data["store"] % 2, data["store"].map(lambda k: [0.2, 0.5, 0.8][k % 3])
    else:
        data.loc[data["store"] < 6, "w"] = data["store"] % 2
        data["e"] = np.where(np.arange(300) % 25 < 3, 0.1, 0.5) if "own" in design else 0.5
    assert values_of(data) == pytest.approx(values_of(data[::-1]), rel=0.1)


def test_a_group_treated_as_a_whole_needs_one_probability():
    """The first row of the store has 0.05 and its other rows 0.5: drawn with one of the two, the store would rarely be treated."""
    data = stores().assign(w=lambda d: d["store"] % 2, store=lambda d: "store " + d["store"].astype(str))
    assert values_of(data)[0] > 0
    data.loc[100, "e"] = 0.05
    for rows, name in ((data, "'store 4'"), (data[::-1], "'store 4'"), (data.assign(store=np.repeat(np.arange(12), 25)), "4")):
        with pytest.raises(ValueError, match=f"group {name} of column 'store' needs one probability of treatment, and its rows have from "
                                             "0.05 to 0.5 in propensity column 'e': no group has treated and control rows.*leave out the group"):
            values_of(rows)
    data.loc[0, "w"] = 1 - data.loc[0, "w"]  # rows treated on their own may each have a probability
    assert values_of(data)[0] > 0


@pytest.mark.filterwarnings("error")
def test_a_draw_that_leaves_an_arm_empty_counts_as_zero():
    """Seven rows, all of them treated in a fifth of the draws."""
    w, y, e = np.array([1, 1, 0, 1, 1, 0, 1]), np.array([1.0, 0, 2, 5, 0, 1, 0]), np.full(7, 0.8)
    parts, gain = [[1, 1, 0, 0, 1, 1, 0], [0, 1, 1, 1, 0, 0, 1]], np.zeros(7)
    se, _, _, t = draws_module.draw(lambda rows: np.array(parts, float)[:, rows], 2, y, y, gain, w, e, np.arange(7), 200, 1)
    slow_se, slow_t = slow_draws(parts, y, y, gain, w, e, np.arange(7), 200, 1)
    assert sum(x == [0, 0] for x in slow_t) > 20
    np.testing.assert_allclose(se, slow_se)
    np.testing.assert_allclose(t, slow_t, rtol=1e-9, atol=1e-12)


def test_a_constant_added_to_the_outcome_leaves_the_value_of_everybody_as_it_is():
    """With a propensity too: each arm's outcomes are averaged by weights with sum 1."""
    r = np.random.default_rng(1)
    e = np.where(r.random(2000) < 0.5, 0.5, 0.9)
    data = pd.DataFrame({"w": (r.random(2000) < e).astype(int), "y": r.normal(size=2000), "a": r.normal(size=2000), "b": 0, "e": e})
    value = lambda frame: compare(frame, "w", "y", {"a": "a", "b": "b"}, replicates=2, propensity="e", top=[0.5])["top"]["everybody"]
    assert value(data.assign(y=data["y"] + 100)) == pytest.approx(value(data), abs=1e-12)


def test_the_rows_of_a_group_count_as_one():
    """Every row twice, each pair a group, says what every row once does."""
    data = small_control(18, 3000)
    call = lambda frame, **options: compare(frame, "w", "y", {"a": "a", "constant": "constant"}, replicates=50, propensity="e",
                                            primary="V3", top=[0.5], **options)
    once, twice = call(data), call(pd.concat([data, data]).assign(g=[*range(3000)] * 2), group="g")
    for table in (lambda out: out["families"]["V3"], lambda out: out["top"]["against"]):
        assert table(twice)["c"] == pytest.approx(table(once)["c"], rel=1e-6)
    assert [p["se"] for p in twice["top"]["pairs"]] == pytest.approx([p["se"] for p in once["top"]["pairs"]], rel=1e-9)


def test_leaving_out_rows_without_an_outcome_is_few_and_not_identical():
    """No outcome lies below a's cuts at 0.6 and 0.9, so the difference from everybody is 0 in every draw; the two treat different
    rows all the same."""
    top = compare(no_outcome_below_the_cut(), "w", "y", {"a": "a", "b": "b"}, replicates=50, top=[0.6, 0.9, 1])["top"]
    a = [p for p in top["against"]["pairs"] if (p["a"], p["b"]) == ("a", "everybody")]
    assert [(p["difference"], p["se"]) for p in a] == [(0, 0)] * 3
    assert [(p["identical"], p["few"]) for p in a] == [(False, True), (False, True), (True, False)]
    assert top["against"]["note"] == ("few: no outcome decides these differences, or their SE is 0: a - everybody at 0.6, "
                                      "a - everybody at 0.9")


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


def test_a_cost_written_into_the_outcome_gives_the_verdicts_of_cost():
    """Treated rows without a purchase then have a negative outcome, the most common one of their arm."""
    r = np.random.default_rng(2)
    a, w = r.normal(size=4000), r.integers(0, 2, 4000)
    y = (r.random(4000) < 0.02 * np.exp(a - 0.5) * (1 + 3 * w)).astype(int)
    data = pd.DataFrame({"w": w, "y": y, "net": y - 0.003 * w, "a": a, "b": r.normal(size=4000), "e": 0.5})
    call = lambda outcome, cost: compare(data, "w", outcome, {"a": "a", "b": "b"}, replicates=100, primary="V3", top=[0.3, 0.99],
                                         cost=cost)["top"]
    given, written = call("y", 0.003), call("net", 0)
    keys = ("a", "b", "share", "few", "separated")
    for before, after in ((given, written), (given["against"], written["against"])):
        assert [[p[k] for k in keys] for p in before["pairs"]] == [[p[k] for k in keys] for p in after["pairs"]]
    assert any(p["few"] for p in given["against"]["pairs"]) and any(p["separated"] for p in given["against"]["pairs"])


def test_a_cost_above_every_effect_puts_every_share_below_nobody_and_above_everybody(data):
    for p in run(data, top=[0.2, 0.6], cost=0.99)["top"]["against"]["pairs"]:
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
                                f"0 and 1 (the first is {first['value']!r} in row {first['row']}): {REASONS[version]}")


def test_a_named_version_of_a_real_valued_outcome_gives_its_values_and_family(data):
    every, named = run(margins(data)), run(margins(data), primary="V6")
    assert named == every | {
        "answer": named["answer"], "values": {"V6": every["values"]["V6"]}, "families": {"V6": every["families"]["V6"]},
        "software": {k: every["software"][k] for k in ("uplift-compare", "numpy", "pandas")}, "left out": REASONS}


def bad(data, column, value, row=5):
    data = data.copy()
    data[column] = data[column].astype(object)
    data.loc[row, column] = value
    return data


@pytest.mark.parametrize("change, message", [
    (lambda d: (bad(d, "w", 2), {}), "treatment column 'w' has 3 different values: "),
    (lambda d: (bad(d, "w", "yes"), {}), "treatment column 'w' has 3 different values: "),
    (lambda d: (d.assign(w=1), {}), "treatment column 'w' has only the value 1; both arms are needed"),
    (lambda d: (bad(d, "y", np.nan), {}), "outcome column 'y' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5; every row needs a number"),
    (lambda d: (d.assign(y=0), {}), "outcome column 'y' has only the value 0; both outcomes are needed"),
    (lambda d: (bad(d.assign(y=d["y"].where(d.index < 1400)), "y", "$0.00", 7), {}),
     "outcome column 'y' has 100 cells that are empty or marked as missing, such as #N/A, the first in row 1400 and 1 value that is not a number, the first '$0.00' in row 7; every"),
    (lambda d: (d.assign(y=(d.index < 1).astype(int)), {}), "a half-sample of 750 of the 1500 groups lacks treated rows"),
    (lambda d: (bad(margins(d), "y", np.nan), {}), "outcome column 'y' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5; every row needs a number"),
    (lambda d: (bad(margins(d), "y", np.inf), {}), "outcome column 'y' has 1 value that is not a number, the first inf in row 5"),
    (lambda d: (bad(margins(d), "y", "x"), {}), "outcome column 'y' has 1 value that is not a number, the first 'x' in row 5"),
    (lambda d: (d.assign(y=2.5), {}), "outcome column 'y' has only the value 2.5; two values are needed"),
    (lambda d: (margins(d).assign(g=d["w"], e=0.5), {"group": "g", "propensity": "e"}),
     "a half-sample of 1 of the 2 groups lacks treated rows or control rows, so"),
    (lambda d: (d.assign(g=d["w"], e=0.5), {"group": "g", "propensity": "e"}), "a half-sample of 1 of the 2 groups lacks treated rows"),
    (lambda d: (bad(d, "b1", np.inf), {}), "score of model B: column 'b1' has 1 value that is not a number, the first inf in row 5"),
    (lambda d: (bad(d, "a0", None), {}), "score of model A: column 'a0' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5"),
    (lambda d: (bad(d, "mu1", np.nan), {}), "mu1 column 'mu1' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5"),
    (lambda d: (d, {"mu1": None}), "give both mu0 and mu1, or neither"),
    (lambda d: (bad(d.assign(p=0.5), "p", 1.0), {"propensity": "p"}),
     "propensity column 'p' has 1 value that is not a number above 0 and below 1, the first 1.0 in row 5"),
    (lambda d: (bad(d.assign(p=0.5), "p", "half"), {"propensity": "p"}), "propensity column 'p' has 1 value that is not a number above 0 and below 1, the first 'half' in row 5"),
    (lambda d: (d, {"propensity": "zz"}), "propensity column 'zz' is not in the data, which has w, y, mu0, mu1, a0, b0, c0, a1, "),
    (lambda d: (bad(d.assign(g=np.arange(len(d)) // 3), "g", None), {"group": "g"}), "group column 'g' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5; every row needs a group label"),
    (lambda d: (d.assign(g=1), {"group": "g"}), "at least two resampling groups are needed; got 1"),
    (lambda d: (d, {"models": {"A": MODELS["A"]}}), ("compare needs at least two models; got 1; to test a model "
     "against ranking at random, give a column of one constant value, such as 0 in every row, as the second model")),
    (lambda d: (d, {"models": {"A": MODELS["A"], "B": ["b0"]}}), "at least one: A has 3, B has 1. If B has no training seeds, as a rule has none, give its column 3 times: --model B=b0,b0,b0"),
    (lambda d: (d, {"models": {"A": MODELS["A"], "B": []}}), "every model needs the same number of score columns, at least one: A has 3, B has 0"),
    (lambda d: (d, {"models": {"A": "a0", "B": "zz"}}), "score of model B: column 'zz' is not in the data"),
    (lambda d: (d, {"replicates": 1}), "replicates must be a whole number of at least 2; got 1"),
    (lambda d: (d, {"seed": -1}), "seed must be a whole number of at least 0; got -1"),
    (lambda d: (d, {"processes": 0}), "processes must be a whole number of at least 1; got 0"),
    (lambda d: (d, {"sizes": [1000, 0.5]}), "a planned test size must be a whole number of at least 1; got 0.5"),
    (lambda d: (d, {"top": [0.1, 0]}), "a top share must be above 0 and at most 1; got 0"),
    (lambda d: (d, {"top": [1.5]}), "a top share must be above 0 and at most 1; got 1.5"),
    (lambda d: (d, {"top": [30]}), "a top share must be above 0 and at most 1; got 30; for 30% give 0.3"),
    (lambda d: (d, {"top": [0.1], "cost": -0.01}), "cost must be a finite number of at least 0; got -0.01"),
    (lambda d: (d, {"top": [0.1], "cost": 1}), ("cost 1 can never pay, as treating a person brings at most 1 'y', which is 0 or 1; give the cost (--cost) in "
                                                "units of 'y': what treating a person costs, divided by what a 1 in 'y' is worth")),
    (lambda d: (d, {"cost": 0.5}), "cost 0.5 needs at least one top share to apply to"),
    (lambda d: (d.assign(p=0.5, s=1), {"propensity": "p", "strata": "s"}), "give the propensity or the strata, not both"),
    (lambda d: (d, {"strata": "y"}), "strata column 'y' is the outcome; name a column that was set before anybody was treated, such as the week or the country"),
    (lambda d: (d, {"strata": "w"}), "strata column 'w' is the treatment; name a column"),
    (lambda d: (d, {"strata": "a0"}), "strata column 'a0' is a score of model A; name a column"),
    (lambda d: (bad(d.assign(s="a"), "s", None), {"strata": "s"}), "strata column 's' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5"),
    (lambda d: (d.assign(s=np.where(d["w"].cumsum() < 9, "early", "late")).query("w == 1 or s == 'late'"), {"strata": "s"}),
     "1 of the 2 values of strata column 's' have rows of one group only, such as 'early' with treated rows only"),
    (lambda d: (d, {"top": [0.1], "models": {"A": MODELS["A"], "nobody": MODELS["B"]}}), "with top shares 'nobody' is a row of their table"),
    (lambda d: (d.assign(w=d["w"].map({0: "none", 1: "mail"})), {}), "treatment column 'w' has the values 'none' (751 rows), 'mail' (749 rows); write 0"),
    (lambda d: (d.assign(w=np.where(d.index < 500, "a", np.where(d["w"] == 1, "b", "c"))), {}),
     "treatment column 'w' has 3 different values: 'b' ("),
])
def test_bad_input_names_the_column_and_value(data, change, message):
    frame, kwargs = change(data)
    models = kwargs.pop("models", MODELS)
    with pytest.raises(ValueError, match=re.escape(message)):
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
