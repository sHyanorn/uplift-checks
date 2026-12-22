"""The coverage script of D025 sets compare()'s differences beside their own true values. That of D020 passes the true expected margins as the outcome predictions. That of D023, heavy.py, runs
with the package at 38a6a34, as D023's result removed the Gaussian value it calls, and D025's arms.py with that at 0db0e0a, as
D028 removed the count of outcomes."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from uplift_compare import compare


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "simulation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_outcome_predictions_are_the_expected_margins(monkeypatch):
    module = script("margin")
    monkeypatch.setattr(module, "REPLICATES", 2)
    calls = []
    monkeypatch.setattr(module, "compare", lambda *args, **kwargs: calls.append((args, kwargs)) or compare(*args, **kwargs))
    record = module.trial(0)
    (data, treatment, outcome, models, mu0, mu1), kwargs = calls[0]
    _, _, expected0, expected1, _ = module.margin(module.ROWS, 40_000)
    np.testing.assert_array_equal(data[mu0], expected0)
    np.testing.assert_array_equal(data[mu1], expected1)
    scores = compare(data, treatment, outcome, models, models["m0"], models["m1"], **kwargs)
    assert not np.allclose(record["V6"]["difference"], [p["difference"] for p in scores["families"]["V6"]["pairs"]])


def test_the_true_differences_are_in_the_order_of_the_differences(monkeypatch):
    """against() and between(), which turn true values into true differences, give compare()'s differences from its values."""
    module = script("treat")
    monkeypatch.setattr(module, "REPLICATES", 2)
    monkeypatch.setattr(module, "ROWS", 2000)
    outputs = []
    monkeypatch.setattr(module, "compare", lambda *args, **kwargs: outputs.append(compare(*args, **kwargs)) or outputs[0])
    record, top = module.trial(("revenue, effect", 7)), outputs[0]["top"]
    values = np.array([[*top["values"][m], top["everybody"]] for m in module.MODELS])
    np.testing.assert_allclose(module.against(values), record["against"]["difference"], rtol=1e-6)
    np.testing.assert_allclose(module.between(values), record["pairs"]["difference"], rtol=1e-6)


@pytest.mark.parametrize("name", ["visit, effect", "revenue, effect", "revenue, no effect"])
def test_the_differences_of_a_trial_lie_near_their_true_values(name, monkeypatch):
    """On 100,000 rows, each within 5 standard errors of the true difference on the same rows."""
    module = script("treat")
    monkeypatch.setattr(module, "REPLICATES", 20)
    monkeypatch.setattr(module, "ROWS", 100_000)
    record, true = module.trial((name, 7)), module.true_values(name, 7, 100_000)
    assert record["zeros"] == pytest.approx({"visit, effect": 0.856, "revenue, effect": 0.971}.get(name, 0.976), abs=0.004)
    for family, contrast in (("against", module.against), ("pairs", module.between)):
        assert np.all(np.abs(record[family]["difference"] - contrast(true)) < 5 * np.array(record[family]["se"]))


def test_the_threshold_is_the_level_from_which_on_every_coverage_is_enough():
    module = script("few")
    enough = dict.fromkeys(module.ROWS, 0.95)
    assert module.threshold({"purchase": enough | {1: 0.7, 3: 0.92}, "amount": enough | {1: 0.7}}) == (5, True)
    assert module.threshold({"purchase": enough | {5: 0.929}, "amount": enough}) == (10, True)  # 1 and 3 do not count alone
    assert module.threshold({"purchase": enough, "amount": enough | {20: 0.92}}) == (20, False)


@pytest.mark.parametrize("outcome", ["purchase", "amount"])
def test_the_differences_with_few_outcomes_lie_near_their_true_values(outcome, monkeypatch):
    module = script("few")
    monkeypatch.setattr(module, "REPLICATES", 20)
    monkeypatch.setitem(module.ROWS, 20, 200_000)
    record, true = module.trial((outcome, 20, 7)), module.true_differences(outcome)
    assert np.all(np.abs(record["difference"] - true) < 5 * np.array(record["se"])) and 60 < record["below"] < 120


def test_a_verdict_with_enough_outcomes_counts_as_wrong_on_the_wrong_side_only():
    module = script("arms")
    cell = ("purchase", True, 0.9, "shares", 10)  # true signs of the first three differences: 1, 1, -1
    trials = [{"verdict": [1, 0, 1] + 7 * [0], "outcomes": [30, 9, 12] + 7 * [40]},
              {"verdict": [-1, 0, -1] + 7 * [0], "outcomes": [9, 9, 30] + 7 * [40]}, {"stopped": True}, {"stopped": True}]
    kinds = module.rates(cell, trials)
    assert kinds["nobody"]["wrong"] == {0: 0.25, 5: 0.25, 10: 0, 15: 0, 20: 0, 30: 0}
    assert kinds["everybody"]["wrong"] == {0: 0.25, 5: 0.25, 10: 0.25, 15: 0, 20: 0, 30: 0}
    assert kinds["nobody"]["right"][0] == kinds["everybody"]["right"][30] == 1 / 16  # of four trials with four differences
    without = module.rates(("purchase", False, 0.9, "shares", 10), trials)
    assert without["nobody"]["wrong"][0] == 0.5 and without["nobody"]["right"][0] == 0


def test_the_threshold_holds_in_every_purchase_cell_for_every_judged_kind():
    module = script("arms")
    cell = lambda outcome, kind, *wrong: {"outcome": outcome, "bound": 0.07,
                                          "kinds": {kind: {"wrong": dict(zip(module.CANDIDATES, wrong))}}}
    low = cell("purchase", "nobody", 0.2, 0.06, 0.05, 0.04, 0.03)
    assert module.threshold([low, cell("amount", "V3", *[0.5] * 5), cell("purchase", "V11", *[0.5] * 5)]) == (10, True)
    assert module.threshold([low, cell("purchase", "V3", 0.3, 0.2, 0.09, 0.07, 0.01)]) == (20, True)
    assert module.threshold([low, cell("purchase", "V3", 0.3, 0.06, 0.08, 0.05, 0.05)]) == (20, True)  # 10 does not count alone
    assert module.threshold([low, cell("purchase", "models", *[0.08] * 5)]) == (30, False)


def cell(module, *start):
    return next(i for i, cell in enumerate(module.CELLS) if cell[:len(start)] == start)


@pytest.mark.parametrize("start", [("purchase", True, 0.5, "shares"), ("capped", True, 0.8, "shares"), ("purchase", True, "unequal", "wide"),
                                   ("amount", True, 0.5, "cut")])
def test_the_signs_of_the_true_differences(start, monkeypatch):
    """On 200,000 rows no interval that excludes 0 lies on the wrong side of it, and most exclude it."""
    module = script("misses")
    i = cell(module, *start)
    monkeypatch.setattr(module, "REPLICATES", 30)
    monkeypatch.setattr(module, "CELLS", {i: (*start, 200_000)})
    given = module.trial((i, 9_000))["given"]  # a trial that the run does not have
    models, shares = module.TABLES[start[3]]
    assert not any(wrong for *_, wrong, _, _ in given) and len(given) > 0.6 * 2 * len(models) * len(shares)


@pytest.mark.parametrize("start", [("profit", False, 0.9), ("amount", "halved", 0.5), ("purchase", False, "by person"), ("orders", False, 0.9)])
def test_a_world_without_an_effect_has_equal_means_and_the_share_treated_that_it_names(start):
    module = script("misses")
    d = module.data((*start, "shares", 1_000_000), 5)
    treated, control = d["y"][d["w"] == 1], d["y"][d["w"] == 0]
    # the persons are independent, not their rows, whose variance is at most four times as large
    assert abs(treated.mean() - control.mean()) < 4 * 2 * np.sqrt(treated.var() / len(treated) + control.var() / len(control))
    assert d["w"].mean() == pytest.approx(0.5 if start[2] == 0.5 else 0.9, abs=0.005) and d.groupby("person")["w"].nunique().max() == 1


def test_the_count_is_that_of_the_records_of_d025():
    """D025's `outcomes` of a trial with shares and of one with the main table."""
    old, new = script("arms"), script("misses")
    with (Path(old.__file__).parent / "arms.jsonl").open() as f:
        records = {(r["cell"], r["trial"]): r for r in map(json.loads, f) if r["trial"] == 3}
    for i in (old.CELLS.index(("amount", True, 0.9, "shares", 20)), old.CELLS.index(("purchase", False, 0.8, "file", 30))):
        n = old.rows(*old.CELLS[i][2:])
        d = old.data(old.CELLS[i], 1_000_000 + 10_000 * i + 3, n)
        sides = [*old.AGAINST, *(("x", "random", s) for s in old.SHARES)] if old.CELLS[i][3] == "shares" else [("x", "random", None)] * 8
        assert [new.fewer(d, *side) for side in sides] == records[i, 3]["outcomes"]


def test_a_trial_with_several_wrong_verdicts_in_a_table_counts_once():
    module = script("misses")
    trials = [{"trial": 0, "given": [["against", "x", "nobody", 0.2, 1, True, 1.5, 30], ["against", "x", "everybody", 0.2, 1, True, 2.5, 30]]},
              {"trial": 1, "given": [["against", "x", "nobody", 0.2, 1, True, 1.9, 10], ["models", "x", "random", 0.2, 1, False, None, 0]]},
              {"trial": 2, "stopped": True}, {"trial": 3, "given": []}]
    rates = module.rates(trials)
    wrong = {kind: [by[rule]["wrong"] for rule in module.RULES] for kind, by in rates.items()}
    assert wrong == {"against": [0.5, 0.25, 0.5], "nobody": [0.5, 0.25, 0.5], "everybody": [0.25, 0.25, 0], "models": [0, 0, 0]}
    assert [rates["models"][rule]["right"] for rule in module.RULES] == [0.25, 0, 0]


def test_the_cells_are_distinct_and_the_judged_ones_have_no_verdict_to_give_but_in_the_cut():
    module = script("misses")
    assert len(set(module.CELLS)) == len(module.CELLS) == len(module.TRIALS)
    assert {cell[3] for cell in module.JUDGED if cell[1]} == {"cut"} and set(module.TRIALS[:len(module.JUDGED)]) == {1500}
