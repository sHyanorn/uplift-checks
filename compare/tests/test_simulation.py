"""The coverage script of D025 sets compare()'s differences beside their own true values. That of D020 passes the true expected margins as the outcome predictions. That of D023, heavy.py, runs
with the package at 38a6a34, as D023's result removed the Gaussian value it calls."""

import importlib.util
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


@pytest.mark.parametrize("outcome", ["purchase", "amount"])
def test_the_signs_of_the_true_differences(outcome, monkeypatch):
    """On 400,000 rows, half of them treated, every interval that excludes 0 lies on the side of SIGNS, and most do."""
    module = script("arms")
    monkeypatch.setattr(module, "REPLICATES", 30)
    monkeypatch.setattr(module, "rows", lambda *args: 400_000)
    cell = module.CELLS.index((outcome, True, 0.5, "shares", 30))
    verdict = np.array(module.trial((cell, 9_001))["verdict"])
    assert set(verdict * module.SIGNS) <= {0, 1} and np.count_nonzero(verdict) >= 7
