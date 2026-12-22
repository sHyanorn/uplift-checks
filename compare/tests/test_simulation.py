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
