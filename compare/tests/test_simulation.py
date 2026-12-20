"""The coverage scripts of D020 and D023 pass the true expected margins as the outcome predictions."""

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


@pytest.mark.parametrize("name, trial, key", [("margin", 0, (40_000,)), ("heavy", 100_000, (100_000, 1.0))])
def test_the_outcome_predictions_are_the_expected_margins(name, trial, key, monkeypatch):
    module = script(name)
    monkeypatch.setattr(module, "REPLICATES", 2)
    calls = []
    monkeypatch.setattr(module, "compare", lambda *args, **kwargs: calls.append((args, kwargs)) or compare(*args, **kwargs))
    record = module.trial(trial)
    (data, treatment, outcome, models, mu0, mu1), kwargs = calls[0]
    _, _, expected0, expected1, _ = module.margin(module.ROWS, *key)
    np.testing.assert_array_equal(data[mu0], expected0)
    np.testing.assert_array_equal(data[mu1], expected1)
    scores = compare(data, treatment, outcome, models, models["m0"], models["m1"], **kwargs)
    assert not np.allclose(record["V6"]["difference"], [p["difference"] for p in scores["families"]["V6"]["pairs"]])
