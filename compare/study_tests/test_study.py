"""The copy against the study: compare() gives exactly what uplift_ranking.results.unit_outputs gives.

Runs in the study's locked environment with this package installed without its dependencies, from
ranking/: `uv pip install --no-deps -e ../compare`, then `uv run --no-sync pytest -q ../compare/study_tests`.
Both sides run the same operations under the same numpy, so the test asks for equality, not a tolerance.
"""

import numpy as np
import pandas as pd
import pytest
from uplift_ranking import propositions as P
from uplift_ranking import resample, results
from uplift_ranking.roles import groups
from uplift_ranking.synthetic import rct, tied

from uplift_compare import compare
from uplift_compare.metrics import LIBRARY, OWN

N = 3000


def heavy_ties():
    t = rct(N, 21)
    rng = np.random.default_rng(21)
    scores = {m: [tied(t.tau, rng, 3 + i % 4, noise=0.05) for _ in range(5)] for i, m in enumerate(P.MODELS)}
    return t.x, t.w, t.y, t.mu0, t.mu1, scores, 1


def no_ties_a_fifth_treated():
    t = rct(N, 22, treated=0.2)
    rng = np.random.default_rng(22)
    scores = {m: [t.tau + (0.02 + 0.01 * i) * rng.normal(size=N) for _ in range(5)] for i, m in enumerate(P.MODELS)}
    return t.x, t.w, t.y, t.mu0, t.mu1, scores, 3


def duplicated_rows():
    """About a fifth of the rows repeat an earlier row's features, and with them its predictions."""
    t = rct(N, 23, treated=0.35)
    rng = np.random.default_rng(23)
    source = rng.integers(0, N, N)
    repeat = rng.random(N) < 0.2
    source[~repeat] = np.arange(N)[~repeat]
    source = np.minimum(source, np.arange(N))
    scores = {m: [(tied(t.tau, rng, 8, noise=0.05) if i % 3 == 0 else t.tau + 0.05 * rng.normal(size=N))[source]
                  for _ in range(5)] for i, m in enumerate(P.MODELS)}
    return t.x[source], t.w, t.y, t.mu0[source], t.mu1[source], scores, 4


@pytest.mark.parametrize("case", [heavy_ties, no_ties_a_fifth_treated, duplicated_rows])
def test_compare_equals_the_study(case):
    x, w, y, mu0, mu1, scores, unit = case()
    mu0, mu1 = mu0.astype(float), mu1.astype(float)  # outcome models predict float64
    group = groups(x)
    study = results.unit_outputs(unit, scores, w, y, mu0, mu1, group, "S", replicates=30, processes=1)
    # Labels whose sorted order is not their first-row order: compare() must renumber them as the study does.
    frame = pd.DataFrame({"w": w, "y": y, "mu0": mu0, "mu1": mu1, "g": group.max() - group}
                         | {f"{m} {s}": scores[m][s] for m in P.MODELS for s in range(5)})
    columns = {m: [f"{m} {s}" for s in range(5)] for m in P.MODELS}
    out = compare(frame, "w", "y", columns, "mu0", "mu1", "g", replicates=30, seed=unit)

    assert out["groups"] == study["groups"]
    assert set(out["values"]) == set(OWN + LIBRARY)
    assert out["values"] == study["values"]
    for v in OWN:
        expected, pairs = study["H1 families"][v], out["families"][v]["pairs"]
        assert [(p["a"], p["b"]) for p in pairs] == P.PAIRS
        assert out["families"][v]["c"] == expected["c"]
        for key in ("se", "low", "high", "separated"):
            assert [p[key] for p in pairs] == expected[key], key
        assert [int(p["identical"]) for p in pairs] == expected["identical"]
        assert [p["seed values"] for p in pairs] == expected["seeds"]
        mdd = np.array([p["MDD"] for p in pairs])
        assert {"median": float(np.median(mdd)), "min": float(mdd.min()), "max": float(mdd.max())} == study["H4"]["MDD"][v]


@pytest.mark.parametrize("case", [heavy_ties, no_ties_a_fifth_treated, duplicated_rows])
def test_top_shares_equal_the_studys_budget_values(case):
    """H5 (Section 8): each model's value of treating its top k n rows under AIPW scores, and under IPW scores without
    outcome predictions, less cost k; the contrasts with R* and their marginal intervals from the same replicates."""
    x, w, y, mu0, mu1, scores, unit = case()
    mu0, mu1 = mu0.astype(float), mu1.astype(float)
    group = groups(x)
    study = results.unit_outputs(unit, scores, w, y, mu0, mu1, group, "S", replicates=30, processes=1)
    perm = np.random.default_rng([20261115, 4, unit]).permutation(len(w))
    point = resample.point_values([resample.Ranked(scores[m][0], w, y, mu0, mu1, perm) for m in P.MODELS])
    frame = pd.DataFrame({"w": w, "y": y, "mu0": mu0, "mu1": mu1, "g": group.max() - group}
                         | {f"{m} {s}": scores[m][s] for m in P.MODELS for s in range(5)})
    columns = {m: [f"{m} {s}" for s in range(5)] for m in P.MODELS}
    for scores_kind, mu in (("AIPW", {"mu0": "mu0", "mu1": "mu1"}), ("IPW", {})):
        for cost in (0.0, 0.03):
            top = compare(frame, "w", "y", columns, group="g", replicates=30, seed=unit, top=resample.BUDGETS, cost=cost,
                          **mu)["top"]
            assert top["shares"] == list(resample.BUDGETS)
            for a, m in enumerate(P.MODELS):
                expected = [point[a, results.column(f"{scores_kind} {k}")] - cost * k for k in resample.BUDGETS]
                assert top["values"][m] == pytest.approx(expected, rel=1e-12, abs=0)  # summed in another order
            against = {(p["b"], p["share"]): p for p in top["pairs"] if p["a"] == "S"}  # S - D; the study gives D - S
            for item in study["H5"]:
                p, expected = against[(item["model"], item["k"])], item[scores_kind]
                assert -p["difference"] == pytest.approx(expected["value"], rel=1e-12, abs=0)
                assert P.marginal_interval(-p["difference"], p["se"]) == pytest.approx((expected["low"], expected["high"]),
                                                                                    rel=1e-12, abs=0)
