"""Known answers of the statistics (Section 10) and the labels of Section 7."""

import numpy as np
import pandas as pd
import pytest
from conftest import rows

pytest.importorskip("uplift_compare")
from sklift.metrics import qini_auc_score  # noqa: E402
from uplift_compare import compare  # noqa: E402

from uplift_efin import common, labels  # noqa: E402

C = 2.6


def test_v2_star_known_answers_and_scikit_uplift():
    x, w, y = rows(4000, 14)
    rng = np.random.default_rng(15)
    columns = {"constant": np.zeros(len(w)), "perfect": (y * w - y * (1 - w)).astype(float),
               "random": rng.normal(size=len(w)), "feature": x[:, 1].astype(float), "ties": np.round(x[:, 1], 1).astype(float)}
    # The perfect score is built from the treatment, so the treated share varies with it; a propensity equal to the
    # treated share in every row lets compare() run, with the values it gives without one.
    frame = pd.DataFrame({"treatment": w, "visit": y, "share": w.mean(), **columns})
    out = compare(frame, "treatment", "visit", {name: name for name in columns}, replicates=20, propensity="share")
    values = out["values"]["V2*"]
    assert abs(values["constant"]) <= 1e-12 and abs(values["perfect"] - 1) <= 1e-12
    for name, score in columns.items():
        assert abs(values[name] - qini_auc_score(y, score, w)) <= 1e-12, name
        assert common.metric(y, score, w) == qini_auc_score(y, score, w)


def synthetic_scores(n=3000, seed=16):
    x, w, y = rows(n, seed)
    x[n // 2 :] = x[: n - n // 2]  # half the rows repeat a feature vector: groups of two
    rng = np.random.default_rng(seed)
    effect = 0.6 * x[:, 1]
    scores = {labels.column(m, s): effect * (1 + 0.2 * k) + rng.normal(scale=0.5 + 0.3 * k, size=n)
              for k, m in enumerate(labels.MODELS) for s in labels.SEEDS}
    groups = pd.factorize(pd.Series(map(bytes, x.view(np.uint32))))[0]
    return scores, w, y, groups


def test_the_decomposition_holds_in_every_replicate_and_at_every_seed(monkeypatch):
    monkeypatch.setattr(labels, "REPLICATES", 200)
    scores, w, y, groups = synthetic_scores()
    selection = {m: 0.05 for m in labels.MODELS}
    out = labels.outputs(scores, w, y, groups, selection, fits=[])  # check_replicates runs inside
    delta, p2 = out["P1"]["difference"], out["P2"]
    total = [sum(p2[k]["seed values"][s] for k in p2) for s in labels.SEEDS]
    assert np.allclose(total, delta["seed values"], rtol=0, atol=1e-12)
    assert abs(sum(p2[k]["difference"] for k in p2) - delta["difference"]) <= 1e-12
    assert out["compare"]["groups"] == 1500 and out["P1"]["result"] == out["P1"]["published"][labels.DECIDES]["label"]
    minus = out["section 9"]["validation minus V2*"]["A"]
    assert minus["difference"] == 0.05 - out["compare"]["values"]["V2*"]["A"] and minus["se"] > 0

    family = out["compare"]["families"]["V2*"]
    replicates = labels.model_replicates(scores, w, y, groups, 1)
    labels.check_replicates(replicates, family)
    with pytest.raises(ValueError):
        labels.check_replicates(replicates * [1, 1, 1, 1.01], family)


def difference(d, se, seeds, c=C):
    return {"difference": d, "se": se, "low": d - c * se, "high": d + c * se, "seed values": seeds,
            "seed rule": bool(np.all(np.sign(seeds) == np.sign(seeds[0])))}


def test_labels_of_a_difference():
    assert labels.label(difference(0.01, 0.002, [0.01] * 5)) == "gain shown"
    assert labels.label(difference(-0.01, 0.002, [-0.01] * 5)) == "loss shown"
    assert labels.label(difference(0.01, 0.002, [0.01] * 4 + [-0.001])) == "undecided"
    assert labels.label(difference(0.003, 0.002, [0.003] * 5)) == "undecided"


def test_p1_cases():
    """Against 0.0202 at 2,544,010 published rows, with 1,700,000 groups here and c* = 2.6."""
    g, n_l, groups = 0.0202, labels.PUBLISHED["Liu et al. 2023"]["n_L"], 1_700_000
    small = difference(0.003, 0.0033, [0.003, 0.002, 0.004, 0.001, 0.005])
    result = labels.published(small, g, n_l, groups, C)
    assert result["z"] == pytest.approx((g - 0.003) / np.sqrt(0.0033**2 + 0.0033**2 * groups / n_l))
    assert result["z"] > C and result["label"] == "published gain contradicted"
    one_seed_above = difference(0.003, 0.0033, [0.003, 0.002, 0.004, 0.001, 0.03])
    assert labels.published(one_seed_above, g, n_l, groups, C)["label"] == "published gain not tested at this size"
    near = difference(0.02, 0.003, [0.02, 0.019, 0.021, 0.018, 0.022])
    assert labels.published(near, g, n_l, groups, C)["label"] == "published gain reproduced"
    above = difference(0.05, 0.003, [0.05] * 5)
    result = labels.published(above, g, n_l, groups, C)
    assert result["z"] < -C and result["label"] == "published gain not tested at this size"
    unshown = difference(0.02, 0.009, [0.02] * 5)
    assert labels.published(unshown, g, n_l, groups, C)["label"] == "published gain not tested at this size"


def test_published_figures_and_mirrored_pairs():
    assert {k: v["n_L"] for k, v in labels.PUBLISHED.items()} == {"Liu et al. 2023": 2_544_010, "Liu et al. 2024": 1_272_005}
    assert labels.DECIDES == "Liu et al. 2023" and labels.P2 == (("A", "C"), ("D", "B"), ("C", "D"))
    family = {"pairs": [{"a": "B", "b": "D", "difference": 0.01, "se": 0.002, "low": 0.004, "high": 0.016,
                         "seed values": [0.01, 0.02], "seed rule": True}]}
    mirrored = labels.oriented(family, "D", "B")
    assert mirrored == {"difference": -0.01, "se": 0.002, "low": -0.016, "high": -0.004, "seed values": [-0.01, -0.02],
                        "seed rule": True}
    assert labels.label(mirrored) == "loss shown"
