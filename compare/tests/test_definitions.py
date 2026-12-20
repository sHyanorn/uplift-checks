"""The copied statistics against their definitions, written row by row from Section 5 of the registration (O(n^2)).

The definitions are those of ranking/tests/test_metrics.py at 2c8dcb0, with each row's weight from a given
propensity (1 without one) in every count and sum; here they check the replicate code of resample.Ranked
directly, on all rows and on half-samples.
"""

import multiprocessing
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uplift_compare import compare, resample
from uplift_compare.example import rct

TOP = (0.1, 0.35, 1.0)  # shares of the rows whose values follow the statistics


def tied(values, rng, levels, noise=0.0):
    """A score from values plus noise, rounded to about `levels` distinct values (heavy ties)."""
    s = values + noise * rng.normal(size=len(values))
    edges = np.quantile(s, np.linspace(0, 1, levels + 1)[1:-1])
    return np.searchsorted(edges, s).astype(np.float64) / levels


def sample(n, seed, levels, treated=0.5, real=False):
    """A trial and a score with about `levels` distinct values (None: no ties). With `real`, the outcome is a margin
    with its predictions: 0 without a purchase, lognormal with one, less 1 on a treated purchase, so some are below 0."""
    _, w, y, mu0, mu1 = rct(n, seed, treated=treated)
    rng = np.random.default_rng(seed + 1000)
    tau = mu1 - mu0
    score = tau + 0.05 * rng.normal(size=n) if levels is None else tied(tau, rng, levels, noise=0.05)
    if real:  # the lognormal's mean is e
        y, mu0, mu1 = y * (np.random.default_rng([seed, 5]).lognormal(0.5, 1.0, n) - w), np.e * mu0, (np.e - 1) * mu1
    return w, y, mu0, mu1, score


def slow_blocks(score):
    return [[i for i in range(len(score)) if score[i] == v] for v in sorted(set(score.tolist()), reverse=True)]


def slow_counts(rows, w, y, weight):
    n_t = sum(weight[i] for i in rows if w[i] == 1)
    n_c = sum(weight[i] for i in rows if w[i] == 0)
    y_t = sum(weight[i] * y[i] for i in rows if w[i] == 1)
    y_c = sum(weight[i] * y[i] for i in rows if w[i] == 0)
    return n_t, n_c, y_t, y_c


def slow_q(rows, w, y, weight):
    n_t, n_c, y_t, y_c = slow_counts(rows, w, y, weight)
    return y_t - (y_c * n_t / n_c if n_c else 0.0)


def slow_u(rows, w, y, weight):
    n_t, n_c, y_t, y_c = slow_counts(rows, w, y, weight)
    return ((y_t / n_t if n_t else 0.0) - (y_c / n_c if n_c else 0.0)) * len(rows)


def slow_area(blocks, curve, w, y, weight):
    """Curve at block ends, joined linearly; integral of c(phi) - phi c(1) by the trapezoid rule over every row."""
    n = sum(len(b) for b in blocks)
    at = {0: 0.0}
    for b in range(len(blocks)):
        top = [i for block in blocks[: b + 1] for i in block]
        at[len(top)] = curve(top, w, y, weight) / n
    ends = sorted(at)
    c = [np.interp(k, ends, [at[e] for e in ends]) for k in range(n + 1)]
    return sum((c[k - 1] + c[k]) / 2 for k in range(1, n + 1)) / n - c[n] / 2


def slow_perfect(w, y, weight):
    """V3 of the perfect ranking (treated rows with outcome 1, rows with outcome 0, control rows with outcome 1),
    its blocks as wide as their weight (their rows, with weights 1)."""
    blocks = slow_blocks((y * w - y * (1 - w)).astype(float))
    total = sum(weight)
    phi, c = [0.0], [0.0]
    for b in range(len(blocks)):
        top = [i for block in blocks[: b + 1] for i in block]
        phi.append(sum(weight[i] for i in top) / total)
        c.append(slow_q(top, w, y, weight) / total)
    return sum((c[j - 1] + c[j]) / 2 * (phi[j] - phi[j - 1]) for j in range(1, len(c))) - c[-1] / 2


def slow_separate(score, w, y, weight):
    """V10: the top p of an arm hold p of its weight (of its rows, with weights 1)."""
    v = np.zeros(100)
    for arm, sign in ((1, 1), (0, -1)):
        rows = [i for i in range(len(w)) if w[i] == arm]
        blocks = [[rows[j] for j in b] for b in slow_blocks(score[rows])]
        total = sum(weight[i] for i in rows)
        for p in range(1, 101):
            cut, taken, responders = p * total / 100, 0, 0.0
            for b in blocks:
                size = sum(weight[i] for i in b)
                part = min(size, cut - taken)
                if part <= 0:
                    break
                responders += part / size * sum(weight[i] * y[i] for i in b)
                taken += part
            v[p - 1] += sign * responders / total
    return sum(v[p - 1] - p / 100 * v[99] for p in range(1, 101)) / 100


def slow_toc(score, gamma):
    n = len(score)
    value = np.empty(n)
    for b in slow_blocks(score):
        value[b] = np.mean(gamma[b])
    ranked = [value[i] for b in slow_blocks(score) for i in b]
    return [sum(ranked[:k]) / k - np.mean(gamma) for k in range(1, n + 1)]


def slow_top(score, gamma, share):
    """H5: (1/n) times the sum of gamma over the first share x n rows, a tie block at the cut in proportion."""
    cut, taken, total = share * len(score), 0, 0.0
    for b in slow_blocks(score):
        part = min(len(b), cut - taken)
        if part <= 0:
            break
        total += part / len(b) * sum(gamma[i] for i in b)
        taken += part
    return total / len(score)


def slow_values(score, w, y, mu0, mu1, perm, weight=None, shares=()):
    """V2*, V3, V4, V5, V6, V9, V10, V11 and the values of the top `shares` from their definitions; `perm` orders V4's
    ties, `weight` weights rows. V2* and V5 are NaN for an outcome with values other than 0 and 1 (DECISIONS.md D020)."""
    n = len(w)
    binary = set(np.unique(y)) <= {0, 1}
    weight = np.ones(n) if weight is None else weight
    e = np.sum(weight * w) / n
    gamma = mu1 - mu0 + weight * w * (y - mu1) / e - weight * (1 - w) * (y - mu0) / (1 - e)
    blocks = slow_blocks(score)
    v3 = slow_area(blocks, slow_q, w, y, weight)
    perfect = slow_perfect(w, y, weight)
    q1 = slow_q(range(n), w, y, weight) / n
    position = np.argsort(perm)
    v4 = slow_area([[i] for i in sorted(range(n), key=lambda i: (-score[i], position[i]))], slow_q, w, y, weight)
    toc = slow_toc(score, gamma)
    v6 = sum(k / n * toc[k - 1] for k in range(1, n + 1)) / n
    return np.array([v3 / perfect if binary else np.nan, v3, v4, (v3 / q1 if q1 else 0.0) if binary else np.nan, v6,
                     slow_area(blocks, slow_u, w, y, weight), slow_separate(score, w, y, weight), sum(toc) / n,
                     *(slow_top(score, gamma, k) for k in shares)])


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("propensity", [False, True])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("levels", [1, 3, 12, None])
def test_statistics_follow_the_definitions(seed, levels, propensity, real):
    w, y, mu0, mu1, score = sample(240, seed, levels, treated=0.3 + 0.1 * seed, real=real)
    perm = np.random.default_rng([20261115, 4, seed]).permutation(len(w))
    e = np.random.default_rng(seed + 2000).uniform(0.1, 0.9, len(w)) if propensity else None
    # a treated row weighs share / e, a control row (1 - share) / (1 - e)
    weight = None if e is None else np.where(w == 1, w.mean() / e, (1 - w.mean()) / (1 - e))
    ranked = resample.Ranked(score, w, y, mu0, mu1, perm, e, TOP)
    np.testing.assert_allclose(resample.point_values([ranked])[0], slow_values(score, w, y, mu0, mu1, perm, weight, TOP),
                               rtol=1e-10, atol=1e-12)
    group = np.arange(len(w)) // 2  # pairs of rows drawn together
    for r in range(2):
        rows = resample.replicate_rows(group, seed, r)
        kept = np.flatnonzero(rows)
        index = np.full(len(w), -1)
        index[kept] = np.arange(len(kept))
        sub_perm = index[perm][index[perm] >= 0]
        part = None if weight is None else weight[kept]
        expected = slow_values(score[kept], w[kept], y[kept], mu0[kept], mu1[kept], sub_perm, part, TOP)
        np.testing.assert_allclose(ranked.statistics(rows), expected, rtol=1e-10, atol=1e-12)


REAL = ("V3", "V4", "V6", "V9", "V10", "V11")  # the own versions of a real-valued outcome (D020)


def real_valued(n=300, seed=11):
    """Three models' scores, with many ties, a few and none, on one trial with a real-valued outcome."""
    w, y, mu0, mu1, a = sample(n, seed, 12, real=True)
    b, c = sample(n, seed, 3)[4], sample(n, seed, None)[4]
    return pd.DataFrame({"w": w, "y": y, "mu0": mu0, "mu1": mu1, "a": a, "b": b, "c": c})


def test_compare_follows_the_definitions_on_a_real_valued_outcome():
    data = real_valued()
    out = compare(data, "w", "y", {m: m for m in "abc"}, "mu0", "mu1", replicates=20, seed=11, top=TOP)
    assert list(out["values"])[:len(REAL)] == list(out["families"]) == list(REAL)
    assert list(out["left out"])[:2] == ["V2*", "V5"]
    perm = np.random.default_rng([20261115, 4, 11]).permutation(len(data))
    w, y, mu0, mu1 = (data[c].to_numpy() for c in ("w", "y", "mu0", "mu1"))
    for m in "abc":
        expected = slow_values(data[m].to_numpy(), w, y, mu0, mu1, perm, shares=TOP)
        got = [out["values"][v][m] for v in REAL] + out["top"]["values"][m]
        reported = [resample.STATISTICS.index(v) for v in REAL] + list(range(8, 8 + len(TOP)))
        np.testing.assert_allclose(got, expected[reported], rtol=1e-12, atol=1e-12)


def interpolated(curve):
    """The curve with its NaN points on straight lines between their neighbours, as pandas' interpolate() puts them."""
    k = np.arange(len(curve))
    return np.interp(k, k[~np.isnan(curve)], curve[~np.isnan(curve)])


def slow_causalml(score, w, y, perm):
    """V1, V7, V12 and V13 as causalml 0.18.0 computes them, written out: qini_score and auuc_score with normalize=True
    and rate_score with "autoc" and "qini" weighting, the rows in V4's ranking. A curve point whose arm counts make 0 / 0
    is interpolated (V1, V7) or is the overall uplift (V12, V13)."""
    n = len(w)
    ate = y[w == 1].mean() - y[w == 0].mean()
    position = np.argsort(perm)
    order = sorted(range(n), key=lambda i: (-score[i], position[i]))
    w, y = w[order].astype(float), y[order]
    k = np.arange(1, n + 1)
    n_t, y_t, y_c = np.cumsum(w), np.cumsum(y * w), np.cumsum(y * (1 - w))
    n_c = k - n_t
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = interpolated(np.r_[0.0, y_t - y_c * n_t / n_c])
        lift = interpolated(np.r_[0.0, y_t / n_t - y_c / n_c])
        toc = np.r_[0.0, np.where((n_t == 0) | (n_c == 0), ate, y_t / n_t - y_c / n_c) - ate]
    qini = qini / abs(qini[-1])
    gain = lift * np.r_[0, k]
    gain = gain / abs(gain[-1])
    q = np.linspace(0, 1, n + 1)
    mid, toc_mid = (q[:-1] + q[1:]) / 2, (toc[:-1] + toc[1:]) / 2
    rate = lambda weights: np.average(toc_mid, weights=weights / weights.sum())
    return {"V1": (qini.sum() - np.linspace(qini[0], qini[-1], n + 1).sum()) / (n + 1), "V7": gain.sum() / (n + 1),
            "V12": rate(1 / mid), "V13": rate(mid)}


def test_library_versions_follow_their_definitions_on_a_real_valued_outcome():
    pytest.importorskip("causalml.metrics")
    pytest.importorskip("sklift.metrics")
    data = real_valued()
    out = compare(data, "w", "y", {m: m for m in "abc"}, replicates=20, seed=11)
    assert list(out["values"]) == [*REAL, "V1", "V7", "V12", "V13"] and list(out["left out"]) == ["V2*", "V5", "V2", "V8"]
    perm = np.random.default_rng([20261115, 4, 11]).permutation(len(data))
    for m in "abc":
        expected = slow_causalml(data[m].to_numpy(), data["w"].to_numpy(), data["y"].to_numpy(), perm)
        for v, value in expected.items():
            assert out["values"][v][m] == pytest.approx(value, rel=1e-12, abs=1e-12), (m, v)


def test_first_rows_of_one_arm_use_the_zero_ratio():
    w, y = np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 1, 0, 1, 1])
    score, zero = np.array([6.0, 5, 4, 3, 2, 1]), np.zeros(6)
    ranked = resample.Ranked(score, w, y, zero, zero, np.arange(6))
    np.testing.assert_allclose(ranked.statistics(np.ones(6, dtype=bool)), slow_values(score, w, y, zero, zero, np.arange(6)),
                               rtol=1e-12, atol=1e-15)


def test_v5_is_zero_where_q1_is_zero():
    """Section 5.1: a ratio with a zero denominator is taken as 0."""
    score, w, y = np.array([2.0, 1.0]), np.array([1, 0]), np.array([1, 1])
    ranked = resample.Ranked(score, w, y, np.full(2, 0.5), np.full(2, 0.5), np.arange(2))
    values = dict(zip(resample.STATISTICS, ranked.statistics(np.ones(2, dtype=bool))))
    assert values["V3"] != 0 and values["V5"] == 0


def test_the_perfect_score_has_v2_star_one():
    w, y, mu0, mu1, _ = sample(3000, 7, None)
    ranked = resample.Ranked((y * w - y * (1 - w)).astype(float), w, y, mu0, mu1, np.arange(3000))
    assert resample.point_values([ranked])[0][resample.STATISTICS.index("V2*")] == pytest.approx(1.0, abs=1e-12)


def brute_critical_value(point, values):
    se = [np.sqrt(sum((v - np.mean(values[:, p])) ** 2 for v in values[:, p]) / (len(values) - 1)) for p in range(len(point))]
    maxima = sorted(
        max(abs(values[r, p] - point[p]) / se[p] for p in range(len(point)) if se[p] > 0) for r in range(len(values))
    )
    h = 0.95 * (len(maxima) - 1)
    return maxima[int(h)] + (h - int(h)) * (maxima[int(h) + 1] - maxima[int(h)])


def test_critical_value_is_the_95th_percentile_of_the_max_t():
    rng = np.random.default_rng(5)
    values = rng.normal(size=(301, 6)) @ rng.normal(size=(6, 6)) * 0.01
    point = values.mean(axis=0) + rng.normal(size=6) * 0.001
    c, _ = resample.critical_value(point, values)
    assert c == pytest.approx(brute_critical_value(point, values), rel=1e-12)
    assert 1.96 < c < 3.0
    c0, se0 = resample.critical_value(np.r_[point, 0.0], np.c_[values, np.zeros(301)])
    assert c0 == c and se0[-1] == 0
    assert list(resample.identical(np.r_[point, 0.0], se0)) == [False] * 6 + [True]


def brute_gaussian_value(values, draws=400_000):
    """95th percentile of max_p |Z_p| for Z normal with the correlation of `values`' columns (R, P), drawn as S' g with
    S the columns centred and scaled to unit length and g standard normal of length R, which needs no factoring of a
    singular correlation."""
    s = values - values.mean(axis=0)
    s = s / np.sqrt((s ** 2).sum(axis=0))
    g = np.random.default_rng(9).standard_normal((draws, len(values)))
    return np.percentile(np.abs(g @ s).max(axis=1), 95)


def test_a_real_valued_family_has_the_gaussian_critical_value(monkeypatch):
    kept = []
    replicate_values = resample.replicate_values
    monkeypatch.setattr(resample, "replicate_values", lambda *args: kept.append(replicate_values(*args)) or kept[0])
    out = compare(real_valued(), "w", "y", {m: m for m in "abc"}, "mu0", "mu1", replicates=20, seed=11, top=TOP)
    columns = {v: [resample.STATISTICS.index(v)] for v in REAL} | {"top": list(range(8, 8 + len(TOP)))}
    got, expected = {}, {}
    for name, at in columns.items():
        values = np.array([kept[0][:, a, s] - kept[0][:, b, s] for s in at for a, b in [(0, 1), (0, 2), (1, 2)]]).T
        values = values[:, values.std(axis=0) > 0]
        assert np.linalg.matrix_rank(np.corrcoef(values.T)) < values.shape[1]  # singular: d_ac = d_ab + d_bc
        got[name] = (out["top"] if name == "top" else out["families"][name])["c"]
        expected[name] = brute_gaussian_value(values)
    assert got == pytest.approx(expected, abs=0.02)


def test_the_gaussian_critical_value_has_its_registered_draws():
    a = np.random.default_rng(3).normal(size=(50, 2))
    values = np.c_[a, a[:, 0] + a[:, 1]]  # three models: d_ac = d_ab + d_bc
    assert resample.gaussian_critical_value(values, 4) == pytest.approx(2.3161102166600216, rel=1e-9)  # D023


def test_seed_rule():
    assert resample.seed_rule(np.array([0.1, 0.2, 0.05, 0.3, 0.01]))
    assert not resample.seed_rule(np.array([0.1, 0.2, -0.05, 0.3, 0.01]))
    assert not resample.seed_rule(np.array([0.0, 0.2, 0.05, 0.3, 0.01]))
    assert resample.seed_rule(np.zeros(5))
    assert resample.seed_rule(np.array([-0.3]))


def test_detectable_differences():
    assert resample.mdd(0.01) == pytest.approx(0.028)
    assert resample.mdd(0.01, c=2.9) == pytest.approx(0.0374)
    assert resample.at_size(0.028, groups=100, n=400) == 0.014


@pytest.mark.parametrize("weighted", [False, True])
def test_parallel_replicates_equal_serial_ones(weighted):
    if "forkserver" not in resample.multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    x, w, y, mu0, mu1 = rct(1500, 2)
    e = 0.3 + 0.4 * (x[:, 1] > 0) if weighted else None
    models = [resample.Ranked(mu1 - mu0 + 0.1 * x[:, k], w, y, mu0, mu1, np.arange(1500), e, TOP) for k in range(2)]
    serial = resample.replicate_values(models, np.arange(1500), unit=1, replicates=12)
    assert np.array_equal(serial, resample.replicate_values(models, np.arange(1500), unit=1, replicates=12, processes=3))


def arrays(value):
    """Every array in a model's attributes, also inside lists and tuples."""
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, (dict, list, tuple)):
        return [a for v in (value.values() if isinstance(value, dict) else value) for a in arrays(v)]
    return []


def worker_arrays():
    return [(type(a), a.filename) for model in resample._worker_models for a in arrays(vars(model))]


@pytest.mark.parametrize("weighted", [False, True])
def test_workers_map_the_models_arrays_from_files(tmp_path, weighted):
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    _, w, y, mu0, mu1 = rct(500, 2)
    model = resample.Ranked(mu1 - mu0, w, y, mu0, mu1, np.arange(500), np.full(500, w.mean()) if weighted else None, TOP)
    saved = [resample._save(vars(model), tmp_path, "model0")]
    with multiprocessing.get_context("forkserver").Pool(1, resample._keep_models, (saved,)) as pool:
        mapped = pool.apply(worker_arrays)
    assert len(mapped) == len(arrays(vars(model))) == (14 if weighted else 12)
    assert all(kind is np.memmap and Path(name).parent == tmp_path for kind, name in mapped)


def test_the_temporary_directory_is_removed_also_when_a_worker_fails(monkeypatch, tmp_path):
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    made, mkdtemp = [], tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *args, **kw: made.append(mkdtemp(*args, **kw)) or made[-1])
    _, w, y, mu0, mu1 = rct(500, 2)
    models = [resample.Ranked(mu1 - mu0, w, y, mu0, mu1, np.arange(500))]
    resample.replicate_values(models, np.arange(500), unit=1, replicates=4, processes=2)
    with pytest.raises(IndexError):  # groups of type float index the chosen groups in the workers only
        resample.replicate_values(models, np.arange(500.0), unit=1, replicates=4, processes=2)
    assert len([d for d in made if Path(d).name.startswith("uplift-compare-")]) == 2
    assert list(tmp_path.glob("uplift-compare-*")) == []


def worker_view():
    out = []
    for model in resample._worker_models:
        for key, value in sorted(vars(model).items()):
            items = value if isinstance(value, list) else [value]
            for i, item in enumerate(items):
                for j, a in enumerate(item if isinstance(item, tuple) else (item,)):
                    out.append((key, i, j, None if a is None else (a.dtype.str, a.shape, a.tobytes())
                                if isinstance(a, np.ndarray) else repr(a)))
    return out


@pytest.mark.parametrize("weighted", [False, True])
def test_workers_see_the_parents_arrays_with_their_dtypes_and_shapes(tmp_path, monkeypatch, weighted):
    if "forkserver" not in multiprocessing.get_all_start_methods():
        pytest.skip("no forkserver start method on this platform")
    x, w, y, mu0, mu1 = rct(900, 2)
    e = np.where(x[:, 1] > 0, 0.4, 0.6) if weighted else None
    scores = (np.round(mu1 - mu0, 2), mu1 - mu0 + 0.1 * x[:, 0])  # the first with heavy ties
    models = [resample.Ranked(s, w, y, mu0, mu1, np.arange(900), e, (0.25, 1.0)) for s in scores]
    monkeypatch.setattr(resample, "_worker_models", models)
    expected = worker_view()
    saved = [resample._save(vars(m), tmp_path, f"model{i}") for i, m in enumerate(models)]
    with multiprocessing.get_context("forkserver").Pool(1, resample._keep_models, (saved,)) as pool:
        assert pool.apply(worker_view) == expected
