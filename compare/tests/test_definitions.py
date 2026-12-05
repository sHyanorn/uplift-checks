"""The copied statistics against their definitions, written row by row from Section 5 of the registration (O(n^2)).

The definitions are those of ranking/tests/test_metrics.py at 2c8dcb0; here they check the replicate
code of resample.Ranked directly, on all rows and on half-samples.
"""

import numpy as np
import pytest

from uplift_compare import resample
from uplift_compare.example import rct


def tied(values, rng, levels, noise=0.0):
    """A score from values plus noise, rounded to about `levels` distinct values (heavy ties)."""
    s = values + noise * rng.normal(size=len(values))
    edges = np.quantile(s, np.linspace(0, 1, levels + 1)[1:-1])
    return np.searchsorted(edges, s).astype(np.float64) / levels


def sample(n, seed, levels, treated=0.5):
    """A trial and a score with about `levels` distinct values (None: no ties)."""
    x, w, y, mu0, mu1 = rct(n, seed, treated=treated)
    rng = np.random.default_rng(seed + 1000)
    tau = mu1 - mu0
    score = tau + 0.05 * rng.normal(size=n) if levels is None else tied(tau, rng, levels, noise=0.05)
    return w, y, mu0, mu1, score


def slow_blocks(score):
    return [[i for i in range(len(score)) if score[i] == v] for v in sorted(set(score.tolist()), reverse=True)]


def slow_counts(rows, w, y):
    n_t = sum(w[i] for i in rows)
    y_t = sum(y[i] for i in rows if w[i] == 1)
    y_c = sum(y[i] for i in rows if w[i] == 0)
    return n_t, len(rows) - n_t, y_t, y_c


def slow_q(rows, w, y):
    n_t, n_c, y_t, y_c = slow_counts(rows, w, y)
    return y_t - (y_c * n_t / n_c if n_c else 0.0)


def slow_u(rows, w, y):
    n_t, n_c, y_t, y_c = slow_counts(rows, w, y)
    return ((y_t / n_t if n_t else 0.0) - (y_c / n_c if n_c else 0.0)) * len(rows)


def slow_area(blocks, curve, w, y):
    """Curve at block ends, joined linearly; integral of c(phi) - phi c(1) by the trapezoid rule over every row."""
    n = sum(len(b) for b in blocks)
    at = {0: 0.0}
    for b in range(len(blocks)):
        top = [i for block in blocks[: b + 1] for i in block]
        at[len(top)] = curve(top, w, y) / n
    ends = sorted(at)
    c = [np.interp(k, ends, [at[e] for e in ends]) for k in range(n + 1)]
    return sum((c[k - 1] + c[k]) / 2 for k in range(1, n + 1)) / n - c[n] / 2


def slow_separate(score, w, y):
    v = np.zeros(100)
    for arm, sign in ((1, 1), (0, -1)):
        rows = [i for i in range(len(w)) if w[i] == arm]
        blocks = [[rows[j] for j in b] for b in slow_blocks(score[rows])]
        for p in range(1, 101):
            cut, taken, responders = p * len(rows) / 100, 0, 0.0
            for b in blocks:
                part = min(len(b), cut - taken)
                if part <= 0:
                    break
                responders += part / len(b) * sum(y[i] for i in b)
                taken += part
            v[p - 1] += sign * responders / len(rows)
    return sum(v[p - 1] - p / 100 * v[99] for p in range(1, 101)) / 100


def slow_toc(score, gamma):
    n = len(score)
    value = np.empty(n)
    for b in slow_blocks(score):
        value[b] = np.mean(gamma[b])
    ranked = [value[i] for b in slow_blocks(score) for i in b]
    return [sum(ranked[:k]) / k - np.mean(gamma) for k in range(1, n + 1)]


def slow_values(score, w, y, mu0, mu1, perm):
    """V2*, V3, V4, V5, V6, V9, V10, V11 from their definitions; `perm` orders V4's ties."""
    n = len(w)
    e = w.mean()
    gamma = mu1 - mu0 + w * (y - mu1) / e - (1 - w) * (y - mu0) / (1 - e)
    blocks = slow_blocks(score)
    v3 = slow_area(blocks, slow_q, w, y)
    perfect = slow_area(slow_blocks((y * w - y * (1 - w)).astype(float)), slow_q, w, y)
    q1 = slow_q(range(n), w, y) / n
    position = np.argsort(perm)
    v4 = slow_area([[i] for i in sorted(range(n), key=lambda i: (-score[i], position[i]))], slow_q, w, y)
    toc = slow_toc(score, gamma)
    v6 = sum(k / n * toc[k - 1] for k in range(1, n + 1)) / n
    return np.array([v3 / perfect, v3, v4, v3 / q1 if q1 else 0.0, v6, slow_area(blocks, slow_u, w, y),
                     slow_separate(score, w, y), sum(toc) / n])


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("levels", [1, 3, 12, None])
def test_statistics_follow_the_definitions(seed, levels):
    w, y, mu0, mu1, score = sample(240, seed, levels, treated=0.3 + 0.1 * seed)
    perm = np.random.default_rng([20261115, 4, seed]).permutation(len(w))
    ranked = resample.Ranked(score, w, y, mu0, mu1, perm)
    np.testing.assert_allclose(resample.point_values([ranked])[0], slow_values(score, w, y, mu0, mu1, perm),
                               rtol=1e-10, atol=1e-12)
    group = np.arange(len(w)) // 2  # pairs of rows drawn together
    for r in range(2):
        rows = resample.replicate_rows(group, seed, r)
        kept = np.flatnonzero(rows)
        index = np.full(len(w), -1)
        index[kept] = np.arange(len(kept))
        sub_perm = index[perm][index[perm] >= 0]
        expected = slow_values(score[kept], w[kept], y[kept], mu0[kept], mu1[kept], sub_perm)
        np.testing.assert_allclose(ranked.statistics(rows), expected, rtol=1e-10, atol=1e-12)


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
    c, se = resample.critical_value(point, values)
    assert c == pytest.approx(brute_critical_value(point, values), rel=1e-12)
    assert 1.96 < c < 3.0
    c0, se0 = resample.critical_value(np.r_[point, 0.0], np.c_[values, np.zeros(301)])
    assert c0 == c and se0[-1] == 0
    assert list(resample.identical(np.r_[point, 0.0], se0)) == [False] * 6 + [True]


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


def test_parallel_replicates_equal_serial_ones():
    if "fork" not in resample.multiprocessing.get_all_start_methods():
        pytest.skip("no fork start method on this platform")
    x, w, y, mu0, mu1 = rct(1500, 2)
    models = [resample.Ranked(mu1 - mu0 + 0.1 * x[:, k], w, y, mu0, mu1, np.arange(1500)) for k in range(2)]
    serial = resample.replicate_values(models, np.arange(1500), unit=1, replicates=12)
    assert np.array_equal(serial, resample.replicate_values(models, np.arange(1500), unit=1, replicates=12, processes=3))
