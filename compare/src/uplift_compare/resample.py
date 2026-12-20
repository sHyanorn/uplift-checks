"""Half-sample replicates, standard errors, simultaneous intervals and detectable differences (Section 5.5).

Copied from ranking/src/uplift_ranking/resample.py at 2c8dcb0, with the budget values of H5 at the shares
given (`top`) from the scores of V6 and V11 only, without the unused `interval` and `separated`, with
`family` from propositions.py, with each call's models passed to its own workers in place of a module
variable, with row weights from a propensity when one is given, with V2* and V5 left as NaN for an outcome
with values other than 0 and 1 and the Gaussian critical value of D023 for its intervals, and with the test
of the treated share that compare() runs before the replicates (`share_test`). Each
model is ranked once on the full set of rows. A replicate keeps a subset of the rows in that ranking,
and every statistic is recomputed on it (including the treated share and the perfect curve of V2*) from
cumulative sums over the kept rows.
"""

import itertools
import logging
import math
import multiprocessing
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from .metrics import OWN, area, permuted_order, ratio, tie_blocks

REPLICATES = 2000
log = logging.getLogger("uplift_compare")
STATISTICS = OWN
PERCENT = np.arange(1, 101) / 100


def replicate_rows(group, unit, r):
    """Rows of replicate r of unit u: the groups default_rng([20261115, 1, u, r]).choice(G, G // 2, replace=False)."""
    n_groups = int(group.max()) + 1
    chosen = np.zeros(n_groups, dtype=bool)
    chosen[np.random.default_rng([20261115, 1, unit, r]).choice(n_groups, n_groups // 2, replace=False)] = True
    return chosen[group]


def kept_ends(kept, ends):
    """For the blocks ending at `ends` that keep a row: the index in `kept` of their last kept row."""
    last = np.searchsorted(kept, ends, side="right") - 1
    return last[np.diff(last, prepend=-1) > 0]


class Ranked:
    """One model's score on a fixed set of rows, ranked once for evaluation on any subset of them.

    With `propensity`, each row's probability of treatment e, every count of rows and sum of outcomes is weighted:
    a treated row by s / e and a control row by (1 - s) / (1 - e), s the treated share of all rows. Positions in
    the ranking still count rows. `top`: shares of the rows; after STATISTICS, statistics() gives the value of
    treating each share of the rows with the highest scores (H5). With an outcome other than 0 or 1, V2* and V5 are
    NaN (DECISIONS.md D020).
    """

    def __init__(self, score, w, y, mu0, mu1, perm, propensity=None, top=()):
        w, y = w.astype(float), y.astype(float)
        self.binary = bool(np.isin(y, (0.0, 1.0)).all())
        self.top = np.array(top, dtype=float)
        self.weighted = propensity is not None
        weight = np.where(w == 1, w.mean() / propensity, (1 - w.mean()) / (1 - propensity)) if self.weighted else 1.0
        self.order, self.ends = tie_blocks(score)
        # N_T, Y_T, Y_C, the AIPW terms and, with weights, N_C, which is k - N_T without them
        columns = [weight * w, weight * w * y, weight * (1 - w) * y, mu1 - mu0, weight * w * (y - mu1),
                   weight * (1 - w) * (y - mu0)] + ([weight * (1 - w)] if self.weighted else [])
        columns = np.stack(columns)
        self.columns = columns[:, self.order]
        self.order4 = permuted_order(score, perm)
        self.columns4 = columns[[0, 1, 2, 6] if self.weighted else [0, 1, 2]][:, self.order4]
        self.arms = []
        for arm in (1, 0):
            rows = np.flatnonzero(w == arm)
            order, ends = tie_blocks(score[rows])
            rows = rows[order]
            if self.weighted:
                self.arms.append((rows, ends, weight[rows] * y[rows], weight[rows]))
            else:
                self.arms.append((rows, ends, y[rows], None))

    def statistics(self, rows):
        """The values of STATISTICS, then of the `top` shares, on the rows where `rows` (boolean, file order) is True."""
        kept = np.flatnonzero(rows[self.order])
        at = kept_ends(kept, self.ends)
        sums = np.cumsum(self.columns[:, kept], axis=1)[:, at]
        n_t, y_t, y_c, s_a, s_b, s_c = sums[:6]
        k = at + 1.0
        n, treated = k[-1], n_t[-1]
        n_c, e = sums[6] if self.weighted else k - n_t, treated / n

        q = (y_t - y_c * ratio(n_t, n_c)) / n
        v3 = area(k / n, q)
        if self.binary:
            # The perfect ranking: treated responders first, control responders last; its blocks are as wide as their
            # weight, which is their number of rows without a propensity.
            total = treated + n_c[-1]
            perfect_k = np.array([y_t[-1], total - y_c[-1], total])
            perfect_q = np.array([y_t[-1], y_t[-1], y_t[-1] - y_c[-1] * ratio(treated, n_c[-1])]) / total
            v2, v5 = v3 / area(perfect_k / total, perfect_q), ratio(v3, q[-1])
        else:
            v2 = v5 = math.nan
        v9 = area(k / n, (ratio(y_t, n_t) - ratio(y_c, n_c)) * k / n)

        # Tie blocks at their mean gamma, summed row by row in closed form: block b holds rows
        # before + 1, ..., before + size, where the cumulative sum is g_before + j * mean.
        g = s_a + s_b / e - s_c / (1 - e)
        size = np.diff(k, prepend=0)
        before, g_before = k - size, g - np.diff(g, prepend=0)
        mean, g_all = (g - g_before) / size, g[-1] / n
        triangle = size * (size + 1) / 2
        v6 = np.sum(size * g_before + mean * triangle - g_all * (size * before + triangle)) / n**2
        harmonic = np.diff(np.cumsum(1.0 / np.arange(1, len(kept) + 1))[at], prepend=0)
        v11 = np.sum(size * mean + (g_before - before * mean) * harmonic - size * g_all) / n

        kept4 = np.flatnonzero(rows[self.order4])
        sums4 = np.cumsum(self.columns4[:, kept4], axis=1)
        n_t4, y_t4, y_c4 = sums4[:3]
        k4 = np.arange(1.0, len(kept4) + 1)
        v4 = area(k4 / n, (y_t4 - y_c4 * ratio(n_t4, sums4[3] if self.weighted else k4 - n_t4)) / n)

        v = np.zeros(100)
        for (arm_rows, ends, y_arm, weight), sign in zip(self.arms, (1.0, -1.0)):
            kept_arm = np.flatnonzero(rows[arm_rows])
            last = kept_ends(kept_arm, ends)
            responders = np.cumsum(y_arm[kept_arm])[last]
            # rows, or their weight, up to each block end
            size = np.r_[0.0, last + 1.0 if weight is None else np.cumsum(weight[kept_arm])[last]]
            v += sign * ratio(np.interp(PERCENT * size[-1], size, np.r_[0.0, responders]), size[-1])
        v10 = np.mean(v - PERCENT * v[-1])

        # H5: (1/n) times the sum of the scores of V6 and V11 over the first share x n rows, the row or tie block at the
        # cut in proportion. Each row's weight in the share times its score is summed in the order of the rows in the
        # data, so models that treat the same rows have equal values.
        return np.array([v2, v3, v4, v5, v6, v9, v10, v11,
                         *self._top_values(kept, at)])

    def _top_values(self, kept, at):
        if not len(self.top):
            return []
        in_data = np.zeros(len(self.order))  # a value per row in the order of the data, 0 for rows not kept
        rows = self.order[kept]
        n_t, s_a, s_b, s_c = self.columns[np.ix_([0, 3, 4, 5], kept)]
        in_data[rows] = n_t
        n = len(kept)
        e = in_data.sum() / n
        gamma = s_a + s_b / e - s_c / (1 - e)
        size = np.diff(at, prepend=-1)  # rows per tie block
        before = at + 1.0 - size
        values = []
        for share in self.top:
            in_data[rows] = np.repeat(np.clip((share * n - before) / size, 0, 1), size) * gamma
            values.append(in_data.sum() / n)
        return values


def _replicates(models, job):
    """The replicates of `job` and the seconds they took."""
    group, unit, start, stop = job
    began = time.perf_counter()
    out = np.empty((stop - start, len(models), len(STATISTICS) + len(models[0].top)))
    for i, r in enumerate(range(start, stop)):
        rows = replicate_rows(group, unit, r)
        out[i] = [model.statistics(rows) for model in models]
    return out, time.perf_counter() - began


def _gather(results, replicates, first, processes):
    """The replicates of every job in order, logging the time left once the first job is done. The first `processes`
    jobs hold the first `first` replicates and run at once."""
    out = []
    for values, seconds in results:
        if not out and first < replicates:
            left = seconds / len(values) * (replicates - first) / processes
            log.info(f"{replicates:,} replicates: about {f'{left:.0f} s' if left < 120 else f'{left / 60:.0f} min'} left, "
                     f"from the time of the first {first:,}")
        out.append(values)
    return np.concatenate(out)


_worker_models = None


def _save(value, directory, name):
    """`value` with each array in it, also inside dicts, lists and tuples, written to a .npy file in `directory`
    and replaced by the file's path."""
    if isinstance(value, np.ndarray):
        path = Path(directory, f"{name}.npy")
        np.save(path, value)
        return path
    if isinstance(value, dict):
        return {key: _save(v, directory, f"{name}-{key}") for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_save(v, directory, f"{name}-{i}") for i, v in enumerate(value))
    return value


def _load(value):
    """The inverse of _save, each array mapped read-only from its file."""
    if isinstance(value, Path):
        return np.load(value, mmap_mode="r")
    if isinstance(value, dict):
        return {key: _load(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_load(v) for v in value)
    return value


def _keep_models(saved):
    global _worker_models
    _worker_models = []
    for attributes in saved:
        model = Ranked.__new__(Ranked)
        vars(model).update(_load(attributes))
        _worker_models.append(model)


def _worker_replicates(job):
    return _replicates(_worker_models, _load(job))


def replicate_values(models, group, unit, replicates=REPLICATES, processes=1):
    """Array (replicate, model, statistic) for a list of Ranked models on the same rows.

    Workers start from a fork server, a process without threads, since a fork of the calling process
    can deadlock when it has threads (Python 3.12 and later warn of it) and on macOS. The models' arrays
    and the groups are written to .npy files in a temporary directory of this call, which each worker
    maps read-only, so the workers share their pages and calls in other threads do not touch them. The
    directory is removed when the call returns or raises, also when a worker fails; a process killed by a
    signal leaves it, under a name that starts with uplift-compare-. Workers run numpy only, and every
    replicate's value is fixed by its index, whatever the number of processes. When the first replicates are
    done, the time left goes to the logger `uplift_compare` at level INFO.
    """
    first = min(replicates, max(processes, replicates // 100))  # a short first batch, timed to tell the time left
    bounds = np.r_[np.linspace(0, first, processes + 1).astype(int), np.linspace(first, replicates, 4 * processes + 1)
                   .astype(int)[1:]]
    jobs = [(group, unit, a, b) for a, b in itertools.pairwise(bounds) if b > a]
    if processes == 1:
        return _gather((_replicates(models, job) for job in jobs), replicates, first, processes)
    directory = tempfile.mkdtemp(prefix="uplift-compare-")
    try:
        saved = [_save(vars(model), directory, f"model{m}") for m, model in enumerate(models)]
        group = _save(group, directory, "group")
        jobs = [(group, *job[1:]) for job in jobs]
        try:
            with ProcessPoolExecutor(processes, multiprocessing.get_context("forkserver"), _keep_models, (saved,)) as pool:
                return _gather(pool.map(_worker_replicates, jobs), replicates, first, processes)
        except (EOFError, ConnectionError, BrokenProcessPool) as error:  # the fork server or a worker stopped
            raise RuntimeError("the worker processes did not start; the usual cause is the calling script's top level, "
                               "which the fork server runs again: put all of the script's work, such as reading data, "
                               'calling compare() and using its result, under `if __name__ == "__main__":`') from error
    finally:
        shutil.rmtree(directory)


def point_values(models):
    return np.array([model.statistics(np.ones(len(model.order), dtype=bool)) for model in models])


def standard_error(values):
    """Standard deviation over replicates (ddof 1), without rescaling."""
    return np.std(values, axis=0, ddof=1)


def critical_value(point, values):
    """c* of a family: 95th percentile over replicates of max_p |d*_rp - d_p| / SE_p, differences with SE 0 left out.

    `point` holds the family's values (P,), `values` their replicates (R, P). Returns c* and the SEs.
    """
    se = standard_error(values)
    live = se > 0
    if not live.any():
        return 0.0, se
    t = np.abs(values[:, live] - point[live]) / se[live]
    return float(np.percentile(t.max(axis=1), 95)), se


def gaussian_critical_value(values, seed):
    """The 95th percentile of max_p |Z_p| over 100,000 draws of Z normal with the correlation of the columns of
    `values` (R, P), each with SE above 0 (D023).

    The correlation is singular with three models or more (d_AC = d_AB + d_BC), so Z is drawn through its
    eigenvectors, each with its largest entry positive, and eigenvalues below 0 count as 0. The draws come from
    default_rng([20261115, 7, seed]), 10,000 at a time."""
    eigenvalues, vectors = np.linalg.eigh(np.atleast_2d(np.corrcoef(values, rowvar=False)))
    vectors = vectors * np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(len(vectors))])
    root = vectors * np.sqrt(np.clip(eigenvalues, 0, None))
    rng = np.random.default_rng([20261115, 7, seed])
    largest = [np.abs(rng.standard_normal((10_000, len(root))) @ root.T).max(axis=1) for _ in range(10)]
    return float(np.percentile(np.concatenate(largest), 95))


def identical(point, se):
    return (se == 0) & (point == 0)


def seed_rule(values):
    """K values of a difference (seed columns 0 to K - 1): all have the sign of the seed-0 value (Section 5.5).

    A seed-0 value of exactly 0 holds only if all are 0."""
    return bool(np.all(np.sign(values) == np.sign(values[0])))


def family(point, replicates, seeds, seed=None):
    """Simultaneous 95% intervals over a family, its separated differences (-1, 0 or +1) and its identical
    ones (0 with SE 0, Section 5.5). Copied from propositions.py, without the marginal option.

    `point` (P,), `replicates` (R, P), `seeds` (K, P): the K seed values of each difference. With `seed`, which
    compare() gives for an outcome with values other than 0 and 1, c is the Gaussian value of D023 in place of c*."""
    c, se = critical_value(point, replicates)
    if seed is not None and (se > 0).any():
        c = gaussian_critical_value(replicates[:, se > 0], seed)
    low, high = point - c * se, point + c * se
    rule = np.array([seed_rule(seeds[:, p]) for p in range(len(point))])
    direction = np.where(rule & (low > 0), 1, np.where(rule & (high < 0), -1, 0))
    return {"c": c, "se": se, "low": low, "high": high, "seed_rule": rule, "separated": direction,
            "identical": identical(point, se)}


def incomplete_beta(x, a, b):
    """The regularized incomplete beta function I_x(a, b), by its continued fraction (modified Lentz)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):  # where the fraction converges slowly, from I_x(a, b) = 1 - I_(1-x)(b, a)
        return 1 - incomplete_beta(1 - x, b, a)
    tiny = 1e-300
    d = 1 - (a + b) * x / (a + 1)
    c, d = 1.0, 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10_000):
        for step in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                     -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d, c = 1 + step * d, 1 + step / c
            d, c = 1 / (d if abs(d) > tiny else tiny), c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(a * math.log(x) + b * math.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)) * h / a


def f_tail(f, d1, d2):
    """P(F > f) for F with d1 and d2 degrees of freedom."""
    f, d1, d2 = float(f), int(d1), int(d2)
    return 1.0 if f <= 0 else 0.0 if f == math.inf else incomplete_beta(d2 / (d2 + d1 * f), d2 / 2, d1 / 2)


def share_test(score, w, group):
    """The treated share in each decile of the score, largest scores first, and the p-value of a test that they are equal.

    A tie block falls in the decile of its middle row; deciles left empty by ties are dropped. Wald test of
    equal shares whose covariance takes the resampling groups as independent units (cluster-robust), so that
    the rows of a group may share their treatment, referred to Hotelling's F with the number of groups; NaN
    when there are fewer groups than deciles."""
    n = len(w)
    order, ends = tie_blocks(score)
    first = np.r_[0, ends[:-1] + 1]
    decile = np.empty(n, dtype=np.int64)
    decile[order] = np.repeat(5 * (first + ends) // n, ends + 1 - first)
    used = np.bincount(decile, minlength=10) > 0
    decile, d = (np.cumsum(used) - 1)[decile], int(used.sum())
    rows = np.bincount(decile, minlength=d)
    shares = np.bincount(decile, weights=w, minlength=d) / rows
    groups = np.count_nonzero(np.bincount(group))
    if d == 1:
        return shares, 1.0
    if groups < d:
        return shares, math.nan
    r = w - w.mean()
    outer = np.empty((d, d))  # sum over groups of t t', t the group's sums of r in each decile
    for j in range(d):
        t = np.bincount(group, weights=np.where(decile == j, r, 0.0))
        outer[:, j] = np.bincount(decile, weights=r * t[group], minlength=d)
    centre = np.eye(d) - np.outer(rows / n, np.ones(d))  # each group's sums less its total times the decile shares
    cov, diff = centre @ outer @ centre.T, centre @ np.bincount(decile, weights=r, minlength=d)
    x = diff[:-1] @ np.linalg.lstsq(cov[:-1, :-1], diff[:-1], rcond=None)[0]
    # x is at most the number of groups G; Hotelling's T^2 = (G - 1) x / (G - x) of G group sums in d - 1 dimensions
    t2 = (groups - 1) * x / (groups - x) if x < groups else math.inf
    return shares, f_tail(t2 * (groups - d + 1) / ((groups - 1) * (d - 1)), d - 1, groups - d + 1)


def mdd(se, c=None):
    """2.80 SE, or (c* + 0.84) SE within a family."""
    return (2.80 if c is None else c + 0.84) * se


def at_size(value, groups, n):
    """A detectable difference of our test set (G resampling groups) at another test size n."""
    return value * np.sqrt(groups / n)
