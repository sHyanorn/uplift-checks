# uplift-compare

Compares uplift models on one randomised test set with a binary treatment and an outcome of 0 or 1, or a real-valued one such as each row's margin. Every row is taken to have had the same probability of treatment unless `--propensity` gives each row's own. For each model it computes eight versions of the Qini, uplift and RATE statistics, the ones this repository's study writes itself (V2*, V3, V4, V5, V6, V9, V10 and V11, defined under [Output](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md#output)), six of them for a real-valued outcome. For each version and each pair of models it gives the difference, its standard error from half-sample bootstrap replicates, a 95% interval that holds for all pairs of that version at once (max-|t|), and the smallest difference the test set detects with 80% power in a two-sided 5% test, also at planned test sizes. On request it also gives each model's value of treating the share of rows it scores highest, less a cost per treated row, with intervals for every pair at every share. The code is copied from the study in [`ranking/`](https://github.com/sHyanorn/uplift-checks/tree/main/ranking), and a test requires the two to give equal values, the top-share values to within rounding. "Section" below means a section of the study's registration, [`ranking/PREREGISTRATION.md`](https://github.com/sHyanorn/uplift-checks/blob/main/ranking/PREREGISTRATION.md).

## Install

```
pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"
```

The package is not on PyPI yet, so this installs main.

It needs Python 3.11 or later, numpy 1.23.2 or later and pandas 1.5.0 or later. Install `"uplift-compare[libraries] @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"` instead to add the six versions computed by causalml 0.18.0 and scikit-uplift 0.6.0 to 0.7.1 (three releases with the same V2 and V8), with scikit-learn below 1.10; causalml 0.18.0 has wheels only for Python 3.11 and 3.12 on Linux x86-64, Windows and arm64 macOS; elsewhere pip builds it from source.

## Run

```
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --mu0 mu0 --mu1 mu1 --size 1000000
```

The first command writes a synthetic randomised trial of 20,000 rows: model A scores the true effect plus a little noise, B the true effect plus more noise, and C a feature that drives the outcome but not the effect, each with three columns as if trained with three seeds. The second prints each model's values and, per version, a table of the three pairs; `--json` prints everything as JSON. Part of its output on Windows with numpy 2.5.5:

```
20000 rows, 9972 treated, 20000 resampling groups, 2000 replicates, seed 0; V6 and V11 use AIPW scores
...
V6: simultaneous 95% intervals over 3 pairs, c* = 2.331
pair   difference        SE       low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - B    0.006044  0.001588  0.002344  0.009745      a > b      holds  0.004445  0.005034         0.0006287
A - C     0.02283  0.002607   0.01675    0.0289      a > b      holds    0.0073  0.008267          0.001032
B - C     0.01678  0.002593   0.01074   0.02283      a > b      holds   0.00726  0.008222          0.001027
```

Under V6, A scores 0.0060 above B; the interval [0.0023, 0.0097] excludes 0 and the three seeds agree, so A is separated from B. With 80% power, a test of this pair alone detects a difference of 0.0044 (MDD), the simultaneous intervals of the three pairs one of 0.0050 (MDD_sim), and a test of this pair on a planned million rows one of 0.00063.

The input is a CSV file in UTF-8 with a header row and one row per test row:

| Option | Column |
|---|---|
| `--treatment` | 0 or 1 in every row; both arms are needed |
| `--outcome` | 0 or 1 in every row, with both present; or a finite number in every row, such as the row's margin or spend ([Real-valued outcomes](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md#real-valued-outcomes)) |
| `--model NAME=COL[,COL...]` | the model's predicted uplift (larger means treat first), one column per training seed, seed 0 first; every model has the same number of columns. Values and intervals use the first column; the others only check that each difference keeps its sign |
| `--mu0`, `--mu1` (optional) | predicted outcome under control and under treatment, from outcome models fitted outside the test set; V6 and V11 use them in AIPW scores, and without them use IPW scores, which need no outcome model |
| `--group` (optional) | rows with the same label are kept or left out together in each replicate, for example rows with identical features as in the study (Section 5.5); by default every row is its own group |
| `--propensity` (optional) | each row's probability of treatment, above 0 and below 1, for a test set randomised with different probabilities, such as a coupon test with another treated share in each segment; the eight own versions then weight the rows by it, and the six library versions are left out ([Output](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md#output)) |

Other options: `--size N` (a planned test size, counted in groups, which are rows without `--group`; repeatable), `--replicates` (default 2,000), `--seed` (default 0), `--processes` (worker processes, default 1; more than 1 on Linux and macOS only), `--primary`, `--top` and `--cost` (described below); `--version` prints the package's version. A bad value stops the command with the column, the row (counted from 0, header excluded) and the value. The command also stops when a half-sample lacks treated rows, control rows or, for an outcome of 0 or 1, outcomes of 1, since some statistic is then undefined; the test set is too small for this method.

Without `--propensity` the command first tests, for each model, whether the treated share is the same in every decile of its first score column, and stops when it differs, with the model and the shares: a model that ranks rows treated with probability 0.8 above rows treated with probability 0.2 would otherwise be separated from one that scores noise, with no difference in effect between them. The test is a Wald test of equal shares across the deciles, a tie block counted in the decile of its middle row, whose covariance counts each group as one unit; its statistic is referred to Hotelling's F with the number of groups, and it stops at p below 0.005 divided by the number of models ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D014). With fewer groups than deciles there is no test, and the command stops and asks for the propensity column. On simulated data in which every row had the same probability it stopped 10 of 1,680 runs ([`simulation/shares.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/shares.json)); a propensity column that holds the treated share in every row gives exactly the results of a run without it.

`--primary V6`, or `primary="V6"` in `compare()`, reports only the values and the family of the version named, one of the eight, and leaves out the six library versions. Each version's intervals hold the 5% error for that version alone: in the 400 trials of [`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D005 (a), where four models score noise, reading all eight raised the share of trials with a separated pair from 3.0% to 7.5% under each version to 10.5% under any of them ([`simulation/versions.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/versions.json)), so a decision should rest on the version named before the run. If no version was named before the run, read V3, whose intervals lay within the band in every simulation check below that includes it ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D024).

`--top 0.1`, repeatable, or `top=[0.1]` in `compare()`, adds each model's value of treating the tenth of the rows it scores highest: the outcome gained per row of the test set by treating those rows and no others, estimated from the scores of V6 and V11 ([Output](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md#output)). `--cost 0.02`, or `cost=0.02`, takes off the cost of each treated row in units of the outcome: with a purchase as the outcome, 0.02 means that treating a row costs what 0.02 purchases earn. The cost lowers every model's value at a share by the same amount, so the differences between models and their intervals do not depend on it. The pairs at all the shares form one family, whose intervals hold for all of them at once. With the example above and `--primary V6 --top 0.1 --top 0.3 --cost 0.02`, the output ends with (Linux, numpy 2.5.5):

```
Value per row of treating each model's top share of rows, from the scores of V6 and V11, less 0.02 per treated row

model        0.1        0.3
A        0.01955    0.05107
B        0.01823    0.04197
C       0.006993    0.02211

Top shares: simultaneous 95% intervals over 6 differences, c* = 2.570
pair   share  difference        SE        low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - B    0.1    0.001326  0.002435  -0.004931  0.007582         no      holds  0.006818  0.008302         0.0009642
A - C    0.1     0.01256  0.002731   0.005543   0.01958      a > b      holds  0.007647  0.009312          0.001081
B - C    0.1     0.01123  0.002719   0.004247   0.01822      a > b      holds  0.007615  0.009272          0.001077
A - B    0.3    0.009104  0.003181  0.0009298   0.01728      a > b      holds  0.008908   0.01085           0.00126
A - C    0.3     0.02897  0.004313    0.01788   0.04005      a > b      holds   0.01208    0.0147          0.001708
B - C    0.3     0.01986  0.004324   0.008751   0.03097      a > b      holds   0.01211   0.01474          0.001712

Treating each model's top share against treating nobody, worth 0 per row, and everybody, worth 0.08764: simultaneous 95% intervals over 12 differences, c* = 2.833
pair           share  difference        SE       low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - nobody       0.1     0.01955  0.002063   0.01371    0.0254      a > b      holds  0.005777  0.007578          0.000817
A - nobody       0.3     0.05107  0.003422   0.04138   0.06077      a > b      holds  0.009582   0.01257          0.001355
A - everybody    0.1    -0.06809  0.005813  -0.08456  -0.05162      a < b      holds   0.01628   0.02135          0.002302
A - everybody    0.3    -0.03657   0.00514  -0.05113  -0.02201      a < b      holds   0.01439   0.01888          0.002035
B - nobody       0.1     0.01823  0.001976   0.01263   0.02382      a > b      holds  0.005532  0.007257         0.0007823
B - nobody       0.3     0.04197  0.003364   0.03244    0.0515      a > b      holds  0.009419   0.01236          0.001332
B - everybody    0.1    -0.06941  0.005849  -0.08598  -0.05284      a < b      holds   0.01638   0.02148          0.002316
B - everybody    0.3    -0.04567  0.005298  -0.06068  -0.03066      a < b      holds   0.01483   0.01946          0.002098
C - nobody       0.1    0.006993  0.002073  0.001119   0.01287      a > b      holds  0.005805  0.007615         0.0008209
C - nobody       0.3     0.02211  0.003776   0.01141   0.03281      a > b      holds   0.01057   0.01387          0.001495
C - everybody    0.1    -0.08065  0.005763  -0.09698  -0.06432      a < b      holds   0.01614   0.02117          0.002282
C - everybody    0.3    -0.06553  0.005072   -0.0799  -0.05117      a < b      holds    0.0142   0.01863          0.002008
```

Treating the tenth of the rows that A scores highest is worth 0.0196 per row after the cost, 19.6 per 1,000 rows in units of the outcome. At a tenth A and B are not separated; at three tenths A gains 0.0091 per row more than B, with the interval [0.0009, 0.0173]. The last table sets each model's shares against treating nobody and treating everybody, in one family of their own ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D025).

From Python, `compare()` returns the dict that `--json` prints:

```python
import pandas as pd
from uplift_compare import compare

out = compare(pd.read_csv("example.csv"), "w", "y", {"A": ["a0", "a1", "a2"], "B": ["b0", "b1", "b2"]},
              mu0="mu0", mu1="mu1", sizes=[1_000_000])
```

With `processes` above 1, the worker processes start from a fork server, which imports the script that runs `compare()`; a script therefore calls it under `if __name__ == "__main__":`, or Python stops with a RuntimeError that says so. The script's top level runs again in the fork server when it starts or, on Python versions whose fork server does not import the script (3.11.18 and 3.12.3 among those tried), in each worker as it starts, so the guard covers all of the script's work, such as reading data, as well as the call of `compare()`. A script read from standard input has no file to import, and `compare()` stops with a ValueError before any worker starts.

## Real-valued outcomes

An outcome with a value other than 0 and 1, such as each row's margin or spend, is real-valued, and every value must then be a finite number. V3, V4, V6, V9, V10 and V11 keep their definitions, with sums of the outcome in place of counts of responders, and so do the values of `--top`, with `--cost` in units of the outcome. V2* is left out, as its perfect ranking needs an outcome of 0 or 1, and so is V5, which divides V3 by `q(1)`: a margin less the cost of treating can put `q(1)` below 0, where V5 reverses V3's order of the models, or near 0, where its value and its replicates become very large. V5 stays for an outcome of 0 or 1, so that its output does not change. With the `libraries` extra, V1, V7, V12 and V13 stay, and V2 and V8 are left out ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D020). V12 stays: it is causalml's `rate_score` with `"autoc"` weights, causalml takes such an outcome, and the library versions show what each library reports. Its weights of 1/q put 36% of the weight on the curve over the 10 highest-scored of 20,000 rows and 55% over the first 100, so on a skewed outcome a few rows decide it: on the margin example below, V12 is 3.402 for A, 0.938 for B and 4.626 for C, and puts C first, where every other version puts it last. The output names the versions left out and the first value other than 0 and 1 with its row, also when `--primary` names a version, so a stray value in a column of 0 and 1 shows; naming V2* or V5 with `--primary` stops the command with the reason. With the example above,

```python
import numpy as np
import pandas as pd

data = pd.read_csv("example.csv")
g = 20 * np.exp(0.5)  # the mean of a lognormal with median 20 and log-SD 1
data["margin"] = data["y"] * (np.random.default_rng(0).lognormal(np.log(20), 1, len(data)) - 5 * data["w"])
data["m0"], data["m1"] = data["mu0"] * g, data["mu1"] * (g - 5)
data.to_csv("margin.csv", index=False)
```

gives each purchase a margin, lognormal with a median of 20, less a coupon of 5 when the row is treated, and writes the expected margins as `m0` and `m1`. Then `uplift-compare margin.csv --treatment w --outcome margin --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --mu0 m0 --mu1 m1` prints, in part (Linux, numpy 2.5.5):

```
20000 rows, 9972 treated, 20000 resampling groups, 2000 replicates, seed 0; V6 and V11 use AIPW scores
Outcome with values other than 0 and 1 (the first is 12.524982077928328 at row 1), so left out: V2* (its perfect ranking needs an outcome of 0 or 1); V5 (it divides by q(1), which such an outcome can put near or below 0)

model         V3         V4         V6         V9        V10        V11
A         0.3042     0.3042     0.6448     0.6135     0.6095      1.941
B         0.2683     0.2683     0.5578     0.5337     0.5347      1.768
C       -0.07821   -0.07821    -0.1264    -0.1605    -0.1353    -0.3077
...
V6: simultaneous 95% intervals over 3 pairs, c* = 2.324
pair   difference      SE     low    high  separated  seed rule     MDD  MDD_sim
A - B     0.08702  0.1029  -0.152  0.3261         no      holds   0.288   0.3255
A - C      0.7712   0.162  0.3948   1.148      a > b      holds  0.4536   0.5125
B - C      0.6842   0.169  0.2914   1.077      a > b      holds  0.4733   0.5348
```

The values are in units of the outcome. Under V6, A scores 0.77 above C, with the interval [0.39, 1.15], and is not separated from B.

When a few rows hold most of the outcome's absolute total, the values describe those rows, so look at the largest outcomes before reading the table.

## Output

`values` holds each model's value of each version on its first score column, or of the version named with `--primary`; for a real-valued outcome, `left out` gives each version left out with the reason, and `first value other than 0 and 1` the row (counted from 0, header excluded) and the value of the first outcome that is neither 0 nor 1. The versions are those of Section 5.2; `n` is the number of rows, rows are ranked by score with tied rows as one block, `N_T(k)` and `N_C(k)` count treated and control rows among the first `k`, and `Y_T(k)` and `Y_C(k)` sum their outcomes.

With `--propensity`, a treated row weighs `ê / e_i` and a control row `(1 - ê) / (1 - e_i)`, with `e_i` the row's probability of treatment and `ê` the treated share of all rows, and every count of rows and sum of outcomes in a definition is weighted (inverse probability weights, scaled to 1 when `e_i = ê`); `k`, `n` and the positions in a ranking still count rows.

| Version | Definition | With `--propensity` |
|---|---|---|
| V3 | Qini curve `Q(k) = Y_T(k) - Y_C(k) N_T(k) / N_C(k)` (Radcliffe 2007); statistic `∫ q(φ) - φ q(1) dφ` over [0, 1], `q(φ) = Q(φn) / n` | `N_T`, `N_C`, `Y_T`, `Y_C` weighted |
| V2* | V3 divided by V3 of the perfect ranking; equal to scikit-uplift's `qini_auc_score(..., negative_effect=True)` | both V3 weighted; the perfect ranking's three blocks (treated rows with outcome 1, rows with outcome 0, control rows with outcome 1) are as wide as their weight |
| V4 | V3 with tied rows ordered by a fixed random permutation, `default_rng([20261115, 4, seed]).permutation(n)` | as V3 |
| V5 | V3 divided by `q(1)` (Singh) | as V3 |
| V6 | RATE with Qini weights, `(1/n) Σ_k (k/n) TOC(k)`; `TOC(k)` is the mean AIPW score of the first `k` rows minus the mean of all, tied rows at their block mean | the AIPW scores weighted as below |
| V9 | uplift curve `U(k) = (Y_T(k) / N_T(k) - Y_C(k) / N_C(k)) k`; statistic as V3 | as V3 |
| V10 | treated and control rows ranked separately, `V(p) = R_T(p) / \|T\| - R_C(p) / \|C\|` at p = 1%, ..., 100%, `R_T(p)` and `R_C(p)` the outcomes summed over the first `p` of each arm; statistic `(1/100) Σ [V(p) - p V(1)]` | the first `p` of an arm hold `p` of its weight; `R_T`, `R_C`, `\|T\|`, `\|C\|` weighted |
| V11 | RATE AUTOC, `(1/n) Σ_k TOC(k)` (Yadlowsky et al., α = 1) | as V6 |

AIPW scores are `μ1 - μ0 + W (Y - μ1) / e - (1 - W) (Y - μ0) / (1 - e)` with `e` the treated share; without `--mu0` and `--mu1`, `μ0 = μ1 = 0` and the scores are IPW scores. With `--propensity`, both terms are multiplied by the row's weight and `e` is the weighted count of treated rows divided by `n`: on all rows they are the terms with `e_i` in place of `e`, times `ê / e` and `(1 - ê) / (1 - e)`, both near 1. With the `libraries` extra, `values` also holds V1 (causalml `qini_score`), V2 (scikit-uplift `qini_auc_score`), V7 (causalml `auuc_score`), V8 (scikit-uplift `uplift_auc_score`), V12 and V13 (causalml `rate_score`, `"autoc"` and `"qini"` weighting), as point values; causalml gets the rows in V4's order (Section 5.2), and its `rate_score` counts the TOC as 0 at each cut whose first rows hold only one arm. These functions take no weights, so with `--propensity` the six versions are left out, as they are with `--primary`. For a real-valued outcome V2 and V8 are left out, as scikit-uplift takes an outcome of 0 or 1 only.

`families` holds, for each version or the one named, `c` and a record per pair `a`, `b`:

| Field | Meaning |
|---|---|
| `difference` | value of `a` minus value of `b` |
| `se` | standard deviation (ddof 1) of the difference over the replicates. Replicate `r` keeps half of the `G` groups, `default_rng([20261115, 1, seed, r]).choice(G, G // 2, replace=False)`, and recomputes every statistic on them, the treated share included, with the scores and row weights fixed (half-sample bootstrap, Section 5.5) |
| `c` | c*, the 95th percentile over replicates of the largest `\|d*_r - d\| / SE` over the version's pairs; pairs with SE 0 are left out |
| `low`, `high` | `d - c* SE` and `d + c* SE`: 95% intervals that hold for all pairs of the version at once |
| `seed values`, `seed rule` | the difference on each score column; the rule holds when every value has the sign of the first. With one column per model it is `null` and not applied |
| `separated` | 1 or -1 (the sign of the difference) when the interval excludes 0 and the seed rule holds; otherwise 0 |
| `identical` | the difference is 0 with SE 0 |
| `MDD` | `2.80 SE`: the difference a two-sided 5% test of this pair alone detects with 80% power |
| `MDD_sim` | `(c* + 0.84) SE`: the same within the version's simultaneous intervals |
| `at sizes` | `MDD` and `MDD_sim` at each planned test size `n'`, counted in groups, scaled by `sqrt(G / n')` |

`top`, with `--top`, holds the `shares`, the `cost` and each model's `values` at the shares, in their order. The value at share `s` is `(1/n) Σ_i a_i Γ_i - cost × s`, the budget value of Section 8 (H5) less the cost: `Γ_i` are the scores of V6 and V11, and `a_i` is 1 for the first `s n` rows by the model's first score column and 0 for the others, the row or tie block at the cut entering in proportion; each replicate recomputes it on its rows. Each row's weight times its score is summed in the order of the rows in the data, so models that treat the same rows at a share, as all do at share 1, have the same value, and their pairs are identical. `c` and `pairs` are those of one family over every pair at every share, the pairs of the first share first, each with its `share` and the fields above.

The top level also gives the number of rows, treated rows and groups, the models, the number of score columns, replicates and seed, whether outcome predictions and treatment probabilities were given, and the versions of uplift-compare, numpy, pandas and, with the extra, causalml and scikit-uplift.

## What the intervals cover

They cover the sampling of the test rows with the models fixed: what another test set from the same population would give. They do not cover retraining; the seed rule checks the sign of each difference over the training seeds given, and nothing more. Rows that are not independent of each other, such as repeated customers, should share a group. Section 5.5 cites the half-sample bootstrap for RATE (Yadlowsky et al., Lemma 4); for the other versions it rests on analogy (Section 13) and on the simulation checks below.

## Checks

- Equality with the study: [`study_tests/test_study.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/study_tests/test_study.py) runs `uplift_ranking.results.unit_outputs` and `compare()` on three synthetic cases (heavy ties; no ties with 20% of rows treated; repeated feature rows) and requires equal values of the 14 versions, of c*, the standard errors, intervals, separations and identical pairs of the eight families, and of the median, smallest and largest MDD. CI runs it in the study's locked environment. Four deliberate errors in the copy each made it fail: groups numbered by sorted label instead of first row, another replicate key, pairs taken as b - a, and another key for V4's permutation.
- Definitions: [`tests/test_definitions.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/tests/test_definitions.py) checks every statistic, on all rows and on half-samples, without and with a propensity, for an outcome of 0 or 1 and a real-valued one, against the definitions written row by row, and the four causalml versions of a real-valued outcome against causalml's computation written out.
- Simulation ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D005, with its bands committed before the runs; results in [`simulation/record.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/record.json), from Linux with numpy 2.5.5). Each of 400 synthetic trials has 4,000 rows. (a) With four models that score pure noise and 500 replicates, at least one of the six pairs was separated in 5.25% of the trials under V3 and under V6, within the band of 2.2% to 7.8%; the other versions, which have no band, gave 3.0% (V5) to 7.5% (V11). (b) With four models that score the effect with more or less noise, or a feature unrelated to it, and 200 replicates, the mean standard error divided by the standard deviation of the difference over the trials lay between 0.96 and 1.08 for all 6 pairs under all 8 versions, within the band of 0.85 to 1.15.
- Top shares ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D017, with its band committed before the run; results in [`simulation/top.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/top.json)). Each of 1,000 synthetic trials has 4,000 rows and three models: the true effect plus noise of SD 0.02, the same with noise of SD 0.10, and a feature that drives the outcome but not the effect, with noise. The scores of V6 and V11 use the trial's true mu0 and mu1, and every row's propensity is the trial's treated share. With 500 replicates and the shares 0.1, 0.3 and 0.5, the simultaneous intervals covered all nine true differences in 94.6% of the trials, within the band of 93% to 97%, and each difference's interval covered it in 98.6% to 99.7%. The intervals hold for the family of nine differences at once, so the band applies to the family, and a single interval covers its difference more often than 95%. The true values come from 10,000,000 rows of the same process.
- Real-valued outcome ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D020, with its band committed before the run; results in [`simulation/margin-rerun.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/margin-rerun.json), from Linux with numpy 2.5.5). Each of 1,000 synthetic trials has 10,000 rows, three models with known true differences and a skewed margin as the outcome: 0 in about 64% of the rows, and lognormal less a coupon of 5 on a treated purchase in the others. With 500 replicates, the simultaneous intervals covered every true difference in 92.9% of the trials under V6 and 92.7% under V10, below the registered band of 93% to 97%, and in 93.2% to 94.9% under the other versions and at the top shares; under the versions the mean standard error was 0.95 to 0.99 times the standard deviation of the difference over the trials. A first run gave V6, V11 and the top shares the models' scores as outcome predictions in place of the expected margins, and D020 reports every run. A second check (D023, results in [`simulation/heavy.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/heavy.json)) ran 1,000 trials of this margin and 1,000 with a heavier tail: the intervals covered every true difference in 93.7% to 95.6% of the trials in each of its 14 families, within the band. A critical value from normal draws with the correlation of the replicates covered 94.3% to 96.7%, and less often than c* under V3 and V4 with the heavier tail (94.8% against 94.9%), so under the rule committed before that run c* stays.
- Treated share ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D014). [`tests/test_compare.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/tests/test_compare.py) runs a trial of 200,000 rows in two strata treated with probabilities 0.2 and 0.8 at seeds 1 and 2: without a propensity `compare()` stops, and with the true propensity no version separates a model that scores the stratum from one that scores noise. It also stops on 5% of rows treated with probability 0.9 whose distinct scores rank above a tie of the other rows, at seeds 1 to 3, and on 20 groups whose higher-scored half is treated. In 1,680 runs with 2 to 8 models, 40 for each number of models on each of six kinds of data in which every row had the same probability of treatment, the test stopped 10 runs at its threshold, 18 at 0.01 and 2 at 0.001 divided by the number of models ([`simulation/shares.py`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/shares.py), results in [`simulation/shares.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/simulation/shares.json)). The kinds are that trial with probability 0.5 in both strata, data with the rows, resampling groups, treated shares and tied scores of the study's three test sets, and 100,000 rows in 20 or 40 groups treated as a whole.

## Run time

Measured on Linux (WSL2 on an Intel Core Ultra 7 256V, Python 3.14.6, numpy 2.5.5, without the `libraries` extra) with the machine reserved for these runs: five models with one score column each, 200 replicates, every row its own group, one thread per process ([`timing/record.json`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/timing/record.json)). The third column is the wall time of the replicates divided by replicates × models × millions of rows; it grows with the number of rows. The whole run also counts starting Python and generating the data.

| Rows | Processes | Seconds per replicate per model per million rows | Whole run (s) | Outside the replicates (s) | Peak memory of the largest process (MiB) |
|---:|---:|---:|---:|---:|---:|
| 100,000 | 1 | 0.083 | 8.8 | 0.26 | 174 |
| 100,000 | 4 | 0.026 | 3.0 | 0.23 | 174 |
| 1,000,000 | 1 | 0.120 | 123 | 3.2 | 1,047 |
| 1,000,000 | 4 | 0.054 | 57 | 3.0 | 1,047 |
| 4,200,000 | 1 | 0.146 | 630 | 16.3 | 4,118 |
| 4,200,000 | 4 | 0.071 | 319 | 17.6 | 4,118 |

The table was measured with forked workers at commit 0825e0d. The replicates take over 90% of the time spent in `compare()`. The test of the treated share, added after these runs, takes about 1.4 seconds per model at 4,200,000 rows outside the replicates (on another Linux machine). Each replicate does the same work, so the default 2,000 replicates take ten times as long in that part: at 4,200,000 rows about 102 minutes in one process and 50 in four. Worker processes add their own memory to that of the largest process. They now start from a fork server: `compare()` first writes the ranked scores to files in Python's temporary directory (`TMPDIR`), 114 MiB per model per million rows (137 with a propensity), which the workers map and share, and removes them when the call returns or raises; a process killed by a signal leaves them there, in a directory whose name starts with `uplift-compare-`. At 1,000,000 rows, three models and four processes, the summed PSS peak of the calling process and its workers is 1,502 MiB ([`DECISIONS.md`](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md) D019), and writing the files took 0.16 seconds. On the example of 20,000 rows, a call with four workers and four replicates takes 0.16 seconds, 0.06 more than with forked workers, and the first call in a process 0.5 seconds more to start the fork server.

After a first batch of the replicates, 1% of them and at least one per process, the command prints to standard error the time the others are expected to take, such as `2,000 replicates: about 18 s left, from the time of the first 20`; standard output is unchanged. From Python, `compare()` gives that line to the logger `uplift_compare` at level INFO.

## Limits

- On Windows replicates run in one process: Windows has no fork server.
- numpy's random generator does not promise the same stream across numpy versions, so c*, the standard errors, and V4 and the causalml versions on tied scores can differ between numpy versions by Monte Carlo error.
- The code is a copy: a later change to the study is not carried over, and the equality test is run only at the study's locked package versions.
- The `libraries` versions are point values on the first score column.
