# uplift-compare

Compares uplift models on one randomised test set. It reads a CSV file with the treatment, the outcome and each model's scores, and answers four questions:

- Which model ranks people better, and is the difference larger than chance?
- How many people are worth treating at a given cost?
- Is a model better than ranking at random?
- How small a difference can this test set find?

Each answer is a difference with a 95% interval, and the intervals of a table hold for all its rows at once. The treatment is 0 or 1. The outcome is 0 or 1, or a number such as the amount each person spent.

The code is copied from a pre-registered study of [how uplift models are compared](https://github.com/sHyanorn/uplift-checks/blob/main/README.md), and a test requires the two to give equal values.

## Install

```
pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"
```

The package is not on PyPI yet, so this installs main. It needs Python 3.11 or later, numpy and pandas.

## Compare models

```
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --primary V3 --size 1000000
```

The first command writes a synthetic randomised trial of 20,000 rows. Model A scores the true effect plus a little noise, B the true effect plus more noise, and C a feature that drives the outcome and has no bearing on the effect. Each model has three score columns, as if trained with three seeds. The second command prints (Linux, numpy 2.5.5):

```
20000 rows, 9972 treated, 20000 resampling groups, 2000 replicates, seed 0; V6 and V11 use IPW scores (no mu0, mu1)

model         V3
A         0.0103
B        0.00762
C     -0.0009019

V3: simultaneous 95% intervals over 3 pairs, c* = 2.260
pair   difference         SE        low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - B    0.002682  0.0008665  0.0007235  0.004641      a > b      holds  0.002426  0.002686         0.0003431
A - C      0.0112   0.001381   0.008082   0.01433      a > b      holds  0.003867  0.004282         0.0005469
B - C    0.008521   0.001383   0.005395   0.01165      a > b      holds  0.003873  0.004289         0.0005477
```

V3 is the area between a model's Qini curve and the line of ranking at random, so 0 is no better than random and larger is better.

- A ranks better than B: the difference is 0.0027 with the interval [0.0007, 0.0046], which excludes 0, and the three seeds agree on its sign. The column `separated` says `a > b`.
- `no` in that column means that the data do not tell the two models apart. It does not show that they are equal.
- `MDD` is the smallest detectable difference. A test of A and B alone finds a difference of 0.0024 in 80% of test sets, the intervals of this table one of 0.0027 (`MDD_sim`), and a test of A and B on a planned million rows one of 0.00034.

Choose the version before you see the results. `--primary` names it, one of eight versions of the Qini, uplift and RATE statistics that the [reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#versions) defines. Without it the command prints all eight, and picking the one that separates your models raises the error: with four models that score noise, some pair was separated in 10.5% of 400 simulated trials under at least one version, against 3.0% to 7.5% under each alone. If no version was named before the run, read V3 ([D024](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).

Your own file has a header row and one row per person in the test set:

| Option | Column |
|---|---|
| `--treatment` | 0 or 1 in every row |
| `--outcome` | 0 or 1 in every row, or [any number](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#real-valued-outcomes), such as a margin or spend |
| `--model NAME=COL[,COL...]` | the model's scores, larger for those to treat first; one column per training seed, or a single one. Values and intervals use the first column; the others serve the seed rule only |
| `--mu0`, `--mu1` | optional: the outcome predicted without and with treatment, by models fitted on other data; good ones narrow the intervals of `--top` |
| `--group` | optional: a label shared by rows that belong together, such as the visits of one customer |
| `--propensity` | optional: each row's probability of treatment, needed when it differs between rows |

`--json` prints everything as JSON, `--processes 4` uses four processes on Linux and macOS, and `uplift-compare --help` lists the other options. In Python, `compare()` takes the same input as a pandas DataFrame and returns the dict that `--json` prints:

```python
import pandas as pd
from uplift_compare import compare

out = compare(pd.read_csv("example.csv"), "w", "y", {"A": ["a0", "a1", "a2"], "B": ["b0", "b1", "b2"]},
              primary="V3", sizes=[1_000_000])
```

## How many to treat

Name some shares with `--top` and what treating one person costs with `--cost`, in units of the outcome. Here the outcome is a purchase, and treating a person costs what 0.1 purchases earn. With `--mu0 mu0 --mu1 mu1 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1` added to the command above, the last table begins with

```
...
Treating each model's top share against treating nobody, worth 0 per row, and everybody, worth 0.007642: simultaneous 95% intervals over 30 differences, c* = 3.089
pair           share  difference        SE        low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - nobody       0.1     0.01155  0.002063    0.00518   0.01793      a > b      holds  0.005777  0.008106          0.000817
A - nobody       0.3     0.02707  0.003422     0.0165   0.03764      a > b      holds  0.009582   0.01344          0.001355
A - nobody       0.5      0.0399   0.00444    0.02619   0.05361      a > b      holds   0.01243   0.01744          0.001758
A - nobody       0.7     0.03159  0.005162    0.01565   0.04754      a > b      holds   0.01445   0.02028          0.002044
A - nobody       0.9     0.01872  0.005776  0.0008801   0.03656      a > b      holds   0.01617   0.02269          0.002287
A - everybody    0.1    0.003911  0.005813   -0.01404   0.02187         no      holds   0.01628   0.02284          0.002302
A - everybody    0.3     0.01943   0.00514   0.003554   0.03531      a > b      holds   0.01439   0.02019          0.002035
A - everybody    0.5     0.03226  0.004352    0.01881    0.0457      a > b      holds   0.01219    0.0171          0.001723
A - everybody    0.7     0.02395  0.003381    0.01351   0.03439      a > b      holds  0.009467   0.01328          0.001339
A - everybody    0.9     0.01108  0.001964   0.005012   0.01714      a > b      holds  0.005499  0.007716         0.0007777
...
```

The row `A - nobody` at 0.5 is the gain per person of the test set from treating the half that A scores highest, after the cost, and `A - everybody` at 0.5 is what this gains over treating everybody.

- Treat about half: the top half by A's scores earns 0.040 [0.026, 0.054] more than treating nobody and 0.032 [0.019, 0.046] more than treating everybody. Against nobody that is 39.9 purchases per 1,000 people after the cost, with the interval [26.2, 53.6].
- The shares 0.3, 0.7 and 0.9 also beat both, and the table has no intervals between two shares, so it does not say that 0.5 is better than its neighbours.
- At 0.1 the interval against everybody is [-0.014, 0.022]: the data do not say whether treating a tenth is better or worse than treating everybody.
- When fewer than 20 rows with an outcome other than 0 decide a difference, those inside the share against nobody and those outside it against everybody, a note under the table names it, because its interval can be too narrow: with about 5 such rows the intervals covered the true differences in 88.0% of simulated trials for purchases and 74.7% for skewed amounts, and with about 20 in 93.7% and 91.7%.
- Act on a share only if its row against nobody says `a > b`. In 1,000 simulated trials in which the treatment did nothing and each treated person cost money, the largest value among five shares of three models was above 0 in 70.0% with revenue as the outcome and 20.8% with a visit, and some interval lay on the wrong side of 0 in 0.6% and 0.0%.

The intervals hold for every model, every share and both comparisons at once, because the choice is made after seeing all of them ([D025](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)). Add `--top 1` to see whether treating everybody is better than treating nobody. The tables before this one give each model's value at each share and the differences between models there.

## Better than random

Add a column of one constant value, such as 0 in every row, as a second model: it ranks everybody alike, and its V3 is 0 with a standard error of 0. The example file has one, `constant`, so

```
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model C=c0,c1,c2 --model random=constant,constant,constant --primary V3
```

prints, in part,

```
...
model          V3
A          0.0103
C      -0.0009019
random          0

V3: simultaneous 95% intervals over 3 pairs, c* = 2.254
pair        difference         SE        low      high  separated  seed rule       MDD   MDD_sim
A - C           0.0112   0.001381   0.008091   0.01432      a > b      holds  0.003867  0.004273
A - random      0.0103  0.0009735   0.008107    0.0125      a > b      holds  0.002726  0.003012
C - random  -0.0009019  0.0009549  -0.003054  0.001251         no      holds  0.002674  0.002955
```

A is better than random and C is not shown to be. Read V3 for this question: V4 orders tied rows by a random permutation, so a constant column gets a value other than 0.

## In a pipeline

The command exits with 0 whenever it could make the comparison, also when the new model is worse (`a < b`), and with 2 on bad input. To fail a build when the new model is worse, test `separated` in Python:

```python
import sys
import pandas as pd
from uplift_compare import compare

models = {"old": ["b0", "b1", "b2"], "new": ["c0", "c1", "c2"]}
out = compare(pd.read_csv("example.csv"), "w", "y", models, primary="V3")
pair = out["families"]["V3"]["pairs"][0]
print(f"old - new: {pair['difference']:.4f} [{pair['low']:.4f}, {pair['high']:.4f}], MDD {pair['MDD']:.4f}")
sys.exit(1 if pair["separated"] == 1 else 0)
```

With C as the new model this exits with 1, and with A it exits with 0. Read the MDD next to every pass: it is the loss that this check finds in 80% of test sets, and a smaller one often goes unfound. If the MDD is larger than the loss you would mind, the test set is too small for the check, and `sizes` gives the MDD at a larger one.

## Limits

- The intervals cover the sampling of the test rows with the models fixed. They do not cover retraining: with several score columns the seed rule checks that every seed gives the difference the same sign, and nothing more.
- Rows that depend on each other, such as repeated visits of one customer, need `--group`.
- Without `--propensity` every row is taken to have had the same probability of treatment. The command stops when the treated share differs between the deciles of a model's score. It cannot see a difference in probability that is unrelated to the scores, and the rows against nobody and everybody are then wrong, so a design with unequal probabilities needs `--propensity`.
- When a few rows hold most of the outcome's total, the values describe those rows. Look at the largest outcomes first.
- Apart from the trials with few outcomes above, the simulated trials had at least 4,000 rows, every row its own group and one probability of treatment, and the simultaneous 95% intervals of a table covered every true difference in 92.7% to 96.1% of them, lowest under V10 and V6 with a skewed amount as the outcome. With very unequal probabilities and a skewed amount the intervals can be too narrow ([checks](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)).
- A test set so small that a random half of it can lack treated rows, control rows or outcomes of 1 stops the command.
- Time grows with the rows: at 1,000,000 rows and two models under V3, the default 2,000 replicates take about 7 minutes in one process. After the first 1% the command prints the time left.
- The random numbers can differ between numpy versions, and with them the last digits of the intervals.

## More

- [Reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md): every option and output field, the definitions of the versions, real-valued outcomes, propensities, the simulation checks and run times
- [Changelog](https://github.com/sHyanorn/uplift-checks/blob/main/compare/CHANGELOG.md) and [decisions](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)
