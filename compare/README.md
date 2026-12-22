# uplift-compare

Decides between uplift models on one randomised test set. It is for teams that score people, treat some of them, and must say from their own test:

- which of two models ranks people better
- how many people are worth treating at a given cost
- how small a difference the test set can find

It reads a CSV file with the treatment, the outcome and each model's scores. Each answer is a difference with a 95% interval, and the intervals of a table hold for all its rows at once. The code is copied from a pre-registered [study](https://github.com/sHyanorn/uplift-checks/blob/main/README.md), and a test requires the two to give equal values.

## Install

```
pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks#subdirectory=compare"
```

This installs main, and this page describes version 0.3.0. [Releases](https://github.com/sHyanorn/uplift-checks/releases) from 0.3.0 on are on PyPI too. The package needs Python 3.11 or later, numpy and pandas.

## Compare models

```
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --primary V3 --size 1000000
```

The first command writes a synthetic trial of 20,000 rows in which A scores the true effect with a little noise, B with more noise, and C something unrelated to the effect. The second prints (Linux, numpy 2.5.5):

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

| Column | Meaning |
|---|---|
| `difference` | V3 of the first model minus V3 of the second. V3 is the area between a model's Qini curve and that of ranking at random: 0 is no better than random, larger is better |
| `SE` | its standard error |
| `low`, `high` | its 95% interval, which holds for the three pairs at once |
| `separated` | the verdict. `a > b` or `a < b`: the interval excludes 0 and the seeds agree. `no`: the data do not tell the two apart, which does not show that they are equal. `few`: [too few outcomes](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md#a-small-control-group) for a verdict |
| `seed rule` | `holds` when every score column, one per training seed, gives the difference the same sign |
| `MDD` | the smallest difference that a test of this pair alone finds in 80% of test sets |
| `MDD_sim` | the same for the intervals of this table |
| `MDD at 1,000,000` | the MDD on a planned test set of `--size` rows |

A ranks better than B by 0.0027 [0.0007, 0.0046]. A test of the two alone finds a difference of 0.0024, and one of 0.00034 on a million rows.

`--primary` names the statistic, one of [eight versions](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#versions). Choose it before you see the results: with four models that score noise, some pair was separated under at least one version in 10.5% of 400 simulated trials, against 3.0% to 7.5% under each alone. If no version was named before the run, read V3 ([D024](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).

Your file has a header row and one row per person:

| Option | Column |
|---|---|
| `--treatment` | 0 or 1 in every row |
| `--outcome` | 0 or 1 in every row, or [any number](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#real-valued-outcomes), such as a margin or spend |
| `--model NAME=COL[,COL...]` | the model's scores, larger for those to treat first, in one column per training seed. Values and intervals use the first column; the others serve the seed rule only |
| `--mu0`, `--mu1` | optional: the outcome predicted without and with treatment by models fitted on other data, which can narrow the intervals of `--top` |
| `--group` | needed when rows depend on each other: a label they share, such as the customer of several visits |
| `--propensity` | needed when the design used unequal probabilities: each row's probability of treatment |

## How many to treat

Name shares with `--top` and the cost of treating one person with `--cost`, in units of the outcome. With `--mu0 mu0 --mu1 mu1 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1` added to the command above, treating a person costs what 0.1 purchases earn, and the last table begins with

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

- Treat about half: per person of the test set and after the cost, the top half by A's scores earns 0.040 [0.026, 0.054] more than treating nobody and 0.032 [0.019, 0.046] more than treating everybody. Against nobody that is 39.9 purchases per 1,000 people, with the interval [26.2, 53.6].
- The shares 0.3, 0.7 and 0.9 also beat both. No interval compares two shares, so the table does not say that 0.5 is better than its neighbours.
- At 0.1 the interval against everybody is [-0.014, 0.022]: the data do not tell a tenth from everybody.
- Act on a share only if its row against nobody says `a > b`. In 1,000 simulated trials in which the treatment did nothing and cost money, the largest of 15 values was above 0 in 70.0% for revenue and 20.8% for visits, and some interval lay on the wrong side of 0 in 0.6% and 0.0%.

The intervals hold for every model, share and comparison at once, since you choose after seeing all of them ([D025](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)), except where few outcomes decide a row.

## A small control group

A verdict needs outcomes in both groups, and when most people are treated the control group has few. An outcome is a row whose value differs from the most common one of its group, such as a purchase. Those inside a share decide its difference from nobody, those outside it its difference from everybody, those of the people whom only one of two models treats the difference between the two, and those of the whole file the first table.

When fewer than 20 outcomes of either group decide a difference, the verdict is `few`, and a note under the table names the difference, whose interval can be too narrow. In simulated trials with 50% to 95% of the people treated, verdicts without this rule were wrong in up to 33.7% of the trials for purchases and 49.5% for skewed amounts, and with it in at most 6.6% and 11.5%. For skewed amounts an interval without a note can be too narrow too. A larger control group brings more verdicts.

The count needs a common value. Without one, as for a profit with cents in every row, `few` says nothing: give the rows without an order the same value, or read the intervals as too narrow when the control group is small.

## Limits

- The intervals cover the sampling of the test rows. They do not cover retraining; the seed rule checks the sign of each difference over the score columns.
- Without `--propensity` the command stops when the treated share differs between the deciles of a score. It cannot see unequal probabilities that are unrelated to the scores, and the rows against nobody and everybody are then wrong.
- When a few rows hold most of the outcome's total, the values describe those rows. Look at the largest outcomes first.
- Apart from the trials with few outcomes, the simulated trials had at least 4,000 rows, every row its own group and one probability of treatment, and the intervals of a table covered every true difference in 92.7% to 96.1% of them, lowest under V10 and V6 with a skewed amount ([checks](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)). With very unequal probabilities they can be too narrow, for purchases as for amounts, and `few` does not show it.
- At 1,000,000 rows and two models under V3 the command takes about 7 minutes in one process. After the first 1% it prints the time left.

## More

- [Is a model better than random?](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#better-than-random) Compare it with a column of one constant value.
- [Fail a build when the new model is worse](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#in-a-pipeline): the command exits with 0 also then.
- [Reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md): every option and output field, the Python call, the definitions, the simulation checks and run times
- [Changelog](https://github.com/sHyanorn/uplift-checks/blob/main/compare/CHANGELOG.md) and [decisions](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)
