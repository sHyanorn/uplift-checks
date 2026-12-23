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

V3: simultaneous 95% intervals over 3 pairs, low = difference - 2.331 SE, high = difference + 2.299 SE
pair   difference         SE        low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - B    0.002682  0.0008665  0.0006626  0.004674      a > b      holds  0.002441  0.002747         0.0003452
A - C      0.0112   0.001381   0.007985   0.01438      a > b      holds  0.003866  0.004379         0.0005467
B - C    0.008521   0.001383   0.005298    0.0117      a > b      holds   0.00391  0.004386         0.0005529
```

| Column | Meaning |
|---|---|
| `difference` | V3 of the first model minus V3 of the second. V3 is the area between a model's Qini curve and that of ranking at random: 0 is no better than random, larger is better |
| `SE` | its standard error |
| `low`, `high` | its 95% interval, which holds for the three pairs at once |
| `separated` | the verdict. `a > b` or `a < b`: the interval excludes 0 and the seeds agree. `no`: the data do not tell the two apart, which does not show that they are equal. `few`: [too few or too uneven outcomes](https://github.com/sHyanorn/uplift-checks/blob/main/compare/README.md#a-small-control-group) for a verdict |
| `seed rule` | `holds` when every score column, one per training seed, gives the difference the same sign |
| `MDD` | the smallest difference that a test of this pair alone finds in 80% of test sets |
| `MDD_sim` | the same for the intervals of this table |
| `MDD at 1,000,000` | the MDD on a planned test set of `--size` rows |

A ranks better than B by 0.0027 [0.0007, 0.0047]. A test of the two alone finds a difference of 0.0024, and one of 0.00035 on a million rows.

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
Treating each model's top share against treating nobody, worth 0 per row, and everybody, worth 0.007642: simultaneous 95% intervals over 30 differences, low = difference - 3.007 SE, high = difference + 2.987 SE
pair           share  difference        SE        low      high  separated  seed rule       MDD   MDD_sim  MDD at 1,000,000
A - nobody       0.1     0.01155  0.002066   0.005341   0.01773      a > b      holds  0.005792  0.007948         0.0008191
A - nobody       0.3     0.02707  0.003516     0.0165   0.03758      a > b      holds  0.009819   0.01353          0.001389
A - nobody       0.5      0.0399  0.004511    0.02634   0.05338      a > b      holds   0.01257   0.01735          0.001778
A - nobody       0.7     0.03159  0.005273    0.01574   0.04735      a > b      holds   0.01473   0.02029          0.002084
A - nobody       0.9     0.01872  0.005937  0.0008665   0.03646      a > b      holds   0.01665   0.02284          0.002355
A - everybody    0.1    0.003911  0.005901   -0.01383   0.02154         no      holds   0.01647    0.0227           0.00233
A - everybody    0.3     0.01943   0.00518   0.003855   0.03491      a > b      holds   0.01467   0.01993          0.002075
A - everybody    0.5     0.03226  0.004326    0.01925   0.04518      a > b      holds   0.01224   0.01664          0.001731
A - everybody    0.7     0.02395  0.003341     0.0139   0.03393      a > b      holds  0.009411   0.01285          0.001331
A - everybody    0.9     0.01108  0.001908   0.005342   0.01678      a > b      holds  0.005352  0.007338         0.0007569
...
```

- Treat about half: per person of the test set and after the cost, the top half by A's scores earns 0.040 [0.026, 0.053] more than treating nobody and 0.032 [0.019, 0.045] more than treating everybody. Against nobody that is 39.9 purchases per 1,000 people, with the interval [26.3, 53.4].
- The shares 0.3, 0.7 and 0.9 also beat both. No interval compares two shares, so the table does not say that 0.5 is better than its neighbours.
- At 0.1 the interval against everybody is [-0.014, 0.022]: the data do not tell a tenth from everybody.
- Act on a share only if its row against nobody says `a > b`. In 1,000 simulated trials in which the treatment did nothing and cost money, the largest of 15 values was above 0 in 70.0% for revenue and 20.8% for visits, and some interval lay on the wrong side of 0 in 0.6% and 0.0%.

The intervals hold for every model, share and comparison at once, since you choose after seeing all of them ([D025](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)), except in a row that is `few`.

## A small control group

`few` means that the outcomes behind a row are too few or too uneven for a verdict. When most people are treated, the control group holds few purchases, and by chance almost none or one very large amount. The interval then misses the truth on one side more often than it says. Above twice as often the verdict is `few`, and a note under the table names the row with [the number](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#few-outcomes). The same holds for a small treated group.

In simulated trials some verdict of a table was wrong in up to 50.7% of the trials without this rule and in up to 6.7% with it. More rows bring more verdicts, and so does a larger small group. With revenue and a small control group, cap each amount at a value fixed before the test: a cap at three times the mean purchase left 23% of the right verdicts in place of 0.3%. The values are then those of capped amounts.

## Limits

- The intervals cover the sampling of the test rows. They do not cover retraining; the seed rule checks the sign of each difference over the score columns.
- Without `--propensity` the command stops when the treated share differs between the deciles of a score. It cannot see unequal probabilities that are unrelated to the scores, and the rows against nobody and everybody are then wrong.
- When a few rows hold most of the outcome's total, the values describe those rows. Look at the largest outcomes first.
- Apart from the trials for `few`, the simulated trials had at least 4,000 rows, every row its own group and one probability of treatment, and the intervals of a table covered every true difference in 92.7% to 96.1% of them, lowest under V10 and V6 with a skewed amount ([checks](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#checks)).
- At 1,000,000 rows and two models under V3 the command takes about 7 minutes in one process. After the first 1% it prints the time left.

## More

- [Is a model better than random?](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#better-than-random) Compare it with a column of one constant value.
- [Fail a build when the new model is worse](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#in-a-pipeline): the command exits with 0 also then.
- [Reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md): every option and output field, the Python call, the definitions, the simulation checks and run times
- [Changelog](https://github.com/sHyanorn/uplift-checks/blob/main/compare/CHANGELOG.md) and [decisions](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)
