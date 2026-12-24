# uplift-compare

Says from one randomised test which of several uplift models ranks people better, how many people to treat at a given cost, and what a larger test would find. It reads a CSV file with the treatment, the outcome and each model's scores. Install it with `pip install uplift-compare` and try it on an example:

```
python -m uplift_compare.example example.csv
uplift-compare example.csv --treatment w --outcome y --model A=a0,a1,a2 --model B=b0,b1,b2 --model C=c0,c1,c2 --mu0 mu0 --mu1 mu1 --primary V3 --top 0.1 --top 0.3 --top 0.5 --top 0.7 --top 0.9 --cost 0.1
```

The first command writes a synthetic test of 20,000 people in which A scores the true effect best. Treating a person costs what 0.1 purchases earn. The second ends with the answer (Linux, numpy 2.5.5):

```
...
Answer (gains per 1,000 people, treated or not, in units of y, less the cost of treating; 95% intervals)
Model: A ranks people better than B and C (V3).
Everybody: the test does not say whether treating everybody pays: 7.64 [-11.1, 26.3].
Share: treat the top 50% by A. It earns 39.9 [26.3, 53.4] more than treating nobody, and 32.3 [19.2, 45.2] more than treating everybody.
The top 10%, 30%, 70% and 90% by A pay too, and no row says which share is best.
```

- `Model` compares the models by V3, the area between a model's Qini curve and that of ranking at random: 0 is no better than random, and larger is better.
- `Everybody` and `Share` say whom it pays to treat and what that earns, with a 95% interval. The intervals of a table hold for all its rows at once, since you choose after seeing all of them ([D025](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).
- When the test does not tell two things apart, it does not show that they are equal.

Every number in the answer stands in the tables above it, which begin with

```
...
Models by V3: 95% intervals that hold for all 3 differences at once
pair   difference       low     high  separated
A - B     0.00268  0.000663  0.00467      a > b
A - C      0.0112   0.00798   0.0144      a > b
B - C     0.00852    0.0053   0.0117      a > b

Top shares, per 1,000 people, less 100 per 1,000 treated: 95% intervals that hold for all 31 differences at once
plan       share  vs nobody    low  high  separated  vs everybody    low  high  separated
everybody      1       7.64  -11.1  26.3         no
A            0.1       11.6   5.33  17.7      a > b          3.91  -13.9  21.5         no
A            0.3       27.1   16.5  37.6      a > b          19.4   3.84  34.9      a > b
A            0.5       39.9   26.3  53.4      a > b          32.3   19.2  45.2      a > b
...
```

`separated` is the verdict on a difference: `a > b` or `a < b` when its interval excludes 0, and otherwise `no`.

## Which share to treat

The answer names the share with the largest estimate among those that are `a > b` against nobody, or everybody if the rows show that everybody earns more ([every case](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#the-answer)).

Often no share is shown to pay, and the ways on are a larger test or the share with the largest estimate. In simulated tests of 20,000 people as undecided, that share earned 77% to 91% of the best plan's gain where the treatment had an effect, and lost up to 23% of the cost of treating everybody where it had none.

## How large the next test must be

`--size 100000` adds to each row `MDD_sim at 100,000`, the difference that 80% of tests of 100,000 people with the same treated share find. Raise the size until this is no larger than the smallest difference worth acting on. Do not plan for the one you measured: the largest of many estimates is too high on average.

Take more people if the outcome is a skewed amount. Of 12 rows in simulated tests planned for 80%, 11 were found in 75% to 88% of the cases, and one, on revenue, in 68% ([D032](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).

## Your file

A header row and one row per person:

| Option | Column |
|---|---|
| `--treatment` | 0 or 1 in every row |
| `--outcome` | 0 or 1, or [any number](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#real-valued-outcomes), such as spend, in every row |
| `--model NAME=COL[,COL...]` | the model's scores, larger for those to treat first, in one column per training seed. A verdict needs the same sign in all of them |
| `--group` | the customer, when one has several rows. Without it some verdict was wrong in 24.2% of simulated tests without an effect, and with it in 10.1% |
| `--strata` | the week, campaign or country, set before anybody was treated, when each had a treated share of its own. Without it verdicts on shares were wrong in up to 56.3% of such tests, and with it in up to 4.9% |
| `--propensity` | each person's probability of treatment, when neither of these gives it |
| `--mu0`, `--mu1` | optional: the outcome predicted without and with treatment by models fitted on other data, which can narrow the intervals of `--top` |

The command stops when rows with the same scores were treated alike, as those of one customer are, and when the treated share follows a score. A note names a column, such as the week, between whose values the treated share differs by 10 points or more.

`--primary` names the statistic, one of [eight versions](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#versions). Choose it before you see the results: with models that score noise, some pair was separated under at least one version in 10.5% of simulated trials, against 3.0% to 7.5% under each alone. If no version was named before the run, read V3 ([D024](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).

## Limits

- The intervals cover the sampling of the test rows and not retraining.
- In 96 kinds of simulated tests some verdict of a table was wrong in up to 7.2% of the trials, and half of the tables in at most 4.5%. With 80% to 95% treated few verdicts are possible: more people in the smaller group bring more.
- When the treatment changes the shape of the amounts and leaves their mean, verdicts on shares are wrong more often: in 6.7% to 23.8% of the trials.
- When a few rows hold most of the outcome's total, the values describe those rows. Look at the largest outcomes first.
- Other differences in the probability of treatment stay unseen, such as smaller ones or ones over weeks that the file lacks. Verdicts on shares can then be wrong: name `--strata` or `--propensity`.
- At 1,000,000 rows and two models under V3 it takes about 7 minutes in one process.

## More

- `--details` prints every row with all its numbers, and `--json` the full result.
- [Is a model better than random?](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#better-than-random) Compare it with a column of one constant value.
- [Fail a build when the new model is worse](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#in-a-pipeline): the command exits with 0 also then.
- [Reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md): every option and output field, the Python call, the definitions and the checks. The statistics are those of a pre-registered [study](https://github.com/sHyanorn/uplift-checks/blob/main/README.md).
- [Changelog](https://github.com/sHyanorn/uplift-checks/blob/main/compare/CHANGELOG.md) and [decisions](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md). This page describes version 0.5.0 (Python 3.11 or later).
