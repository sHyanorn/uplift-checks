# Changelog

Notable changes to `uplift-compare`, in the form of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). A tag `vX.Y.Z` of this repository holds version X.Y.Z of the package, and its release page takes its notes from the version's section of this file.

## [Unreleased]

## [0.6.0] - 2027-01-07

**The verdicts on a share can change on the same file.** The table of the shares against nobody and everybody has new intervals. They are wrong much less often with a revenue as the outcome, and a small test gives an answer less often. The estimates stay, and so do the tables of two models and of the versions.

### If you used 0.5.0

- **Run your file again if you acted on a verdict on a share and the outcome is a revenue.** Where the treatment makes more people buy, or buy for more, and earns no more than it costs, 0.5.0 says too often that a share earns more than everybody or less than nobody. In 56 of 88 kinds of such simulated tests its table was wrong in more than 8.3% of the tests, and in up to 90.5% where many people buy for little and few for much. The new one is wrong in at most 7.2% in each of 201 kinds. In 4 others, in which the treatment changes how much the amounts spread, it is wrong in 7.5% to 13.3%, and in 4 more, in which only 2 or 3 treated people buy for much on average, in 9.4% to 16.3% (D055). With visits as the outcome few verdicts go, and some come.
- **You no longer have to set rows aside by hand.** The README of 0.5.0 says to take two kinds of rows as not shown where the treated people bought more often or spent more each, or where your 50 largest buyers bring half of the revenue. The new intervals allow for this. Two cases stay, and no interval shows them: by chance a test can treat hardly any of your largest customers, and the treatment can change how much the amounts spread. The command names the first where the file shows it, and the README says how to look for the second (D055, D056).
- **A verdict can be wrong if VIPs, new customers or another such group were treated more often than the rest.** Run your file again. 0.5.0 looked at columns with 3 to 100 values and said nothing of one with two, such as `vip`. This version names the column in the last line of the answer. If it was set before anybody was treated, name it as `--strata`. In simulated tests without an effect, in which 65 of 100 VIPs and 45 of 100 others were treated, this version's table of the shares against nobody and everybody was wrong in 18.5% to 43.0% of the tests without it and in 3.0% to 5.5% with it (D057).
- **A verdict that is now gone was not shown by the test.** It can still be true, and a larger test can show it. There is no need to undo what you did, and a reason to test again before you spend more on it. A verdict that stands needs nothing.
- **Which verdicts go.** Most of all those of small tests in which few people are treated. With 4,500 people, 20% of them treated, and a revenue that the treatment raises, 1.1% of the simulated tests have a right verdict in that table, and 5.6% with 0.5.0. Where the amounts follow a score and the treatment earns twice its cost, it is 30.1% in tests of 10,000 people in place of 82.8%. Twice as many people bring it to 78.3% (D053).
- **Which verdicts come.** With a revenue, 80% treated and a treatment that does harm the new table gives 1.5 to 8.3 times as many right ones (D053). With visits, 20,000 people and 10% of them treated, the answer names a share to treat in 72% of the tests in place of 56% (D051).

### Upgrade from 0.5.0

1. `few` in the rows against nobody and everybody again means that no outcome decides the difference or that its standard error is 0. The rule of 0.5.0, by which fewer than 3 treated people who bought gave `few`, is out: such a row now has an interval, which is wide where few people decide it (D050).
2. The intervals of that table now depend on `--cost`, as its critical values come from draws in which treating a person earns what it costs. Up to 0.5.0 a cost moved an interval and kept its width. If you try several costs, run the command for each.

### Changed

- With `--top` and an outcome other than 0 and 1 the answer begins with `Check first` when the people who bring half of the total are fewer than 10 and none of them was treated. It calls the lines on everybody and on a share in doubt. No interval, estimate or verdict changes by it. `notes` in the JSON holds the text (D056).
- The answer ends with a line that begins with "Also:" when the treated share differs by 10 points or more between the two values of a column. A flag that is written as yes or left empty counts as such a column. Ignore it for a column that the test made, such as a visit: in simulated files with a visit column the line came in most of those in which the mail raised visits by half or more and half of the people were treated. It puts no verdict in doubt, and `notes` in the JSON does not hold it. The new field `columns of two values` does, and is there only when a column is named (D057).
- The message on a treated share that follows a score names columns of two values too, and so does the one on probabilities that do not belong to the treatments. Each message that says to give `--propensity` adds "but only if each row was really drawn with it": with 0.5 in every row the command ran, and the verdicts could be wrong (D058).
- **What the command says where a reader was led in a circle or left alone** (D060). No verdict, interval or estimate changes by it.
  - Where the treated share follows a score by more than chance brings once in 1,000,000 files, the message no longer calls it chance or asks for a fixed probability. It says that the file needs the real probabilities or the column by which people were split. If the propensity column holds one value, the message on probabilities that do not fit no longer says to leave it out.
  - The line that treating everybody loses asks to check that a 1 in the treatment column means treated.
  - A named share that ends among people with the same score, 1% of all or more, says how many they are, which score they have and how many of them to treat.
  - The message on models with unequal numbers of score columns gives each number, and how to name a rule beside models with several seeds.
  - Where no share is shown to pay in a test of more than 20,000 people, the answer says that what the largest estimate earns was not simulated for a test as large.
- **The command stops on files and options that it read wrongly without a word** (D061): more cells in the first row than in the header row, a column that you name and that stands twice in the header row, `--treatment`, `--outcome`, `--mu0`, `--mu1`, `--propensity`, `--primary` or `--cost` given twice, a cost of 1 or more with an outcome of 0 and 1, and fewer than 20 `--replicates`. A later row with a cell too many and a compressed file get a sentence in place of a Python traceback, and a cell of more than 131,072 characters is read. If a file of yours now stops on its first row, its columns were read one place off, unless its first column holds the names of the rows: do not use the old result.
- The line that treating everybody loses also asks to check that a larger outcome is better. Where the answer speaks of the largest estimate and a model that ranks people worse has a larger one, it now says that it leaves this model out (D061).
- **Large files run faster.** The new draws of the treatments summed whole columns again for every 2,048 rows, which took most of the time in a file of several million rows. They now do it once. No number changes (D060).
- The README says how high the estimate of a named share ran on a real test beside the simulated ones (D059).
- An answer that calls its verdicts in doubt no longer says to stop treating everybody where that seems to lose. It says to keep what you do now and run a larger test. This also holds for the note on a treated share that differs between weeks or countries (D056).
- A run with `--top` takes a little longer at 1,000,000 rows. With two models and five shares 0.5.0 took 382 seconds and this version 409 on the same machine, 1.07 times as long, and with `--mu0` and `--mu1` 392 and 488 seconds, 1.24 times as long (D060).
- The answer's numbers for what the largest estimate earned and lost in simulated tests of 3,000, 6,000 and 10,000 people change by at most 1 point (D051).

## [0.5.0] - 2026-12-30

Version 0.5.0 ends its output with the answer in words: which model, whether treating everybody pays, which share to treat, and, if the test does not say, what each way on costs. The printed tables are half as long, and the command stops on files that gave wrong verdicts without a word. Some scripts need a change; follow the steps below.

### If you used 0.4.0

- **Run your file again if few treated people bought in it.** Version 0.4.0 can then say that a large share earns more than everybody when it does not: in four kinds of simulated tests in which no share earns more, its table of the shares was wrong in 18.0% to 36.5% of the tests. Version 0.3.0 was wrong in at most 2.5% of them. Version 0.5.0 gives `few` in place of a verdict on a share that fewer than 3 treated people who bought decide (D046).
- **Running it again does not help where the outcome is a revenue, many treated people bought and the treatment makes many more people buy.** Version 0.5.0 then gives nearly all the wrong verdicts of 0.4.0 again. In simulated tests of 6,000 people, half of them treated, in which 3% bought without treatment and 9% with it, the amounts spread widely and no share earned more, its table of the shares was wrong in 25.8% with the rule and without it. In both versions, take a row in such a test as not shown that says that a share earns more than everybody or less than nobody. With a tenth of the people treated the rule helps where few of them bought: in 5 kinds of such tests the table was wrong in 6.6% to 50.3% without it and in 5.6% to 27.5% with it, most often where the amounts spread widely. With 20,000 people and a rise from 3% to 6% it took only 1.0 to 1.5 points off (D047).
- **Nor does it help where few people bring most of the revenue, or where the treated people spend more each.** In simulated tests of 10,000 people in which many bought for little and only 5 to 20 treated people for much, the table of the shares of 0.5.0 was wrong in 37.8% to 90.5%, though no share earned more. Where the treated people bought as often as the others and spent 1.5 or 2 times as much, it was wrong in 7.5% to 17.9%. If your 50 largest buyers bring half of the revenue or more, or if each treated buyer spent clearly more, take the same two kinds of rows as not shown (D052, D054).
- **This rule takes right verdicts too, and one of the two lines set for it before the runs is not met.** In no kind of test was it to take more than a tenth of the right verdicts of that table. It does in 30 of 62, most of them with revenue. The rule was added all the same, since without it the table is wrong far more often when few treated people buy. So a verdict of 0.4.0 that is now `few` can have been right, and a test with more treated people can show it.
- A row that is `few` has no interval. The check of the intervals in 0.4.0 (D029) counts such a row as one that misses its true difference. Counted so, the table of the shares now covers every true difference in 78.4% of the simulated tests of one kind, revenue without an effect and half of the people treated, below the line of 91.4%. In those without a `few` row it is 94.8% (D046).

### What you can do now

- **Read the answer.** The last lines name the model, say whether treating everybody pays, and give the share to treat with the interval of its gain per 1,000 people, then the estimate, which is too high on average, as the named share has the largest one (D037). If no share is shown to pay, they give both ways on: a larger test, with the gain that this one can find, or the share with the largest estimate and what that came to in simulated tests of about the same size, from 3,000 people on, or of 20,000 people if the test is larger (D042). With 3,000 people it earned 63% to 86% of the best plan's gain where the treatment worked, and lost up to 38% of the cost of treating everybody where it did nothing and up to 85% where it did harm. For a smaller test they say that this was not measured. If everybody loses and no share is shown to pay, they say to stop treating everybody. They are made from the rows of the tables ([D031](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)). In Python they are `out["answer"]`.
- **Decide between everybody and nobody.** The table of the shares has a row for it, with an interval that holds together with the others (D030).
- **Test in weeks, campaigns or countries with different treated shares.** `--strata week` takes the share of each week from the rows, so nobody has to work out a probability (D034). Name a column that was set before anybody was treated: the outcome, the treatment and the scores are refused. In simulated tests without an effect whose weeks or countries had different shares, verdicts on treating a share were wrong in up to 56.3% without it and in up to 4.9% with it.
- **Hear of rows that make verdicts wrong.** The command stops when rows with the same scores were treated alike, as those of one customer are, and asks for `--group` (D033). The answer begins with what to check: rows that repeat others, and a column, such as the week, between whose values the treated share differs by 10 points or more, which puts each verdict in doubt (D036, D038). Name that column as `--strata` only if it was set before anybody was treated. In simulated files it named that column in 8,000 of 8,000 in which it set the share, and no column in 14,000 with one treated share.
- **Go from two models to the file.** The README has 22 lines of Python that train a T-learner and an S-learner, two seeds each, and write the file that the command takes (D041).

### Upgrade from 0.4.0

1. If a program reads the printed tables, add `--details`: it prints those of 0.4.0, with a last row for everybody against nobody, `few` in the rows against nobody and everybody that fewer than 3 treated people who bought decide, and the answer below them. A `few` row leaves `low`, `high`, `MDD` and `MDD_sim` blank, so a program that splits the lines at spaces then reads the wrong columns. Better, read `--json`.
2. If code picks the largest row of `top.against` with `b` equal to `nobody`, leave out the row whose `a` is `everybody`. Rows picked by position or by the name of a model are as before.
3. If code reads the interval of a row of `top.against`, read `few` first. Where it is true, `low`, `high`, `MDD` and `MDD_sim` are `null`. In 0.4.0 this was rare in these rows, and with few treated people who bought it is now common.
4. If the command now stops because rows with the same scores were treated alike, name the column that holds the customer with `--group`, or delete the copies. If each row was treated on its own, name a column with another label in every row.
5. With `--top`, rename a model called `nobody` or `everybody`; the call stops otherwise.
6. Where code matches the text of an error, match the new one: it counts the bad cells, says "empty or marked as missing, such as #N/A" of those that pandas reads as missing, and in the command it gives the row of the file, the header being row 1. `row` in the JSON still counts from 0.

### Changed

- The intervals of the shares are a little wider, as they hold for one more difference: by 3.1% with two models at one share, 0.9% with two models at three, and 0.05% with three models at five (D030).
- By default the command prints V3, or the version named with `--primary`, and the shares per 1,000 people with their intervals, and of the other versions and of two models at a share the verdicts alone. With `--size` these tables give `MDD_sim`, which holds for the intervals that they print, and `--details` still gives `MDD`. The example in the README prints 38 lines of up to 156 characters in place of 70 of up to 210.
- The README says how far to trust `MDD_sim`, whose numbers are those of 0.4.0. In simulated tests that it planned for 80%, 11 of 12 rows were found in 75% to 88% of the cases, and one, on revenue, in 68%: plan for more people when the outcome is a skewed amount (D032).
- The command reads every column of the file, to find rows that repeat others.
- **`--propensity` stops the command when the file has far more or fewer treated rows than the probabilities add up to,** in all or in a tenth of the rows by the probability or by a model's score (D040). With the treatment and the outcome the wrong way round, or the probability of being left out in place of that of being treated, it had ended in an answer without a word. If a call with `--propensity` now stops, the message says what to look at.
- The message on a treated share that follows a score asks whether the treatment and the outcome are the wrong way round, then whether customers have several rows, then for `--strata`, and only then for `--propensity`, and says that chance stops about 1 in 200 sound files.
- `--group` given twice stops the command, where the last one had been taken without a word.
- For those who parse the output: the line on standard error begins `2,000 half-samples: about` in place of `2,000 replicates: about` and names the draws that follow (D039), and the lines of the answer are for people, so take its numbers from `--json`.
- At some shares, such as 7% of 1,700 people, the first person past the cut counted as treated differently, by a rounding error. A purchase of theirs could keep a row from being `few`, and no longer does.
- The message on a missing column lists those of the file, that on a treatment with more than two groups says to compare them two by two, that on an outcome such as `$0.00` asks for a number, and that on `--top 30` gives 0.3 for 30%.

## [0.4.0] - 2026-12-23

Version 0.4.0 gives verdicts that are wrong less often on skewed amounts and profits when one group is small, and when people had unequal chances of treatment. It also gives fewer verdicts there, and on purchases when most people are treated: an interval is now wider on the side where a few outcomes could have fallen by chance. Some verdicts change, most runs take longer, and two fields of the JSON change; follow the steps below.

### What you can do now

- **Read a verdict on skewed amounts when one group is small.** With 5% to 20% or 80% to 95% of the rows treated, some verdict of a table was wrong in up to 13.0% of the simulated trials with 0.3.0, or 20.3% with heavier amounts, and now is in up to 5.8%. Verdicts on purchases are no more reliable: with 80% to 95% treated both versions were wrong in up to 6.7% and 0.4.0 gives fewer verdicts, and with half treated it is 6.1% in place of 4.7%. This holds for the tables at the top shares and for V3 ([D029](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).
- **Read a verdict on profits and with unequal probabilities.** 0.3.0 could not tell when its intervals were too narrow for an outcome that differs in every row or for `--propensity` with very different values. Its verdicts were wrong in up to 34.8% and 21.7% of the trials, and are now in up to 5.5% and 5.3%. The price is fewer right verdicts: 64% as many as with 0.3.0 on profits with 90% treated, and with probabilities of 0.5 and 0.95 46% on purchases and 40% on amounts.

### Upgrade from 0.3.0

1. Run `pip install --upgrade uplift-compare pandas`. The package now needs numpy 1.24.0 or later: with 1.23, some processors return wrong products of matrices. Without `pandas` in the command an old pandas can stay beside the new numpy, and the import stops with `numpy.dtype size changed`.
2. Expect fewer verdicts with a small control group. With 80% to 95% of the rows treated, 0.4.0 gave 83% as many right verdicts on purchases as 0.3.0 and 55% as many on skewed amounts, where 0.3.0 was wrong in up to 13.0% of the trials. With half of the rows treated these are 113% and 99%.
3. Where code reads `c`, expect two numbers in place of one: `low` is `difference - c[0] * se`, and `high` is `difference + c[1] * se`. The command prints both above a table.
4. Where code reads `outcomes`, remove it: the field is gone.
5. Where code reads `low`, `high`, `MDD` or `MDD_sim`, also those in `at sizes`, read `few` first: they are `null` when it is true, and in jq and JavaScript `null < 0.005` is true.
6. If a build stopped on `few` because the test set was small, let it stop on the MDD: `few` now marks only a difference that no outcome decides or whose standard error is 0. The [reference](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md#in-a-pipeline) has the lines.
7. Plan for more time and memory. At 1,000,000 rows and two models the default run under V3 took 426 seconds in place of 310, with a peak of 443 MiB in place of 412. With five top shares it took 574 seconds in place of 663. The new draws of the treatments come after the half-samples in one process, whatever `processes` is, so a run with workers grows the most: with 4,200,000 rows, five models, all eight versions, 200 replicates and four processes, 860 seconds in place of 363. The time left that the command prints leaves the draws out.
8. If a call stops with a message about groups, no group has rows in both arms, and the rows of one have different probabilities of treatment. Leave out the group if each row was treated on its own. A call also stops when the outcome predictions equal the outcome in every row.
9. To keep the intervals of 0.3.0, which are those of the study in `ranking/`, install `uplift-compare==0.3.0`.

### Changed

- Breaking: each end of an interval has a critical value of its own, from new draws of the treatments that leave the outcomes as they are. The two replace c*. The values of the versions, their standard errors and the seed rule stay those of the study (D029).
- Breaking: `few` no longer counts 20 outcomes (steps 5 and 6), so a verdict can rest on a handful. Where 3 purchases on average lay outside the share, some verdict on skewed amounts was wrong in 7.2% of 1,500 trials, against 0.7% with 0.3.0.
- `MDD` takes the critical value of the difference alone from the same draws, in place of 1.96.
- The standard errors at the top shares come from a formula in place of the half-samples, and differ a little from those before.
- A known weakness, which 0.3.0 has too: when the treatment changes the shape of the amounts and leaves their mean, as when more people buy less or fewer buy more, verdicts against nobody and everybody are wrong more often. With half the purchases at twice the amount it was 6.7% of 1,500 trials, against 5.4% with 0.3.0, and with most amounts smaller and a few very large 23.8%.

### Fixed

- With `--propensity` a constant added to every outcome no longer changes the value of treating everybody. The values at the top shares change a little.

## [0.3.0] - 2026-12-23

Version 0.3.0 helps decide how many people to treat, besides which uplift model ranks them better, and gives no verdict where too few outcomes decide it. Some calls that ran with 0.2.1, the last release, now stop or give another verdict; follow the steps below.

### What you can do now

- **Decide how many people to treat.** `--top 0.3 --cost 0.1` gives the value of treating each model's top 30% at a cost of 0.1 per treated person, and its difference from treating nobody and from treating everybody. The 95% intervals of these differences hold for all models, shares and both comparisons at once ([D025](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)).
- **See where the data are too few.** A difference that fewer than 20 outcomes, such as purchases, of the treated or of the control group decide is `few` in place of a verdict. In simulated trials without an effect and with 50% to 95% of the rows treated, verdicts were wrong in up to 33.7% of the trials for purchases and 49.5% for skewed amounts without this rule, and in up to 6.6% and 11.5% with it (D025).
- **Compare on margin or spend.** The outcome can be any finite number, where it had to be 0 or 1. V2* and V5 are then left out, and the output says why (D020).
- **Name one version before the run.** `--primary V3` computes and reports V3 alone; if you named none, read V3 (D024). With four models that score noise, some pair was separated under at least one of the eight versions in 10.5% of 400 simulated trials, against 3.0% to 7.5% under each alone (D016).

### Upgrade from 0.2.1

1. Run `pip install --upgrade uplift-compare`, and in a requirements file replace the git URL with `uplift-compare==0.3.0`. The package is on PyPI from this release on (D015). An earlier install of main also calls itself 0.3.0: add `--force-reinstall`.
2. If people were treated with different probabilities, name the column that holds each row's probability: `--propensity`, or `propensity` in `compare()`. Without it a call now stops when the treated share differs between the deciles of a model's score, or when there are fewer resampling groups than deciles. If it was the same for all, a column with the treated share in every row gives the values of a run without one (D014).
3. If a script calls `compare()` with `processes` above 1, run it from a file and put all its work, such as reading data, under `if __name__ == "__main__":`. Otherwise it stops with a RuntimeError, or a ValueError when read from standard input. The command needs no change (D019).
4. Where code reads `separated`, read `few` too: `separated` is 0 for such a difference, so a build that fails only on a worse model would pass (D025).
5. If you relied on the stop at an outcome other than 0 and 1, check the column first. A stray 2 now makes the outcome real-valued, and `out["families"]["V2*"]` raises a KeyError (D020).
6. Write options in full: `--t`, `--p`, `--pr` and `--pro` now fit several and stop the command.
7. Expect a line on standard error with the time left (D022), and new keys in the JSON: `few`, `outcomes`, `note` and `treatment probabilities`.

On the example in 0.2.1's README, the table and every number are as before.

### Changed

- Breaking: the test of step 2 stops a call at p below 0.005 divided by the number of models (D014).
- Breaking: worker processes start from a fork server, since a fork of a process with threads can deadlock. Each call writes 114 MiB per model per million rows, 137 with a propensity, to the temporary directory and removes it at the end (step 3, D019).
- Breaking: `few` replaces verdicts in every table. A difference with a standard error of 0 is not separated, and in a version's table `identical` needs two models that rank the rows alike (step 4, D025).
- At 1,000,000 rows and two models a replicate takes 0.57 seconds, against 0.65, and 0.20 with `--primary V3`.
- The `libraries` extra allows scikit-uplift 0.6.0 to 0.7.1, where it required 0.6.0 (D018).

### Added

- `--top` also compares every pair of models at each share (D017).
- `--propensity` weights the rows in the eight own versions. Like `--primary`, it leaves out the six of the `libraries` extra (D014, D016).
- With a skewed margin as the outcome, the intervals under V10 and V6 covered every true difference in 92.7% and 92.9% of 1,000 simulated trials, below the check's 93% (D020).
- `few` misses two cases in which intervals can be too narrow: very unequal probabilities, and an outcome without a common value (D025).
- `uplift-compare --version` prints the package's version (D021).
- [`docs/reference.md`](https://github.com/sHyanorn/uplift-checks/blob/main/compare/docs/reference.md) gives every option and output field, and Python that fails a build when the new model is worse, as the command does not.
- The example file's new column `constant`, as a second model, tests another against ranking at random.

### Fixed

- A file that is empty, is not UTF-8 or has no rows stops the command with its name and the cause, exit code 2.
- With the `libraries` extra, causalml's warnings on V12 and V13 are gone from standard error.

The tag also holds the technical report of both studies, `ranking/report.pdf`; their code, results and registrations are as in 0.2.1.

## [0.2.1] - 2026-12-17

Fixes `uplift-compare` for services that call `compare()` from several threads at once, and for installs of the `libraries` extra since scikit-learn 1.10.0. Before this release, two overlapping calls could return a wrong standard error or raise TypeError, and `uplift-compare[libraries]` failed on import with scikit-learn 1.10.0. Install with `pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks@v0.2.1#subdirectory=compare"`; see `compare/README.md`.

### Added

- `compare/README.md` gives the run time of `compare()` at three test sizes, with the records in `compare/timing/`.

### Changed

- `uplift-compare` is at version 0.2.1, and `uplift-ranking` stays at 0.1.0 (D013).

### Fixed

- Each `compare()` call keeps its own models, in one process and in forked workers. A test checks that two calls in different threads give exactly the values of the same calls run one after the other (DECISIONS.md D011).
- The `libraries` extra requires scikit-learn below 1.10, because causalml 0.18.0 cannot be imported with 1.10.0 (uber/causalml#1107). The cap will be removed when a causalml release supports scikit-learn 1.10 (D012).

Nothing under `ranking/` changed from v0.2.0. On the three synthetic cases of `compare/study_tests`, which CI runs, `compare()` gives exactly the values of the study's code, as 0.2.0 did, so a single call gives the values of 0.2.0. The release also holds `efin/`, a second registered study added after v0.2.0. Its test read used `uplift-compare` 0.2.0, and CI checks that `ranking/` and `compare/` at the read commit `4350897` are as at `cfbdf13` (`efin/AMENDMENTS.md`). The first registration is unchanged (SHA-256 e223e6ca8688b3caec522d1911c3f0d8b2a9e50c47cde675be0f27e89838b6b1), and CI checks that SHA-256.

## [0.2.0] - 2026-12-05

Adds `uplift-compare` in `compare/`, a package that runs the study's comparison on any randomised test set with a binary treatment and a binary outcome: for each of the eight versions the study computes itself (V2*, V3, V4, V5, V6, V9, V10 and V11), every pairwise difference between models with a 95% interval that holds for all pairs at once, and the smallest detectable difference at the test's size and at planned sizes. Install with `pip install "uplift-compare @ git+https://github.com/sHyanorn/uplift-checks@v0.2.0#subdirectory=compare"`; see `compare/README.md`.

### Added

- Its code is copied from `ranking/src/uplift_ranking`; CI requires the two to give equal values on three synthetic cases (DECISIONS.md D001).
- It needs Python 3.11 or later, numpy and pandas; the `libraries` extra adds causalml 0.18.0 and scikit-uplift 0.6.0 (D003).
- Simulation checks of its intervals: see `compare/README.md` and D005.

Nothing under `ranking/` changed from v0.1.0, and the registration is unchanged at this tag (commit 9e8678d, SHA-256 e223e6ca8688b3caec522d1911c3f0d8b2a9e50c47cde675be0f27e89838b6b1); CI checks that SHA-256. `uplift-ranking` stays at version 0.1.0 (D004).

## [0.1.0] - 2026-12-05

The pre-registered study as read; the tag holds no `uplift-compare`, which 0.2.0 adds. The test rows of each dataset were read once: Lazada and Hillstrom on 2026-11-24, Criteo on 2026-12-03 (`ranking/records/reads.jsonl`). `README.md` gives the main label of H1 to H5 on each unit, and `ranking/RESULTS.md` every label with its statistic.

The registration, `ranking/PREREGISTRATION.md`, is unchanged at this tag since its commit 9e8678d (SHA-256 e223e6ca8688b3caec522d1911c3f0d8b2a9e50c47cde675be0f27e89838b6b1). Changes made after it are amendments 1 to 12 in `ranking/AMENDMENTS.md`.

[0.4.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/sHyanorn/uplift-checks/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sHyanorn/uplift-checks/releases/tag/v0.1.0
