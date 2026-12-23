# Changelog

Notable changes to `uplift-compare`, in the form of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). A tag `vX.Y.Z` of this repository holds version X.Y.Z of the package, and its release page takes its notes from the version's section of this file.

## [Unreleased]

### Changed

- Breaking: each end of an interval has a critical value of its own, from new draws of the treatments that leave the outcomes as they are ([D029](https://github.com/sHyanorn/uplift-checks/blob/main/DECISIONS.md)). They replace the one value c* of a table, so in the JSON `c` holds two numbers, and the command prints `low = difference - 2.331 SE, high = difference + 2.299 SE` above a table. With a small control group or skewed amounts an interval reaches farther where chance does. The intervals are no longer those of the study in `ranking/`. The values of the versions, their standard errors and the seed rule stay those of the study.
- Breaking: `few` no longer counts 20 outcomes. It marks a difference that no outcome decides or whose standard error is 0. Such a difference has no interval and no detectable difference: the command leaves them blank, and the JSON has `null`. The field `outcomes` is gone.
- With a small control group fewer differences in purchases get a verdict. A build that relied on `few` to stop on a small test set reads the MDD in its place.
- The standard errors at the top shares are computed by a formula in place of the half-samples, and differ a little from those before.
- numpy 1.24.0 or later is needed, in place of 1.23.2. On some processors numpy 1.23 returns wrong products of matrices.
- Breaking: a call stops when no group has treated and control rows and the rows of one have different probabilities of treatment, and when the outcome predictions equal the outcome in every row.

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

[0.3.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/sHyanorn/uplift-checks/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sHyanorn/uplift-checks/releases/tag/v0.1.0
