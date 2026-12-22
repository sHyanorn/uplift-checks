# Changelog

Notable changes to `uplift-compare`, in the form of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). A tag `vX.Y.Z` of this repository holds version X.Y.Z of the package, and its release page takes its notes from the version's section of this file.

## [Unreleased]

### Added

- `few` in place of a verdict: a difference that fewer than 20 outcomes of the treated or of the control group decide, an outcome being a row whose value differs from its arm's most common one, is not separated, in every table. Each record gives the number in `outcomes` and the fact in `few`, and a `note` under the table names these differences. In simulated trials without an effect, with 50% to 95% of the rows treated, the largest share of trials with a wrong verdict fell from 33.7% to 6.6% for purchases and from 49.5% to 11.5% for skewed amounts (DECISIONS.md D025)
- How many to treat: with `top` shares (`--top`), the output also gives each model's difference at each share from treating nobody and from treating everybody, less the cost, with one family of simultaneous 95% intervals over all models, shares and both comparisons. In the output, `top` holds the value of treating `everybody` and these differences in `against`; the command prints them as a last table. In 1,000 simulated trials in each of four worlds, a visit and revenue that is 0 in 97% of the rows, each with and without an effect, the intervals covered all 30 true differences in 93.4% to 95.1% of the trials (DECISIONS.md D025)
- The reference says that the command exits with 0 also when the new model is worse, and gives the Python that fails a build then, or when too few outcomes decide, which a test runs for a worse model, a better one and too few rows
- `docs/reference.md`, the reference beside the README: every option and output field, the definitions of the versions, real-valued outcomes, propensities, the checks and the run times
- Real-valued outcomes, such as each row's margin or spend (`outcome` in `compare()`, `--outcome` in the command): an outcome with a finite value other than 0 and 1 gives V3, V4, V6, V9, V10, V11, the top-share values and, with the `libraries` extra, V1, V7, V12 and V13. V2* and V5, and with the extra V2 and V8, are left out: the output's `left out` gives each with the reason and `first value other than 0 and 1` the row and value of the first outcome that is neither, the command prints them on its second line, also with `--primary`, and naming V2* or V5 with `primary` stops with the reason. A NaN, an infinity or a text in such an outcome stops the call with the column, the row and the value. An outcome of 0 and 1 gives the output it gave before. In 1,000 simulated trials of 10,000 rows with a skewed margin as the outcome, the simultaneous intervals covered every true difference in 92.9% of the trials under V6 and 92.7% under V10, below the registered band of 93% to 97%, and in 93.2% to 94.9% under the other versions and at the top shares (DECISIONS.md D020, after a fix to the outcome predictions of its simulation). In 2,000 more trials, with this margin and with a heavier tail, they covered 93.7% to 95.6% in each of 14 families, within the band (D023)
- The value of treating each model's top share of rows, less a cost per treated row in units of the outcome (`top` and `cost` in `compare()`, `--top` and `--cost` in the command): the budget value of the study's H5 from the scores of V6 and V11, with one family of simultaneous intervals over every pair of models at every share. Without `top` the output is unchanged. In 1,000 simulated trials with three models at three shares, the true mu0 and mu1, and the treated share as every row's propensity, the intervals covered all nine true differences in 94.6% of the trials (DECISIONS.md D017)
- An optional version to report, named before the run (`primary` in `compare()`, `--primary` in the command): one of the eight own versions, whose values and family are then the only ones in the output, without the six versions of the `libraries` extra. Without it the output is unchanged. In the 400 trials of D005 (a), where four models score noise, some pair was separated under at least one of the eight versions in 10.5% of the trials, against 3.0% to 7.5% under each version alone (DECISIONS.md D016)
- `uplift-compare --version` prints the version of the package (D021)
- The README and the help of `--primary` say which version to read when none was named before the run: V3 (DECISIONS.md D024)
- After a first batch of the replicates, 1% of them and at least one per process, the command prints to standard error one line with the time the others are expected to take, and its standard output is unchanged; `compare()` gives the line to the logger `uplift_compare` at level INFO (DECISIONS.md D022)

### Changed

- The README has about 1,500 words where it had 4,924: what the package decides, one command with its output and the meaning of each column, how many to treat, a small control group, and the limits in one section. The rest is in `docs/reference.md`, and a test checks the numbers of both pages against the output and the committed records
- A call with one model still stops, and the message now says how to test a model against ranking at random: a column of one constant value as the second model. The example file has such a column, `constant`
- With `primary` (`--primary`), only the version named is computed, where all eight were; the output is the same to the last bit. At 1,000,000 rows and two models a replicate takes 0.20 seconds under V3, and 0.08 (V4) to 0.27 (V11) under the others, against 0.65 before (`timing/primary.json`). Without it a replicate takes 0.57 seconds
- An outcome column with a value other than 0 and 1 no longer stops the call with `expected 0 or 1`: it is read as real-valued, and the output names the versions it leaves out (D020)
- Breaking: with `processes` above 1, worker processes start from a fork server in place of a fork of the calling process, which can deadlock when that process has threads (Python 3.12 and later warn of it) and on macOS. A script that calls `compare()` with more than one process must do so under `if __name__ == "__main__":`, or the call stops with a RuntimeError that says so. The script's top level runs again in the fork server when it starts or, on Python versions whose fork server does not import the script (3.11.18 and 3.12.3 among those tried), in each worker as it starts, so the guard covers all of the script's work, such as reading data, as well as the call of `compare()` (D019)
- Breaking: with `processes` above 1, a script read from standard input (`python - < script.py`) stops with a ValueError before any worker starts, since the fork server imports the calling script from its file; it ran with forked workers (D019)
- With `processes` above 1, each call writes the ranked scores to files in the temporary directory, 114 MiB per model per million rows (137 with a propensity), which the workers map and share, and removes them when it returns or raises. At 1,000,000 rows, three models and four processes, the summed PSS peak of the calling process and its workers is 1,502 MiB, against 1,171 with forked workers, and the first call in a process takes 0.5 seconds more to start the fork server (D019)
- The `libraries` extra allows scikit-uplift 0.6.0 to 0.7.1, where it required 0.6.0, so that it installs next to the current release. V2 and V8 have the same values under both on the data of the tests (D018)

### Fixed

- `identical` is only for two sides that treat the same rows, or two models that rank them alike. A difference of 0 with a standard error of 0 between sides that treat different rows, as when no outcome lies outside a share, was `identical` too and is now `few` with its number of outcomes (DECISIONS.md D025)
- A difference with a standard error of 0, whose interval has width 0, is no longer separated (DECISIONS.md D025)
- With the `libraries` extra, V12 and V13 no longer add two warnings of causalml per model to standard error, that the TOC is 0 at the cuts whose first rows hold only one arm; `docs/reference.md` states it
- An empty file, a file that is not UTF-8 text and a file with a header row and no rows below it stop the command with the file's name and the cause, exit code 2, where they gave a traceback or a message from numpy
- A file whose header row holds a semicolon and lacks a column named in the command stops with a message that the file looks separated by semicolons and the command reads columns separated by commas, where it named only the missing column

## [0.3.0] - 2026-12-19

Changes since 0.2.1. `compare()` now stops on test sets it accepted before, so the minor version changes.

### Added

- The package on PyPI: a release uploads the sdist and the wheel that its GitHub release page carries, so `pip install uplift-compare` installs it (this release)
- An optional propensity column, each row's probability of treatment (`propensity` in `compare()`, `--propensity` in the command), for a test set randomised with different probabilities. The eight own versions weight a treated row by ê / e and a control row by (1 - ê) / (1 - e), with e the row's probability and ê the treated share, and the three blocks of V2*'s perfect ranking are as wide as their weight. The six versions of the `libraries` extra, whose functions take no weights, are then left out of the output with the versions of causalml and scikit-uplift. A column that holds the treated share in every row gives exactly the values of a run without one. The output's `treatment probabilities` says whether it was given (bcb36d3, e750ae7; DECISIONS.md D014)

### Changed

- Breaking: without a propensity, `compare()` and the command first test, for each model, whether the treated share is the same in every decile of its first score column, and stop with the model and the shares when it differs. Before, every row was taken to have had the same probability of treatment, so on 200,000 rows treated with probability 0.2 or 0.8 by stratum, with no difference in effect, seven of the eight own versions separated a model that scores the stratum from one that scores noise. The test is a Wald test with each resampling group as one unit, a tie block counted in the decile of its middle row, referred to Hotelling's F with the number of groups, at p below 0.005 divided by the number of models; on simulated data in which every row had the same probability it stopped 10 of 1,680 runs (bcb36d3, e750ae7; D014)
- Breaking: without a propensity, `compare()` stops and asks for the propensity column when there are fewer resampling groups than deciles of a score, since the test then cannot be run (e750ae7; D014)

The study's values do not change: without a propensity the weights are 1, and the test of `compare/study_tests` still requires equal values. Outside the package, the tag adds the technical report of both studies, `ranking/report.pdf` (e0ef53d); nothing else under `ranking/` changed, and both registrations are unchanged.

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

[Unreleased]: https://github.com/sHyanorn/uplift-checks/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/sHyanorn/uplift-checks/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sHyanorn/uplift-checks/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sHyanorn/uplift-checks/releases/tag/v0.1.0
