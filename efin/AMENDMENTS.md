# Amendments

Changes to the registration after its commit (Section 13, first registration Section 15) and interrupted test reads (Section 11, first registration Section 10), oldest first. `PREREGISTRATION.md` stays as committed; its SHA-256 is unchanged.

## 2026-12-07T02:26Z: after the data step stopped, before any fit

Section 11: "Stops before the read, each reported and resolved by an amendment: a failed check or count of Section 2". No model of this study had been fitted. The data step had read the whole file, as Section 2 sets out, and stopped inside its deduplication check: no split had been made, no row had been assigned to a part, no outcome had been summarised by part, and no counts or parts had been written. The count of this entry read the whole file twice and printed only the number of rows, the number kept and the dtypes of each read.

1. Section 2, "the whole file read by pandas `read_csv` with default dtypes, as the authors' `utils/io.py` reads it, keeps 12,323,845 rows after `drop_duplicates()` (13,979,592 rows less the 1,655,747 of first registration Section 3)". Read that way, with the pandas of the study's environment, where Section 12 places the data step, the file keeps 12,720,047 rows and `drop_duplicates()` drops 1,259,545. The same file read with `f0` to `f11` as float32, as the first study's `read_criteo` reads them (`ranking/src/uplift_ranking/data.py`), and the other columns with default dtypes keeps 12,323,845 rows and drops 1,655,747, the count of first registration Section 3. Distinct float64 values can round to one float32 value, so more rows repeat each other in float32. The definition of Section 2 stays: the whole file, pandas' default dtypes, all 16 columns equal, the first row kept, as `utils/io.py` does. The registered count changes to 12,720,047 (`data.KEPT`), and so do the quantities derived from it:
   - Section 7, Liu et al. 2024: `n_L` = 12,720,047 - `int(0.9 × 12,720,047)` = 1,272,005 (registered 1,232,385).
   - Section 7, Liu et al. 2023: `n_L` = 12,720,047 - `int(0.8 × 12,720,047)` = 2,544,010 (registered 2,464,769).
   - Section 8, "their 9.86M" training rows (`int(0.8 × 12,323,845)` = 9,859,076, twice): 10,176,037, the 80% part of the authors' split of 12,720,047 rows. Section 8's "6.0M training rows here" was estimated from the registered count; this study's part sizes are those of `records/counts.json`.

   `labels.KEPT` and the expected values in `tests/test_labels.py` change with them. The design-stage figures of Section 9 are approximations at about 1.7M test rows and are not recomputed.

## 2026-12-17T03:44Z: after the test read

The test read finished at commit `4350897` (read entry 2026-12-08T11:32:13+00:00), with `ranking/` and `compare/` as at `cfbdf13`. [D011](../DECISIONS.md) then changed `compare/` so that each `compare()` call keeps its own models, a fix for concurrent calls that leaves every value of a single call unchanged, as `compare/study_tests` shows. The CI check of Section 10 therefore now compares `cfbdf13` with `4350897`. No registered result or criterion changes.
