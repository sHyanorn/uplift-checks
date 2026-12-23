# EFIN with its authors' code on Criteo

The code of the second registered study, [`PREREGISTRATION.md`](PREREGISTRATION.md) ("Section" below). It fits four models on the Criteo rows that the first study used for training and validation: A, the authors' EFIN from `dgliu/KDD23_EFIN` at `4c98210`, run unmodified from a copy outside this repository; B, a neural T-learner; C and D, the first study's EFIN and LightGBM T-learner. It imports `uplift_ranking` and `uplift_compare` unchanged.

## Environments

- The study's environment, for the data step, B, C, D, the statistics and the read: `ranking/uv.lock` with `uplift-compare` 0.3.0, the last version that gives the intervals of the registration (Section 12; D029 in `DECISIONS.md` changed them).

  ```
  cd ranking && uv sync --locked && uv pip install --no-deps uplift-compare==0.3.0
  ```

- The authors' environment, for A: Python 3.8.20, torch 1.13.1+cpu, scikit-uplift 0.5.1, numpy 1.24.4, pandas 2.0.3, scikit-learn 1.3.2, matplotlib 3.7.5, with the other packages pinned in [`authors-environment.txt`](authors-environment.txt). `uplift_efin.authors.check()` stops under any other version of the first seven.

  ```
  uv venv --python 3.8.20 ~/.cache/uplift-checks/efin/env-a
  uv pip install --python ~/.cache/uplift-checks/efin/env-a/bin/python --index-url https://download.pytorch.org/whl/cpu torch==1.13.1+cpu
  uv pip install --python ~/.cache/uplift-checks/efin/env-a/bin/python -r efin/authors-environment.txt
  ```

Both run the package from `efin/src` (`PYTHONPATH=efin/src`). The authors' code goes to `~/.cache/uplift-checks/KDD23_EFIN` (`python -m uplift_efin.authors` clones it, checks out `4c98210` and checks the SHA-256 of `models/architecture.py`); its bytes are executed only after that check, and no file of it enters this repository (GPL-3.0).

## Commands

Run from the repository's top directory with `PYTHONPATH=efin/src`; `study` is `ranking/.venv/bin/python`, `authors` the authors' environment's Python. Each stage writes under `efin/records` or `efin/results`, which the operator commits before the next stage; fits, searches and the read refuse uncommitted code.

| Stage | Command | Writes |
|---|---|---|
| Data step (Section 2) | `study -m uplift_efin.run data` | `records/counts.json`, `records/data.jsonl`; the training and validation parts in the cache |
| Search of B and D (Section 5) | `study -m uplift_efin.run search B`, `... search D` | `records/trials.jsonl` |
| Final fits, seeds 0 to 4 | `authors -m uplift_efin.neural fit A --seed S`; `study -m uplift_efin.run fit B --seed S` (also C, D) | `records/fits.jsonl`; model files in the cache |
| Freeze (Section 11) | `study -m uplift_efin.run freeze` | `records/manifest.json` |
| Dry run on validation rows | `study -m uplift_efin.run dry-run` | `results/dry-run.json` |
| Read entry, then the read | `study -m uplift_efin.run read prepare`, commit and push, then `... read go` | `records/reads.jsonl`, `results/criteo.json` |

`run dry-run` and `run read go` score A in the authors' environment, named by `UPLIFT_EFIN_AUTHORS_PYTHON` (default `~/.cache/uplift-checks/efin/env-a/bin/python`); `go` scores 1,000 validation rows with every model file before it uses the read's token. The freeze records the hash of this package's code, of the trial records and of the fit records, and the entry refuses a read under other ones. A fit that stops resumes from its last epoch checkpoint in the cache when its command runs again.

## Tests

The checks of Section 10 on synthetic rows, in both environments (from `efin/`):

```
authors -m pytest -q tests
UPLIFT_EFIN_AUTHORS_PYTHON=authors study -m pytest -q tests
authors -m uplift_efin.crossversion write ~/.cache/uplift-checks/KDD23_EFIN outputs.npz
study -m uplift_efin.crossversion check ~/.cache/uplift-checks/KDD23_EFIN outputs.npz
```

The CI job `efin` runs them, after checking the registration's SHA-256 and that `ranking/` and `compare/` at the read commit `4350897` are as at `cfbdf13`.

## Machine time

Estimated before the fits from 1,000,000 synthetic rows with 4 threads on a shared machine (Section 3): with about 6.0M training rows and 7 to 20 epochs per fit, 27 to 78 machine hours, A 11 to 32 and C 8 to 24 of them. Recorded on Criteo with 6,232,472 training rows, each fit and trial with 4 threads (`records/fits.jsonl`, `records/trials.jsonl`): A's five final fits 16.2 hours (10 to 19 epochs each), C's 5.1 (7 to 13 epochs), B's search 2.3 and its final fits 0.1, D's search 1.8 and its two sets of final fits (D010) 0.2, the data step 0.07 (`records/data.jsonl`); 25.9 hours in all, without the dry run and the read. Peak memory of a final fit: A 1.42 GiB, B and C 1.49 GiB, D 1.84 GiB; the data step 6.7 GiB and the read 6.17 GiB (`results/criteo.json`).

## Known limits of the code

- The trials of a search run in one process, so a trial's recorded peak memory is the search process's peak up to the trial's end, an upper bound; a final fit runs in its own process and records its own peak.
- The stop for a non-finite validation value of a final fit (Section 11) applies to the weights the fit returns, the restored epoch's; a NaN of another epoch stays in the fit's history and in Section 9's outputs.
- The DDP check compares parameters to 1e-6 after 3 steps; weight decay alone would move a parameter without gradient by about 5e-7 in that time, below the tolerance, so the check does not show how DDP treats `c_tau`, which enters neither the loss nor `u_tau`.
- The CI job clones the authors' repository from GitHub at every run and runs two gloo processes on the runner.
