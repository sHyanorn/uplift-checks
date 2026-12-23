"""Runs the trials of a check, a line of JSON each, on four processes; a stopped run goes on from the lines it wrote."""

import json
import multiprocessing
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import uplift_compare

HERE = Path(__file__).resolve().parent


def made():
    """The trees of the package and of the scripts, which hold no change after the last commit, and the versions of the software. Another
    commit with the same trees may go on with a run."""
    package = Path(uplift_compare.__file__).resolve()
    if not package.is_relative_to(HERE.parent / "src"):
        sys.exit(f"the package is that of {package.parent}; use the one of this checkout, ../src")
    git = lambda *args: subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=False)
    if git("diff", "--quiet", "HEAD", "--", "../src", "*.py").returncode:
        sys.exit("the package or a script differs from the last commit; commit it before the run")
    trees = {name: git("rev-parse", f"HEAD:./{path}").stdout.strip() for name, path in (("package", "../src"), ("script", Path(sys.argv[0]).name))}
    return trees | {"numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0], "uplift-compare": version("uplift-compare")}


def log(path, text):
    with Path(path).with_suffix(".log").open("a") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {text}\n")


def read(path):
    """What made the run, and its records by job; without a last line that a stopped run left incomplete."""
    path = Path(path)
    lines = [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")] if path.exists() else []
    return (lines[0], {tuple(r["job"]): r for r in lines[1:]}) if lines else (None, {})


def run(path, trial, jobs):
    """Appends the record of `trial(job)` for each job, a tuple of numbers, that `path` does not hold."""
    of, (before, done) = made(), read(path)
    if before not in (None, of):
        sys.exit(f"{path} was begun with {before}; this is {of}")
    Path(path).write_text("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in (of, *done.values())))
    left = [job for job in jobs if job not in done]
    log(path, f"{'resume' if done else 'start'}, {len(done)} trials done, {len(left)} left")
    with multiprocessing.get_context("fork").Pool(4) as pool, Path(path).open("a") as f:
        for job, record in zip(left, pool.imap(trial, left, chunksize=2)):
            f.write(json.dumps({"job": job} | record, separators=(",", ":")) + "\n")
            f.flush()
    log(path, f"end, {len(done) + len(left)} trials done")


def summarised(path, jobs):
    """What made the run, and the records of the jobs in order; all of them, or none."""
    of, done = read(path)
    if missing := [job for job in jobs if job not in done]:
        sys.exit(f"{path} lacks {len(missing)} of {len(jobs)} trials, the first {missing[0]}")
    return of, [done[job] for job in jobs]


def write(path, result):
    """The record, a line for each cell."""
    Path(path).write_text(json.dumps(result).replace('{"cell"', '\n{"cell"') + "\n")
