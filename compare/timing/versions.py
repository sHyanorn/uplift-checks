"""Run time and memory of compare() under two versions of the package, on Linux with GNU time at /usr/bin/time.

    python timing/versions.py all RUNS.jsonl PYTHON [PYTHON ...]   # each run under each PYTHON in turn; appends missing runs
    python timing/versions.py one RUN                              # one run in this process, as a JSON line
    python timing/versions.py summary RUNS.jsonl RECORD.json

Each PYTHON is the interpreter of an environment that holds one version. The data are those of timing.py. The runs with every
version are its runs: five models with mu0 and mu1, and 200 replicates. The others have the first two models, V3 alone, without or
with five top shares, and the default number of replicates. Each run is its own process under `/usr/bin/time -v`, one thread per
process for numpy's libraries, one after the other.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import timing
from uplift_compare import compare, resample

try:
    from uplift_compare import draws
except ImportError:  # up to 0.3.0 the critical values come from the half-samples
    draws = None

RUNS = {"V3, 1000000 rows": (1_000_000, 2, {"primary": "V3"}),
        "V3 and five top shares, 1000000 rows": (1_000_000, 2, {"primary": "V3", "top": [0.1, 0.3, 0.5, 0.7, 0.9]})}
RUNS |= {f"every version, {n} rows, {p} processes": (n, timing.MODELS, {"mu0": "mu0", "mu1": "mu1", "replicates": r, "processes": p})
         for n, r in timing.REPLICATES.items() for p in (1, 4)}


def timed(module, name, spent):
    """Adds the seconds of each call of `module.name` to the list `spent`."""
    function = getattr(module, name)

    def call(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            spent.append(time.perf_counter() - start)

    setattr(module, name, call)


def one(run):
    n, models, options = RUNS[run]
    data, half_samples, drawn = timing.frame(n), [], []
    timed(resample, "replicate_values", half_samples)
    if draws:
        timed(draws, "draw", drawn)
    start = time.perf_counter()
    out = compare(data, "w", "y", {f"m{j}": f"m{j}" for j in range(models)}, **options)
    whole = time.perf_counter() - start
    digest = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    print(json.dumps({"compare seconds": whole, "half-sample seconds": sum(half_samples), "draw seconds": sum(drawn),
                      "output sha256": digest, "machine": timing.machine()}))


def all_runs(path, pythons):
    path = Path(path)
    done = {(r["run"], r["python"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    for run in RUNS:
        for at, python in enumerate(pythons):
            if (run, at) in done:
                continue
            record = {"run": run, "python": at, "start": timing.utc(), "load before": timing.loadavg()}
            before = least = timing.meminfo("MemAvailable")
            job = subprocess.Popen(["/usr/bin/time", "-v", python, __file__, "one", run], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=os.environ | timing.THREADS)
            while job.poll() is None:
                least = min(least, timing.meminfo("MemAvailable"))
                time.sleep(0.5)
            stdout, stderr = job.communicate()
            if job.returncode != 0:
                raise RuntimeError(f"{run} with {python} exited {job.returncode}:\n{stderr}")
            lines = [line.strip() for line in stderr.splitlines()]
            record |= json.loads(stdout) | {
                "end": timing.utc(), "wall seconds": timing.seconds(timing.field(lines, "Elapsed (wall clock) time")),
                "peak MiB of the largest process": round(int(timing.field(lines, "Maximum resident set size")) / 1024),
                "memory in use at peak MiB": round((before - least) / 1024)}
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")


def summary(path, out):
    lines = [json.loads(line) for line in Path(path).read_text().splitlines()]
    keys = ("wall seconds", "compare seconds", "half-sample seconds", "draw seconds", "peak MiB of the largest process",
            "memory in use at peak MiB", "load before", "start", "end")
    of = {(r["run"], r["machine"]["uplift-compare"]): r for r in lines}
    versions = sorted({v for _, v in of})
    table = {run: {v: {k: round(of[run, v][k], 1) if isinstance(of[run, v][k], float) else of[run, v][k] for k in keys} for v in versions}
             for run in RUNS}
    machines = {json.dumps({k: x for k, x in r["machine"].items() if k != "uplift-compare"}) for r in lines}
    if len(machines) != 1:
        sys.exit(f"the runs are of {len(machines)} machines")
    same = {v: all(of[f"every version, {n} rows, 1 processes", v]["output sha256"] == of[f"every version, {n} rows, 4 processes", v]["output sha256"]
                   for n in timing.REPLICATES) for v in versions}
    record = {"machine": json.loads(machines.pop()), "same output with 1 and 4 processes": same, "runs": table}
    Path(out).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "all":
        all_runs(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "one":
        one(sys.argv[2])
    else:
        summary(sys.argv[2], sys.argv[3])
