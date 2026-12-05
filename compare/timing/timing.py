"""Run time and memory of compare() at three test sizes, on Linux with GNU time at /usr/bin/time.

    python timing/timing.py all RUNS.jsonl                  # the runs of RUNS in their order; appends missing runs
    python timing/timing.py one ROWS PROCESSES REPLICATES   # one run in this process, as a JSON line
    python timing/timing.py summary RUNS.jsonl RECORD.json

A run is rct(ROWS, 0) from uplift_compare.example with five models of one score column each, the true
mu0 and mu1, every row its own group and seed 0. Scores are continuous, so every row is its own tie block.
Each run is its own process under `/usr/bin/time -v`, one thread per process for numpy's libraries.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_compare import compare, resample
from uplift_compare.example import rct

MODELS = 5
REPLICATES = {100_000: 200, 1_000_000: 200, 4_200_000: 200}
RUNS = [(n, p) for n in REPLICATES for p in (1, 4)]
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}


def frame(n):
    x, w, y, mu0, mu1 = rct(n, 0)
    rng = np.random.default_rng([0, 1])
    data = {"w": w, "y": y, "mu0": mu0, "mu1": mu1}
    for j, sd in enumerate((0.02, 0.05, 0.10, 0.20)):
        data[f"m{j}"] = mu1 - mu0 + sd * rng.normal(size=n)
    data["m4"] = x[:, 0] + 0.10 * rng.normal(size=n)
    return pd.DataFrame(data)


def one(n, processes, replicates):
    start = time.perf_counter()
    data = frame(n)
    made = time.perf_counter()
    replicate_seconds = []
    replicate_values = resample.replicate_values

    def timed(*args, **kwargs):
        t = time.perf_counter()
        try:
            return replicate_values(*args, **kwargs)
        finally:
            replicate_seconds.append(time.perf_counter() - t)

    resample.replicate_values = timed
    out = compare(data, "w", "y", {f"m{j}": f"m{j}" for j in range(MODELS)}, "mu0", "mu1",
                  replicates=replicates, processes=processes)
    done = time.perf_counter()
    digest = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    print(json.dumps({"rows": n, "processes": processes, "replicates": replicates, "models": MODELS,
                      "data seconds": made - start, "compare seconds": done - made,
                      "replicate seconds": sum(replicate_seconds), "output sha256": digest}))


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def meminfo(key):
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1])
    raise KeyError(key)


def loadavg():
    return Path("/proc/loadavg").read_text().split()[:3]


def machine():
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return {"cpu": cpu, "logical cpus": os.cpu_count(), "memory kB": meminfo("MemTotal"), "kernel": platform.release(),
            "python": sys.version.split()[0], "uplift-compare": version("uplift-compare"), "numpy": np.__version__,
            "pandas": pd.__version__, "threads per process": THREADS}


def all_runs(path):
    path = Path(path)
    lines = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done = {(r["rows"], r["processes"]) for r in lines if "rows" in r}
    home = str(Path.home()) + "/"  # kept out of the record, which is public
    with path.open("a") as f:
        f.write(json.dumps({"machine": machine(), "start": utc()}) + "\n")
        for n, p in RUNS:
            if (n, p) in done:
                continue
            record = {"start": utc(), "load before": loadavg(), "available kB before": meminfo("MemAvailable")}
            command = ["/usr/bin/time", "-v", sys.executable, __file__, "one", str(n), str(p), str(REPLICATES[n])]
            job = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env=os.environ | THREADS)
            least = record["available kB before"]
            while job.poll() is None:
                least = min(least, meminfo("MemAvailable"))
                time.sleep(0.5)
            stdout, stderr = job.communicate()
            if job.returncode != 0:
                raise RuntimeError(f"run {n} rows, {p} processes exited {job.returncode}:\n{stderr}")
            record |= json.loads(stdout) | {"end": utc(), "load after": loadavg(), "least available kB": least,
                                            "time -v": [x.strip().replace(home, "~/") for x in stderr.splitlines()]}
            f.write(json.dumps(record) + "\n")
            f.flush()
    print(path.read_text())


def field(lines, prefix):
    return next(x.split(": ", 1)[1] for x in lines if x.startswith(prefix))


def seconds(clock):
    """GNU time's elapsed time, h:mm:ss or m:ss.ss, in seconds."""
    total = 0.0
    for part in clock.split(":"):
        total = 60 * total + float(part)
    return total


def summary(path, out):
    lines = [json.loads(x) for x in Path(path).read_text().splitlines()]
    runs = {(r["rows"], r["processes"]): r for r in lines if "rows" in r}
    table = []
    for n, p in RUNS:
        r = runs[(n, p)]
        table.append({
            "rows": n, "processes": p, "replicates": r["replicates"], "models": r["models"],
            "wall seconds (time -v)": seconds(field(r["time -v"], "Elapsed (wall clock) time")),
            "compare seconds": round(r["compare seconds"], 3),
            "replicate seconds": round(r["replicate seconds"], 3),
            "compare seconds outside the replicates": round(r["compare seconds"] - r["replicate seconds"], 3),
            "seconds per replicate per model per million rows":
                round(r["replicate seconds"] / (r["replicates"] * r["models"] * n / 1e6), 4),
            "peak RSS MiB (largest process)": round(int(field(r["time -v"], "Maximum resident set size")) / 1024),
            "memory in use at peak MiB": round((r["available kB before"] - r["least available kB"]) / 1024),
            "load before": r["load before"], "load after": r["load after"], "start": r["start"], "end": r["end"]})
    same = {n: runs[(n, 1)]["output sha256"] == runs[(n, 4)]["output sha256"] for n in REPLICATES}
    result = {"machine": next(x["machine"] for x in lines if "machine" in x), "runs": table,
              "same output with 1 and 4 processes": same}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "all":
        all_runs(sys.argv[2])
    elif sys.argv[1] == "one":
        one(*map(int, sys.argv[2:5]))
    else:
        summary(sys.argv[2], sys.argv[3])
