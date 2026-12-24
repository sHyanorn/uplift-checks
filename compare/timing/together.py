"""Seconds of the command alone and of two at once, with the threads that OpenBLAS takes by itself and with one (DECISIONS.md D039).

    python timing/together.py RECORD.json

Two models with three top shares on 60,000 people of uplift_compare.example, 500 replicates, one process each, each case three times. Linux, the machine
idle.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time

import timing

COMMAND = [sys.executable, "-m", "uplift_compare.cli", "example.csv", *("--treatment w --outcome y --model A=a0 --model B=b0 --primary V3 --top 0.1 "
                                                                       "--top 0.3 --top 0.5 --cost 0.1 --replicates 500").split()]


def seconds(directory, runs, threads):
    """The time until the last of `runs` commands started together ends, and the seconds that each gave for its half-samples."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")} | ({"OPENBLAS_NUM_THREADS": threads} if threads else {})
    began = time.perf_counter()
    started = [subprocess.Popen(COMMAND, cwd=directory, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) for _ in range(runs)]
    said = [int(re.search(r"about (\d+) s left", p.communicate()[1])[1]) for p in started]
    return {"runs at once": runs, "OPENBLAS_NUM_THREADS": threads, "seconds": round(time.perf_counter() - began, 1), "seconds left it said": said}


def main(path):
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run([sys.executable, "-m", "uplift_compare.example", "example.csv", "--rows", "60000"], cwd=directory, check=True)
        runs = [seconds(directory, at_once, threads) for _ in range(3) for threads in (None, "1") for at_once in (1, 2)]
    machine = {k: v for k, v in timing.machine().items() if k != "threads per process"}
    with open(path, "w") as f:
        f.write(json.dumps({"start": timing.utc(), "machine": machine, "runs": runs}, indent=1) + "\n")
    print(json.dumps(runs))


if __name__ == "__main__":
    main(sys.argv[1])
