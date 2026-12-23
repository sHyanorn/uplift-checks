"""The check of DECISIONS.md D029 on the intervals whose ends come from new draws of the treatments, run after the commit that
holds it.

    python simulation/draws.py run PART.jsonl [--cells 0-30]   # appends a line for each cell not yet in the file; logs to PART.log
    python simulation/draws.py merge RECORD.json PART.jsonl [PART.jsonl ...]

With OPENBLAS_NUM_THREADS=1 its four processes do not take each other's processors.
The seeds of a trial follow from its cell and its number, so the cells can be run in parts, on several machines. run needs the package
of this checkout and goes on only with a part of its own commit and software. merge refuses a cell that is given twice or missing or
has another number of trials, and parts of different commits or software, writes every cell and prints the shares beyond their bounds
and the cells of which more than 5% of the trials stopped.

CELLS holds, in this order: the judged cells of misses.py, whose docstring has their worlds; 13 more without an effect, in more();
the worlds of treat.py, with half and with 90% of the rows treated, and that of margin.py, for the coverage; the cells of misses.py
with an effect, for the right verdicts; three worlds in which the treatment changes the shape of an amount and leaves its mean; and
three more judged ones, with known effects and with 20 stores, in more() too.
"""

import argparse
import json
import multiprocessing
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import margin
import misses
import numpy as np
import pandas as pd
import treat

import uplift_compare
from uplift_compare import compare

REPLICATES, WRONG, COVERED = 200, 110_000_000, 120_000_000  # the first data seeds of the cells for verdicts and for coverage
HERE = Path(__file__).parent
MARGIN_OF_EVERYBODY = 2.43117  # the mean effect on the ten sets of rows of margin.truth(), whose record has the other true values
SHARES = {"shares": (0.2, 0.8), "small": (0.05, 0.1, 0.2), "five": (0.1, 0.3, 0.5, 0.7, 0.9)}
MORE = [("visits, treated by person", "shares", 1500), ("visits, treated by visit", "shares", 1500),  # persons
        ("estimated probability, purchase", "shares", 8000), ("estimated probability, amount", "shares", 8000),
        ("purchase decided by the score", "shares", 10_000), ("purchase, half treated", "shares", 1000),
        ("purchase, 80% treated", "shares", 1000), ("three tariffs", "small", 2000), ("uniform from 3 to 4", "small", 1000),
        ("blood pressure, 95% treated", "small", 2000), ("blood pressure, 90% treated", "five", 2000),
        ("purchase, 90% treated, a fixed number", "shares", 10_000), ("amount, half treated, a fixed number", "shares", 2000)]
SHAPE = [("log-SD 1.5 against 0.5", "shares", 8000), ("log-SD 1.25 against 0.5", "shares", 20_000)]
LAST = [("known effects", "shares", 4000), ("20 stores, treated by row", "shares", 400),
        ("20 stores, treated as a whole but for one row", "shares", 400)]
CELLS = [*(("wrong", 1500, cell) for cell in misses.JUDGED), *(("wrong", 1500, cell) for cell in MORE),
         *(("coverage", 1000, (name, treated)) for treated in (0.5, 0.9) for name in treat.WORLDS), ("coverage", 1000, ("margin", 0.5)),
         *(("right", 200, cell) for cell in misses.REPORTED if cell[1] is True and cell[0] != "capped"),
         *(("weakness", 1500, cell) for cell in [*SHAPE, misses.REPORTED[0]]),
         *(("wrong", 1500, cell) for cell in LAST)]


def more(name, n, rng):
    """No effect on average. x is standard normal, z a random score, and a purchase has probability 0.05 exp(0.8 x - 0.32), unless said.
    With known effects each row has its own, normal with mean 0 and SD 3, which the predictions give and neither score knows: whom a
    share treats is random, so every difference between two shares, nobody and everybody has the true value 0."""
    if "stores" in name:  # n / 20 rows in the median store and a sixth of that or six times as many in others
        store = np.repeat(np.arange(20), np.maximum(2, np.round(n / 20 * np.exp(rng.normal(size=20)))).astype(int))
        n = len(store)
    x, treated, columns = rng.normal(size=n), 0.9, {}
    rate = 0.05 * np.exp(0.8 * x - 0.32)
    if name.startswith("visits"):  # of n persons with a rate k, gamma: 1 + Poisson(3 k) visits, a purchase with 0.04 k in each
        k = rng.gamma(1, 1, n)
        person = np.repeat(np.arange(n), 1 + rng.poisson(3 * k))
        x, rate, columns = (np.log(k + 0.1) + x)[person], np.minimum(0.04 * k, 1)[person], {"person": person}
        if "by person" in name:
            columns["w"] = (rng.random(n) < treated)[person]
    elif name.startswith("estimated"):  # treated by x and x2, the probability a logistic regression on the same rows
        X, b = np.c_[np.ones(n), x, rng.normal(size=n)], np.zeros(3)
        columns["w"] = rng.random(n) < 1 / (1 + np.exp(-X @ [1.2, 1.0, 0.6]))
        for _ in range(12):
            e = 1 / (1 + np.exp(-X @ b))
            b += np.linalg.solve(X.T @ (X * (e * (1 - e))[:, None]), X.T @ (columns["w"] - e))
        columns["e"] = 1 / (1 + np.exp(-X @ b))
    elif name == "purchase decided by the score":
        rate = 1 / (1 + np.exp(3.9 - 2 * x))
    elif name == "purchase, half treated":
        treated, rate = 0.5, 2 * rate
    elif name == "purchase, 80% treated":
        treated, rate = 0.8, 0.2 * np.exp(0.5 * x - 0.125)
    elif name in ("three tariffs", "uniform from 3 to 4", "blood pressure, 95% treated"):
        treated = 0.95
    elif "log-SD" in name or "half treated" in name or name in [cell[0] for cell in LAST]:
        treated = 0.5
    w = columns.pop("w", rng.random(len(x)) < treated)
    if "fixed number" in name:
        w = rng.permutation(n) < round(treated * n)
    y = (rng.random(len(x)) < rate).astype(float)
    if "amount" in name:
        y *= 20 * np.exp(rng.normal(size=len(x)))
    if "log-SD" in name:  # the amounts of the treated and of the control rows, with one mean
        sd = np.where(w, float(name.split()[1]), 0.5)
        y *= 30 * np.exp(sd * rng.normal(size=n) - sd**2 / 2)
    if name == "three tariffs":
        y = np.array([20.0, 30.0, 40.0])[rng.integers(0, 3, n)]
    if name == "uniform from 3 to 4":
        y = 3 + rng.random(n)
    if name.startswith("blood pressure"):
        y = np.round(130 + 15 * rng.normal(size=n))
    if name == "known effects":
        columns = {"mu0": 0.0, "mu1": 3 * rng.normal(size=n)}
        y = w * columns["mu1"] + rng.normal(size=n)
    if "stores" in name:  # each with a level, normal with SD 1 as the noise of a row
        y, columns = rng.normal(size=20)[store] + rng.normal(size=n), {"store": store}
        if "as a whole" in name:  # ten of them
            w = (rng.permutation(20) < 10)[store]
            w[0] = not w[0]
    return pd.DataFrame({"w": w.astype(int), "y": y, "x": x, "z": rng.normal(size=len(x)), "e": np.mean(w)} | columns)


def setting(i, t):
    """The data of trial t of cell i, the options of compare(), and the true difference, or its sign, of a table's pair."""
    kind, _, cell = CELLS[i]
    seed = COVERED + 10_000 * i + t if kind == "coverage" else WRONG + 10_000 * i + t
    options = {"seed": seed, "propensity": "e", "primary": "V3"}
    if kind == "coverage" and cell[0] == "margin":
        w, y, mu0, mu1, x = margin.margin(margin.ROWS, seed)
        data = pd.DataFrame({"w": w, "y": y, "mu0": mu0, "mu1": mu1, "e": w.mean()} | dict(zip(margin.MODELS, margin.scores(seed, x, mu1 - mu0))))
        true = json.loads((HERE / "margin-rerun.json").read_text())["true values"]
        fixed = {"nobody": 0, "everybody": MARGIN_OF_EVERYBODY}
        value = lambda table, m, share: (true[table][m][0] if share is None else fixed[m] if m in fixed
                                         else true["top"][m][margin.SHARES.index(share)])
        options |= {"models": {m: m for m in margin.MODELS}, "mu0": "mu0", "mu1": "mu1", "top": margin.SHARES, "primary": None}
        return data, options, lambda table, a, b, share: value(table, a, share) - value(table, b, share)
    if kind == "coverage":
        name, treated = cell
        outcome, works, cost, noise = treat.WORLDS[name]
        x, w, p0, rise, amount, mean, u = treat.world(treat.ROWS, seed, outcome)
        if treated != 0.5:
            w = (np.random.default_rng([seed, 9]).random(len(w)) < treated).astype(int)
        data = pd.DataFrame({"w": w, "y": amount * (u < p0 + works * rise * w), "e": w.mean()}
                            | dict(zip(treat.MODELS, treat.scores(seed, x, rise * mean, noise))))
        true = json.loads((HERE / "treat.json").read_text())["worlds"][name]["true values"]  # less the cost, the last that of everybody
        value = lambda m, share: 0 if m == "nobody" else true["m0"][-1] if m == "everybody" else true[m][treat.SHARES.index(share)]
        options |= {"models": {m: m for m in treat.MODELS}, "top": treat.SHARES, "cost": cost}
        return data, options, lambda table, a, b, share: value(a, share) - value(b, share)
    if len(cell) == 3:
        name, table, n = cell
        data = more(name, n, np.random.default_rng(seed))
        options |= {"models": {"x": "x", "z": "z"}, "top": SHARES[table]}
        options |= {role: c for role, c in (("group", "person"), ("group", "store"), ("mu0", "mu0"), ("mu1", "mu1")) if c in data}
        return data, options, lambda *_: 0
    outcome, effect, treated, table, _ = cell
    models, shares = misses.TABLES[table]
    cost = (0.003 if table == "cut" else 0.25 * misses.RATE) * misses.MEAN[outcome] if effect is True else 0
    options |= {"models": {m: m for m in models}, "group": "person" if treated == "by person" else None}
    options |= {"top": shares, "cost": cost} if shares else {"primary": None}
    return misses.data(cell, seed), options, lambda table, a, b, share: misses.sign(cell, a, b, share)


def trial(job):
    """The tables of a trial with a wrong verdict, those with an interval that misses its true difference, the number of right
    verdicts of each, and of differences that are `few`; or "stopped", where the command stops as a half-sample lacks an arm."""
    i, t = job
    data, options, true = setting(i, t)
    try:
        out = compare(data, "w", "y", replicates=REPLICATES, **options)
    except ValueError as error:
        if "lacks" not in str(error) and "has only the value" not in str(error):
            raise
        return {"stopped": 1}
    tables = {"against": out["top"]["against"], "models": out["top"]} if "top" in out else {}
    if not tables or CELLS[i][2][0] == "margin":
        tables |= out["families"]
    if CELLS[i][0] == "wrong" and "cut" in CELLS[i][2]:
        del tables["models"]  # one difference, which a tie block of all rows decides
    record = {"few": 0}
    for name, family in tables.items():
        pairs = [(p, true(name, p["a"], p["b"], p.get("share"))) for p in family["pairs"]]
        record["few"] += sum(p["few"] for p, _ in pairs)
        record[f"{name} wrong"] = int(any(p["separated"] not in (0, np.sign(d)) for p, d in pairs))
        record[f"{name} right"] = sum(p["separated"] != 0 and p["separated"] == np.sign(d) for p, d in pairs)
        if CELLS[i][0] == "coverage":
            record[f"{name} covered"] = int(all(not p["few"] and p["low"] <= d <= p["high"] for p, d in pairs))
    return record


def commit():
    """The commit of the package and the scripts, which hold no change after it, and the versions of the software."""
    package = Path(uplift_compare.__file__).resolve()
    if not package.is_relative_to(HERE.resolve().parent / "src"):
        sys.exit(f"the package is that of {package.parent}; install the one of this checkout, ../src, before the run")
    git = lambda *args: subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=False)
    if git("diff", "--quiet", "HEAD", "--", "../src", "*.py").returncode:
        sys.exit("the package or a script differs from the last commit; commit it before the run")
    software = {"uplift-compare": version("uplift-compare"), "numpy": np.__version__, "pandas": pd.__version__}
    return {"commit": git("rev-parse", "HEAD").stdout.strip(), "software": software | {"python": sys.version.split()[0]}}


def log(path, text):
    with Path(path).with_suffix(".log").open("a") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {text}\n")


def read(path):
    """The cells of a part, without a last line that a stopped run left incomplete."""
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")] if path.exists() else []


def described(line):
    return " ".join([line["commit"], *(f"{name} {of}" for name, of in line["software"].items())])


def run(path, cells):
    """A line for each of the cells not yet in `path`: its number, trials, counts and commit."""
    made, done = commit(), read(path)
    if other := [line for line in done if {key: line[key] for key in made} != made]:
        sys.exit(f"{path} was begun with {described(other[0])}; this is {described(made)}")
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in done))
    left = [i for i in cells if i not in {line["cell"] for line in done}]
    log(path, f"{'resume' if done else 'start'} at {made['commit'][:7]}, {len(done)} cells done, {len(left)} left")
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for i in left:
            counts, trials = {"stopped": 0}, CELLS[i][1]
            for record in pool.imap_unordered(trial, [(i, t) for t in range(trials)], chunksize=5):
                for key, count in record.items():
                    counts[key] = counts.get(key, 0) + int(count)
            with Path(path).open("a") as f:
                f.write(json.dumps({"cell": i, "trials": trials, "counts": dict(sorted(counts.items()))} | made) + "\n")
            log(path, f"cell {i} done")


def beyond(line):
    """The judged tables of a cell beyond their bound, a wrong verdict, or a true difference that is not covered, in more than 7% and two
    standard errors of the trials: 8.3% of 1,500 and 8.6% of 1,000. A trial that stopped has no wrong verdict and covers nothing, and a
    judged cell of which more than 5% stopped is named "stopped"."""
    kind, trials, _ = CELLS[line["cell"]]
    if kind not in ("wrong", "coverage"):
        return []
    counts, tables = line["counts"], ("against", "models", "V3")
    missed = {t: counts.get(f"{t} wrong", 0) if kind == "wrong" else trials - counts.get(f"{t} covered", trials) for t in tables}
    return ["stopped"] * (counts["stopped"] > 0.05 * trials) + [t for t in tables if missed[t] / trials > misses.bound(trials)]


def merge(out, parts):
    lines = sorted((line for part in parts for line in read(part)), key=lambda line: line["cell"])
    given = [line["cell"] for line in lines]
    twice, missing = sorted({i for i in given if given.count(i) > 1}), sorted(set(range(len(CELLS))) - set(given))
    trials, commits = [line["cell"] for line in lines if line["trials"] != CELLS[line["cell"]][1]], {described(line) for line in lines}
    if twice or missing or trials or len(commits) != 1:
        sys.exit(f"cells given twice: {twice or 'none'}; cells missing: {missing or 'none'}; cells with another number of trials: "
                 f"{trials or 'none'}; commits: {', '.join(sorted(commits)) or 'none'}")
    over = [(line["cell"], table) for line in lines for table in beyond(line)]
    cells = [{"cell": line["cell"], "kind": CELLS[line["cell"]][0], "world": CELLS[line["cell"]][2], "trials": line["trials"],
              "counts": line["counts"]} for line in lines]
    head = {key: lines[0][key] for key in ("commit", "software")} | {"replicates": REPLICATES, "beyond their bound": over}
    Path(out).write_text(json.dumps(head | {"cells": cells}).replace('{"cell"', '\n{"cell"') + "\n")
    print(f"beyond their bound: {over or 'none'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run")
    command.add_argument("part")
    command.add_argument("--cells", default=f"0-{len(CELLS) - 1}", help="the first and the last cell, such as 0-30")
    command = commands.add_parser("merge")
    command.add_argument("record")
    command.add_argument("parts", nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        first, _, last = args.cells.partition("-")
        run(args.part, range(int(first), int(last or first) + 1))
    else:
        merge(args.record, args.parts)
