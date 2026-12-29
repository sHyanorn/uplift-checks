"""How often the table of the shares holds a wrong verdict where every true difference in it is 0, so that every verdict is wrong: all such designs that
ran, counted from the records of their checks (DECISIONS.md D051, D055).

    python simulation/zero.py simulation/0.6.0/carriers/zero.json

A design with an amount as the outcome counts as it ran with the intervals of D055, in carry.py. One with an outcome of 0 or 1 has the same table with
those of D050, and counts as it ran with them. simulation/0.6.0/zero.json is from this script before D055 and has all designs with the intervals of D050.
A share is that of the record, of all tests of a design or, for the designs of the two readers, of those that ran. A design that is in two records counts
once: the special ones of wider.py run again in again.py, and the customers of rows.py are those of draws.py. Left out are the tests that lack an option
which their data need: strata.py without the strata, rows.py without the customers. In one kind of designs, the exception, the intervals do not hold.
Beside them stands version 0.5.0, for the changelog, in the designs with a revenue that ran with its rule of 3 buyers.
"""

import json
import sys

import each
import large
import misses
import reader
import reader_rise
import runs
from carry import LITTLE

SPREAD = "the treatment changes how much the amounts spread"


def record(name):
    return json.loads((runs.HERE / name).read_text())["cells"]


def table(name, column="Wrong without the rule"):
    """The shares in a table of the readers, without the rule of 3 buyers unless said."""
    lines = [[x.strip() for x in line.split("|")[1:-1]] for line in (runs.HERE / name).read_text().splitlines()]
    return [float(line[lines[0].index(column)].rstrip("%")) / 100 for line in lines[2:]]


def before():
    """The share of wrong tests with version 0.5.0 by record and cell, for a revenue as the outcome. The cells of draws.py with another outcome
    are in it too, and in them the treatment raises nothing."""
    return ({("wider", c["cell"]): c["wrong"]["today, 3 buyers"] for c in record("wider.json") if c["kind"] != "visit" and "today, 3 buyers" in c["wrong"]}
            | {("again", c["cell"]): c["wrong without the rule and with it"][1] for c in record("rise.json")}
            | {("rule", c["cell"]): c["wrong with at least"]["3"] for c in record("rule.json") if c["outcome"] == "revenue"}
            | {("reader", i): x for (i, cell), x in zip(reader.CELLS.items(), table("reader.md", "Wrong with it"), strict=True) if cell[4]}
            | {("reader-rise", i): x for i, x in enumerate(table("reader-rise.md", "Wrong with it"))}
            | {(name, c["cell"]): c["wrong"] for name in ("large", "each") for c in record(f"{name}.json")}
            | {("draws", c["cell"]): c["counts"].get("against wrong", 0) / c["trials"]
               for c in map(json.loads, (runs.HERE / "draws-rule.jsonl").read_text().splitlines())})


def designs():
    """For each design its record and cell, the share of wrong tests, the exception that it is or None, and as far as the design has one number for it the
    people, the part treated, and how many times as many buy and as large the amounts are with treatment. The 20 stores have about 660 people on average, 400 exp(1 / 2)."""
    for c in record("wider.json"):
        kind, world, wrong = c["kind"], c["world"], c["wrong"]["new"]
        if kind in ("rise", "spend") and (kind, world[-1]) != ("spend", 2):
            yield "wider", c["cell"], wrong, None, world[0], world[1], world[3], 1
        if kind == "visit":
            yield "wider", c["cell"], wrong, None, *world, None, 1
        if kind == "flat":
            yield "wider", c["cell"], wrong, None if world[5] == world[6] else SPREAD, world[0], world[1], world[3], world[4]
        if kind == "special":
            yield "wider", c["cell"], wrong, None, world[1], None, world[3], 1
    for c in record("0.6.0/again.json"):
        if c["kind"] != "special":
            yield "again", c["cell"], c["wrong"]["against"], None, *c["world"][:2], c["world"][3] if c["kind"] == "rise" else None, 1
    for c in record("0.6.0/rule.json"):
        yield "rule", c["cell"], c["wrong with at least"]["0"], None, c["rows"], c["treated"], None, 1
    for (i, cell), wrong in zip(reader.CELLS.items(), table("0.6.0/reader.md"), strict=True):
        yield "reader", i, wrong, None, *cell[:2], cell[3], 1
    for (i, cell), wrong in zip(enumerate(reader_rise.CELLS), table("0.6.0/reader-rise.md"), strict=True):
        yield "reader-rise", i, wrong, None, *cell[:2], cell[3], 1
    for c in record("0.6.0/strata.json"):
        if (c["way"], c["effect"]) == ("strata", False):
            yield "strata", c["cell"], c["wrong"]["against"], None, None, None, 1, 1
    for c in record("0.6.0/draws.json"):
        world, wrong = c["world"], c["counts"].get("against wrong", 0) / c["trials"]
        if c["kind"] in ("wrong", "weakness") and "against wrong" in c["counts"] and world[1] is not True:
            whole = len(world) == 5
            yield ("draws", c["cell"], wrong, SPREAD if "log-SD" in world[0] else None,
                   660 if "stores" in world[0] else world[-1] // 4 if "by person" in world else world[-1],
                   world[2] if whole and not isinstance(world[2], str) else None, *((0.5, 2) if world[1] == "halved" else (1, 1)))
    for i, cell in enumerate(large.CELLS):  # hardly more people buy, and more of them for much
        yield "large", i, None, None, *cell[:2], None, 1
    for i, cell in enumerate(LITTLE):
        yield "little", i, None, None, *cell[:2], None, 1
    for i, (people, treated, times) in enumerate(each.CELLS):
        yield "each", i, None, None, people, treated, 1, times


def main(out):
    keys = "record", "of", "wrong", "exception", "people", "treated", "times the purchases", "times the amounts"
    now = {({"rise": "again", "equal": "rule"}.get(c["record"], c["record"]), c["its cell"]): c["wrong, any right, right"]["carriers"][0] / c["trials"]
           for c in record("carry.json")}
    cells = [{"cell": i, **dict(zip(keys, design, strict=True))} for i, design in enumerate(designs())]
    cells = [c | {"wrong": now.get((c["record"], c["of"]), c["wrong"]), "from carry.json": (c["record"], c["of"]) in now} for c in cells]
    held, old, bound = [c for c in cells if not c["exception"]], before(), float(misses.bound(1500))
    raised = [old[c["record"], c["of"]] for c in held if (c["record"], c["of"]) in old and (c["times the purchases"], c["times the amounts"]) != (1, 1)]
    result = {"designs": len(held), "most wrong": max(c["wrong"] for c in held),
              **{f"{key}, least and most": [f(c[key] for c in held if c[key] is not None) for f in (min, max)] for key in keys[4:]},
              "0.5.0, where the treatment raises a revenue": {"designs": len(raised), "bound": bound, "beyond it": sum(x > bound for x in raised), "most wrong": max(raised)}}
    runs.write(out, result | {"cells": cells})
    print(json.dumps(result), *(c for c in cells if c["exception"] or c["wrong"] > 0.06), sep="\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
