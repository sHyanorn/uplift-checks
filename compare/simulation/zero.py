"""How often the table of the shares holds a wrong verdict where every true difference in it is 0, so that every verdict is wrong: all such designs that
ran with the intervals of D050, counted from the records of their checks (DECISIONS.md D051).

    python simulation/zero.py 0.6.0/zero.json

A share is that of the record, of all tests of a design or, for the designs of the two readers, of those that ran. A design that is in two records counts
once: the special ones of wider.py run again in again.py, and the customers of rows.py are those of draws.py. Left out are the tests that lack an option
which their data need: strata.py without the strata, rows.py without the customers. In two kinds of designs, the exceptions, the intervals do not hold.
"""

import json
import sys

import reader
import reader_rise
import runs

NOISE, SPREAD = "purchases rise and every row has a gain or loss", "the treatment changes how much the amounts spread"


def record(name):
    return json.loads((runs.HERE / name).read_text())["cells"]


def table(name):
    """The shares without the rule of 3 buyers in a table of the readers."""
    lines = [[x.strip() for x in line.split("|")[1:-1]] for line in (runs.HERE / "0.6.0" / name).read_text().splitlines()]
    return [float(line[lines[0].index("Wrong without the rule")].rstrip("%")) / 100 for line in lines[2:]]


def designs():
    """For each design its record and cell, the share of wrong tests, the exception that it is or None, and as far as the design has one number for it the
    people, the part treated, and how many times as many buy and as large the amounts are with treatment."""
    for c in record("wider.json"):
        kind, world, wrong = c["kind"], c["world"], c["wrong"]["new"]
        if kind in ("rise", "spend") and (kind, world[-1]) != ("spend", 2):
            yield "wider", c["cell"], wrong, None, world[0], world[1], world[3], 1
        if kind == "visit":
            yield "wider", c["cell"], wrong, None, *world, None, 1
        if kind == "flat":
            yield "wider", c["cell"], wrong, None if world[5] == world[6] else SPREAD, world[0], world[1], world[3], world[4]
        if kind == "special":
            yield "wider", c["cell"], wrong, NOISE if "noise" in world[0] else None, world[1], None, world[3], 1
    for c in record("0.6.0/again.json"):
        if c["kind"] != "special":
            yield "again", c["cell"], c["wrong"]["against"], None, *c["world"][:2], c["world"][3] if c["kind"] == "rise" else None, 1
    for c in record("0.6.0/rule.json"):
        yield "rule", c["cell"], c["wrong with at least"]["0"], None, c["rows"], c["treated"], None, 1
    for (i, cell), wrong in zip(reader.CELLS.items(), table("reader.md"), strict=True):
        yield "reader", i, wrong, None, *cell[:2], cell[3], 1
    for (i, cell), wrong in zip(enumerate(reader_rise.CELLS), table("reader-rise.md"), strict=True):
        yield "reader-rise", i, wrong, None, *cell[:2], cell[3], 1
    for c in record("0.6.0/strata.json"):
        if (c["way"], c["effect"]) == ("strata", False):
            yield "strata", c["cell"], c["wrong"]["against"], None, None, None, 1, 1
    for c in record("0.6.0/draws.json"):
        world, wrong = c["world"], c["counts"].get("against wrong", 0) / c["trials"]
        if c["kind"] in ("wrong", "weakness") and "against wrong" in c["counts"] and world[1] is not True:
            whole = len(world) == 5
            yield ("draws", c["cell"], wrong, SPREAD if "log-SD" in world[0] else None,
                   None if "stores" in world[0] else world[-1] // 4 if "by person" in world else world[-1],
                   world[2] if whole and not isinstance(world[2], str) else None, *((0.5, 2) if world[1] == "halved" else (1, 1)))


def main(out):
    keys = "record", "of", "wrong", "exception", "people", "treated", "times the purchases", "times the amounts"
    cells = [{"cell": i, **dict(zip(keys, design, strict=True))} for i, design in enumerate(designs())]
    held = [c for c in cells if not c["exception"]]
    result = {"designs": len(held), "most wrong": max(c["wrong"] for c in held),
              **{f"{key}, least and most": [f(c[key] for c in held if c[key] is not None) for f in (min, max)] for key in keys[4:]}}
    runs.write(out, result | {"cells": cells})
    print(json.dumps(result), *(c for c in cells if c["exception"] or c["wrong"] > 0.06), sep="\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
