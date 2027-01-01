"""uplift-compare DATA.csv --treatment W --outcome Y --model NAME=COLUMN[,COLUMN...] ... [options]"""

import argparse
import csv
import json
import logging
import os
import sys
from importlib import metadata

import pandas as pd

from .answer import PER, beside, version
from .answer import number as short
from .compare import REPLICATES, _first_other, _names, compare
from .metrics import OWN

LEAST = 20  # half-samples, as the intervals of fewer are too narrow (DECISIONS.md D061)
SEEDS = "no (seeds)"  # a verdict that the training seeds take back


def model(text):
    name, sep, columns = text.partition("=")
    if not (sep and name and columns) or "" in columns.split(","):
        raise argparse.ArgumentTypeError(f"expected NAME=COLUMN[,COLUMN...]; got {text!r}")
    return name, columns.split(",")


class Once(argparse.Action):
    """An option that takes one value and stops when it is given twice, where argparse would keep the last without a word."""

    def __call__(self, parser, namespace, values, option_string=None):
        if (first := getattr(namespace, self.dest)) is not None:
            parser.error(f"{option_string} is given twice, with {first!r} and {values!r}, and takes one {self.const}")
        setattr(namespace, self.dest, values)


def parser():
    p = argparse.ArgumentParser(prog="uplift-compare", description="Compare uplift models on one randomised test set.")
    p.add_argument("data", help="CSV file with a header row, one row per test row")
    p.add_argument("--treatment", required=True, metavar="COLUMN", action=Once, const="column: run the command once for each treatment",
                   help="treatment, 0 or 1")
    p.add_argument("--outcome", required=True, metavar="COLUMN", action=Once, const="column: run the command once for each outcome",
                   help="outcome, 0 or 1, or a real value such as a margin, for which some versions are left out")
    p.add_argument("--model", required=True, action="append", type=model, metavar="NAME=COLUMN[,COLUMN...]",
                   help="a model's score columns, seed 0 first; repeat for each model")
    p.add_argument("--mu0", metavar="COLUMN", action=Once, const="column: name one prediction of the outcome without treatment",
                   help="predicted outcome under control (with --mu1)")
    p.add_argument("--mu1", metavar="COLUMN", action=Once, const="column: name one prediction of the outcome with treatment",
                   help="predicted outcome under treatment (with --mu0)")
    p.add_argument("--group", metavar="COLUMN", action=Once, const="column: name the one with the larger groups, such as the household and not the customer",
                   help="the customer, or another label that rows share which depend on each other; default: each row its own group")
    p.add_argument("--strata", metavar="COLUMN", action=Once, const="column: join them into one column of the file, such as week and country, and name that",
                   help="the week, campaign or country, if each had a treated share of its own, which is taken from the rows")
    p.add_argument("--propensity", metavar="COLUMN", action=Once, const="column: join them into one that holds each row's own probability",
                   help="each row's probability of treatment; default: the same for every row, which is checked")
    p.add_argument("--primary", choices=OWN, action=Once, const="version: name the one chosen before the results are seen",
                   help="report only this version, named before the results are seen; default: all eight, or for a "
                        "real-valued outcome the six other than V2* and V5; with none named before the results, "
                        "read V3")
    p.add_argument("--top", action="append", type=float, default=[], metavar="SHARE",
                   help="a share of the rows, above 0 and at most 1: the value of treating each model's top SHARE, and its "
                        "difference from treating nobody and from treating everybody; repeatable")
    p.add_argument("--cost", type=float, metavar="C", action=Once, const="number: run the command once for each cost",
                   help="the cost of treating a row, in units of the outcome, taken off the values of --top (default 0)")
    p.add_argument("--size", action="append", type=int, default=[], metavar="N",
                   help="a planned test size in groups (rows, without --group) for the detectable differences; repeatable")
    p.add_argument("--replicates", type=int, default=REPLICATES, help=f"half-sample replicates, at least {LEAST} (default {REPLICATES})")
    p.add_argument("--seed", type=int, default=0, help="the unit's place in the random keys (default 0)")
    p.add_argument("--processes", type=int, default=1, help="worker processes, Linux and macOS only (default 1)")
    p.add_argument("--details", action="store_true",
                   help="print every row with its standard error, seed rule and detectable differences, and the models' values")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--version", action="version", version=f"%(prog)s {metadata.version('uplift-compare')}")
    return p


def number(x):
    return "" if x is None else f"{x:.4g}"


def head(out, index, details):
    """The first lines: the size of the test, and an outcome with values other than 0 and 1, with the reasons in the details."""
    lines = [f"{out['rows']} rows, {out['treated']} treated, {out['groups']} resampling groups, "
             f"{out['replicates']} replicates, seed {out['seed']}; V6 and V11 use "
             + ("AIPW scores" if out["outcome predictions"] else "IPW scores (no mu0, mu1)")
             + ("; rows weighted by their probability of treatment" if out["treatment probabilities"] else "")]
    if "left out" in out:
        lines.append(f"Outcome with values other than 0 and 1 ({_first_other(out['first value other than 0 and 1'], index)}), so left out: "
                     + "; ".join(f"{v} ({reason})" if details else v for v, reason in out["left out"].items()))
    return lines


def aligned(rows, left=1):
    """Lines of cells in columns, the first `left` of them flush left."""
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    return ["  ".join(c.ljust(wd) if k < left else c.rjust(wd) for k, (c, wd) in enumerate(zip(r, widths))).rstrip() for r in rows]


def mark(p):
    return "identical" if p["identical"] else "few" if p["few"] else {1: "a > b", -1: "a < b", 0: "no"}[p["separated"]]


def planned(p, scale=1):
    """The columns of --size, with the intervals of the row's table as its verdict: their heads and the row's cells."""
    return [(f"MDD_sim at {x['size']:,}", "" if x["MDD_sim"] is None else short(scale * x["MDD_sim"])) for x in p["at sizes"]]


def verdict(p):
    """The verdict, and whether only the training seeds stand against one."""
    return SEEDS if mark(p) == "no" and not p["low"] <= 0 <= p["high"] else mark(p)


def cells(p, scale=1):
    """A row's difference, its interval, the verdict, and the columns of --size."""
    return [*("" if p[x] is None else short(scale * p[x]) for x in ("difference", "low", "high")), verdict(p), *(cell for _, cell in planned(p, scale))]


def verdicts(title, records, columns):
    """The verdict of every pair in each of `columns`, from (column, record)."""
    of = {(f"{p['a']} - {p['b']}", column): verdict(p) for column, p in records}
    return ["", title, *aligned([["pair", *columns], *([pair, *(of[pair, c] for c in columns)] for pair in dict.fromkeys(pair for pair, _ in of))])]


def table(out, index=None, details=False):
    """The result as text, the answer in words last. `index`: the label of each row of the data, by default its number from 0."""
    lines = head(out, range(out["rows"]) if index is None else index, details)
    lines += every_row(out) if details else verdict_rows(out)
    return "\n".join([*lines, "", out["answer"]])


def verdict_rows(out):
    """Every verdict: the version to read and the shares against nobody and everybody with their intervals, the others without."""
    hold = lambda f: f"95% intervals that hold for all {len(f['pairs'])} differences at once" if len(f["pairs"]) > 1 else "with its 95% interval"
    heads = lambda first, p, scale=1: [first, "low", "high", "separated", *(name for name, _ in planned(p, scale))]
    v = version(out)
    f, others = out["families"][v], [x for x in out["families"] if x != v]
    lines = ["", f"Models by {v}: {hold(f)}",
             *aligned([["pair", *heads("difference", f["pairs"][0])], *([f"{p['a']} - {p['b']}", *cells(p)] for p in f["pairs"])])]
    if others:
        lines += verdicts("The same pairs by the other versions, each with intervals of its own",
                          [(x, p) for x in others for p in out["families"][x]["pairs"]], others)
    records = [p for family in out["families"].values() for p in family["pairs"]]
    if "top" in out:
        t = out["top"]
        *rows, everybody = t["against"]["pairs"]
        plans = [["plan", "share", *heads("vs nobody", everybody, PER), *heads("vs everybody", everybody, PER)],
                 ["everybody", "1", *cells(everybody, PER), *[""] * len(cells(everybody))],
                 *([p["a"], f"{p['share']:g}", *cells(p, PER), *cells(beside(out, p), PER)] for p in rows if p["b"] == "nobody")]
        unit = "people" if out["groups"] == out["rows"] else "rows"
        title = f"Top shares, per {PER:,} {unit}, less {short(PER * t['cost'])} per {PER:,} treated: {hold(t['against'])}"
        lines += ["", title, *aligned(plans)]
        lines += verdicts(f"Two models at the same share: {hold(t)}", [(f"{p['share']:g}", p) for p in t["pairs"]],
                          [f"{share:g}" for share in t["shares"]])
        records += t["against"]["pairs"] + t["pairs"]
    said = {verdict(p) for p in records}
    legend = {"few": "few: no outcome decides the difference, or its SE is 0",
              SEEDS: f"{SEEDS}: the interval excludes 0, but the score columns differ in the sign of the difference"}
    return lines + ["", *(text for word, text in legend.items() if word in said)] * bool(said & set(legend))


def every_row(out):
    """The rows of every table with all their numbers, per row of the test, as version 0.4.0 printed them."""
    versions = list(out["values"])
    width = max(len(m) for m in out["models"] + ["model"])
    lines = ["", f"{'model':<{width}} " + " ".join(f"{v:>10}" for v in versions)]
    for m in out["models"]:
        lines.append(f"{m:<{width}} " + " ".join(f"{number(out['values'][v][m]):>10}" for v in versions))
    for v, f in out["families"].items():
        lines += pairs(f"{v}: simultaneous 95% intervals over {len(f['pairs'])} pairs", f)
    if "top" in out:
        t = out["top"]
        lines += ["", (f"Value per row of treating each model's top share of rows, from the scores of V6 and V11, less "
                       f"{t['cost']:g} per treated row"), ""]
        lines.append(f"{'model':<{width}} " + " ".join(f"{s:>10g}" for s in t["shares"]))
        for m in out["models"]:
            lines.append(f"{m:<{width}} " + " ".join(f"{number(x):>10}" for x in t["values"][m]))
        lines += pairs(f"Top shares: simultaneous 95% intervals over {len(t['pairs'])} differences", t, share=True)
        lines += pairs("Treating each model's top share against treating nobody, worth 0 per row, and everybody, worth "
                       f"{number(t['everybody'])}: simultaneous 95% intervals over {len(t['against']['pairs'])} differences",
                       t["against"], share=True)
    return lines


def pairs(title, f, share=False):
    first = f["pairs"][0]
    names = ["pair", *(["share"] if share else []), "difference", "SE", "low", "high", "separated", "seed rule", "MDD",
             "MDD_sim", *(f"MDD at {s['size']:,}" for s in first["at sizes"])]
    rows = [names]
    for p in f["pairs"]:
        seeds = {None: "n/a", True: "holds", False: "fails"}[p["seed rule"]]
        rows.append([f"{p['a']} - {p['b']}", *([f"{p['share']:g}"] if share else []),
                     *(number(p[x]) for x in ("difference", "se", "low", "high")), mark(p),
                     seeds, number(p["MDD"]), number(p["MDD_sim"]), *(number(s["MDD"]) for s in p["at sizes"])])
    ends = f"low = difference - {f['c'][0]:.3f} SE, high = difference + {f['c'][1]:.3f} SE"
    return ["", f"{title}, {ends}", *aligned(rows), *([f["note"]] if "note" in f else [])]


def read(p, path, **options):
    if path.lower().endswith((".gz", ".bz2", ".zip", ".xz", ".zst")):
        p.error(f"{path} is compressed; unpack it and give the CSV file")
    try:
        return pd.read_csv(path, **options)
    except pd.errors.EmptyDataError:
        p.error(f"{path} is empty: it has no header row")
    except UnicodeDecodeError:
        p.error(f"{path} is not UTF-8 text; save it as UTF-8")
    except pd.errors.ParserError as error:
        p.error(f"{path} cannot be read as a table: {str(error).split('C error: ')[-1].strip()}. Every row needs as many cells as the header row, and "
                "every opening quote a closing one")


def first_rows(path):
    """The cells of the header row and of the row below it, where pandas renames a name that stands twice and takes a cell too many for an index."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = (record for record in csv.reader(f) if len(record) > 1 or "".join(record).strip())
        return next(rows), next(rows)


def file_rows(path, rows):
    """The row of the file that holds each of the `rows` rows of the data, the header being row 1 and a blank line a row, as a spreadsheet
    counts them."""
    with open(path, "rb") as f:
        if sum(block.count(b"\n") for block in iter(lambda: f.read(1 << 20), b"")) in (rows, rows + 1):
            return range(2, rows + 2)
    with open(path, encoding="utf-8", newline="") as f:
        at = [k for k, record in enumerate(csv.reader(f), 1) if len(record) > 1 or "".join(record).strip()]
    return at[1:] if len(at) == rows + 1 else range(2, rows + 2)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    models = dict(args.model)
    if len(models) < len(args.model):
        p.error("a model name is given twice")
    if args.replicates < LEAST:
        p.error(f"--replicates takes {LEAST} or more, as the intervals of fewer are too narrow; got {args.replicates}")
    needed = [args.treatment, args.outcome, *(c for _, cs in args.model for c in cs)]
    needed += [c for c in (args.mu0, args.mu1, args.group, args.strata, args.propensity) if c is not None]
    if not os.path.isfile(args.data):
        p.error(f"{args.data} is not a file")
    header = read(p, args.data, nrows=0).columns
    missing = [c for c in dict.fromkeys(needed) if c not in header]
    if missing:
        hint = "; its header row looks separated by semicolons, and the command reads columns separated by commas"
        p.error(f"{args.data} has no column {', '.join(map(repr, missing))}"
                + (hint if any(";" in c for c in header) else f"; it has {_names(header)}"))
    data = read(p, args.data, low_memory=False)
    if data.empty:
        p.error(f"{args.data} has a header row and no rows below it")
    csv.field_size_limit(2**31 - 1)  # pandas reads a cell of any length, and csv stops at 131,072 characters
    names, first = first_rows(args.data)
    if len(first) > len(names):
        p.error(f"{args.data}: the first row of data has {len(first)} cells and the header row {len(names)}, so the columns would be read out of place. "
                "Delete the extra commas at the ends of the rows or, if the first column holds row names, as from R's write.table, give it a name in the "
                "header row")
    if twice := [c for c in dict.fromkeys(needed) if names.count(c) > 1]:
        p.error(f"{args.data} has more than one column {', '.join(map(repr, twice))}, as a table joined from two can have; delete or rename those that "
                "you do not mean")
    data.index = file_rows(args.data, len(data))
    log, progress = logging.getLogger("uplift_compare"), logging.StreamHandler(sys.stderr)  # the time left
    level = log.level
    log.addHandler(progress)
    log.setLevel(logging.INFO)
    try:
        out = compare(data, args.treatment, args.outcome, models, args.mu0, args.mu1, args.group, args.size,
                      args.replicates, args.seed, args.processes, args.propensity, args.primary, args.top, args.cost or 0.0, args.strata)
    except ValueError as error:
        p.error(str(error))
    finally:
        log.removeHandler(progress)
        log.setLevel(level)
    print(json.dumps(out, indent=1) if args.json else table(out, data.index, args.details))


if __name__ == "__main__":
    main()
