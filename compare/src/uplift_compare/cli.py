"""uplift-compare DATA.csv --treatment W --outcome Y --model NAME=COLUMN[,COLUMN...] ... [options]"""

import argparse
import csv
import json
import logging
import os
import sys
from importlib import metadata

import pandas as pd

from .compare import REPLICATES, _first_other, _names, compare
from .metrics import OWN


def model(text):
    name, sep, columns = text.partition("=")
    if not (sep and name and columns) or "" in columns.split(","):
        raise argparse.ArgumentTypeError(f"expected NAME=COLUMN[,COLUMN...]; got {text!r}")
    return name, columns.split(",")


def parser():
    p = argparse.ArgumentParser(prog="uplift-compare", description="Compare uplift models on one randomised test set.")
    p.add_argument("data", help="CSV file with a header row, one row per test row")
    p.add_argument("--treatment", required=True, metavar="COLUMN", help="treatment, 0 or 1")
    p.add_argument("--outcome", required=True, metavar="COLUMN",
                   help="outcome, 0 or 1, or a real value such as a margin, for which some versions are left out")
    p.add_argument("--model", required=True, action="append", type=model, metavar="NAME=COLUMN[,COLUMN...]",
                   help="a model's score columns, seed 0 first; repeat for each model")
    p.add_argument("--mu0", metavar="COLUMN", help="predicted outcome under control (with --mu1)")
    p.add_argument("--mu1", metavar="COLUMN", help="predicted outcome under treatment (with --mu0)")
    p.add_argument("--group", metavar="COLUMN",
                   help="the customer, or another label that rows share which depend on each other; default: each row its own group")
    p.add_argument("--strata", metavar="COLUMN",
                   help="the week, campaign or country, if each had a treated share of its own, which is taken from the rows")
    p.add_argument("--propensity", metavar="COLUMN",
                   help="each row's probability of treatment; default: the same for every row, which is checked")
    p.add_argument("--primary", choices=OWN,
                   help="report only this version, named before the results are seen; default: all eight, or for a "
                        "real-valued outcome the six other than V2* and V5; with none named before the results, "
                        "read V3")
    p.add_argument("--top", action="append", type=float, default=[], metavar="SHARE",
                   help="a share of the rows, above 0 and at most 1: the value of treating each model's top SHARE, and its "
                        "difference from treating nobody and from treating everybody; repeatable")
    p.add_argument("--cost", type=float, default=0.0, metavar="C",
                   help="the cost of treating a row, in units of the outcome, taken off the values of --top (default 0)")
    p.add_argument("--size", action="append", type=int, default=[], metavar="N",
                   help="a planned test size in groups (rows, without --group) for the detectable differences; repeatable")
    p.add_argument("--replicates", type=int, default=REPLICATES, help=f"half-sample replicates (default {REPLICATES})")
    p.add_argument("--seed", type=int, default=0, help="the unit's place in the random keys (default 0)")
    p.add_argument("--processes", type=int, default=1, help="worker processes, Linux and macOS only (default 1)")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--version", action="version", version=f"%(prog)s {metadata.version('uplift-compare')}")
    return p


def number(x):
    return "" if x is None else f"{x:.4g}"


def table(out, index=None):
    """The result as text. `index`: the label of each row of the data, by default its number from 0."""
    index = range(out["rows"]) if index is None else index
    lines = [f"{out['rows']} rows, {out['treated']} treated, {out['groups']} resampling groups, "
             f"{out['replicates']} replicates, seed {out['seed']}; V6 and V11 use "
             + ("AIPW scores" if out["outcome predictions"] else "IPW scores (no mu0, mu1)")
             + ("; rows weighted by their probability of treatment" if out["treatment probabilities"] else ""), ""]
    if "left out" in out:
        lines.insert(1, f"Outcome with values other than 0 and 1 ({_first_other(out['first value other than 0 and 1'], index)}), "
                     "so left out: " + "; ".join(f"{v} ({reason})" for v, reason in out["left out"].items()))
    versions = list(out["values"])
    width = max(len(m) for m in out["models"] + ["model"])
    lines.append(f"{'model':<{width}} " + " ".join(f"{v:>10}" for v in versions))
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
    lines += ["", *(f"Note: {text}." for text in out["notes"])] if out["notes"] else []
    return "\n".join(lines)


def pairs(title, f, share=False):
    head = ["pair", *(["share"] if share else []), "difference", "SE", "low", "high", "separated", "seed rule", "MDD",
            "MDD_sim", *(f"MDD at {s['size']:,}" for s in f["pairs"][0]["at sizes"])]
    rows = [head]
    for p in f["pairs"]:
        seeds = {None: "n/a", True: "holds", False: "fails"}[p["seed rule"]]
        mark = "identical" if p["identical"] else "few" if p["few"] else {1: "a > b", -1: "a < b", 0: "no"}[p["separated"]]
        rows.append([f"{p['a']} - {p['b']}", *([f"{p['share']:g}"] if share else []),
                     *(number(p[x]) for x in ("difference", "se", "low", "high")), mark,
                     seeds, number(p["MDD"]), number(p["MDD_sim"]), *(number(s["MDD"]) for s in p["at sizes"])])
    widths = [max(len(r[c]) for r in rows) for c in range(len(head))]
    lines = ["  ".join(c.rjust(wd) if k else c.ljust(wd) for k, (c, wd) in enumerate(zip(r, widths))) for r in rows]
    ends = f"low = difference - {f['c'][0]:.3f} SE, high = difference + {f['c'][1]:.3f} SE"
    return ["", f"{title}, {ends}", *lines, *([f["note"]] if "note" in f else [])]


def read(p, path, **options):
    try:
        return pd.read_csv(path, **options)
    except pd.errors.EmptyDataError:
        p.error(f"{path} is empty: it has no header row")
    except UnicodeDecodeError:
        p.error(f"{path} is not UTF-8 text; save it as UTF-8")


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
    data.index = file_rows(args.data, len(data))
    log, progress = logging.getLogger("uplift_compare"), logging.StreamHandler(sys.stderr)  # the time left
    level = log.level
    log.addHandler(progress)
    log.setLevel(logging.INFO)
    try:
        out = compare(data, args.treatment, args.outcome, models, args.mu0, args.mu1, args.group, args.size,
                      args.replicates, args.seed, args.processes, args.propensity, args.primary, args.top, args.cost, args.strata)
    except ValueError as error:
        p.error(str(error))
    finally:
        log.removeHandler(progress)
        log.setLevel(level)
    print(json.dumps(out, indent=1) if args.json else table(out, data.index))


if __name__ == "__main__":
    main()
