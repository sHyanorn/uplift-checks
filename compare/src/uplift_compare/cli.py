"""uplift-compare DATA.csv --treatment W --outcome Y --model NAME=COLUMN[,COLUMN...] ... [options]"""

import argparse
import json
import os

import pandas as pd

from .compare import REPLICATES, compare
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
    p.add_argument("--outcome", required=True, metavar="COLUMN", help="outcome, 0 or 1")
    p.add_argument("--model", required=True, action="append", type=model, metavar="NAME=COLUMN[,COLUMN...]",
                   help="a model's score columns, seed 0 first; repeat for each model")
    p.add_argument("--mu0", metavar="COLUMN", help="predicted outcome under control (with --mu1)")
    p.add_argument("--mu1", metavar="COLUMN", help="predicted outcome under treatment (with --mu0)")
    p.add_argument("--group", metavar="COLUMN", help="resampling-group labels; default: each row its own group")
    p.add_argument("--propensity", metavar="COLUMN",
                   help="each row's probability of treatment; default: the same for every row, which is checked")
    p.add_argument("--version", choices=OWN,
                   help="report only this version, named before the results are seen; default: all eight")
    p.add_argument("--size", action="append", type=int, default=[], metavar="N",
                   help="a planned test size in groups (rows, without --group) for the detectable differences; repeatable")
    p.add_argument("--replicates", type=int, default=REPLICATES, help=f"half-sample replicates (default {REPLICATES})")
    p.add_argument("--seed", type=int, default=0, help="the unit's place in the random keys (default 0)")
    p.add_argument("--processes", type=int, default=1, help="worker processes, Linux and macOS only (default 1)")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    return p


def number(x):
    return f"{x:.4g}"


def table(out):
    lines = [f"{out['rows']} rows, {out['treated']} treated, {out['groups']} resampling groups, "
             f"{out['replicates']} replicates, seed {out['seed']}; V6 and V11 use "
             + ("AIPW scores" if out["outcome predictions"] else "IPW scores (no mu0, mu1)")
             + ("; rows weighted by their probability of treatment" if out["treatment probabilities"] else ""), ""]
    versions = list(out["values"])
    width = max(len(m) for m in out["models"] + ["model"])
    lines.append(f"{'model':<{width}} " + " ".join(f"{v:>10}" for v in versions))
    for m in out["models"]:
        lines.append(f"{m:<{width}} " + " ".join(f"{number(out['values'][v][m]):>10}" for v in versions))
    sizes = [s["size"] for s in next(iter(out["families"].values()))["pairs"][0]["at sizes"]]
    head = ["pair", "difference", "SE", "low", "high", "separated", "seed rule", "MDD", "MDD_sim"]
    head += [f"MDD at {n:,}" for n in sizes]
    for v, f in out["families"].items():
        rows = [head]
        for p in f["pairs"]:
            seeds = {None: "n/a", True: "holds", False: "fails"}[p["seed rule"]]
            mark = "identical" if p["identical"] else {1: "a > b", -1: "a < b", 0: "no"}[p["separated"]]
            rows.append([f"{p['a']} - {p['b']}", *(number(p[x]) for x in ("difference", "se", "low", "high")), mark,
                         seeds, number(p["MDD"]), number(p["MDD_sim"]), *(number(s["MDD"]) for s in p["at sizes"])])
        widths = [max(len(r[c]) for r in rows) for c in range(len(head))]
        lines += ["", f"{v}: simultaneous 95% intervals over {len(f['pairs'])} pairs, c* = {f['c']:.3f}"]
        lines += ["  ".join(c.rjust(wd) if k else c.ljust(wd) for k, (c, wd) in enumerate(zip(r, widths))) for r in rows]
    return "\n".join(lines)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    models = dict(args.model)
    if len(models) < len(args.model):
        p.error("a model name is given twice")
    needed = [args.treatment, args.outcome, *(c for _, cs in args.model for c in cs)]
    needed += [c for c in (args.mu0, args.mu1, args.group, args.propensity) if c is not None]
    if not os.path.isfile(args.data):
        p.error(f"{args.data} is not a file")
    header = pd.read_csv(args.data, nrows=0).columns
    missing = [c for c in dict.fromkeys(needed) if c not in header]
    if missing:
        p.error(f"{args.data} has no column {missing[0]!r}")
    data = pd.read_csv(args.data, usecols=list(dict.fromkeys(needed)))
    try:
        out = compare(data, args.treatment, args.outcome, models, args.mu0, args.mu1, args.group, args.size,
                      args.replicates, args.seed, args.processes, args.propensity, args.version)
    except ValueError as error:
        p.error(str(error))
    print(json.dumps(out, indent=1) if args.json else table(out))


if __name__ == "__main__":
    main()
