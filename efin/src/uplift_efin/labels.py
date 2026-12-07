"""The statistics of Section 6, the labels of Section 7 and the outputs of Section 9, from the scores of the 20
final fits on one set of rows (the validation rows in the dry run, the test rows in the read)."""

import math

import numpy as np
import pandas as pd
from uplift_compare import compare, resample
from uplift_compare.metrics import OWN
from uplift_ranking.propositions import marginal_interval

MODELS, SEEDS = ("A", "B", "C", "D"), range(5)
SEED, REPLICATES = 5, 2000
KEPT = 12_720_047  # rows the authors' utils/io.py keeps (Section 2, amendment 1)
PUBLISHED = {  # g, the published test size n_L, and the published levels of EFIN and the T-learner (Section 7)
    "Liu et al. 2023": {"g": 0.0202, "n_L": KEPT - int(0.8 * KEPT), "EFIN": 0.1285, "T-learner": 0.1083},
    "Liu et al. 2024": {"g": 0.0167, "n_L": KEPT - int(0.9 * KEPT), "EFIN": 0.1220, "T-learner": 0.1053},
}
DECIDES = "Liu et al. 2023"  # the result of P1 (Section 1)
FIRST_STUDY = {"difference": 0.00284, "se": 0.00230}  # EFIN minus T under V2*, ranking/RESULTS.md
P2 = (("A", "C"), ("D", "B"), ("C", "D"))


def column(model, seed):
    return f"{model} {seed}"


def oriented(family, a, b):
    """The difference a - b of a family of compare(); a difference and its negation have mirrored intervals."""
    for p in family["pairs"]:
        if (p["a"], p["b"]) == (a, b):
            return {k: p[k] for k in ("difference", "se", "low", "high", "seed values", "seed rule")}
        if (p["a"], p["b"]) == (b, a):
            return {"difference": -p["difference"], "se": p["se"], "low": -p["high"], "high": -p["low"],
                    "seed values": [-v for v in p["seed values"]], "seed rule": p["seed rule"]}
    raise KeyError(f"no pair {a} {b}")


def label(d):
    """Section 7: "gain shown", "loss shown" or "undecided"."""
    if d["low"] > 0 and d["seed rule"]:
        return "gain shown"
    if d["high"] < 0 and d["seed rule"]:
        return "loss shown"
    return "undecided"


def published(delta, g, n_l, groups, c):
    """P1 against one published gain g at its test size n_L: z = (g - delta) / sqrt(SE^2 + SE_g^2)."""
    se_g = delta["se"] * math.sqrt(groups / n_l)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = float(np.float64(g - delta["difference"]) / np.sqrt(delta["se"] ** 2 + se_g**2))
    if z > c and all(v < g for v in delta["seed values"]):
        verdict = "published gain contradicted"
    elif label(delta) == "gain shown" and -c <= z <= c:
        verdict = "published gain reproduced"
    else:
        verdict = "published gain not tested at this size"
    return {"g": g, "n_L": n_l, "SE_g": se_g, "z": z, "label": verdict}


def model_replicates(scores, w, y, groups, processes):
    """V2* of each model at seed 0 in the replicates of compare(): (replicate, model)."""
    perm = np.random.default_rng([20261115, 4, SEED]).permutation(len(w))
    zeros = np.zeros(len(w))
    ranked = [resample.Ranked(scores[column(m, 0)], w, y, zeros, zeros, perm) for m in MODELS]
    with np.errstate(divide="ignore", invalid="ignore"):
        values = resample.replicate_values(ranked, groups, SEED, REPLICATES, processes)
    return values[:, :, OWN.index("V2*")]


def outputs(scores, w, y, groups, selection, fits, trials=(), processes=1):
    """Every output of Sections 6, 7 and 9.

    `scores`: column(model, seed) -> scores; `groups`: resampling groups numbered by first row; `selection`:
    model -> its validation V2* at selection; `fits` and `trials`: the records of the final fits and the search."""
    frame = pd.DataFrame({"treatment": w, "visit": y, "group": groups, **{k: scores[k] for k in sorted(scores)}})
    out = compare(frame, "treatment", "visit", {m: [column(m, s) for s in SEEDS] for m in MODELS}, group="group",
                  replicates=REPLICATES, seed=SEED, processes=processes)
    family, n_groups = out["families"]["V2*"], out["groups"]
    c = family["c"]
    delta = oriented(family, "A", "B")
    p1 = {"difference": delta, "label": label(delta),
          "published": {name: published(delta, p["g"], p["n_L"], n_groups, c) for name, p in PUBLISHED.items()}}
    p1["result"] = p1["published"][DECIDES]["label"]
    p2 = {f"{a} - {b}": {**oriented(family, a, b), "label": label(oriented(family, a, b))} for a, b in P2}

    replicates = model_replicates(scores, w, y, pd.factorize(groups)[0], processes)
    check_replicates(replicates, family)
    level = out["values"]["V2*"]
    se = np.std(replicates, axis=0, ddof=1)
    minus = {}
    for i, m in enumerate(MODELS):
        d = selection[m] - level[m]
        minus[m] = {"validation": selection[m], "V2*": level[m], "difference": d, "se": float(se[i]),
                    "interval": [float(v) for v in marginal_interval(d, se[i])]}
    cd = p2["C - D"]
    rest = cd["difference"] - FIRST_STUDY["difference"]
    rest_se = math.sqrt(cd["se"] ** 2 + FIRST_STUDY["se"] ** 2)
    section9 = {
        "levels": {"V2*": level, "published": {name: {"EFIN": p["EFIN"], "T-learner": p["T-learner"]} for name, p in PUBLISHED.items()}},
        "validation minus V2*": minus,
        "g minus difference": {name: p["g"] - delta["difference"] for name, p in PUBLISHED.items()},
        "C - D minus first study": {"difference": rest, "se": rest_se, "interval": list(marginal_interval(rest, rest_se))},
        "fits": [{k: f[k] for k in ("model", "seed", "stopping", "seconds", "peak GiB")} for f in fits],
        "trials": [{k: t[k] for k in ("model", "config", "stopping", "seconds", "peak GiB")} for t in trials],
    }
    return {"compare": out, "P1": p1, "P2": p2, "section 9": section9}


def check_replicates(replicates, family, tolerance=1e-12):
    """The model replicates are those of compare(): their differences give its standard errors, and A - B is
    (A - C) + (C - D) + (D - B) in every replicate (Section 10)."""
    index = {m: i for i, m in enumerate(MODELS)}
    d = lambda a, b: replicates[:, index[a]] - replicates[:, index[b]]
    if not np.allclose(d("A", "B"), d("A", "C") + d("C", "D") + d("D", "B"), rtol=0, atol=tolerance):
        raise ValueError("A - B differs from (A - C) + (C - D) + (D - B) in a replicate")
    for p in family["pairs"]:
        se = float(np.std(d(p["a"], p["b"]), ddof=1))
        if not math.isclose(se, p["se"], rel_tol=1e-9, abs_tol=tolerance):
            raise ValueError(f"replicates of {p['a']} - {p['b']} give SE {se}, compare() {p['se']}")
