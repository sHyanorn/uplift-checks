"""Stages of the study in the study's environment (Sections 2, 5 and 11).

    python -m uplift_efin.run data                  file checks, counts and the training and validation parts
    python -m uplift_efin.run search B|D            the seed-0 trials without a record
    python -m uplift_efin.run fit B|C|D --seed S    a final fit (A: python -m uplift_efin.neural fit A --seed S)
    python -m uplift_efin.run freeze                the manifest of the frozen set
    python -m uplift_efin.run dry-run               every output on the validation rows, without a verdict
    python -m uplift_efin.run read prepare|go       the single test read

Every stage checks the package versions first. The operator commits what a stage writes under efin/records and
efin/results before the next stage. Test rows exist only inside `read go`: the data step derives them and drops
them, and `go` derives them again from the file.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import pickle
import secrets
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from uplift_ranking import data as first
from uplift_ranking import versions
from uplift_ranking.run import PeakMemory

from . import authors, common, data, labels, neural, search

REGISTRATION = common.ROOT / "PREREGISTRATION.md"
REGISTRATION_COMMIT = "38ec10b68dda8165890d85ceaa400c39d2458ddd"  # adds the registration
REGISTRATION_SHA256 = "2c5163f4f4354ce17696039185ae074885ea05b2de50d11b7b1887fcd6065970"
MANIFEST, READS, DATA_STEP = common.RECORDS / "manifest.json", common.RECORDS / "reads.jsonl", common.RECORDS / "data.jsonl"
DRY_RUN, RESULT = common.RESULTS / "dry-run.json", common.RESULTS / "criteo.json"
AMENDMENTS = common.ROOT / "AMENDMENTS.md"
TOKEN = common.FROZEN / "read token"
AUTHORS_PYTHON = Path(os.environ.get("UPLIFT_EFIN_AUTHORS_PYTHON", common.CACHE / "env-a" / "bin" / "python")).expanduser()
PROCESSES = 3
PREFLIGHT_ROWS = 1000  # validation rows every model file scores before the read's token is used
FINAL = [(m, s) for m in labels.MODELS for s in labels.SEEDS]


class Stop(RuntimeError):
    """A stop condition of Section 11, reported and resolved by an amendment."""


class EntryRefused(RuntimeError):
    pass


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def data_step(repo):
    installed = versions.check()
    start = time.perf_counter()
    parts, counts = data.read(first.download(first.SOURCES["criteo"]))
    data.check_counts(counts)
    for name in ("training", "validation"):
        common.save_part(name, *parts[name])
    record = {"time": utc(), "counts": counts, "seconds": round(time.perf_counter() - start, 1),
              "peak GiB": common.peak_gib(), "versions": installed, "cpu": common.cpu_model(), "commit": repo.head()}
    common.append(DATA_STEP, record)
    return record


def fit_final(model, seed, repo):
    """A final fit of B, C or D; the selection reads the committed trial records."""
    installed = versions.check()
    committed = repo.committed(common.TRIALS)
    index = search.select(common.lines(committed), model) if model in search.GRIDS else None
    if model in ("B", "C"):
        config = search.grid("B")[index] if model == "B" else neural.OURS
        record = neural.final(model, config, seed, installed, repo)
    else:
        config = search.grid("D")[index]
        train, valid = common.part("training"), common.part("validation")
        commit = common.ready_to_fit(repo, {"training": train, "validation": valid})
        start = time.perf_counter()
        fitted = search.fit_d(config, seed, train, valid)
        v2, seconds = search.validation_value(fitted.effect(valid[0]), valid), round(time.perf_counter() - start, 1)
        raw = pickle.dumps({"model": "D", "config": config, "seed": seed, "fitted": fitted}, protocol=5)
        common.FROZEN.mkdir(parents=True, exist_ok=True)
        (common.FROZEN / f"D {seed}.pkl").write_bytes(raw)
        record = {"model": "D", "config": config, "seed": seed, "v2": v2, "stopping": fitted.trees, "seconds": seconds,
                  "peak GiB": common.peak_gib(), "versions": installed, "cpu": common.cpu_model(),
                  "threads": search.learners.THREADS, "commit": commit, "code": common.code_hash("D"), "sha256": sha256(raw)}
    record["index"] = index
    if index is not None:
        record["trials sha256"] = sha256(committed.encode())
    common.append(common.FITS, record)
    return record


def final_fits(text):
    """The last record of each final fit."""
    return {(f["model"], f["seed"]): f for f in common.lines(text)}


def selection(fits, records):
    """Each model's validation V2* at selection: B's and D's selected trial, A's and C's seed-0 fit."""
    out = {m: fits[(m, 0)]["v2"] for m in ("A", "C")}
    for m in search.GRIDS:
        out[m] = search.usable(records, m)[fits[(m, 0)]["index"]]["v2"]
    return {m: out[m] for m in labels.MODELS}


def freeze(repo):
    """The manifest of the frozen set (Section 11): the 20 model files' hashes, the configurations, the commit and
    hash of the trial records that the selection read, the hash of the fit records, the counts, the code, and each
    model's validation V2* at selection. Every record and file must be committed and agree.

    The stop for a non-finite validation value (Section 11) applies to the weights a final fit returns; a NaN of
    an earlier or later epoch is in its history."""
    installed = versions.check()
    if not repo.clean():
        raise common.Refused("the working tree is not clean: commit the fit records first")
    trials, fits_text = repo.committed(common.TRIALS), repo.committed(common.FITS)
    fits, records = final_fits(fits_text), common.lines(trials)
    indices = {m: search.select(records, m) for m in search.GRIDS}
    missing = [f"{m} {s}" for m, s in FINAL if (m, s) not in fits]
    if missing:
        raise common.Refused(f"no committed record of the final fits {missing}")
    authors.architecture()  # HashMismatch is a stop of Section 11
    files, repeats = {}, {}
    for (m, s), f in sorted(fits.items()):
        name = labels.column(m, s)
        if f["code"] != common.code_hash(m):
            raise common.Refused(f"{name} was fitted with other code")
        if f["versions"] != (authors.ENVIRONMENT if m == "A" else installed):
            raise common.Refused(f"{name} was fitted under other versions: {f['versions']}")
        if m in search.GRIDS and (f["index"] != indices[m] or f["trials sha256"] != sha256(trials.encode())):
            raise common.Refused(f"{name} is not of the configuration the committed trial records select")
        path = common.FROZEN / f"{name}.pkl"
        if not path.exists() or sha256(path.read_bytes()) != f["sha256"]:
            raise common.Refused(f"the model file {name} differs from its record")
        if not math.isfinite(f["v2"]):
            raise Stop(f"{name}: non-finite validation value")
        files[name] = f["sha256"]
        if m in search.GRIDS and s == 0:
            repeats[m] = {"trial": search.usable(records, m)[f["index"]]["v2"], "final": f["v2"]}
    configs = {"A": neural.PUBLISHED, "C": neural.OURS,
               **{m: {"index": i, "config": search.grid(m)[i]} for m, i in indices.items()}}
    manifest = {"files": files, "configs": configs, "records commit": repo.head(), "trials sha256": sha256(trials.encode()),
                "fits sha256": sha256(fits_text.encode()), "counts": json.loads(repo.committed(common.COUNTS)),
                "architecture": authors.SHA256, "code": common.source_hash(), "selection": selection(fits, records),
                "repeats of the search": repeats,
                "disagreements of the search": {m: search.disagreements(records, m) for m in search.GRIDS}}
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def frozen_checks(repo):
    """The registration commit an ancestor of HEAD and its text there and at HEAD; a clean tree; the counts and the
    manifest committed, and the model files as in the manifest. Returns the manifest's hash and the manifest."""
    if not repo.contains(REGISTRATION_COMMIT):
        raise EntryRefused("the registration commit is not an ancestor of HEAD")
    for commit in (REGISTRATION_COMMIT, "HEAD"):
        text = repo.blob(commit, REGISTRATION)
        if text is None or sha256(text) != REGISTRATION_SHA256:
            raise EntryRefused(f"the registration at {commit[:7]} is missing or not the registered text")
    if not repo.clean():
        raise EntryRefused("the working tree is not clean")
    if not repo.committed(common.COUNTS):
        raise EntryRefused("counts.json is not committed")
    manifest = repo.committed(MANIFEST)
    if not manifest:
        raise EntryRefused("no committed manifest")
    frozen = json.loads(manifest)
    if frozen["code"] != common.source_hash():
        raise EntryRefused("the code differs from the code of the freeze")
    for path, key in ((common.TRIALS, "trials sha256"), (common.FITS, "fits sha256")):
        if sha256(repo.committed(path).encode()) != frozen[key]:
            raise EntryRefused(f"{path.name} differs from the one the freeze read")
    for name, digest in frozen["files"].items():
        path = common.FROZEN / f"{name}.pkl"
        if not path.exists() or sha256(path.read_bytes()) != digest:
            raise EntryRefused(f"the model file {name} differs from the manifest")
    return sha256(manifest.encode()), json.loads(manifest)


def entry_checks(repo):
    """frozen_checks, and a committed dry run of this manifest."""
    manifest_hash, manifest = frozen_checks(repo)
    dry = repo.committed(DRY_RUN)
    if not dry or json.loads(dry)["manifest"] != manifest_hash:
        raise EntryRefused("no committed dry run of this manifest")
    return manifest_hash, manifest


def authors_scores(seed, x):
    """Scores of A at the seed, computed in the authors' environment from the features only."""
    common.FROZEN.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=common.FROZEN) as scratch:
        rows, out = Path(scratch) / "rows.npy", Path(scratch) / "scores.npy"
        np.save(rows, np.ascontiguousarray(x, dtype=np.float32))
        environment = {**os.environ, "PYTHONPATH": str(common.SOURCE.parent)}
        command = ["-m", "uplift_efin.neural", "score", "A", "--seed", str(seed), "--rows", str(rows), "--out", str(out)]
        subprocess.run([str(AUTHORS_PYTHON), *command], check=True, env=environment)
        return np.load(out)


def scores(manifest, x, where):
    """Every model file's scores on the rows; Stop on a missing or non-finite score (Section 11)."""
    out = {}
    for name, digest in manifest["files"].items():
        raw = (common.FROZEN / f"{name}.pkl").read_bytes()
        if sha256(raw) != digest:
            raise EntryRefused(f"the model file {name} differs from the manifest")
        model, seed = name.split()
        if model == "A":
            values = authors_scores(int(seed), x)
        elif model == "D":
            values = pickle.loads(raw)["fitted"].effect(x)
        else:
            values = neural.score(neural.thaw(raw), x)
        values = np.asarray(values, dtype=float)
        if values.shape != (len(x),) or not np.isfinite(values).all():
            raise Stop(f"{name}: missing or non-finite scores on the {where} rows")
        out[name] = values
    return out


def evaluate(repo, manifest, x, w, y, where):
    """The outputs on the rows, from the model files, the selection values and the records the freeze read."""
    fits = final_fits(repo.committed(common.FITS))
    records = common.lines(repo.committed(common.TRIALS))
    return labels.outputs(scores(manifest, x, where), w, y, data.groups(x), manifest["selection"],
                          [fits[k] for k in FINAL], records, PROCESSES)


def dry_run(repo):
    """Every output of Sections 6, 7 and 9 on the validation rows; no verdict (Section 11)."""
    installed = versions.check()
    manifest_hash, manifest = frozen_checks(repo)
    x, w, y = common.part("validation")
    if common.digest((x, w, y)) != manifest["counts"]["sha256"]["validation"]:
        raise Stop("the validation part in the cache differs from the committed counts")
    with PeakMemory() as peak:
        out = evaluate(repo, manifest, x, w, y, "validation")
    out.update({"rows": "validation", "verdict": "none: the labels are computed on validation rows",
                "manifest": manifest_hash, "versions": installed, "peak GiB": round(peak.peak / 2**30, 2),
                "commit": repo.head(), "command": "python -m uplift_efin.run dry-run"})
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    DRY_RUN.write_text(json.dumps(out, indent=1) + "\n")
    return out


def prepare(repo):
    """Write the read entry (UTC time, commit, manifest hash, token hash) for the operator to commit and push;
    the token stays in the cache and `go` uses it once."""
    versions.check()
    manifest_hash, _ = entry_checks(repo)
    earlier = common.lines(repo.committed(READS))
    if earlier:
        amended = earlier[-1]["time"] in repo.committed(AMENDMENTS)
        if repo.committed(RESULT) or not amended:
            raise EntryRefused("a read entry exists; only an interrupted read recorded in efin/AMENDMENTS.md may rerun")
    token = secrets.token_hex(32)
    entry = {"time": utc(), "commit": repo.head(), "manifest": manifest_hash, "token": sha256(token.encode()),
             "rerun": bool(earlier), "second read": bool(earlier) and earlier[0]["manifest"] != manifest_hash}
    common.FROZEN.mkdir(parents=True, exist_ok=True)
    TOKEN.write_text(token)
    common.append(READS, entry)
    return entry


def go(repo):
    """The single path to the test rows: the read entry committed and pushed, its token unused, nothing else changed."""
    installed = versions.check()
    manifest_hash, manifest = entry_checks(repo)
    committed = common.lines(repo.committed(READS))
    if not committed or committed[-1]["manifest"] != manifest_hash or not repo.contains(committed[-1]["commit"]):
        raise EntryRefused("no committed read entry for this manifest")
    if repo.committed(RESULT):
        raise EntryRefused("the results are committed; the test rows are not read again")
    if not repo.pushed():
        raise EntryRefused("HEAD is not on the main branch of the remote")
    if not TOKEN.exists() or sha256(TOKEN.read_bytes()) != committed[-1]["token"]:
        raise EntryRefused("this machine holds no unused token of the last read entry; a rerun needs its own entry")
    scores(manifest, common.part("validation")[0][:PREFLIGHT_ROWS], "validation")  # every model scores, A included
    TOKEN.unlink()
    with PeakMemory() as peak:
        parts, counts = data.read(first.download(first.SOURCES["criteo"]))
        if counts != manifest["counts"]:
            raise Stop(f"counts {counts} differ from the committed ones")
        x, w, y = parts["test"]
        del parts
        out = evaluate(repo, manifest, x, w, y, "test")
    out.update({"rows": "test", "manifest": manifest_hash, "versions": installed, "peak GiB": round(peak.peak / 2**30, 2),
                "commit": repo.head(), "command": "python -m uplift_efin.run read go",
                "second read": committed[-1]["second read"]})
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=1) + "\n")
    return out


def arguments(argv=None):
    parser = argparse.ArgumentParser(prog="python -m uplift_efin.run")
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("data")
    stages.add_parser("search").add_argument("model", choices=tuple(search.GRIDS))
    fit = stages.add_parser("fit")
    fit.add_argument("model", choices=("B", "C", "D"))
    fit.add_argument("--seed", type=int, required=True, choices=labels.SEEDS)
    stages.add_parser("freeze")
    stages.add_parser("dry-run")
    stages.add_parser("read").add_argument("step", choices=("prepare", "go"))
    return parser.parse_args(argv)


def main(argv=None):
    a, repo = arguments(argv), common.Repository()
    if a.stage == "data":
        print(json.dumps(data_step(repo)))
    elif a.stage == "search":
        search.run(a.model, repo)
    elif a.stage == "fit":
        print(json.dumps(fit_final(a.model, a.seed, repo)))
    elif a.stage == "freeze":
        print(json.dumps(freeze(repo)))
    elif a.stage == "dry-run":
        dry_run(repo)
    elif a.step == "prepare":
        print(json.dumps(prepare(repo)))
    else:
        go(repo)


if __name__ == "__main__":
    main()
