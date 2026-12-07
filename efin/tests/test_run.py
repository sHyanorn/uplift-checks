"""The stages on synthetic rows: search, final fits, freeze, dry run and the single read (Sections 5 and 11)."""

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import rows

pytest.importorskip("uplift_ranking")
pytest.importorskip("uplift_compare")
from uplift_efin import authors, common, data, labels, neural, run, search  # noqa: E402


class Repo:
    """Every file on disk counts as committed and pushed, and the tree is clean."""

    def head(self):
        return "0" * 40

    def contains(self, commit):
        return True

    def blob(self, commit, path):
        return Path(path).read_bytes()

    def clean(self, *aside):
        return True

    def committed(self, path):
        return Path(path).read_text() if Path(path).exists() else ""

    def pushed(self):
        return True


@pytest.fixture
def sandbox(tmp_path, monkeypatch, source_dir):
    """Records, results and the cache in a temporary directory, for this process and the authors' environment."""
    cache, records = tmp_path / "cache" / "efin", tmp_path / "efin" / "records"
    monkeypatch.setenv("UPLIFT_CHECKS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("KDD23_EFIN_DIR", str(source_dir))
    paths = {"CACHE": cache, "PARTS": cache / "parts", "CHECKPOINTS": cache / "checkpoints", "FROZEN": cache / "frozen",
             "RECORDS": records, "RESULTS": tmp_path / "efin" / "results", "COUNTS": records / "counts.json",
             "TRIALS": records / "trials.jsonl", "FITS": records / "fits.jsonl"}
    for name, path in paths.items():
        monkeypatch.setattr(common, name, path)
    for name, path in {"MANIFEST": records / "manifest.json", "READS": records / "reads.jsonl",
                       "DATA_STEP": records / "data.jsonl", "DRY_RUN": tmp_path / "efin" / "results" / "dry-run.json",
                       "RESULT": tmp_path / "efin" / "results" / "criteo.json", "AMENDMENTS": tmp_path / "efin" / "AMENDMENTS.md",
                       "TOKEN": cache / "frozen" / "read token"}.items():
        monkeypatch.setattr(run, name, path)
    return tmp_path


def test_the_registration_commit_holds_the_registered_text():
    repo = common.Repository()
    if repo.git("rev-parse", "--git-dir", check=False).returncode != 0:
        pytest.skip("not a git checkout")
    assert repo.contains(run.REGISTRATION_COMMIT)
    assert hashlib.sha256(repo.blob(run.REGISTRATION_COMMIT, run.REGISTRATION)).hexdigest() == run.REGISTRATION_SHA256
    assert hashlib.sha256(run.REGISTRATION.read_bytes()).hexdigest() == run.REGISTRATION_SHA256


def test_the_entry_refuses(sandbox):
    common.FROZEN.mkdir(parents=True)
    (common.FROZEN / "B 0.pkl").write_bytes(b"weights")
    common.RECORDS.mkdir(parents=True)
    common.COUNTS.write_text("{}\n")
    empty = hashlib.sha256(b"").hexdigest()  # no trial or fit records in this sandbox
    manifest = {"files": {"B 0": hashlib.sha256(b"weights").hexdigest()}, "code": common.source_hash(),
                "trials sha256": empty, "fits sha256": empty}
    run.MANIFEST.write_text(json.dumps(manifest))
    manifest_hash, _ = run.frozen_checks(Repo())
    with pytest.raises(run.EntryRefused, match="dry run"):
        run.entry_checks(Repo())
    run.DRY_RUN.parent.mkdir(parents=True)
    run.DRY_RUN.write_text(json.dumps({"manifest": "another"}))
    with pytest.raises(run.EntryRefused, match="dry run"):
        run.entry_checks(Repo())
    run.DRY_RUN.write_text(json.dumps({"manifest": manifest_hash}))
    assert run.entry_checks(Repo())[0] == manifest_hash

    class Unrelated(Repo):
        def contains(self, commit):
            return False

    class Edited(Repo):
        def blob(self, commit, path):
            return Path(path).read_bytes() + b"\n"

    class Dirty(Repo):
        def clean(self, *aside):
            return False

    for repo, message in ((Unrelated(), "ancestor"), (Edited(), "registered text"), (Dirty(), "not clean")):
        with pytest.raises(run.EntryRefused, match=message):
            run.entry_checks(repo)
    common.append(common.FITS, {"model": "B", "seed": 0})
    with pytest.raises(run.EntryRefused, match="fits.jsonl differs"):
        run.entry_checks(Repo())
    common.FITS.unlink()
    run.MANIFEST.write_text(json.dumps({**manifest, "code": "other code"}))
    with pytest.raises(run.EntryRefused, match="code differs"):
        run.entry_checks(Repo())
    run.MANIFEST.write_text(json.dumps(manifest))
    (common.FROZEN / "B 0.pkl").write_bytes(b"other weights")
    with pytest.raises(run.EntryRefused, match="differs from the manifest"):
        run.entry_checks(Repo())


def test_the_stages_on_synthetic_rows(sandbox, source_dir, monkeypatch):
    python = os.environ.get("UPLIFT_EFIN_AUTHORS_PYTHON")
    if not python or not Path(python).exists():
        pytest.skip("needs the authors' environment in UPLIFT_EFIN_AUTHORS_PYTHON")
    monkeypatch.setattr(run, "AUTHORS_PYTHON", Path(python))
    monkeypatch.setattr(run, "PROCESSES", 1)
    monkeypatch.setattr(labels, "REPLICATES", 100)
    monkeypatch.setattr(search, "drawn", lambda model: [0, 1])
    monkeypatch.setattr(neural, "PUBLISHED", {"rank": 16, "rank2": 16, "batch": 256, "lr": 1e-3, "weight_decay": 1e-3})
    monkeypatch.setattr(neural, "OURS", {"rank": 16, "batch": 256, "lr": 1e-3, "weight_decay": 1e-3, "alpha": 1.0})
    train, valid, test = rows(2000, 20), rows(1000, 21), rows(1000, 22)
    counts = {"P": 4000, "n": 4000, "training": 2000, "validation": 1000, "test": 1000,
              "sha256": {"training": common.digest(train), "validation": common.digest(valid), "test": common.digest(test)}}
    repo = Repo()
    data.check_counts(counts, common.COUNTS)
    common.save_part("training", *train)
    common.save_part("validation", *valid)

    search.run("B", repo)
    search.run("D", repo)
    assert [(r["model"], r["config"]) for r in common.lines(common.TRIALS.read_text())] == [("B", 0), ("B", 1), ("D", 0), ("D", 1)]
    for s in labels.SEEDS:  # A as python -m uplift_efin.neural fit A runs it, here under the study's torch
        common.append(common.FITS, neural.final("A", neural.PUBLISHED, s, authors.ENVIRONMENT, repo))
        for m in ("B", "C", "D"):
            run.fit_final(m, s, repo)
    manifest = run.freeze(repo)
    assert sorted(manifest["files"]) == sorted(labels.column(m, s) for m, s in run.FINAL)
    assert set(manifest["repeats of the search"]) == {"B", "D"}

    x = valid[0]
    a0 = neural.thaw((common.FROZEN / "A 0.pkl").read_bytes(), source_dir)
    assert np.abs(run.authors_scores(0, x) - neural.score(a0, x)).max() <= 1e-5  # torch 1.13.1 against 2.15.0
    dry = run.dry_run(repo)
    assert dry["rows"] == "validation" and set(dry["compare"]["values"]["V2*"]) == set(labels.MODELS)
    assert dry["section 9"]["levels"]["V2*"] == dry["compare"]["values"]["V2*"]

    entry = run.prepare(repo)
    assert run.TOKEN.exists() and entry["manifest"] == dry["manifest"]
    with pytest.raises(run.EntryRefused, match="read entry exists"):
        run.prepare(repo)
    monkeypatch.setattr(run.first, "download", lambda source: "criteo-research-uplift-v2.1.csv.gz")
    other = {**counts, "sha256": {**counts["sha256"], "test": common.digest(valid)}}
    monkeypatch.setattr(run.data, "read", lambda path: ({"training": train, "validation": valid, "test": valid}, other))
    with pytest.raises(run.Stop, match="counts"):  # a test part other than the data step's stops the read
        run.go(repo)
    with pytest.raises(run.EntryRefused, match="token"):  # an interrupted read reruns only with its own entry
        run.go(repo)
    run.AMENDMENTS.write_text(f"The read of {entry['time']} stopped before its results.\n")
    rerun = run.prepare(repo)
    assert rerun["rerun"] and not rerun["second read"]
    monkeypatch.setattr(run.data, "read", lambda path: ({"training": train, "validation": valid, "test": test}, counts))
    out = run.go(repo)
    assert out["rows"] == "test" and out["compare"]["rows"] == 1000 and not run.TOKEN.exists()
    assert out["P1"]["result"] in ("published gain contradicted", "published gain reproduced",
                                   "published gain not tested at this size")
    with pytest.raises(run.EntryRefused):
        run.go(repo)

    fits = common.lines(common.FITS.read_text())
    nan = {**[f for f in fits if (f["model"], f["seed"]) == ("C", 1)][0], "v2": math.nan}
    common.append(common.FITS, nan)
    with pytest.raises(run.Stop, match="non-finite"):
        run.freeze(repo)


def test_authors_cli_refuses_other_versions():
    """python -m uplift_efin.neural checks the authors' environment before anything else."""
    python = os.environ.get("UPLIFT_EFIN_AUTHORS_PYTHON")
    if not python or not Path(python).exists():
        pytest.skip("needs the authors' environment in UPLIFT_EFIN_AUTHORS_PYTHON")
    environment = {**os.environ, "PYTHONPATH": str(common.SOURCE.parent)}
    ok = subprocess.run([python, "-c", "from uplift_efin import authors; print(authors.check()['torch'])"],
                        capture_output=True, text=True, env=environment)
    assert ok.stdout.strip() == "1.13.1+cpu", ok.stderr
    with pytest.raises(authors.VersionMismatch):
        authors.check({**authors.ENVIRONMENT, "torch": "2.15.0+cpu"})
