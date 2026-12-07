"""Paths, records, the validation metric and the git checks shared by both environments (Python 3.8 and 3.13).

Records, manifests and results are written under efin/ and committed by the operator; data parts, checkpoints and
model files stay in the cache directory outside the repository."""

import hashlib
import json
import os
import resource
import subprocess
from pathlib import Path

import numpy as np
from sklift.metrics import qini_auc_score

ROOT = Path(__file__).resolve().parents[2]
RECORDS, RESULTS = ROOT / "records", ROOT / "results"
COUNTS, TRIALS, FITS = RECORDS / "counts.json", RECORDS / "trials.jsonl", RECORDS / "fits.jsonl"
CACHE = Path(os.environ.get("UPLIFT_CHECKS_CACHE", "~/.cache/uplift-checks")).expanduser() / "efin"
PARTS, CHECKPOINTS, FROZEN = CACHE / "parts", CACHE / "checkpoints", CACHE / "frozen"
SOURCE = Path(__file__).parent
FIRST_STUDY = ROOT.parent / "ranking" / "src" / "uplift_ranking"
NEURAL_CODE = ("authors.py", "common.py", "loop.py", "models.py", "neural.py")
CODE = {"A": NEURAL_CODE, "B": NEURAL_CODE + ("search.py",), "C": NEURAL_CODE, "D": ("common.py", "search.py")}
FIRST_STUDY_CODE = {"B": ("deep.py", "tuning.py"), "C": ("deep.py",), "D": ("learners.py", "roles.py", "tuning.py")}


def metric(y, score, w):
    """Validation V2: scikit-uplift 0.5.1's qini_auc_score, as the authors' tune_efin.py computes it (Section 5)."""
    return float(qini_auc_score(y, score, w))


def save_part(name, x, w, y):
    PARTS.mkdir(parents=True, exist_ok=True)
    temporary = PARTS / f"{name}.part.npz"
    np.savez(temporary, x=x, w=w, y=y)
    os.replace(temporary, PARTS / f"{name}.npz")


def digest(part):
    """SHA-256 of a part's features, treatments and outcomes, in their dtypes and order."""
    h = hashlib.sha256()
    for a in part:
        h.update(str(a.dtype).encode() + str(a.shape).encode() + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def part(name):
    """(x, w, y) of the training or validation part written by the data step."""
    with np.load(PARTS / f"{name}.npz") as f:
        return f["x"], f["w"], f["y"]


def code_hash(model):
    """SHA-256 of the files that fit the model; a trial recorded under other code is not used (Section 5)."""
    digest = hashlib.sha256()
    for path in [SOURCE / name for name in CODE[model]] + [FIRST_STUDY / name for name in FIRST_STUDY_CODE.get(model, ())]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def source_hash():
    """SHA-256 of every module of this package, names included: the code of the freeze, the dry run and the read."""
    digest = hashlib.sha256()
    for path in sorted(SOURCE.glob("*.py")):
        digest.update(path.name.encode() + b"/" + path.read_bytes())
    return digest.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""


def peak_gib():
    """Peak resident memory of this process so far (Linux reports kibibytes)."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def append(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def lines(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class Repository:
    """The git checks of the fits and of the entry point (first registration Section 10)."""

    def __init__(self, root=ROOT):
        self.root = Path(root)

    def git(self, *args, check=True):
        return subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True, check=check)

    def head(self):
        return self.git("rev-parse", "HEAD").stdout.strip()

    def name(self, path):
        """The path as git names it, from the top of the repository."""
        return Path(path).resolve().relative_to(self.root.resolve().parent).as_posix()

    def blob(self, commit, path):
        """The file's bytes at the commit, or None if it is not there."""
        out = subprocess.run(["git", "show", f"{commit}:{self.name(path)}"], cwd=self.root, capture_output=True)
        return out.stdout if out.returncode == 0 else None

    def is_ancestor(self, a, b):
        return self.git("merge-base", "--is-ancestor", a, b, check=False).returncode == 0

    def contains(self, commit):
        return self.is_ancestor(commit, "HEAD")

    def clean(self, *aside):
        """No uncommitted change, leaving aside the directories `aside`, where the steps write their files."""
        excluded = [f":(top,exclude){self.name(directory)}" for directory in aside]
        return self.git("status", "--porcelain", "--", ":(top)", *excluded).stdout == ""

    def committed(self, path):
        """The file's content at HEAD, or '' if it is not there."""
        out = self.git("show", f"HEAD:{self.name(path)}", check=False)
        return out.stdout if out.returncode == 0 else ""

    def pushed(self):
        """HEAD is on the remote's main branch as the remote has it now, not as last fetched."""
        self.git("fetch", "origin", "main")
        return self.is_ancestor("HEAD", "FETCH_HEAD")


class Refused(RuntimeError):
    """An operating refusal, resolved by a commit: uncommitted code, or records that are not HEAD's."""


def ready_to_fit(repo, parts):
    """A fit runs on committed code and on the parts whose sizes and hashes the committed counts hold; returns HEAD."""
    if not repo.clean(RECORDS, RESULTS):
        raise Refused("the working tree has uncommitted changes outside efin/records and efin/results")
    committed = repo.committed(COUNTS)
    if not committed:
        raise Refused("efin/records/counts.json is not committed")
    counts = json.loads(committed)
    for name, rows in parts.items():
        if len(rows[0]) != counts[name] or digest(rows) != counts["sha256"][name]:
            raise Refused(f"the {name} part in the cache is not the one of the committed counts")
    return repo.head()
