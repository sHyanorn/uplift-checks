"""KDD23_EFIN (Liu et al. 2023) at a fixed commit, fetched into a cache outside the repository and run
unmodified (GPL-3.0, Section 4). Only the hash-checked bytes of models/architecture.py are executed.

    python -m uplift_efin.authors    fetch the commit into the cache and check the file's hash
"""

import hashlib
import os
import platform
import subprocess
import types
from importlib.metadata import version
from pathlib import Path

REPOSITORY = "https://github.com/dgliu/KDD23_EFIN.git"
COMMIT = "4c98210271c618e550fa3673fd7dd543c62bf577"
ARCHITECTURE = "models/architecture.py"
SHA256 = "408ecfb41680d8971c1247a2932a4e337c0760ef3ec96b2340d74aba57fde789"
CACHE = Path(os.environ.get("UPLIFT_CHECKS_CACHE", "~/.cache/uplift-checks")).expanduser() / "KDD23_EFIN"
# The authors' environment (Section 12).
ENVIRONMENT = {"python": "3.8.20", "torch": "1.13.1+cpu", "scikit-uplift": "0.5.1", "numpy": "1.24.4",
               "pandas": "2.0.3", "scikit-learn": "1.3.2", "matplotlib": "3.7.5"}


class HashMismatch(RuntimeError):
    """The authors' file differs from the registered one: no fit runs (Section 11)."""


class VersionMismatch(RuntimeError):
    pass


def directory():
    """The checkout: KDD23_EFIN_DIR if set, else the cache."""
    return Path(os.environ.get("KDD23_EFIN_DIR", CACHE))


def installed():
    return {"python": platform.python_version(), **{name: version(name) for name in ENVIRONMENT if name != "python"}}


def check(found=None):
    """The installed versions, or VersionMismatch naming every one that differs from Section 12."""
    found = installed() if found is None else found
    wrong = [f"{name} {found.get(name)} (registered {pinned})" for name, pinned in ENVIRONMENT.items() if found.get(name) != pinned]
    if wrong:
        raise VersionMismatch("; ".join(wrong))
    return found


def fetch(target=None):
    """Clone the repository once and check out the registered commit."""
    target = Path(target or directory())
    if not (target / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", REPOSITORY, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", COMMIT], check=True)
    return target


def architecture(source_dir=None):
    """The module models/architecture.py, executed from the bytes whose SHA-256 was checked."""
    path = Path(source_dir or directory()) / ARCHITECTURE
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != SHA256:
        raise HashMismatch(f"{ARCHITECTURE}: SHA-256 {digest}, registered {SHA256}")
    module = types.ModuleType("kdd23_efin_architecture")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


if __name__ == "__main__":
    print(f"{fetch()}: {architecture().__name__} at {COMMIT[:7]}, SHA-256 of {ARCHITECTURE} as registered")
