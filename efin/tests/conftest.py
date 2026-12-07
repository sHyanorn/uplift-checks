"""Tests of Section 10 on synthetic rows. They run in both environments: those that need the study's packages
skip in the authors' environment, and those of A's DDP step run only under torch 1.13.1.

KDD23_EFIN_DIR, or the cache, holds the authors' repository at the registered commit
(python -m uplift_efin.authors fetches it)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uplift_efin import authors  # noqa: E402


def rows(n, seed, d=12):
    """Synthetic rows of Criteo's shape: 85% treated, a visit rate near 0.2 with an effect of x1."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    w = (rng.random(n) < 0.85).astype(np.int64)
    p = 1 / (1 + np.exp(-(-2 + 0.8 * x[:, 0] + w * 0.6 * x[:, 1])))
    y = (rng.random(n) < p).astype(np.int64)
    return x, w, y


@pytest.fixture(scope="session")
def source_dir():
    path = authors.directory()
    if not (path / authors.ARCHITECTURE).exists():
        pytest.fail(f"no checkout of KDD23_EFIN at {path}: run python -m uplift_efin.authors")
    return path
