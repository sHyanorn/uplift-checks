"""A's optimiser step (Section 10): two gloo processes under DistributedDataParallel of b rows each against one
process of 2b rows, in the authors' environment."""

import pytest
import torch

from uplift_efin import ddp

pytestmark = pytest.mark.skipif(not torch.__version__.startswith("1.13.1"), reason="A's step runs under torch 1.13.1")


def test_ddp_step_equals_one_process_at_the_summed_batch(source_dir, tmp_path):
    """After 3 steps every parameter agrees to 1e-6."""
    worst = ddp.differences(source_dir, str(tmp_path))
    print(f"largest difference {max(worst.values()):.3g}")
    assert max(worst.values()) <= 1e-6
