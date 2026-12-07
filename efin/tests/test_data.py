"""The data step on synthetic frames (Section 2): the role filter, the repeats within P, the split and the counts."""

import numpy as np
import pandas as pd
import pytest
from conftest import rows

pytest.importorskip("uplift_ranking")
from uplift_ranking import roles  # noqa: E402
from uplift_ranking.data import StopCheck  # noqa: E402

from uplift_efin import common, data  # noqa: E402


def frame_of(x, w, y):
    """The 16 columns as pandas reads the file with default dtypes."""
    frame = pd.DataFrame(x.astype(np.float64), columns=data.COLUMNS[:12])
    frame["treatment"], frame["conversion"], frame["visit"], frame["exposure"] = w, 0, y, 0
    return frame


def test_no_row_of_the_first_studys_test_role_enters_a_part():
    x, w, y = rows(3000, 7)
    role = roles.roles(x, "criteo")
    parts, counts = data.parts(frame_of(x, w, y), x, role, kept_rows=3000)
    assert counts["P"] == int((role != roles.TEST).sum()) == counts["n"] < 3000
    for name in data.PARTS:
        assert (roles.unit_hash(parts[name][0], roles.ROLE_SALT) >= 0.30).all(), name
    assert sum(len(parts[name][0]) for name in data.PARTS) == counts["n"]


def test_repeats_in_all_16_columns_are_dropped_and_no_others():
    x, w, y = rows(20, 8)
    x[5], w[5], y[5] = x[2], w[2], y[2]  # repeats row 2: dropped
    x[7], w[7], y[7] = x[2], w[2], 1 - y[2]  # row 2's features with the other outcome: kept
    x[9], w[9], y[9] = x[3], 1 - w[3], y[3]  # row 3's features in the other arm: kept
    role = np.full(20, roles.TRAINING, dtype=np.int8)
    kept = data.kept(frame_of(x, w, y), role, kept_rows=19)
    assert kept.tolist() == [i for i in range(20) if i != 5]


def test_a_row_of_p_that_repeats_a_test_row_stops():
    x, w, y = rows(10, 9)
    x[1], w[1], y[1] = x[0], w[0], y[0]
    x[1, 0], x[0, 0] = -0.0, 0.0  # equal for pandas, apart in their float32 bits and so in their roles
    role = np.full(10, roles.TRAINING, dtype=np.int8)
    role[0] = roles.TEST
    with pytest.raises(StopCheck, match="rows of P kept differ"):
        data.kept(frame_of(x, w, y), role, kept_rows=9)


def test_a_whole_file_count_other_than_registered_stops():
    x, w, y = rows(10, 10)
    with pytest.raises(StopCheck, match="drop_duplicates"):
        data.kept(frame_of(x, w, y), np.full(10, roles.TRAINING, dtype=np.int8))


def test_the_split_of_ten_rows():
    """numpy.random.seed(0) then shuffle(arange(10)) gives [2, 8, 4, 9, 1, 6, 7, 3, 0, 5] under numpy 1.24.4 and
    2.5.4: positions 0 to 6 train, 7 validates, 8 and 9 test; each part in file order."""
    parts = data.split(10)
    assert {k: v.tolist() for k, v in parts.items()} == {"training": [1, 2, 4, 6, 7, 8, 9], "validation": [3], "test": [0, 5]}


def test_parts_keep_file_order_and_cut_70_10_20():
    x, _, _ = rows(1000, 11)
    number = np.arange(1000)
    x[:, 0], w, y = number, number % 2, number // 2 % 2  # the first feature numbers the rows; w and y follow it
    parts, counts = data.parts(frame_of(x, w, y), x, np.full(1000, roles.TRAINING, dtype=np.int8), kept_rows=1000)
    assert (counts["training"], counts["validation"], counts["test"]) == (700, 100, 200)
    for name in data.PARTS:
        part_x, part_w, part_y = parts[name]
        assert (np.diff(part_x[:, 0]) > 0).all()
        assert (part_w == part_x[:, 0] % 2).all() and (part_y == part_x[:, 0] // 2 % 2).all()
        assert counts["sha256"][name] == common.digest(parts[name])
    every = np.concatenate([parts[name][0][:, 0] for name in data.PARTS])
    assert sorted(every.tolist()) == list(range(1000))


def test_counts_are_written_once_and_a_difference_stops(tmp_path):
    path = tmp_path / "counts.json"
    counts = {"P": 10, "n": 9, "training": 6, "validation": 1, "test": 2}
    data.check_counts(counts, path)
    data.check_counts(counts, path)
    with pytest.raises(StopCheck):
        data.check_counts({**counts, "n": 8}, path)


def test_groups_are_identical_float32_bits_numbered_by_first_row():
    x = np.array([[1, 0], [2, 0], [1, 0], [1, -0.0], [2, 0]], dtype=np.float32)
    assert data.groups(x).tolist() == [0, 1, 0, 2, 1]
