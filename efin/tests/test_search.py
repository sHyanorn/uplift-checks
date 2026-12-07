"""The search of B and D (Section 5): the drawn configurations, the trial records and the selection."""

import math

import pytest
from conftest import rows

pytest.importorskip("uplift_ranking")
from uplift_efin import common, search  # noqa: E402

B_DRAWN = [74, 148, 227, 449, 2, 117, 3, 400, 214, 304, 272, 71, 383, 192, 139, 232, 361, 365, 305, 254,
           294, 374, 270, 478, 330, 434, 378, 173, 399, 99, 108, 13, 343, 216, 335, 423, 186, 324, 303, 21]
D_DRAWN = [202, 51, 310, 111, 4, 295, 169, 180, 44, 119, 28, 242, 128, 136, 201, 87, 195, 7, 134, 66,
           200, 234, 313, 147, 9, 59, 150, 118, 5, 102, 355, 36, 331, 348, 317, 273, 116, 311, 230, 237]


def test_the_drawn_configurations_and_grids():
    assert search.drawn("B") == B_DRAWN and search.drawn("D") == D_DRAWN
    assert len(search.grid("B")) == 480 and len(search.grid("D")) == 360
    assert set(search.grid("B")[0]) == {"rank", "batch", "lr", "weight_decay", "standardise"}


def record(model, config, v2, seed=0, code=None):
    return {"model": model, "config": config, "seed": seed, "v2": v2, "code": code or common.code_hash(model)}


def test_selection_takes_the_highest_value_ties_to_the_smaller_index_never_nan():
    values = {i: 0.01 for i in B_DRAWN}
    values[449], values[2], values[3] = 0.05, 0.05, math.nan
    records = [record("B", i, v) for i, v in values.items()]
    records.append(record("B", 3, 0.9, seed=1))  # another seed is no trial
    records.append(record("B", 21, 0.9, code="other code"))  # a record of other code is not used
    assert search.select(records, "B") == 2
    values[2] = values[449] = math.nan
    records = [record("B", i, v) for i, v in values.items()]
    assert search.select(records, "B") == 13  # the smallest drawn index after 2 and 3


def test_selection_needs_every_trial_and_reads_the_first_record():
    records = [record("D", i, 0.01) for i in D_DRAWN[:-1]]
    with pytest.raises(ValueError, match="without a record"):
        search.select(records, "D")
    assert search.pending(records, "D") == [D_DRAWN[-1]]
    records += [record("D", D_DRAWN[-1], 0.02), record("D", D_DRAWN[0], 0.5)]
    assert search.select(records, "D") == D_DRAWN[-1]
    assert [r["v2"] for r in search.disagreements(records, "D")] == [0.5]


@pytest.mark.parametrize("model, index", [("B", 0), ("D", 0)])
def test_a_trial_record(model, index, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "CHECKPOINTS", tmp_path)
    train, valid = rows(2000, 12), rows(1000, 13)
    r = search.trial(model, index, train, valid, "0" * 40)
    assert tuple(r) == search.FIELDS and r["config"] == index and r["seed"] == 0
    assert math.isfinite(r["v2"]) and r["code"] == common.code_hash(model)
