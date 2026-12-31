"""The coverage script of D025 sets compare()'s differences beside their own true values. That of D020 passes the true expected margins as the outcome predictions. That of D023, heavy.py, runs
with the package at 38a6a34, as D023's result removed the Gaussian value it calls, D025's arms.py with that at 0db0e0a, as D028
removed the count of outcomes, and D028's misses.py with that at e5bd310, as D029 removed `misses`. D043's own.py and beside.py run with that at 521ec59, as D043 took the column of costs out.
D046's right.py, taken.py and reach.py run with that at ce7c477, as D050 took the rule of three treated people out, and so does wider.py, whose intervals the package now has."""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uplift_compare import answer, compare


def script(name, monkeypatch=None):
    """A module of simulation/; with `monkeypatch`, one that imports others there."""
    if monkeypatch:
        monkeypatch.syspath_prepend(Path(__file__).parents[1] / "simulation")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "simulation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sizes(monkeypatch):
    """sizes.py, whose worlds with harm leave treat.py with the test, as the cells that right.py adds leave sizes.py."""
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "simulation")
    treat = importlib.import_module("treat")
    monkeypatch.setattr(treat, "WORLDS", dict(treat.WORLDS))
    monkeypatch.setattr("sizes.CELLS", list(importlib.import_module("sizes").CELLS))
    return script("sizes")


def test_the_outcome_predictions_are_the_expected_margins(monkeypatch):
    module = script("margin")
    monkeypatch.setattr(module, "REPLICATES", 2)
    calls = []
    monkeypatch.setattr(module, "compare", lambda *args, **kwargs: calls.append((args, kwargs)) or compare(*args, **kwargs))
    record = module.trial(0)
    (data, treatment, outcome, models, mu0, mu1), kwargs = calls[0]
    _, _, expected0, expected1, _ = module.margin(module.ROWS, 40_000)
    np.testing.assert_array_equal(data[mu0], expected0)
    np.testing.assert_array_equal(data[mu1], expected1)
    scores = compare(data, treatment, outcome, models, models["m0"], models["m1"], **kwargs)
    assert not np.allclose(record["V6"]["difference"], [p["difference"] for p in scores["families"]["V6"]["pairs"]])


def test_the_true_differences_are_in_the_order_of_the_differences(monkeypatch):
    """against() and between(), which turn true values into true differences, give compare()'s differences from its values."""
    module = script("treat")
    monkeypatch.setattr(module, "REPLICATES", 2)
    monkeypatch.setattr(module, "ROWS", 2000)
    outputs = []
    monkeypatch.setattr(module, "compare", lambda *args, **kwargs: outputs.append(compare(*args, **kwargs)) or outputs[0])
    record, top = module.trial(("revenue, effect", 7)), outputs[0]["top"]
    values = np.array([[*top["values"][m], top["everybody"]] for m in module.MODELS])
    np.testing.assert_allclose(module.against(values), record["against"]["difference"], rtol=1e-6)
    np.testing.assert_allclose(module.between(values), record["pairs"]["difference"], rtol=1e-6)


def test_the_prices_in_the_words_come_from_tests_of_the_size_they_name(monkeypatch):
    assert [*answer.SIMULATED] == [*sizes(monkeypatch).ROWS, script("treat").ROWS]


@pytest.mark.parametrize("name", ["visit, effect", "revenue, effect", "revenue, no effect"])
def test_the_differences_of_a_trial_lie_near_their_true_values(name, monkeypatch):
    """On 100,000 rows, each within 5 standard errors of the true difference on the same rows."""
    module = script("treat")
    monkeypatch.setattr(module, "REPLICATES", 20)
    monkeypatch.setattr(module, "ROWS", 100_000)
    record, true = module.trial((name, 7)), module.true_values(name, 7, 100_000)
    assert record["zeros"] == pytest.approx({"visit, effect": 0.856, "revenue, effect": 0.971}.get(name, 0.976), abs=0.004)
    for family, contrast in (("against", module.against), ("pairs", module.between)):
        assert np.all(np.abs(record[family]["difference"] - contrast(true)) < 5 * np.array(record[family]["se"]))


def test_the_threshold_is_the_level_from_which_on_every_coverage_is_enough():
    module = script("few")
    enough = dict.fromkeys(module.ROWS, 0.95)
    assert module.threshold({"purchase": enough | {1: 0.7, 3: 0.92}, "amount": enough | {1: 0.7}}) == (5, True)
    assert module.threshold({"purchase": enough | {5: 0.929}, "amount": enough}) == (10, True)  # 1 and 3 do not count alone
    assert module.threshold({"purchase": enough, "amount": enough | {20: 0.92}}) == (20, False)


@pytest.mark.parametrize("outcome", ["purchase", "amount"])
def test_the_differences_with_few_outcomes_lie_near_their_true_values(outcome, monkeypatch):
    module = script("few")
    monkeypatch.setattr(module, "REPLICATES", 20)
    monkeypatch.setitem(module.ROWS, 20, 200_000)
    record, true = module.trial((outcome, 20, 7)), module.true_differences(outcome)
    assert np.all(np.abs(record["difference"] - true) < 5 * np.array(record["se"])) and 60 < record["below"] < 120


def test_a_verdict_with_enough_outcomes_counts_as_wrong_on_the_wrong_side_only():
    module = script("arms")
    cell = ("purchase", True, 0.9, "shares", 10)  # true signs of the first three differences: 1, 1, -1
    trials = [{"verdict": [1, 0, 1] + 7 * [0], "outcomes": [30, 9, 12] + 7 * [40]},
              {"verdict": [-1, 0, -1] + 7 * [0], "outcomes": [9, 9, 30] + 7 * [40]}, {"stopped": True}, {"stopped": True}]
    kinds = module.rates(cell, trials)
    assert kinds["nobody"]["wrong"] == {0: 0.25, 5: 0.25, 10: 0, 15: 0, 20: 0, 30: 0}
    assert kinds["everybody"]["wrong"] == {0: 0.25, 5: 0.25, 10: 0.25, 15: 0, 20: 0, 30: 0}
    assert kinds["nobody"]["right"][0] == kinds["everybody"]["right"][30] == 1 / 16  # of four trials with four differences
    without = module.rates(("purchase", False, 0.9, "shares", 10), trials)
    assert without["nobody"]["wrong"][0] == 0.5 and without["nobody"]["right"][0] == 0


def test_the_threshold_holds_in_every_purchase_cell_for_every_judged_kind():
    module = script("arms")
    cell = lambda outcome, kind, *wrong: {"outcome": outcome, "bound": 0.07,
                                          "kinds": {kind: {"wrong": dict(zip(module.CANDIDATES, wrong))}}}
    low = cell("purchase", "nobody", 0.2, 0.06, 0.05, 0.04, 0.03)
    assert module.threshold([low, cell("amount", "V3", *[0.5] * 5), cell("purchase", "V11", *[0.5] * 5)]) == (10, True)
    assert module.threshold([low, cell("purchase", "V3", 0.3, 0.2, 0.09, 0.07, 0.01)]) == (20, True)
    assert module.threshold([low, cell("purchase", "V3", 0.3, 0.06, 0.08, 0.05, 0.05)]) == (20, True)  # 10 does not count alone
    assert module.threshold([low, cell("purchase", "models", *[0.08] * 5)]) == (30, False)


@pytest.mark.parametrize("start", [("purchase", True, 0.5, "shares"), ("purchase", True, "unequal", "wide"), ("amount", True, 0.5, "cut")])
def test_the_signs_of_the_true_differences(start, monkeypatch):
    """On 200,000 rows no verdict is wrong, and most differences get one."""
    module = script("draws", monkeypatch)
    monkeypatch.setattr(module, "CELLS", [("wrong", 1, (*start, 200_000))])
    record, (models, shares) = module.trial((0, 9_000)), module.misses.TABLES[start[3]]
    assert not any(count for key, count in record.items() if key.endswith("wrong"))
    assert sum(count for key, count in record.items() if key.endswith("right")) > 0.6 * 2 * len(models) * len(shares)


@pytest.mark.parametrize("world", [("revenue, effect", 0.9), ("margin", 0.5)])
def test_the_true_differences_of_the_coverage_worlds(world, monkeypatch):
    """Every difference of a trial lies within 5 standard errors of the true one."""
    module = script("draws", monkeypatch)
    data, options, true = module.setting(next(i for i, cell in enumerate(module.CELLS) if cell[2] == world), 9_000)
    assert data["w"].mean() == pytest.approx(world[1], abs=0.03)
    out = compare(data, "w", "y", replicates=20, **options)
    tables = {"against": out["top"]["against"], "models": out["top"]} | (out["families"] if world[0] == "margin" else {})
    for name, family in tables.items():
        for p in family["pairs"]:
            assert abs(p["difference"] - true(name, p["a"], p["b"], p.get("share"))) < 5 * p["se"], (name, p)


def test_the_true_differences_from_nobody_and_everybody_are_those_of_d025(monkeypatch):
    module = script("draws", monkeypatch)
    treat, name = module.treat, "revenue, effect"
    _, _, true = module.setting(next(i for i, cell in enumerate(module.CELLS) if cell[2] == (name, 0.5)), 9_000)
    values = json.loads((module.HERE / "treat.json").read_text())["worlds"][name]["true values"]
    of = np.array([values[m] for m in treat.MODELS])
    assert [true("against", treat.MODELS[m], b, treat.SHARES[k]) for m, b, k in treat.AGAINST] == treat.against(of).tolist()
    assert [true("models", treat.MODELS[a], treat.MODELS[b], treat.SHARES[k]) for a, b, k in treat.PAIRS] == treat.between(of).tolist()


def test_a_trial_counts_wrong_right_and_covered_by_the_true_difference(monkeypatch):
    """Of four differences above, above, below and equal to 0, the verdicts 1, -1, 0 and 1. A table of the first alone is covered, and
    not with another whose true value lies above its interval, below it, or that is `few` and has none."""
    module = script("draws", monkeypatch)
    pair = lambda k, s, low, high: {"a": "a", "b": "b", "share": k, "separated": s, "few": low is None, "low": low, "high": high}
    pairs = [pair(0, 1, 0.5, 2), pair(1, -1, -2, -1), pair(2, 0, None, None), pair(3, 1, 1, 2)]
    models = pairs[:1]
    monkeypatch.setattr(module, "compare", lambda *args, **options: {"top": {"against": {"pairs": pairs}, "pairs": models}})
    monkeypatch.setattr(module, "setting", lambda i, t: (None, {}, lambda table, a, b, share: [1, 1, -1, 0][share]))
    monkeypatch.setattr(module, "CELLS", [("coverage", 1, ("a world", 0.5))])
    assert module.trial((0, 0)) == {"few": 1, "against wrong": 1, "against right": 1, "against covered": 0,
                                    "models wrong": 0, "models right": 1, "models covered": 1}
    for other in (pair(0, 0, -1, 0.5), pair(0, 0, 1.5, 2), pairs[2]):
        models = [pairs[0], other]
        assert module.trial((0, 0))["models covered"] == 0, other


def test_the_margin_of_everybody_is_the_mean_effect(monkeypatch):
    module = script("draws", monkeypatch)
    _, _, mu0, mu1, _ = module.margin.margin(1_000_000, 50_000)
    assert np.mean(mu1 - mu0) == pytest.approx(module.MARGIN_OF_EVERYBODY, abs=0.02)


def test_the_added_worlds_have_no_effect_and_the_share_treated_that_they_name(monkeypatch):
    module = script("draws", monkeypatch)
    for name, _, _ in module.MORE + module.SHAPE:
        d = module.more(name, 60_000 if name.startswith("visits") else 300_000, np.random.default_rng(3))
        person = d.get("person", d.index)
        weight = np.where(d["w"] == 1, 1 / d["e"], 1 / (1 - d["e"])) * np.where(d["w"] == 1, 1, -1)
        mean = [np.average(d["y"][d["w"] == arm], weights=1 / (d["e"] if arm else 1 - d["e"])[d["w"] == arm]) for arm in (0, 1)]
        error = np.bincount(pd.factorize(person)[0], weight * (d["y"] - np.where(d["w"] == 1, mean[1], mean[0])))
        assert abs(mean[1] - mean[0]) < 4 * np.sqrt(np.sum(error**2)) / len(d), name
        share = 0.5 if "half" in name or "log-SD" in name else 0.8 if "80%" in name else 0.95 if "95%" in name or name in (
            "three tariffs", "uniform from 3 to 4") else 0.9
        assert name.startswith("estimated") or d["w"].mean() == pytest.approx(share, abs=0 if "fixed" in name else 0.01), name
        assert (d.groupby(person)["w"].nunique().max() == 1) == (name != "visits, treated by visit")


def test_the_last_worlds_are_what_d029_says_of_them(monkeypatch):
    """No score knows the effects, whose predictions are right; half of the rows in every store are treated, or ten stores but for a row."""
    module = script("draws", monkeypatch)
    known, by_row, whole = (module.more(name, 200_000, np.random.default_rng(3)) for name, _, _ in module.LAST)
    assert (known["mu1"].mean(), known["mu1"].std()) == pytest.approx((0, 3), abs=0.03)
    assert (known["y"] - known["w"] * known["mu1"]).std() == pytest.approx(1, abs=0.01)
    assert abs(known[["mu1", "x", "z"]].corr().to_numpy() - np.eye(3)).max() < 0.01
    assert known["w"].mean() == pytest.approx(0.5, abs=0.005)
    assert by_row.groupby("store")["w"].mean().tolist() == pytest.approx([0.5] * 20, abs=0.03)
    stores = whole.groupby("store")["w"].agg(["sum", "size"])
    assert sorted(np.minimum(stores["sum"], stores["size"] - stores["sum"])) == [0] * 19 + [1]
    assert sum(stores["sum"] > stores["size"] / 2) == 10 and stores["size"].max() > 5 * stores["size"].min()
    monkeypatch.setattr(module, "WRONG", 95_900_000)  # no seed of the run
    for name, _, _ in module.LAST:
        monkeypatch.setattr(module, "CELLS", [("wrong", 1, (name, "shares", 400))])
        assert module.trial((0, 9_000)) == {"few": 0, "against wrong": 0, "against right": 0, "models wrong": 0, "models right": 0}


class Here:
    """In place of a pool, the trials one after the other in this process."""
    __init__ = __exit__ = lambda self, *args: None
    __enter__ = lambda self: self
    imap = imap_unordered = staticmethod(lambda function, jobs, chunksize: map(function, jobs))


def test_the_cells_run_in_parts_give_the_result_of_one_run(tmp_path, monkeypatch, capsys):
    module = script("draws", monkeypatch)
    monkeypatch.setattr(module, "REPLICATES", 20)
    monkeypatch.setattr(module, "CELLS", [("wrong", 3, cell) for cell in module.MORE[5:8]])
    monkeypatch.setattr(module, "commit", lambda: {"commit": "a" * 40, "software": {"numpy": "2.5.5"}})
    monkeypatch.setattr(module.multiprocessing, "get_context", lambda method: type("", (), {"Pool": Here}))
    ran, trial = [], module.trial
    monkeypatch.setattr(module, "trial", lambda job: ran.append(job) or trial(job))
    whole, first, second, again = (tmp_path / f"{name}.jsonl" for name in ("whole", "first", "second", "again"))
    module.run(whole, range(3))
    module.run(second, range(1, 3))
    module.run(first, range(1))
    lines = second.read_text().splitlines(keepends=True)
    second.write_text(lines[0] + lines[1][:30])  # stopped while it wrote the last cell
    ran.clear()
    module.run(second, range(1, 3))
    assert sorted(ran) == [(2, 0), (2, 1), (2, 2)]  # the cell that was done is not run again
    module.merge(tmp_path / "one.json", [whole])
    module.merge(tmp_path / "parts.json", [second, first])
    assert (tmp_path / "one.json").read_text() == (tmp_path / "parts.json").read_text()

    def refused(*parts):
        with pytest.raises(SystemExit) as stop:
            module.merge(tmp_path / "no.json", parts)
        return str(stop.value)

    assert "cells missing: [0]" in refused(second) and "cells given twice: [1, 2]" in refused(whole, second)
    for old, new in (("a" * 40, "b" * 40), ("2.5.5", "2.5.4")):
        again.write_text(first.read_text().replace(old, new))
        assert f"commits: {'a' * 40} numpy 2.5" in refused(again, second) and not (tmp_path / "no.json").exists()
        begun = again.read_text()
        with pytest.raises(SystemExit, match=f"again.jsonl was begun with .*{new}.*; this is a{{40}} numpy 2.5.5"):
            module.run(again, range(3))
        assert again.read_text() == begun
    again.write_text(first.read_text().replace('"trials": 3', '"trials": 2'))
    assert "cells with another number of trials: [0]" in refused(again, second)


def test_the_run_needs_the_package_of_its_checkout(tmp_path, monkeypatch):
    """Not one installed from elsewhere, whose commit no one knows. The release runs this test with an installed wheel."""
    module = script("draws", monkeypatch)
    monkeypatch.setattr(module.uplift_compare, "__file__", str(Path(__file__).parents[1] / "src/uplift_compare/__init__.py"))
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **options: type("", (), {"returncode": 0, "stdout": "c" * 40}))
    assert module.commit()["commit"] == "c" * 40
    monkeypatch.setattr(module.uplift_compare, "__file__", str(tmp_path / "site-packages/uplift_compare/__init__.py"))
    with pytest.raises(SystemExit, match="site-packages.*install the one of this checkout"):
        module.commit()


def test_a_share_beyond_its_bound_is_named(monkeypatch):
    module = script("draws", monkeypatch)
    line = lambda i, stopped=0, **counts: {"cell": i, "counts": {"stopped": stopped} | {key.replace("_", " "): n for key, n in counts.items()}}
    assert module.CELLS[0][:2] == ("wrong", 1500) and module.CELLS[93][:2] == ("coverage", 1000) and module.CELLS[102][0] == "right"
    assert module.beyond(line(0, against_wrong=125, models_wrong=124, V11_wrong=900)) == ["against"]  # 8.33% and 8.27%
    assert module.beyond(line(93, against_covered=913, models_covered=914, V3_covered=914, against_wrong=900)) == ["against"]
    assert module.beyond(line(102, against_wrong=200)) == []
    assert module.beyond(line(0, stopped=75)) == [] and module.beyond(line(0, stopped=76)) == ["stopped"]  # of 1,500
    assert module.beyond(line(93, stopped=51, against_covered=914)) == ["stopped"]
    assert {module.CELLS[i][2] for i in range(154, 157)} == set(module.LAST) and module.beyond(line(156, models_wrong=125)) == ["models"]


@pytest.mark.parametrize("start", [("profit", False, 0.9), ("amount", "halved", 0.5), ("purchase", False, "by person"), ("orders", False, 0.9)])
def test_a_world_without_an_effect_has_equal_means_and_the_share_treated_that_it_names(start):
    module = script("misses")
    d = module.data((*start, "shares", 1_000_000), 5)
    treated, control = d["y"][d["w"] == 1], d["y"][d["w"] == 0]
    # the persons are independent, not their rows, whose variance is at most four times as large
    assert abs(treated.mean() - control.mean()) < 4 * 2 * np.sqrt(treated.var() / len(treated) + control.var() / len(control))
    assert d["w"].mean() == pytest.approx(0.5 if start[2] == 0.5 else 0.9, abs=0.005) and d.groupby("person")["w"].nunique().max() == 1


def test_the_count_is_that_of_the_records_of_d025():
    """D025's `outcomes` of a trial with shares and of one with the main table."""
    old, new = script("arms"), script("misses")
    with (Path(old.__file__).parent / "arms.jsonl").open() as f:
        records = {(r["cell"], r["trial"]): r for r in map(json.loads, f) if r["trial"] == 3}
    for i in (old.CELLS.index(("amount", True, 0.9, "shares", 20)), old.CELLS.index(("purchase", False, 0.8, "file", 30))):
        n = old.rows(*old.CELLS[i][2:])
        d = old.data(old.CELLS[i], 1_000_000 + 10_000 * i + 3, n)
        sides = [*old.AGAINST, *(("x", "random", s) for s in old.SHARES)] if old.CELLS[i][3] == "shares" else [("x", "random", None)] * 8
        assert [new.fewer(d, *side) for side in sides] == records[i, 3]["outcomes"]


def test_a_trial_with_several_wrong_verdicts_in_a_table_counts_once():
    module = script("misses")
    trials = [{"trial": 0, "given": [["against", "x", "nobody", 0.2, 1, True, 1.5, 30], ["against", "x", "everybody", 0.2, 1, True, 2.5, 30]]},
              {"trial": 1, "given": [["against", "x", "nobody", 0.2, 1, True, 1.9, 10], ["models", "x", "random", 0.2, 1, False, None, 0]]},
              {"trial": 2, "stopped": True}, {"trial": 3, "given": []}]
    rates = module.rates(trials)
    wrong = {kind: [by[rule]["wrong"] for rule in module.RULES] for kind, by in rates.items()}
    assert wrong == {"against": [0.5, 0.25, 0.5], "nobody": [0.5, 0.25, 0.5], "everybody": [0.25, 0.25, 0], "models": [0, 0, 0]}
    assert [rates["models"][rule]["right"] for rule in module.RULES] == [0.25, 0, 0]


def test_the_cells_are_distinct_and_the_judged_ones_have_no_verdict_to_give_but_in_the_cut():
    module = script("misses")
    assert len(set(module.CELLS)) == len(module.CELLS) == len(module.TRIALS)
    assert {cell[3] for cell in module.JUDGED if cell[1]} == {"cut"} and set(module.TRIALS[:len(module.JUDGED)]) == {1500}


def test_a_run_goes_on_from_the_lines_it_wrote(tmp_path, monkeypatch):
    """A last line that a stopped run left incomplete is run again, the others are not, and a run of other software stops."""
    module = script("runs", monkeypatch)
    monkeypatch.setattr(module, "made", lambda: {"package": "a"})
    monkeypatch.setattr(module.multiprocessing, "get_context", lambda method: type("", (), {"Pool": Here}))
    path, jobs, ran = tmp_path / "trials.jsonl", [(0, t) for t in range(5)], []
    square = lambda job: ran.append(job) or {"square": job[1] ** 2}
    module.run(path, square, jobs)
    whole = path.read_text()
    assert [json.loads(line) for line in whole.splitlines()] == [{"package": "a"}, *({"job": [0, t], "square": t * t} for t in range(5))]
    lines = whole.splitlines(keepends=True)
    path.write_text("".join(lines[:4]) + lines[4][:9])
    ran.clear()
    module.run(path, square, jobs)
    assert ran == [(0, 3), (0, 4)]
    assert path.read_text() == whole and path.with_suffix(".log").read_text().count("resume, 3 trials done, 2 left") == 1
    assert module.summarised(path, jobs) == ({"package": "a"}, [json.loads(line) for line in lines[1:]])
    with pytest.raises(SystemExit, match=r"lacks 1 of 6 trials, the first \(1, 0\)"):
        module.summarised(path, [*jobs, (1, 0)])
    monkeypatch.setattr(module, "made", lambda: {"package": "b"})
    with pytest.raises(SystemExit, match="was begun with"):
        module.run(path, square, jobs)


def test_the_true_v3_is_the_treated_share_times_the_area(monkeypatch):
    module = script("answers", monkeypatch)
    for treated in (0.1, 0.9):
        data = module.test("visit, effect", treated, 7, 400_000)
        out = compare(data, "w", "y", {m: m for m in ("m0", "m2")}, replicates=20, primary="V3")["families"]["V3"]["pairs"][0]
        areas = module.areas("visit, effect", 1)
        assert abs(out["difference"] - treated * (areas["m0"] - areas["m2"])) < 5 * out["se"] and areas["m0"] > areas["m2"] > areas["m1"]
    assert set(module.areas("visit, no effect", 1).values()) == {0.0}


def test_the_summary_of_the_answers_counts_what_the_plans_earn(monkeypatch):
    """Four tests with an effect: two say which share to treat, one of them a share that earns less, and two do not say. The second of
    these would treat nobody."""
    module = script("answers", monkeypatch)
    monkeypatch.setattr(module, "areas", lambda name: {"m0": 0.3, "m1": 0.1, "m2": 0.2})
    name, best = "visit, effect", max(module.value("visit, effect", m, s) for m in ("m0", "m1", "m2") for s in module.treat.SHARES)
    cell = module.CELLS.index((name, 0.5))
    assert best == module.value(name, "m0", 0.5) > module.value(name, "everybody", 1) > 0 == module.value(name, "nobody", 1)
    no, some = [0] * 31, [1] + [0] * 30
    of = lambda says, plan, largest, shares, v3: {"c": [3, 3], "without": [2.5, 3], "shares": shares, "before": some[:-1], "V3": v3, "says": says,
                                                  "plan": plan, "largest": largest}
    records = [of("share", ["m0", 0.5], ["m0", 0.5], some, [1, 1, -1]), of("share", ["m1", 0.1], ["m0", 0.5], no, [0, 0, 1]),
               of("open", ["m0", 0.5], ["m0", 0.5], no, [0, 0, 0]), of("open", ["nobody", 1], ["nobody", 1], [-1] + no[:-1], [0, 0, 0])]
    c = module.cell(cell, records)
    part = module.value(name, "m1", 0.1) / best
    assert c["by the rule"] == pytest.approx((1 + part) / 4) and c["by the largest estimate"] == pytest.approx(3 / 4)
    assert c["by the largest estimate where the test does not say"] == pytest.approx(1 / 2) and c["says"]["open"] == 0.5
    assert (c["wrong verdict, shares"], c["wrong verdict, V3"], c["wrong advice"]) == (0.25, 0.25, 0)
    assert c["c with the row over c without"] == pytest.approx(1.1) and c["right verdicts with the row over those without"] == 1 / 4
    loses = module.cell(module.CELLS.index(("visit, no effect", 0.5)), [records[0] | {"V3": [0, 0, 0]}, records[3] | {"V3": [0, 0, 0]}])
    assert loses["by the largest estimate"] == pytest.approx(0.5 / 2) and loses["wrong advice"] == 0.5  # half of the tests lose the cost of a half


def test_the_estimate_of_a_named_share_is_that_of_the_answer(monkeypatch):
    """named() draws the test of a trial again, and gives the row's estimate and whether its interval holds the true gain."""
    module = script("named", monkeypatch)
    for cell, t in ((1, 0), (1, 1), (8, 0)):
        name, treated = module.answers.CELLS[cell]
        seed = module.answers.SEED + 10_000 * cell + t
        out = compare(module.answers.test(name, treated, seed), "w", "y", {m: m for m in module.treat.MODELS}, replicates=20, seed=seed,
                      primary="V3", top=[0.5], cost=module.treat.WORLDS[name][2])["top"]["against"]
        row = next(p for p in out["pairs"] if (p["a"], p["b"], p["share"]) == ("m1", "nobody", 0.5))
        i, estimate, true, held, *_ = module.named({"job": [cell, t], "plan": ["m1", 0.5], "c": out["c"]})
        assert i == cell and estimate == pytest.approx(row["difference"]) and held == (row["low"] <= true <= row["high"])
        for end in ("low", "high"):  # an interval that ends at the estimate holds the true gain only if it is on the other side
            assert module.named({"job": [cell, t], "plan": ["m1", 0.5], "c": [0, 9] if end == "low" else [9, 0]})[3] == ((true >= estimate) == (end == "low"))


def test_the_strata_have_no_effect_and_the_signs_are_those_of_the_true_differences(monkeypatch):
    module = script("strata", monkeypatch)
    for parts in ("weeks", "countries", "weeks, customers"):
        d = pd.concat([module.data(False, parts, "purchase", s)[0].assign(test=s) for s in range(30)])
        mean = d.groupby(["test", "part", "w"])["y"].agg(["mean", "size"]).unstack()
        assert abs(((mean["mean"][1] - mean["mean"][0]) * mean["size"].sum(axis=1)).sum() / len(d)) < 0.002
        assert np.abs(d.groupby(["test", "part"])["w"].mean() - d.groupby(["test", "part"])["e"].first()).max() < 0.2
    # with an effect, the gain of each plan from the probabilities of a purchase: half of it goes in the cost
    d, rate, _ = module.data(True, "weeks", "purchase", 3)
    gain = 0.5 * rate[d["part"]] * np.exp(0.8 * d["x"] - 0.32)
    cost = 0.25 * rate.mean()
    value = lambda m, share: 0 if m == "nobody" else gain.mean() - cost if m == "everybody" else (gain * (d[m].rank(ascending=False) <= share * len(d))).mean() - cost * share
    for share in (0.2, 0.8):
        for a, b in (("x", "nobody"), ("x", "everybody"), ("z", "nobody"), ("z", "everybody"), ("x", "z")):
            true = module.misses.sign(("purchase", True, 0.5, "shares", 0), *({"z": "random"}.get(m, m) for m in (a, b)), share)
            assert true == np.sign(value(a, share) - value(b, share)), (a, b, share)


def test_customers_treated_as_a_whole_stop_the_check_and_rows_treated_one_by_one_do_not(monkeypatch):
    module = script("rows", monkeypatch)
    for i, (kind, _, _) in enumerate(module.CELLS):
        if kind in ("one by one", "as a whole", "a part of the rows"):
            said = module.trial((i, 9_500))
            assert said == {"one by one": {"said": 0, "stop": 0}, "as a whole": {"said": 1, "stop": 1}}.get(kind, {"said": 1, "stop": 0})


@pytest.mark.parametrize("found, trials, within", [(0.704, 300, True), (0.703, 300, False), (0.896, 300, True), (0.897, 300, False), (0.92, 100, True)])
def test_the_band_of_the_tests_that_find_the_difference(found, trials, within, monkeypatch):
    assert script("detect", monkeypatch).within(found, trials) == within


def test_the_third_check_of_the_note_draws_new_files_and_has_the_threshold_of_the_first(monkeypatch):
    """D036: the seeds are new to columns.trial() too, 99% is asked of each kind, and a name where there is no column to name fails."""
    module = script("drift", monkeypatch)
    assert module.columns.SEED == module.SEED == 180_000_000
    cell = lambda kind, named, right: {"kind": kind, "named": named, "the right column alone": right, "trials": 2000}
    assert [module.failed(cell("drift", 2000, right)) for right in (1979, 1980)] == [True, False]
    assert [module.failed(cell(kind, 1, 0)) for kind in ("even", "small parts", "parts of 100")] == [True, True, False]
    assert not module.failed(cell("even", 0, 0))


def test_the_check_of_the_line_on_two_values_has_the_files_and_the_rule_of_d057(monkeypatch):
    """A 1 that sets the share comes with 20 points more treated people, and the share of all is the one of the cell. In the made-up tests the mail does
    nothing for spending while more people are treated in the club. No name is allowed where nothing sets the share, and 99% is asked of each kind."""
    module = script("flags", monkeypatch)
    monkeypatch.setattr(module, "LARGE", (90_000, 100_000))
    for kind, rate, _, treated in module.CELLS:
        if kind == "sets the share":
            d, w, _ = module.flags((kind, rate, module.LARGE, treated), np.random.default_rng(0))
            one, rate = d["flag"].isin([1, "yes"]).to_numpy(), 0.3 if rate == module.BLANK else rate
            assert w.mean() == pytest.approx(treated, abs=0.01) and w[one].mean() - w[~one].mean() == pytest.approx(0.2, abs=0.03) and one.mean() == pytest.approx(rate, abs=0.01)
    d = module.shop(("verdicts", "apart", "purchase", 400_000), np.random.default_rng(0))
    share, bought = d.groupby("vip")["w"].mean(), d.groupby(["vip", "w"])["y"].mean().unstack()
    assert [*share] == pytest.approx([0.45, 0.65], abs=0.005) and d["vip"].mean() == pytest.approx(0.3)
    assert bought[1].to_numpy() == pytest.approx(bought[0].to_numpy(), abs=0.003) and bought[0][1] > 1.5 * bought[0][0]
    cell = lambda kind, named, alone=0: {"kind": kind, "any named": named, "named alone": alone, "trials": 2000}
    assert [module.failed(cell("sets the share", 2000, alone)) for alone in (1979, 1980)] == [True, False]
    assert [module.failed(cell(kind, 1)) for kind in ("even", "few rows", "mail", "verdicts")] == [True, False, False, False] and not module.failed(cell("even", 0))


def test_the_harm_has_the_true_values_that_its_tests_show(monkeypatch):
    """On 200,000 rows each share and everybody lies within 5 standard errors of its true difference from nobody, and all lose more than the cost."""
    module = sizes(monkeypatch)
    for name in module.HARM:
        cost = module.treat.WORLDS[name][2]
        out = compare(module.answers.test(name, 0.5, 7, 200_000), "w", "y", {m: m for m in module.treat.MODELS}, replicates=20, primary="V3",
                      top=module.treat.SHARES, cost=cost)
        for p in out["top"]["against"]["pairs"]:
            if p["b"] == "nobody":
                true = module.value(name, p["a"], p["share"])
                assert abs(p["difference"] - true) < 5 * p["se"] and true < -cost * p["share"], (name, p["a"], p["share"])
        assert module.value(name, "nobody", 1) == 0


def test_the_largest_estimate_is_counted_where_the_test_does_not_say(monkeypatch):
    """Four tests and one that is stopped: one names a share, three do not say, and one of these would treat nobody."""
    module = sizes(monkeypatch)
    records = [{"says": "share", "plan": ["m1", 0.5]}, {"says": "open", "plan": ["m0", 0.1]}, {"says": "open", "plan": ["everybody", 1]},
               {"says": "open", "plan": ["nobody", 1]}, {"stopped": 1}]
    cell = lambda name: module.cell(module.CELLS.index((6000, name, 0.9)), records)
    value = lambda name, *plan: module.value(name, *plan)
    for name, best, more in (("visit, effect", value("visit, effect", "m0", 0.5), 0), ("visit, no effect", 0, 0), ("visit, harm", 0, 2 / 3)):
        c, two = cell(name), value(name, "m0", 0.1) + value(name, "everybody", 1)
        unsaid, every = c["where the test does not say"], c["all tests"]
        assert (c["best plan"], unsaid["tests"], c["stopped"], c["says"]["open"]) == (best, 3, 1, 3 / 5)
        assert unsaid["part"] == pytest.approx(two / 3 / (best or -0.03)) and unsaid["treats nobody"] == pytest.approx(1 / 3)
        assert unsaid["less that of everybody"] == pytest.approx(two / 3 - value(name, "everybody", 1))
        assert (unsaid["loses"], unsaid["loses more than the cost"]) == pytest.approx((0 if best else 2 / 3, more))
        assert every["the answer alone"] == pytest.approx(value(name, "m1", 0.5) / 4)
        assert every["the answer with the largest estimate"] == pytest.approx((value(name, "m1", 0.5) + two) / 4)


def test_the_numbers_of_a_size_come_from_cells_with_enough_tests_that_do_not_say(monkeypatch):
    module = sizes(monkeypatch)
    cell = lambda world, part, tests=100, rows=6000: {"rows": rows, "world": world, "where the test does not say": {"tests": tests, "part": part}}
    cells = [cell("visit, effect", 0.9), cell("revenue, effect", 0.6), cell("visit, effect", 0.1, 99), cell("visit, no effect", 0.2),
             cell("revenue, no effect", 0.3), cell("revenue, no effect", 0.8, rows=3000), cell("visit, harm", 0.4)]
    assert module.numbers(cells, 6000) == {"earned": [0.6, 0.9], "lost": 0.3, "lost by harm": 0.4}
    assert module.numbers(cells[:-1], 6000)["lost by harm"] is None
    assert module.numbers(cells, 3000) is None and module.numbers(cells[:3], 6000) is None


def test_the_check_of_the_own_costs_counts_a_table_once_and_knows_each_side(monkeypatch):
    module = script("own", monkeypatch)
    monkeypatch.setattr(module.answers, "areas", lambda name: {"m0": 0.3, "m1": 0.1, "m2": 0.2})
    cell = ("scored", "visit", "lost", 6000, 0.5)  # every share loses, everybody loses more, and a model that ranks well loses more than one that does not
    true = module.signs(cell)
    assert true["V3"].tolist() == [-1, -1, 1] and set(true["against"][:5]) == {-1} == {true["against"][-1]} and set(true["against"][5:10]) == {1}
    pairs = lambda n, **given: [{"separated": given.get(f"at{k}", 0)} for k in range(n)]
    out = lambda against, v3: {"top": {"against": {"pairs": against}, "pairs": pairs(15)}, "families": {"V3": {"pairs": v3}}}
    assert module.wrong(out(pairs(31, at0=-1, at5=1), pairs(3, at2=1)), cell) == []
    assert module.wrong(out(pairs(31, at0=1, at1=1), pairs(3, at2=-1)), cell) == ["against", "V3"]
    i = module.CELLS.index(cell)
    truth = np.array([*(module.value(cell, m, s) for m in module.treat.MODELS for s in module.treat.SHARES), module.value(cell, "everybody", 1)])
    of = lambda shift, *tables: {"wrong": tables, "gains": (truth + shift).tolist(), "few": 0}
    c = module.cell(i, [of(0.03, "against", "V3"), of(0.01, "against"), of(0.03), of(0.01), {"stopped": 1}])
    assert (c["wrong"], c["stopped"]) == ({"against": 2 / 5, "models": 0, "V3": 1 / 5}, 1)
    assert c["furthest from the true gain, in standard errors"] == pytest.approx(0.02 / (0.01 * np.sqrt(4 / 3) / 2))


def test_the_line_beside_a_number_is_that_of_the_number_and_a_point(monkeypatch):
    module = script("own", monkeypatch)
    beside = {"wrong with a number": {"against": 0.0, "models": 0.01, "V3": 0.12}}
    assert [module.limit(beside, table) for table in ("against", "models", "V3")] == pytest.approx([0.01, module.misses.bound(1000), 0.13])
    assert module.limit({}, "against") == module.misses.bound(1000) == pytest.approx(0.0861, abs=1e-4)


@pytest.mark.parametrize("start", [("scored", "revenue", "even"), ("coupon", "purchase", "even")])
def test_the_gains_before_the_cost_are_those_of_the_tests(start, monkeypatch):
    """On 400,000 rows and without a cost each share and everybody lies within 5 standard errors of what it truly earns, which is above 0."""
    module = script("beside", monkeypatch)
    cell = (*start, 400_000, 0.5)
    data, models, shares = module.own.test(cell, 7)
    pairs = compare(data, "w", "y", {m: m for m in models}, replicates=20, primary="V3", top=shares)["top"]["against"]["pairs"]
    for p in pairs:
        true = module.before(cell, p["a"], p["share"])
        assert p["b"] != "nobody" or 0 < true and abs(p["difference"] - true) < 5 * p["se"], (p["a"], p["share"])
    row = {"a": "x", "b": "everybody", "share": 0.5, "low": 1, "high": 2, "few": False}
    value = lambda plan, share: {"x": 3, "everybody": 1.5}[plan] * share  # 1.5 less 1.5, below the interval; then above it, and in it
    assert module.missed([row, row | {"high": -1, "low": -2}, row | {"low": -1}, row | {"few": True}], value) == [["x", "everybody", 0.5, 1], ["x", "everybody", 0.5, -1]]


@pytest.mark.parametrize("outcome, world, times", [("visit", (), None), ("revenue", (), None), ("revenue", (0.03, 2, 1.5), 2), ("revenue", (0.0057, 2.2, 0.9), 2.2)])
def test_a_treatment_that_earns_its_cost_leaves_no_difference(outcome, world, times, monkeypatch):
    """On 400,000 rows, where the treatment raises the rate, every difference lies within 5 standard errors of 0. The rates and the spread of
    the amounts are those asked for."""
    module = script("equal", monkeypatch)
    data, cost = module.test(400_000, outcome, 0.5, 7, *world)
    treated, control = ((data["y"][data["w"] == arm] > 0).mean() for arm in (1, 0))
    assert treated > 1.1 * control
    if world:
        assert (control, treated / control, np.log(data["y"][data["y"] > 0]).std()) == (pytest.approx(world[0], rel=0.1), pytest.approx(times, rel=0.1), pytest.approx(world[2], rel=0.03))
    out = compare(data, "w", "y", {m: m for m in module.treat.MODELS}, replicates=20, primary="V3", top=module.treat.SHARES, cost=cost)
    for p in [*out["top"]["against"]["pairs"], *out["top"]["pairs"], *out["families"]["V3"]["pairs"]]:
        assert abs(p["difference"]) < 5 * p["se"], (p["a"], p["b"], p.get("share"))


@pytest.mark.parametrize("cell", [1, 2])
def test_people_who_stay_leave_no_difference_either(cell, monkeypatch):
    module = script("again", monkeypatch)
    _, treated, rate, more = module.STAY[cell]
    data, options = module.stay(100_000, treated, rate, more, 7)
    stays = [data["y"][data["w"] == arm].mean() for arm in (0, 1)]
    assert stays == [pytest.approx(rate, abs=0.01), pytest.approx(rate + more, abs=0.01)]
    out = compare(data, "w", "y", {m: m for m in module.treat.MODELS}, replicates=20, primary="V3", top=module.treat.SHARES, **options)
    assert all(abs(p["difference"]) < 5 * p["se"] for p in out["top"]["against"]["pairs"])


def test_the_wrong_verdicts_are_counted_by_table_and_by_side(monkeypatch):
    module = script("equal", monkeypatch)
    of = lambda bought, says="open", **wrong: {"wrong": {name: wrong.get(name, []) for name in module.TABLES}, "bought": bought, "says": says}
    row = ["m0", "everybody", 0.9, 1]
    c = module.cell(0, [of(5, "share", against=[row, ["m1", "everybody", 0.9, 1], ["everybody", "nobody", 1.0, -1]]), of(7, against=[row], V3=[["m0", "m1", None, 1]]),
                        of(9), {"stopped": 1}])
    assert c["wrong"] == {"against": 0.5, "models": 0, "V3": 0.25, "any": 0.5} and c["says"] == {"share": 0.25, "everybody": 0, "nobody": 0, "open": 0.5}
    assert c["verdicts against nobody and everybody"] == [["share - everybody", 0.9, 1, 3], ["everybody - nobody", 1.0, -1, 1]]
    assert (c["stopped"], c["bought in the smaller arm"][1]) == (1, 7)


def test_a_test_with_several_wrong_verdicts_counts_once_and_the_rule_takes_those_of_two_people(monkeypatch):
    module = script("rise", monkeypatch)
    of = lambda *against, says=("open", "open"): {"against": [list(v) for v in against], "models": 0, "V3": len(against), "bought": 9, "says": says}
    c = module.cell(1, [of(("m0", "everybody", 0.9, 1, 2), ("m1", "everybody", 0.9, 1, 5), says=("share", "share")), of(("m2", "everybody", 0.9, 1, 2)),
                        of(("everybody", "nobody", 1.0, -1, 40), says=("nobody", "open")), of(), {"stopped": 1}])
    assert (c["rows"], c["times"], c["stopped"], c["wrong without the rule and with it"]) == (6000, 2, 1, [0.6, 0.4])
    assert c["tests with a wrong verdict, by verdict"] == [["a share", "everybody", 0.9, 1, 0.4], ["everybody", "nobody", 1.0, -1, 0.2]]
    assert [s["nobody"] for s in c["says"]] == [0.2, 0] and c["treated who bought behind a wrong verdict"][1] == 3.5 and c["wrong, V3"] == 0.6
    assert module.interval(137, 1000) == pytest.approx([0.1171, 0.1597], abs=1e-4)


def test_the_treated_buyers_behind_a_verdict_are_those_whom_its_sides_treat_differently(monkeypatch):
    """Ten people in the order of the score, of whom the treated ones with an outcome above 0 are the 1st, the 2nd, the 6th and the 10th."""
    module = script("buyers", monkeypatch)
    data = pd.DataFrame({"m0": np.arange(10, 0, -1), "w": [1, 1, 1, 0, 0, 1, 0, 1, 0, 1], "y": [3.0, 1, 0, 2, 2, 5, 0, 0, 9, 1]})
    rows = [("m0", "nobody", 0.1), ("m0", "nobody", 0.5), ("m0", "everybody", 0.5), ("m0", "everybody", 0.9), ("m0", "everybody", 0.95), ("everybody", "nobody", 1.0)]
    assert [module.bought(data, *row) for row in rows] == [1, 2, 2, 1, 1, 4]
    found = [(0, 9, None), (0, 9, 0), (0, 9, 2), (0, 9, 3)]
    assert [module.wrong(found, 5, least) for least in (0, 1, 3, 4)] == [3 / 5, 2 / 5, 1 / 5, 0]


def test_the_verdicts_are_counted_on_the_tests_that_gave_them(monkeypatch):
    """The new seeds are not those of the first count, and a trial's test is drawn again as it was."""
    module = script("buyers", monkeypatch)
    assert len(set(module.SEEDS.values())) == 3 and module.SEEDS["equal"] == module.equal.SEED
    for name, seed in module.SEEDS.items():
        monkeypatch.setattr(module.equal, "SEED", seed)
        with (module.runs.HERE / "equal.jsonl").open() as f:
            record = next(r for r in map(json.loads, f) if r.get("job", [9])[0] == 0 and "stopped" not in r)
        data, _ = module.equal.test(*module.equal.CELLS[0], module.equal.SEED + record["job"][1])
        assert (int((data["y"][data["w"] == 1] > 0).sum()) == record["bought"]) == (name == "equal")


def test_the_shares_get_the_intervals_of_the_checks_of_d049_and_d053(monkeypatch):
    """Those of wider.py with the people of carry.py in place of 20, on tests of its cells that went through compare(), from their seeds: customers treated
    as one and visit by visit, chances of treatment of their own, returns, predictions, and a gain or loss in every row."""
    module, carriers = script("wider", monkeypatch), script("carry", monkeypatch).carriers
    of, table = module.package.draw, lambda data, options, seed: compare(
        data, "w", "y", {m: m for m in module.treat.MODELS}, replicates=module.REPLICATES, seed=seed, primary="V3", top=module.treat.SHARES, **options)["top"]["against"]
    cells = [i for i, (kind, _, cell) in enumerate(module.CELLS) if kind == "special" and cell[1] == 3000]
    assert len(cells) == len(module.SPECIAL)
    for i in cells:
        seed = module.SEED["run"] + 10_000 * i
        data, options = module.special(*module.CELLS[i][2], seed)
        ours = table(data, options, seed)
        with monkeypatch.context() as patch:
            patch.setattr(module.package, "draw", lambda *args, cost=None, beside=0: of(*args, beside=beside) if cost is None else module.draw(*args, True, cost, True))
            size = (data["y"] - data.groupby("w")["y"].transform("median")).abs()
            patch.setattr(module, "ARM", 20 * carriers(size[size > 0]))
            theirs = table(data, options, seed)
        assert [p["separated"] for p in ours["pairs"]] == [p["separated"] for p in theirs["pairs"]]
        ends = lambda of: [p[end] for p in of["pairs"] for end in ("low", "high")]
        assert ends(ours) == pytest.approx(ends(theirs), rel=1e-9)


def test_the_taken_verdicts_are_those_of_the_cells_beyond_the_line(monkeypatch):
    """Of 300 right verdicts one cell loses 30, a tenth, and one 31; a third with 99 is not judged, and a stopped test counts nowhere."""
    sizes(monkeypatch)
    module = script("taken", monkeypatch)
    of = lambda cell, *right: [{"job": [cell, t], "right": list(r)} for t, r in enumerate(right)]
    records = [*of(0, (200, 170), (100, 100)), *of(1, (200, 170), (99, 98), (1, 1)), *of(2, (99, 0)), {"job": [1, 9], "stopped": 1}]
    assert module.beyond(records) == {1: (31, [(1, 0), (1, 1)])}
    said = [module.saying(*row) for row in (("m0", "everybody", 1), ("m0", "everybody", -1), ("m1", "nobody", -1), ("everybody", "nobody", 1))]
    assert said == ["a share beats everybody", "everybody beats a share", "nobody beats a share", "everybody beats nobody"]
    data = module.answers.test("visit, harm", 0.1, module.sizes.SEED + 120_018, 3000)  # test 18 of cell 12, and of cell 54 test 0 of answers.py
    assert module.counted({"job": [12, 18], "right": [25, 16]}) == ("harm", (data["y"] * data["w"] > 0).sum(), [25, 16])
    data = module.answers.test(*module.answers.CELLS[0], module.answers.SEED)
    assert module.counted({"job": [54, 0], "right": [3, 2]}) == ("effect", (data["y"] * data["w"] > 0).sum(), [3, 2])


def test_the_rule_reaches_the_tests_with_a_row_that_fewer_than_three_treated_people_decide(monkeypatch):
    """Of 20 people in the order of the score the first 10, the 18th and the 19th are treated, and the first 3 and these two bought. The 20th, a control
    person, decides a row only after buying too."""
    module = script("reach", monkeypatch)
    at = np.arange(20)
    data = pd.DataFrame({"m": -at, "w": ((at < 10) | (at == 17) | (at == 18)).astype(int), "y": np.isin(at, (0, 1, 2, 17, 18)).astype(float), "person": np.where(at == 18, 17, at)})
    assert [module.fewest(data, ["m"], [share]) for share in (0.5, 0.1, 0.95)] == [2, 2, 5]
    assert [module.fewest(data, ["m"], [share], "person") for share in (0.5, 0.1, 0.95)] == [1, 2, 4]
    assert module.fewest(data.assign(y=data["y"] + (at == 19)), ["m"], [0.95]) == 0


def test_the_table_of_the_second_reader_is_that_of_the_records_and_of_d046(monkeypatch, capsys):
    module = script("reader")
    here = Path(module.__file__).parent
    monkeypatch.setattr("sys.argv", ["reader.py", "table"])
    module.main(here / "reader.jsonl")
    table = capsys.readouterr().out
    assert table == (here / "reader.md").read_text()
    rows = [[x.strip() for x in line.split("|")[1:-1]] for line in table.splitlines()[2:]]
    bought = [[float(x[k].rstrip("%")) for k in (9, 10)] for x in rows if x[5] == "purchase"]
    (without, ruled), worst = zip(*bought), max(bought)
    entry = (here.parents[1] / "DECISIONS.md").read_text("utf-8").split("- Seen for the rule: ")[1].split("\n")[0]
    assert len(bought) == 8 and re.findall(r"\d+\.\d", entry) == [f"{x:.1f}" for x in (min(without), max(without), min(ruled), max(ruled), *worst)]


def test_the_table_of_the_readers_four_designs_is_that_of_their_records_and_of_d047(monkeypatch, capsys):
    module = script("reader_rise", monkeypatch)
    here = Path(module.__file__).parent
    monkeypatch.setattr(module, "FILE", here / "reader-rise.jsonl")
    monkeypatch.setattr("sys.argv", ["reader_rise.py", "table"])
    module.main()
    table = capsys.readouterr().out
    assert table == (here / "reader-rise.md").read_text()
    rows = [[x.strip() for x in line.split("|")[1:-1]] for line in table.splitlines()[2:]]
    entry = (here.parents[1] / "DECISIONS.md").read_text("utf-8").split("- These shares are no upper limits.")[1].split("\n")[0]
    cells = {c["cell"]: c for c in json.loads((here / "rise.json").read_text())["cells"]}
    ours = [cells[i] for i in (8, 11, 16, 20)]  # the same designs
    assert [(x[1], x[2], x[4]) for x in rows] == [(f"{c['rows']:,}", f"{c['treated']:.0%}", str(c["spread"])) for c in ours] and [c["times"] for c in ours] == [x[3] for x in module.CELLS]
    here_wrong = [f"{100 * c['wrong without the rule and with it'][1]:.1f}" for c in ours]
    interval = [f"{100 * x:.1f}" for x in ours[0]["95% interval"][1]]
    theirs = [re.findall(r"[\d.]+(?=%)", x[8] + x[9]) for x in rows]
    assert re.findall(r"\d+\.\d(?=%)", entry) == [*theirs[0], here_wrong[0], *interval, *(x[0] for x in theirs[1:]), *here_wrong[1:]]
