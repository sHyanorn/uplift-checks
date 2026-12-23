"""The answer in words follows the rows (DECISIONS.md D031), and the size of the next test the detectable difference (D032)."""

import re

import numpy as np
import pandas as pd
import pytest

from uplift_compare import compare
from uplift_compare.answer import answer, decide, number, people
from uplift_compare.example import example


def row(a, b, difference, separated=0, share=None, se=0.01, seeds=True, few=False, detect=()):
    """A record whose interval is 3 SE wide on each side, or excludes 0 by as much as the verdict needs."""
    half = min(3 * se, abs(difference) / 2) if separated or not seeds else max(3 * se, 2 * abs(difference))
    return {"a": a, "b": b, "difference": difference, "separated": separated, "low": None if few else difference - half,
            "high": None if few else difference + half, "MDD_sim": 3.84 * se, "few": few, "to detect": list(detect)} | ({"share": share} if share else {})


def out(models, shares=None, everybody=(0.0, 0), cost=0.1, groups=10_000, values=None):
    """A result: `models`, the verdicts of the pairs of A, B, ...; `shares`, (model, share): (difference from nobody, verdict, difference
    from everybody, verdict)."""
    names = sorted({m for pair in models for m in pair})
    pairs = [row(a, b, 0.002 * (s or 1), s, se=0.001) for (a, b), s in models.items()]
    result = {"rows": 10_000, "groups": groups, "models": names, "values": {"V3": values or dict.fromkeys(names, 0.0)}, "families": {"V3": {"pairs": pairs}}}
    if shares is not None:
        rows = [row(m, b, x[2 * k], x[2 * k + 1], share) for (m, share), x in shares.items() for k, b in enumerate(("nobody", "everybody"))]
        result["top"] = {"cost": cost, "against": {"pairs": [*rows, row("everybody", "nobody", *everybody, 1.0)]}}
    return result


def lines(result):
    return answer(result, "spend").splitlines()


TWO = {("A", "B"): 1}


@pytest.mark.parametrize("models, line", [
    ({("A", "B"): 1}, "Model: A ranks people better than B (V3)."),
    ({("A", "B"): -1, ("A", "C"): 0, ("B", "C"): 1}, "Model: B ranks people better than A and C (V3)."),
    ({("A", "B"): 0}, "Model: the test does not tell A and B apart (V3). This test finds a difference of 0.00384 in 80% of cases; the 0.002 measured here takes about 37,000 people (--detect 0.002), or more, as a measured difference tends to be too high."),
    ({("A", "B"): 0, ("A", "C"): 1, ("B", "C"): 1},
     "Model: the test does not tell A and B apart (V3), and C ranks people worse. This test finds a difference of 0.00384 in 80% of cases; the 0.002 measured here takes about 37,000 people (--detect 0.002), or more, as a measured difference tends to be too high."),
    ({("A", "B"): 1, ("A", "C"): 0, ("B", "C"): -1},
     "Model: the test does not tell A and C apart (V3), and B ranks people worse. This test finds a difference of 0.00384 in 80% of cases; the 0.002 measured here takes about 37,000 people (--detect 0.002), or more, as a measured difference tends to be too high."),
    ({("A", "B"): 1, ("A", "C"): 0, ("B", "C"): 1}, "Model: no model beats A, and the test does not tell it from C (V3)."),
])
def test_the_model(models, line):
    assert lines(out(models)) == [line, "How many to treat: name shares with --top and the cost of treating a person with --cost."]


@pytest.mark.parametrize("separated, difference, line", [
    (1, 0.05, "Everybody: treating everybody pays: 50 [25, 75]."), (-1, -0.05, "Everybody: treating everybody loses: -50 [-75, -25]."),
    (0, 0.05, "Everybody: the test does not say whether treating everybody pays: 50 [-50, 150].")])
def test_everybody(separated, difference, line):
    assert lines(out(TWO, {("A", 0.1): (0.01, 0, -0.04, 0)}, (difference, separated)))[2] == line


BEATS_BOTH, BEATS_NOBODY = (0.04, 1, 0.03, 1), (0.04, 1, 0.01, 0)


@pytest.mark.parametrize("shares, everybody, kind, plan, text", [
    # a share beats nobody and everybody, and others pay too
    ({("A", 0.1): (0.02, 1, 0.01, 0), ("A", 0.5): BEATS_BOTH, ("A", 0.9): (0.03, 0, 0.02, 0)}, (0.01, 0), "share", ("A", 0.5),
     ["Share: treat the top 50% by A. It earns 40 [20, 60] more than treating nobody, and 30 [15, 45] more than treating everybody.",
      "The top 10% by A pays too, and no row says which share is best."]),
    # a share beats nobody, and the test does not tell it from everybody
    ({("A", 0.5): BEATS_NOBODY}, (0.03, 0), "share", ("A", 0.5),
     [("Share: treat the top 50% by A. It earns 40 [20, 60] more than treating nobody, and the test does not tell it from treating everybody: "
       "10 [-20, 40]. The test shows that this share pays, and not that everybody does.")]),
    ({("A", 0.5): (0.04, 1, 0.01, 0)}, (0.03, 1), "share", ("A", 0.5), " The test shows that both pay."),
    ({("A", 0.5): (0.04, 1, 0.05, 0)}, (-0.01, -1), "share", ("A", 0.5), " The test shows that this share pays and that everybody loses."),
    # everybody pays and has the largest estimate of the plans that do, although a share that is not shown to pay has a larger one
    ({("A", 0.5): BEATS_NOBODY, ("A", 0.9): (0.06, 0, 0.01, 0)}, (0.05, 1), "everybody", ("everybody", 1.0),
     ["Share: treat everybody. No share that is shown to pay has a larger estimate."]),
    # a share pays and everybody beats it, so everybody pays too
    ({("A", 0.5): (0.02, 1, -0.03, -1)}, (0.05, 0), "everybody", ("A", 0.5),
     ["Share: treat everybody. It earns more than the top 50% by A, which earns more than nobody."]),
    # every plan loses
    ({("A", 0.5): (-0.05, -1, 0.05, 1)}, (-0.1, -1), "nobody", ("A", 0.5), ["Share: treat nobody. Every share loses, and so does everybody."]),
    # the best share is of a model that another beats: taken only if no other plan is shown to pay
    ({("A", 0.5): (0.02, 1, 0.01, 0), ("B", 0.5): BEATS_NOBODY}, (0.01, 0), "share", ("A", 0.5), None),
    ({("A", 0.5): (0.02, 0, 0.01, 0), ("B", 0.5): BEATS_NOBODY}, (0.01, 0), "share", ("B", 0.5), None),
    ({("A", 0.5): (0.02, 0, 0.01, 0), ("B", 0.5): (0.04, 0, 0.03, 0)}, (0.01, 0), "open", ("A", 0.5), None),
    # the top share of 1 is everybody and no plan of its own
    ({("A", 0.5): BEATS_NOBODY, ("A", 1.0): (0.06, 1, 0, 0)}, (0.06, 1), "everybody", ("everybody", 1.0),
     ["Share: treat everybody. No share that is shown to pay has a larger estimate."]),
])
def test_the_share_to_treat(shares, everybody, kind, plan, text):
    result = out(TWO, shares, everybody)
    said, picked = decide(result)
    assert (said, (picked["a"], picked["share"])) == (kind, plan)
    assert text is None or (lines(result)[3].endswith(text) if isinstance(text, str) else lines(result)[3:] == text)


def test_both_ways_on_when_no_share_is_shown_to_pay():
    """This test finds 0.0384 in 80% of cases, and one that finds the largest estimate takes 10,000 x (0.0384 / 0.02)^2 people."""
    share, keep, treat = lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0)))[3:]
    assert share == "Share: no share is shown to pay. The largest estimate is that of the top 50% by A: 20 [-20, 60]. Two ways on:"
    assert keep == ("- keep what you do now and run a larger test. This one finds a gain of 38.4 in 80% of cases. For the smallest gain worth acting on, "
                    "--detect gives the people it takes: about 37,000 for the 20 measured here (--detect 0.02), and more in truth, as the largest estimate tends to be too high;")
    assert treat.startswith("- or treat the top 50% by A. In simulated tests ")
    assert " of the cost of everybody, here " in treat and ", here" not in lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, cost=0))[-1]
    # with a difference to detect the size is the one for it, for the model too
    detect = {("A", 0.5): (0.02, 0, 0.01, 0)}
    planned = out({("A", "B"): 0}, detect, (0.01, 0))
    for p, n in ((planned["families"]["V3"]["pairs"][0], 500), (planned["top"]["against"]["pairs"][0], 90_100)):
        p["to detect"] = [{"difference": 0.01, "size": n}]
    said = lines(planned)
    assert said[1].endswith(" apart (V3). A test of about 500 people finds a difference of 0.01 in 80% of cases.")
    assert said[4] == "- keep what you do now and test about 91,000 people, which finds a gain of 10 in 80% of cases;"


def test_the_command_in_the_words_gives_the_size_beside_it(trial):
    """The options of the block, taken as they are written, give the people that it names."""
    options = {"replicates": 50, "primary": "V3", "top": [0.1, 0.3], "cost": 0.12}
    said = compare(trial, "w", "y", {"B": "b0", "C": "constant"}, **options)["answer"]
    found = re.search(r"about ([\d,]+) for the ([\d.]+) measured here \(--detect ([\d.]+)\)", said)
    assert found, said
    size, gain, difference = found.groups()
    assert float(gain) == pytest.approx(1000 * float(difference))
    again = compare(trial, "w", "y", {"B": "b0", "C": "constant"}, detect=[float(difference)], **options)["answer"]
    assert f"test about {size} people, which finds a gain of {gain} in 80% of cases" in again


def test_no_estimate_above_nobody():
    share, keep, treat = lines(out(TWO, {("A", 0.5): (-0.02, 0, 0.01, 0)}, (-0.03, 0)))[3:]
    assert share == "Share: no share is shown to pay. No estimate is above 0. Two ways on:"
    assert keep.endswith("worth acting on, --detect gives the people it takes, as --detect 0.05 does for a gain of 50;") and treat.startswith("- or treat nobody. ")


def test_the_seeds_that_take_back_a_verdict_are_named():
    result = out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0))
    result["top"]["against"]["pairs"][0] |= {"low": 0.01, "high": 0.03}
    assert ": 20 [10, 30], but the training seeds differ in its sign. Two ways on:" in lines(result)[3]


def test_groups_are_not_people():
    assert lines(out(TWO, {("A", 0.5): BEATS_BOTH}, groups=5000))[0].startswith("Answer (gains per 1,000 rows, ")
    assert lines(out(TWO, {("A", 0.5): BEATS_BOTH}))[0] == ("Answer (gains per 1,000 people, treated or not, in units of spend, less the cost of "
                                                            "treating; 95% intervals)")


@pytest.mark.parametrize("x, text", [(0, "0"), (39.94, "39.9"), (-1234.5, "-1,230"), (0.00002512, "0.0000251"), (0.0026824, "0.00268"), (100.0, "100")])
def test_a_number_has_three_digits_and_no_exponent(x, text):
    assert number(x) == text


@pytest.mark.parametrize("n, text", [(7, "7"), (99, "99"), (101, "110"), (434_812, "440,000"), (430_000, "430,000")])
def test_a_number_of_people_is_rounded_up_to_two_digits(n, text):
    assert people(n) == text


@pytest.fixture(scope="module")
def trial():
    return example(rows=3000, seed=1)


MODELS = {"A": "a0", "B": "b0", "C": "c0"}


def test_the_size_to_detect_a_difference_is_where_it_is_the_detectable_one(trial):
    options = {"replicates": 50, "primary": "V3", "top": [0.3], "cost": 0.1}
    result = compare(trial, "w", "y", MODELS, detect=[0.01, 0.002], **options)
    rows = result["families"]["V3"]["pairs"] + result["top"]["pairs"] + result["top"]["against"]["pairs"]
    for k, x in enumerate((0.01, 0.002)):
        sizes = [p["to detect"][k]["size"] for p in rows]
        assert all(p["to detect"][k]["difference"] == x for p in rows)
        planned = compare(trial, "w", "y", MODELS, sizes=sizes, **options)
        again = planned["families"]["V3"]["pairs"] + planned["top"]["pairs"] + planned["top"]["against"]["pairs"]
        assert [p["at sizes"][n]["MDD_sim"] for n, p in enumerate(again)] == pytest.approx([x] * len(rows), rel=1e-3)
        assert all(p["at sizes"][n]["MDD_sim"] <= x for n, p in enumerate(again))
    assert [p | {"to detect": []} for p in rows] == [p | {"at sizes": []} for p in again]


def test_a_difference_without_an_interval_has_no_size():
    r = np.random.default_rng(5)
    a, w = r.normal(size=2000), r.integers(0, 2, 2000)
    data = pd.DataFrame({"w": w, "y": ((r.random(2000) < 0.04) & (a > 0)).astype(int), "a": a, "b": r.normal(size=2000)})
    result = compare(data, "w", "y", {"a": "a", "b": "b"}, replicates=50, top=[0.9], cost=0.003, detect=[0.01])
    few = next(p for p in result["top"]["against"]["pairs"] if (p["a"], p["b"]) == ("a", "everybody"))
    assert few["few"] and few["to detect"] == [{"difference": 0.01, "size": None}]
