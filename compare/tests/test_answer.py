"""The answer in words follows the rows (DECISIONS.md D031)."""

import re

import pytest

from uplift_compare import compare
from uplift_compare.answer import answer, decide, number, people
from uplift_compare.cli import table
from uplift_compare.example import example


def row(a, b, difference, separated=0, share=None, se=0.01, seeds=True, few=False):
    """A record whose interval is 3 SE wide on each side, or excludes 0 by as much as the verdict needs."""
    half = min(3 * se, abs(difference) / 2) if separated or not seeds else max(3 * se, 2 * abs(difference))
    return {"a": a, "b": b, "difference": difference, "separated": separated, "low": None if few else difference - half,
            "high": None if few else difference + half, "MDD_sim": None if few else 3.84 * se, "few": few, "at sizes": []} | ({"share": share} if share else {})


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
    ({("A", "B"): 0}, "Model: the test does not tell A and B apart (V3). This test finds a difference of 0.00384 in 80% of cases."),
    ({("A", "B"): 0, ("A", "C"): 1, ("B", "C"): 1},
     "Model: the test does not tell A and B apart (V3), and C ranks people worse. This test finds a difference of 0.00384 in 80% of cases."),
    ({("A", "B"): 1, ("A", "C"): 0, ("B", "C"): -1},
     "Model: the test does not tell A and C apart (V3), and B ranks people worse. This test finds a difference of 0.00384 in 80% of cases."),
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
    share, keep, treat = lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0)))[3:]
    assert share == "Share: no share is shown to pay. The largest estimate is that of the top 50% by A: 20 [-20, 60]. Two ways on:"
    assert keep == ("- keep what you do now and run a larger test. This one finds a gain of 38.4 in 80% of cases. --size 40000 prints the gain "
                    "for 40,000 people;")
    assert treat.startswith("- or treat the top 50% by A. In simulated tests ")
    assert " of the cost of everybody, here " in treat and ", here" not in lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, cost=0))[-1]
    assert lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, groups=4987))[4].endswith(". --size 20000 prints the gain for 20,000 groups;")


def test_the_command_in_the_words_prints_the_gain_of_a_larger_test(trial):
    """The option of the block, taken as it is written, adds a gain half as large to the row, as the test is four times as large."""
    options = {"replicates": 50, "primary": "V3", "top": [0.1, 0.3], "cost": 0.12}
    said = compare(trial, "w", "y", {"B": "b0", "C": "constant"}, **options)["answer"]
    gain, size = re.search(r"This one finds a gain of ([\d.]+) in 80% of cases\. --size (\d+) prints", said).groups()
    again = compare(trial, "w", "y", {"B": "b0", "C": "constant"}, sizes=[int(size)], **options)
    assert int(size) == 4 * len(trial) and "--size" not in again["answer"]
    column = f"MDD_sim at {int(size):,}"
    rows = [line.split() for line in table(again).splitlines() if line.startswith("B     ")]
    assert column in table(again) and f"{float(gain) / 2:.3g}" in {cell for row in rows for cell in row}


def test_the_detectable_gain_of_an_amount_is_less_certain():
    """D032: tests planned with it found a difference in revenue in 68% of cases, and in visits in 75% or more."""
    result = out({("A", "B"): 0}, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0)) | {"first value other than 0 and 1": {"row": 3, "value": 20.0}}
    said, about = lines(result), "in about 80% of cases, and in fewer when a few customers make most of the amount. "
    assert said[1].endswith(f". This test finds a difference of 0.00384 {about.strip()}")
    assert said[4].endswith(f". This one finds a gain of 38.4 {about}--size 40000 prints the gain for 40,000 people;")


def test_an_estimate_without_an_interval_has_no_detectable_gain():
    result = out({("A", "B"): 0}, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0))
    few = {"few": True, "low": None, "high": None, "MDD_sim": None}
    for p in (result["families"]["V3"]["pairs"][0], result["top"]["against"]["pairs"][0]):
        p |= few
    said = lines(result)
    assert said[1] == "Model: the test does not tell A and B apart (V3)."
    assert said[3:5] == ["Share: no share is shown to pay. The largest estimate is that of the top 50% by A: 20. Two ways on:",
                         "- keep what you do now and run a larger test;"]


def test_no_estimate_above_nobody():
    share, keep, treat = lines(out(TWO, {("A", 0.5): (-0.02, 0, 0.01, 0)}, (-0.03, 0)))[3:]
    assert share == "Share: no share is shown to pay. No estimate is above 0. Two ways on:"
    assert keep.endswith("prints the gain for 40,000 people;") and treat.startswith("- or treat nobody. ")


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
