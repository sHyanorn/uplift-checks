"""The answer in words follows the rows (DECISIONS.md D031)."""

import itertools
import re

import numpy as np
import pandas as pd
import pytest

from uplift_compare import compare
from uplift_compare.answer import SIMULATED, answer, decide, number, people
from uplift_compare.cli import table
from uplift_compare.example import example


def row(a, b, difference, separated=0, share=None, se=0.01, seeds=True, few=False, identical=False):
    """A record whose interval is 3 SE wide on each side, or excludes 0 by as much as the verdict needs."""
    half = min(3 * se, abs(difference) / 2) if separated or not seeds else max(3 * se, 2 * abs(difference))
    return {"a": a, "b": b, "difference": difference, "separated": separated, "low": None if few else difference - half,
            "high": None if few else difference + half, "MDD_sim": None if few else 3.84 * se, "few": few, "identical": identical, "at sizes": []} | ({"share": share} if share else {})


def out(models, shares=None, everybody=(0.0, 0), cost=0.1, groups=20_000, values=None):
    """A result: `models`, the verdicts of the pairs of A, B, ...; `shares`, (model, share): (difference from nobody, verdict, difference
    from everybody, verdict)."""
    names = sorted({m for pair in models for m in pair})
    pairs = [row(a, b, 0.002 * (s or 1), s, se=0.001) for (a, b), s in models.items()]
    result = {"rows": 20_000, "groups": groups, "models": names, "values": {"V3": values or dict.fromkeys(names, 0.0)}, "families": {"V3": {"pairs": pairs}}, "notes": []}
    if shares is not None:
        rows = [row(m, b, x[2 * k], x[2 * k + 1], share) for (m, share), x in shares.items() for k, b in enumerate(("nobody", "everybody"))]
        result["top"] = {"cost": cost, "against": {"pairs": [*rows, row("everybody", "nobody", *everybody, 1.0)]}}
    return result


def lines(result):
    return answer(result, "spend", "w").splitlines()


TWO = {("A", "B"): 1}


@pytest.mark.parametrize("models, line", [
    ({("A", "B"): 1}, "Model: A ranks people better than B (V3)."),
    ({("A", "B"): -1, ("A", "C"): 0, ("B", "C"): 1}, "Model: B ranks people better than A and C (V3)."),
    ({("A", "B"): 0}, "Model: the test does not tell A and B apart (V3). Between A and B this test finds a difference of 0.00384 in 80% of cases."),
    ({("A", "B"): 0, ("A", "C"): 1, ("B", "C"): 1},
     "Model: the test does not tell A and B apart (V3), and C ranks people worse. Between A and B this test finds a difference of 0.00384 in 80% of cases."),
    ({("A", "B"): 1, ("A", "C"): 0, ("B", "C"): -1},
     "Model: the test does not tell A and C apart (V3), and B ranks people worse. Between A and C this test finds a difference of 0.00384 in 80% of cases."),
    ({("A", "B"): 1, ("A", "C"): 0, ("B", "C"): 1}, "Model: no model beats A, and the test does not tell it from C (V3)."),
])
def test_the_model(models, line):
    assert lines(out(models)) == [line, "How many to treat: name shares with --top and the cost of treating a person with --cost."]


@pytest.mark.parametrize("separated, difference, line", [
    (1, 0.05, "Everybody: treating everybody pays: 25 to 75, estimate 50."), (-1, -0.05, "Everybody: treating everybody loses: -75 to -25, estimate -50. Before you act on this, check that a 1 in 'w' means treated and that a larger 'spend' is better."),
    (0, 0.05, "Everybody: the test does not say whether treating everybody pays: -50 to 150, estimate 50.")])
def test_everybody(separated, difference, line):
    assert lines(out(TWO, {("A", 0.1): (0.01, 0, -0.04, 0)}, (difference, separated)))[2] == line


BEATS_BOTH, BEATS_NOBODY = (0.04, 1, 0.03, 1), (0.04, 1, 0.01, 0)


@pytest.mark.parametrize("shares, everybody, kind, plan, text", [
    # a share beats nobody and everybody, and others pay too
    ({("A", 0.1): (0.02, 1, 0.01, 0), ("A", 0.5): BEATS_BOTH, ("A", 0.9): (0.03, 0, 0.02, 0)}, (0.01, 0), "share", ("A", 0.5),
     ["Share: treat the top 50% by A. It earns 20 to 60 more than treating nobody, estimate 40, and 15 to 45 more than treating everybody, estimate 30.",
      "The top 10% by A pays too, and no row says which share is best."]),
    # a share beats nobody, and the test does not tell it from everybody
    ({("A", 0.5): BEATS_NOBODY}, (0.03, 0), "share", ("A", 0.5),
     [("Share: treat the top 50% by A. It earns 20 to 60 more than treating nobody, estimate 40, and the test does not tell it from treating everybody: "
       "-20 to 40, estimate 10. The test shows that this share pays, and not that everybody does.")]),
    ({("A", 0.5): (0.04, 1, 0.01, 0)}, (0.03, 1), "share", ("A", 0.5), " The test shows that both pay."),
    ({("A", 0.5): (0.04, 1, 0.05, 0)}, (-0.01, -1), "share", ("A", 0.5), "more than treating nobody, estimate 40, and treating everybody loses."),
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


def test_a_share_of_a_model_that_ranks_worse_says_why_it_is_named():
    """Only a beaten model has a share that is shown to pay: the block names those that beat it, and in every other case has no such sentence."""
    why = "B ranks people worse than {0} over the whole test, but none of the shares of {0} is shown to pay."
    pays, open_ = (0.04, 1, 0.03, 1), (0.02, 0, 0.01, 0)
    last = lambda models, shares: lines(out(models, shares, (0.01, 0)))[3]
    assert last(TWO, {("A", 0.5): open_, ("B", 0.5): pays}) == (
        "Share: treat the top 50% by B. It earns 20 to 60 more than treating nobody, estimate 40, and 15 to 45 more than treating everybody, estimate 30. " + why.format("A"))
    three = {("A", "B"): 1, ("A", "C"): 0, ("B", "C"): -1}
    assert last(three, {("A", 0.5): open_, ("B", 0.5): pays, ("C", 0.5): open_}).endswith(" estimate 30. " + why.format("A and C"))
    # C is not told from B, so the model line does not set it above B
    assert last(three | {("B", "C"): 0}, {("A", 0.5): open_, ("B", 0.5): pays, ("C", 0.5): open_}).endswith(" estimate 30. " + why.format("A"))
    for models, shares in ((TWO, {("A", 0.5): pays, ("B", 0.5): open_}), (TWO, {("A", 0.5): pays, ("B", 0.5): pays}),
                           ({("A", "B"): 0}, {("A", 0.5): open_, ("B", 0.5): pays}), (TWO, {("A", 0.5): open_, ("B", 0.5): open_})):
        assert "worse than" not in "\n".join(lines(out(models, shares, (0.01, 0))))


def test_both_ways_on_when_no_share_is_shown_to_pay():
    share, keep, treat = lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0)))[3:]
    assert share == "Share: no share is shown to pay. The largest estimate is that of the top 50% by A: -20 to 60, estimate 20. Two ways on:"
    assert keep == ("- keep what you do now and run a larger test. This one finds a gain of 38.4 in 80% of cases. Half that gain needs four times the people: "
                    "--size 80000 prints the gain for 80,000;")
    assert treat.startswith("- or treat the top 50% by A. In simulated tests of 20,000 people as undecided as this one ")
    assert " of the cost of everybody, here " in treat
    assert lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, cost=0))[-1] == treat.split(", and lost")[0] + (  # no part of a cost of 0
        ". What it loses where the treatment does harm was not measured without a cost.")
    assert lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, groups=4987))[4].endswith(". Half that gain needs four times the groups: --size 20000 prints the gain for 20,000;")


@pytest.mark.parametrize("groups, size", [(2999, None), (3000, 3000), (5999, 3000), (6000, 6000), (9999, 6000), (10_000, 10_000), (19_999, 10_000),
                                          (20_000, 20_000), (1_000_000, 20_000)])
def test_the_price_is_that_of_the_largest_simulated_tests_that_are_no_larger(groups, size):
    last = lines(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0), groups=groups))[-1]
    if size is None:
        assert last == "- or treat the top 50% by A. What that earns or loses was not measured for tests of fewer than 3,000 people."
    else:
        least, most, lost, harm = (100 * (x or 0) for x in SIMULATED[size])
        assert last == (f"- or treat the top 50% by A. In simulated tests of {size:,} people as undecided as this one the largest estimate earned {least:.0f}% to {most:.0f}% of "
                        f"the best plan's gain where the treatment had an effect, and lost up to {lost:.0f}% of the cost of everybody, here {lost:.0f}, where it had none"
                        + ("." if size == 20_000 else f", and up to {harm:.0f}% where it did harm.") + " What it earns in a test as large as this one was not simulated." * (groups > 20_000))


def test_a_named_share_that_cuts_people_with_the_same_score_says_how_many_of_them():
    """A rule of ten values, where the top 25% are those with 9, 8 and half of those with 7, by lot. Of a few equal scores nothing is said (D060)."""
    r = np.random.default_rng(0)
    rule, w = np.arange(4000) % 10, r.integers(0, 2, 4000)
    data = pd.DataFrame({"w": w, "rule": rule, "other": r.normal(size=4000), "y": (r.random(4000) < 0.1 + 0.3 * w * (rule > 6)).astype(int)})
    said = lambda data, share: compare(data, "w", "y", {"rule": "rule", "other": "other"}, replicates=50, primary="V3", top=[share], cost=0.05)["answer"]
    cut = "The cut falls among 400 people with the same score, 7: treat 200 of them, drawn by lot. "
    assert f"Share: treat the top 25% by rule. {cut}It earns " in said(data, 0.25) and "The cut falls" not in said(data, 0.2)
    assert "with the same score, 7.123456789: treat 200 of them" in said(data.assign(rule=rule + 0.123456789), 0.25)
    undecided = answer(out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}), "spend", "w", cut=lambda model, share: {("A", 0.5): (400, 200, "7")}[model, share])
    assert f"\n- or treat the top 50% by A. {cut}In simulated tests" in undecided
    few = data.assign(rule=rule + np.arange(4000) // 40 / 1000)  # four people at each score, two of them in the top 1,002
    assert "Share: treat the top 25.05% by rule. It earns " in said(few, 0.2505)


S, E = "Share: treat the top 50% by A. It earns 20 to 60 more than treating nobody, estimate 40, ", "Everybody: "
OPEN, SMALL = "Share: no share is shown to pay. ", "What that earns or loses was not measured for tests of fewer than 3,000 people."
KEEP, STOP = "- keep what you do now and run a larger test", "- stop treating everybody if you do now, as that loses, and run a larger test"
FINDS = ". This one finds a gain of 38.4 in 80% of cases. Half that gain needs four times the people: --size 8000 prints the gain for 8,000;"
LARGEST = "The largest estimate is that of the top 50% by A: -20 to 60, estimate 20. Two ways on:"
# every outcome of decide() with every verdict on everybody that it can meet, and the block from the line on everybody on
READS = [
    ("nobody", -1, (-0.05, -1, 0.05, 1), -0.1, [E + "treating everybody loses: -130 to -70, estimate -100. Before you act on this, check that a 1 in 'w' means treated and that a larger 'spend' is better.", "Share: treat nobody. Every share loses, and so does everybody."]),
    ("everybody", 1, (0.03, 0, -0.02, 0), 0.05, [E + "treating everybody pays: 25 to 75, estimate 50.", "Share: treat everybody. No share that is shown to pay has a larger estimate."]),
    ("everybody", 0, (0.02, 1, -0.03, -1), 0.05, [E + "treating everybody pays, though its own row does not show it: -50 to 150, estimate 50.",
                                                 "Share: treat everybody. It earns more than the top 50% by A, which earns more than nobody."]),
    ("share", 1, (0.04, 1, 0.02, 1), 0.02, [E + "treating everybody pays: 10 to 30, estimate 20.", S + "and 10 to 30 more than treating everybody, estimate 20."]),
    ("share", 1, (0.04, 1, 0.02, 0), 0.02, [E + "treating everybody pays: 10 to 30, estimate 20.",
                                            S + "and the test does not tell it from treating everybody: -20 to 60, estimate 20. The test shows that both pay."]),
    ("share", 0, (0.04, 1, 0.02, 1), 0.02, [E + "the test does not say whether treating everybody pays: -20 to 60, estimate 20.", S + "and 10 to 30 more than treating everybody, estimate 20."]),
    ("share", 0, (0.04, 1, 0.02, 0), 0.02, [E + "the test does not say whether treating everybody pays: -20 to 60, estimate 20.",
                                            S + "and the test does not tell it from treating everybody: -20 to 60, estimate 20. The test shows that this share pays, and not that everybody does."]),
    ("share", -1, (0.04, 1, 0.06, 1), -0.02, [E + "treating everybody loses: -30 to -10, estimate -20. Before you act on this, check that a 1 in 'w' means treated and that a larger 'spend' is better.", S + "and 30 to 90 more than treating everybody, estimate 60."]),
    ("share", -1, (0.04, 1, 0.06, 0), -0.02, [E + "treating everybody loses: -30 to -10, estimate -20. Before you act on this, check that a 1 in 'w' means treated and that a larger 'spend' is better.", S + "and treating everybody loses."]),
    ("open", 0, (0.02, 0, 0.01, 0), 0.01, [E + "the test does not say whether treating everybody pays: -20 to 40, estimate 10.", OPEN + LARGEST, KEEP + FINDS,
                                           f"- or treat the top 50% by A. {SMALL}"]),
    ("open", 0, (0.01, 0, -0.01, 0), 0.02, [E + "the test does not say whether treating everybody pays: -20 to 60, estimate 20.",
                                            OPEN + "The largest estimate is that of everybody: -20 to 60, estimate 20. Two ways on:", KEEP + FINDS, f"- or treat everybody. {SMALL}"]),
    ("open", 0, (-0.01, 0, 0.01, 0), -0.02, [E + "the test does not say whether treating everybody pays: -60 to 20, estimate -20.", OPEN + "No estimate is above 0. Two ways on:",
                                             KEEP + FINDS, "- or treat nobody."]),
    ("open", -1, (0.02, 0, 0.04, 1), -0.02, [E + "treating everybody loses: -30 to -10, estimate -20. Before you act on this, check that a 1 in 'w' means treated and that a larger 'spend' is better.", OPEN + LARGEST, STOP + FINDS, f"- or treat the top 50% by A. {SMALL}"]),
    ("open", -1, (-0.01, 0, 0.01, 0), -0.02, [E + "treating everybody loses: -30 to -10, estimate -20. Before you act on this, check that a 1 in 'w' means treated and that a larger 'spend' is better.", OPEN + "No estimate is above 0. Two ways on:", STOP + FINDS, "- or treat nobody."]),
]


@pytest.mark.parametrize("kind, separated, share, everybody, text", READS)
def test_the_lines_on_everybody_and_on_the_share_agree(kind, separated, share, everybody, text):
    result = out(TWO, {("A", 0.5): share}, (everybody, separated), groups=2000)
    result["rows"] = 2000
    assert decide(result)[0] == kind and share[0] == pytest.approx(share[2] + everybody)
    assert lines(result)[2:] == text


def test_no_verdicts_give_lines_that_disagree():
    """Every sign of a share against nobody and against everybody, and of everybody, with estimates that add up."""
    met, steps = set(), (-0.04, -0.02, -0.01, 0.01, 0.02, 0.04)
    for beside, everybody in itertools.product(steps, steps):
        share = beside + everybody
        for signs in itertools.product((0, 1), repeat=3):
            verdicts = [int(shown * ((x > 0) - (x < 0))) for x, shown in zip((share, beside, everybody), signs)]
            if (verdicts[1:] == [1, 1] and verdicts[0] != 1) or (verdicts[1:] == [-1, -1] and verdicts[0] != -1):
                continue  # not possible: the ends of these three intervals that face 0 have one critical value, so two verdicts give the third
            result = out(TWO, {("A", 0.5): (share, verdicts[0], beside, verdicts[1])}, (everybody, verdicts[2]))
            kind, loses = decide(result)[0], verdicts[2] == -1
            met.add((kind, verdicts[2]))
            on, *rest = lines(result)[2:]
            said, pays = " ".join(rest), on.startswith("Everybody: treating everybody pays")
            assert on.startswith("Everybody: treating everybody loses") == loses
            assert not loses or not ("keep what you do now" in said or "treat everybody" in said or "does not tell it from treating everybody" in said), said
            assert pays or "Share: treat everybody" not in said, on
            assert not pays or not ("no share is shown to pay" in said or "treat nobody" in said), said
    assert met == {(kind, separated) for kind, separated, *_ in READS}


def test_the_command_in_the_words_prints_the_gain_of_a_larger_test(trial):
    """The option of the block, taken as it is written, adds a gain half as large to the row, as the test is four times as large."""
    options = {"replicates": 50, "primary": "V3", "top": [0.1, 0.3], "cost": 0.12}
    said = compare(trial, "w", "y", {"B": "b0", "C": "constant"}, **options)["answer"]
    gain, size = re.search(r"This one finds a gain of ([\d.]+) in 80% of cases\. Half that gain needs four times the people: --size (\d+) prints", said).groups()
    again = compare(trial, "w", "y", {"B": "b0", "C": "constant"}, sizes=[int(size)], **options)
    assert int(size) == 4 * len(trial) and "--size" not in again["answer"]
    column = f"MDD_sim at {int(size):,}"
    rows = [line.split() for line in table(again).splitlines() if line.startswith("B     ")]
    assert column in table(again) and f"{float(gain) / 2:.3g}" in {cell for row in rows for cell in row}


def test_the_detectable_gain_of_an_amount_is_less_certain():
    """D032: tests planned with it found a difference in revenue in 68% of cases, and in visits in 75% or more."""
    result = out({("A", "B"): 0}, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0)) | {"first value other than 0 and 1": {"row": 3, "value": 20.0}}
    said, about = lines(result), "in about 80% of cases, and in fewer when a few customers make most of the amount. "
    assert said[1].endswith(f". Between A and B this test finds a difference of 0.00384 {about.strip()}")
    assert said[4].endswith(f". This one finds a gain of 38.4 {about}Half that gain needs four times the people: --size 80000 prints the gain for 80,000;")


def test_an_estimate_without_an_interval_has_no_detectable_gain():
    result = out({("A", "B"): 0}, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0))
    few = {"few": True, "low": None, "high": None, "MDD_sim": None}
    for p in (result["families"]["V3"]["pairs"][0], result["top"]["against"]["pairs"][0]):
        p |= few
    said = lines(result)
    assert said[1] == "Model: the test does not tell A and B apart (V3)."
    assert said[3:5] == [
        "Share: no share is shown to pay. The largest estimate is that of the top 50% by A: 20, with no interval, as too few outcomes decide it. Two ways on:",
        "- keep what you do now and run a larger test;"]


def test_no_estimate_above_nobody():
    share, keep, treat = lines(out(TWO, {("A", 0.5): (-0.02, 0, 0.01, 0)}, (-0.03, 0)))[3:]
    assert share == "Share: no share is shown to pay. No estimate is above 0. Two ways on:"
    assert keep.endswith("prints the gain for 80,000;") and treat == "- or treat nobody."


def test_the_seeds_that_take_back_a_verdict_are_named():
    result = out(TWO, {("A", 0.5): (0.02, 0, 0.01, 0)}, (0.01, 0))
    result["top"]["against"]["pairs"][0] |= {"low": 0.01, "high": 0.03}
    assert ": 10 to 30, estimate 20, but the training seeds differ in its sign. Two ways on:" in lines(result)[3]


def test_the_detectable_difference_names_its_two_models():
    """Of more than two models that no other beats it is that of the two best alone, and another pair's can be larger."""
    result = out({("A", "B"): 0, ("A", "C"): 0, ("B", "C"): 0}, values={"A": 0.01, "B": 0.0, "C": 0.02})
    result["families"]["V3"]["pairs"][0]["MDD_sim"] = 0.5
    assert lines(result)[0] == ("Model: the test does not tell A, B and C apart (V3). Between C and A, the two with the largest estimates, this test finds a "
                                "difference of 0.00384 in 80% of cases.")


def test_an_estimate_that_is_left_out_is_not_passed_over():
    """The shares of a model that another beats are left out, also where their estimates are larger, and the sentence then says so (D061)."""
    last = lambda a, b, everybody, models=TWO: lines(out(models, {("A", 0.5): a, ("B", 0.5): b}, everybody))[3]
    low, high, minus = (0.02, 0, 0.01, 0), (0.04, 0, 0.03, 0), (-0.02, 0, -0.01, 0)
    opens, aside = "Share: no share is shown to pay. ", "Leaving out B, which ranks people worse, "
    assert last(low, high, (0.01, 0)).startswith(f"{opens}{aside}the largest estimate is that of the top 50% by A: ")
    assert last(minus, high, (-0.01, 0)) == f"{opens}{aside}no estimate is above 0. Two ways on:"
    assert last(low, (0.08, 1, 0.03, 0), (0.05, 1)) == f"Share: treat everybody. {aside}no share that is shown to pay has a larger estimate."
    # B's is smaller, or not above 0, or not shown to pay where the sentence speaks of those that are, or no model beats B
    assert last(low, (0.08, 0, 0.03, 0), (0.05, 1)) == "Share: treat everybody. No share that is shown to pay has a larger estimate."
    assert last(high, low, (0.01, 0)).startswith(f"{opens}The largest estimate is that of the top 50% by A: ")
    assert last(minus, (-0.01, 0, 0, 0), (-0.01, 0)) == f"{opens}No estimate is above 0. Two ways on:"
    assert last(low, high, (0.01, 0), {("A", "B"): 0}).startswith(f"{opens}The largest estimate is that of the top 50% by B: ")


def test_the_two_models_with_the_largest_estimates_are_of_those_that_none_beats():
    """D has a larger estimate than C and is beaten by A (D061)."""
    models = {pair: 0 for pair in itertools.combinations("ABCD", 2)} | {("A", "D"): 1}
    assert (" Between A and C, the two with the largest estimates among the models that no other beats, this test finds "
            in lines(out(models, values={"A": 0.04, "B": 0.0, "C": 0.01, "D": 0.02}))[0])


def test_models_with_one_order_have_no_detectable_difference():
    result = out({("A", "B"): 0})
    result["families"]["V3"]["pairs"][0] |= {"difference": 0.0, "MDD_sim": 0.0, "identical": True}
    assert lines(result)[0] == "Model: the test does not tell A and B apart (V3). A and B rank everybody alike."


def test_the_answer_begins_with_what_to_check():
    """A note stands before the first verdict, and one on the treated share puts each verdict in doubt (D038)."""
    result = out(TWO, {("A", 0.5): BEATS_NOBODY, ("A", 0.9): (0.06, 0, 0.01, 0)}, (0.05, 1)) | {"notes": ["7 rows repeat an earlier row"]}
    head, check, *verdicts = lines(result)
    assert check == "Check first: 7 rows repeat an earlier row." and [head, *verdicts] == lines(result | {"notes": []})
    assert answer(result, "spend", "w", doubt=True).splitlines() == [
        head, check, "Model, in doubt: A ranks people better than B (V3).", "Everybody, in doubt: treating everybody pays: 25 to 75, estimate 50.",
        "Share, in doubt: treat everybody. No share that is shown to pay has a larger estimate."]
    del result["top"]
    assert answer(result, "spend", "w", doubt=True).splitlines()[:2] == [check, "Model, in doubt: A ranks people better than B (V3)."]


def test_the_columns_of_two_values_come_last_with_the_smaller_share_first():
    """Below the verdicts, whichever value came first in the file, and also where no share is named (D057)."""
    result = out(TWO, {("A", 0.5): BEATS_NOBODY}, (0.05, 1))
    found = {"columns of two values": {"vip": {"1": 0.649, "0": 0.451}, "app": {"no": 0.4, "yes": 0.6}, "new": {"0": 0.3, "1": 0.5}}}
    for of in (result, {k: v for k, v in result.items() if k != "top"}):
        *before, last = lines(of | found)
        assert before == lines(of)
        assert last.startswith("Also: the treated share differs between the two values of 'vip' (45% at 0, 65% at 1), 'app' (40% at no, 60% at yes) and 'new' (")


def test_an_answer_in_doubt_does_not_say_to_stop():
    """Whichever note puts the verdict that everybody loses in doubt (D056)."""
    result = out(TWO, {("A", 0.5): (0.01, 0, 0.06, 1)}, (-0.05, -1))
    assert [answer(result, "spend", "w", **notes).count(STOP) for notes in ({}, {"doubt": True}, {"hidden": True})] == [1, 0, 0]
    assert all(f"\n{KEEP}" in answer(result, "spend", "w", **{note: True}) for note in ("doubt", "hidden"))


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
