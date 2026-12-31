"""The checks of a file's rows (DECISIONS.md D033, D036, D057 and D058) and the treated share of each part of a test (D034)."""

import numpy as np
import pandas as pd
import pytest

from uplift_compare import checks, compare
from uplift_compare.example import example

MODELS = {"A": "a", "B": "b"}


def run(data, **options):
    return compare(data, "w", "y", MODELS, **({"replicates": 20, "primary": "V3"} | options))


def visits(seed=0, people=1500, each=3, by_person=True, treated=0.5):
    """People with several rows and the same scores in each, treated once for all of them or row by row."""
    r = np.random.default_rng(seed)
    person = np.repeat(np.arange(people), each)
    w = (r.random(people) < treated)[person] if by_person else r.random(len(person)) < treated
    return pd.DataFrame({"w": w.astype(int), "y": (r.random(len(person)) < 0.1).astype(int), "a": r.normal(size=people)[person],
                         "b": r.normal(size=people)[person], "customer": person, "visit": r.random(len(person))})


def test_customers_with_several_rows_stop_the_call_and_are_named_first():
    data = visits()
    with pytest.raises(ValueError, match=r"^4,500 of the 4,500 rows have the same scores as another row, and rows with the same scores were nearly "
                                         r"always treated alike: of 1,500 such sets 0 have both treated and control rows, where rows treated one by "
                                         r"one would give about 1,12[45]\. Does one customer have several rows, .*--group"):
        run(data)
    with pytest.raises(ValueError, match="Does one customer have several rows"):
        run(data.assign(e=0.5), propensity="e")  # the way that gave wrong verdicts
    assert run(data, group="customer")["notes"] == []


def test_rows_of_a_customer_that_were_treated_on_their_own_and_scores_of_few_values_run():
    assert run(visits(by_person=False))["notes"] == []
    coarse = visits(each=1, people=4000)
    assert run(coarse.assign(a=coarse["a"].round(1), b=np.sign(coarse["b"])))["notes"] == []


def test_a_few_rows_of_customers_are_a_note():
    data = pd.concat([visits(1, 5000, 1), visits(2, 60, 2)], ignore_index=True)
    note, = run(data)["notes"]
    assert note.startswith("120 of the 5,120 rows have the same scores as another row") and "(--group)" in note


@pytest.mark.parametrize("mixed, expected, alike", [(0, 13, False), (0, 14, True), (500, 1000, True), (501, 1000, False), (15, 50, True), (20, 50, False)])
def test_the_sets_count_as_treated_alike_when_chance_gives_twice_as_many_mixed_ones(mixed, expected, alike):
    assert checks.treated_as_one({"mixed": mixed, "expected": expected}) == alike


def test_the_expected_number_of_mixed_sets_takes_each_row_s_probability():
    w, e = np.array([1, 0, 1, 1, 0, 0]), np.array([0.5, 0.5, 0.9, 0.8, 0.2, 0.1])
    s = checks.sets([np.array([1.0, 1, 2, 2, 2, 3])], w, e)
    assert s == {"rows": 5, "sets": 2, "mixed": 2, "expected": pytest.approx(0.5 + 1 - 0.9 * 0.8 * 0.2 - 0.1 * 0.2 * 0.8)}


def test_probabilities_that_do_not_belong_to_the_treatments_stop_the_call():
    """Columns the wrong way round and the probability of being left out: both gave an answer without a word."""
    data = visits(people=4000, each=1).assign(e=0.5)
    treated, bought = int(data["w"].sum()), int(data["y"].sum())
    with pytest.raises(ValueError, match=rf"^treatment column 'w' has {bought} treated rows, and the probabilities in propensity column 'e' add up to "
                                         r"2,000, further .* them\. Do columns 'w' and 'y' hold the treatment and the outcome, or the other way round\?"):
        run(data.rename(columns={"w": "y", "y": "w"}), propensity="e")
    assert treated > 1900 and run(data, propensity="e")["treated"] == treated
    most = visits(people=4000, each=1, treated=0.9)
    with pytest.raises(ValueError, match=r"up to 400, .*Is 'e' the probability of being treated, or that of being left out\?"):
        run(most.assign(e=0.1), propensity="e")
    assert run(most.assign(e=0.9), propensity="e")["notes"] == []


def test_the_treated_rows_may_miss_their_sum_by_whole_groups():
    """130 of 200 groups treated at one half come by chance about once in 40,000 files, 1,300 of 2,000 rows never."""
    w, e, groups = np.repeat([1, 0], [1300, 700]), np.full(2000, 0.5), np.repeat(np.arange(200), 10)
    assert checks.unlike(w, e, np.arange(2000), {}) and not checks.unlike(w, e, groups, {})


@pytest.mark.parametrize("treated, given, stops", [(52_000, 0.5, False), (56_000, 0.5, True), (3_000, 0.1, True), (9_200, 0.1, False),
                                                   (13, 3e-5, False)])
def test_a_treated_share_near_the_probability_runs_in_a_large_file(treated, given, stops):
    w = np.arange(100_000) < treated
    assert bool(checks.unlike(w, np.full(len(w), given), np.arange(len(w)), {})) == stops


def test_probabilities_that_are_right_in_sum_only_stop_the_call():
    """Those of being left out, where half of the rows had 0.2 and half 0.8; and columns the wrong way round where as many bought as were treated."""
    r = np.random.default_rng(3)
    e, x = np.repeat([0.2, 0.8], 4000), r.normal(size=8000)
    data = pd.DataFrame({"w": (r.random(8000) < e).astype(int), "y": (r.random(8000) < 0.1).astype(int), "a": x, "b": r.normal(size=8000), "e": e})
    assert run(data, propensity="e")["notes"] == []
    with pytest.raises(ValueError, match=r"^in part 1 of 2 of the rows by propensity column 'e', the highest first, treatment column 'w' has [78]\d\d treated "
                                         r"rows, and the probabilities in propensity column 'e' add up to 3,200, "):
        run(data.assign(e=1 - e), propensity="e")
    half = data.assign(w=(r.random(8000) < 0.5).astype(int), y=(r.random(8000) < 1 / (1 + np.exp(-x))).astype(int), e=0.5)
    assert run(half, propensity="e")["notes"] == []
    with pytest.raises(ValueError, match=r"^in part 1 of 10 of the rows by model A's score, .* Do columns 'w' and 'y' hold the treatment and the outcome, or"):
        run(half.rename(columns={"w": "y", "y": "w"}), propensity="e")


def test_a_constant_probability_that_is_a_little_off_leaves_the_gains_as_they_are():
    data = visits(people=4000, each=1)
    gains = [[pair["difference"] for pair in run(data.assign(e=e), propensity="e", top=[0.3, 0.6])["top"]["against"]["pairs"]] for e in (0.5, 0.53)]
    assert gains[0] == pytest.approx(gains[1])


def test_copies_are_a_note_and_rows_that_happen_to_be_equal_are_not():
    data = visits(3, 3000, 1)
    twice = pd.concat([data, data.iloc[:7]], ignore_index=True)
    assert run(twice)["notes"] == ["7 rows repeat an earlier row in every column. If they are copies, delete them, as each counts as another person"]
    coarse = data.assign(a=np.sign(data["a"]), b=np.sign(data["b"])).drop(columns=["customer", "visit"])
    assert coarse.duplicated().sum() > 2000 and run(coarse)["notes"] == []
    assert run(coarse.assign(mail=np.where(coarse["w"] == 1, "sent", "not sent")))["notes"] == []  # a column that repeats the treatment


def test_a_note_on_copies_puts_no_verdict_in_doubt():
    """D038: the answer begins with the note, and only one on the treated share labels the verdicts."""
    data = visits(3, 3000, 1)
    out = run(pd.concat([data, data.iloc[:7]], ignore_index=True), top=[0.5])
    _, check, *verdicts = out["answer"].splitlines()
    assert check == f"Check first: {out['notes'][0]}." and check.startswith("Check first: 7 rows repeat an earlier row in every column.")
    assert [line.split(":")[0] for line in verdicts[:3]] == ["Model", "Everybody", "Share"] and "in doubt" not in out["answer"]


def weeks(shares, seed=0, rows=2000, level=(0.05, 0.1, 0.15, 0.2)):
    """Weeks with a treated share and a rate of buying of their own, and no effect."""
    r = np.random.default_rng(seed)
    week = np.repeat(np.arange(len(shares)), rows)
    n = len(week)
    return pd.DataFrame({"w": (r.random(n) < np.array(shares)[week]).astype(int), "y": (r.random(n) < np.array(level)[week]).astype(int),
                         "a": r.normal(size=n), "b": r.normal(size=n), "week": week + 1, "order": r.random(n)})


DRIFT = (0.2, 0.4, 0.6, 0.8)


def test_a_treated_share_that_drifts_is_named_and_the_strata_take_each_part_s_own():
    data = weeks(DRIFT)
    out = run(data, top=[0.2, 0.8])
    note, = out["notes"]
    share = data.groupby("week")["w"].mean()
    assert note.startswith(f"the treated share differs between the values of column 'week', from {100 * share[1]:.0f}% (1) to {100 * share[4]:.0f}% (4). ")
    assert "--strata" in note and out["top"]["against"]["pairs"][-1]["separated"] == 1  # wrong, as nothing has an effect
    _, check, *verdicts = out["answer"].splitlines()
    assert check == f"Check first: {note}." and [line.split(":")[0] for line in verdicts] == [f"{x}, in doubt" for x in ("Model", "Everybody", "Share")]
    own = run(data, top=[0.2, 0.8], strata="week")
    assert "in doubt" not in own["answer"] and own["notes"] == [] and own["strata"] == {str(k): x for k, x in share.items()}
    assert not any(p["separated"] for p in own["top"]["against"]["pairs"])
    given = run(data.assign(e=share[data["week"]].to_numpy()), top=[0.2, 0.8], propensity="e")
    assert {k: v for k, v in own.items() if k != "strata"} == given


def test_a_column_that_the_treatment_changed_is_not_sent_to_the_strata():
    """The number of orders, which the treatment raises. The note asks when the column was set before it names the option, and speaks for no other
    column. As the strata this column hides the gain, as people with equal orders spend alike, and everybody seems to lose the cost."""
    r = np.random.default_rng(0)
    w = (r.random(20_000) < 0.5).astype(int)
    orders = r.binomial(2, 0.1 + 0.1 * w)  # 0.2 more for a treated person
    data = pd.DataFrame({"w": w, "y": 10 * orders, "a": r.normal(size=len(w)), "b": r.normal(size=len(w)), "orders": orders})
    out = run(data, top=[0.5], cost=1)
    note, = out["notes"]
    assert note.index("Was this column set before anybody was treated? ") < note.index("--strata") and "ignore this line" in note and "hold" not in note
    everybody = lambda out: out["top"]["against"]["pairs"][-1]
    assert everybody(out)["low"] < 1 < everybody(out)["high"]  # the true gain, 10 x 0.2 - 1
    assert everybody(run(data, top=[0.5], cost=1, strata="orders"))["separated"] == -1


def club(follows=0.0, seed=0):
    """8,000 people of whom 30% are in a club. Of these 65% are treated and of the others 45%, and they buy more often. The treatment raises visits
    and purchases. Score a is larger by `follows` in the club."""
    r = np.random.default_rng(seed)
    vip = (r.random(8000) < 0.3).astype(int)
    w = (r.random(8000) < 0.45 + 0.2 * vip).astype(int)
    draw = lambda rate: (r.random(8000) < rate * (1 + vip) * (1 + w)).astype(int)
    return pd.DataFrame({"w": w, "y": draw(0.05), "a": r.normal(size=8000) + follows * vip, "b": r.normal(size=8000), "vip": vip, "visit": draw(0.1),
                         "sample": r.integers(0, 2, 8000)})


def test_columns_of_two_values_get_a_line_of_their_own_that_puts_nothing_in_doubt():
    data = club()
    out = run(data, top=[0.5])
    shares = {name: data.groupby(name)["w"].mean() for name in ("vip", "visit")}
    assert out["notes"] == [] and out["columns of two values"] == {name: pytest.approx({"0": x[0], "1": x[1]}) for name, x in shares.items()}
    *verdicts, line = out["answer"].splitlines()
    at = lambda x: f"({100 * x[0]:.0f}% at 0, {100 * x[1]:.0f}% at 1)"
    assert line.startswith(f"Also: the treated share differs between the two values of 'vip' {at(shares['vip'])} and 'visit' {at(shares['visit'])}. ")
    assert "in doubt" not in out["answer"] and not any(text.startswith("Check first") for text in verdicts)
    without = run(data.drop(columns=["vip", "visit"]), top=[0.5])
    assert {k: v for k, v in out.items() if k != "columns of two values"} == without | {"answer": f"{without['answer']}\n{line}"}
    assert [*run(data, strata="vip")["columns of two values"]] == ["visit"]


def test_a_share_that_follows_a_score_by_more_than_chance_is_not_called_chance():
    """And no fixed probability is asked for, which the check of the probabilities would refuse; that check does not send the user back (D060)."""
    data = club(follows=2)[["w", "y", "a", "b"]]
    with pytest.raises(ValueError) as stop:
        run(data)
    said = str(stop.value)
    assert "chance, which stops" not in said and "0.5 in every row" not in said
    assert said.endswith("by more than chance brings. Then give the probability with which each row was really drawn as the propensity (--propensity). One probability for "
                         "every row does not fit. Without the real ones and without the column by which people were split, this file cannot compare the models")
    with pytest.raises(ValueError, match=r"treated or not\? If the probability differed between weeks, ") as stop:
        run(club(follows=5).assign(e=0.5), propensity="e")
    assert "leave the propensity out" not in str(stop.value)
    with pytest.raises(ValueError, match=r"treated or not\? If everybody had the same probability, leave the propensity out\. If it differed between weeks, "):
        run(club(follows=5).assign(e=lambda d: 0.4 + 0.2 * (d["b"] > 0)), propensity="e")


def test_a_share_that_follows_a_score_a_little_can_be_chance():
    r = np.random.default_rng(1)
    a = r.normal(size=8000)
    data = pd.DataFrame({"w": (r.random(8000) < 0.5 + 0.03 * a).astype(int), "y": r.integers(0, 2, 8000), "a": a, "b": r.normal(size=8000)})
    with pytest.raises(ValueError, match=r"\(p = \d\.?\d*e-0[3-6] < .* If none of this holds, it can be chance, which stops about 1 in 200 sound files: .*, such as 0\.5 in every "
                                         r"row, as the propensity \(--propensity\), but only if each row was really drawn with it$"):
        run(data)


def test_empty_cells_are_the_second_value_of_a_column_that_has_one():
    """As many shops write a flag, which the strata take when the empty cells are filled. Beside two values they do not count."""
    data = club()
    share, some = data.groupby("vip")["w"].mean(), np.arange(8000) % 4 > 0
    flag = data.assign(vip=data["vip"].map({0: None, 1: "yes"})).drop(columns="visit")
    out = run(flag)
    assert out["columns of two values"] == {"vip": pytest.approx({"": share[0], "yes": share[1]})}
    assert f"of 'vip' ({100 * share[0]:.0f}% where empty, {100 * share[1]:.0f}% at yes). " in out["answer"] and "Write a value into the empty cells first" in out["answer"]
    assert "columns of two values" not in run(flag.fillna({"vip": "no"}), strata="vip")
    assert {*run(data.assign(vip=data["vip"].where(some)))["columns of two values"]["vip"]} == {"0.0", "1.0"}
    with pytest.raises(ValueError, match=r"column 'vip', from 4\d% \(empty\) to 6\d% \(yes\)"):
        run(flag.assign(a=flag["a"] + flag["vip"].notna()))


def test_a_column_of_two_values_is_held_against_the_given_probabilities():
    data = club()
    named = lambda e: [*run(data.assign(e=e), propensity="e").get("columns of two values", {})]
    assert "vip" in named(0.5) and "vip" not in named(0.45 + 0.2 * data["vip"])


def test_the_call_that_stops_names_the_columns_of_two_values_before_it_asks_for_a_probability():
    """D058: whether the share follows a score or lies apart from the probabilities. A stop without such a column speaks of none."""
    data = club(follows=1)
    with pytest.raises(ValueError, match=r"model A's score .*\(--strata\); the treated share differs between the values of column 'vip', from 4\d% \(0\) to 6\d% \(1\); "
                                         r".*column 'visit', .*\. Such a column is the likeliest cause, unless the test made it, such as a visit\. If none of this holds, "):
        run(data)
    with pytest.raises(ValueError, match=r"as the strata \(--strata\)\. If none of this holds, "):
        run(data[["w", "y", "a", "b"]])
    with pytest.raises(ValueError, match=r"further apart than chance brings them; .* column 'vip'"):
        run(club(follows=5).assign(e=0.5), propensity="e")


def test_two_columns_that_set_the_share_are_to_be_joined():
    data = weeks(DRIFT)
    r = np.random.default_rng(5)
    data["country"] = r.choice(list("abc"), len(data))
    share = np.array(DRIFT)[data["week"] - 1] + data["country"].map({"a": -0.15, "b": 0, "c": 0.15})
    data["w"] = (r.random(len(data)) < share).astype(int)
    week, country, join = run(data)["notes"]
    assert "column 'week'" in week and "column 'country'" in country and join.endswith("join them into one, such as week and country")
    left, = run(data, strata="week")["notes"]
    assert "column 'country'" in left and "run again with it and column 'week', joined into one column, as the strata (--strata). " in left
    assert run(data.assign(both=data["week"].astype(str) + data["country"]).drop(columns=["week", "country"]), strata="both")["notes"] == []


def test_everybody_with_strata_is_the_mean_of_the_parts():
    data = weeks(DRIFT)
    means = data.groupby(["week", "w"])["y"].mean().unstack()
    assert run(data, top=[0.5], strata="week")["top"]["everybody"] == pytest.approx((means[1] - means[0]).mean(), abs=1e-12)


def test_a_column_that_does_not_set_the_share_gives_no_note():
    data = weeks((0.5, 0.5, 0.5, 0.5))
    r = np.random.default_rng(1)
    data = data.assign(group=np.where(data["w"] == 1, r.choice(["mail A", "mail B"], len(data)), "none"), bought=data["y"],
                       small=np.where(data.index < 150, data["w"] + 5, 0), country=r.choice(list("abc"), len(data)), row=np.arange(len(data)))
    out = run(data)
    assert out["notes"] == [] and "columns of two values" not in out
    slight = weeks((0.46, 0.49, 0.51, 0.54), rows=20_000)
    assert run(slight)["notes"] == []  # 8 points


def test_the_share_of_a_column_counts_customers_and_not_rows():
    """Four weeks of 30 customers with 100 rows each: their shares differ by chance, and more than those of rows would."""
    r = np.random.default_rng(8)
    customer = np.repeat(np.arange(120), 100)
    data = pd.DataFrame({"w": (r.random(120) < 0.5)[customer].astype(int), "a": r.normal(size=len(customer)), "b": r.normal(size=len(customer)),
                         "y": r.integers(0, 2, len(customer)), "customer": customer, "week": customer // 30})
    share = data.groupby("week")["w"].mean()
    assert np.ptp(share) > checks.DRIFT
    assert run(data, group="customer")["notes"] == [] and len(run(data.drop(columns="customer"))["notes"]) == 1


def test_a_part_with_few_treated_people_is_no_drift():
    """As in the file that the note of D034 named: 30 days of 100 rows and 10% treated, some with a single treated row, in whose variance of
    their own these days would be far apart. And a part in which too few treated people are expected is left out."""
    r = np.random.default_rng(0)
    day = np.repeat(np.arange(30), 100)
    treated = np.r_[1, 1, 15, 13, np.full(26, 10)]
    w = np.concatenate([r.permutation(np.arange(100) < k) for k in treated]).astype(int)
    data, e, rows = pd.DataFrame({"day": day}), np.full(3000, w.mean()), np.arange(3000)
    assert checks.drifts(data, set(), w, e, rows) == []
    assert len(checks.drifts(data, set(), np.where(day < 10, r.random(3000) < 0.4, w).astype(int), e, rows)) == 1
    rare = pd.DataFrame({"part": np.repeat([1, 2, 3], [100, 3000, 3000])})
    w = np.r_[np.ones(20), np.arange(6000) % 50 == 0, np.zeros(80)].astype(int)
    w = np.r_[w[:20], w[-80:], w[20:-80]]
    assert checks.drifts(rare, set(), w, np.full(6100, 0.02), np.arange(6100)) == []  # 2 treated are expected in the first part, 20 are
    assert len(checks.drifts(rare, set(), w, np.full(6100, 0.06), np.arange(6100))) == 1  # 6 are


def test_a_score_that_follows_the_week_stops_the_call_and_the_strata_let_it_run():
    data = weeks(DRIFT)
    data["a"] += 3 * data["week"]
    with pytest.raises(ValueError, match=r"model A's score .*Does one customer have several rows\?.*Did the share differ between weeks, .*\(--strata\); "
                                         r"the treated share differs between the values of column 'week', from .* If none of this holds, .* really drawn as the propensity \(--propensity\)\. One "):
        run(data)
    run(data, strata="week")
    with pytest.raises(ValueError, match=r"Then name a column that joins it with 'week' as the strata .* \(--propensity\) and leave out the strata\. One probability "):  # within the weeks the share follows the score too
        run(data.assign(w=(data["a"] > 3 * data["week"]).astype(int)), strata="week")


def test_a_customer_in_several_weeks_needs_the_week_of_its_treatment():
    data = visits(4, 800, 4).assign(week=lambda d: np.tile([1, 2, 3, 4], 800))
    data.loc[(data["week"] == 4) & (data["customer"] < 100), "week"] = 3
    with pytest.raises(ValueError, match="group 0 of column 'customer' has rows in several parts of strata column 'week'"):
        run(data, group="customer", strata="week")


def test_columns_that_cannot_be_compared_are_left_out():
    data = example(rows=1000)[["w", "y", "a0", "b0"]].rename(columns={"a0": "a", "b0": "b"})
    assert run(data.assign(seen=[[k] for k in range(1000)]))["notes"] == []


def shop(large, group=None, seed=5):
    """2,000 people of whom some buy for about 5, and one who buys for each amount of `large`, by whether that one is treated: (treated, amount)."""
    data, r = visits(seed, 2000, 1), np.random.default_rng([seed, 1])
    data["y"] = np.round(data["y"] * r.lognormal(1.5, 0.5, len(data)), 2)
    for arm in (0, 1):
        amounts = [y for treated, y in large if treated == arm]
        data.loc[data.index[data["w"] == arm][:len(amounts)], "y"] = amounts
    return data


def test_a_note_says_when_none_of_the_largest_customers_was_treated():
    """D056: with it the verdicts on everybody and on a share are in doubt. The one who reaches the half counts, and so do those who bring as much."""
    data = shop([(0, 1000)] * 3 + [(0, 700)] * 3 + [(1, 600)])  # of about 6,700 three bring 3,000, and one of those with 700 reaches the half
    out = run(data, top=[0.5], cost=2)
    note = ("none of the 6 people who bring half of the total was treated. The test has no conclusion on a share or on everybody: chance can do this, "
            "and so can a treatment that drives them away. Run a larger test")
    assert out["notes"] == [note]
    _, check, *verdicts = out["answer"].splitlines()
    assert check == f"Check first: {note}." and [line.split(":")[0] for line in verdicts[:3]] == ["Model", "Everybody, in doubt", "Share, in doubt"]
    assert verdicts[1].startswith("Everybody, in doubt: treating everybody loses: ")
    alone = run(shop([(0, 9000), (1, 600)]), top=[0.5])["notes"]
    assert alone == [note.replace("none of the 6 people who bring half of the total was treated", "the person who brings half of the total was not treated")]
    assert run(data)["notes"] == []  # without shares there is no verdict on one


def test_no_note_where_a_large_customer_was_treated_or_the_outcome_is_0_or_1():
    six = [(0, 1000)] * 3 + [(0, 700)] * 2
    assert len(run(shop([*six, (0, 700), (1, 600)]), top=[0.5])["notes"]) == 1
    assert run(shop([*six, (1, 700)]), top=[0.5])["notes"] == []  # as much as the one who reaches the half, whichever row comes first
    assert run(shop([(0, 1000)] * 10), top=[0.5])["notes"] == []  # ten
    few = visits(5, 2000, 1)
    few["y"] = ((few["w"] == 0) & (few.groupby("w").cumcount() < 9)).astype(int)
    assert run(few, top=[0.5])["notes"] == []
    assert len(run(few.assign(y=few["y"] * 2), top=[0.5])["notes"]) == 1  # the same buyers, who bring 2 each


def test_the_largest_customers_are_those_of_the_group():
    """The rows of a customer are added up, a return is taken off, and one who brings less than 0 takes nothing off the total."""
    data = visits(6, 1000, 2)
    data["y"] = data["y"] * 4.0
    control, treated = (data["customer"][data["w"] == arm].unique() for arm in (0, 1))
    pay = lambda who, *amounts: data.__setitem__("y", np.where(data["customer"] == who, np.array(amounts)[data.groupby("customer").cumcount()], data["y"]))
    for who, amount in zip(control, (600, 550, 500, 200)):
        pay(who, amount, 500)
    pay(treated[0], 1500, -1200)
    pay(treated[1], -5000, 0)
    note, = run(data, group="customer", top=[0.5])["notes"]
    assert note.startswith("none of the 3 groups that bring half of the total was treated.")
