"""The answer in words, made from the rows of a result and nothing else: which model, whether treating everybody pays, and which share to
treat or, if the test does not say, the two ways on with their price (DECISIONS.md D031)."""

import math

READ = "V3"  # the version to read when none was named before the run (DECISIONS.md D024)
PER = 1000  # people, in the words and in the command's table of the shares
# What the largest estimate came to in the simulated tests of D031 that did not say which share to treat: the part of the best plan's gain
# where the treatment had an effect, in the cell with the least and in that with the most, and the most lost where it had none, as a part of
# the cost of treating everybody.
EARNED, LOST = (0.77, 0.91), 0.23


def number(x, digits=3):
    """With so many significant digits and no exponent."""
    x = float(f"{x:.{digits}g}")
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.{digits + 6}f}".rstrip("0").rstrip(".") if 0 < abs(x) < 1e-4 else f"{x:g}"


def people(n):
    """A number of people, rounded up to two digits."""
    unit = 10 ** max(0, len(str(n)) - 2)
    return f"{math.ceil(n / unit) * unit:,}"


def listed(names):
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def needed(groups, mdd_sim, difference):
    """How many groups a test needs to find `difference` in 80% of tests, from the detectable difference of a test of `groups`."""
    return math.ceil(groups * (mdd_sim / difference) ** 2)


def version(out):
    """The version to read: V3, or the one named before the run."""
    return READ if READ in out["families"] else next(iter(out["families"]))


def leaders(out):
    """The models that no other beats, and the others."""
    beaten = {p["b"] if p["separated"] == 1 else p["a"] for p in out["families"][version(out)]["pairs"] if p["separated"]}
    return [m for m in out["models"] if m not in beaten], [m for m in out["models"] if m in beaten]


def beside(out, plan):
    """The row of a share against everybody."""
    return next(p for p in out["top"]["against"]["pairs"] if (p["a"], p["b"], p["share"]) == (plan["a"], "everybody", plan["share"]))


def decide(out):
    """What the rows of the shares say, and the row against nobody that says it. A plan is a model's top share, below 1, or everybody.

    - "nobody": every plan loses.
    - "share": treat this one. Of the plans shown to pay, with `a > b` against nobody, it has the largest estimate.
    - "everybody": that plan is everybody, or a row shows that everybody earns more than it.
    - "open": no plan is shown to pay; the row is that of the largest estimate.
    The shares of a model that another beats are left out, unless only they are shown to pay."""
    plans = [p for p in out["top"]["against"]["pairs"] if p["b"] == "nobody" and (p["share"] < 1 or p["a"] == "everybody")]
    ours = [p for p in plans if p["a"] in (*leaders(out)[0], "everybody")]
    largest = lambda of: max(of, key=lambda p: p["difference"], default=None)
    if all(p["separated"] == -1 for p in plans):
        return "nobody", largest(plans)
    pick = next(filter(None, (largest([p for p in of if p["separated"] == 1]) for of in (ours, plans))), None)
    if pick is None:
        return "open", largest(ours)
    return "everybody" if pick["a"] == "everybody" or beside(out, pick)["separated"] == -1 else "share", pick


def gain(row):
    """A difference with its interval, per 1,000 people."""
    text = number(PER * row["difference"])
    if row["few"]:
        return text
    text += f" [{number(PER * row['low'])}, {number(PER * row['high'])}]"
    outside = not row["low"] <= 0 <= row["high"]
    return text + (", but the training seeds differ in its sign" if outside and not row["separated"] else "")


def named(row):
    return "everybody" if row["a"] == "everybody" else f"the top {100 * row['share']:g}% by {row['a']}"


def measured(out, row):
    """The row's own difference, rounded as it is printed, and the size of a test that finds it; or None if this test is as large, or the
    row has no interval. A measured difference tends to be too high, and the size then too small."""
    x = abs(float(f"{row['difference']:.3g}"))
    n = 0 if row["few"] or not x else needed(out["groups"], row["MDD_sim"], x)
    return (x, n) if n > out["groups"] else None


def model_line(out):
    (first, beaten), v = leaders(out), version(out)
    pairs, best = out["families"][v]["pairs"], sorted(leaders(out)[0], key=lambda m: -out["values"][v][m])[:2]
    if len(first) == 1 and all(p["separated"] for p in pairs if first[0] in (p["a"], p["b"])):
        return f"Model: {first[0]} ranks people better than {listed(beaten)} ({v})."
    if len(first) == 1:
        rest = [m for p in pairs if first[0] in (p["a"], p["b"]) and not p["separated"] for m in (p["a"], p["b"]) if m != first[0]]
        return f"Model: no model beats {first[0]}, and the test does not tell it from {listed(rest)} ({v})."
    text = f"Model: the test does not tell {listed(first)} apart ({v})"
    if beaten:
        text += f", and {listed(beaten)} rank{'s' * (len(beaten) == 1)} people worse"
    row = next(p for p in pairs if {p["a"], p["b"]} == set(best))
    if row["few"]:
        return f"{text}."
    if row["to detect"]:
        return f"{text}. A test of about {people(row['to detect'][0]['size'])} people finds a difference of {number(row['to detect'][0]['difference'])} in 80% of cases."
    text += f". This test finds a difference of {number(row['MDD_sim'])} in 80% of cases"
    if test := measured(out, row):
        text += f"; the {number(test[0])} measured here takes about {people(test[1])} people (--detect {test[0]:g}), or more, as a measured difference tends to be too high"
    return f"{text}."


def next_test(out, row):
    """How to go on with a larger test, from the row of the largest estimate."""
    if row["to detect"]:
        of = row["to detect"][0]
        return f"- keep what you do now and test about {people(of['size'])} people, which finds a gain of {number(PER * of['difference'])} in 80% of cases;"
    text = (f"- keep what you do now and run a larger test. This one finds a gain of {number(PER * row['MDD_sim'])} in 80% of cases. For the smallest gain worth "
            "acting on, --detect gives the people it takes")
    if row["difference"] > 0 and (test := measured(out, row)):
        return (f"{text}: about {people(test[1])} for the {number(PER * test[0])} measured here (--detect {test[0]:g}), and more in truth, as the largest estimate "
                "tends to be too high;")
    return f"{text}, as --detect 0.05 does for a gain of {number(PER * 0.05)};"


def shares(out):
    kind, row = decide(out)
    if kind == "nobody":
        return ["Share: treat nobody. Every share loses, and so does everybody."]
    if kind == "everybody":
        return ["Share: treat everybody. " + ("No share that is shown to pay has a larger estimate." if row["a"] == "everybody" else
                                              f"It earns more than {named(row)}, which earns more than nobody.")]
    if kind == "share":
        other, everybody = beside(out, row), out["top"]["against"]["pairs"][-1]["separated"]
        shown = {1: "that both pay", 0: "that this share pays, and not that everybody does", -1: "that this share pays and that everybody loses"}
        against = (f"and {gain(other)} more than treating everybody." if other["separated"] else
                   f"and the test does not tell it from treating everybody: {gain(other)}. The test shows {shown[everybody]}.")
        also = [f"{100 * p['share']:g}%" for p in out["top"]["against"]["pairs"]
                if (p["a"], p["b"], p["separated"]) == (row["a"], "nobody", 1) and p is not row and p["share"] < 1]
        return [f"Share: treat {named(row)}. It earns {gain(row)} more than treating nobody, {against}",
                *([f"The top {listed(also)} by {row['a']} pay{'s' * (len(also) == 1)} too, and no row says which share is best."] if also else [])]
    cost, above = out["top"]["cost"], row["difference"] > 0
    largest = f"The largest estimate is that of {named(row)}: {gain(row)}" if above else "No estimate is above 0"
    lost = f"{100 * LOST:.0f}% of the cost of everybody" + (f", here {number(PER * LOST * cost, 2)}," if cost else "")
    earned = (f"In simulated tests as undecided as this one the largest estimate earned {100 * EARNED[0]:.0f}% to {100 * EARNED[1]:.0f}% of the best "
              f"plan's gain where the treatment had an effect, and lost up to {lost} where it had none")
    return [f"Share: no share is shown to pay. {largest}. Two ways on:", next_test(out, row), f"- or treat {named(row) if above else 'nobody'}. {earned}."]


def answer(out, outcome):
    if "top" not in out:
        return "\n".join([model_line(out), "How many to treat: name shares with --top and the cost of treating a person with --cost."])
    everybody = out["top"]["against"]["pairs"][-1]
    says = {1: "treating everybody pays", -1: "treating everybody loses", 0: "the test does not say whether treating everybody pays"}
    head = (f"Answer (gains per {PER:,} {'people' if out['groups'] == out['rows'] else 'rows'}, treated or not, in units of {outcome}, less the cost "
            "of treating; 95% intervals)")
    return "\n".join([head, model_line(out), f"Everybody: {says[everybody['separated']]}: {gain(everybody)}.", *shares(out)])
