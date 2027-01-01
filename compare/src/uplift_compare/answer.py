"""The answer in words, made from the rows of a result and nothing else: which model, whether treating everybody pays, and which share to
treat or, if the test does not say, the two ways on with their price (DECISIONS.md D031)."""

import math
import re

READ = "V3"  # the version to read when none was named before the run (DECISIONS.md D024)
TIED = 0.01  # the part of the people who have the same score at the cut of a named share from which on the answer says so (DECISIONS.md D060)
PER = 1000  # people, in the words and in the command's table of the shares
# What the largest estimate came to in simulated tests that did not say which share to treat, by their number of people (DECISIONS.md D031 and
# D042): the part of the best plan's gain where the treatment had an effect, in the cell with the least and in that with the most; and the most
# lost where it had none and, if that is more, where it did harm, as parts of the cost of treating everybody. Harm was not simulated in the last.
SIMULATED = {3000: (0.63, 0.86, 0.37, 0.85), 6000: (0.69, 0.91, 0.33, 0.64), 10_000: (0.73, 0.87, 0.29, 0.44), 20_000: (0.77, 0.91, 0.23, None)}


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


def among(out, row, text, pays=False):
    """`text`, which says that no estimate is larger than that of `row`, after the models whose shares decide() left out although theirs is larger.
    `pays`: whether `text` speaks only of shares that are shown to pay."""
    over = [m for m in leaders(out)[1] if any((p["a"], p["b"]) == (m, "nobody") and p["share"] < 1 and p["difference"] > max(0, row["difference"])
                                              and (p["separated"] == 1 or not pays)
                                              for p in out["top"]["against"]["pairs"])]
    return f"Leaving out {listed(over)}, which rank{'s' * (len(over) == 1)} people worse, {text}" if over else text[0].upper() + text[1:]


def lot(out, row, cut):
    """Who among the people with the same score at the cut of a named share is treated. A block of fewer than TIED of the people goes unsaid."""
    tied, treat, score = cut(row["a"], row["share"]) if row["a"] != "everybody" else (0, 0, None)
    who = "people" if out["groups"] == out["rows"] else "rows"
    return f" The cut falls among {tied:,} {who} with the same score, {score}: treat {treat:,} of them, drawn by lot." if tied >= max(2, TIED * out["rows"]) else ""


def gain(row, than=""):
    """A difference per 1,000 people, the interval before the estimate, which runs high where it was picked as the largest (DECISIONS.md D037)."""
    text = number(PER * row["difference"])
    if row["few"]:
        return f"{text}, with no interval, as too few outcomes decide it"
    text = f"{number(PER * row['low'])} to {number(PER * row['high'])}{than}, estimate {text}"
    outside = not row["low"] <= 0 <= row["high"]
    return text + (", but the training seeds differ in its sign" if outside and not row["separated"] else "")


def named(row):
    return "everybody" if row["a"] == "everybody" else f"the top {100 * row['share']:g}% by {row['a']}"


def finds(out, row, what, scale=1):
    """What this test finds in 80% of cases, by the row's detectable difference; of an amount in about as many, as one test measures the
    spread of a few large amounts badly (DECISIONS.md D032)."""
    amount = "first value other than 0 and 1" in out
    return (f"finds a {what} of {number(scale * row['MDD_sim'])} in "
            + ("about 80% of cases, and in fewer when a few customers make most of the amount" if amount else "80% of cases"))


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
    if row["few"] or row["identical"]:
        return f"{text}." + f" {listed(best)} rank everybody alike." * row["identical"]
    two = listed(best) + f", the two with the largest estimates{' among the models that no other beats' * bool(beaten)}," * (len(first) > 2)
    return f"{text}. Between {two} this test {finds(out, row, 'difference')}."


def everybody_line(out, outcome, treatment):
    """The verdict of the row of everybody, or that of two others together, by which everybody earns more than a share that pays. A loss is also
    what a column `treatment` or `outcome` the wrong way round gives, and the file shows neither when half of the people were treated."""
    row, (kind, _) = out["top"]["against"]["pairs"][-1], decide(out)
    says = {1: "treating everybody pays", -1: "treating everybody loses", 0: "the test does not say whether treating everybody pays"}[row["separated"]]
    if kind == "everybody" and not row["separated"]:
        says = "treating everybody pays, though its own row does not show it"
    swapped = f" Before you act on this, check that a 1 in {treatment!r} means treated and that a larger {outcome!r} is better." if row["separated"] == -1 else ""
    return f"Everybody: {says}: {gain(row)}.{swapped}"


def next_test(out, row, unsure):
    """How to go on with a larger test, from the row of the largest estimate. Without a size to plan for, that of four times this test.
    `unsure`: whether a note puts the verdict on everybody in doubt, which then is no reason to stop."""
    loses = out["top"]["against"]["pairs"][-1]["separated"] == -1 and not unsure
    text = f"- {'stop treating everybody if you do now, as that loses,' if loses else 'keep what you do now'} and run a larger test"
    if row["few"]:
        return f"{text};"
    text += f". This one {finds(out, row, 'gain', PER)}"
    if row["at sizes"]:
        return f"{text};"
    size, unit = people(4 * out["groups"]), "people" if out["groups"] == out["rows"] else "groups"
    return f"{text}. Half that gain needs four times the {unit}: --size {size.replace(',', '')} prints the gain for {size};"


def price(out):
    """What the largest estimate earned in simulated tests, in the largest of them that are no larger than this one."""
    size, larger = max((n for n in SIMULATED if n <= out["groups"]), default=None), " What it earns in a test as large as this one was not simulated." * (out["groups"] > max(SIMULATED))
    if size is None:
        return f"What that earns or loses was not measured for tests of fewer than {min(SIMULATED):,} people."
    (least, most, lost, harm), cost = SIMULATED[size], out["top"]["cost"]
    earned = (f"In simulated tests of {size:,} people as undecided as this one the largest estimate earned {100 * least:.0f}% to {100 * most:.0f}% "
              "of the best plan's gain where the treatment had an effect")
    if not cost:
        return f"{earned}. What it loses where the treatment does harm was not measured without a cost.{larger}"
    return (f"{earned}, and lost up to {100 * lost:.0f}% of the cost of everybody, here {number(PER * lost * cost, 2)}, where it had none"
            + (f", and up to {100 * harm:.0f}% where it did harm." if harm else ".") + larger)


def shares(out, unsure, cut):
    kind, row = decide(out)
    if kind == "nobody":
        return ["Share: treat nobody. Every share loses, and so does everybody."]
    if kind == "everybody":
        return ["Share: treat everybody. " + (among(out, row, "no share that is shown to pay has a larger estimate.", pays=True) if row["a"] == "everybody" else
                                              f"It earns more than {named(row)}, which earns more than nobody.")]
    if kind == "share":
        other, everybody = beside(out, row), out["top"]["against"]["pairs"][-1]["separated"]
        shown = "that both pay" if everybody else "that this share pays, and not that everybody does"
        against = (f"and {gain(other, ' more than treating everybody')}." if other["separated"] else "and treating everybody loses." if everybody == -1 else
                   f"and the test does not tell it from treating everybody: {gain(other)}. The test shows {shown}.")
        also = [f"{100 * p['share']:g}%" for p in out["top"]["against"]["pairs"]
                if (p["a"], p["b"], p["separated"]) == (row["a"], "nobody", 1) and p is not row and p["share"] < 1]
        # a model that none beats, and that is told apart from this one, beats it, and none of its shares pays, or decide() had taken that
        better = [m for m in leaders(out)[0] if any(p["separated"] and {p["a"], p["b"]} == {m, row["a"]} for p in out["families"][version(out)]["pairs"])]
        why = (f" {row['a']} ranks people worse than {listed(better)} over the whole test, but none of the shares of {listed(better)} is shown to pay."
               if better else "")
        return [f"Share: treat {named(row)}.{lot(out, row, cut)} It earns {gain(row, ' more than treating nobody')}, {against}{why}",
                *([f"The top {listed(also)} by {row['a']} pay{'s' * (len(also) == 1)} too, and no row says which share is best."] if also else [])]
    if row["difference"] > 0:
        most, treat = f"the largest estimate is that of {named(row)}: {gain(row)}", f"{named(row)}.{lot(out, row, cut)} {price(out)}"
    else:
        most, treat = "no estimate is above 0", "nobody."
    return [f"Share: no share is shown to pay. {among(out, row, most)}. Two ways on:", next_test(out, row, unsure), f"- or treat {treat}"]


def two_values(out):
    """A line on the columns of two values between which the treated share differs. It puts no verdict in doubt, as the test makes many of these
    columns (DECISIONS.md D057)."""
    two, at = out.get("columns of two values", {}), lambda v: f"at {v}" if v else "where empty"
    found = [f"{column!r} ({', '.join(f'{100 * share[v]:.0f}% {at(v)}' for v in sorted(share, key=share.get))})" for column, share in two.items()]
    fill = "Write a value into the empty cells first, such as no. " if any("" in share for share in two.values()) else ""
    return [f"Also: the treated share differs between the two values of {listed(found)}. Was one set before anybody was treated, such as VIP or new customer? "
            + f"Then the verdicts can be wrong: run again with it as the strata (--strata), joined into one column with any other such one. {fill}Did the test make it, "
            + "such as a visit or a purchase? Then ignore it."] if found else []


def answer(out, outcome, treatment, doubt=False, hidden=False, cut=lambda model, share: (0, 0, None)):
    """`outcome`, `treatment`: their columns. `doubt`: whether a note says that the treated share differs, so that each verdict is said to be in doubt
    (DECISIONS.md D038). `hidden`: whether one says that none of the largest customers was treated, which puts those on everybody and on a share in doubt
    (D056). `cut(model, share)`: how many people have the same score at the cut of a model's top share, how many of them are in it, and the score (D060)."""
    lines, unsure = "Model|Everybody|Share" if doubt else "Everybody|Share", doubt or hidden
    check, sure = [f"Check first: {text}." for text in out["notes"]], lambda line: re.sub(f"^({lines}):", r"\1, in doubt:", line) if unsure else line
    if "top" not in out:
        return "\n".join([*check, sure(model_line(out)), "How many to treat: name shares with --top and the cost of treating a person with --cost.", *two_values(out)])
    head = (f"Answer (gains per {PER:,} {'people' if out['groups'] == out['rows'] else 'rows'}, treated or not, in units of {outcome}, less the cost "
            "of treating; 95% intervals)")
    return "\n".join([head, *check, *map(sure, [model_line(out), everybody_line(out, outcome, treatment), *shares(out, unsure, cut)]), *two_values(out)])
