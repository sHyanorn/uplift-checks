"""The commands of README.md, docs/reference.md and the repository's front page print the output blocks shown, line by
line, the sentences give the numbers of the output and of the committed records, and the README's pipeline fails a build
for a worse model."""

import itertools
import json
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from uplift_compare import answer, cli, resample
from uplift_compare.compare import SHARE_LEVEL
from uplift_compare.metrics import OWN

ROOT = Path(__file__).resolve().parents[1]
README, REFERENCE = ((ROOT / path).read_text("utf-8") for path in ("README.md", "docs/reference.md"))
# the command without the `libraries` extra, whose versions the blocks leave out
COMMAND = "import sys; from uplift_compare import cli; sys.modules['uplift_compare.compare'].libraries = None; cli.main()"


def section(text, title):
    return text.split(f"\n## {title}\n")[1].split("\n## ")[0]


def blocks(text):
    """The text of each fenced block, by its position after the block before."""
    return re.findall(r"```\w*\n(.*?)```", text, re.DOTALL)


FRONT = README.split("\n## ")[0]
STUDY = (ROOT.parent / "README.md").read_text("utf-8").split("\n## ")[0]
SHARES, REVENUE, SIZE, TRAIN, FILE, LIMITS = (section(README, t) for t in (
    "Which share to treat", "With a revenue as the outcome", "How large the next test must be", "From two models to the file", "Your file", "Limits"))
PYTHON, RANDOM, PIPELINE, REAL, CHECKS, TIME = (section(REFERENCE, t) for t in (
    "From Python", "Better than random", "In a pipeline", "Real-valued outcomes", "Checks", "Run time"))
CHANGES, NEWS = (section(re.sub(r"\] - [0-9-]+\n", "]\n", (ROOT / "CHANGELOG.md").read_text("utf-8")), version) for version in ("[0.5.0]", "[0.6.0]"))


def python(*args, cwd):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The result of each command in the two pages and the lines it prints, run in an empty directory."""
    directory = tmp_path_factory.mktemp("readme")
    generate, compare = blocks(FRONT)[0].splitlines()
    assert generate.startswith("python -m ")
    assert python(*shlex.split(generate)[1:], cwd=directory).stderr == ""
    assert python("-c", blocks(REAL)[0], cwd=directory).stderr == ""
    commands = {"front": compare, "study": blocks(STUDY)[0].splitlines()[2], "random": blocks(RANDOM)[0], "margin": blocks(REAL)[1]}

    def run(command):
        words = shlex.split(command)
        assert words[0] == "uplift-compare", command
        done = python("-c", COMMAND, *words[1:], "--json", cwd=directory)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(commands, pool.map(run, commands.values())))
    return directory, {name: (out, cli.table(out, range(2, out["rows"] + 2)).splitlines()) for name, out in results.items()}


@pytest.mark.parametrize("name, block", [("front", blocks(FRONT)[1]), ("front", blocks(FRONT)[2]), ("study", blocks(STUDY)[1]), ("random", blocks(RANDOM)[1]),
                                         ("margin", blocks(REAL)[2])])
def test_a_command_prints_its_block(runs, name, block):
    """Each run of lines between the `...` lines of the block stands in the output: the first at its start, each later one
    from the line that begins with the same two words, and the last at its end unless `...` follows it."""
    printed = runs[1][name][1]
    parts = [part.splitlines() for part in re.split(r"^\.\.\.\n", block, flags=re.MULTILINE)]
    assert printed[:len(parts[0])] == parts[0]
    for part in filter(None, parts[1:]):
        start = next(i for i, line in enumerate(printed) if line.split()[:2] == part[0].split()[:2])
        assert printed[start:start + len(part)] == part
    if parts[-1]:
        assert printed[-len(parts[-1]):] == parts[-1]


def pair(family, a, b, share=None):
    return next(p for p in family["pairs"] if (p["a"], p["b"], p.get("share")) == (a, b, share))


def paragraph(text, start):
    """The one paragraph or list item of `text` that begins with `start`, up to its end."""
    found = [p for p in re.split(r"\n\n|\n(?=- )", text.strip()) if p.startswith(start)]
    assert len(found) == 1, start
    return found[0]


def gives(text, values, pattern=r"-?\d+\.\d+"):
    """The numbers of `text` that match `pattern` are `values`, each rounded to the digits written."""
    written = re.findall(pattern, text)
    assert written == [f"{v:.{len(w.partition('.')[2])}f}" for w, v in zip(written, values, strict=True)], text


PERCENT = r"(\d+(?:\.\d+)?)%"


def test_the_sentences_on_the_output_give_its_numbers(runs):
    margin = runs[1]["margin"][0]["families"]["V3"]
    ac = pair(margin, "A", "C")
    gives(paragraph(REAL, "The values are in units"), [ac["difference"], ac["low"], ac["high"]])
    assert ac["separated"] == 1 and pair(margin, "A", "B")["separated"] == 0
    assert "Treating one person costs as much as 0.1 purchases earn." in FRONT and runs[1]["front"][0]["top"]["cost"] == 0.1
    # the tables of 0.4.0, which --details prints with a row, the note's lines and the answer more
    now, before = (len(cli.table(runs[1]["front"][0], details=details).split("\n\nAnswer")[0].splitlines()) for details in (False, True))
    lines = runs[1]["front"][1]
    said = re.search(r"prints (\d+) lines of up to (\d+) characters in place of (\d+) of up to (\d+)", CHANGES)
    assert [int(x) for x in said.groups()[:3]] == [len(lines), max(map(len, lines)), before - 1] and now < before


def test_v3_grows_with_the_treated_share_and_its_quotient_does_not():
    """One effect, three treated shares, 400,000 people each: V3 over the share is one number to within its error."""
    r = np.random.default_rng(0)
    x, u, v = r.normal(size=400_000), r.random(400_000), r.random(400_000)
    values = []
    for share in (0.1, 0.5, 0.9):
        w = (v < share).astype(int)
        y = (u < 0.2 + 0.2 * w * (x > 0)).astype(float)
        zero = np.zeros(len(x))
        values.append(resample.point_values([resample.Ranked(x, w, y, zero, zero, np.arange(len(x)), None, ["V3"])])[0][OWN.index("V3")] / share)
    assert values == pytest.approx([0.025] * 3, rel=0.15)  # the mean over the shares s of 0.2 min(s, 1/2) - 0.1 s


def test_a_constant_column_is_a_model_that_ranks_at_random(runs):
    out = runs[1]["random"][0]
    assert out["values"]["V3"]["random"] == 0
    better = {m: pair(out["families"]["V3"], m, "random") for m in "AC"}
    assert [better[m]["difference"] for m in "AC"] == [out["values"]["V3"][m] for m in "AC"]
    assert [better[m]["separated"] for m in "AC"] == [1, 0]


def test_the_pipeline_fails_a_build_for_a_worse_model_only(runs):
    code = blocks(PIPELINE)[0]
    assert '"new": ["c0", "c1", "c2"]' in code
    worse, better = (python("-c", code.replace('"c', f'"{m}'), cwd=runs[0]) for m in "ca")
    assert (worse.returncode, worse.stderr, better.returncode, better.stderr) == (1, "", 0, "")
    assert worse.stdout.startswith("old - new: 0.0085 [") and better.stdout.startswith("old - new: -0.0027 [")


def test_the_command_exits_with_0_when_the_new_model_is_worse(runs):
    done = python("-m", "uplift_compare.cli", "example.csv", "--treatment", "w", "--outcome", "y", "--model", "new=c0",
                  "--model", "old=b0", "--primary", "V3", "--replicates", "200", cwd=runs[0])
    assert done.returncode == 0 and "a < b" in done.stdout


def test_the_python_example_runs(runs):
    done = python("-c", blocks(PYTHON)[0] + "print(list(out['families']))", cwd=runs[0])
    assert done.stdout.startswith("Answer (gains per 1,000 people, ") and done.stdout.endswith("['V3']\n") and done.stderr == ""


def test_the_two_models_are_compared_on_people_they_have_not_seen(tmp_path):
    """The code runs as it stands, no person is in both halves, and the command takes the file. The bounds of V3 leave out scores that stand beside
    other people's rows, whose V3 is near 0, and those of the people of the training, whose V3 is above them."""
    code, command = blocks(TRAIN)
    done = python("-c", code + "print(np.isin(x_test[:, 0], x[:, 0]).sum(), len(x_test))", cwd=tmp_path)
    assert (done.stdout, done.stderr) == ("0 20000\n", "") and len(code.splitlines()) <= 25
    done = python("-c", COMMAND, *shlex.split(command)[1:], "--replicates", "200", "--json", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert all(0.007 < out["values"]["V3"][m] < 0.015 for m in "TS") and out["seed columns"] == 2 and "\nShare: treat the top " in out["answer"]


def record(name):
    return json.loads((ROOT / name).read_text())


def test_the_checks_give_the_numbers_of_their_records():
    every = "share of trials whose intervals cover every true difference"
    null, ratio = record("simulation/record.json")["null"], record("simulation/record.json")["calibration"]
    alone = {v: 100 * x for v, x in null["share with a separated pair"].items()}
    any_version = 100 * record("simulation/versions.json")["share with a separated pair under any version"]
    others = [x for v, x in alone.items() if v not in ("V3", "V6")]
    assert alone["V3"] == alone["V6"] and (alone["V5"], alone["V11"]) == (min(others), max(others))
    gives(paragraph(CHECKS, "- Separations by chance"),
          [alone["V3"], *(100 * x for x in null["band"]), min(others), max(others), any_version], PERCENT)
    assert "you find more differences that are only chance" in paragraph(FILE, "`--primary` names") and any_version > max(alone.values())
    ratios = [x for v in OWN for x in ratio["mean SE / SD of the difference"][v]]
    gives(paragraph(CHECKS, "- Standard errors"), [min(ratios), max(ratios), *ratio["band"]])

    top = record("simulation/top.json")
    single = top["coverage of each difference"]
    gives(paragraph(CHECKS, "- Models at the top shares"), [100 * x for x in (top[every], *top["band"], min(single), max(single))], PERCENT)

    margin = {v: 100 * f[every] for v, f in record("simulation/margin-rerun.json")["families"].items()}
    within = [x for v, x in margin.items() if v not in ("V6", "V10")]
    heavy = [100 * f["c*"][every] for s in record("simulation/heavy.json")["scenarios"].values() for f in s["families"].values()]
    assert len(heavy) == 14 and max(margin["V6"], margin["V10"]) < 93 <= min(within)
    gives(paragraph(CHECKS, "- Real-valued outcomes").replace("about 64%", ""),
          [margin["V6"], margin["V10"], 93, 97, min(within), max(within), min(heavy), max(heavy)], PERCENT)

    worlds = record("simulation/treat.json")["worlds"]
    against, pairs = ([100 * w["families"][f][every] for w in worlds.values()] for f in ("against", "pairs"))
    still = [w for name, w in worlds.items() if name.endswith("no effect")]
    above = [100 * w["share of trials whose largest point value of a share is above 0"] for w in still]
    wrong = [100 * w["families"]["against"]["share of trials with a difference separated on the wrong side of 0"] for w in still]
    assert all(w["within band"] for w in worlds.values())
    gives(paragraph(CHECKS, "- Shares against treating nobody").replace("0 in 97% of the rows", ""),
          [*against, 93, 97, min(pairs), max(pairs), *above, *wrong], PERCENT)
    few = record("simulation/few.json")
    cells = {(t["outcome"], t["expected below the cut"]): 100 * t["share of trials whose intervals cover all four differences"]
             for t in few["table"]}
    gives(paragraph(CHECKS, "- Few outcomes").replace("reach 93%", ""), list(cells.values()), PERCENT)

    shares = record("simulation/shares.json")
    refused = sum(shares["refused, by level and kind"]["0.005"].values())
    assert f"in {shares['runs']:,} runs" in CHECKS and f"it stopped {refused}." in CHECKS


def test_the_check_of_the_intervals_gives_the_numbers_of_its_record():
    """draws.json beside misses.json, which has the count of 20 outcomes, the rule of version 0.3.0, on the same cells."""
    record_of = record("simulation/0.6.0/carriers/draws.json")
    cells, tables = record_of["cells"], ("against", "models", "V3")
    judged, covered, weak = ([c for c in cells if c["kind"] == kind] for kind in ("wrong", "coverage", "weakness"))
    before = {(c["outcome"], c["effect"], c["treated"], c["table"], c["rows"]): c for c in record("simulation/misses.json")["cells"]}
    share = lambda c, table: 100 * c["counts"][f"{table} wrong"] / c["trials"]
    world = lambda c: tuple(c["world"])
    assert record_of["beyond their bound"] == [] and (len(judged), len(covered)) == (96, 9)
    assert sum(world(c) in before for c in judged) == 80 and sum(c["world"][1] is not True for c in judged) == 93
    assert sum("by person" in str(c["world"]) or "visit" in str(c["world"]) or "stores" in str(c["world"]) for c in judged) == 8

    wrong = sorted(((share(c, t), t, world(c)) for c in judged for t in tables if f"{t} wrong" in c["counts"]), key=lambda x: x[0])
    old = lambda cell, value: [cell["tables"].get(t, {}).get("count of 20", {value: 0})[value] for t in tables]
    old_wrong = lambda worlds: 100 * max(max(old(before[w], "wrong")) for w in worlds)
    same = [world(c) for c in judged if world(c) in before]
    half = wrong[len(wrong) // 2][0]
    versions = sorted((max((share(c, v), world(c)) for c in judged if f"{v} wrong" in c["counts"]), v) for v in OWN if v != "V3")
    assert len(wrong) == 157 and wrong[-1][1:] == ("V3", ("purchase", False, 0.9, "file", 6000))
    assert wrong[-2][1:] == ("against", ("visits, treated by visit", "shares", 1500)) and versions[-1][1] == "V10" and versions[-1][0][1] == wrong[-1][2]
    gives(paragraph(CHECKS, "- Wrong verdicts").replace("5% to 95% are", "").replace("90% treated", ""),
          [wrong[-1][0], 8.3, half, versions[-1][0][0], versions[-2][0][0], wrong[-2][0], old_wrong(same)], PERCENT)
    between = [(x, w) for x, t, w in wrong if t != "against"]  # the tables that compare models, the most wrong one last
    gives(paragraph(LIMITS, f"- In {len({w for _, w in between})} kinds"), [between[-1][0]], PERCENT)

    def kept(outcomes, treated):
        """The right verdicts as a share of those of version 0.3.0, with an effect, in the cells of these outcomes and treated shares."""
        of = [c for c in cells if c["kind"] == "right" and c["world"][0] in outcomes and c["world"][2] in treated]
        then = sum(c["trials"] * x for c in of for x in old(before[world(c)], "right"))
        return 100 * sum(c["counts"].get(f"{t} right", 0) for c in of for t in tables) / then

    designs = (0.5,), (0.8, 0.9, 0.95), ("unequal",)
    beside = [kept((outcome,), treated) for outcome in ("purchase", "amount") for treated in designs]
    ours = lambda worlds: max(x for x, _, w in wrong if w in worlds)
    small, two = ([w for w in same if w[2] in treated and w[0] in outcomes and w[3] != "cut"]
                  for treated, outcomes in ((designs[1], ("amount",)), (designs[2], ("purchase", "amount"))))
    assert sum(c["kind"] == "right" for c in cells) == 49
    gives(paragraph(CHECKS, "- Right verdicts").replace("80% to 95%", "").replace("50% of", ""),
          [kept(("purchase", "amount", "profit"), sum(designs, ())), *beside, old_wrong(small), old_wrong(two), ours(small), ours(two)], PERCENT)

    shares = [c["counts"][f"{t} covered"] / 10 for c in covered for t in ("against", "models")]
    margin = {v: covered[-1]["counts"][f"{v} covered"] / 10 for v in OWN if f"{v} covered" in covered[-1]["counts"]}
    others = sorted((x, v) for v, x in margin.items() if v != "V3")
    assert (others[0][1], others[-1][1]) == ("V9", "V11")
    gives(paragraph(CHECKS, "- Coverage").replace("50%", "").replace("90%", ""),
          [min(shares), max(shares), 91.4, margin["V3"], others[0][0], others[-1][0]], PERCENT)

    assert [c["world"][0] for c in weak] == ["log-SD 1.5 against 0.5", "log-SD 1.25 against 0.5", "amount"]
    shapes = [share(c, t) for c in weak for t in ("against", "models")]
    gives(paragraph(CHECKS, "- A known weakness, amounts"), shapes, PERCENT)
    stores = next(c for c in judged if c["world"][0] == "20 stores, treated as a whole but for one row")
    gives(paragraph(CHECKS, "- A known weakness, groups"), [share(stores, "against"), share(stores, "models")], PERCENT)


def test_the_rows_without_an_interval_in_0_5_0_missed_as_often_as_in_their_record():
    few = record("simulation/reach.json")["draws"]["reached"]
    reached = [json.loads(line) for line in (ROOT / "simulation/draws-rule.jsonl").read_text().splitlines()]
    assert {str(c["cell"]) for c in reached} == set(few)
    covered, trials, few = min((c["counts"]["against covered"], c["trials"], few[str(c["cell"])]) for c in reached if "against covered" in c["counts"])
    gives(paragraph(CHANGES, "- A row that is `few`"), [100 * covered / trials, 91.4, 100 * covered / (trials - few)], PERCENT)


def test_the_answer_s_prices_are_those_of_its_record():
    """In the command's last line, the README's sentence on the two ways on and the reference."""
    of = record("simulation/0.6.0/carriers/answers.json")
    cells, rule, largest, unsaid = of["cells"], *(f"by the {x}" for x in ("rule", "largest estimate", "largest estimate where the test does not say"))
    assert not (of["beyond it"] or of["stopped too often"]) and len(cells) == 12
    enough = [c for c in cells if c["says"]["open"] * c["trials"] >= 100]
    effect, none = ([c for c in cells if (c["best plan"] > 0) == works] for works in (True, False))
    earned = [f([c[unsaid] for c in enough if c in effect]) for f in (min, max)]
    lost = max(c[unsaid] for c in enough if c in none)
    assert of["earned"] == earned and of["lost"] == lost
    assert answer.SIMULATED[20_000] == (*(round(x, 2) for x in (*earned, lost)), None)
    by = lambda world, key: [100 * c[key] for c in sorted(cells, key=lambda c: c["treated"]) if c["world"] == world]
    every = [f(c[largest] for c in none) for f in (min, max)]
    assert " of 20,000 people" in paragraph(CHECKS, "- The answer")
    worst = [100 * max(c[key] for c in cells) for key in ("wrong verdict, shares", "wrong verdict, V3", "wrong advice")]
    gives(paragraph(CHECKS, "- The answer").replace("10%, 50% and 90% treated", ""),
          [*worst, 100 * of["bound"], *by("visit, effect", rule), *by("revenue, effect", rule), *by("visit, effect", largest), *by("revenue, effect", largest),
           *(100 * x for x in (*earned, *every, lost)), 100 * max(c[rule] for c in none)], PERCENT)
    gives(paragraph(CHANGES, "- The intervals of the shares"),
          [100 * (t["critical values with the row over those without"] - 1) for t in record("simulation/cost.json")["tables"]], PERCENT)


def test_the_prices_of_the_smaller_tests_are_those_of_their_record():
    of = record("simulation/0.6.0/carriers/sizes.json")
    sizes = {int(n): x for n, x in of["sizes"].items()}
    assert of["stopped too often"] == [] and all(x["lost by harm"] > x["lost"] for x in sizes.values())
    assert {n: answer.SIMULATED[n] for n in sizes} == {n: tuple(round(v, 2) for v in (*x["earned"], x["lost"], x["lost by harm"])) for n, x in sizes.items()}
    # what a test between two sizes gets is not better than what the larger one would
    assert all(a[0] < b[0] and a[2] > b[2] for a, b in itertools.pairwise(answer.SIMULATED.values()))
    then = record("simulation/sizes.json")["sizes"]["3000"]
    gives(paragraph(CHANGES, "- **Read the answer").split("With 3,000 people")[1], [100 * x for x in (*then["earned"], then["lost"], then["lost by harm"])], PERCENT)

    said, table = re.search(r"- The largest estimate in smaller tests.*?Treating everybody \|\n.*?\n(.*?)\n\n", CHECKS, re.DOTALL).group(0, 1)
    unsaid = lambda n, kind, key: [100 * c["where the test does not say"][key] for c in of["cells"] if c["rows"] == n and c["world"].endswith(kind)]
    loses = [unsaid(n, "no effect", "loses") for n in sizes]
    gives(said.split("Over all tests")[0].replace("10%, 50% and 90% treated", ""),
          [*(100 * v for x in sizes.values() for v in x["earned"]), *(100 * x[key] for key in ("lost", "lost by harm") for x in sizes.values()),
           *(f(x) for x in loses for f in (min, max)), *(max(unsaid(n, "harm", "loses more than the cost")) for n in sizes)], PERCENT)
    assert not any(max(unsaid(n, "no effect", "loses more than the cost")) for n in sizes)
    for line, (n, outcome) in zip(table.splitlines(), itertools.product(sizes, ("visit", "revenue")), strict=True):
        cells = [c for c in of["cells"] if (c["rows"], c["world"]) == (n, f"{outcome}, effect")]
        part = lambda key, cells=cells: [100 * c["all tests"][key] / c["best plan"] for c in cells]
        assert line.startswith(f"    | {n:,} | {outcome} |")
        gives(line, [*(f(part(f"the answer {way}")) for way in ("with the largest estimate", "alone") for f in (min, max)),
                     100 * cells[0]["everybody"] / cells[0]["best plan"]], PERCENT)
        assert (n, outcome) != (3000, "revenue") or max(part("the answer with the largest estimate")) < 100 * cells[0]["everybody"] / cells[0]["best plan"]


def carried(name):
    """For each cell of a kind of carry.py the parts of its tests, in percent, in which a verdict is wrong and in which one is right, by the form of the intervals."""
    return {c["its cell"]: {form: [100 * n / c["trials"] for n in counts[:2]] for form, counts in c["wrong, any right, right"].items() if len(counts) == 3}
            for c in record("simulation/carry.json")["cells"] if c["record"] == name}


def ends(values):
    return [f(values) for f in (min, max)]


def test_the_costs_taken_off_the_outcome_are_wrong_as_often_as_in_their_record():
    rare = record("simulation/0.6.0/rare.json")["cells"]
    said = paragraph(section(REFERENCE, "Output"), "Give the mean also")
    gives(said, [*(c["carriers"][0] for c in carried("rare").values()), *(100 * c["wrong with a number"]["against"] for c in rare)], PERCENT)
    assert [f"{c['rows']:,}" for c in rare] == re.findall(r"of (?:those of )?(\d,\d+)", said)


def test_the_verdicts_with_few_treated_buyers_are_wrong_as_often_as_in_their_record():
    of, revenue = record("simulation/0.6.0/rule.json"), carried("equal")
    treated = {c["cell"]: c["treated who bought"] for c in of["cells"]}  # with 90% treated, and beside them the control people who bought
    rises = [100 * (treated[c["cell"]] / 9 / c["bought in the smaller arm"][1] - 1) for c in record("simulation/equal.json")["cells"] if c["cell"] in (14, 17)]
    visits = [100 * c["wrong with at least"]["0"] for c in of["cells"] if c["outcome"] == "visit"]
    said = paragraph(CHECKS, "- A verdict on a share with few")
    gives(said, [*rises, *ends(visits), 100 * of["bound"], *ends([c["carriers"][0] for c in revenue.values()]), 100 * record("simulation/carry.json")["bound"]], PERCENT)
    assert f"{len(of['cells'])} cells" in said and set(revenue) == {c["cell"] for c in of["cells"] if c["outcome"] == "revenue"}


def test_the_verdicts_of_0_5_0_where_more_people_buy_were_wrong_as_often_as_in_their_record():
    cells = record("simulation/rise.json")["cells"]
    wrong = lambda c: [100 * x for x in reversed(c["wrong without the rule and with it"])]  # with it and without
    tenth, most = list(zip(*(wrong(c) for c in cells if c["treated"] == 0.1))), cells[8]
    again = paragraph(CHANGES, "- **Running it again").split("its table")[1]
    gives(again.replace("from 3% to 6%", ""), [wrong(most)[0], *(f(of) for of in reversed(tenth) for f in (min, max))], PERCENT)
    gone = [w[1] - w[0] for w in (wrong(c) for c in cells if (c["rows"], c["treated"], c["times"]) == (20_000, 0.1, 2))]
    gives(again.split("it took only")[1], [min(gone), max(gone)], r"(\d\.\d)(?= to| points)")
    assert [most[k] for k in ("cell", "rows", "treated", "times", "spread")] == [8, 6000, 0.5, 3, 1.5] and len({f"{x:.1f}" for x in wrong(most)}) == 1
    assert f"in {len(tenth[0])} kinds" in again


def test_the_verdicts_on_a_share_are_wrong_and_right_as_often_as_in_their_records():
    """In the README, the reference and what the changelog says to users of 0.5.0."""
    check, zero, older = record("simulation/carry.json"), record("simulation/0.6.0/carriers/zero.json"), {c["cell"]: c for c in record("simulation/wider.json")["cells"]}
    now, before, result, bound = carried("wider"), "today, 3 buyers", check["result"], 100 * check["bound"]
    spread = sorted((100 * c["wrong"] for c in zero["cells"] if c["exception"]), reverse=True)
    worst = [(c["record"], c["of"]) for c in sorted(zero["cells"], key=lambda c: -c["wrong"]) if c["exception"]]
    twins = [100 * c["counts"]["against wrong"] / c["trials"] for c in record("simulation/0.6.0/carriers/draws.json")["cells"] if c["cell"] in (151, 152)]  # the first and the last of these, with other seeds
    assert worst == [("draws", 151), ("wider", 51), ("wider", 52), ("draws", 152)]
    people, treated, times, amounts = (zero[f"{key}, least and most"] for key in ("people", "treated", "times the purchases", "times the amounts"))
    seldom, spreads, together, held = paragraph(REVENUE, "Apart from these cases"), paragraph(REVENUE, "- **Does the treatment change"), paragraph(CHECKS, "- Every design in which"), [c for c in zero["cells"] if not c["exception"]]
    assert all(f" {zero['designs']} " in said for said in (seldom, together))
    for said in (seldom, together):
        assert f"{people[0]:,} to {people[1]:,} people" in said and f"{treated[0]:.0%} to {treated[1]:.0%} of them treated" in said
        assert f"purchases up to {times[1]:g} times or amounts up to {amounts[1]:g} times" in said
    gives(seldom.replace("5% to 95%", ""), [100 * zero["most wrong"]], PERCENT)
    gives(spreads, [max(spread[0], twins[0]), *ends([*spread[1:], twins[1]])], PERCENT)
    binary = [100 * c["wrong"] for c in held if not c["from carry.json"]]
    gives(re.sub(r"\n  - Hardly any.*", "", together).replace("5% to 95%", ""), [100 * zero["most wrong"], max(binary), *spread], PERCENT)
    assert f"in {len(spread) - 1} milder kinds" in spreads and f"In the {len(binary)} of them" in together

    entry, carriers, d050 = paragraph(CHECKS, "- Verdicts on a share with an amount"), result["carriers"], result["today"]
    gives(entry, [100 * carriers["most wrong"], bound, 100 * d050["most wrong"]], PERCENT)
    assert f"in each of {len(check['cells'])} cells" in entry and f"In {carriers['cells judged']} cells, in {len(held) - len(binary)} of which" in entry
    assert carriers["holds"] and f"{len(d050['beyond the line'])} of these cells were beyond" in entry
    kept = [f"{100 * x:.0f}" for x in carriers["tests with a right verdict, of today's"].values()]
    assert f"there are {min(kept, key=int)} to {max(kept, key=int)} now" in entry

    right = {tuple(older[i]["world"]): [100 * older[i]["tests with any right one, with everybody against nobody"][before][0], c["carriers"][1]] for i, c in now.items() if older[i]["kind"] == "effect"}
    small = right["revenue, effect", 0.2, 4500]
    visit = [100 * c["tests with any right one, with everybody against nobody"]["new"][0] for c in older.values() if c["judged"] and c["world"][0] == "visit, effect"]
    gives(paragraph(CHECKS, "- How often a test shows"), ends(visit), PERCENT)
    rows = [[x.strip() for x in line.split("|")[1:-1]] for line in CHECKS.split("| It works |")[1].split("\n- ")[0].splitlines()[2:] if line]
    assert rows == [[f"{n:,}", f"{e:.0%}", *(f"{right[f'revenue, {name}', e, n][1]:.1f}%" for name in ("effect", "no effect", "harm"))]
                    for n in (4500, 12_000, 40_000) for e in (0.2, 0.5, 0.8)]

    more, twice = record("simulation/0.6.0/twice.json")["cells"], [c["carriers"][1] for c in carried("twice").values()]
    assert [c["world"][:2] for c in more] == [[10_000 * k, 0.5] for k in (1, 2, 4)] + [[15_000 * k, 0.3] for k in (1, 2, 4)]
    first = [100 * more[i]["today"]["any right"] for i in (0, 3)]
    names = {c["treated"]: c["says"] for c in record("simulation/0.6.0/carriers/answers.json")["cells"] if c["world"] == "revenue, effect"}
    gives(paragraph(REVENUE, "A small test").replace("10% treated", ""), [100 * names[0.5]["share"], *twice[:2]], PERCENT)
    assert names[0.1]["share"] == 0
    gives(paragraph(CHECKS, "- How many people it takes").replace("30% treated", ""), [*twice, *first], PERCENT)

    again, both = record("simulation/0.6.0/again.json"), record("simulation/0.6.0/again-2000.json")
    stay = [100 * c["wrong"]["against"] for c in again["cells"] if c["kind"] == "stay"]
    gives(paragraph(CHECKS, "- People who stay"), [max(stay), 100 * again["bound"]], PERCENT)
    gives(paragraph(CHECKS, "- The number of half-samples"), [100 * n / both["trials"] for n in both["wrong, by half-samples"].values()], PERCENT)
    assert len(stay) == 4

    old = zero["0.5.0, where the treatment raises a revenue"]
    gives(paragraph(NEWS, "- **Run your file again").split(", and in 4 more")[0], [100 * old["bound"], 100 * old["most wrong"], 100 * zero["most wrong"], *ends([*spread, *twins])], PERCENT)
    assert f"In {old['beyond it']} of {old['designs']} kinds" in NEWS and f"in each of {zero['designs']} kinds. In {len(spread)} others" in NEWS
    gives(paragraph(NEWS, "- **Which verdicts go").replace("20% of them", ""), [small[1], small[0], twice[0], first[0], twice[1]], PERCENT)
    counts = {c["its cell"]: c["wrong, any right, right"]["carriers"][2] for c in check["cells"] if c["record"] == "wider"}
    harm = [counts[i] / c["right"][before] for i, c in older.items() if c["world"][:2] == ["revenue, harm", 0.8]]
    gives(paragraph(NEWS, "- **Which verdicts come"), ends(harm), r"\d\.\d")
    named = [100 * record(f"simulation/{name}answers.json")["cells"][0]["says"]["share"] for name in ("0.6.0/carriers/", "")]  # visits, 10% treated
    gives(paragraph(NEWS, "- **Which verdicts come").replace("80% treated", "").replace("10% of them", ""), named, PERCENT)


def test_the_verdicts_where_few_people_buy_for_much_are_wrong_as_often_as_in_their_records():
    """In the README, the reference, the changelog of 0.5.0 and the table of D052."""
    cells, now = record("simulation/large.json")["cells"], [c["carriers"][0] for name in ("large", "little") for c in carried(name).values()]
    wrong, few = [100 * c["wrong"] for c in cells], [100 * c["wrong"] for c in cells if c["treated people who buy for much"] <= 20]
    first = next(c for c in record("simulation/carry.json")["cells"] if c["record"] == "large")
    none = first["wrong, any right, right"]["carriers, no treated person buys for much"]
    entry = paragraph(CHECKS, "- Few people who buy for much")
    gives(entry, [40, 60, *ends(now), *ends(wrong)], PERCENT)
    assert f"each of {len(now)} cells" in entry and f"in {len(cells)} of them" in entry and none[0] == none[3] == 13
    assert f"In {none[3]} of the 1,500 tests" in entry and f"wrong in all {none[0]}" in entry
    gives(paragraph(CHANGES, "- **Nor does it help").split("Where the treated people")[0], ends(few), PERCENT)
    kinds = ("a share more than everybody", "a share less than nobody")
    parts = lambda c: (c["wrong"], *(c["wrong, by verdict"][k] for k in kinds), c["the answer names a share or everybody"])
    assert table("D052") == [[f"{c['treated']:.0%}", f"{c['treated people who buy for much']:g}", f"{c['times']:g} times", f"{c['part']:.0%}", *(f"{x:.1%}" for x in parts(c))] for c in cells]


def test_the_tests_with_hardly_any_large_buyer_treated_are_wrong_as_often_as_in_their_record():
    of = record("simulation/0.6.0/carriers/largest.json")
    seen, cells = list(of["tests, wrong, everybody loses"].values()), of["cells"]
    wrong, all_wrong = [100 * w / n for n, w, _ in seen], sum(w for _, w, _ in seen)
    assert next(iter(of["tests, wrong, everybody loses"])).endswith("none of them treated") and [c["treated people who buy for much"] for c in cells] == [2, 3, 5] * 2
    gives(paragraph(REVENUE, "- **Does the answer begin with"), [wrong[0], wrong[2]], PERCENT)
    gives(paragraph(CHECKS, "- Every design in which").split("Hardly any treated person")[1].split("\n")[0], [100 * c["wrong"] for c in cells], PERCENT)
    high = [100 * c["wrong"] for c in cells if c["treated people who buy for much"] < 5]
    gives(NEWS.split("only 2 or 3 treated people buy for much on average")[1].split("(D055)")[0], ends(high), PERCENT)
    assert f"in {len(high)} more, in which" in NEWS
    said = paragraph(CHECKS, "- What a file shows")
    gives(said, [100 * c["wrong"] for c in cells], PERCENT)
    assert f"in {of['the answer names a share or everybody']} of the {sum(c['trials'] for c in cells):,} tests" in said and 2 * sum(x for _, _, x in seen) > all_wrong
    rows = [[x.strip() for x in line.split("|")[3:5]] for line in CHECKS.split("| Some verdict wrong |")[1].split("\n\n")[0].splitlines()[2:]]
    assert rows == [[f"{n:,}", f"{x:.1f}%"] for (n, _, _), x in zip(seen, wrong, strict=True)]
    gives(CHECKS.split("  The first row has")[1].split(". ")[0], [100 * seen[i][1] / all_wrong for i in (0, -1)], PERCENT)


def test_the_note_on_the_largest_customers_comes_as_often_as_in_its_record():
    of = record("simulation/0.6.0/carriers/untreated.json")
    assert of["largest.py"] == {"tests of the class": 548, "tests with the note": 548, "the same tests": True}
    price = sorted(((100 * c["note, and a right verdict"] / c["trials"], str(c["world"])) for c in of["cells"] if c["effect"]), reverse=True)
    said = REFERENCE.split("The price is a verdict in doubt that is right.")[1].split("\n")[0]
    gives(re.sub(r"\d+% treated", "", said), [x for x, _ in price[:5]], PERCENT)
    assert [world for _, world in price[:4]] == ["[3000, 'revenue, harm', 0.1]", "[3000, 'revenue, harm', 0.5]", "['wider', 71, ['revenue, harm', 0.2, 4500]]", "[3000, 'revenue, no effect', 0.1]"]
    assert not any(x for x, world in price if "harm" not in world and "no effect" not in world)
    shops = [100 * c["wrong with the note"] for c in record("simulation/0.6.0/carriers/untreated-shops.json")["cells"]]
    gives((ROOT.parent / "DECISIONS.md").read_text("utf-8").split("- Result of `untreated.py shops`")[1].split("\n")[0], ends(shops), r"(\d+\.\d)%")


def decision(name):
    return (ROOT.parent / "DECISIONS.md").read_text("utf-8").split(f"## {name} ")[1].split("\n## ")[0]


def table(name):
    """The rows with a number of the first table of a decision."""
    return [[x.strip() for x in line.split("|")[1:-1]] for line in decision(name).splitlines() if "%" in line and line.strip().startswith("|")]


def test_the_verdicts_where_people_spend_more_each_are_wrong_as_often_as_in_their_records():
    """In the reference, the changelog of 0.5.0 and the table of D054."""
    cells, now = record("simulation/each.json")["cells"], [c["carriers"][0] for c in carried("each").values()]
    wrong, said = ends([100 * c["wrong"] for c in cells]), paragraph(CHECKS, "- People who spend more each")
    gives(said, [3, *ends(now), *wrong], PERCENT)
    gives(paragraph(CHANGES, "- **Nor does it help").split("1.5 or 2 times as much, it was wrong in ")[1].split(". ")[0], wrong, PERCENT)
    parts = lambda c: (c["wrong"], *(c["wrong, by verdict"][k] for k in ("a share more than everybody", "a share less than nobody")), c["the answer names a share or everybody"])
    assert table("D054") == [[f"{c['people']:,}", f"{c['treated']:.0%}", f"{c['times']:g} times", *(f"{x:.1%}" for x in parts(c))] for c in cells]


def test_the_earlier_versions_are_wrong_as_often_as_said():
    """And version 0.4.0 as often as the package at d24a011 on the same tests, those of equal.jsonl, and as this one with the rule and without it on
    those of rise.jsonl."""
    older = {v: [c["wrong"] for c in x["cells"]] for v, x in record("simulation/older.json").items()}
    seen = {tuple(r["job"]): r for r in map(json.loads, (ROOT / "simulation/equal.jsonl").read_text().splitlines()[1:])}
    cells = [c["cell"] for c in record("simulation/older.json")["0.4.0"]["cells"]]
    assert older["0.4.0"] == [sum(bool(seen[i, t].get("wrong", {}).get("against")) for t in range(200)) / 200 for i in cells]
    again = record("simulation/older-rise.json")["0.4.0"]["cells"]
    tests = [r.get("against", []) for r in map(json.loads, (ROOT / "simulation/rise.jsonl").read_text().splitlines()[1:]) if r["job"][0] == 8 and r["job"][1] < 200]
    assert [again[0]["wrong"]] * 2 == [sum(any(v[4] >= least for v in of) for of in tests) / 200 for least in (0, 3)] and len(tests) == 200
    decisions = (ROOT.parent / "DECISIONS.md").read_text("utf-8")
    gives(decisions.split("  - Version 0.4.0 on the first 200")[1].split("\n")[0].split("was wrong in")[1], [100 * again[0]["wrong"]], PERCENT)
    entry = decisions.split("## D046 ")[1].split("\n## ")[0]
    gives(paragraph(entry, "- Rationale").split("the table was wrong in")[1], [100 * x for x in (*older["0.4.0"], *older["0.3.0"]) if x], r"(\d+\.\d)%")
    gives(paragraph(CHANGES, "- **Run your file again"), [100 * f(older[v]) for v, f in (("0.4.0", min), ("0.4.0", max), ("0.3.0", max))], PERCENT)


def test_the_estimate_of_a_named_share_runs_as_high_as_in_its_record():
    cells = record("simulation/0.6.0/carriers/named.json")["cells"]
    high, held = ([c[key] for c in cells] for key in ("estimate over true gain", "intervals that hold the true gain"))
    assert [(c["world"], c["treated"]) for c in cells] == [("visit, effect", 0.1), ("visit, effect", 0.5), ("visit, effect", 0.9), ("revenue, effect", 0.5), ("revenue, effect", 0.9)]
    visit, revenue = [100 * (x - 1) for x in high[:3]], high[3:]
    plan = paragraph(FRONT, "- Plan with the interval")
    pairs, there = [record(f"simulation/0.6.0/criteo{name}.json") for name in ("", "-logistic", "-hundredth")], CHECKS.split("- The same on one real test")[1].split("\n- ")[0]
    above = [100 * (x["estimate over that on all rows"] - 1) for x in pairs]
    row = lambda x, a: [str(x["says"]["share"]), str(x["says"]["stopped"]), f"{a:.0f}%", str(x["intervals that hold it"])]
    assert [line.strip(" |").split(" | ")[1:] for line in there.splitlines() if "%" in line and "|" in line] == [*map(row, pairs, above)]
    assert all(f"on all {x['rows']:,} people" in text for text in (plan, there) for x in pairs) and f"more than {max(above):.0f}%." in there
    full = lambda x, a: [*(str(x["says"][k]) for k in ("share", "everybody", "open", "stopped")), *(f"{1000 * x[k]:.1f}" for k in ("mean estimate", "mean on all rows")), *row(x, a)[2:]]
    assert [r[1:] for r in table("D059")] == [*map(full, pairs, above)]
    gives(plan, [min(visit), max(visit), *ends(above)], PERCENT)
    gives(plan, revenue, r"\d\.\d")
    entry = paragraph(CHECKS, "- The estimate of a named share").replace("10%, 50% and 90% treated", "").replace("50% and 90% treated", "")
    gives(entry, [*visit, *(100 * x for x in held)], PERCENT)
    gives(entry.split("true gain of")[1].split("times it")[0], revenue, r"\d\.\d(?!%)")


def test_the_sizes_the_customers_and_the_strata_have_the_numbers_of_their_records():
    of = record("simulation/0.6.0/carriers/detect.json")
    assert [c["trials"] for c in of["cells"]] == [300] * 11 + [100]
    visits, revenue = ([100 * c["found"] for c in of["cells"] if c["row"][0].startswith(outcome)] for outcome in ("visit", "revenue"))
    said, half = [min(visits), max(visits), *revenue, *(100 * x for x in of["band"])], next(i for i, c in enumerate(of["cells"]) if c["row"][:2] == ["revenue, effect", 0.5])
    records = [json.loads(line) for line in (ROOT / "simulation/0.6.0/carriers/detect.jsonl").read_text().splitlines()[1:]]
    sizes = [r["size"] for r in records if r["job"][0] == half]
    checked = paragraph(CHECKS, "- The detectable difference")
    gives(re.sub("90% treated|top 30%|50% and with", "", checked), said, PERCENT)
    assert of["outside it"] == [half] and "The first is below the band of D032" in checked
    assert len(visits) == 10 and f"from {min(sizes):,} to {max(sizes):,} people" in checked
    gives(paragraph(SIZE, "Take more people for").replace("planned for 80%", ""), [*revenue, min(visits), max(visits)], PERCENT)
    before = record("simulation/detect.json")["cells"]
    within, (missed,) = ([100 * c["found"] for c in before if c["within"] == kept] for kept in (True, False))
    gives(paragraph(CHANGES, "- The README says how far").replace("planned for 80%", ""), [min(within), max(within), missed], PERCENT)

    of = record("simulation/0.6.0/rows.json")
    cells = {(c["kind"], c["world"], c["treated"]): c for c in of["cells"]}
    harm, shares = ([100 * cells["harm", world, 0.5][key] for world in ("not named", "named")] for key in ("said", "against"))
    assert of["failed"] == []
    files = {kind: sum(c["trials"] for c in of["cells"] if c["kind"] == kind) for kind in ("one by one", "as a whole", "a part of the rows")}
    assert [f"{n:,}" for n in files.values()] == re.findall(r"[\d,]+(?= files (?:whose rows|with customers|with 2%))", paragraph(CHECKS, "- Customers and copies"))
    gives(paragraph(CHECKS, "- Customers and copies"), [5, 95, 2, 90, *harm, 5, 15, *shares], PERCENT)
    line = next(line for line in FILE.splitlines() if line.startswith("| `--group`"))
    assert "more than doubled the wrong verdicts" in line and harm[0] > 2 * harm[1]

    checks = {name: record(f"simulation/{name}.json")["cells"] for name in ("columns", "drift")}
    count = lambda cells, key, kind: (sum(c[key] for c in cells if c["kind"] == kind), sum(c["trials"] for c in cells if c["kind"] == kind))
    assert record("simulation/drift.json")["failed"] == []
    for name, right in (("columns", 7999), ("drift", 8000)):
        assert [count(checks[name], "named", kind) for kind in ("even", "small parts", "parts of 100")] == [(0, 6000), (0, 4000), (0, 4000)]
        assert count(checks[name], "the right column alone", "drift") == (right, 8000)
        assert f"{right:,} of 8,000" in paragraph(CHECKS, "- The note on a column")
    assert "8,000 of 8,000" in paragraph(CHANGES, "- **Hear of rows") and "14,000 with one treated share" in paragraph(CHANGES, "- **Hear of rows")

    of, then = record("simulation/0.6.0/carriers/strata.json"), record("simulation/strata.json")
    way = lambda name, effect, of=of: [c for c in of["cells"] if (c["way"], c["effect"]) == (name, effect)]
    assert of["beyond it"] == of["stopped too often"] == [] and len(way("strata", False)) == 7
    without, with_it = ([100 * c["wrong"]["against"] for c in way(name, False)] for name in ("nothing", "strata"))
    table = max(100 * x for c in way("strata", False) for x in c["wrong"].values())
    right = [sum(c["right"] for c in way(name, True)) for name in ("strata", "true probability")]
    gives(paragraph(CHECKS, "- Parts with").replace("20%, 40%, 60% and 80%", ""),
          [table, 100 * of["bound"], max(with_it), min(without), max(without), 100 * right[0] / right[1]], PERCENT)
    gives(next(line for line in FILE.splitlines() if line.startswith("| `--strata`")), [max(without)], PERCENT)
    gives(paragraph(CHANGES, "- **Test in weeks"), [max(100 * c["wrong"]["against"] for c in way(name, False, then)) for name in ("nothing", "strata")], PERCENT)


def test_the_line_on_two_values_comes_and_helps_as_often_as_in_its_record():
    """In the reference, the changelog and the entry D057 with its table."""
    of = record("simulation/0.6.0/flags.json")
    kind = lambda name: [c for c in of["cells"] if c["kind"] == name]
    files = lambda name: sum(c["trials"] for c in kind(name))
    even, sets, few, tests = (kind(name) for name in ("even", "sets the share", "few rows", "verdicts"))
    entry, result = paragraph(CHECKS, "- The line on a column of two values"), decision("D057").split("- Result (")[1]
    assert of["failed"] == [] and not any(c["any named"] for c in even) and sum(c["named alone"] for c in sets) == files("sets the share")
    assert f"each of {len(even) + len(sets)} judged cells" in entry and f"in the {files('even'):,} files with one treated share" in entry
    assert f"In {files('sets the share'):,} of {files('sets the share'):,} files" in entry
    named = [f"{c['named alone']:,} of {c['trials']:,}" for c in few]
    assert all(x in text for x in named for text in (entry, result)) and all(c["any named"] == c["named alone"] for c in few)

    came = lambda treated, times: [100 * c["any named"] / c["trials"] for c in kind("mail") if c["treated"] == treated and c["what"] == times]
    assert not any(came(0.5, 1) + came(0.1, 1)) and f"{kind('mail')[0]['trials']} files in each of {len(kind('mail'))} cells" in entry
    often = [max(came(0.5, 1.25)), *ends(came(0.5, 1.5)), *ends(came(0.5, 1.75)), max(x for times in (1.25, 1.5, 1.75) for x in came(0.1, times))]
    gives(entry.split("In files that hold visits")[1].split("\n")[0], often, PERCENT)
    gives(result.split("files with `visit`")[1].split("\n")[0].replace("With 10% treated", ""), often, PERCENT)

    wrong = lambda way, outcome=None: [100 * c[f"{way} the line"]["wrong against nobody or everybody"] / c["trials"] for c in tests if outcome in (None, c["outcome"])]
    gives(entry.split("Tests without an effect")[1], [*ends(wrong("without", "purchase")), *ends(wrong("without", "amount")), *ends(wrong("with"))], PERCENT)
    gives(paragraph(NEWS, "- **A verdict can be wrong if VIPs"), [*ends(wrong("without")), *ends(wrong("with"))], PERCENT)
    assert [row[2:] for row in table("D057")] == [[str(c["stopped"]), *(f"{100 * c[f'{way} the line'][x] / c['trials']:.1f}%" for x in (
        "wrong against nobody or everybody", "wrong in some table") for way in ("without", "with"))] for c in tests]


def test_the_run_times_are_those_of_their_records():
    ms = record("timing/primary.json")["median ms per replicate, two models"]
    second = lambda v: ms[f"after, {v}"] / 1000
    gives(paragraph(TIME, "Seconds per half-sample at").split("json)): ")[1],
          [second(v) for v in ("every version", "V3", "V5", "V4", "V6", "V10", "V11")])
    assert round(second("V3"), 2) == round(second("V2*"), 2) and round(second("V5"), 2) == round(second("V9"), 2)

    runs = record("timing/versions.json")["runs"]
    rows = [line.strip("| ").split(" | ")[1:] for line in TIME.splitlines() if re.match(r"\| .* \| [\d,]+ \| \d \|", line)]
    keys = [("wall seconds", "0.3.0"), ("wall seconds", "0.4.0"), ("draw seconds", "0.4.0"),
            *(("peak MiB of the largest process", v) for v in ("0.3.0", "0.4.0"))]
    for (n, processes, *cells), (name, run) in zip(rows, runs.items(), strict=True):
        written = [cell.replace(",", "") for cell in cells]
        assert f"{n.replace(',', '')} rows" in name and processes == (re.findall(r"(\d) processes", name) or ["1"])[0]
        assert written == [f"{run[v][key]:.{len(cell.partition('.')[2])}f}" for cell, (key, v) in zip(written, keys, strict=True)]
    v3, large = runs["V3, 1000000 rows"], [runs[f"every version, 4200000 rows, {p} processes"]["0.4.0"] for p in (1, 4)]
    repeated = [r["half-sample seconds"] + r["draw seconds"] for r in large]
    gives(paragraph(TIME, "The half-samples of the first row"),
          [*(v3[v]["half-sample seconds"] for v in ("0.3.0", "0.4.0")), *((9 * x + r["wall seconds"]) / 60 for x, r in zip(repeated, large))],
          r"\b(\d+)(?= and \d+ seconds| seconds| minutes| in four)")


def test_the_run_times_with_the_shares_are_those_of_their_record():
    runs = record("timing/turns-0.6.0.json")["runs"].values()
    seconds = lambda run: [run[src]["compare seconds"][0] for src in ("before", "after")]
    times = [x for run in runs for x in (*seconds(run), run["after over before"]["median"])]
    for text in paragraph(TIME, "The intervals of the shares").split("json)). ")[1], paragraph(NEWS, "- A run with `--top` takes a little longer").split("five shares")[1]:
        gives(text, times, r"\b\d\d\d\b|\d\.\d\d")
    large = record("simulation/0.6.0/criteo-time.json")
    differ, share = (record(f"simulation/0.6.0/made-time{name}.json") for name in ("", "-2"))
    assert f"five shares it takes about {times[1] / 60:.0f} minutes in one process. " in README
    assert (f"With `--replicates {large['replicates']}` the {large['rows']:,} rows of a real test take about {large['seconds'] / 60:.0f} minutes and "
            f"{large['peak GB']:.1f} GB of memory, and as many rows whose scores all differ about {differ['seconds'] / 60:.0f} minutes.") in README
    said = paragraph(TIME, f"On {large['rows']:,} rows of Criteo's test")
    assert f"took {large['seconds']} seconds and {large['peak GB']} GB at its peak" in said and f"took {differ['seconds']} seconds and {differ['peak GB']} GB when every" in said
    assert f"{share['seconds']} seconds and {share['peak GB']} GB with scores of two decimals, about {share['different scores']['T']:,} different ones" in said
    assert {x["rows"] for x in (differ, share)} == {large["rows"], *differ["different scores"].values()}


def test_the_times_of_two_runs_at_once_are_those_of_their_record():
    runs = record("timing/together.json")["runs"]
    seconds = lambda at_once, threads: [r["seconds"] for r in runs if (r["runs at once"], r["OPENBLAS_NUM_THREADS"]) == (at_once, threads)]
    gives(paragraph(TIME, "When you run several"), [f(seconds(at_once, threads)) for threads in (None, "1") for at_once in (1, 2) for f in (min, max)])


def test_the_chance_of_a_refusal_is_the_level_of_the_test():
    assert f"about 1 of {1 / SHARE_LEVEL:.0f} sound files" in FILE and f"about 1 in {1 / SHARE_LEVEL:.0f} sound files" in section(REFERENCE, "The checks of the rows")


def test_the_readme_and_the_help_name_the_same_version_to_read(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    named = [re.findall(r"\bread (V\d+\*?)", text) for text in (help_text, FILE)]
    assert len(named[0]) == 1 and named[0] == named[1] and named[0][0] in OWN, named


def test_each_link_to_a_section_of_the_reference_names_one():
    slugs = {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in re.findall(r"^#+ (.*)$", REFERENCE, re.MULTILINE)}
    linked = re.findall(r"reference\.md#([\w-]+)", README) + re.findall(r"\]\(#([\w-]+)\)", REFERENCE)
    assert linked and set(linked) <= slugs
