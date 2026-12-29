"""The commands of README.md and docs/reference.md print the output blocks shown, line by line, the sentences give the
numbers of the output and of the committed records, and the README's pipeline fails a build for a worse model."""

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
SHARES, SIZE, TRAIN, FILE, LIMITS = (section(README, t) for t in (
    "Which share to treat", "How large the next test must be", "From two models to the file", "Your file", "Limits"))
PYTHON, RANDOM, PIPELINE, REAL, CHECKS, TIME = (section(REFERENCE, t) for t in (
    "From Python", "Better than random", "In a pipeline", "Real-valued outcomes", "Checks", "Run time"))
CHANGES = section(re.sub(r"\] - [0-9-]+\n", "]\n", (ROOT / "CHANGELOG.md").read_text("utf-8")), "[0.5.0]")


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
    commands = {"front": compare, "random": blocks(RANDOM)[0], "margin": blocks(REAL)[1]}

    def run(command):
        words = shlex.split(command)
        assert words[0] == "uplift-compare", command
        done = python("-c", COMMAND, *words[1:], "--json", cwd=directory)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(commands, pool.map(run, commands.values())))
    return directory, {name: (out, cli.table(out, range(2, out["rows"] + 2)).splitlines()) for name, out in results.items()}


@pytest.mark.parametrize("name, block", [("front", blocks(FRONT)[1]), ("front", blocks(FRONT)[2]), ("random", blocks(RANDOM)[1]),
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
    """draws.json beside misses.json, which has the count of 20 outcomes, the rule of version 0.3.0, on the same cells. The README's limits have the
    numbers of the cells that the rule of D046 reaches from draws-rule.jsonl."""
    record_of = record("simulation/draws.json")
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
    assert len(wrong) == 157 and wrong[-1][1:] == ("against", ("amount", True, 0.5, "cut", 6900))
    assert wrong[-2][1:] == ("V3", ("purchase", False, 0.9, "file", 6000)) and versions[-1][1] == "V10" and versions[-1][0][1] == wrong[-2][2]
    gives(paragraph(CHECKS, "- Wrong verdicts").replace("5% to 95% are", "").replace("90% treated", ""),
          [wrong[-1][0], 8.3, half, wrong[-2][0], versions[-1][0][0], versions[-2][0][0], old_wrong(same)], PERCENT)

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
    reached = {r["cell"]: r for r in map(json.loads, (ROOT / "simulation/draws-rule.jsonl").read_text().splitlines())}  # with the rule of D046
    assert {str(i) for i in reached} == set(record("simulation/reach.json")["draws"]["reached"])
    now = {t: [share(reached.get(c["cell"], c), t) for c in judged if f"{t} wrong" in c["counts"]] for t in tables}
    gives(paragraph(LIMITS, "- In 96 kinds"), [max(map(max, now.values()))], PERCENT)

    shares = [c["counts"][f"{t} covered"] / 10 for c in covered for t in ("against", "models")]
    margin = {v: covered[-1]["counts"][f"{v} covered"] / 10 for v in OWN if f"{v} covered" in covered[-1]["counts"]}
    others = sorted((x, v) for v, x in margin.items() if v != "V3")
    assert (others[0][1], others[-1][1]) == ("V9", "V11")
    gives(paragraph(CHECKS, "- Coverage").replace("50%", "").replace("90%", ""),
          [min(shares), max(shares), 91.4, margin["V3"], others[0][0], others[-1][0]], PERCENT)

    assert [c["world"][0] for c in weak] == ["log-SD 1.5 against 0.5", "log-SD 1.25 against 0.5", "amount"]
    shapes = [share(c, t) for c in weak for t in ("against", "models")]
    gives(paragraph(CHECKS, "- A known weakness, amounts"), shapes, PERCENT)
    ruled = [share(reached.get(c["cell"], c), "against") for c in weak]
    gives(paragraph(LIMITS, "- **With a revenue").split("Where the treatment changes")[1].split(" Where the treated people")[0], [min(ruled), max(ruled)], PERCENT)
    entry = paragraph(CHECKS, "- The cells of the entry on wrong verdicts").replace("at 90% treated", "")
    most = next(c for c in judged if world(c) == wrong[-1][2])
    alone = [reached[c["cell"]] | {"few": record("simulation/reach.json")["draws"]["reached"][str(c["cell"])]} for c in covered if c["cell"] in reached]
    holds = [c["counts"]["against covered"] / 10 for c in alone]
    without = [100 * c["counts"]["against covered"] / (c["trials"] - c["few"]) for c in alone]
    gives(entry, [max(share(reached[c["cell"]], "against") for c in judged if c["cell"] in reached), wrong[-1][0], share(reached[most["cell"]], "against"), max(now["V3"]),
                  ruled[-1], *holds, 91.4, *without], PERCENT)
    gives(paragraph(CHANGES, "- A row that is `few`"), [holds[1], 91.4, without[1]], PERCENT)
    assert f"in {len(reached)} of the {len(cells)} cells" in entry and max(now["V3"]) == max(map(max, now.values()))
    stores = next(c for c in judged if c["world"][0] == "20 stores, treated as a whole but for one row")
    gives(paragraph(CHECKS, "- A known weakness, groups"), [share(stores, "against"), share(stores, "models")], PERCENT)


def test_the_answer_s_prices_are_those_of_its_record():
    """In the command's last line, the README's sentence on the two ways on and the reference."""
    of = record("simulation/answers.json")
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
    of = record("simulation/sizes.json")
    sizes = {int(n): x for n, x in of["sizes"].items()}
    assert of["stopped too often"] == [] and all(x["lost by harm"] > x["lost"] for x in sizes.values())
    assert {n: answer.SIMULATED[n] for n in sizes} == {n: tuple(round(v, 2) for v in (*x["earned"], x["lost"], x["lost by harm"])) for n, x in sizes.items()}
    # what a test between two sizes gets is not better than what the larger one would
    assert all(a[0] < b[0] and a[2] > b[2] for a, b in itertools.pairwise(answer.SIMULATED.values()))
    small = [100 * x for x in (*sizes[3000]["earned"], sizes[3000]["lost"], sizes[3000]["lost by harm"])]
    gives(paragraph(CHANGES, "- **Read the answer").split("With 3,000 people")[1], small, PERCENT)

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
        assert outcome == "visit" or n == 10_000 or max(part("the answer with the largest estimate")) < 100 * cells[0]["everybody"] / cells[0]["best plan"]


def test_the_costs_taken_off_the_outcome_are_wrong_as_often_as_in_their_record():
    rare = [c for c in record("simulation/own.json")["cells"] if c["test"] == "rare"]
    said = paragraph(section(REFERENCE, "Output"), "Do not take a cost")
    gives(said, [100 * c[way]["against"] for way in ("wrong with the cost in the outcome", "wrong with a number") for c in rare], PERCENT)
    assert [f"{c['rows']:,}" for c in rare] == re.findall(r"of (?:those of )?(\d,\d+)", said)


def test_the_rule_on_treated_buyers_takes_and_leaves_as_many_verdicts_as_in_its_records():
    rule, before, right, taken = (record(f"simulation/{name}.json") for name in ("rule", "buyers", "right", "taken"))
    wrong, without = ([100 * c["wrong with at least"]["0"] for c in x["cells"]] for x in (rule, before))
    lost, none = ([100 * c["lost"] for c in right["cells"] if (c["world"], c["treated"]) == (f"revenue, {world}", 0.1)] for world in ("effect", "no effect"))
    part = {(c["world"], c["treated who bought from"]): 100 * (1 - c["right verdicts"][1] / c["right verdicts"][0]) for c in taken["classes"]}
    few = [x for (world, low), x in part.items() if world == "effect" and low < 100]
    said = paragraph(LIMITS, "- A verdict on a share needs 3")
    treated = {c["cell"]: c["treated who bought"] for c in rule["cells"]}  # with 90% treated, and beside them the control people who bought
    rises = [100 * (treated[c["cell"]] / 9 / c["bought in the smaller arm"][1] - 1) for c in record("simulation/equal.json")["cells"] if c["cell"] in (14, 17)]
    gives(said.replace("With 10% treated", ""), [min(few), max(few), part["effect", 100], part["effect", 200], *rises, max(wrong)], PERCENT)
    assert "most did in tests of up to 20,000 people" in said and min(lost) > 50
    words = taken["words"]
    assert f"in all {words['tests']:,} simulated tests" in said and words["another plan"] == 0

    gives(paragraph(CHECKS, "- A verdict on a share with few"), [*rises, min(wrong), max(wrong), min(without), max(without)], PERCENT)
    entry = paragraph(CHECKS, "- What that rule takes")
    gives(entry.replace("With 10% treated", ""), lost + none, PERCENT)
    assert f"in {len(right['beyond it'])} of the {right['judged']} cells" in entry and f"in all {words['tests']:,} tests" in entry
    assert f"In {words['another saying']} of them, all with harm" in entry and all("harm" in right["cells"][int(i)]["world"] for i in words["by cell"])
    rows = [line.split("|") for line in CHECKS.split("| It works |")[1].split("\n- ")[0].splitlines()[2:] if line]
    lows = list(dict.fromkeys(low for _, low in part))
    assert [int(row[1].split()[0]) for row in rows] == lows
    gives(" ".join(x for row in rows for x in row[2:]), [part[world, low] for low in lows for world in ("effect", "no effect", "harm")], PERCENT)


def test_the_verdicts_where_more_people_buy_are_wrong_as_often_as_in_their_record():
    cells = record("simulation/rise.json")["cells"]
    wrong = lambda c: [100 * x for x in reversed(c["wrong without the rule and with it"])]  # with it and without
    ends = lambda of: [min(of), max(of)]
    known, wide = {c["cell"]: c for c in cells}, 16
    half = [ends([wrong(c)[0] for c in cells if (c["rows"], c["treated"]) == (rows, 0.5)]) for rows in (6000, 20_000)]
    tenth = [ends(of) for of in zip(*(wrong(c) for c in cells if c["treated"] == 0.1))]
    # the wrong verdicts on a share with the rule, by what they say
    over, under, gain, less = ([100 * sum(v[3] for v in c["tests with a wrong verdict with the rule, by verdict at any share"] if v[:3] == ["a share", *kind])
                                for c in cells] for kind in (("everybody", 1), ("nobody", -1), ("nobody", 1), ("everybody", -1)))
    plans = max(100 * (c["says"][1]["share"] + c["says"][1]["everybody"]) for c in cells)
    said = paragraph(LIMITS, "- **With a revenue").split("Where the treatment changes")[0]
    gives(said.split("the table of the shares")[1].replace("from 3% to 4.5%", ""), [*half[0], *half[1], wrong(known[wide])[0], *tenth[0], max(gain), plans], PERCENT)
    assert [known[wide][k] for k in ("rows", "treated", "times", "spread")] == [6000, 0.5, 1.5, 1.5]

    again, most = paragraph(CHANGES, "- **Running it again").split("its table")[1], known[8]
    gives(again.replace("from 3% to 6%", ""), [wrong(most)[0], *tenth[1], *tenth[0]], PERCENT)
    gone = [w[1] - w[0] for w in (wrong(c) for c in cells if (c["rows"], c["treated"], c["times"]) == (20_000, 0.1, 2))]
    gives(again.split("it took only")[1], ends(gone), r"(\d\.\d)(?= to| points)")
    assert [most[k] for k in ("rows", "treated", "times", "spread")] == [6000, 0.5, 3, 1.5] and len({f"{x:.1f}" for x in wrong(most)}) == 1
    assert f"in {sum(c['treated'] == 0.1 for c in cells)} kinds" in again

    entry = CHECKS.split("- Verdicts on a share where")[1].split("\n- ")[0]
    tables = [ends([100 * c[f"wrong, {name}"] for c in cells]) for name in ("models", "V3")]
    gives(entry.split("With the rule, ")[1], [*ends(over), *ends(under), max(gain), max(less), *tables[0], *tables[1], plans], PERCENT)
    rows = [[x.strip() for x in line.split("|")[1:-1]] for line in entry.splitlines() if "%" in line and "|" in line]
    rate = lambda c, times: f"{100 * c['bought without treatment'] * times:.4g}%"
    assert rows == [[f"{c['rows']:,}", f"{c['treated']:.0%}", f"{rate(c, 1)} to {rate(c, c['times'])}", str(c["spread"]), *(f"{x:.1f}%" for x in wrong(c))] for c in cells]
    assert f"in each of {len(cells)} cells" in entry and all(f"{np.sqrt(np.expm1(c['spread'] ** 2)):.1f}" in entry.split("\n")[0] for c in cells)


def test_the_verdicts_where_few_people_buy_for_much_are_wrong_as_often_as_in_their_record():
    record_ = record("simulation/large.json")
    cells, half = record_["cells"], record_["tests, and the part of them that is wrong, by"]["people who bring half, from"]
    few = [c for c in cells if c["treated people who buy for much"] <= 20]
    wrong = [100 * f(c["wrong"] for c in few) for f in (min, max)]
    said = paragraph(LIMITS, "- **With a revenue").split(" In tests of 10,000")[1]
    gives(said, [*wrong, max(100 * c["the answer names a share or everybody"] for c in few)], PERCENT)
    gives(paragraph(CHANGES, "- **Nor does it help").split("Where the treated people")[0], wrong, PERCENT)
    assert {c["people"] for c in cells} == {10_000} and [f(c["treated people who buy for much"] for c in few) for f in (min, max)] == [5, 20]
    entry = (ROOT.parent / "DECISIONS.md").read_text("utf-8").split("## D052 ")[1].split("\n## ")[0]
    rows = [[x.strip() for x in line.split("|")[1:-1]] for line in entry.splitlines() if "%" in line and "|" in line]
    kinds = ("a share more than everybody", "a share less than nobody")
    parts = lambda c: (c["wrong"], *(c["wrong, by verdict"][k] for k in kinds), c["the answer names a share or everybody"])
    assert rows == [[f"{c['treated']:.0%}", f"{c['treated people who buy for much']:g}", f"{c['times']:g} times", f"{c['part']:.0%}", *(f"{x:.1%}" for x in parts(c))] for c in cells]
    sides = [[sum(n * part for n, part in of) / sum(n for n, _ in of), sum(n for n, _ in of)] for of in (
        [half[k] for k in half if int(k) < 50], [half[k] for k in half if int(k) >= 50])]
    sign = entry.split("- The sign:")[1]
    assert all(f"{n:,}" in sign for _, n in sides)
    gives(sign, [100 * part for part, _ in sides], PERCENT)
    tests = [r for r in map(json.loads, (ROOT / "simulation/large.jsonl").read_text().splitlines()[1:]) if r["job"][0] < 2 and "half" in r and r["half"][0] >= 100]
    assert f"in {len(tests)} tests of the first two cells" in sign and f"{sum(bool(r['wrong']) for r in tests)} of these were wrong" in sign
    more = [100 * f(c["wrong"] for c in cells if c not in few) for f in (min, max)]
    gives(paragraph(CHECKS, "- Verdicts on a share where few people").split("the table of the shares")[1].replace("37.5 to", ""), [*wrong, *more, *(100 * part for part, _ in sides)], PERCENT)


def test_the_verdicts_where_people_spend_more_each_are_wrong_as_often_as_in_their_record():
    cells = record("simulation/each.json")["cells"]
    ends = lambda of: [100 * f(c["wrong"] for c in of) for f in (min, max)]
    for text in (paragraph(LIMITS, "- **With a revenue"), paragraph(CHANGES, "- **Nor does it help")):
        gives(text.split("1.5 or 2 times as much, it was wrong in ")[1].split(". ")[0], ends(cells), PERCENT)
    sizes = [ends([c for c in cells if c["people"] == people]) for people in (6000, 20_000)]
    gives(paragraph(CHECKS, "- Verdicts on a share where people spend").split("the table of the shares")[1], [x for size in sizes for x in size], PERCENT)
    entry = (ROOT.parent / "DECISIONS.md").read_text("utf-8").split("## D054 ")[1].split("\n## ")[0].split("- Result")[1]
    rows = [[x.strip() for x in line.split("|")[1:-1]] for line in entry.splitlines() if "%" in line and "|" in line]
    parts = lambda c: (c["wrong"], *(c["wrong, by verdict"][k] for k in ("a share more than everybody", "a share less than nobody")), c["the answer names a share or everybody"])
    assert rows == [[f"{c['people']:,}", f"{c['treated']:.0%}", f"{c['times']:g} times", *(f"{x:.1%}" for x in parts(c))] for c in cells]
    assert {c["times"] for c in cells} == {1.5, 2} and sum(c["wrong"] > 0.083 for c in cells) == 7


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
    cells = record("simulation/named.json")["cells"]
    high, held = ([c[key] for c in cells] for key in ("estimate over true gain", "intervals that hold the true gain"))
    assert [(c["world"], c["treated"]) for c in cells] == [("visit, effect", 0.1), ("visit, effect", 0.5), ("visit, effect", 0.9), ("revenue, effect", 0.5), ("revenue, effect", 0.9)]
    visit, revenue = [100 * (x - 1) for x in high[:3]], high[3:]
    plan = paragraph(FRONT, "- Plan with the interval")
    gives(plan, [min(visit), max(visit)], PERCENT)
    gives(plan, revenue, r"\d\.\d")
    entry = paragraph(CHECKS, "- The estimate of a named share").replace("10%, 50% and 90% treated", "").replace("50% and 90% treated", "")
    gives(entry, [*visit, *(100 * x for x in held)], PERCENT)
    gives(entry.split("times it")[0], revenue, r"\d\.\d(?!%)")


def test_the_sizes_the_customers_and_the_strata_have_the_numbers_of_their_records():
    of = record("simulation/detect.json")
    (at, missed), = [(i, c) for i, c in enumerate(of["cells"]) if not c["within"]]  # why --detect was taken out (D032)
    found = [100 * c["found"] for c in of["cells"] if c["within"]]
    assert of["outside it"] == [at] and [c["trials"] for c in of["cells"]] == [300] * 11 + [100] and missed["row"][:2] == ["revenue, effect", 0.5]
    said = [min(found), max(found), 100 * missed["found"]]
    sizes = [json.loads(line)["size"] for line in (ROOT / "simulation/detect.jsonl").read_text().splitlines()[1:] if json.loads(line)["job"][0] == at]
    checked = paragraph(CHECKS, "- The detectable difference")
    gives(checked.replace("90% treated", "").replace("top 30%", ""), [*said, 75, 85], PERCENT)
    assert f"from {min(sizes):,} to {max(sizes):,} people" in checked
    gives(paragraph(SIZE, "Take more people if").replace("planned for 80%", ""), said, PERCENT)
    gives(paragraph(CHANGES, "- The README says how far").replace("planned for 80%", ""), said, PERCENT)

    of = record("simulation/rows.json")
    cells = {(c["kind"], c["world"], c["treated"]): c for c in of["cells"]}
    assert of["failed"] == [of["cells"].index(cells["even", "parts", 0.1])]  # the note that was taken out (D034)
    harm = [100 * cells["harm", world, 0.5]["said"] for world in ("not named", "named")]
    files = {kind: sum(c["trials"] for c in of["cells"] if c["kind"] == kind) for kind in ("one by one", "as a whole", "a part of the rows")}
    assert [f"{n:,}" for n in files.values()] == re.findall(r"[\d,]+(?= files (?:whose rows|with customers|with 2%))", paragraph(CHECKS, "- Customers and copies"))
    gives(paragraph(CHECKS, "- Customers and copies"), [5, 95, 2, 90, *harm, 5, 15], PERCENT)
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

    of = record("simulation/strata.json")
    way = lambda name, effect: [c for c in of["cells"] if (c["way"], c["effect"]) == (name, effect)]
    assert of["beyond it"] == of["stopped too often"] == [] and len(way("strata", False)) == 7
    without, with_it = ([100 * c["wrong"]["against"] for c in way(name, False)] for name in ("nothing", "strata"))
    table = max(100 * x for c in way("strata", False) for x in c["wrong"].values())
    right = [sum(c["right"] for c in way(name, True)) for name in ("strata", "true probability")]
    gives(paragraph(CHECKS, "- Parts with").replace("20%, 40%, 60% and 80%", ""),
          [table, 100 * of["bound"], max(with_it), min(without), max(without), 100 * right[0] / right[1]], PERCENT)
    gives(next(line for line in FILE.splitlines() if line.startswith("| `--strata`")), [max(without)], PERCENT)
    gives(paragraph(CHANGES, "- **Test in weeks"), [max(without), max(with_it)], PERCENT)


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
    assert f"takes about {v3['0.4.0']['wall seconds'] / 60:.0f} minutes in one process" in README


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
