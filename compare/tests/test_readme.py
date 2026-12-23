"""The commands of README.md and docs/reference.md print the output blocks shown, line by line, the sentences give the
numbers of the output and of the committed records, and the README's pipeline fails a build for a worse model."""

import json
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from uplift_compare import cli
from uplift_compare.metrics import OWN

compare_module = sys.modules["uplift_compare.compare"]

ROOT = Path(__file__).resolve().parents[1]
README, REFERENCE = ((ROOT / path).read_text("utf-8") for path in ("README.md", "docs/reference.md"))
# the command without the `libraries` extra, whose versions the blocks leave out
COMMAND = "import sys; from uplift_compare import cli; sys.modules['uplift_compare.compare'].libraries = None; cli.main()"


def section(text, title):
    return text.split(f"\n## {title}\n")[1].split("\n## ")[0]


def blocks(text):
    """The text of each fenced block, by its position after the block before."""
    return re.findall(r"```\w*\n(.*?)```", text, re.DOTALL)


COMPARE, TREAT, SMALL, LIMITS = (section(README, t) for t in ("Compare models", "How many to treat", "A small control group",
                                                               "Limits"))
PYTHON, RANDOM, PIPELINE, REAL, CHECKS, TIME = (section(REFERENCE, t) for t in (
    "From Python", "Better than random", "In a pipeline", "Real-valued outcomes", "Checks", "Run time"))


def python(*args, cwd):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The result of each command in the two pages and the lines it prints, run in an empty directory."""
    directory = tmp_path_factory.mktemp("readme")
    generate, compare = blocks(COMPARE)[0].splitlines()
    assert generate.startswith("python -m ")
    assert python(*shlex.split(generate)[1:], cwd=directory).stderr == ""
    assert python("-c", blocks(REAL)[0], cwd=directory).stderr == ""
    options = re.search(r"With `([^`]*)` added to the command above", TREAT)[1]
    commands = {"compare": compare, "top": f"{compare} {options}", "random": blocks(RANDOM)[0], "margin": blocks(REAL)[1]}

    def run(command):
        words = shlex.split(command)
        assert words[0] == "uplift-compare", command
        done = python("-c", COMMAND, *words[1:], "--json", cwd=directory)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(commands, pool.map(run, commands.values())))
    return directory, {name: (out, cli.table(out).splitlines()) for name, out in results.items()}


@pytest.mark.parametrize("name, block", [("compare", blocks(COMPARE)[1]), ("top", blocks(TREAT)[0]), ("random", blocks(RANDOM)[1]),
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
    if parts[-1] and name != "margin":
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


def test_the_sentences_after_the_blocks_give_the_output_s_numbers(runs):
    compare, top, margin = (runs[1][name][0] for name in ("compare", "top", "margin"))
    ab, ac = pair(compare["families"]["V3"], "A", "B"), pair(margin["families"]["V6"], "A", "C")
    gives(paragraph(COMPARE, "A ranks better than B"),
          [ab["difference"], ab["low"], ab["high"], ab["MDD"], ab["at sizes"][0]["MDD"]])
    gives(paragraph(REAL, "The values are in units"), [ac["difference"], ac["low"], ac["high"]])
    assert ab["separated"] == ac["separated"] == 1 and pair(margin["families"]["V6"], "A", "B")["separated"] == 0

    nobody, everybody = (lambda s, b=b: pair(top["top"]["against"], "A", b, s) for b in ("nobody", "everybody"))
    half = [p[key] for p in (nobody(0.5), everybody(0.5)) for key in ("difference", "low", "high")]
    gives(paragraph(TREAT, "- Treat about half"), half + [1000 * x for x in half[:3]])
    assert [s for s in top["top"]["shares"] if nobody(s)["separated"] == everybody(s)["separated"] == 1] == [0.3, 0.5, 0.7, 0.9]
    assert max(top["top"]["shares"], key=lambda s: nobody(s)["difference"]) == 0.5
    gives(paragraph(TREAT, "- At 0.1").removeprefix("- At 0.1"), [everybody(0.1)["low"], everybody(0.1)["high"]])
    assert everybody(0.1)["separated"] == 0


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
    few = python("-c", code.replace('"c', '"a').replace('read_csv("example.csv")', 'read_csv("example.csv").query("w == 1 or index < 40")'),
                 cwd=runs[0])
    assert (few.returncode, few.stderr) == (1, "")  # A is no worse, and a control group of about 20 rows is too small to say so
    assert worse.stdout.startswith("old - new: 0.0085 [") and better.stdout.startswith("old - new: -0.0027 [")


def test_the_command_exits_with_0_when_the_new_model_is_worse(runs):
    done = python("-m", "uplift_compare.cli", "example.csv", "--treatment", "w", "--outcome", "y", "--model", "new=c0",
                  "--model", "old=b0", "--primary", "V3", "--replicates", "200", cwd=runs[0])
    assert done.returncode == 0 and "a < b" in done.stdout


def test_the_python_example_runs(runs):
    done = python("-c", blocks(PYTHON)[0] + "print(list(out['families']))", cwd=runs[0])
    assert (done.stdout, done.stderr) == ("['V3']\n", "")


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
    gives(paragraph(README, "`--primary` names"), [any_version, min(alone.values()), max(alone.values())], PERCENT)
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
    gives(paragraph(TREAT, "- Act on a share"), [above[1], above[0], wrong[1], wrong[0]], PERCENT)
    few = record("simulation/few.json")
    cells = {(t["outcome"], t["expected below the cut"]): 100 * t["share of trials whose intervals cover all four differences"]
             for t in few["table"]}
    gives(paragraph(CHECKS, "- Few outcomes").replace("reach 93%", ""), list(cells.values()), PERCENT)

    cells = record("simulation/misses.json")["cells"]
    rules, tables = ("none", "count of 20", "misses of 2"), ("against", "models", "V3")

    def wrong(cell, rule, kinds=tables):
        return max(100 * cell["tables"].get(kind, {}).get(rule, {"wrong": 0})["wrong"] for kind in kinds)

    def kept(outcome, designs):
        """The share of the intervals' right verdicts that stay in the cells of these treated shares, tables and rows."""
        right = {rule: sum(c["trials"] * c["tables"].get(kind, {}).get(rule, {"right": 0})["right"] for c in cells for kind in tables
                           if c["effect"] is True and not c["judged"] and c["outcome"] == outcome and design(c) in designs) for rule in rules}
        return 100 * right["misses of 2"] / right["none"]

    design = lambda c: (c["treated"], c["table"], c["rows"])
    judged = [c for c in cells if c["judged"]]
    worst = [max(wrong(c, rule) for c in judged) for rule in rules]
    versions = {v: max(wrong(c, "misses of 2", (v,)) for c in judged) for v in OWN if v != "V3"}
    last = next(c for c in judged if wrong(c, "misses of 2", ("V11",)) == versions["V11"])
    assert (last["outcome"], *design(last)) == ("purchase", 0.95, "file", 8000) and max(versions, key=versions.get) == "V11"
    assert (len(judged), sum(not c["effect"] for c in judged), sum(c["treated"] == "by person" for c in judged)) == (80, 77, 4)
    assert record("simulation/misses.json")["over the bound"] == []
    gives(paragraph(CHECKS, "- Wrong verdicts").replace("5% to 95% are", "").replace("95% treated", ""),
          [*worst, 100 * record("simulation/misses.json")["bound"], versions["V11"], sorted(versions.values())[-2]], PERCENT)
    both = set.intersection(*({design(c) for c in cells if c["outcome"] == o and c["effect"] is True} for o in ("capped", "amount")))
    cap = [kept(o, both) for o in ("capped", "amount")]
    gives(paragraph(SMALL, "In simulated trials"), [worst[0], worst[2], *cap], PERCENT)
    shares = [{design(c) for c in cells if c["treated"] in treated} for treated in ((0.5,), (0.8, 0.9, 0.95), ("unequal",))]
    gives(paragraph(CHECKS, "- Right verdicts").replace("80% to 95% treated", ""),
          [*(kept(o, s) for o in ("purchase", "amount") for s in shares), *cap,
           max(wrong(c, "misses of 2") for c in cells if c["outcome"] == "capped" and not c["effect"])], PERCENT)
    limit = float(re.search(r"Above (\d+) the difference is `few`", REFERENCE)[1])
    assert "Above twice as often the verdict is `few`" in SMALL and limit == compare_module.MISSES == 2
    covered = [100 * top[every], *margin.values(), *heavy, *against, *pairs]
    assert sorted(margin, key=margin.get)[:2] == ["V10", "V6"] and sorted(covered)[:2] == [margin["V10"], margin["V6"]]
    gives(paragraph(LIMITS, "- Apart from the trials for `few`").replace("95% intervals", ""), [min(covered), max(covered)], PERCENT)

    shares = record("simulation/shares.json")
    refused = sum(shares["refused, by level and kind"]["0.005"].values())
    assert f"in {shares['runs']:,} runs" in CHECKS and f"it stopped {refused}." in CHECKS


def test_the_run_times_are_those_of_their_records():
    ms = record("timing/primary.json")["median ms per replicate, two models"]
    second = lambda v: ms[f"after, {v}"] / 1000
    gives(paragraph(TIME, "Seconds per replicate at").split("json)): ")[1],
          [second(v) for v in ("every version", "V3", "V5", "V4", "V6", "V10", "V11", "V3 and five top shares")])
    assert round(second("V3"), 2) == round(second("V2*"), 2) and round(second("V5"), 2) == round(second("V9"), 2)
    assert f"about {2000 * second('V3') / 60:.0f} minutes in one process" in README
    rows = [line.split(" | ") for line in TIME.splitlines() if re.match(r"\| [\d,]+ \| \d", line)]
    runs = record("timing/record.json")["runs"]
    keys = ("rows", "processes", "seconds per replicate per model per million rows", "wall seconds (time -v)",
            "compare seconds outside the replicates", "peak RSS MiB (largest process)")
    for row, r in zip(rows, runs, strict=True):
        written = [cell.strip("| ").replace(",", "") for cell in row]
        assert written == [f"{r[key]:.{len(cell.partition('.')[2])}f}" for cell, key in zip(written, keys, strict=True)]


def test_the_readme_and_the_help_name_the_same_version_to_read(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    named = [re.findall(r"\bread (V\d+\*?)", text) for text in (help_text, COMPARE)]
    assert len(named[0]) == 1 and named[0] == named[1] and named[0][0] in OWN, named


def test_each_link_to_a_section_of_the_reference_names_one():
    slugs = {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in re.findall(r"^#+ (.*)$", REFERENCE, re.MULTILINE)}
    linked = re.findall(r"reference\.md#([\w-]+)", README) + re.findall(r"\]\(#([\w-]+)\)", REFERENCE)
    assert linked and set(linked) <= slugs
