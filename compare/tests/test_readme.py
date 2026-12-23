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
    drawn = {tuple(c["world"]): c["counts"] for c in record("simulation/draws.json")["cells"] if c["kind"] == "coverage"}
    now = [drawn[name, 0.5]["against wrong"] / 10 for name in worlds if name.endswith("no effect")]
    assert all(w["within band"] for w in worlds.values())
    gives(paragraph(CHECKS, "- Shares against treating nobody").replace("0 in 97% of the rows", ""),
          [*against, 93, 97, min(pairs), max(pairs), *above, *wrong], PERCENT)
    gives(paragraph(TREAT, "- Act on a share"), [above[1], above[0], now[1], now[0]], PERCENT)
    few = record("simulation/few.json")
    cells = {(t["outcome"], t["expected below the cut"]): 100 * t["share of trials whose intervals cover all four differences"]
             for t in few["table"]}
    gives(paragraph(CHECKS, "- Few outcomes").replace("reach 93%", ""), list(cells.values()), PERCENT)

    shares = record("simulation/shares.json")
    refused = sum(shares["refused, by level and kind"]["0.005"].values())
    assert f"in {shares['runs']:,} runs" in CHECKS and f"it stopped {refused}." in CHECKS


def test_the_check_of_the_intervals_gives_the_numbers_of_its_record():
    """draws.json beside misses.json, which has the count of 20 outcomes, the rule of version 0.3.0, on the same cells."""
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
    gives(paragraph(SMALL, "When most people").replace("80% to 95%", "").replace("5% to 95%", ""),
          [wrong[-1][0], half, old_wrong(same), beside[1], beside[4]], PERCENT)
    assert "In 96 kinds" in SMALL and "157 tables" in SMALL

    shares = [c["counts"][f"{t} covered"] / 10 for c in covered for t in ("against", "models")]
    margin = {v: covered[-1]["counts"][f"{v} covered"] / 10 for v in OWN if f"{v} covered" in covered[-1]["counts"]}
    others = sorted((x, v) for v, x in margin.items() if v != "V3")
    assert (others[0][1], others[-1][1]) == ("V9", "V11")
    gives(paragraph(CHECKS, "- Coverage").replace("50%", "").replace("90%", ""),
          [min(shares), max(shares), 91.4, margin["V3"], others[0][0], others[-1][0]], PERCENT)
    every = [*shares, *margin.values()]
    gives(paragraph(LIMITS, "- In nine kinds"), [min(every), max(every)], PERCENT)

    assert [c["world"][0] for c in weak] == ["log-SD 1.5 against 0.5", "log-SD 1.25 against 0.5", "amount"]
    shapes = [share(c, t) for c in weak for t in ("against", "models")]
    gives(paragraph(CHECKS, "- A known weakness, amounts").split(" In trials before")[0], shapes, PERCENT)
    gives(paragraph(LIMITS, "- When the treatment changes"), [shapes[4], shapes[0]], PERCENT)
    stores = next(c for c in judged if c["world"][0] == "20 stores, treated as a whole but for one row")
    text = paragraph(CHECKS, "- A known weakness, groups")
    gives(text, [6.9, 8.4, share(stores, "against"), share(stores, "models")], PERCENT)
    decision = (ROOT.parent / "DECISIONS.md").read_text("utf-8").split("\n## D029 ")[1]
    assert "with 4 such stores of 20, 6.9% and 8.4% of 1,000 trials were wrong" in decision
    assert "it was 6% to 7% with half of the rows treated, and 16% with two thirds" in decision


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
    assert "without the last minute" in README and round(v3["0.4.0"]["draw seconds"] / 60) == 1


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
