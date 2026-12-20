"""The README's commands print the output blocks it shows, line by line, and the sentences after them their numbers."""

import contextlib
import io
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from uplift_compare import cli, example
from uplift_compare.metrics import OWN

README = (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8")
RUN = README.split("\n## Run\n")[1].split("\n## ")[0]
REAL = README.split("\n## Real-valued outcomes\n")[1].split("\n## ")[0]


def blocks(text):
    """The text of each fenced block, by its position after the block before."""
    return re.findall(r"```\w*\n(.*?)```", text, re.DOTALL)


def after(text, block):
    """The paragraph after fenced block number `block` of `text`."""
    return text.split("```")[2 * block + 2].strip().split("\n\n")[0]


def command(line):
    """Run one README command line; return what it prints, one entry per line, and the result it prints, if any."""
    words = shlex.split(line)
    printed, results, table = io.StringIO(), [], cli.table
    with contextlib.redirect_stdout(printed), pytest.MonkeyPatch.context() as patch:
        if words[:3] == ["python", "-m", "uplift_compare.example"]:
            example.main(words[3:])
        else:
            assert words[0] == "uplift-compare", line
            patch.setattr(cli, "table", lambda out: results.append(out) or table(out))
            cli.main(words[1:])
    return printed.getvalue().splitlines(), results[0] if results else None


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Each README command's lines and result, run once in an empty directory and without the `libraries` extra,
    whose versions the README's blocks leave out."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("readme"))
        patch.setattr(sys.modules["uplift_compare.compare"], "libraries", None)
        generate, compare = blocks(RUN)[0].splitlines()
        assert command(generate) == ([], None)
        options = re.search(r"With the example above and `([^`]*)`, the output ends with", RUN)[1]
        subprocess.run([sys.executable, "-c", blocks(REAL)[0]], check=True)
        margin = re.search(r"Then `(uplift-compare [^`]*)` prints", REAL)[1]
        return {"run": command(compare), "top": command(f"{compare} {options}"), "margin": command(margin)}


def shown_in(block, out, end=False):
    """Each run of lines between the `...` lines of `block` is in `out` as it stands: the first from the first line of
    `out` (or with `end`, the last up to its last line), each later one from the line that begins as it does."""
    parts = [part.splitlines() for part in re.split(r"^\.\.\.\n", block, flags=re.MULTILINE)]
    if end:
        assert out[-len(parts[-1]):] == parts[-1]
        return
    assert out[:len(parts[0])] == parts[0]
    for part in parts[1:]:
        start = next(i for i, line in enumerate(out) if line.split()[:1] == part[0].split()[:1])
        assert out[start:start + len(part)] == part


def test_the_run_section_prints_its_blocks(runs):
    output, top = blocks(RUN)[1:3]
    shown_in(output, runs["run"][0])
    shown_in(top, runs["top"][0], end=True)


def test_the_real_valued_section_prints_its_block(runs):
    shown_in(blocks(REAL)[1], runs["margin"][0])


def pair(family, a, b, share=None):
    return next(p for p in family["pairs"] if (p["a"], p["b"], p.get("share")) == (a, b, share))


def test_the_paragraph_after_each_block_gives_the_output_s_numbers_rounded(runs):
    run, top, margin = (runs[k][1] for k in ("run", "top", "margin"))
    ab, ac = pair(run["families"]["V6"], "A", "B"), pair(margin["families"]["V6"], "A", "C")
    top_ab = pair(top["top"], "A", "B", 0.3)
    a_top = top["top"]["values"]["A"][0]
    for paragraph, values in [
        (after(RUN, 1), [ab["difference"], ab["low"], ab["high"], ab["MDD"], ab["MDD_sim"], ab["at sizes"][0]["MDD"]]),
        (after(RUN, 2), [a_top, 1000 * a_top, top_ab["difference"], top_ab["low"], top_ab["high"]]),
        (after(REAL, 1), [ac["difference"], ac["low"], ac["high"]]),
    ]:
        written = re.findall(r"\d+\.\d+", paragraph)
        assert written == [f"{v:.{len(w.split('.')[1])}f}" for w, v in zip(written, values, strict=True)], paragraph


def test_the_readme_and_the_help_name_the_same_version_to_read(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    named = [re.findall(r"\bread (V\d+\*?)", text) for text in (help_text, RUN)]
    assert len(named[0]) == 1 and named[0] == named[1] and named[0][0] in OWN, named
