"""The README's commands print the output blocks it shows, line by line."""

import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from uplift_compare import cli, example
from uplift_compare.metrics import OWN

README = (Path(__file__).resolve().parents[1] / "README.md").read_text("utf-8")


def blocks(text):
    """The text of each fenced block, by its position after the block before."""
    return re.findall(r"```\w*\n(.*?)```", text, re.DOTALL)


def command(line, capsys):
    """Run one README command line and return what it prints, one entry per line."""
    words = shlex.split(line)
    if words[:3] == ["python", "-m", "uplift_compare.example"]:
        example.main(words[3:])
    else:
        assert words[0] == "uplift-compare", line
        cli.main(words[1:])
    return capsys.readouterr().out.splitlines()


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


@pytest.fixture
def run_here(tmp_path, monkeypatch):
    """In an empty directory, and without the `libraries` extra, whose versions the README's blocks leave out."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.modules["uplift_compare.compare"], "libraries", None)


def test_the_run_section_prints_its_blocks(run_here, capsys):
    run = README.split("\n## Run\n")[1].split("\n## ")[0]
    commands, output, top = blocks(run)[:3]
    generate, compare = commands.splitlines()
    assert command(generate, capsys) == []
    shown_in(output, command(compare, capsys))
    options = re.search(r"With the example above and `([^`]*)`, the output ends with", run)[1]
    shown_in(top, command(f"{compare} {options}", capsys), end=True)


def test_the_real_valued_section_prints_its_block(run_here, capsys):
    section = README.split("\n## Real-valued outcomes\n")[1].split("\n## ")[0]
    command(blocks(README.split("\n## Run\n")[1])[0].splitlines()[0], capsys)
    script, output = blocks(section)
    subprocess.run([sys.executable, "-c", script], check=True)
    margin = re.search(r"Then `(uplift-compare [^`]*)` prints", section)[1]
    shown_in(output, command(margin, capsys))


def test_the_readme_and_the_help_name_the_same_version_to_read(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    run = README.split("\n## Run\n")[1].split("\n## ")[0]
    named = [re.findall(r"\bread (V\d+\*?)", text) for text in (help_text, run)]
    assert len(named[0]) == 1 and named[0] == named[1] and named[0][0] in OWN, named
