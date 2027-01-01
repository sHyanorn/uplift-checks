import csv
import json
import multiprocessing
import re
import subprocess
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

from uplift_compare import cli, compare, example
from uplift_compare.metrics import OWN

ARGS = ["--treatment", "w", "--outcome", "y", "--model", "A=a0,a1,a2", "--model", "B=b0,b1,b2", "--model", "C=c0,c1,c2",
        "--mu0", "mu0", "--mu1", "mu1", "--size", "100000", "--replicates", "20", "--seed", "3"]


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    path = tmp_path_factory.mktemp("cli") / "example.csv"
    example.main([str(path), "--rows", "2000"])
    return path


def test_json_equals_compare(path, capsys):
    cli.main([str(path), *ARGS, "--json"])
    printed = json.loads(capsys.readouterr().out)
    data = pd.read_csv(path)
    models = {m: [f"{m.lower()}{s}" for s in range(3)] for m in "ABC"}
    assert printed == compare(data, "w", "y", models, "mu0", "mu1", sizes=[100_000], replicates=20, seed=3)


def test_details_print_every_row_with_all_its_numbers(path, capsys):
    cli.main([str(path), *ARGS, "--details"])
    out = capsys.readouterr().out
    assert out.startswith("2000 rows, ")
    for v in ("V2*", "V3", "V4", "V5", "V6", "V9", "V10", "V11"):
        assert f"\n{v}: simultaneous 95% intervals over 3 pairs, low = difference - " in out
    assert "MDD at 100,000" in out and "\nA - B " in out


def result(path, capsys, *args):
    """What the command prints, as JSON and as text."""
    cli.main([str(path), *ARGS, *args, "--json"])
    printed = json.loads(capsys.readouterr().out)
    cli.main([str(path), *ARGS, *args])
    return printed, capsys.readouterr().out


SHOWN = {1: "a > b", -1: "a < b", 0: "no"}


def test_the_table_has_the_verdict_of_every_row(path, capsys):
    """The cells under each title against the records: V3's pairs and the shares with their intervals, the other verdicts alone."""
    printed, out = result(path, capsys, "--top", "0.1", "--top", "0.5", "--cost", "0.01")
    body, answer = out.split("\n\nAnswer (")
    assert "Answer (" + answer == printed["answer"] + "\n"
    _, models, versions, shares, same = ([re.split(r"\s{2,}", line) for line in part.splitlines()] for part in body.split("\n\n"))
    verdict = lambda p: "no (seeds)" if not p["separated"] and p["low"] * p["high"] > 0 else SHOWN[p["separated"]]
    row = lambda p, scale=1: [cli.short(scale * p[x]) for x in ("difference", "low", "high")] + [verdict(p), cli.short(scale * p["at sizes"][0]["MDD_sim"])]
    label = lambda p: f"{p['a']} - {p['b']}"
    others = [v for v in OWN if v != "V3"]
    assert models[0] == ["Models by V3: 95% intervals that hold for all 3 differences at once"]
    assert models[2:] == [[label(p), *row(p)] for p in printed["families"]["V3"]["pairs"]]
    assert versions[1] == ["pair", *others]
    assert versions[2:] == [[label(p), *(verdict(printed["families"][v]["pairs"][k]) for v in others)]
                            for k, p in enumerate(printed["families"]["V3"]["pairs"])]
    against = {(p["a"], p["b"], p["share"]): p for p in printed["top"]["against"]["pairs"]}
    assert shares[0] == ["Top shares, per 1,000 people, less 10 per 1,000 treated: 95% intervals that hold for all 13 differences at once"]
    assert shares[2] == ["everybody", "1", *row(against["everybody", "nobody", 1], 1000)]
    assert shares[3:] == [[m, f"{s}", *row(against[m, "nobody", s], 1000), *row(against[m, "everybody", s], 1000)] for m in "ABC" for s in (0.1, 0.5)]
    assert same[1:4] == [["pair", "0.1", "0.5"], *([label(a), verdict(a), verdict(b)] for a, b in zip(printed["top"]["pairs"][:2], printed["top"]["pairs"][3:]))]
    assert max(map(len, body.splitlines())) <= 140


def test_primary(path, capsys):
    cli.main([str(path), *ARGS, "--primary", "V6", "--json"])
    printed = json.loads(capsys.readouterr().out)
    models = {m: [f"{m.lower()}{s}" for s in range(3)] for m in "ABC"}
    assert printed == compare(pd.read_csv(path), "w", "y", models, "mu0", "mu1", sizes=[100_000], replicates=20, seed=3,
                              primary="V6")
    cli.main([str(path), *ARGS, "--primary", "V6", "--details"])
    out = capsys.readouterr().out
    assert "\nV6: simultaneous 95% intervals over 3 pairs, low = difference - " in out and out.count("simultaneous") == 1
    with pytest.raises(SystemExit) as stop:
        cli.main([str(path), *ARGS, "--primary", "V7"])
    error = capsys.readouterr().err
    assert stop.value.code == 2 and "invalid choice: 'V7'" in error
    assert all(v in error.split("choose from")[1] for v in OWN)


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out == f"uplift-compare {version('uplift-compare')}\n"


def test_top_shares(path, capsys):
    top = ["--top", "0.1", "--top", "0.5", "--cost", "0.01"]
    cli.main([str(path), *ARGS, *top, "--json"])
    printed = json.loads(capsys.readouterr().out)
    models = {m: [f"{m.lower()}{s}" for s in range(3)] for m in "ABC"}
    assert printed == compare(pd.read_csv(path), "w", "y", models, "mu0", "mu1", sizes=[100_000], replicates=20, seed=3,
                              top=[0.1, 0.5], cost=0.01)
    cli.main([str(path), *ARGS, *top, "--details"])
    out = capsys.readouterr().out
    assert ("\nValue per row of treating each model's top share of rows, from the scores of V6 and V11, less 0.01 per "
            "treated row\n") in out
    assert "\nTop shares: simultaneous 95% intervals over 6 differences, low = difference - " in out and "\nA - B    0.5 " in out
    everybody = printed["top"]["everybody"]
    assert (f"\nTreating each model's top share against treating nobody, worth 0 per row, and everybody, worth {everybody:.4g}: "
            "simultaneous 95% intervals over 13 differences, low = difference - ") in out
    assert "\nA - nobody            0.1 " in out and "\nC - everybody         0.5 " in out and "\neverybody - nobody      1 " in out


def test_few_outcomes_print_few_and_a_note_under_the_table(path, tmp_path, capsys):
    data, file = pd.read_csv(path), tmp_path / "few.csv"
    data.assign(y=data["y"].where(data["a0"] > data["a0"].quantile(0.2), 0)).to_csv(file, index=False)
    cli.main([str(file), *ARGS, "--primary", "V3", "--top", "0.9"])
    out = capsys.readouterr().out
    assert re.search(r"^A +0\.9 .* few$", out, re.MULTILINE) and "\nfew: no outcome decides the difference, or its SE is 0\n" in out
    cli.main([str(file), *ARGS, "--primary", "V3", "--top", "0.9", "--details"])
    lines = capsys.readouterr().out.split("\n\nAnswer")[0].splitlines()
    # after the share, the difference and its SE: no interval, the verdict, the seed rule and no detectable difference
    assert next(line for line in lines if line.startswith("A - everybody")).split()[6:] == ["few", "holds"]
    assert lines[-1] == "few: no outcome decides these differences, or their SE is 0: A - everybody at 0.9"
    assert not any("few" in line for line in lines[:lines.index("model        0.9")])  # the whole file decides V3's table
    cli.main([str(path), *ARGS, "--primary", "V3", "--top", "0.5"])
    assert "few" not in capsys.readouterr().out


@pytest.mark.parametrize("args, message", [
    (["--model", "A=a0", "--model", "B=zz", "--group", "customer"],
     "has no column 'zz', 'customer'; it has w, y, mu0, mu1, a0, b0, c0, a1, b1, c1, a2, b2, c2, constant\n"),
    (["--model", "A=a0", "--model", "A=b0"], "a model name is given twice"),
    (["--model", "A=a0,", "--model", "B=b0"], "expected NAME=COLUMN"),
    (["--model", "A=a0", "--model", "B=b0", "--mu0", "mu0"], "give both mu0 and mu1, or neither"),
    (["--model", "A=a0", "--model", "B=b0", "--group", "w"], "the rows in 2 resampling groups, too few to test"),
    (["--model", "A=a0", "--model", "B=b0", "--top", "0"], "a top share must be above 0 and at most 1; got 0.0"),
    (["--model", "A=a0", "--model", "B=b0", "--top", "30"], "a top share must be above 0 and at most 1; got 30.0; for 30% give 0.3\n"),
    (["--model", "A=a0", "--model", "B=b0", "--strata", "y"], "strata column 'y' is the outcome; name a column that was set before anybody was treated"),
    (["--model", "A=a0", "--model", "B=b0", "--strata", "a1", "--strata", "b1"],
     "--strata is given twice, with 'a1' and 'b1', and takes one column: join them into one column of the file, such as week and country, and name that\n"),
    (["--model", "A=a0", "--model", "B=b0", "--group", "a1", "--group", "b1"],
     "--group is given twice, with 'a1' and 'b1', and takes one column: name the one with the larger groups, such as the household and not the customer\n"),
    (["--model", "A=a0", "--model", "B=b0", "--treatment", "a1"],
     "--treatment is given twice, with 'w' and 'a1', and takes one column: run the command once for each treatment\n"),
    (["--model", "A=a0", "--model", "B=b0", "--outcome", "a1"],
     "--outcome is given twice, with 'y' and 'a1', and takes one column: run the command once for each outcome\n"),
    (["--model", "A=a0", "--model", "B=b0", "--top", "0.1", "--cost", "0", "--cost", "0.1"],
     "--cost is given twice, with 0.0 and 0.1, and takes one number: run the command once for each cost\n"),
    (["--model", "A=a0", "--model", "B=b0", "--mu0", "mu0", "--mu0", "a1"],
     "--mu0 is given twice, with 'mu0' and 'a1', and takes one column: name one prediction of the outcome without treatment\n"),
    (["--model", "A=a0", "--model", "B=b0", "--mu1", "mu1", "--mu1", "a1"],
     "--mu1 is given twice, with 'mu1' and 'a1', and takes one column: name one prediction of the outcome with treatment\n"),
    (["--model", "A=a0", "--model", "B=b0", "--propensity", "a1", "--propensity", "b1"],
     "--propensity is given twice, with 'a1' and 'b1', and takes one column: join them into one that holds each row's own probability\n"),
    (["--model", "A=a0", "--model", "B=b0", "--primary", "V3", "--primary", "V6"],
     "--primary is given twice, with 'V3' and 'V6', and takes one version: name the one chosen before the results are seen\n"),
    (["--model", "A=a0", "--model", "B=b0", "--replicates", "19"],
     "--replicates takes 20 or more, as the intervals of fewer are too narrow; got 19\n"),
    (["--model", "A=a0", "--model", "B=b0", "--cost", "0.5"], "cost 0.5 needs at least one top share to apply to"),
])
def test_errors(path, capsys, args, message):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(path), "--treatment", "w", "--outcome", "y", *args])
    assert stop.value.code == 2 and message in capsys.readouterr().err


def test_a_file_separated_by_semicolons(path, tmp_path, capsys):
    file = tmp_path / "semicolons.csv"
    pd.read_csv(path).to_csv(file, sep=";", index=False)
    with pytest.raises(SystemExit) as stop:
        cli.main([str(file), *ARGS])
    assert stop.value.code == 2 and capsys.readouterr().err.splitlines()[-1] == (
        f"uplift-compare: error: {file} has no column 'w', 'y', 'a0', 'a1', 'a2', 'b0', 'b1', 'b2', 'c0', 'c1', 'c2', 'mu0', 'mu1'; its header row looks separated by semicolons, and the command "
        "reads columns separated by commas")


def stops(path, capsys, *args):
    """The message with which the command stops."""
    with pytest.raises(SystemExit) as stop:
        cli.main([str(path), *ARGS, *args])
    assert stop.value.code == 2
    return capsys.readouterr().err.splitlines()[-1]


def test_a_missing_column_of_a_file_separated_by_commas_gives_no_hint_on_semicolons(path, capsys):
    error = stops(path, capsys, "--group", "zz")
    assert "has no column 'zz'; it has w, y, " in error and "semicolons" not in error


def test_a_mark_for_a_missing_value_is_not_called_empty(path, tmp_path, capsys):
    data = pd.read_csv(path).astype({"y": object})
    data.loc[3, "y"] = "#N/A"
    data.to_csv(file := tmp_path / "marks.csv", index=False)
    assert stops(file, capsys).endswith("outcome column 'y' has 1 cell that is empty or marked as missing, such as #N/A, the first in row 5; every row needs a number")


@pytest.mark.parametrize("blank", [False, True])
def test_a_bad_value_is_named_by_its_row_of_the_file(path, tmp_path, capsys, blank):
    """The header is row 1. A blank line and a cell with a line break are a row each, as in a spreadsheet."""
    lines = path.read_text().splitlines()
    lines = [lines[0] + ",note"] + [f'{line},"two\nlines"' if blank and k == 3 else f"{line},x" for k, line in enumerate(lines[1:])]
    if blank:
        lines.insert(5, "")
    cells = lines[9].split(",")
    lines[9] = ",".join([cells[0], "$0.00", *cells[2:]])
    file = tmp_path / "bad.csv"
    file.write_text("\n".join(lines) + "\n")
    assert stops(file, capsys).endswith("outcome column 'y' has 1 value that is not a number, the first '$0.00' in row 10; every row needs a number")


@pytest.mark.parametrize("change", ["first", "all", "numbered"])
def test_a_first_row_with_a_cell_too_many_is_refused(path, tmp_path, capsys, change):
    """A comma at the end of the first row or of all, or names of the rows without one of their own. pandas takes the first column for the index,
    which looks like its own where the rows are numbered (D061)."""
    header, *rows = path.read_text().splitlines()
    rows = [f"{k},{row}" if change == "numbered" else f"{row}," if change == "all" or k == 1 else row for k, row in enumerate(rows, 1)]
    (file := tmp_path / "wide.csv").write_text("\n".join([header, *rows]) + "\n")
    assert stops(file, capsys) == (
        f"uplift-compare: error: {file}: the first row of data has 15 cells and the header row 14, so the columns would be read out of place. Delete the "
        "extra commas at the ends of the rows or, if the first column holds row names, as from R's write.table, give it a name in the header row")


def test_files_whose_first_row_has_no_cell_too_many_are_read(path, tmp_path, capsys):
    """In turn: a comma at the end of the header row and of every row, names of the rows under an empty name as R's col.names=NA writes them, a byte
    order mark, blank lines above the first row, and a later row without its last cell, in a column that is not used (D061)."""
    header, *rows = path.read_text().splitlines()
    files = [[f"{line}," for line in (header, *rows)], [f'"",{header}', *(f"{k},{row}" for k, row in enumerate(rows, 1))], ["\ufeff" + header, *rows],
             [header, "", "", *rows], [header, *rows[:8], rows[8].rpartition(",")[0], *rows[9:]]]
    values = result(path, capsys)[0]["values"]
    for k, lines in enumerate(files):
        (file := tmp_path / f"{k}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert result(file, capsys)[0]["values"] == values, k


def test_a_long_cell_is_read(path, tmp_path, capsys):
    """Longer than the csv module takes by default, in the first row, and with a line break in a later one, where the rows of the file are counted."""
    data, values = pd.read_csv(path), result(path, capsys)[0]["values"]
    for row, cell in ((0, "x" * 200_000), (5, "x\n" * 100_000)):
        csv.field_size_limit(131_072)
        data.assign(note=np.where(data.index == row, cell, "")).to_csv(file := tmp_path / "long.csv", index=False)
        assert result(file, capsys)[0]["values"] == values, row


def test_a_later_row_with_a_cell_too_many_is_named(path, tmp_path, capsys):
    lines = path.read_text().splitlines()
    lines[8] += ","
    (file := tmp_path / "later.csv").write_text("\n".join(lines) + "\n")
    assert stops(file, capsys) == (f"uplift-compare: error: {file} cannot be read as a table: Expected 14 fields in line 9, saw 15. Every row needs as many "
                                   "cells as the header row, and every opening quote a closing one")


def test_a_compressed_file_is_refused(path, tmp_path, capsys):
    pd.read_csv(path).to_csv(file := tmp_path / "example.csv.gz", index=False)
    assert stops(file, capsys) == f"uplift-compare: error: {file} is compressed; unpack it and give the CSV file"


def test_a_column_that_stands_twice_is_refused_if_it_is_used(path, tmp_path, capsys):
    """pandas calls the second y.1 and the first would be taken without a word (D061)."""
    data, file = pd.read_csv(path), tmp_path / "joined.csv"
    pd.concat([data, 1 - data[["y", "a0"]]], axis=1).to_csv(file, index=False)
    assert stops(file, capsys) == (f"uplift-compare: error: {file} has more than one column 'y', 'a0', as a table joined from two can have; delete or rename "
                                   "those that you do not mean")
    pd.concat([data, data[["constant"]]], axis=1).to_csv(file, index=False)
    assert result(file, capsys)[0]["values"] == result(path, capsys)[0]["values"]


def test_a_table_of_one_difference_holds_for_itself(path, capsys):
    cli.main([str(path), "--treatment", "w", "--outcome", "y", "--model", "A=a0", "--model", "B=b0", "--primary", "V3", "--replicates", "20"])
    assert "\nModels by V3: with its 95% interval\npair   difference " in capsys.readouterr().out


def test_propensity(path, tmp_path, capsys):
    data = pd.read_csv(path)
    p = np.where(data["a0"] > data["a0"].median(), 0.7, 0.3)
    file = tmp_path / "propensity.csv"
    data.assign(p=p, w=(np.random.default_rng(1).random(len(data)) < p).astype(int)).to_csv(file, index=False)
    with pytest.raises(SystemExit) as stop:
        cli.main([str(file), *ARGS])
    assert stop.value.code == 2 and "the treated share differs between deciles of model A's score" in capsys.readouterr().err
    cli.main([str(file), *ARGS, "--propensity", "p", "--json"])
    printed = json.loads(capsys.readouterr().out)
    models = {m: [f"{m.lower()}{s}" for s in range(3)] for m in "ABC"}
    assert printed == compare(pd.read_csv(file), "w", "y", models, "mu0", "mu1", sizes=[100_000], replicates=20, seed=3,
                              propensity="p")
    cli.main([str(file), *ARGS, "--propensity", "p"])
    assert capsys.readouterr().out.splitlines()[0].endswith("; rows weighted by their probability of treatment")


def test_real_valued_outcome(path, tmp_path, capsys):
    data = pd.read_csv(path)
    file = tmp_path / "margin.csv"
    data.assign(y=data["y"] * (np.random.default_rng(2).lognormal(0.5, 1.0, len(data)) - data["w"])).to_csv(file, index=False)
    cli.main([str(file), *ARGS, "--json"])
    printed = json.loads(capsys.readouterr().out)
    models = {m: [f"{m.lower()}{s}" for s in range(3)] for m in "ABC"}
    assert printed == compare(pd.read_csv(file), "w", "y", models, "mu0", "mu1", sizes=[100_000], replicates=20, seed=3)
    cli.main([str(file), *ARGS])
    out = capsys.readouterr().out
    row = printed["first value other than 0 and 1"]["row"]
    value = float(pd.read_csv(file)["y"].iloc[row])
    assert value not in (0, 1) and set(pd.read_csv(file)["y"].iloc[:row]) <= {0, 1}
    first = f"(the first is {value!r} in row {row + 2})"
    assert out.splitlines()[1].startswith(f"Outcome with values other than 0 and 1 {first}, so left out: V2*; V5")
    cli.main([str(file), *ARGS, "--details"])
    assert capsys.readouterr().out.splitlines()[1].startswith(
        f"Outcome with values other than 0 and 1 {first}, so left out: V2* (its perfect ranking needs an outcome of 0 "
        "or 1); V5 (it divides by q(1), which such an outcome can put near or below 0)")
    assert re.search(r"^pair +V4 +V6 +V9 +V10 +V11$", out, re.MULTILINE)
    with pytest.raises(SystemExit) as stop:
        cli.main([str(file), *ARGS, "--primary", "V5"])
    assert stop.value.code == 2 and (f"version V5 is not defined for outcome column 'y', which has values other than 0 and 1 "
                                     f"{first}: it divides by q(1)") in capsys.readouterr().err


def test_a_stray_value_shows_with_a_named_version(path, tmp_path, capsys):
    data = pd.read_csv(path)
    file = tmp_path / "stray.csv"
    data.assign(y=data["y"].where(data.index != 17, 2)).to_csv(file, index=False)
    cli.main([str(file), *ARGS, "--primary", "V6"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "Outcome with values other than 0 and 1 (the first is 2 in row 19), so left out: V2*; V5"
    assert lines[3].startswith("Models by V6: ")
    cli.main([str(file), *ARGS, "--primary", "V6", "--json"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["first value other than 0 and 1"] == {"row": 17, "value": 2.0}
    assert list(printed["left out"]) == ["V2*", "V5"] and list(printed["values"]) == ["V6"]


def test_a_run_prints_the_time_left_to_stderr_after_its_first_replicates(path):
    args = [str(path), *ARGS[:-4], "--replicates", "200", "--seed", "3"]
    run = subprocess.run([sys.executable, "-m", "uplift_compare.cli", *args], capture_output=True, text=True, check=True)
    # The only line, also with the libraries extra, whose causalml would add warnings of its own.
    assert re.fullmatch(r"200 half-samples: about \d+ (s|min) left, from the time of the first 2; then new draws of the treatments, which can "
                        r"take as long or longer\n", run.stderr), run.stderr
    models = {m: [f"{m.lower()}{s}" for s in range(3)] for m in "ABC"}
    out = compare(pd.read_csv(path), "w", "y", models, "mu0", "mu1", sizes=[100_000], replicates=200, seed=3)
    assert run.stdout == cli.table(out) + "\n"


def test_missing_file(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path / "none.csv"), "--treatment", "w", "--outcome", "y", "--model", "A=a0", "--model", "B=b0"])
    assert "none.csv is not a file" in capsys.readouterr().err


@pytest.mark.parametrize("content, cause", [
    (b"", "is empty: it has no header row"),
    ("w,y,a0,b0\n1,0,0.5,0.2\n0,1,0.1,0.3\n".encode("utf-16"), "is not UTF-8 text; save it as UTF-8"),
    ("w,y,a0,b0,é\n1,0,0.5,0.2,1\n".encode("latin-1"), "is not UTF-8 text; save it as UTF-8"),
    ("w,y,a0,b0\n1,0,0.5,0.2\n0,1,0.1,é\n".encode("latin-1"), "is not UTF-8 text; save it as UTF-8"),
    (b"w,y,a0,b0\n", "has a header row and no rows below it"),
])
def test_a_bad_file_names_the_file_and_the_cause(tmp_path, capsys, content, cause):
    file = tmp_path / "bad.csv"
    file.write_bytes(content)
    with pytest.raises(SystemExit) as stop:
        cli.main([str(file), "--treatment", "w", "--outcome", "y", "--model", "A=a0", "--model", "B=b0"])
    assert stop.value.code == 2 and capsys.readouterr().err.splitlines()[-1] == f"uplift-compare: error: {file} {cause}"


def test_example_columns(path):
    data = pd.read_csv(path)
    assert list(data.columns[:4]) == ["w", "y", "mu0", "mu1"] and len(data) == 2000
    assert set(data["w"]) == {0, 1} and set(data["y"]) == {0, 1}


def test_processes(path, capsys, monkeypatch):
    if "forkserver" in multiprocessing.get_all_start_methods():
        outputs = []
        for p in ("1", "2"):
            cli.main([str(path), *ARGS, "--processes", p, "--json"])
            outputs.append(capsys.readouterr().out)
        assert outputs[0] == outputs[1]
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    with pytest.raises(SystemExit):
        cli.main([str(path), *ARGS, "--processes", "2"])
    assert "processes=2 needs the forkserver start method, which this platform lacks; use 1" in capsys.readouterr().err
