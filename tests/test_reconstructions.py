"""Jambu's own reconstructions (data/reconstructions, reconstructions.py)."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import reconstructions as R  # noqa: E402
from etymology_assignments import ACCEPTED, read_assignments  # noqa: E402

MUNDA = R.FAMILIES[0]


def test_the_lists_are_sound_and_the_sources_follow_them():
    assert R.check() == []


def test_a_link_is_the_only_origin_of_its_word_and_names_a_source():
    rows = read_assignments()
    origins = Counter(row["Form_ID"] for row in rows if row["Rank"] == "1" and row["Status"] in ACCEPTED)
    own = [row for row in rows if row["Notes"].startswith(MUNDA.mark)]
    assert len(own) > 600
    assert {origins[row["Form_ID"]] for row in own} == {1}
    keys = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    assert {row["Source"] for row in own} == {MUNDA.source} <= keys


@pytest.fixture
def decided(monkeypatch):
    """The real list, with a decision on one proposal of each kind."""
    rows = [dict(row, Decision="") for row in R.proposals(MUNDA)]
    chosen = {}
    for row in rows:
        if row["Form"] and not row["Level"] and row["Kind"] not in chosen:
            chosen[row["Kind"]] = row
            row["Decision"] = "accepted"
    monkeypatch.setattr(R, "proposals", lambda family: rows)
    return rows, chosen


def test_nothing_reaches_the_sources_without_a_yes(monkeypatch):
    rows = [dict(row, Decision="rejected" if row["Form"] else "") for row in R.proposals(MUNDA)]
    monkeypatch.setattr(R, "proposals", lambda family: rows)
    assert set(R.source_files(MUNDA, R.language_names()).values()) == {None}
    assert R.respelling_rows(MUNDA) == []
    new = {row["ID"] for row in rows if row["Kind"] == "new"}
    assert not new & {link["Etymon_ID"] for link in R.link_rows(MUNDA, R.language_names())}


def test_an_accepted_form_is_marked_as_jambus_own(decided):
    rows, chosen = decided
    assert set(chosen) == {"published", "none", "new"}
    names = R.language_names()
    forms = list(csv.reader(R.source_files(MUNDA, names)[R.FORMS / f"{MUNDA.stem}.csv"].splitlines()))
    assert {tuple(row[i] for i in (0, 1, 2, 7, 14)) for row in forms} == {
        ("PMu", row["ID"], row["Form"], "jambu2026munda", "jambu-reconstruction") for row in chosen.values()}
    assert all(len(row) == 15 and row[6] for row in forms)
    # only the new set needs an entry, only the cited word gives up the headword
    assert [row[:3] for row in R.entry_rows(MUNDA)] == [[chosen["new"]["ID"], "PMu", chosen["new"]["Form"]]]
    assert [row["Original"] for row in R.respelling_rows(MUNDA)] == [chosen["none"]["Form"]]
    linked = {link["Etymon_ID"] for link in R.link_rows(MUNDA, names)}
    assert {i for i in linked if i.startswith("pmu-")} == {chosen["new"]["ID"]}


def test_a_level_without_a_language_cannot_be_accepted(monkeypatch):
    rows = [dict(row, Decision="accepted" if row["Level"] else "") for row in R.proposals(MUNDA)]
    monkeypatch.setattr(R, "proposals", lambda family: rows)
    problems = R.check(files=False)
    assert len(problems) == sum(1 for row in rows if row["Level"]) > 0
    assert all("no language of its own" in problem for problem in problems)


def build_row(ident, form, tags="", source="", language="PMu"):
    return {"ID": ident, "Language_ID": language, "Form": form, "Tags": tags, "Source": source}


@pytest.mark.parametrize("head, head_tags, expected, dropped", [
    ("*siiˀ", "", "*siiˀ", set()),                            # a published form stays
    ("kaʔ", "not-reconstructed", "*aˀk", {"head"}),           # a cited word gives way
    ("", "", "*aˀk", set()),                                  # so does a blank
])
def test_which_form_heads_the_entry(head, head_tags, expected, dropped):
    entry = {"ID": "e", "Language_ID": "PMu", "Name": head, "Source": "pinnow1959versuch[set V6]"}
    rows = [build_row("head", head, head_tags)] if head else []
    rows += [build_row("own", "*aˀk", R.OWN_TAG, "jambu2026munda"), build_row("word", "ak'", language="sa")]
    assert R.select_own_headwords([entry], {"e": rows}) == dropped
    assert entry["Name"] == expected
    assert ("jambu2026munda" in entry["Source"]) == (expected == "*aˀk")


def test_an_entry_without_an_own_form_is_left_alone():
    entry = {"ID": "e", "Language_ID": "PMu", "Name": "kaʔ", "Source": "x"}
    assert R.select_own_headwords([entry], {"e": [build_row("head", "kaʔ", "not-reconstructed")]}) == set()
    assert entry["Name"] == "kaʔ"
