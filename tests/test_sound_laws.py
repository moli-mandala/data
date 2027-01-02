"""The files of sound_laws/: a law can be told from every other one, and a reason belongs to a word.

Whether the laws themselves can be read is checked where they are run, in the site's build.
"""
import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "sound_laws"
NUMBERS = r"\d+(\.\d+)*[a-z]?(–\d+[a-z]?)?"
KINDS = {"loan", "analogy", "affix", "dialect", "sporadic", "older", "expressive", "etymology", "spelling", "data"}


def read(path):
    """The groups of each language, and the header fields of the laws and of the recurring exceptions."""
    groups, laws, irregular = {}, [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("%lang"):
            for one in line[5:].split("|"):
                language, _, names = one.partition("=")
                groups[language.strip()] = names.split()
        elif line.startswith("%irregular"):
            irregular = []
        elif line.startswith("## "):
            fields = [field.strip() for field in line[3:].split("|")]
            (laws if irregular is None else irregular).append(fields + [""] * (6 - len(fields)))
    return groups, laws, irregular or []


@pytest.mark.parametrize("path", sorted(FOLDER.glob("*.laws")), ids=lambda path: path.stem)
def test_laws_can_be_told_apart_and_belong_to_known_languages(path):
    groups, laws, irregular = read(path)
    ids = [law[0] for law in laws + irregular]
    assert laws and len(ids) == len(set(ids))
    known = set(groups).union(*groups.values())
    in_the_data = set()
    for table in ("languages", "dialects"):
        with (ROOT / f"cldf/{table}.csv").open(encoding="utf-8", newline="") as stream:
            in_the_data.update(row["ID"] for row in csv.DictReader(stream))
    assert set(groups) <= in_the_data
    for id_, name, languages, *_ in laws + irregular:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", id_) and name, id_
        assert {word.lstrip("-") for word in languages.split()} <= known, id_
    for id_, _, _, kind, _, place in irregular:
        assert kind in KINDS, id_
        assert re.fullmatch(r"(before|after|instead of) \S+(, \S+)*", place), id_
        named = set(re.sub(r"^(before|after|instead of) ", "", place).split(", "))
        assert named <= {law[0] for law in laws}, id_


@pytest.mark.parametrize("path", sorted(FOLDER.glob("*.laws")), ids=lambda path: path.stem)
def test_every_reference_names_a_book_and_every_page_is_one_that_is_cited(path):
    _, laws, irregular = read(path)
    cited = {}
    for id_, _, _, _, reference, _ in laws + irregular:
        for part in filter(None, reference.split("; ")):
            place = re.fullmatch(rf"(.+?) (§|p\.) ({NUMBERS}(, {NUMBERS})*)", part)
            assert place, (id_, part)
            page = "" if place[2] == "§" else "p"
            cited.setdefault(place[1], set()).update(page + number.split("–")[0] for number in place[3].split(", "))
    books = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("%book "):
            name, title, scan, pages = re.fullmatch(r"%book (.+?) = ([^|]+?)(?: \| (\S+)(?: \| (.+))?)?", line).groups()
            books[name] = pages = dict(page.split("=") for page in (pages or "").split())
            # an address without a place for the page, such as a DOI, leads to the whole work
            assert title and (not pages or "{}" in scan) and pages.keys() <= cited[name] | {"1"}, name
    assert books.keys() == cited.keys()


def rows_about_words(name, columns):
    """A file in which every row is about one word of the tables, by its ID, which stands in the first column."""
    with (FOLDER / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert reader.fieldnames == columns
    assert len(rows) == len({row[columns[0]] for row in rows})
    models = set(re.findall(r"^@misc\{(claude-[a-z0-9-]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    for row in rows:
        # a person by name, a model of Claude by its key in the bibliography, which has the version
        assert row["By"] and (row["By"] in models or "claude" not in row["By"].lower()), row
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", row["Date"]), row
    if rows:
        with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as stream:
            missing = {row[columns[0]] for row in rows}.difference(row["ID"] for row in csv.DictReader(stream))
        assert not missing
    return rows


def test_every_reason_names_a_word_and_a_kind():
    ids = {law[0] for path in FOLDER.glob("*.laws") for part in read(path)[1:] for law in part}
    for row in rows_about_words("exceptions.csv", ["Form_ID", "Law", "Kind", "Note", "By", "Date"]):
        assert row["Kind"] in KINDS, row
        assert set(filter(None, row["Law"].split(";"))) <= ids, row


def test_every_old_form_names_a_word_and_says_what_it_is():
    for row in rows_about_words("old-forms.csv", ["Form_ID", "Old_Form", "Name", "By", "Date"]):
        assert row["Name"] and re.fullmatch(r"\*?[^\s*]+", row["Old_Form"]), row


def test_every_row_about_an_entry_gives_another_old_form_or_a_reason():
    for row in rows_about_words("entries.csv", ["Entry", "Old_Form", "Stage", "Change", "Attested", "Kind", "Note", "By", "Date"]):
        assert row["Old_Form"] or row["Kind"], row
        assert re.fullmatch(r"[^\s*-]*", row["Old_Form"]), row
        # a form has its stage, and says how it differs from the headword
        assert (row["Stage"] in {"OIA", "MIA"} and row["Change"]) if row["Old_Form"] else not row["Stage"] + row["Change"] + row["Attested"], row
        # Old Indo-Aryan has no short e and o, and no two vowels side by side
        assert row["Stage"] != "OIA" or not re.search("[eoïü]", row["Old_Form"]), row
        assert (row["Kind"] in KINDS and row["Note"]) if row["Kind"] else not row["Note"], row
