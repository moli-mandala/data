"""Jambu's Kholosi list: one row for each word, made from seven sources."""

import csv
import importlib.util
import io
import re
from pathlib import Path

import pytest

import compiled
import make_cldf
import source_meta

DATA = Path(__file__).resolve().parents[1]
PACKAGE = DATA / "data/other/forms/raw_data/kholosi_2026"
STEM = "20220913-kholosi"
FORMS = DATA / f"data/other/forms/{STEM}.csv"

SPEC = importlib.util.spec_from_file_location("kholosi_2026_import", PACKAGE / "import_source.py")
kholosi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(kholosi)


@pytest.fixture(scope="module")
def tables():
    return {name: kholosi.read(PACKAGE / f"{name}.csv") for name in ("words", "sentences", "records")}


@pytest.fixture(scope="module")
def words(tables):
    return {word["Key"]: word for word in tables["words"]}


def word(tables, form, gloss):
    (found,) = [w for w in tables["words"] if (w["Form"], w["Gloss"]) == (form, gloss) and w["Language_ID"] == "Khol"]
    return found


def test_the_installed_files_are_those_of_the_reviewed_tables(tables):
    assert kholosi.problems(**tables) == []
    for path, content in kholosi.outputs().items():
        assert path.read_text(encoding="utf-8") == content, path


def test_a_mistake_in_the_tables_stops_the_import(tables):
    first, *rest = tables["records"]
    assert kholosi.problems(tables["words"], tables["sentences"], rest)
    assert kholosi.problems(tables["words"], tables["sentences"], [dict(first, Key="nothing"), *rest])
    head, *others = tables["words"]
    for change in ({"Gloss": ""}, {"Tags": "nuon"}, {"Source": "somebody1900[p. 3]"}, {"Variant_Of": "nothing"},
                   {"Parameter_ID": "1", "Derived_From": others[0]["Key"], "Origin_By": "Jambu"}):
        assert kholosi.problems([dict(head, **change), *others], tables["sentences"], tables["records"]), change


def test_every_old_address_still_leads_to_a_word(words):
    old = {row[10] for row in kholosi.replaced_rows()}
    redirects = {row["Retired_Source_Key"]: row["Target_Source_Key"] for row in kholosi.read(kholosi.ALIASES)}
    assert len(old) == 1135
    lost = old - words.keys() - redirects.keys()
    # a text of 17 lines that the source leaves without a translation
    assert [key for key in lost if "whole-text" not in key] == [] and len(lost) == 1
    assert not redirects.keys() & words.keys()
    assert set(redirects.values()) <= words.keys()


def test_one_row_for_each_word(tables):
    seen = {}
    for row in tables["words"]:
        key = (row["Language_ID"], row["Form"], row["Gloss"], row["Variant_Of"])
        assert key not in seen, key
        seen[key] = row
    main = [w for w in tables["words"] if w["Language_ID"] == "Khol" and not w["Variant_Of"]]
    text = (PACKAGE / "README.md").read_text(encoding="utf-8")
    assert f"Of the {len(main)} words" in text
    linked = [w for w in main if w["Parameter_ID"]]
    by_book = sum(w["Origin_By"] == "kholosi" for w in linked)
    assert f"{by_book} are linked to Turner's entry" in text and f"and {len(linked) - by_book} as Claude" in text
    assert f"{sum(bool(w['Borrowed_From'] or w['Linked_To']) for w in main)} are loans" in text
    assert f"{sum(not w['Origin_By'] for w in main)} are open" in text
    doubtful = sum(bool(w["Origin_By"]) and "uncertain" in w["Tags"].split() for w in main)
    assert f"{doubtful} origins are marked `uncertain`" in text


def test_the_build_reads_every_word(tables):
    errors = io.StringIO()
    parsed, stats = make_cldf.parse_file(str(FORMS), errors, name=STEM)
    assert not errors.getvalue() and stats["converted"] == len(parsed) == len(tables["words"])
    for form, row in zip(parsed, tables["words"]):
        assert "�" not in form.form, row["Form"]
        assert (form.entry_key, form.old_form, form.ipa, form.source) == (
            row["Key"], row["Form"], row["Phonemic"], row["Source"])
    # Jambu's spelling has no č š ž ǰ w ġ
    assert not {letter for form in parsed for letter in form.form} & set("čšžǰwġđʻ") - {"đ"}


@pytest.mark.parametrize("form, gloss, expected", [
    ("vāt", "mouth, lip", {"Parameter_ID": "12196"}),
    ("vāt", "path, road", {"Parameter_ID": "11366"}),
    ("dem", "tongue", {"Parameter_ID": "5228"}),
    ("sānda", "with", {"Parameter_ID": "13127", "Key": "legacy:20220913-kholosi:row:148"}),
    ("kelak", "son", {"Parameter_ID": "", "Origin_By": ""}),
    # Sindhi ʄ is d in Kholosi, so a word with j for an old j is a loan.
    ("dānen", "to know", {"Parameter_ID": "5193", "Borrowed_From": ""}),
    ("jolo", "spider", {"Parameter_ID": "", "Borrowed_From": "kholosi:donor:pers:julah"}),
    ("jiro", "food", {"Parameter_ID": "", "Borrowed_From": "kholosi:donor:pers:jira"}),
    # An old gh is x at the beginning of a word, as in xāz 'grass'.
    ("xāz", "grass", {"Parameter_ID": "4471"}),
    ("xān", "smell", {"Parameter_ID": "4531"}),
    # 'the great time', as the dictionary's comparison with Sindhi vaḍo velo suggests
    ("vazil", "morning", {"Derived_From": "legacy:20220913-kholosi:row:183|id:12115"}),
    ("rimiz", "termite", {"Borrowed_From": "kholosi:donor:pers:rasmez"}),
    ("vanen", "to go", {"Parameter_ID": "12225-2"}),
])
def test_some_words(tables, form, gloss, expected):
    row = word(tables, form, gloss)
    assert {column: row[column] for column in expected} == expected


def test_a_loan_names_its_source_word(tables, words):
    loans = [w for w in tables["words"] if w["Borrowed_From"]]
    assert loans
    for row in loans:
        assert "loanword" in row["Tags"].split(), row["Form"]
        assert words[row["Borrowed_From"]]["Language_ID"] in ("Pers", "Lar", "Ar", "Eng", "Bal", "Tr"), row["Form"]
    # a donor that no Kholosi word was borrowed from or made with has no place in the list
    used = {key for w in tables["words"] for column in kholosi.PARENTS for key in kholosi.split(w[column])}
    assert [w["Form"] for w in tables["words"] if w["Language_ID"] != "Khol" and w["Key"] not in used] == []


def test_the_sidecar_has_every_link_to_a_word_of_another_source(tables):
    with kholosi.LINKS.open(encoding="utf-8", newline="") as stream:
        rows = compiled.without_persian_arabic_loans(csv.DictReader(stream))
    wanted = sorted(link for w in tables["words"] for link in kholosi.split(w["Linked_To"]))
    assert sorted(f"{row['Etymon_ID']}:{row['Kind']}:{row['Status']}" for row in rows) == wanted
    assert len({row["Form_ID"] for row in rows}) == len(rows)


def test_a_link_leads_to_a_word_that_has_an_origin(tables):
    """The build stops at a link to a word without an origin, so --link must not write one."""
    (linked, *_) = [w for w in tables["words"] if w["Linked_To"]]
    etymon = linked["Linked_To"].split(":")[0]
    registry = [{"Source_Key": linked["Key"], "Form_ID": "f_child", "Status": "active"}]
    (row,) = kholosi.link_rows([linked], registry, [{"ID": etymon, "Status": "entry"}])
    assert row[:5] == ["f_child", *linked["Linked_To"].split(":")[:2], "1", linked["Linked_To"].split(":")[2]]
    for compiled_rows in ([{"ID": etymon, "Status": "unlinked"}], []):
        with pytest.raises(ValueError, match="no origin"):
            kholosi.link_rows([linked], registry, compiled_rows)


def test_joined_citations():
    assert kholosi.joined_citation(["kholosi[p. 1, sentences.csv row 10]", "kholosi[sentences.csv row 4]"]) == (
        "kholosi[p. 1, sentences.csv rows 4, 10]")
    assert kholosi.joined_citation(["nourzaei2022kholosi[B12]", "nourzaei2022kholosi[A3]"]) == (
        "nourzaei2022kholosi[A3, B12]")


def test_settings_and_references():
    meta = source_meta.load()
    bibliography = (DATA / "cldf/sources.bib").read_text(encoding="utf-8")
    for key in kholosi.SOURCES:
        assert meta.source_owner[key] == STEM
        assert meta.flag(key, "identity", "dedupe_by_entry_key") is True
        assert meta.flag(key, "forms", "split_alternates") is False
        assert re.search(r"@\w+\{%s," % re.escape(key), bibliography), key
    assert source_meta.importer_commands(meta, STEM) == [
        ["data/other/forms/raw_data/kholosi_2026/import_source.py", "--install"]]
    assert meta.file_defaults(FORMS)["transcription"] == [
        dict(profile="kholosi-source", input="form", preserve_hyphens=True)]


def test_the_tables_hold_the_list(tables):
    words = tables["words"]
    # These source words, and the words borrowed from them, were added after the list had come into the tables.
    later = {"kholosi:donor:pers:jira", "kholosi:donor:pers:julah", "kholosi:donor:pers:rasmez",
             "kholosi:donor:pers:xarak", "kholosi:donor:lar:capalox"}
    if compiled.awaits_rebuild("Kholosi", later):
        words = [w for w in words if not later & {w["Key"], w["Borrowed_From"]}]
    rows = compiled.by_entry_key(w["Key"] for w in words)
    assert {row["Language_ID"] for row in rows.values()} == {w["Language_ID"] for w in words}
    for w in words:
        assert rows[w["Key"]]["Original"] == w["Form"], w["Key"]
        assert set(w["Tags"].split()) - {"uncertain"} <= set(re.split(r"[ ;]+", rows[w["Key"]]["Tags"])), w["Key"]
