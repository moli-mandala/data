"""S. R. Tickell's Ho vocabulary of 1840: its words, the relations between them, and their origins.

The tests that every Munda book of this kind has to pass (rebuild, registration, text) are in test_munda_batch_2026.py.
"""
import csv
import json
import re
from collections import Counter
from functools import cache
from pathlib import Path

from assign_form_ids import fingerprint, mint_id

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/tickell_ho_1840"
STEM = "20270101-tickell-ho"
BOOK = "tickell1840ho:"
CLAUDE = ";claude-opus-5-6"
ETYMON, FORM, GLOSS, NOTES, SOURCE, VARIANT, LOAN, PARTS, TAGS = 1, 2, 3, 6, 7, 11, 12, 13, 14


@cache
def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@cache
def plain(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@cache
def words():
    return {row[10].removeprefix(BOOK): row for row in plain(f"data/other/forms/{STEM}.csv")}


def parts(key):
    return [words()[part.removeprefix(BOOK)][FORM] for part in words()[key][PARTS].split("|") if part]


@cache
def links():
    """The links of the sidecar by the key of their word."""
    key_of = {mint_id(fingerprint({}, BOOK + key), f"{STEM}-{i}", set()): key for i, key in enumerate(words())}
    rows = table(f"data/other/forms/etymologies/{STEM}.csv")
    assert len({row["Form_ID"] for row in rows}) == len(rows)
    return {key_of[row["Form_ID"]]: row for row in rows}


def test_every_entry_is_accounted_for():
    with (PACKAGE / "tickell-audit.jsonl").open(encoding="utf-8") as stream:
        audit = [json.loads(line) for line in stream]
    assert Counter(item["status"] for item in audit) == {
        "installed": 1039, "repeat": 63, "proper name": 33, "cross-reference": 5}
    assert {key.removeprefix(BOOK) for item in audit for key in item["keys"]} == set(words())
    # A repeat names the word that has its meaning.
    repeats = [pair for item in audit for pair in item.get("repeats", {}).items()]
    assert len(repeats) == 72 and {first.removeprefix(BOOK) for _, first in repeats} <= set(words())


def test_a_repeated_word_has_all_its_meanings_and_pages():
    assert words()["1073-14"][GLOSS] == "many; very many; very"
    assert words()["1073-14"][SOURCE] == "tickell1840ho[pp. 1073, 1079]"
    # dah 'water' and dah 'to string (a bow)' are only spelt alike.
    assert [words()[key][FORM] for key in ("1064-13", "1077-72")] == ["dah", "dah"]


def test_verbs_stand_without_the_ending_of_the_infinitive():
    assert (words()["1075-12"][FORM], words()["1075-12"][GLOSS]) == ("jōme", "to eat")
    printed = {row["Record"]: row["Words"] for row in table(PACKAGE / "records.csv")}
    assert printed["1075-12"] == "jōmeteá"
    assert not [row for row in words().values() if row[GLOSS].startswith("to ") and re.search(r"te[áa]$", row[FORM])]


def test_misprints_keep_the_printed_form():
    tired = words()["1074-23"]
    assert (tired[FORM], tired[GLOSS]) == ("lagow", "to be tired")
    assert tired[NOTES] == "Printed “tagowtea”. Later books of Ho have laga."
    assert sum(bool(row["Printed"]) for row in table(PACKAGE / "records.csv")) == 12


def test_relations_between_the_words():
    variants = {key: row[VARIANT].removeprefix(BOOK) for key, row in words().items() if row[VARIANT]}
    assert len(variants) == 30 and not set(variants.values()) & set(variants)
    made = [key for key, row in words().items() if row[PARTS]]
    assert len(made) == 205 and not set(made) & set(variants)
    # beer seem 'jungle cock' is made of beer 'forest' and seem 'cock'.
    assert parts("1070-23") == ["beer", "seem"] and words()["1070-23"][GLOSS] == "jungle cock"


def test_links_lead_to_munda_etyma_to_turner_and_to_source_words():
    assert Counter((link["Kind"], link["Status"]) for link in links().values()) == {
        ("reflex", "accepted"): 362, ("reflex", "uncertain"): 11, ("borrowed", "accepted"): 108, ("borrowed", "uncertain"): 10}
    # A word has one parent: a linked word is no variant and names no parts.
    assert not [key for key in links() if any(words()[key][i] for i in (ETYMON, VARIANT, LOAN, PARTS))]
    assert {link["Rank"] for link in links().values()} == {"1"}
    guess = "the sounds or meanings are apart, so this is a guess"
    for key, link in links().items():
        # Claude worked out the origins, so its version stands after the work that an origin rests on.
        assert link["Source"].endswith(CLAUDE) and len(link["Source"]) > len(CLAUDE)
        assert (guess in link["Notes"]) == (link["Status"] == "uncertain"), link
        if link["Kind"] == "reflex":
            assert re.match(r"The set (cites|has) [A-Z]\S* [^‘]+ ‘.+’; (the same word by sound and meaning|the sounds or)",
                            link["Notes"]), link
        elif link["Source"].startswith("CDIAL["):
            number = link["Source"].removeprefix("CDIAL[").removesuffix("]" + CLAUDE)
            assert link["Etymon_ID"] == number
            # What the note says of the book is what the row has from it.
            assert link["Notes"].startswith("The source marks the word as Oriya; " if "loanword" in words()[key][TAGS]
                                            else "The source gives no origin; "), link
        else:
            assert link["Notes"].startswith(("An Indo-Aryan word without an entry in Turner; ", "A word of foreign origin "))
    assert sum(link["Source"].startswith("CDIAL[") for link in links().values()) == 108


def test_all_words_that_tickell_marks_as_oriya_have_a_source_word():
    marked = {key for key, row in words().items() if "loanword" in row[TAGS].split()}
    assert marked == {key for key, row in words().items() if "Tickell marks the word as Oriya." in row[NOTES]}
    assert len(marked) == 11 and all(links()[key]["Kind"] == "borrowed" for key in marked)
    # ojá 'diviner' < upādhyāya; gow 'cowherd' < Oriya gauḍa
    assert links()["1063-28"]["Source"] == "CDIAL[2301];claude-opus-5-6"
    assert links()["1063-38"]["Notes"].endswith("; gau < gauḍa")


def test_source_words_are_listed_once_and_used():
    donors = plain("data/other/params/20270101-tickell-loan-donors.csv")
    assert [row[:3] for row in donors] == [["loan-munda-adheli", "H", "adʰelī"], ["loan-munda-murki", "H", "murkī"]]
    assert all(re.fullmatch(r"platts1884\[p\. \d+, s\.v\. .+\]", row[4]) for row in donors)
    before = {(row[1], row[2]) for name in ("20261231-munda", "20261231-bhaduri", "20261231-burrows", "20270101-ramamurti")
              for row in plain(f"data/other/params/{name}-loan-donors.csv")}
    assert not before & {(row[1], row[2]) for row in donors}
    assert {row[4] + CLAUDE for row in donors} <= {link["Source"] for link in links().values()}
