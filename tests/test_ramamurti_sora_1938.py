"""Ramamurti's Sora-English dictionary of 1938: its words, the relations between them, and their origins.

The tests that every Munda book of this kind has to pass (rebuild, registration, text, links to Rau) are in
test_munda_batch_2026.py.
"""
import csv
import re
from collections import Counter
from functools import cache
from pathlib import Path

from assign_form_ids import fingerprint, mint_id

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/ramamurti_sora_1938"
STEM = "20270101-ramamurti-sora"
BOOK = "ramamurti1938sora:"
CLAUDE = ";claude-opus-5-6"
LANGUAGE, ETYMON, FORM, GLOSS, NOTES, SOURCE, REMARK, VARIANT, LOAN, PARTS, TAGS = 0, 1, 2, 3, 6, 7, 9, 11, 12, 13, 14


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
    return [part.removeprefix(BOOK) for part in words()[key][PARTS].split("|") if part]


def main_of(key):
    return words()[key][VARIANT].removeprefix(BOOK)


@cache
def links():
    """The links of the sidecar by the key of their word."""
    key_of = {mint_id(fingerprint({}, BOOK + key), f"{STEM}-{i}", set()): key for i, key in enumerate(words())}
    rows = table(f"data/other/forms/etymologies/{STEM}.csv")
    assert len({row["Form_ID"] for row in rows}) == len(rows)
    return {key_of[row["Form_ID"]]: row for row in rows}


def test_the_words_keep_the_letters_of_the_book():
    assert Counter(row[LANGUAGE] for row in words().values()) == {"so": 12378, "gu": 162, "re": 136, "go": 133}
    # Length, stress, the glottal check and the ring of a checked sound
    assert [words()[key][FORM] for key in ("123-18", "070-21", "195-09", "115-08", "295-02")] == [
        "ɟˀeːŋ-ən", "dˀaː-n", "oˀoːn-ən", "ɟəˈloɟ̥-", "ˈtʊdʊˑd̥-ən"]
    # Barred j and j are easily taken for each other in print: 'bone' and 'mother'
    assert (words()["121-10"][FORM], words()["109-08:v2"][FORM]) == ("ˈɟaːŋ-ən", "jaːŋ-ən")
    # Labels are tags, and remarks are notes.
    assert words()["122-32"][GLOSS] == "gum" and words()["216-06"][TAGS] == "verb intr"
    assert words()["009-16"][GLOSS] == "freely" and words()["009-16"][NOTES] == "Literally ‘his mind’."
    assert words()["009-16"][REMARK] == "From Sanskrit through Oriya." and words()["009-16"][TAGS] == "loanword"


def test_a_short_form_stands_under_the_full_word():
    # kid-ən and kina:-n 'tiger' name each other in the book, and it calls the first a contraction.
    assert main_of("138-31") == "140-09" and words()["140-09"][FORM] == "ˈkinaː-n"
    assert words()["138-31"][NOTES] == "Contracted form of kinaː-n."
    assert [main_of(key) for key in ("168-06", "191-29", "175-12")] == ["177-20", "192-04", "177-07"]
    # It also calls u:l-ən a contraction of uda:-n 'mango', and gum-ən one of gənur-ən 'rain'. These are other words.
    assert not any(words()[key][VARIANT] for key in ("304-12", "302-08", "105-29", "092-16"))
    mains = {key for key, row in words().items() if not row[VARIANT]}
    assert all(main_of(key) in mains for key in words() if key not in mains)


def test_an_entry_that_only_refers_has_the_meaning_of_the_right_word():
    # "see" means one of several words that are spelt alike.
    assert words()["276-21"][GLOSS] == "of the forenoon" and parts("276-21") == ["276-20"]
    assert words()["109-08:v2"][SOURCE] == "RSED[p. 109];RSED[p. 112]"
    assert words()["200-03.3"][GLOSS] == "a hollow in a mango tree" and parts("200-03.3") == ["200-03", "304-12"]


def test_compounds_name_their_parts():
    assert [words()[part][GLOSS] for part in parts("234-05")] == ["stone"]
    bath = parts("075-07.2")
    assert words()[bath[0]][FORM] == "ˈumaː-" and words()[bath[1]][GLOSS] == "an earthen pot"
    made = [row for row in words().values() if row[PARTS]]
    assert len(made) == 4118 and not [row for row in made if row[ETYMON] or row[VARIANT]]
    # No word is made of itself, by whatever way.
    above = {key: [*parts(key), *filter(None, [main_of(key)])] for key in words()}
    while tops := [key for key, found in above.items() if not set(found) & set(above)]:
        above = {key: found for key, found in above.items() if key not in set(tops)}
    assert not above
    # Most plant names end in 'tree'.
    trees = [key for key, row in words().items() if re.search(r"-ˈ?ne[ːˑ]b-ən$", row[FORM]) and row[PARTS]]
    assert len(trees) > 100 and all(parts(key)[-1] == "184-18" for key in trees)


def test_words_of_the_neighbours_say_where_the_book_has_them():
    assert words()["141-12:gu1"][:4] == ["gu", "", "gusoː", "dog"]
    assert words()["141-12:gu1"][REMARK] == "Compared with Sora kinsoːd-ən ‘a dog’."
    peacock = words()["xxix-01:go1"]
    assert (peacock[FORM], peacock[GLOSS], peacock[SOURCE]) == ("munɟaːr", "peacock", "RSED[p. xxix]")
    assert peacock[REMARK] == "The table of the preface puts it beside Sora maːra-."


def test_plants_have_the_latin_names_of_the_appendix():
    assert words()["318-76"][GLOSS] == "Premna latifolia" and words()["318-76"][NOTES].startswith("From appendix III")
    added = {key.split(":")[0] for key in words() if re.match(r"31[5-8]-", key)}
    known = [row for row in table(PACKAGE / "plants.csv") if row["Entry"]]
    assert len(added) == 176 and len(known) == 91 and all(row["Entry"] in words() for row in known)


def test_links_lead_to_munda_etyma_to_turner_to_telugu_and_to_source_words():
    assert Counter((link["Kind"], link["Status"]) for link in links().values()) == {
        ("reflex", "accepted"): 649, ("reflex", "uncertain"): 34, ("borrowed", "accepted"): 526, ("borrowed", "uncertain"): 88}
    # A word has one parent: a linked word is no variant, names no parts and has no etymon from Rau.
    assert not [key for key in links() if any(words()[key][i] for i in (ETYMON, VARIANT, LOAN, PARTS))]
    assert {link["Rank"] for link in links().values()} == {"1"}

    # Claude worked out the origins, so its version stands after the work that an origin rests on.
    own = {key: link for key, link in links().items() if link["Source"] != "rau"}
    assert all(link["Source"].endswith(CLAUDE) and len(link["Source"]) > len(CLAUDE) for link in own.values())
    assert {key for key in links() if key not in own} == {"133-32", "144-12", "163-17", "226-03", "246-12", "307-08"}
    assert {(link["Status"], link["Notes"]) for key, link in links().items() if key not in own} == {
        ("uncertain", "Rau puts the word in parentheses")}

    for key, link in own.items():
        row, notes = words()[key], link["Notes"]
        if link["Kind"] == "reflex":
            guess = "the sounds or meanings are apart, so this is a guess"
            assert re.match(r"The set (cites|has) [A-Z]\S* [^‘]+ ‘.+’; ", notes), notes
            assert notes.endswith(guess if link["Status"] == "uncertain" else "the same word by sound and meaning"), notes
        elif link["Source"].startswith("CDIAL["):
            # What the note says of the book is what the row has from it.
            assert notes.startswith("The source marks the word as a loan; " if "loanword" in row[TAGS] else (
                "The source marks or compares an Indo-Aryan word; ", "The source gives no origin; ")), notes
        elif " < Telugu " in notes:
            assert notes.startswith(("The source derives the word from Telugu; ", "The source marks the word as a loan; ")
                                    if "loanword" in row[TAGS] else
                                    ("The source compares Telugu; ", "The source gives no origin; ")), notes
        else:
            assert notes.startswith(("An Indo-Aryan word without an entry in Turner; ", "An English word; ",
                                     "A word of foreign origin that came in through Hindi or another Indo-Aryan language; "))

    loans = [link for link in own.values() if link["Kind"] == "borrowed"]
    assert sum(link["Source"].startswith("CDIAL[") for link in loans) == 353
    assert sum(" < Telugu " in link["Notes"] for link in loans) == 133


def test_examples_of_origins():
    # The set cites the book's own word, or that of a sister language.
    assert links()["123-18:gu1"]["Notes"] == "The set cites Gutob susuŋ ‘foot, leg’; the same word by sound and meaning"
    # ə-mənna·n- 'freely' < mánas; gudia:-mar- 'confectioner' < Odia guṛiā; munta:-n 'vessel' < Telugu munta
    assert links()["009-16"]["Source"] == "CDIAL[9822];claude-opus-5-6"
    assert links()["104-34"]["Source"] == "praharaj1931[p. 2238, s.v. guṛiā];claude-opus-5-6"
    assert links()["104-34"]["Notes"].endswith("; gudiā-mar < guṛiā, here with mar ‘man’")
    assert links()["181-23"]["Source"] == "gwynn1991[p. 424, s.v. munta];claude-opus-5-6"
    assert links()["181-23"]["Notes"] == "The source derives the word from Telugu; muntā-n < Telugu munta"
    assert links()["235-13"]["Notes"] == "An English word; ripōrtū-ōl-ən < report, here with ōl ‘leaf, letter’"


def test_source_words_are_listed_once_and_used():
    donors = plain("data/other/params/20270101-ramamurti-loan-donors.csv")
    assert len(donors) == len({row[0] for row in donors}) == 31 and {len(row) for row in donors} == {5}
    before = {(row[1], row[2]) for name in ("munda", "bhaduri", "burrows")
              for row in plain(f"data/other/params/20261231-{name}-loan-donors.csv")}
    assert not before & {(row[1], row[2]) for row in donors}
    for key, language, form, gloss, source in donors:
        assert key.startswith("loan-munda-") and language in {"H", "Eng"} and form and gloss
        assert re.fullmatch(r"(platts1884|RSED)\[p\. \d+, s\.v\. .+\]", source), source
    # A link and the source word that it leads to name the same page.
    named = {row[4] + CLAUDE for row in donors}
    assert named <= {link["Source"] for link in links().values()}


def test_claudes_version_is_in_the_bibliography():
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    assert len(re.findall(r"^@misc\{claude-opus-5-6,$", bibliography, re.M)) == 1
