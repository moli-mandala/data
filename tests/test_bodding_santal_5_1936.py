"""The last volume of P. O. Bodding's Santal dictionary (1936): its words and the relations between them.

The tests that every Munda book of this kind has to pass (rebuild, registration, text) are in test_munda_batch_2026.py.
"""
import csv
import json
import re
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

import compiled
from assign_form_ids import fingerprint, mint_id
from etymology_assignments import VERSION

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/bodding_santal_5_1936"
STEM = "20270102-bodding-santal-5"
BOOK = "bodding1936santali:"
CAMPBELL = "campbell1899santali:"
ETYMON, FORM, GLOSS, NOTES, SOURCE, ETYMOLOGY, VARIANT, PARTS, TAGS, LINK_SOURCE = 1, 2, 3, 6, 7, 9, 11, 13, 14, 15


@cache
def plain(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@cache
def words():
    return {row[10].removeprefix(BOOK): row for row in plain(f"data/other/forms/{STEM}.csv")}


@cache
def campbell():
    return {row[10]: row for row in plain("data/other/forms/20261231-campbell-santali.csv")}


@cache
def records():
    with (PACKAGE / "records.csv").open(encoding="utf-8", newline="") as stream:
        return {row["Record"]: row for row in csv.DictReader(stream)}


@cache
def links():
    """Key of a word -> its lines in the link file. The ID of a new word follows from its Entry_Key and its place in the file."""
    key_of = {mint_id(fingerprint({}, BOOK + key), f"{STEM}-{i}", set()): key for i, key in enumerate(words())}
    found = {}
    with (ROOT / f"data/other/forms/etymologies/{STEM}.csv").open(encoding="utf-8", newline="") as stream:
        for link in csv.DictReader(stream):
            found.setdefault(key_of[link["Form_ID"]], []).append(link)
    return found


def page(key):
    return re.search(r"\[(p\. \d+)", words()[key][SOURCE])[1]


def parts(key):
    """The words of which a word is made, with the dictionary that each is from."""
    return [("Campbell", campbell()[part][FORM]) if part.startswith(CAMPBELL) else
            ("Bodding", words()[part.removeprefix(BOOK)][FORM]) for part in words()[key][PARTS].split("|") if part]


def test_every_entry_is_accounted_for():
    with (PACKAGE / "bodding-audit.jsonl").open(encoding="utf-8") as stream:
        audit = [json.loads(line) for line in stream]
    assert [item["record"] for item in audit] == list(records())
    assert Counter(item["status"] for item in audit) == {"installed": 8015, "no meaning": 18, "repeat": 3}
    assert {key.removeprefix(BOOK) for item in audit for key in item["keys"]} == set(words())
    assert [item["record"] for item in audit if item["status"] == "no meaning"] == [
        key for key, record in records().items() if not record["Meaning"]]


def test_the_alphabet_of_the_book():
    letters = Counter(letter for row in words().values() for letter in unicodedata.normalize("NFD", row[FORM]))
    # k, c, t and p with an acute are checked; ń is palatal and ṅ velar; a dot below marks the open e and o, the
    # vowel ạ and the retroflex consonants; a tilde marks nasal vowels.
    assert set(letters) == set("abcdeghijklmnoprstuvwy -\u0301\u0303\u0307\u0323")
    assert words()["164-09"][2:4] == [
        "sakam", "a leaf, page of book, sheet of paper; to come into leaf, be in leaf"]
    checked = Counter(mark for row in words().values()
                      for mark in re.findall("(.)\u0301", unicodedata.normalize("NFD", row[FORM])))
    assert set(checked) == set("kctpn")


def test_short_meanings_without_the_examples_of_the_book():
    # The book may still be protected in the United States, so only words and short definitions are taken from it.
    assert max(len(row[GLOSS]) for row in words().values()) == 255
    assert sorted(len(row[GLOSS]) for row in words().values())[len(words()) // 2] == 43
    assert not [row for row in words().values() if re.search(r"q\. ?v\.|\bdo\.|do\.,", row[GLOSS] + row[NOTES])]


def test_a_word_that_only_refers_to_another_one_has_its_meaning():
    same = [(key, record) for key, record in records().items() if record["Meaning_From"]]
    assert len(same) == 2075
    for key, record in same:
        for source in record["Meaning_From"].split("|"):
            assert source in records() or source in campbell(), key
    # rabać rubuć is "the same as rabać ribić".
    assert words()["001-02"][GLOSS] == words()["001-01"][GLOSS] == "drizzlingly, a few drops (of rain); to drizzle"
    assert words()["001-02"][VARIANT] == BOOK + "001-01"
    # rahla is explained by lahra, which stands in volume 4, so Campbell's dictionary supplies the meaning.
    assert records()["015-03"]["Meaning_From"] == "campbell1899santali:358a04|campbell1899santali:358a05"
    assert words()["015-03"][GLOSS].split(";")[0] == campbell()["campbell1899santali:358a04"][GLOSS].split(";")[0]


def test_relations_between_the_words():
    variants = {key: row[VARIANT].removeprefix(BOOK) for key, row in words().items() if row[VARIANT]}
    assert len(variants) == 2055 and not set(variants.values()) & set(variants)
    made = {key for key, row in words().items() if row[PARTS]}
    assert len(made) == 1285 and not made & set(variants)
    # The further headwords of an entry are variants of the first one.
    assert [words()[key][FORM] for key in ("005-03", "005-03:v2", "005-03:v3")] == [
        "radaḱ mante", "radaḱ marte", "radaḱ mẹnte"]
    # rabaṅ 'cold' stands in this volume, din 'day' in the second.
    assert parts("002-01") == [("Bodding", "rabaṅ"), ("Campbell", "din")]
    assert sum(CAMPBELL in row[PARTS] for row in words().values()) == 395


def test_the_tag_loanword_follows_what_bodding_says():
    loans = {key for key, row in words().items() if "loanword" in row[TAGS].split()}
    assert len(loans) == 1230
    hedged = re.compile(r"(Compare|Perhaps|Possibly|Probably)\b")
    for key, row in words().items():
        sentences = re.split(r"(?<=\.) ", row[ETYMOLOGY]) if row[ETYMOLOGY] else []
        if key in loans:
            # He names the source word, and not only a word to compare.
            assert any(not hedged.match(sentence) for sentence in sentences), key
        elif row[ETYMOLOGY]:
            plain_hindi = [s for s in sentences if re.match(r"(Hindi|Bengali|Persian|Arabic) ", s)]
            assert not plain_hindi, (key, row[ETYMOLOGY])
    # raj 'kingdom' is given as Hindi; rata 'to become black' is only compared with Hindi rātā 'red'.
    assert words()["015-05"][ETYMOLOGY].startswith("Hindi") and "015-05" in loans
    assert words()["039-04"][ETYMOLOGY].startswith("Compare Hindi rātā") and "039-04" not in loans


def test_rau_cites_two_words_of_this_volume():
    linked = {key: row[ETYMON] for key, row in words().items() if row[ETYMON]}
    assert linked == {"098-07": "m94", "461-19": "m62"}
    assert [words()[key][FORM] for key in linked] == ["roco", "tiṅgi"]


def test_parts_that_bodding_does_not_name_cite_the_version_of_claude():
    assert {len(row) for row in words().values()} == {16}
    found = {key for key, row in words().items() if row[LINK_SOURCE]}
    assert len(found) == 243
    for key in found:
        assert words()[key][PARTS] and words()[key][LINK_SOURCE] == f"BSDV5[{page(key)}];claude-opus-5-6"
    assert {key.split(":")[0] for key in found} == {key for key, record in records().items() if record["Unnamed_Parts"]}


def test_origins_say_on_what_they_rest():
    first = {key: lines[0] for key, lines in links().items()}
    assert Counter((link["Kind"], link["Status"]) for link in first.values()) == {
        ("borrowed", "accepted"): 1603, ("borrowed", "uncertain"): 234,
        ("reflex", "accepted"): 317, ("reflex", "uncertain"): 14}
    # A linked word has no other parent; its variants and the phrases that are made of it follow it.
    assert not [key for key in first if any(words()[key][i] for i in (1, 8, 11, 12, 13))]
    # suṅgạ 'sting, awn' may be Munda, but Bodding names Bengali shuṅga.
    second = {key: [(link["Rank"], link["Etymon_ID"], link["Kind"]) for link in lines[1:]] for key, lines in links().items() if lines[1:]}
    assert second == {"381-09": [("2", "12509", "borrowed")]}

    for key, link in first.items():
        note, source = link["Notes"], link["Source"]
        # What Bodding says is cited from the page of the word, and only where he says something.
        assert words()[key][ETYMOLOGY] or not note.startswith("Bodding "), key
        assert source.startswith(f"BSDV5[{page(key)}]") or "BSDV5" not in source, key
        assert re.findall(r"CDIAL\[([^\]]+)\]", source) in ([], [link["Etymon_ID"]]), key
        assert ("not certain" in note) == (link["Status"] == "uncertain"), key
    # Without the version of Claude stand the words that Stampe, Munda or Pinnow cite, and those whose source word
    # Bodding names himself.
    himself = Counter(re.match(r"munda_etyma_1985: |Bodding names |Bodding says that it is English; ", link["Notes"])[0]
                      for link in first.values() if not VERSION.search(link["Source"]))
    assert himself == {"munda_etyma_1985: ": 177, "Bodding names ": 215, "Bodding says that it is English; ": 36}


def test_examples_of_origins():
    first = {key: lines[0] for key, lines in links().items()}
    # 'thread' < sū́tra, 'contract work' < *ṭʰīkka, 'witness' < sākṣin
    assert [(words()[key][FORM], first[key]["Etymon_ID"]) for key in ("392-03", "622-09", "224-06")] == [
        ("sutạm", "13561"), ("ṭhikạ", "5503"), ("sạkhi", "13321")]
    assert first["101-10"]["Notes"] == "Bodding names Persian and Hindi rozgār; rojgar < rozgār"
    assert first["316-04"]["Notes"] == "Bodding compares Arabic and Hindi ṣalāh; not certain; sola < śalā́kā"
    # 'six' and 'leaf' are Munda words.
    assert [(words()[key][FORM], first[key]["Kind"]) for key in ("505-09", "164-09")] == [("turui", "reflex"), ("sakam", "reflex")]
    # Two birds are named after their call and have no origin.
    assert [words()[key][FORM] for key in ("366-08", "483-13")] == ["sugi cẹ̃ṛẹ̃", "toyo họḍgọr potam"]
    assert not {"366-08", "483-13"} & set(first)


def test_english_source_words_that_jambu_lacked():
    donors = plain("data/other/params/20270102-bodding-loan-donors.csv")
    assert [row[2] for row in donors] == ["rabbit", "roller", "settlement", "sheet", "Siam", "Sicily", "sleeper", "souchong",
                                          "Sunday", "supervisor", "Sweden"]
    for name, language, _, _, source in donors:
        number, headword = re.fullmatch(r"BSDV5\[p\. (\d+), s\.v\. (.+)\]", source).groups()
        loans = [links()[key][0] for key, row in words().items()
                 if row[FORM] == headword and page(key) == f"p. {number}" and key in links()]
        # A rebuild of the tables puts the permanent ID in the place of the name.
        assert language == "Eng" and {compiled.form_ids().get(name, name)} & {
            compiled.form_ids().get(link["Etymon_ID"], link["Etymon_ID"]) for link in loans}, name
