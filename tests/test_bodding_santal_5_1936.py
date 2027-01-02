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

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/bodding_santal_5_1936"
STEM = "20270102-bodding-santal-5"
BOOK = "bodding1936santali:"
CAMPBELL = "campbell1899santali:"
ETYMON, FORM, GLOSS, NOTES, SOURCE, ETYMOLOGY, VARIANT, PARTS, TAGS = 1, 2, 3, 6, 7, 9, 11, 13, 14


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
