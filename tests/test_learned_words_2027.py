"""The learned Sanskrit words of eight dictionaries, which lead to Macdonell's Sanskrit dictionary or to Turner's entry of the same word.

source_checklists/20270102-learned-words-review.md says how they were found and checked.
"""

import csv
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pytest
from segments.tokenizer import Tokenizer

from compiled import identifiers

ROOT = Path(__file__).resolve().parents[1]
CLAUDE = "claude-opus-5-6"
STEMS = {
    "praharaj1931": "20261231-praharaj-odia", "molesworth1857": "20261231-molesworth-marathi", "biswas2000": "20261231-biswas-bengali",
    "candrakanta1987": "20261231-candrakanta-assamese", "mcgregor": "20261231-mcgregor-hindi", "platts1884": "20261231-platts-urdu",
    "callewaert2009": "20261231-callewaert-bhakti", "turner1931": "20261231-turner-nepali"}
LETTERS = Tokenizer(str(ROOT / "conversion/macdonell-sanskrit.txt"))


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


@lru_cache(maxsize=1)
def headwords():
    """Permanent address of each headword of Macdonell's -> its spelling in the tables."""
    ids = identifiers("20270102-macdonell-sanskrit")
    return {ids[row[10]]: unicodedata.normalize("NFC", LETTERS(row[2], column="IPA").replace(" ", "").replace("#", " ")).strip("-")
            for row in read("data/other/forms/20270102-macdonell-sanskrit.csv")}


@lru_cache(maxsize=None)
def learned(stem):
    """Form_ID -> its lines, for the words of a dictionary that lead to a headword of Macdonell's."""
    words = defaultdict(list)
    for line in read(f"data/other/forms/etymologies/{stem}.csv")[1:]:
        if line[5].endswith(f";{CLAUDE}"):
            words[line[0]].append(line)
    return {word: lines for word, lines in words.items() if any(line[1] in headwords() for line in lines)}


def named(note):
    """The older words that the note of a link names, in order."""
    found = re.fullmatch(r"(?:perhaps )?.+?(?: < |, derived from )(.+?)(?:;.*)?", note)
    return found and found[1].split(" + ")


@pytest.mark.parametrize("stem", STEMS.values())
def test_each_address_is_that_of_the_word_that_the_note_names(stem):
    """Until a rebuild has registered Macdonell's rows, their addresses follow from their order. If a row is put in or taken out
    above others, the links lead to other words, and this test shows it."""
    assert learned(stem)
    for word, lines in learned(stem).items():
        names = named(lines[0][6])
        for line in lines:
            if names and line[1] in headwords():
                assert names[int(line[7] or 1) - 1] == headwords()[line[1]], line


@pytest.mark.parametrize("stem", STEMS.values())
def test_the_words_have_no_other_origin(stem):
    ids, lines = {ident: key for key, ident in identifiers(stem).items()}, {row[10]: row for row in read(f"data/other/forms/{stem}.csv")}
    for word in learned(stem):
        row = lines[ids[word]]
        assert not any((row[1], row[11], row[12], row[13])), row[:4]


@pytest.mark.parametrize("key, kind, older", [
    ("praharaj1931:p1763:e7", "component", "kēli + kīrṇa"),                # keḷikīrṇṇa 'camel'
    ("molesworth1857:p326:e76:head:2", "borrowed", "jvarin"),              # jvarī 'feverous', from the nominative
    ("biswas2000:p504:e18", "borrowed", "duḣsvapna"),                      # duḥsvapna 'bad dream'
    ("candrakanta1987:p622:e18", "borrowed", "prayatna"),                  # prazatna 'great effort': z stands for y
    ("mcgregor:p499:e9", "borrowed", "dīnatā"),                            # 'need, want', not formed from dīna
    ("platts1884:p0010:e004", "borrowed", "aparāhṇá"),                     # aparāhna 'afternoon', not apara + ahna
    ("platts1884:p0320:e010", "component", "trí + mārga"),                 # tri-mārgī 'the meeting of three roads', not mārgin 'guide'
    ("platts1884:p1123:e009", "component", "ná + tád + áṁhas"),            # the first words of a hymn
    ("callewaert2009:p1067:c2:e03:brj", "borrowed", "nāyaka"),             # 'lord; ruler; hero'
    ("turner1931:p345:e4", "borrowed", "nityakarman"),                     # nitya-karma 'daily duty'
])
def test_words_read_by_hand(key, kind, older):
    stem = STEMS[key.split(":")[0]]
    lines = learned(stem)[identifiers(stem)[key]]
    assert {line[2] for line in lines} == {kind} and named(lines[0][6]) == older.split(" + ")
