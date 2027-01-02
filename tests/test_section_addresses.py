"""The addresses of the sections of Turner's entries stay what they were (section_addresses.py)."""

import csv
import re
import sys
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import section_addresses  # noqa: E402
from compiled import awaits_rebuild  # noqa: E402
from etymology_assignments import read_assignments  # noqa: E402
from section_addresses import ADDRESS, FIELDS, SectionAddresses, leads, order, spelling  # noqa: E402
from turner_sections import PLACE  # noqa: E402

FILE = ROOT / section_addresses.FILE
NEW = {"11048-2", "7150-2"}  # likhyatē 'is written' and *nikka, which the tables of version 49 lack


def registry(*rows):
    return SectionAddresses([dict(zip(FIELDS, row)) for row in rows])


def read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------- how an address is given


def test_a_form_keeps_its_address_when_another_one_comes_in_before_it():
    known = registry(("7705-2", "*pattana", ""), ("7705-3", "-kk-", ""))
    assert [known.give("7705", section) for section in ("*pattra", "-kk-", "páttana-")] == ["7705-4", "7705-3", "7705-2"]
    assert known.sections["7705-4"] == "*pattra" and not known.gone()


def test_the_number_of_a_section_that_is_gone_is_not_given_again():
    known = registry(("900-2", "*bara", ""), ("900-5", "*barra", "900"))
    assert [known.give("900", "*bāra"), known.give("901", "*bāra")] == ["900-6", "901-2"]


def test_a_section_that_comes_back_has_its_old_address():
    known = registry(("900-2", "*bara", "900"),)
    assert known.give("900", "*bara") == "900-2" and not known.gone()


def test_the_entries_with_the_number_of_a_source_file_have_an_x():
    # Within the build the second word of file 7 is called 7-2.
    known = registry(("7-2x", "áṁsya", ""))
    assert [known.give("7", "áṁsya"), known.give("7", "*aṁsa"), known.give("7000", "*aṁsa")] == ["7-2x", "7-3x", "7000-2"]


def test_what_counts_as_the_same_section():
    assert spelling("*likhyátē") == spelling("likhyatē-") and spelling("ŕ̩kṣa") == spelling("*r̩kṣa")
    assert spelling("*śara") != spelling("*sara") and spelling("*ṣara") != spelling("*sara")
    assert spelling("-l-") != spelling("-ḷ-") and spelling("-kk-") != spelling("kk")     # a suffix is no form


def test_two_sections_of_one_spelling_are_told_apart_by_their_order():
    known = registry()
    assert [known.give("2457", "*ussikka"), known.give("2457", "ussikka")] == ["2457-2", "2457-3"]
    assert known.sections["2457-3"] == "ussikka #2"
    known = registry(("2457-2", "*ussikka", ""), ("2457-3", "ussikka #2", ""))
    assert [known.give("2457", "*ussikka"), known.give("2457", "ussikka")] == ["2457-2", "2457-3"]


def test_an_address_given_by_hand_has_to_be_free():
    known = registry(("900-2", "*bara", ""))
    assert known.give("900", "*bāra", "900-7") == "900-7"
    with pytest.raises(ValueError, match="900-2 is"):
        known.give("900", "*bīra", "900-2")
    with pytest.raises(ValueError, match="has the address 900-2"):
        known.give("900", "*bara", "900-9")


def test_two_rows_cannot_be_the_same_section():
    with pytest.raises(ValueError, match="900-2 and 900-3"):
        registry(("900-2", "*bara", ""), ("900-3", "bára", ""))
    registry(("900-2", "*bara", "900-3"), ("900-3", "bára", ""))                         # unless one leads to the other


# ---------------------------------------------------------------- where an address leads


def test_a_section_that_is_gone_leads_to_the_entry_that_has_its_words():
    known = registry(("900-2", "*bara", ""), ("900-3", "-kk-", "900-4"), ("900-4", "*barakka", "950"), ("900-5", "*bhara", "900-6"),
                     ("900-6", "*bhāra", ""), ("f_word", "*bhāra", "900-6"))
    known.give("900", "*bhāra")
    # *bara was not made this time, and nobody has said where its words are: they are with the headword
    assert known.gone() == {"900-2": "900", "900-3": "950", "900-4": "950", "900-5": "900-6", "f_word": "900-6"}


def test_the_build_keeps_the_file(tmp_path):
    path = tmp_path / "section-addresses.csv"
    path.write_text("Address,Section,Leads_To\n900-2,*bara,\n900-10,*barakka,\n900-11,-kk-,900-10\nf_word,*bara,900-2\n", encoding="utf-8")
    known = SectionAddresses.read(path)
    assert [known.give("900", "*bara"), known.give("1000", "*ciṭṭa"), known.give("900", "*bāra")] == ["900-2", "1000-2", "900-12"]
    assert known.write(path) == ({"1000-2", "900-12"}, {"900-10"})
    assert path.read_text(encoding="utf-8") == (
        "Address,Section,Leads_To\n900-2,*bara,\n900-10,*barakka,900\n900-11,-kk-,900-10\n900-12,*bāra,\n1000-2,*ciṭṭa,\n"
        "f_word,*bara,900-2\n")
    assert leads(path) == {"900-10": "900", "900-11": "900", "f_word": "900-2"}
    again = SectionAddresses.read(path)
    for entry, section in (("900", "*bara"), ("1000", "*ciṭṭa"), ("900", "*bāra")):
        again.give(entry, section)
    before = path.read_bytes()
    assert again.write(path) == (set(), set()) and path.read_bytes() == before


# ---------------------------------------------------------------- the file


def test_the_file_is_in_order_and_every_address_leads_somewhere():
    rows = read(FILE)
    addresses = [row["Address"] for row in rows]
    assert addresses == sorted(set(addresses), key=order)
    entries = {line.split(",", 1)[0] for line in (ROOT / "data/cdial/params.csv").read_text(encoding="utf-8").splitlines()}
    made = {row["Address"] for row in rows if not row["Leads_To"]}
    for row in rows:
        place = ADDRESS.fullmatch(row["Address"])
        assert row["Section"] and (place and place[1] in entries or row["Address"].startswith("f_") and row["Leads_To"]), row
    assert {place for place in leads().values()} <= made | entries


def test_the_forms_of_the_headings_have_the_addresses_of_the_file():
    sections = {row["Address"]: row for row in read(FILE)}
    for row in read(ROOT / "data/cdial/headings.csv"):
        if not row["Section"] or row["Section"] == row["Entry"]:
            continue
        if PLACE.fullmatch(row["Section"])[2]:
            section = sections[row["Section"]]
            assert not section["Leads_To"], row
            assert not row["Form"] or spelling(section["Section"].split(" #")[0]) == spelling(row["Form"]), (row, section)
        else:
            assert not row["Form"], row


def test_every_section_that_a_source_names_is_in_the_file():
    """An unknown one stops the build, or leads to a word: 135-2 is the second word of file 135, the section has an x."""
    known, section = {row["Address"] for row in read(FILE)}, re.compile(r"(?:id:)?(\d+[a-z]?-\d+x?)")
    unknown = set()
    for path in sorted((ROOT / "data/other/forms").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                for value in (row[1], *row[10:13]):                 # the entry, and the keys of the word it comes from
                    unknown |= {(path.name, row[2], found[1]) for part in value.split("|")
                                if (found := section.fullmatch(part)) and found[1] not in known}
    for row in read_assignments():
        if (found := section.fullmatch(row["Etymon_ID"])) and found[1] not in known:
            unknown.add((row.path.name, row["Form_ID"], found[1]))
    assert not unknown


@lru_cache(maxsize=1)
def built_sections():
    """Address -> form of each section that the tables have."""
    with open(ROOT / "cldf/forms.csv", encoding="utf-8", newline="") as handle:
        return {row["ID"]: row["Form"] for row in csv.DictReader(handle)
                if row["Language_ID"] == "Indo-Aryan" and re.fullmatch(r"\d+[a-z]?-\d+x?", row["ID"]) and not row["Redirect"]}


def test_the_tables_have_exactly_the_sections_of_the_file():
    found = built_sections()
    if awaits_rebuild("The sections of Turner's entries", NEW, found):
        return
    made = {row["Address"]: row["Section"] for row in read(FILE) if not row["Leads_To"]}
    assert found.keys() == made.keys()
    # The headword of a suffix is formed from the entry: kaṭu with -kk- is *kaṭukk-.
    assert not {address: form for address, form in found.items()
                if not made[address].startswith("-") and spelling(made[address].split(" #")[0]) != spelling(form)}
