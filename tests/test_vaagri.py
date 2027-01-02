"""Srinivasa Varma's Vaagri Boli dictionary: the reading of its pages, the origins, and the source file made from both."""
import csv
import importlib.util
import re
import sys
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

import compiled
import source_meta
from gloss_policy import public_gloss
from make_cldf import parse_file

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
STEM = "20220913-vaagri"
BOOK = "srinivasa:"
CLAUDE = "claude-opus-5-6"
ETYMON, FORM, GLOSS, NOTES, SOURCE, REMARK, KEY, VARIANT, LOAN, PARTS, TAGS, CREDIT = 1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 14, 15

SPEC = importlib.util.spec_from_file_location("vaagri_importer", FORMS / "raw_data/vaagri.py")
vaagri = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = vaagri
SPEC.loader.exec_module(vaagri)


@cache
def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@cache
def entries():
    return {row["item"]: row for row in vaagri.read(vaagri.DICTIONARY)}


@cache
def origins():
    links = vaagri.read(vaagri.LINKS)
    assert len({link["item"] for link in links}) == len(links) == 1575
    return {link["item"]: link for link in links}


@cache
def words():
    with (FORMS / f"{STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[KEY].removeprefix(BOOK): row for row in csv.reader(stream)}


@cache
def converted():
    with open("/dev/null", "w", encoding="utf-8") as errors:
        return {row.entry_key.removeprefix(BOOK): row for row in parse_file(str(FORMS / f"{STEM}.csv"), errors)[0]}


def test_the_source_file_follows_from_the_two_tables():
    assert (FORMS / f"{STEM}.csv").read_text(encoding="utf-8") == vaagri.text()
    assert len(words()) == 2492 and {len(row) for row in words().values()} == {16}


def test_every_numbered_entry_is_read():
    items = list(entries())
    assert [item for item in items if item.isdigit()] == [str(number) for number in range(1, 2437)]
    # Numbers that the book gives twice
    assert [item for item in items if not item.isdigit()] == ["526a", "1086a", "1417a", "1798a", "1897a"]
    pages = [int(entry["pdf_page"]) for entry in entries().values()]
    assert pages == sorted(pages) and set(pages) == set(range(186, 284))
    assert all(int(entry["pdf_page"]) - int(entry["printed_page"]) == 14 for entry in entries().values())
    assert [item for item, entry in entries().items() if not entry["meaning"]] == ["2247"]    # none is printed
    assert words()["12"][SOURCE] == "srinivasa[p. 186 (printed p. 172), item 12]"


def test_the_letters_are_those_of_the_book():
    # Page 1 and 2 of the book: six short and five long vowels, three short and five long nasal ones, 25 consonants. J is j.
    spelled = "".join(re.sub("[ /]", "", entry["head"] + entry["plural"]) for entry in entries().values())
    assert spelled == unicodedata.normalize("NFC", spelled)
    assert set(spelled) <= set("aeiouɨãẽĩõũ:" "ptṭckbdḍjgsšhvzymnṇñṅlḷrR" "J")
    assert not re.search("(?<![aeiouãẽĩõũ]):|[ĩõ](?!:)", spelled)
    for item, word in {
        "12": "indāru", "79": "ū̃ṭɨ", "6": "ijaḷbijaḷ", "174": "aśal hāp", "463": "pʰēʀ", "2196": "myaynō", "57": "ujāḷ",
        "485": "pʰūl", "254": "āŋ", "253": "āñju",
    }.items():
        assert converted()[item].form == word
        assert converted()[item].old_form == entries()[item]["head"].split("/")[0]
    plain = set("aeiouɨāēīōū" "ãẽĩõũ" "\u0303" "ptṭckbdḍjgsśhvzymnṇñŋlḷrʀ" "ʰ ")
    assert not [row.form for row in converted().values() if set(row.form) - plain]


def test_an_entry_with_two_words():
    both = {item: entry["head"].split("/") for item, entry in entries().items() if "/" in entry["head"]}
    assert len(both) == 51 and {len(heads) for heads in both.values()} == {2}
    for item, (first, second) in both.items():
        assert (words()[item][FORM], words()[f"{item}:v2"][FORM]) == (first, second)
        assert words()[item][GLOSS] == words()[f"{item}:v2"][GLOSS]
    assert both["1440"] == ["ghe:r", "ghar"] and words()["1440:v2"][VARIANT] == "srinivasa:1440"
    # The second word is another form of the first, but for two entries with two different words.
    assert {item for item in both if not words()[f"{item}:v2"][VARIANT]} == {"836", "2116"}


def test_labels_are_tags_and_plurals_are_notes():
    assert words()["12"][TAGS] == "noun n" and words()["25"][TAGS] == "verb caus" and words()["2"][TAGS] == "pron"
    assert words()["527"][NOTES] == 'plural baṭḷiyā; the book has only "see bato:"'
    assert words()["12"][REMARK] == "C. andha:r CDIAL 386"
    known = {row["Tag"] for row in table("cldf/tags.csv")}
    assert {tag for row in words().values() for tag in row[TAGS].split() if not tag.startswith("loan:")} <= known
    assert not source_meta.load().flag("srinivasa", "notes", "audit_only")    # the remarks are for readers


def test_origins_rest_on_the_book_or_name_claude():
    kinds = Counter(link["kind"] for link in origins().values())
    assert kinds == {"reflex": 1034, "borrowed": 303, "derived": 174, "component": 55, "loanword": 9}
    new_number = {found[1]: row["Form_ID"].removeprefix("d") for row in table("data/dedr/entry-references.csv")
                  if (found := re.search(r"DED(?:\([^)]*\))? (\d+)", row["Source"]))}
    by_book = Counter()
    for item, link in origins().items():
        source, compared = link["link_source"], entries()[item]["comparison"]
        if source.endswith(CLAUDE):
            continue
        # The number that the entry itself prints: one of Turner's, or one of DED, which DEDR has under another number.
        number = re.fullmatch(r"(?:CDIAL|dedr)\[(?:entry )?(\w+)\]", source)[1]
        by_book[source.split("[")[0]] += 1
        if source.startswith("CDIAL"):
            assert link["kind"] == "reflex" and re.search(rf"▸{number}(?!\d)", compared)
            assert link["target"].split("-")[0] == number
        else:
            assert link["kind"] == "borrowed" and link["target"] == f"id:d{number}"
            assert number in {new_number.get(old) for old in re.findall(r"DED (\d+)", compared)}
    assert by_book == {"CDIAL": 367, "dedr": 68}


def test_an_origin_stands_in_the_column_of_its_kind():
    column = {"reflex": ETYMON, "borrowed": LOAN, "derived": PARTS, "component": PARTS}
    for item, link in origins().items():
        row = words()[item]
        filled = {i for i in (ETYMON, VARIANT, LOAN, PARTS) if row[i]}
        assert filled == ({column[link["kind"]]} if link["kind"] in column else set()), item
        assert row[CREDIT] == (link["link_source"] if filled else "")
        assert ("uncertain" in row[TAGS].split()) == (link["status"] == "uncertain")
        assert ("loanword" in row[TAGS].split()) == (link["kind"] in ("borrowed", "loanword"))
        assert (len(link["target"].split("|")) > 1) == (link["kind"] == "component")
    assert words()["452"][LOAN] == "id:8317"                     # pūjā 'offering'
    assert words()["12"][ETYMON] == "386"
    assert words()["27"][PARTS] == "srinivasa:26"
    assert words()["14"][TAGS] == "noun m sg loanword loan:English"
    assert words()["1440"][CREDIT] == f"CDIAL[4428];{CLAUDE}"    # the book compares Hindi ghar without a number


def test_every_origin_exists():
    targets = {target for link in origins().values() for target in link["target"].split("|") if target}
    own = {target for target in targets if target.startswith(BOOK)}
    assert {target.removeprefix(BOOK) for target in own} <= entries().keys()
    # No word is made of itself, by whatever way.
    above = {item: {part.removeprefix(BOOK) for part in link["target"].split("|") if part.startswith(BOOK)}
             for item, link in origins().items()}
    while tops := [item for item, parts in above.items() if not parts & above.keys()]:
        above = {item: parts for item, parts in above.items() if item not in tops}
    assert not above
    known = {row["ID"] for row in table("cldf/forms.csv") if row["Status"] in ("entry", "")} | {
        row["Legacy_ID"] for row in table("data/form-identities.csv") if row["Status"] == "active"} | compiled.word_ids().keys()
    missing = {target for target in targets - own if target.removeprefix("id:") not in known}
    # Three dictionaries and one of Jambu's own cognate sets may be newer than the tables.
    for book in ("20261231-mcgregor-hindi", "20261231-platts-urdu", "20270101-steingass-persian"):
        if missing:
            with (FORMS / f"{book}.csv").open(encoding="utf-8", newline="") as stream:
                missing -= {row[KEY] for row in csv.reader(stream)}
    assert missing <= {"j40"}


def test_the_rows_without_a_key_keep_their_addresses():
    places = Counter((row[SOURCE], row[FORM]) for row in words().values())
    lines = [row for row in table("data/other/form-respellings.csv") if row["Source"].startswith("srinivasa[")]
    assert len(lines) == 141 and all(places[line["Source"], line["Original"]] == 1 for line in lines)
    led = table("data/other/form_aliases/20270102-vaagri.csv")
    assert len(led) == 14 and all(row["Target_Source_Key"].removeprefix(BOOK) in words() for row in led)
    assert len({row.get("Form_ID") or row["Retired_Form_ID"] for row in lines + led}) == 155


def test_the_built_tables_have_every_word_and_origin():
    if compiled.awaits_rebuild("Vaagri Boli", {BOOK + "12"}):
        return
    built = compiled.by_entry_key([BOOK + key for key in words()])
    ids = {key: row["ID"] for key, row in built.items()}
    assert len(set(ids.values())) == len(words())
    links = compiled._links()
    kind_of = {ETYMON: "reflex", VARIANT: "variant", LOAN: "borrowed"}
    for key, row in words().items():
        word = built[BOOK + key]
        assert (word["Original"], word["Gloss"]) == (row[FORM], public_gloss(row[GLOSS], "srinivasa"))
        found = {link["Kind"]: link for link in links.get(word["ID"], [])}
        parts = row[PARTS].split("|") if row[PARTS] else []
        wanted = {kind for column, kind in kind_of.items() if row[column]} | (
            {"component" if len(parts) > 1 else "derived"} if parts else set())
        assert wanted <= found.keys(), key
        if row[CREDIT]:
            assert found[next(iter(wanted))]["Source"] == row[CREDIT]
        for target in [row[VARIANT], row[LOAN], *parts]:
            if target.startswith(BOOK):
                assert ids[target] in {link["Parent_ID"] for link in links[word["ID"]]}
