"""The Telugu dialect dictionary of arts and handicrafts (Māṇḍalika Vṛttipadakōśam 15): rebuild, places, compounds, loans."""
import csv
import importlib.util
import io
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import pytest
from coordinate_policy import assert_reviewed_point, decisions
from pybtex.database import parse_file as parse_bibliography
from segments.tokenizer import Tokenizer

import source_meta
import tags
from assign_form_ids import assign_ids
from make_cldf import parse_file, source_entry_dedupe_key

ROOT = Path(__file__).resolve().parents[1]
STEM = "20270101-radhakrishna-vpk-arts"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
RAW = ROOT / "data/other/forms/raw_data/vpk_arts_1997"
KEY = "VPK15-Telugu:"
ENTRIES, ROWS = 6334, 6599
# Printed pages of the three parts, and what the scan's own number of a page is more than the printed one.  Pages 61 and 71
# are missing from the scan, which has page 73 twice.
PAGES = {range(1, 61): 18, range(62, 71): 17, range(72, 89): 17, range(115, 130): 15, range(143, 253): 14}


def load():
    """The importer of volume 1, set to this volume by import_source.py."""
    spec = importlib.util.spec_from_file_location("vpk_arts_import_source", RAW / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(module)
    sys.path[:] = path
    return module.IMPORTER


importer = load()


@cache
def rows():
    with FORMS.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@cache
def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def package(name):
    return table(RAW.relative_to(ROOT) / name)


@cache
def by_key():
    return {row[10].removeprefix(KEY): row for row in rows()}


@cache
def numbers(path):
    """The entry numbers of a table of Turner's or DEDR's words."""
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return {row[1].split("-")[0] for row in csv.reader(stream)}


def places(row):
    return [tag for tag in row[14].split() if tag.startswith("dialect:")]


def labels(row):
    return {tag for tag in row[14].split() if not tag.startswith("dialect:")}


def copy_package(target):
    target.mkdir(parents=True)
    for path in RAW.iterdir():
        if path.is_file():
            (target / path.name).write_bytes(path.read_bytes())


def test_importer_rebuilds_the_installed_files(tmp_path, monkeypatch, capsys):
    (tmp_path / "data/other/forms").mkdir(parents=True)
    here = tmp_path / "package"
    copy_package(here)
    monkeypatch.setattr(importer, "HERE", here)
    monkeypatch.setattr(importer, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["import_source.py", "--install"])
    importer.main()
    assert (tmp_path / f"data/other/forms/{STEM}.csv").read_bytes() == FORMS.read_bytes()
    for name in ("audit.csv", "sample.csv", "manifest.json"):
        assert (here / name).read_bytes() == (RAW / name).read_bytes(), name
    assert json.loads(capsys.readouterr().out) == json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))


def test_every_page_has_its_entries():
    entries = package("entries.csv")
    assert len(entries) == ENTRIES and len(rows()) == ROWS
    assert sorted({int(item["Key"][:3]) for item in entries}) == [page for pages in PAGES for page in pages]
    for item in entries:
        page = int(item["Key"][:3])
        assert int(item["Scan"].removeprefix("n")) == page + next(more for pages, more in PAGES.items() if page in pages), item
    audit = package("audit.csv")
    assert [item["Entry_Key"] for item in audit if item["Status"] == "installed"] == [row[10] for row in rows()]
    # The scan cuts off a column of page 33 with sixteen headwords, and one word refers to itself.
    held = [item for item in audit if item["Status"] != "installed"]
    assert Counter((item["Status"], item["Reason"], item["Page"]) for item in held) == {
        ("not installed", "headword cut off in the scan", "33"): 16, ("not installed", "the source gives no meaning", "157"): 1}


def test_rows_are_complete_and_registered():
    allowed = tags.GRAMMATICAL_TAGS | {"compound", "sound-variant", "alternate", "loanword", "uncertain"}
    registered = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    assert len(by_key()) == len(rows())
    for row in rows():
        assert len(row) == 15 and all(row[column] for column in (0, 2, 3, 4, 7, 10)) and row[0] == "Telugu", row
        assert all(unicodedata.is_normalized("NFC", field) and field == field.strip() and "�" not in field for field in row), row
        place = re.fullmatch(KEY + r"(\d{3})-[12]-\d\d[b-z]?(-s\d+)?(-v\d+)?", row[10])
        assert place and row[7] == f"VPK15-Telugu[p. {int(place[1])}]", row
        assert {tag for tag in labels(row) if not tag.startswith("loan:")} <= allowed, row
        assert len(set(row[14].split())) == len(row[14].split()), row
        assert all(registered[tag]["Language_ID"] == "Telugu" for tag in places(row)), row


def test_places_are_the_70_survey_points_and_three_regions():
    listed = package("places.csv")
    registry = {item["ID"]: item for item in table("cldf/dialects.csv")}
    points = {"K": 42, "T": 15, "R": 13}  # the coast, Telangana, Rayalaseema
    assert sorted(item["Point"] for item in listed) == sorted(
        [*points, *(f"{region}{number}" for region, count in points.items() for number in range(1, count + 1))])
    decided = decisions()
    for item in listed:
        site = registry[item["Dialect_ID"]]
        assert (site["Name"], site["Latitude"], site["Longitude"], site["Quality"], site["Location"]) == (
            item["Name"], item["Latitude"], item["Longitude"], item["Quality"], item["Location"])
        assert_reviewed_point(site, decided)
        assert item["Dialect_ID"] in decided
    # A code that stands twice in the registry would move words to another language.
    codes = Counter(item["Source_Language_ID"] for item in table("cldf/dialects.csv"))
    assert all(codes[registry[item["Dialect_ID"]]["Source_Language_ID"]] == 1 for item in listed)
    # 23 places were visited for volume 1 or 3 too and keep their dialect, and the regions are those of volume 1.
    earlier = {item["Dialect_ID"] for name in ("vpk_agriculture_1974", "vpk_fisheries_1991")
               for item in table(f"data/other/forms/raw_data/{name}/places.csv")}
    assert sum(item["Dialect_ID"] in earlier for item in listed if item["Point"] not in points) == 23
    assert all(item["Dialect_ID"] in earlier for item in listed if item["Point"] in points)
    used = {tag.split(":")[2] for row in rows() for tag in places(row)}
    assert used == {item["Dialect_ID"] for item in listed}


def test_a_word_has_the_places_that_the_entry_prints():
    entry = {item["Key"]: item for item in package("entries.csv")}
    names = {item["Point"]: item["Dialect_ID"] for item in package("places.csv")}
    for key, count in {"182-2-16": 29, "084-2-18": 23, "204-2-18": 3}.items():  # a design, a hammer, a word of all three regions
        word = by_key()[key]
        assert [tag.split(":")[2] for tag in places(word)] == [names[point] for point in importer.points(entry[key]["Villages"])]
        assert len(places(word)) == count
    # A spelling that an entry only lists has no places of its own: the source counts them with the headword.
    assert not any(places(row) for key, row in by_key().items() if re.search(r"-v\d+$", key))
    # Two numbers printed without the comma between them, a list without its region, and lists that stand behind a spelling.
    listed = {"018-1-14": "K7,20,23,29,31,36 T6,12 R2,5,8", "242-1-21": "K37 R2", "022-1-03": "T3", "033-2-16": "K31",
              "158-1-17": "K30 T7 R2", "151-1-23": "T12,15 R13", "213-2-16": "K7,17,23"}
    assert {key: entry[key]["Villages"] for key in listed} == listed
    # A number that no place has, or that cannot be read, gives no tag.
    for key in ("123-2-11", "191-1-20", "192-2-22-s4", "204-2-01"):
        assert not entry[key]["Villages"] and entry[key]["Remarks"] and not places(by_key()[key]), key


def test_transcription():
    with pytest.raises(ValueError):
        importer.transcribe("దోG")
    assert importer.transcribe("గజ్జె") == "gajje" and importer.transcribe("శంఖం") == "śaŋkʰam"
    assert all(row[2] == importer.transcribe(row[4]) for row in rows())


def test_meanings_and_notes_hold_no_telugu_and_no_labels():
    for row in rows():
        gloss, note = row[3], row[6]
        assert not re.search(r"[\u0c00-\u0c7f<>=\[\]{}|]|\s\s| ,", gloss + note), row
        assert gloss.count("(") == gloss.count(")") and note.count("(") == note.count(")"), row
        assert not re.search(r"^[,;.) ]|[,;(]$|(?<!etc)\.$", gloss), row
        assert not re.search(r"\bfig(?:ure)?\. ?\d|\bp\. ?\d", gloss), row


def test_the_sound_profile_reads_every_word():
    errors = io.StringIO()
    parsed, stats = parse_file(str(FORMS), errors, file_num=STEM)
    assert len(parsed) == ROWS and stats == {"converted": ROWS, "for_conversion": ROWS}
    assert not errors.getvalue()
    meta = source_meta.load()
    assert len({(row.lang, row.param, row.form, source_entry_dedupe_key(row, meta)) for row in parsed}) == ROWS
    convert = Tokenizer(str(ROOT / "conversion/house.txt"))
    for row, installed in zip(parsed, rows()):
        assert row.old_form == installed[2] and row.form == installed[2] and row.native == installed[4]
        assert "�" not in convert(installed[2], column="IPA"), installed


def test_a_corrected_or_moved_row_keeps_its_address():
    words = [{"ID": f"{STEM}-{number}", "Language_ID": row[0], "Original": row[2], "Form": row[2], "Gloss": row[3],
              "Native": row[4], "Source": row[7], "Status": "unlinked"} for number, row in enumerate(rows())]
    keys = {word["ID"]: row[10] for word, row in zip(words, rows())}
    first, registry = assign_ids(words, [], keys)
    assert len(set(first.values())) == ROWS
    later = [{**word, "ID": f"new {word['ID']}", "Form": "corrected", "Gloss": "corrected"} for word in reversed(words)]
    second, _ = assign_ids(later, registry, {f"new {place}": key for place, key in keys.items()})
    assert all(second[f"new {place}"] == address for place, address in first.items())


def test_other_spellings_point_to_their_headword():
    for row in rows():
        if row[11]:
            main = by_key()[row[11].removeprefix(KEY)]
            assert not main[11] and not row[1] and not row[12] and labels(row) & {"sound-variant", "alternate"}, row
    # The print separates these spellings from a synonym by a comma only, or sets them without their label.
    hidden = {"166-1-01-v1": "kolmi", "185-2-23-s1-v1": "cirmaṇi gōndu", "177-1-08-v1": "civvē cīrṇam"}
    assert {key: by_key()[key][2] for key in hidden} == hidden
    assert by_key()["177-1-27"][11] == f"{KEY}177-1-08"  # cīvē śīrṇam, an entry of its own that refers to another


def test_words_that_the_volume_has_no_entry_for_stand_in_the_note():
    """A synonym with an entry is found by its own row.  One without is known from this note alone."""
    note = {key: row[6] for key, row in by_key().items()}
    assert "syn. lagnam" in note["235-1-01"] and "syn. śaṭʰagōpuram, śaṭʰārī" in note["242-1-25"]
    assert "syn. salpʰar drāvakam, salpʰar yāsiḍ" in note["246-1-05"] and "syn. tinnaga" in note["173-2-09"]
    assert note["019-2-01"].startswith("see kuruma, p. 19")
    outside = [item for item in package("entries.csv") if item["Also"]]
    assert len(outside) == 298 and all("syn. " in note[item["Key"]] for item in outside if item["Key"] in note)


def test_compounds_lead_to_the_words_that_they_consist_of():
    parts = {item["Entry_Key"]: item["Parts"].split("|") for item in package("compounds.csv")}
    assert len(parts) == 2920 and Counter(map(len, parts.values())) == {1: 1078, 2: 1842}
    known = numbers("data/dedr/dedr_new.csv") | numbers("data/cdial/cdial.csv") | numbers("data/dbia/forms.csv")
    for key, row in by_key().items():
        named = [part.removeprefix(KEY) for part in row[13].split("|") if part]
        assert named == parts.get(key, []), row
        # A word that contains a borrowed one, "with Engl. lace", is a compound too, also where no part has an entry.
        assert ("compound" in labels(row)) == bool(named or row[9].startswith("with ")), row
        # A compound has no etymon of its own; with one beside its parts the build would add a rival etymology.
        assert not named or not (row[1] or row[11] or row[12]), row
        for part in named:
            number = part.removeprefix("id:").split("-")[0]
            assert number in known if part.startswith("id:") else not by_key()[part][11], row
    word = {key: row[2] for key, row in by_key().items()}
    for key, named in {"074-1-23": ["vaŋkāya", "raŋgu"], "069-2-14": ["rāgi", "rēku"], "080-2-23": ["sanna", "ākurāyi"],
                       "149-1-18": ["iṭukapoḍi", "raŋgu"], "042-1-11": ["napumsaka", "mūrti"]}.items():
        assert [word[part.removeprefix(KEY)].replace(" ", "") for part in by_key()[key][13].split("|")] == named, key
    # A part without an entry of its own is named by its number: annu- 'after' in Turner, cuttiyal 'hammer' in DEDR.
    assert by_key()["002-2-07"][13] == "id:7969" and by_key()["209-1-12"][13] == "id:d2668"


def test_links_and_loans_are_the_accepted_candidates():
    links, loans = package("links.csv"), package("loans.csv")
    assert (len(links), len(loans)) == (1173, 1551) and all(item["Same_Word"] for item in links)
    number = {item["Entry_Key"]: item["Parameter_ID"] for item in links}
    donor = {item["Entry_Key"]: item["Borrowed_From"] for item in loans if item["Borrowed_From"]}
    assert len(donor) == 577 and not set(number) & set(donor)
    accepted = {(item["Entry_Key"], item["Parameter_ID"]) for item in package("link_candidates.csv") if item["Linked"] == "yes"}
    assert accepted == set(number.items()) | {
        (key, value.removeprefix("id:")) for key, value in donor.items() if not value.startswith("id:loan-")}
    for key, row in by_key().items():
        # Other spellings lead to their headword and compounds to their parts; neither has a link of its own.
        assert (row[1], row[12]) == (number.get(key, ""), donor.get(key, "")), row
        assert not (row[1] or row[12]) or not (row[11] or row[13]), row
    dravidian = numbers("data/dedr/dedr_new.csv") | numbers("data/dbia/forms.csv")
    assert set(number.values()) <= dravidian
    merged = {item[key] for item in table("cldf/merges.csv") for key in list(item)[:1]}
    lent = {row[0] for path in (ROOT / "data/other/params").glob("*donors*.csv")
            for row in csv.reader(path.open(encoding="utf-8", newline=""))}
    for value in map(lambda value: value.removeprefix("id:"), donor.values()):
        assert value in lent or value in dravidian or value.split("-")[0] in numbers("data/cdial/cdial.csv") and value not in merged, value
    # The lion's head of a vina and the spear of Subrahmanya are Tamil words, and DEDR has them in Tamil and Malayalam only.
    assert {key: value for key, value in donor.items() if value.startswith("id:d")} == {"068-1-08": "id:d5158", "077-2-23-s1": "id:d5536"}
    # Words that other Dravidian languages have too: head, blood, forge, sand, door and hammer.
    common = {"035-1-13-s1": "d3103", "198-1-14": "d3748", "166-1-01": "d2133", "151-1-23": "d575", "184-2-09": "d3123",
              "084-2-18": "d2668"}
    assert {key: by_key()[key][1] for key in common} == common
    # A conch, a crown, the navel, a measure: loans of Sanskrit words, each from the right one of Turner's namesakes.
    lent = {"242-1-21": "id:12263", "018-1-14": "id:3176", "043-2-11": "id:7062", "201-2-15": "id:7855"}
    assert {key: by_key()[key][12] for key in lent} == lent


def test_inherited_words_belong_to_more_than_the_southern_branch():
    """A word that Telugu has inherited belongs to an entry that also has a word of Telugu or of a language outside South
    Dravidian I.  The build would otherwise take the reconstruction of that branch from the head of the entry."""
    languages = defaultdict(set)
    for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline="")):
        languages[row[1]].add(row[0])
    south = {"Tam", "Mal", "Kannada", "Tulu", "Kota", "Toda", "Kodagu"}
    linked = {item["Parameter_ID"] for item in package("links.csv")}
    assert not {number for number in linked if languages[number] and languages[number] <= south}


def test_lenders():
    lenders = {"loan:English": 709, "loan:Hindustani": 214, "loan:Sanskrit": 139, "loan:Tamil": 11, "loan:Portuguese": 5,
               "loan:Marathi": 3, "loan:Urdu": 2}
    for row in rows():
        named = {tag for tag in labels(row) if tag.startswith("loan:")}
        assert named <= set(lenders) and (not named or "loanword" in labels(row)), row
        assert not row[12] or "loanword" in labels(row), row
        # A donor that is only a guess, and a word of which only a part is borrowed, name no lender.
        assert not re.match("perhaps|with ", row[9]) or not named, row
        assert not row[9].startswith("with ") or "loanword" not in labels(row), row
    assert Counter(tag for row in rows() for tag in labels(row) if tag in lenders) == lenders
    printed = {item["Key"]: item["Origin"] for item in package("entries.csv") if item["Origin"]}
    assert len(printed) == 90
    # The book's own words stand as they are, and what Jambu adds says so.
    for key, row in by_key().items():
        assert not row[9] or row[9] == printed.get(key) or row[9].endswith("(Jambu)"), row
    assert by_key()["011-2-01"][9] == "Engl. eyebrow" and by_key()["182-2-16"][9] == "Engl. design (Jambu)"


def test_mistakes_that_the_review_found_stay_corrected():
    # Headwords that both readings of the scan had wrong in the same way.  In the bold type of this book some letters look
    # alike: n and v, s and p, nu and ma, ṭh and r; and a letter at the edge can lose its first stroke.
    spelling = {"001-1-22": "aggipulla", "001-2-09": "aṭʰāṇa", "002-1-26": "annabēdʰi", "002-2-07": "anupallavi",
                "198-2-20": "naiscēyu", "247-2-29": "sītākōka ciluka", "246-2-17": "sānadukka", "080-2-23": "sanna ākurāyi",
                "145-2-17": "apsarāgolusu", "035-1-21": "talapāgā", "063-1-15": "mukʰagabaḷikalu", "198-1-14": "netturu",
                "043-2-11": "nābʰi", "144-1-05": "aḍapōyu", "236-2-25-s1": "vaŋkāya", "213-2-16": "balusāku rāyi",
                "247-1-17": "sigārḍabbī", "252-1-08": "hamsanamūnā"}
    assert {key: by_key()[key][2] for key in spelling} == spelling
    meaning = {key: row[3] for key, row in by_key().items()}
    assert meaning["201-2-15"] == "measure, weight" and meaning["035-1-13-s3"] == "end of a violin bow"
    # A drawing without a word of explanation: the meaning comes from the headword, and the note says so.
    assert by_key()["179-2-26"][6].startswith("no meaning in the source, which refers to its drawing")


def test_doubts_are_marked():
    entry, flags = by_key(), {item["Key"]: item["Flags"] for item in package("entries.csv")}
    assert Counter(flags.values()) == {"": ENTRIES - 1, "margin": 1}
    for key, flag in flags.items():
        row = entry[key]
        assert ("uncertain" in labels(row)) == bool(flag or row[3].startswith("perhaps ")), row


def test_reference_record_and_reviewed_sample():
    reference = parse_bibliography(str(ROOT / "cldf/sources.bib")).entries["VPK15-Telugu"]
    assert reference.fields["year"] == "1997" and f"{ENTRIES:,} entries, {ROWS:,} rows" in reference.fields["included"]
    assert "In copyright" in reference.fields["license"] and reference.fields["ocr"] == "Yes"
    for path in reference.fields["provenance"].split("; "):
        assert (ROOT / path).exists(), path
    # The Telugu definitions belong to the publisher and stay out of the package.
    assert not {"Definition", "Printed_Definition"} & set(package("entries.csv")[0])
    picked = sorted(random.Random(importer.SEED).sample(range(ROWS), 40))
    assert [item["Entry_Key"] for item in package("sample.csv")] == [rows()[index][10] for index in picked]


def test_origins_of_the_fishing_volume_that_came_in_with_this_one():
    """The fishermen's udayam 'morning' comes from Sanskrit udaya 'rising' and not from udāra, Turner's 1944.  The ray has a
    Tamil name, and the pomfret one of the moon's disc, like the fish cāndā in Sen's Bengali dictionary."""
    lent = {item["Entry_Key"]: item["Borrowed_From"] for item in table("data/other/forms/raw_data/vpk_fisheries_1991/loans.csv")}
    assert {"030-1-34": "id:1931", "170-2-27": "id:d3249", "138-1-20": "id:4662", "138-1-35": "id:4662"}.items() <= lent.items()
