"""The Telugu dialect dictionary of basket-making (Māṇḍalika Vṛttipadakōśam, 1992): rebuild, places, compounds, sources of links."""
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
STEM = "20270102-dakshinamurthi-vpk-baskets"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
RAW = ROOT / "data/other/forms/raw_data/vpk_baskets_1992"
SOURCE = "VPK6-Telugu"
KEY = f"{SOURCE}:"
ENTRIES, ROWS = 5956, 7822
LINK_SOURCE = 15  # the sixteenth column
CLAUDE = "claude-opus-5-6"


def load():
    """The importer of volume 1, set to this volume by import_source.py."""
    spec = importlib.util.spec_from_file_location("vpk_baskets_import_source", RAW / "import_source.py")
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
def entries():
    return {item["Key"]: item for item in package("entries.csv")}


@cache
def numbers(path):
    """The entry numbers of a table of Turner's or DEDR's words."""
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return {row[1].split("-")[0] for row in csv.reader(stream)}


@cache
def donors():
    """The addresses of borrowed words outside Turner, each with its source: the lists of donors, and the entries of two Hindi
    dictionaries.

    An address that does not exist would lead nowhere without an error."""
    lists = {row[0]: row[4] for path in (ROOT / "data/other/params").glob("*donors*.csv")
             for row in csv.reader(path.open(encoding="utf-8", newline=""))}
    words = {row[10]: row[7] for name in ("platts-urdu", "platts-urdu-persoarabic", "mcgregor-hindi")
             for row in csv.reader((ROOT / f"data/other/forms/20261231-{name}.csv").open(encoding="utf-8", newline=""))}
    return lists | words


@cache
def bibliography():
    return parse_bibliography(str(ROOT / "cldf/sources.bib")).entries


def places(row):
    return [tag for tag in row[14].split() if tag.startswith("dialect:")]


def labels(row):
    return {tag for tag in row[14].split() if not tag.startswith("dialect:")}


def test_importer_rebuilds_the_installed_files(tmp_path, monkeypatch, capsys):
    (tmp_path / "data/other/forms").mkdir(parents=True)
    here = tmp_path / "package"
    here.mkdir()
    for path in RAW.iterdir():
        if path.is_file():
            (here / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(importer, "HERE", here)
    monkeypatch.setattr(importer, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["import_source.py", "--install"])
    importer.main()
    assert (tmp_path / f"data/other/forms/{STEM}.csv").read_bytes() == FORMS.read_bytes()
    for name in ("audit.csv", "sample.csv", "manifest.json"):
        assert (here / name).read_bytes() == (RAW / name).read_bytes(), name
    assert json.loads(capsys.readouterr().out) == json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))


def test_every_page_has_its_entries():
    assert len(package("entries.csv")) == ENTRIES == len(entries()) and len(rows()) == ROWS
    assert sorted({int(key[:3]) for key in entries()}) == list(range(1, 287))
    assert all(int(item["Scan"].removeprefix("n")) == int(key[:3]) + 35 for key, item in entries().items())
    audit = package("audit.csv")
    assert [item["Entry_Key"] for item in audit if item["Status"] == "installed"] == [row[10] for row in rows()]
    held = Counter((item["Status"], item["Page"], item["Reason"]) for item in audit if item["Status"] != "installed")
    assert held == {("not installed", "37", "headword unreadable in the scan"): 1,
                    ("not installed", "179", "headword faded in the scan"): 2,
                    ("not installed", "182", "headword faded in the scan"): 2}


def test_rows_are_complete_and_registered():
    allowed = tags.GRAMMATICAL_TAGS | {"compound", "sound-variant", "alternate", "loanword", "uncertain"}
    registered = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    assert len(by_key()) == len(rows())
    for row in rows():
        assert len(row) == LINK_SOURCE + 1 and all(row[column] for column in (0, 2, 3, 4, 7, 10)) and row[0] == "Telugu", row
        assert all(unicodedata.is_normalized("NFC", field) and field == field.strip() and "�" not in field for field in row), row
        place = re.fullmatch(KEY + r"(\d{3})-[12]-\d\d[b-z]?(-s\d+)?(-v\d+)?", row[10])
        assert place and row[7] == f"{SOURCE}[p. {int(place[1])}]", row
        assert {tag for tag in labels(row) if not tag.startswith("loan:")} <= allowed, row
        assert len(set(row[14].split())) == len(row[14].split()), row
        assert all(registered[tag]["Language_ID"] == "Telugu" for tag in places(row)), row


def test_places_are_the_73_survey_points_and_three_regions():
    listed = package("places.csv")
    registry = {item["ID"]: item for item in table("cldf/dialects.csv")}
    points = {"K": 31, "T": 31, "R": 11}  # the coast, Telangana, Rayalaseema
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
    # 39 places were visited for another volume too and keep their dialect, and the regions are those of volume 1.
    earlier = {item["Dialect_ID"] for name in ("vpk_agriculture_1974", "vpk_fisheries_1991", "vpk_arts_1997")
               for item in table(f"data/other/forms/raw_data/{name}/places.csv")}
    assert sum(item["Dialect_ID"] in earlier for item in listed if item["Point"] not in points) == 39
    assert all(item["Dialect_ID"] in earlier for item in listed if item["Point"] in points)
    used = {tag.split(":")[2] for row in rows() for tag in places(row)}
    assert used == {item["Dialect_ID"] for item in listed}


def test_a_word_has_the_places_that_the_entry_prints():
    names = {item["Point"]: item["Dialect_ID"] for item in package("places.csv")}
    for key, count in {"264-2-35-s1": 57, "241-2-34-s1": 66, "263-1-14": 44, "099-1-28": 3}.items():
        word = by_key()[key]  # bamboo, its thick lower part, a hand fan, and a word of the three regions as a whole
        assert [tag.split(":")[2] for tag in places(word)] == [names[point] for point in importer.points(entries()[key]["Villages"])]
        assert len(places(word)) == count
    # A spelling that an entry only lists has no places of its own: the source counts them with the headword.
    assert not any(places(row) for key, row in by_key().items() if re.search(r"-v\d+$", key))
    # Dashes of ranges that the scan has lost: the print has 5-10 and 21-28, and not 510 or 2128.
    assert entries()["263-1-14"]["Villages"] == "K2,3,5-10,14,31 T3-15,17,19,21-28,31 R1-10"
    # A number that no place has, or that stands without its region, gives no tag and is in the remarks.
    beyond = {"012-2-31-s4": "Rayalaseema 13", "090-1-23-s4": "Coastal Andhra 39", "132-1-34-s1": "Telangana 32",
              "206-1-25": "Rayalaseema 16"}
    assert all(f"{number} is printed, but the survey has no such number" in entries()[key]["Remarks"] for key, number in beyond.items())
    assert "stand without a region letter" in entries()["140-1-14"]["Remarks"]
    # An entry without a place says why.
    empty = [item for item in entries().values() if not item["Villages"]]
    assert len(empty) == 50 and all(item["Remarks"] for item in empty)
    assert sum(item["Remarks"] == "the print names no village" for item in empty) == 31


def test_transcription():
    with pytest.raises(ValueError):
        importer.transcribe("దోG")
    # The open vowel of the dialects, which the book marks by a bar under e, and the half nasal, which is composed in NFC.
    assert importer.transcribe("జే\u0331పు") == "jǣpu" and importer.transcribe("గె\u0331నుపు") == "gænupu"
    assert by_key()["115-1-30"][2] == "jǣpu" and by_key()["058-1-01-v2"][2] == unicodedata.normalize("NFC", "koḍa\u0303v")
    assert sum(bool(re.search("[æǣ]", row[2])) for row in rows()) == 106
    for row in rows():
        assert row[2] == importer.transcribe(row[4]), row
        assert len(re.findall("[æǣ]", row[2])) == row[4].count("\u0331"), row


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
    # A reference to a word with several senses leads to the one that it names: the lath that is the handle of a basket is
    # the fifth sense of badda.  The print has lost that number, and the fifth sense of badda names the word.
    assert by_key()["135-2-12-s4"][11] == f"{KEY}195-2-08-s5"
    assert by_key()["195-2-08-s5"][3] == by_key()["135-2-12-s4"][3]


def test_words_that_the_volume_has_no_entry_for_stand_in_the_note():
    """A synonym with an entry is found by its own row.  One without is known from this note alone."""
    outside = {item["Key"]: item["Also"] for item in entries().values() if item["Also"]}
    assert set(outside) == {"059-1-15", "086-2-24", "119-1-41", "198-2-10", "209-2-23", "235-2-25", "260-1-13-s2", "261-2-23"}
    assert all("syn. " in by_key()[key][6] for key in outside)
    assert "syn. nadaru, buḍam" in by_key()["241-2-34-s1"][6] and by_key()["264-2-35-s1"][6] == "see veduruboŋgu, p. 268"


def test_compounds_lead_to_the_words_that_they_consist_of():
    parts = {item["Entry_Key"]: item["Parts"].split("|") for item in package("compounds.csv")}
    assert len(parts) == 3527 and Counter(map(len, parts.values())) == {1: 1016, 2: 2479, 3: 32}
    known = numbers("data/dedr/dedr_new.csv") | numbers("data/cdial/cdial.csv") | numbers("data/dbia/forms.csv")
    for key, row in by_key().items():
        named = [part.removeprefix(KEY) for part in row[13].split("|") if part]
        assert named == parts.get(key, []), row
        # A word that contains a borrowed one, "with Hind. agarbattī", is a compound too, also where no part has an entry.
        assert ("compound" in labels(row)) == bool(named or row[9].startswith("with ")), row
        # A compound has no etymon of its own; with one beside its parts the build would add a rival etymology.
        assert not named or not (row[1] or row[11] or row[12]), row
        for part in named:
            number = part.removeprefix("id:")
            assert (number in donors() or number.split("-")[0] in known) if ":" in part else not by_key()[part][11], row
    word = {key: row[2] for key, row in by_key().items()}
    for key, named in {"061-1-17": ["kommu", "karra"], "004-2-14": ["aḍugu", "īne"], "105-1-41": ["cēṭa", "karra"],
                       "086-2-39": ["koḍavali"]}.items():
        assert [word[part.removeprefix(KEY)] for part in by_key()[key][13].split("|")] == named, key
    # A part without an entry of its own is named by its number: vēyu 'to put' in DEDR.
    assert by_key()["008-1-12"][13] == f"{KEY}007-2-41-s1|id:d5549"
    # A borrowed part leads to the word of the dictionary that has it: Hindi tarāzū 'scales', dānā 'grain'.
    assert by_key()["122-2-29-s1"][13].split("|")[0] == "platts1884:p0315:e015"
    assert by_key()["137-2-30"][13].split("|")[0] == "id:loan-munda-dana"
    assert sum(any(part.removeprefix("id:") in donors() for part in named) for named in parts.values()) == 88


def test_links_and_loans_are_the_accepted_candidates():
    links, loans = package("links.csv"), package("loans.csv")
    assert (len(links), len(loans)) == (1040, 375) and all(item["Same_Word"] for item in links)
    number = {item["Entry_Key"]: item["Parameter_ID"] for item in links}
    donor = {item["Entry_Key"]: item["Borrowed_From"] for item in loans if item["Borrowed_From"]}
    assert len(donor) == 246 and not set(number) & set(donor)
    accepted = {(item["Entry_Key"], item["Parameter_ID"]) for item in package("link_candidates.csv") if item["Linked"] == "yes"}
    chosen = set(number.items()) | {(key, value.removeprefix("id:")) for key, value in donor.items()}
    assert accepted <= chosen and {value for _, value in chosen - accepted} <= donors().keys()
    for key, row in by_key().items():
        # Other spellings lead to their headword and compounds to their parts; neither has a link of its own.
        assert (row[1], row[12]) == (number.get(key, ""), donor.get(key, "")), row
        assert not (row[1] or row[12]) or not (row[11] or row[13]), row
    dravidian = numbers("data/dedr/dedr_new.csv") | numbers("data/dbia/forms.csv")
    assert set(number.values()) <= dravidian
    merged = {item[key] for item in table("cldf/merges.csv") for key in list(item)[:1]}
    for value in map(lambda value: value.removeprefix("id:"), donor.values()):
        assert value in donors() or value.split("-")[0] in numbers("data/cdial/cdial.csv") and value not in merged, value
    # Bamboo, its thick end, the front rod of a winnowing fan (a horn), a lath, a hanging net and the wild date palm.
    common = {"264-2-35-s1": "d5485", "241-2-34-s1": "d4950", "060-2-13-s2": "d2115", "195-2-08-s1": "d3962",
              "018-2-06-s1": "d708", "016-1-39": "d2617"}
    assert {key: by_key()[key][1] for key in common} == common
    # Three namesakes that no sample had shown.  DEDR 3995 is 'spleen' and no board, 3620 'to hide' and no ploughshare,
    # and the vennu of a cluster of seeds is an ear of grain (2798), not a back (5488).
    assert not (number.keys() & {"197-2-23", "144-1-40-s1"}) and by_key()["197-2-23"][3].startswith("wooden board")
    assert (by_key()["270-1-13-s1"][1], by_key()["270-1-13-s2"][1]) == ("d5488", "d2798")
    # Loans of Sanskrit śikhā 'flame' and mukha 'mouth', both with the spelling of this volume.
    lent = {"284-1-22": ("seka", "id:13581"), "239-2-09": ("mokam", "id:10158")}
    assert {key: (by_key()[key][2], by_key()[key][12]) for key in lent} == lent
    # The same word has the same origin as in Gwynn's dictionary and the other volumes: a square mat, a cart screen, 'to split'.
    assert {key: by_key()[key][1] for key in ("092-2-13-s1", "143-1-18", "100-1-38")} == {
        "092-2-13-s1": "dbia138", "143-1-18": "dbia151", "100-1-38": "d2491"}


def test_every_link_names_who_made_it():
    """The sixteenth column holds the published works that support a link and then the version of Claude that worked it out
    (data/cognate-sets/README.md).  The book stands first where it prints the origin itself."""
    printed = {key for key, item in entries().items() if item["Origin"]}
    for key, row in by_key().items():
        # The dictionary itself ties a spelling to its entry, so that link names nobody.
        assert bool(row[LINK_SOURCE]) == bool(row[1] or row[12] or row[13]), row
        if not row[LINK_SOURCE]:
            continue
        cited = row[LINK_SOURCE].split(";")
        assert cited.pop() == CLAUDE and all(re.sub(r"\[.*", "", name) in bibliography() for name in cited), row
        assert (bool(cited) and cited[0] == row[7]) == (key in printed), row
        cited = cited[key in printed:]
        number = row[1] or row[12].removeprefix("id:")
        if row[13]:
            assert not cited, row
        elif number in donors():
            # The dictionary that has the borrowed word.  A list of donors can rest on a book of a third language that
            # borrowed the word too, and such a book is not named here.
            assert cited == [donors()[number]] if ":" in number else set(cited) <= set(donors()[number].split(";")), row
        elif number.startswith("dbia"):
            assert re.fullmatch(rf"dbia\[p\. \d+, no\. {number[4:]}\]", *cited), row
        else:
            work = "CDIAL[" if number[0].isdigit() else "dedr[appendix entry " if number.startswith("da") else "dedr[entry "
            assert cited == [work + number.lstrip("da") + "]"], row
    assert CLAUDE in bibliography()
    assert sum(bool(row[LINK_SOURCE]) for row in rows()) == 1040 + 246 + 3527
    # Hindi jāfrī 'lattice' has an entry in McGregor, mekh 'peg' comes from a list that quotes Platts.  This book itself says
    # that bolt is English, and the list that has the word quotes a dictionary of Adivasi Oriya, which borrowed it too.
    some = {"115-2-01": "mcgregor[p. 369, s.v. jāfrī];", "237-2-24-s1": "platts1884[p. 1104, s.v. meḵẖ];",
            "214-1-41": "VPK6-Telugu[p. 214];"}
    assert {key: by_key()[key][LINK_SOURCE] for key in some} == {key: work + CLAUDE for key, work in some.items()}


def test_inherited_words_belong_to_more_than_the_southern_branch():
    """A word that Telugu has inherited belongs to an entry that also has a word of Telugu or of a language outside South
    Dravidian I.  The build would otherwise take the reconstruction of that branch from the head of the entry."""
    languages = defaultdict(set)
    for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline="")):
        languages[row[1]].add(row[0])
    south = {"Tam", "Mal", "Kannada", "Tulu", "Kota", "Toda", "Kodagu"}
    linked = {item["Parameter_ID"] for item in package("links.csv")}
    alone = {number for number in linked if languages[number] and languages[number] <= south}
    assert alone == {"d5360"}  # vāra 'side': Gwynn's dictionary has it for Telugu
    # The entry of a compound's part names a Telugu word: irusu 'axle' is 484, while 482 is the southern ironwood.
    parts = {part.removeprefix("id:") for item in package("compounds.csv") for part in item["Parts"].split("|")}
    assert not {number for number in parts if languages[number] and "Telugu" not in languages[number]}
    assert by_key()["175-2-05"][13] == "id:d484"


def test_lenders():
    lenders = {"loan:English": 117, "loan:Hindustani": 104, "loan:Sanskrit": 42, "loan:Portuguese": 1}
    printed = {key: item["Origin"] for key, item in entries().items() if item["Origin"]}
    assert len(printed) == 448
    for key, row in by_key().items():
        named = {tag for tag in labels(row) if tag.startswith("loan:")}
        assert named <= set(lenders) and (not named or "loanword" in labels(row)), row
        assert not row[12] or "loanword" in labels(row), row
        # A donor that is only a guess, and a word of which only a part is borrowed, name no lender.
        assert not re.match("perhaps|with ", row[9]) or not named, row
        assert not row[9].startswith("with ") or "loanword" not in labels(row), row
        # The book's own words stand as they are, and what Jambu adds says so.
        assert not row[9] or row[9] == printed.get(key) or row[9].endswith("(Jambu, Claude Opus 5.6)"), row
    assert Counter(tag for row in rows() for tag in labels(row) if tag in lenders) == lenders
    assert by_key()["280-2-22"][9] == "< Engl. sitting chair"
    assert by_key()["001-1-17"][9] == "with Hind. agarbattī (Jambu, Claude Opus 5.6)"


def test_an_origin_belongs_to_the_senses_that_the_print_gives_it_to():
    """Printed before the first sense it holds for all of them; printed at the second sense, for that one alone."""
    origin = {key: row[9] for key, row in by_key().items()}
    assert origin["012-1-04-s1"] == origin["012-1-04-s2"] == "< allakam + īne"
    assert {key: origin[key] for key in ("131-2-23-s1", "131-2-23-s2", "150-1-19-s1", "150-1-19-s2")} == {
        "131-2-23-s1": "", "131-2-23-s2": "< Skt. tvak", "150-1-19-s1": "", "150-1-19-s2": "< niluvu + ani"}


def test_mistakes_that_the_review_found_stay_corrected():
    # Spellings in which both readings of the scan had a look-alike letter, and words that they had split or joined.
    spelling = {"044-1-05": "karivēpāku erakali", "105-1-41-v1": "śāṭakarra", "018-2-06-s1-v1": "vuṭṭi",
                "066-2-18-s1-v1": "krāstaḍiki", "280-2-22-v1": "siṭṭiŋgcēr", "220-2-27-v2": "mallēyu",
                "283-2-42": "sūparspeṣal", "225-2-22": "mudiveduru", "095-1-02-v1": "śiṭṭaḍgu"}
    assert {key: by_key()[key][2] for key in spelling} == spelling
    assert "095-1-02-v2" not in by_key()  # the first words of the definition, cinnaaḍugu, are no spelling
    # Synonyms that the print separates from the definition by a comma or nothing.
    assert "syn. kannu, mēdaranaruku" in by_key()["078-2-12"][6]
    assert "syn. kammakoḍavali, vēṭakoḍavali" in by_key()["086-2-39"][6]


def test_doubts_are_marked():
    flags = {key: item["Flags"] for key, item in entries().items()}
    assert Counter(flags.values()) == {"": ENTRIES - 2, "guess": 1, "edge": 1}
    for key, flag in flags.items():
        row = by_key()[key]
        assert ("uncertain" in labels(row)) == bool(flag or row[3].startswith("perhaps ")), row


def test_reference_record_and_reviewed_sample():
    reference = bibliography()[SOURCE]
    assert reference.fields["year"] == "1992" and f"{ENTRIES:,} entries, {ROWS:,} rows" in reference.fields["included"]
    assert "In copyright" in reference.fields["license"] and reference.fields["ocr"] == "Yes"
    for path in reference.fields["provenance"].split("; "):
        assert (ROOT / path).exists(), path
    # The Telugu definitions belong to the publisher and stay out of the package.
    assert not {"Definition", "Printed_Definition"} & set(package("entries.csv")[0])
    picked = sorted(random.Random(importer.SEED).sample(range(ROWS), 40))
    assert [item["Entry_Key"] for item in package("sample.csv")] == [rows()[index][10] for index in picked]
