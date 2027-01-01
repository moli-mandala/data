"""The Telugu dialect dictionary of agriculture (Māṇḍalika Vṛttipadakōśam 1): rebuild, villages, spelling, links."""
import csv
import importlib.util
import io
import json
import random
import re
import sys
import unicodedata
from collections import Counter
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
STEM = "20261231-krishnamurti-vpk-agriculture"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
RAW = ROOT / "data/other/forms/raw_data/vpk_agriculture_1974"
ENTRIES, ROWS = 9421, 12171
# Figures stand on the other pages of the dictionary, and both scans lack four of them.
PAGES = [*range(1, 46), *range(51, 79), *range(88, 98), *range(108, 127), *range(133, 150), *range(155, 183),
         *range(185, 218), *range(225, 297), *range(303, 324)]
MISSING = [148, 187, 188, 267]


def load(name):
    """A script of the package; import_source.py finds telugu.py through the path that it sets."""
    spec = importlib.util.spec_from_file_location(f"vpk_agriculture_{name}", RAW / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(module)
    sys.path[:] = path
    sys.modules.pop("telugu", None)
    return module


importer, telugu = load("import_source"), load("telugu")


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
    return {row[10].removeprefix("VPK-Telugu:"): row for row in rows()}


def villages(row):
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


def test_every_scanned_page_has_its_entries():
    entries = package("entries.csv")
    assert len(entries) == ENTRIES and len(rows()) == ROWS
    assert sorted({int(item["Key"][:3]) for item in entries}) == [page for page in PAGES if page not in MISSING]
    # Scans that are missing or stand twice move the later pages by one leaf or two.
    scans = {int(item["Key"][:3]): int(item["Scan"].removeprefix("n")) for item in entries}
    assert (scans[1], scans[323]) == (127, 448)
    assert all(124 <= leaf - page <= 126 for page, leaf in scans.items()), scans
    # The printed index names the words of the missing pages. They are listed and not installed.
    audit = package("audit.csv")
    held = [item for item in audit if item["Status"] != "installed"]
    assert {item["Status"] for item in held} == {"not installed"} and len(held) == 151
    assert {int(item["Page"]) for item in held} == {*MISSING, 189, 266}
    assert [item["Entry_Key"] for item in audit if item["Status"] == "installed"] == [row[10] for row in rows()]


def test_rows_are_complete_and_registered():
    allowed = tags.GRAMMATICAL_TAGS | {"compound", "sound-variant", "alternate", "loanword", "uncertain", "ocr-review"}
    registered = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    assert len(by_key()) == len(rows())
    for row in rows():
        assert len(row) == 15 and all(row[column] for column in (0, 2, 3, 4, 7, 10)) and row[0] == "Telugu", row
        assert all(unicodedata.is_normalized("NFC", field) and field == field.strip() and "�" not in field for field in row), row
        place = re.fullmatch(r"VPK-Telugu:(\d{3})-[12]-\d\d[b-z]?(-k\d+)?(-s\d+)?(-v\d+)?", row[10])
        assert place and row[7] == f"VPK-Telugu[p. {int(place[1])}]", row
        assert {tag for tag in labels(row) if not tag.startswith("loan:")} <= allowed, row
        assert len(set(row[14].split())) == len(row[14].split()), row
        assert all(registered[tag]["Language_ID"] == "Telugu" for tag in villages(row)), row


def test_villages_are_the_121_survey_points():
    places = package("places.csv")
    registry = {item["ID"]: item for item in table("cldf/dialects.csv")}
    points = [item["Point"] for item in places]
    regions = {"K": 51, "R": 28, "T": 42}  # the coast, Rayalaseema, Telangana
    assert sorted(points) == sorted([*regions, *(f"{region}{number}" for region, count in regions.items() for number in range(1, count + 1))])
    decided = decisions()
    for item in places:
        site = registry[item["Dialect_ID"]]
        assert (site["Name"], site["Latitude"], site["Longitude"], site["Quality"], site["Location"]) == (
            item["Name"], item["Latitude"], item["Longitude"], item["Quality"], item["Location"])
        assert_reviewed_point(site, decided)
        assert item["Dialect_ID"] in decided
    # A code that stands twice in the registry would move words to another language.
    codes = Counter(item["Source_Language_ID"] for item in table("cldf/dialects.csv"))
    assert all(codes[registry[item["Dialect_ID"]]["Source_Language_ID"]] == 1 for item in places)
    assert Counter(item["Quality"] for item in places) == {"B": 74, "C": 50}
    # A bare letter in the table is a region that the source names without villages.
    assert importer.points("K1-3,12 T6 R") == ["K1", "K2", "K3", "K12", "T6", "R"]
    used = {tag.split(":")[2] for row in rows() for tag in villages(row)}
    assert used == {item["Dialect_ID"] for item in places}


def test_a_word_has_the_villages_that_the_entry_prints():
    plough = by_key()["058-2-06"]
    entry = {item["Key"]: item for item in package("entries.csv")}["058-2-06"]
    names = {item["Point"]: item["Dialect_ID"] for item in package("places.csv")}
    assert [tag.split(":")[2] for tag in villages(plough)] == [names[point] for point in importer.points(entry["Villages"])]
    # A spelling that an entry only lists has no villages of its own: the source counts them with the headword.
    assert not any(villages(row) for key, row in by_key().items() if re.search(r"-v\d+$", key))


def test_transcription():
    assert telugu.transcribe("ఎలినాగలి") == "elināgali"
    # A bar under e marks the open vowel.
    assert telugu.transcribe("సరె̱ద్దురాయి") == "saræddurāyi" and telugu.transcribe("గే̱దె") == "gǣde"
    # The anusvara is the nasal of the stop that follows it, and m elsewhere.
    assert [telugu.transcribe(word) for word in ("గుంటక", "అంకె", "పంజ", "కంప", "అంశం", "గనెం")] == [
        "guṇṭaka", "aŋke", "pañja", "kampa", "amśam", "ganem"]
    # Two vowels that meet where two words are joined stay apart, and a joiner has no sound.
    assert telugu.transcribe("ఉప్పరఇనాం") == "uppara-inām"
    assert telugu.transcribe("గాయ్\u200cరాన్") == "gāyrān"
    with pytest.raises(ValueError):
        telugu.transcribe("7")
    assert all(row[2] == telugu.transcribe(row[4]) for row in rows())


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
    # Nothing merges in the build, although DEDR's quotations share the citation key.
    meta = source_meta.load()
    assert len({(row.lang, row.param, row.form, source_entry_dedupe_key(row, meta)) for row in parsed}) == ROWS
    convert = Tokenizer(str(ROOT / "conversion/house.txt"))
    for row, installed in zip(parsed, rows()):
        assert row.old_form == installed[2] and row.form == installed[2] and row.native == installed[4]
        assert "�" not in convert(unicodedata.normalize("NFD", installed[2]), column="IPA"), installed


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
    variants = [row for row in rows() if row[11]]
    for row in variants:
        main = by_key()[row[11].removeprefix("VPK-Telugu:")]
        assert not main[11] and not row[1] and not row[12] and labels(row) & {"sound-variant", "alternate"}, row
    # In "బూడిద(తెగులు) ఉ. బూడిదె-" the hyphen stands for the bracketed word.
    blight = [row[2] for row in rows() if row[11] == "VPK-Telugu:195-2-38"]
    assert {"būḍide", "būḍda", "būḍdi", "būḍde"} <= set(blight)
    # Without a bracket it stands for the second part of the compound.
    assert {"būḍidegummaḍi", "būḍdigummaḍi", "būḍdegummaḍi"} <= {row[2] for row in rows() if row[11] == "VPK-Telugu:246-1-22"}


def test_sub_entries_are_compounds_of_their_headword():
    for row in rows():
        # A compound that is another spelling of an entry elsewhere has that one as its only link: with a parent
        # beside it the build would add a rival etymon.
        assert bool(row[13]) == ("compound" in labels(row) and not row[11]), row
        if row[13]:
            assert row[13].removeprefix("VPK-Telugu:") in by_key() and not row[1], row
    land = by_key()["001-1-19"]
    assert land[2] == "inām" and any(row[13] == land[10] and row[2] == "uppara-inām" for row in rows())


def test_links_are_the_accepted_candidates():
    links = {item["Entry_Key"]: item for item in package("links.csv")}
    assert all(item["Same_Word"] for item in links.values())
    listed = {(re.sub(r"-s\d+$", "", item["Entry_Key"]), item["Parameter_ID"]): item["Linked"] for item in package("link_candidates.csv")}
    assert all(links[key]["Parameter_ID"] == number for (key, number), linked in listed.items() if linked == "yes")
    # The search did not list these; they were added when the entries were read.
    assert sum((key, item["Parameter_ID"]) not in listed for key, item in links.items()) == 83
    # A decision for a word with numbered senses holds for all of them; other spellings and sub-entries carry none.
    for key, row in by_key().items():
        accepted = links.get(key) or links.get(re.sub(r"-s\d+$", "", key)) or {}
        assert row[1] == ("" if row[11] or row[13] else accepted.get("Parameter_ID", "")), row
    known = {row[1] for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline=""))}
    assert {item["Parameter_ID"] for item in links.values() if re.fullmatch(r"d\d+", item["Parameter_ID"])} <= known


def test_words_that_dedr_quotes_from_this_book_have_its_etymon():
    def bare(form):
        return re.sub(r"[\u0300-\u036f\s-]", "", unicodedata.normalize("NFD", form.lower()))

    linked = {}
    for row in rows():
        if row[1]:
            linked.setdefault(row[1], set()).add(bare(row[2]))
    for row in rows():
        if row[11] and (number := by_key()[row[11].removeprefix("VPK-Telugu:")][1]):
            linked[number].add(bare(row[2]))
    quoted = [row for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline=""))
              if row[0] == "Telugu" and "VPK" in " ".join(row)]
    assert len(quoted) == 148
    # DEDR's amaḍa-kāya is a bitter cucumber, and the volume's a weed with blue flowers. neriyu 'to become grey' is not
    # in the volume, and āradoṇḍa is printed under doṇḍa.
    assert [(row[1], row[2]) for row in quoted if row[1] not in linked] == [
        ("d389", "āmaḍa-kāya"), ("d389", "amaḍa-kāya"), ("d3500", "āradoṇḍa"), ("d3609", "neriyu")]


def test_mistakes_that_the_review_found_stay_corrected():
    entry = by_key()
    meaning = {key: row[3] for key, row in entry.items()}
    # About 1,500 words have no definition and take the meaning of the word that they refer to, so one misread letter
    # in a reference gives a wrong meaning without an error.
    assert meaning["014-2-26"].startswith("soil with much fine gravel")
    assert meaning["145-2-29"] == meaning["145-2-34"] == "watch platform raised on posts in a field"
    assert meaning["243-1-04"].startswith("bottle gourd") and meaning["284-1-27"].startswith("clog: heavy piece of wood")
    assert meaning["113-1-08"].startswith("yoke pin")
    # Compounds that follow a comma or a semicolon ("-gutta; -vāram") are words of their own; the index has them.
    for key in ("013-2-41b", "013-2-41c", "014-1-09b", "019-1-23d", "067-2-14b", "109-2-35b", "113-1-09"):
        assert entry[key][13] and meaning[key], key
    # A spelling belongs to the sense that it is printed with.
    assert entry["061-1-31"][11] == "VPK-Telugu:061-1-25-s2"
    # A misread word of a definition (tīpi 'sweet' as līsi, jāneḍu 'span' as tāneḍu), the meaning of the next
    # entry (white ears for black ears), and a word that was misunderstood (malugu, the loins and not the hump).
    assert "very sweet fruit" in meaning["262-1-22"] and "a span behind the navel" in meaning["270-2-31"]
    assert "black ears" in meaning["158-1-05"]
    assert all("loins" in meaning[key] and "hump" not in meaning[key] for key in ("268-1-33", "270-2-20", "272-1-01", "276-1-02"))
    # Words that were misread alike on the page and in the index. The order of the alphabet showed them: lost letters
    # below the line (meṭṭu, vaṭṭigorru), s for n (sorakākara), a for ā, and two misprints of the page (aḍapa, suñcu).
    spelling = {"042-1-36": "meṭṭu", "077-1-04": "vaṭṭigorru", "133-1-14": "aḍapa", "229-1-06": "pasupugoṭṭālu",
                "229-1-25": "kāśīpicōḍī", "245-1-08": "sorakākara", "250-2-21": "bārudōsa", "264-1-25": "dēśavāḷīsantra",
                "271-1-40": "gōcīrika", "288-2-28": "suñcu", "320-1-25": "ārdum"}
    assert {key: entry[key][2] for key in spelling} == spelling
    # Village numbers that were left out when a line was typed again by hand.
    listed = {item["Key"]: importer.points(item["Villages"]) for item in package("entries.csv")}
    assert listed["003-1-44"] == ["K29", "T1", "T10", "T18", "R25"]
    assert {"K1", "K8", "K38", "K49"} <= set(listed["003-2-04"]) and "K42" in listed["015-1-11"]
    assert {"T38", "T39", "T40", "T42"} <= set(listed["289-1-27"])
    # The end of a list on a line of its own, such as "19)." or "1, 4)." at the head of a column, was not read.
    ends = {"010-2-42": "T38", "018-2-43": "T4", "069-1-33-s2": "R25", "096-2-38": "K19", "122-1-43": "T",
            "167-2-43": "K29", "212-1-42": "R28", "215-2-41": "T36", "268-1-41": "R1", "270-2-43": "R1"}
    assert all(village in listed[key] for key, village in ends.items())
    # A dash between two village numbers was read as a full stop, so "7-29" lost the 21 villages in between.
    ranges = {"020-2-25": ("T", 7, 29), "064-1-19": ("K", 48, 50), "094-1-19": ("K", 9, 26), "137-2-41": ("K", 37, 51),
              "203-2-14": ("T", 19, 33), "240-2-02": ("T", 9, 11), "246-2-31": ("T", 35, 37), "055-2-26": ("K", 16, 22),
              "240-2-24": ("K", 20, 22), "318-1-26": ("T", 30, 32), "201-2-12": ("K", 33, 36)}
    for key, (region, first, last) in ranges.items():
        assert {f"{region}{number}" for number in range(first, last + 1)} <= set(listed[key]), key
    # The first line of a column that lost its left half under a curved rule, a digit that only one scan shows, and
    # digits that were misread alike in both (36 as 30, 33 as 38).
    assert set(listed["246-2-42"]) >= {"R2", "R3", "R7", "R8", "R9", "R14", "R18", "R19", "R23", "R28"}
    assert listed["011-1-37"][-6:] == ["T19", "T21", "T24", "T26", "T27", "T28"]
    assert [point for point in listed["254-2-34"] if point[0] == "T"] == ["T1", "T36", "T37", "T38"]
    assert listed["159-1-14"] == ["K29", "K33", "K39", "K41"]
    # A meaning that was shared by entries of similar definition and said more than this one does, or something else.
    for key, wrong in {"303-1-07": "winnowing", "191-2-03": "horse gram", "051-1-27": "handle", "005-2-35": "leaf",
                       "203-1-03": "pointed", "291-2-25": "shoulder"}.items():
        assert wrong not in meaning[key], key
    assert "citrus" in meaning["194-1-38"] and "watchman" in meaning["002-1-12"]
    # The source says of these crop diseases that something may cause them (kāvaccu).
    for key in ("186-1-24", "186-2-01", "190-1-30", "192-1-28", "193-2-36", "194-2-05", "196-2-13", "198-1-28"):
        assert "perhaps" in meaning[key], key
    # A list that runs into the cut or torn edge of a page says so, and a digit that is lost there is not guessed.
    remarks = {item["Entry_Key"][11:]: item["Remarks"] for item in package("audit.csv") if item["Entry_Key"]}
    assert sum("part of the village numbers cut off" in text for text in remarks.values()) == 27
    for key in ("008-2-27", "110-1-13", "110-1-22", "161-1-17", "289-1-05", "289-1-21", "289-1-27"):
        assert "part of the village numbers cut off" in remarks[key], key
    assert listed["110-1-22"] == ["T29"] and listed["289-1-21"] == ["K48"]
    for key in ("138-1-36", "161-1-12", "289-1-34"):
        assert not listed[key] and "village numbers cut off in the scans" in remarks[key], key


def test_loans():
    lenders = {"loan:Hindustani", "loan:English", "loan:Kannada", "loan:Marathi", "loan:Oriya", "loan:Tamil", "loan:Sanskrit"}
    turner = {row[1].split("-")[0] for row in csv.reader((ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline=""))}
    merged = {item[key] for item in table("cldf/merges.csv") for key in list(item)[:1]}
    for row in rows():
        named = {tag for tag in labels(row) if tag.startswith("loan:")}
        assert named <= lenders and (not named or "loanword" in labels(row)), row
        if row[12]:
            number = row[12].removeprefix("id:")
            assert "loanword" in labels(row) and not row[1] and number in turner and number not in merged, row
    # "< Hind. inām" names the lender; "< iruku + kanta" is a compound.
    assert "loan:Hindustani" in labels(by_key()["001-1-19"])
    statement = re.compile(r"^(?:< ?)?(?:Hind|Engl|Kannada|Tamil|Marathi|Oriya|Skt)\b")
    assert all(any(tag.startswith("loan:") for tag in labels(row)) for row in rows() if statement.match(row[9]))


def test_doubts_of_the_source_and_of_the_scan_are_marked():
    def doubtful(row):
        return row[3].startswith("perhaps ") or any(
            text in row[6] for text in ("marked “?” in the source", "cut off in the scans", "weakly printed"))

    assert all("uncertain" in labels(row) for row in rows() if doubtful(row))
    assert all(doubtful(row) or "-v" not in row[10] for row in rows() if "uncertain" in labels(row))
    entry = by_key()
    flags = {item["Key"]: item["Flags"].split() for item in package("entries.csv")}
    for key, found in flags.items():
        assert ("uncertain" in labels(entry[key])) == bool(found or entry[key][3].startswith("perhaps ")), key
        # A meaning takes its doubt along to the spellings that the entry lists.
        assert "meaning" not in found or all(doubtful(row) for place, row in entry.items() if re.fullmatch(rf"{key}-v\d+", place)), key
    # The recogniser dropped many question marks in both scans. They were found again by their shape: before the
    # meaning, a synonym, a reference, the origin and a plant's Latin name.
    for key in ("005-2-38", "010-2-37", "229-1-14", "231-1-37", "259-2-01", "269-2-20"):
        assert "marked “?” in the source" in entry[key][6], key
    assert "see perhaps mōkālu, p. 178" in entry["158-1-29"][6] and "syn. perhaps kāṇḍrēgu" in entry["165-2-39"][6]
    assert entry["149-2-30"][9] == "perhaps < cemire" and "perhaps Gardenia gummifera" in entry["257-2-16"][3]
    # Names of cattle diseases that the source does not give.
    assert not any(re.search("anthrax|rinderpest", row[3]) for row in rows())


def test_reference_record_and_reviewed_sample():
    reference = parse_bibliography(str(ROOT / "cldf/sources.bib")).entries["VPK-Telugu"]
    assert reference.fields["year"] == "1974" and f"{ROWS:,} rows" in reference.fields["included"]
    assert "In copyright" in reference.fields["license"] and reference.fields["ocr"] == "Yes"
    for path in reference.fields["provenance"].split("; "):
        assert (ROOT / path).exists(), path
    # The Telugu definitions belong to the publisher and stay out of the package.
    assert not {"Definition", "Printed_Definition"} & set(package("entries.csv")[0])
    sample = package("sample.csv")
    picked = sorted(random.Random(importer.SEED).sample(range(ROWS), 40))
    assert [item["Entry_Key"] for item in sample] == [rows()[index][10] for index in picked]
