"""The Telugu dialect dictionary of fishing (Māṇḍalika Vṛttipadakōśam 3): rebuild, villages, compounds, links."""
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
STEM = "20270101-donappa-vpk-fisheries"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
RAW = ROOT / "data/other/forms/raw_data/vpk_fisheries_1991"
KEY = "VPK3-Telugu:"
ENTRIES, ROWS = 10313, 12308


def load():
    """The importer of volume 1, set to this volume by import_source.py."""
    spec = importlib.util.spec_from_file_location("vpk_fisheries_import_source", RAW / "import_source.py")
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


def villages(row):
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
    assert sorted({int(item["Key"][:3]) for item in entries}) == list(range(1, 399))
    assert all(int(item["Scan"].removeprefix("n")) == int(item["Key"][:3]) + 21 for item in entries)
    audit = package("audit.csv")
    assert [item["Entry_Key"] for item in audit if item["Status"] == "installed"] == [row[10] for row in rows()]
    # Twelve words have no meaning in the source, and six headwords are lost in the scan or in the print.
    held = [item for item in audit if item["Status"] != "installed"]
    assert Counter((item["Status"], item["Reason"]) for item in held) == {
        ("not installed", "the source gives no meaning"): 12,
        ("not installed", "headword cut off in the scan"): 5,
        ("not installed", "headword not complete"): 1}


def test_rows_are_complete_and_registered():
    allowed = tags.GRAMMATICAL_TAGS | {"compound", "sound-variant", "alternate", "loanword", "uncertain"}
    registered = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    assert len(by_key()) == len(rows())
    for row in rows():
        assert len(row) == 15 and all(row[column] for column in (0, 2, 3, 4, 7, 10)) and row[0] == "Telugu", row
        assert all(unicodedata.is_normalized("NFC", field) and field == field.strip() and "�" not in field for field in row), row
        place = re.fullmatch(KEY + r"(\d{3})-[12]-\d\d[b-z]?(-k\d+)?(-s\d+)?(-v\d+)?", row[10])
        assert place and row[7] == f"VPK3-Telugu[p. {int(place[1])}]", row
        assert {tag for tag in labels(row) if not tag.startswith("loan:")} <= allowed, row
        assert len(set(row[14].split())) == len(row[14].split()), row
        assert all(registered[tag]["Language_ID"] == "Telugu" for tag in villages(row)), row


def test_villages_are_the_131_survey_points():
    places = package("places.csv")
    registry = {item["ID"]: item for item in table("cldf/dialects.csv")}
    points = {"K": 54, "T": 41, "R": 36}  # the coast, Telangana, Rayalaseema
    assert [item["Point"] for item in places] == [f"{region}{number}" for region, count in points.items() for number in range(1, count + 1)]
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
    # Nine villages were visited for volume 1 too and keep their dialect.
    farming = {item["Dialect_ID"] for item in table("data/other/forms/raw_data/vpk_agriculture_1974/places.csv")}
    assert len(farming & {item["Dialect_ID"] for item in places}) == 9
    used = {tag.split(":")[2] for row in rows() for tag in villages(row)}
    assert used == {item["Dialect_ID"] for item in places}


def test_a_word_has_the_villages_that_the_entry_prints():
    catfish = by_key()["167-2-34"]
    entry = {item["Key"]: item for item in package("entries.csv")}["167-2-34"]
    names = {item["Point"]: item["Dialect_ID"] for item in package("places.csv")}
    assert catfish[2] == "jella" and len(villages(catfish)) == 56
    assert [tag.split(":")[2] for tag in villages(catfish)] == [names[point] for point in importer.points(entry["Villages"])]
    # A spelling that an entry only lists has no villages of its own: the source counts them with the headword.
    assert not any(villages(row) for key, row in by_key().items() if re.search(r"-v\d+$", key))


def test_transcription():
    # The half nasal (arasunna) is a nasal vowel, and a bar under ē marks the open one.
    assert importer.transcribe("చువ్వదాఁవెర") == "cuvvadā̃vera" and importer.transcribe("జే̱లి") == "jǣli"
    assert {key for key, row in by_key().items() if "\u0c01" in row[4]} == {"153-2-42", "153-2-42-v1", "208-1-21-v3"}
    # A hyphen keeps apart two vowels, and a stop and h: gh would be read as the aspirate.
    assert importer.transcribe("పెద్దఏటికొంగ") == "pedda-ēṭikoŋga"
    assert by_key()["284-1-09"][2] == importer.transcribe("బకింగ్\u200cహామ్ కాలువ") == "bakiŋg-hām kāluva"
    with pytest.raises(ValueError):
        importer.transcribe("దోG")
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
    # The source often prints a comma where the definition begins. What follows is no spelling and no synonym.
    assert not any(re.search("perhaps|etc", row[2]) for row in rows())
    assert {row[2] for row in rows() if row[11] == f"{KEY}179-2-29"} >= {"tarmuḍtōpela"}


def test_compounds_lead_to_the_words_that_they_consist_of():
    parts = {item["Entry_Key"]: item["Parts"].split("|") for item in package("compounds.csv")}
    assert len(parts) == 3302 and Counter(map(len, parts.values())) == {1: 2498, 2: 804}
    numbers = {row[1] for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline=""))}
    numbers |= {row[1].split("-")[0] for row in csv.reader((ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline=""))}
    for key, row in by_key().items():
        # A compound has no etymon of its own; with one beside its parts the build would add a rival etymology.
        assert bool(row[13]) == ("compound" in labels(row) and not row[11]), row
        if not row[13]:
            continue
        assert not row[1] and not row[12], row
        named = [part.removeprefix(KEY) for part in row[13].split("|")]
        # Any other compound is one that an entry lists, and leads to the word that lists it.
        assert named == parts.get(key, named[:1])
        for part in named:
            number = part.removeprefix("id:").split("-")[0]
            assert number in numbers if part.startswith("id:") else not by_key()[part][11], row
    word = {key: row[2] for key, row in by_key().items()}
    for key, named in {"001-1-34": ["cēpa"], "208-1-05": ["dāmera", "gālam"], "390-2-28": ["sīsam", "pūsa"],
                       "263-1-29": ["kaṭṭe"], "279-1-20": ["poṭṭu"], "171-1-20": ["ṭēki"]}.items():
        assert [word[part.removeprefix(KEY)] for part in by_key()[key][13].split("|")] == named, key
    # The first part, mukku 'nose', is no entry of the volume, so it is named by its number in DEDR.
    assert by_key()["331-2-12"][13] == f"id:d5024|{KEY}214-2-21" and word["214-2-21"] == "dōne"


def test_a_compound_that_leads_back_to_itself_is_refused(tmp_path, monkeypatch):
    here = tmp_path / "package"
    copy_package(here)
    monkeypatch.setattr(importer, "HERE", here)
    lines = (here / "compounds.csv").read_text(encoding="utf-8")
    assert "\n314-2-16,170-2-27\n" in lines and "048-2-33,314-2-16\n" in lines  # ēṭimaṭṭaṭēki: maṭṭaṭēki: ṭēki 'ray'
    (here / "compounds.csv").write_text(lines.replace("\n314-2-16,170-2-27\n", "\n314-2-16,048-2-33\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="leads back to itself"):
        importer.check(*importer.build())


def test_links_and_loans_are_the_accepted_candidates():
    links, loans = package("links.csv"), package("loans.csv")
    assert (len(links), len(loans)) == (889, 264) and all(item["Same_Word"] for item in links)
    accepted = {(item["Entry_Key"], item["Parameter_ID"]) for item in package("link_candidates.csv") if item["Linked"] == "yes"}
    assert accepted == {(item["Entry_Key"], item["Parameter_ID"]) for item in links} | {
        (item["Entry_Key"], item["Borrowed_From"].removeprefix("id:")) for item in loans}
    number = {item["Entry_Key"]: item["Parameter_ID"] for item in links}
    donor = {item["Entry_Key"]: item["Borrowed_From"] for item in loans}
    assert not set(number) & set(donor)
    for key, row in by_key().items():
        # Other spellings lead to their headword and compounds to their parts; neither has a link of its own.
        assert (row[1], row[12]) == (number.get(key, ""), donor.get(key, "")), row
        assert not (row[1] or row[12]) or not (row[11] or row[13]), row
    dedr = {row[1] for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline=""))}
    assert {value for value in number.values() if re.fullmatch(r"d\d+", value)} <= dedr
    turner = {row[1].split("-")[0] for row in csv.reader((ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline=""))}
    merged = {item[key] for item in table("cldf/merges.csv") for key in list(item)[:1]}
    for value in map(lambda value: value.removeprefix("id:"), donor.values()):
        assert value in dedr or value.split("-")[0] in turner and value not in merged, value
    # Words of fishing that other Dravidian languages have too: fish, hook, net, boat and crocodile.
    common = {"158-1-32": "d1252", "118-1-36": "d1495", "365-1-35": "d5288", "238-2-42": "d3838", "347-1-41": "d4952"}
    assert {key: by_key()[key][1] for key in common} == common


def test_words_of_the_tamil_villages_are_loans():
    """In three fishing villages near the Tamil border many words are Tamil: wind, rope, star.  They come from the DEDR entry
    of the Tamil word by borrowing, not by descent."""
    lent = {item["Entry_Key"]: item["Borrowed_From"] for item in package("loans.csv") if item["Borrowed_From"].startswith("id:d")}
    assert len(lent) == 38
    assert {"081-1-12": "id:d1481", "077-2-32-s1": "id:d1254", "369-2-42": "id:d5496", "060-1-22": "id:d1094"}.items() <= lent.items()
    assert [by_key()[key][2] for key in ("081-1-12", "077-2-32-s1", "369-2-42")] == ["kāt", "kavuru", "viḍiñjiveḷḷi"]
    # The sailors' name of a wind, the rope at Ramayapatnam, and ṭēki 'ray', an older loan that the whole coast has.
    elsewhere = {"060-1-22", "077-2-32-s2", "170-2-27"}
    villages = {"vpk-tada", "vpk-pulinjeri-kuppam", "vpk-ramachandrapuram"}
    for key in lent:
        heard = set(re.findall(r"dialect:Telugu:([^: ]+)", by_key()[key][14]))
        assert heard and (heard <= villages) == (key not in elsewhere), key
    # A word that Telugu has inherited belongs to an entry that also has a word of Telugu or of a language outside the
    # southern branch.  The build would otherwise take the reconstruction of that branch from the head of the entry.
    languages = defaultdict(set)
    for row in csv.reader((ROOT / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline="")):
        languages[row[1]].add(row[0])
    south = {"Tam", "Mal", "Kannada", "Tulu", "Kota", "Toda", "Kodagu"}
    alone = {item["Parameter_ID"] for item in package("links.csv") if languages[item["Parameter_ID"]] and languages[item["Parameter_ID"]] <= south}
    assert alone == {"d5360"}  # vāra 'side, bank': Gwynn's dictionary has it for Telugu


def test_lenders():
    lenders = {"loan:English", "loan:Tamil", "loan:Urdu"}
    for row in rows():
        named = {tag for tag in labels(row) if tag.startswith("loan:")}
        assert named <= lenders and (not named or "loanword" in labels(row)), row
        assert not row[12] or "loanword" in labels(row), row
    assert Counter(tag for row in rows() for tag in labels(row) & lenders) == {"loan:Urdu": 12, "loan:Tamil": 7, "loan:English": 1}
    # A Telugu compound with a borrowed first part is no loan.
    assert by_key()["234-1-13"][9] == "nylon (Engl.) + vala" and "loanword" not in labels(by_key()["234-1-13"])


def test_mistakes_that_the_review_found_stay_corrected():
    entry = by_key()
    # Headwords that both readings of the scan had wrong in the same way: a letter below the line that is lost, p for v,
    # t for k, letters cut off at the edge of the page, and the spaces that loose type leaves inside a word.
    spelling = {"187-2-16": "tivvacuṭṭu", "263-1-29": "pulisērikaṭṭe", "180-1-33": "talapaṟṟe", "364-1-09": "vaḍukuḍubiḷḷa",
                "092-2-26": "kupputāḍu", "195-2-11": "tellamosali", "211-1-32": "duppaṭi", "005-2-03": "aṇimi",
                "151-2-28": "cīlaroyya", "293-1-11": "buggavaŋka", "092-1-20": "kutilīmūta", "361-2-09": "liŋgākāram",
                "198-1-24": "tokkuḍutōpuvala", "371-1-24": "vistrāku"}
    assert {key: entry[key][2] for key in spelling} == spelling
    listed = {item["Key"]: importer.points(item["Villages"]) for item in package("entries.csv")}
    # A dash between two village numbers that was read as a full stop, as 1 or not at all loses the villages in between.
    ranges = {"184-2-36": ("K", 15, 46), "047-2-01": ("K", 35, 39), "038-2-24": ("T", 37, 39), "161-1-05": ("K", 52, 54),
              "286-2-32": ("T", 25, 29), "196-1-35": ("R", 12, 15), "160-1-24": ("T", 20, 22), "208-1-05": ("T", 20, 23)}
    for key, (region, first, last) in ranges.items():
        assert {f"{region}{number}" for number in range(first, last + 1)} <= set(listed[key]), key
    # A 4 with a broken stroke was read as 1, and a broken 9 was lost without a trace.
    for key, village in {"169-1-23": "K54", "087-2-02": "K54", "368-2-32": "K44", "115-2-08": "K24", "201-1-15": "R34",
                         "055-2-14": "K9", "187-1-15": "K54", "233-2-36": "K38"}.items():
        assert village in listed[key], key
    # A number that is lost in the print is not guessed.
    remarks = {item["Entry_Key"].removeprefix(KEY): item["Remarks"] for item in package("audit.csv") if item["Entry_Key"]}
    assert "some village numbers cannot be read" in remarks["198-2-15"] and listed["198-2-15"] == ["K14", "K31", "K53"]


def test_fishes_are_named_as_the_source_describes_them():
    meaning = {key: row[3] for key, row in by_key().items()}
    # A fish that the source only calls one of a group is no more than that here, and a prawn has feelers.
    assert meaning["171-1-20"] == "a kind of ray" and meaning["395-1-41"].startswith("a kind of shark up to")
    assert not any("whiskers" in text for text in meaning.values())
    assert "feelers" in meaning["151-2-28"] and "barbels" in meaning["292-2-31"]
    # Latin names stand in the entries or under the plates; no other names are added.
    latin = {name for text in meaning.values() for name in re.findall(r"\(([A-Z][a-z]+ [a-z]+)\)", text)}
    assert {"Chorinemus lysan", "Ambassis nama", "Pseudeutropius atherinoides"} <= latin


def test_doubts_are_marked():
    texts = ("is cut off in the scan", "the source refers the word to itself")
    entry, flags = by_key(), {item["Key"]: item["Flags"] for item in package("entries.csv")}
    assert Counter(flags.values()) == {"": ENTRIES - 27, "guess": 16, "edge": 11}
    for key, flag in flags.items():
        row = entry[key]
        assert ("uncertain" in labels(row)) == bool(flag or row[3].startswith("perhaps ")), row
        assert any(text in row[6] for text in texts) == bool(flag), row
    assert not any("uncertain" in labels(row) for key, row in entry.items() if "-v" in key)


def test_reference_record_and_reviewed_sample():
    reference = parse_bibliography(str(ROOT / "cldf/sources.bib")).entries["VPK3-Telugu"]
    assert reference.fields["year"] == "1991" and f"{ENTRIES:,} entries, {ROWS:,} rows" in reference.fields["included"]
    assert "In copyright" in reference.fields["license"] and reference.fields["ocr"] == "Yes"
    for path in reference.fields["provenance"].split("; "):
        assert (ROOT / path).exists(), path
    # The Telugu definitions belong to the publisher and stay out of the package.
    assert not {"Definition", "Printed_Definition"} & set(package("entries.csv")[0])
    picked = sorted(random.Random(importer.SEED).sample(range(ROWS), 40))
    assert [item["Entry_Key"] for item in package("sample.csv")] == [rows()[index][10] for index in picked]
