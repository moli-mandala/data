"""Macalister's dictionary of the dialects of Jaipur State (1898): rebuild, spelling, dialects, links."""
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
from pybtex.database import parse_file as parse_bibliography
from segments.tokenizer import Tokenizer

import source_meta
import tags
from assign_form_ids import assign_ids
from make_cldf import parse_file, source_entry_dedupe_key

ROOT = Path(__file__).resolve().parents[1]
STEM = "20261231-macalister-jaipuri"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
RAW = ROOT / "data/other/forms/raw_data/macalister_jaipuri_1898"


def load(name):
    """A script of the package; import_source.py finds roman.py through the path that it sets."""
    spec = importlib.util.spec_from_file_location(f"macalister_{name}", RAW / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(module)
    sys.path[:] = path
    sys.modules.pop("roman", None)
    return module


importer, roman = load("import_source"), load("roman")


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


def entry(place):
    """The row of one printed entry: "13:39", or "14:2:2" for its second meaning."""
    page, number, *sense = place.split(":")
    key = f"macalister1898:p{page}:e{number}" + (f":sense:{sense[0]}" if sense else "")
    found = [row for row in rows() if row[10] == key]
    assert len(found) == 1, key
    return found[0]


def label(row):
    return row[14].rsplit(":", 1)[1]


def test_importer_rebuilds_the_installed_files(tmp_path, monkeypatch, capsys):
    names = {f"data/other/forms/{STEM}.csv": FORMS, f"data/other/entry_texts/{STEM}.csv": ROOT / f"data/other/entry_texts/{STEM}.csv"}
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
    here = tmp_path / "package"
    here.mkdir()
    for path in RAW.iterdir():
        if path.is_file():
            (here / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(importer, "HERE", here)
    monkeypatch.setattr(importer, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["import_source.py", "--install"])
    importer.main()
    for name, installed in names.items():
        assert (tmp_path / name).read_bytes() == installed.read_bytes()
    for name in ("audit.csv", "sample.csv", "manifest.json"):
        assert (here / name).read_bytes() == (RAW / name).read_bytes(), name
    assert json.loads(capsys.readouterr().out) == json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))


def test_every_printed_entry_is_accounted_for():
    audit = package("audit.csv")
    assert len(audit) == 1905 and len({item["Entry"] for item in audit}) == 1905
    pages = Counter(int(item["Entry"].split(":")[0]) for item in audit)
    assert sorted(pages) == list(range(1, 33))
    held = [item for item in audit if item["Status"] != "installed"]
    assert [(item["Entry"], item["Status"], item["Entry_Keys"]) for item in held] == [("6:44", "held", "")]
    # Eleven entries hold two words that are written alike, and so two rows.
    assert sum(item["Entry_Keys"].count(" ") for item in audit) == 11
    assert len(rows()) == 1915 == 1904 + 11
    assert [row[10] for row in rows()] == [key for item in audit for key in item["Entry_Keys"].split()]


def test_rows_are_complete_and_registered():
    languages = {item["ID"] for item in table("cldf/languages.csv")}
    dialects = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"uncertain", "loanword", "loan:Sanskrit", "loan:Prakrit"}
    keys = [row[10] for row in rows()]
    assert len(set(keys)) == len(keys)
    for row in rows():
        assert len(row) == 15 and all(row[column] for column in (0, 2, 3, 4, 7, 10, 14)), row
        assert all(unicodedata.is_normalized("NFC", field) and field == field.strip() and "�" not in field for field in row), row
        place = re.fullmatch(r"macalister1898:p(\d+):e(\d+)(:sense:2)?", row[10])
        assert row[7] == f"macalister1898[p. {place[1]}, entry {place[2]}]"
        assert row[0] in languages
        heard = [tag for tag in row[14].split() if tag.startswith("dialect:")]
        assert len(heard) == 1 and dialects[heard[0]]["Language_ID"] == row[0], row
        assert set(row[14].split()) - set(heard) <= allowed, row
    # A code that stands twice in the registry would move words to another language.
    codes = Counter(item["Source_Language_ID"] for item in table("cldf/dialects.csv"))
    places = [item for item in table("cldf/dialects.csv") if item["ID"].startswith("macalister-")]
    assert len(places) == 13 and all(codes[item["Source_Language_ID"]] == 1 for item in places)
    assert all(item["Quality"] == "C" and item["Latitude"] and "approximate" in item["Location"] for item in places)


def test_labels_place_a_word_in_its_dialect():
    assert Counter(map(label, rows())) == {
        "Jaipur": 1514, "Shekhawati": 113, "Dangi": 92, "Bighota": 31, "Kalimal": 30, "Torawati": 28, "Chaurasi": 25,
        "Nagarchal": 25, "Rajawati": 19, "Khairari": 18, "Dungarwara": 9, "Kathaira": 9, "Dangbhang": 2}
    # Grierson: the dialects of the east of the state are Braj, and Khairari is Mewari.
    assert Counter(row[0] for row in rows()) == {
        "dhundari_bamore": 1620, "Brj": 133, "dhundari_badagaon": 113, "mewati_akera": 31, "mewari_dholpura": 18}
    assert (entry("11:53")[0], entry("11:53")[2], label(entry("11:53"))) == ("dhundari_badagaon", "cūso", "Shekhawati")
    # A label may stand with the second meaning alone, or beside the first of two joined words.
    assert [label(entry(place)) for place in ("14:2", "14:2:2")] == ["Jaipur", "Kalimal"]
    assert [label(entry(place)) for place in ("10:10", "10:11")] == ["Kalimal", "Jaipur"]


def test_mis_keyed_words_are_read_as_printed():
    corrections = package("corrections.csv")
    assert sum(item["Part"] == "headword" and bool(item["Read"]) for item in corrections) == 91
    # DSAL keyed झ as भ्क, the first half of ऱ्य as र without a virama, and lost two headwords.
    assert not [row for row in rows() if "भ्क" in row[4]]
    assert [entry(place)[2] for place in ("14:8", "7:47", "3:26")] == ["jʰūmro", "kokryo", "hugāḍo"]
    assert [entry(place)[2] for place in ("29:33", "32:42")] == ["saglo", "hīk"]
    assert entry("10:42")[3] == "a small burrow"
    # The audit keeps DSAL's text beside the reading.
    audit = {item["Entry"]: item for item in package("audit.csv")}
    assert "भ्कूमरो" in audit["14:8"]["Text"] and audit["14:8"]["Corrections"].startswith("भ्कूमरो → झूमरो")


def test_the_meaning_holds_no_labels_or_cross_references():
    for row in rows():
        gloss = row[3]
        assert not re.search(r"[\u0900-\u097f<>=\[\]{}|]|\bvide\b|&c|--", gloss), row
        assert not re.search(r"\b(?:Shekh|Chaur|Tor[aá]|D[uú]ng|D[aá]ng|Bigho|Khair|N[aá]gar|R[aá]j[aá]|K[aá]th)\.", gloss), row
        assert not re.match(r"(?:m|f|adj|adv|conj|plu|c\. g|k\. m)\b\.", gloss), row
        assert gloss.count("(") == gloss.count(")") and not re.search(r"^[,;.) ]|[,;(]$", gloss), row
    assert entry("5:16")[3] == "wrong side of anything, also wrong morally"
    right = entry("13:39")
    assert right[2:4] == ["jīvṇū", "right"]
    # An example goes into the entry's texts, a remark into the notes.
    usage = {item["Entry_Key"]: item["Content"] for item in table(f"data/other/entry_texts/{STEM}.csv")}
    assert len(usage) == 43 and set(usage) <= {row[10] for row in rows()}
    assert usage[right[10]] == "जीवणू हात the right hand"
    turning = entry("6:27")
    assert turning[3] == "a turning on one side in bed"
    assert turning[6] == "Glossed with करवट (karvaṭ). Used with लेबो (lebo)."


def test_grammar_is_tagged():
    def grammar(place):
        return " ".join(tag for tag in entry(place)[14].split() if not tag.startswith("dialect:"))

    assert grammar("26:34") == "m noun"  # printed m., and the meaning begins "A kitten"
    assert grammar("28:46") == "verb"  # लादबो "To get"
    assert grammar("11:47") == "verb conjunct-verb"  # चुप लागबो "To have a strong desire"
    assert grammar("16:13") == "verb conjunct-verb"  # the print gives only "looking with longing desire"
    assert grammar("4:51") == ""


def test_spelling_leaves_out_the_vowels_that_are_not_spoken():
    # Macalister writes these words in roman letters himself: rúnkan, pag, chálko, bábájí.
    assert roman.romanise("रूंकण") == "rū̃kaṇ"
    assert roman.romanise("पग") == "pag"
    assert roman.romanise("चालको") == "cālko"
    assert roman.romanise("बाबाजी") == "bābājī"
    # No two silent vowels in a row, none beside a cluster except one with y, none before a nasal vowel sign.
    assert roman.romanise("भलकबो") == "bʰalakbo"
    assert roman.romanise("तपक्यो") == "tapkyo"
    assert roman.romanise("जगड्डुवाल") == "jagaḍḍuvāl"
    assert roman.romanise("संगड़ो") == "saṅgṛo"
    # The parts of a compound keep their own vowels, and l + h is no aspirate.
    assert roman.romanise("पगथली") == "pagatʰlī" and roman.romanise("पग|थली") == "pagtʰalī"
    assert roman.romanise("हल|हलावणी") == "hal-halāvṇī"
    assert roman.letters("चालको") == "cālako"
    with pytest.raises(ValueError, match="unmapped character"):
        roman.romanise("ॐ")


def test_the_sound_profile_reads_every_word():
    errors = io.StringIO()
    parsed, stats = parse_file(str(FORMS), errors, file_num=STEM)
    assert len(parsed) == 1915 and stats == {"converted": 1915, "for_conversion": 1915}
    assert not errors.getvalue()
    # Turner's numbered sections (10428-4) number their own words; these rows keep out of the way.
    assert [row.id for row in parsed] == [f"{STEM}-{number}" for number in range(1915)]
    # Nothing merges in the build, and the form stays what the importer wrote.
    meta = source_meta.load()
    assert len({(row.lang, row.param, row.form, source_entry_dedupe_key(row, meta)) for row in parsed}) == 1915
    convert = Tokenizer(str(ROOT / "conversion/cdial.txt"))
    for row, installed in zip(parsed, rows()):
        assert row.old_form == installed[2] and row.native == installed[4]
        assert "�" not in convert(unicodedata.normalize("NFD", installed[2]), column="IPA")
    by_key = {row.entry_key: row.form for row in parsed}
    assert by_key["macalister1898:p32:e25"] == "hal-halāvṇī"
    assert by_key["macalister1898:p3:e47"] == "unʰālu"  # a murmured n, as in Marwari unʰāḷo
    assert by_key["macalister1898:p4:e31"] == "ãĩ"


def test_a_corrected_or_moved_row_keeps_its_address():
    words = [{"ID": f"{STEM}-{number}", "Language_ID": row[0], "Original": row[2], "Form": row[2], "Gloss": row[3],
              "Native": row[4], "Source": row[7], "Status": "unlinked"} for number, row in enumerate(rows())]
    keys = {word["ID"]: row[10] for word, row in zip(words, rows())}
    first, registry = assign_ids(words, [], keys)
    assert len(set(first.values())) == 1915
    later = [{**word, "ID": f"new {word['ID']}", "Form": "corrected", "Gloss": "corrected"} for word in reversed(words)]
    second, _ = assign_ids(later, registry, {f"new {place}": key for place, key in keys.items()})
    assert all(second[f"new {place}"] == address for place, address in first.items())


def test_a_variant_is_another_form_of_the_same_word():
    by_key = {row[10]: row for row in rows()}
    variants = [row for row in rows() if row[11]]
    assert len(variants) == 35
    for row in variants:
        main = by_key[row[11]]
        assert main[0] == row[0] and not main[11] and not row[1] and not row[12], row
    # "vide" to a synonym gives the meaning but no such link.
    assert not any(entry(place)[11] for place in importer.SYNONYMS)
    rat = entry("12:10")
    assert rat[3] and "vide" in rat[6]
    assert [row[10] for row in rows() if row[13]] == [entry("4:10")[10]]
    assert entry("4:10")[13] == entry("4:9")[10]


def test_links_were_accepted_from_the_listed_candidates():
    links, candidates = package("links.csv"), package("link_candidates.csv")
    installed = {row[10]: row[1] or row[12].removeprefix("id:") for row in rows() if row[1] or row[12]}
    assert installed == {item["Entry_Key"]: item["Parameter_ID"] for item in links}
    assert len(links) == 149 and all(item["Same_Word"] for item in links)
    # Five were added by hand: the same word, with its meaning worded differently or another vowel or y.
    listed = {(item["Entry_Key"], item["Parameter_ID"]) for item in candidates}
    listed |= {(key, number.split("-")[0]) for key, number in listed}  # a loan takes the main number, not a section
    assert [item["Entry_Key"].removeprefix("macalister1898:") for item in links
            if (item["Entry_Key"], item["Parameter_ID"]) not in listed] == ["p3:e7", "p6:e41", "p12:e16", "p22:e8", "p28:e48"]
    turner = {row[1] for row in csv.reader((ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline=""))}
    assert {item["Parameter_ID"].split("-")[0] for item in links} <= {number.split("-")[0] for number in turner}
    assert entry("28:48")[1] == "710-2"  # lāy 'fire' is Hindi lāi, not a word for light (11129)
    # A word that fits two entries, or none closely, is only listed.
    audit = {item["Entry"]: item for item in package("audit.csv")}
    assert not entry("12:19")[1] and {"4952", "5007"} <= set(re.findall(r"\d+", audit["12:19"]["Other_Candidates"]))


def test_loans_are_not_filed_as_inherited_words():
    loans = {row[10].removeprefix("macalister1898:"): (row[2], row[12]) for row in rows() if row[12]}
    assert loans == {
        "p13:e8": ("jambū", "id:5132"), "p17:e22": ("daldar", "id:6195"), "p17:e23": ("daladdar", "id:6195"),
        "p17:e37": ("dinyar", "id:6329"), "p18:e23": ("nandī", "id:6943"), "p24:e2": ("bīnā", "id:11772"),
        "p26:e35": ("minakʰ", "id:9828"), "p29:e33": ("saglo", "id:13066")}
    links = {item["Entry_Key"]: item for item in package("links.csv")}
    for row in rows():
        lender = [tag for tag in row[14].split() if tag.startswith("loan:")]
        assert ("loanword" in row[14].split()) == bool(lender) == bool(row[12]) and not (row[1] and row[12]), row
        if link := links.get(row[10]):
            assert lender == [f"loan:{link['Borrowed_From'].rstrip('?')}"] * bool(row[12]), row
            assert bool(link["Why_Borrowed"]) == bool(row[12]), row
    # Turner says "prob. ← Pk." of the same word in Old Hindi.
    assert {"loan:Prakrit", "uncertain"} <= set(entry("17:37")[14].split())


def test_reference_record_and_reviewed_sample():
    reference = parse_bibliography(str(ROOT / "cldf/sources.bib")).entries["macalister1898"]
    assert reference.fields["year"] == "1898" and "1,915 rows" in reference.fields["included"]
    assert "with permission via the SARVA project" in reference.fields["license"]
    for path in reference.fields["provenance"].split("; "):
        assert (ROOT / path).exists(), path
    sample = package("sample.csv")
    picked = sorted(random.Random(importer.SEED).sample(range(1915), 40))
    assert [item["Entry_Key"] for item in sample] == [rows()[index][10] for index in picked]
