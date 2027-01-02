"""The nine vocabularies of Biddulph's book beside the Burushaski one: raw_data/biddulph_hindukush_1880/."""

import csv
import importlib.util
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
import yaml
from segments import Tokenizer

import compiled

ROOT = Path(__file__).parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/biddulph_hindukush_1880"


def load(name):
    spec = importlib.util.spec_from_file_location(f"biddulph_hindukush_{name}", PACKAGE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    before = sys.modules.pop("import_source", None)
    spec.loader.exec_module(module)
    sys.modules.pop("import_source", None)
    if before:
        sys.modules["import_source"] = before
    return module


source, links = load("import_source"), load("build_links")
SETTINGS = yaml.safe_load((FORMS / f"{source.STEM}.yaml").read_text(encoding="utf-8"))["defaults"]
TOKENIZERS = {language: Tokenizer(str(ROOT / f"conversion/{rule['profile']}.txt"))
              for rule in SETTINGS["transcription"] for language in rule["languages"]}


def nfc(text):
    return unicodedata.normalize("NFC", text)


def spelled(language, form):
    """A form as the site shows it."""
    return nfc(TOKENIZERS[language](nfc(form), column="IPA").replace(" ", "").replace("#", " "))


def key(name):
    """‘Sh ek’ -> the Entry_Key of Shina ‘ek’."""
    return source.key(*name.split(" ", 1))


@pytest.fixture(scope="module")
def installed():
    with (FORMS / f"{source.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


@pytest.fixture(scope="module")
def table():
    return {key(f"{line['Language']} {line['Word']}"): line for line in links.read_table()}


def test_importer_reproduces_the_installed_rows(installed):
    rows, audit = source.prepare()
    summary = source.finish(source.STEM, PACKAGE, source.NAME, rows, audit, seed=1880, inputs={}, install=False)
    assert source.credited(rows) == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / f"{source.NAME}-audit.jsonl").open(encoding="utf-8")]
    assert summary["repeated_words"] == 0
    assert summary["rows_by_language"] == {"Sh": 698, "Chil": 245, "Tor": 568, "Bshk": 337, "Gowro": 349, "Gaw": 173,
                                           "Kho": 648, "Kt": 336, "Yid": 590}


def test_what_a_row_holds(installed):
    # A word that stands under several English headwords, with its gender and feminine.
    good = installed[key("Sh mishtùṇ")]
    assert (good[3], good[6], good[7]) == ("good; very well", "Feminine: mishti.", "biddulph1880[pp. liv, lxii]")
    assert good[14] == "adj adv m dialect:Sh:biddulph1880-gilgit:Gilgit"
    # Only Shina has a place; the other lists are of a whole language.
    assert all(("dialect:" in row[14]) == (row[0] == "Sh") for row in installed.values())
    # A pronoun has its cases in the note.
    assert installed[key("Tor tiyah")][6].startswith("Singular: genitive tissah, dative tesské, accusative tess")
    # A phrase leads to its parts, and the link names who found it.
    music = installed[key("Tor dunduk-o-bîshi")]
    assert music[13].split("|") == [key("Tor dunduk"), key("Tor bîsh:1")] and music[15] == source.CLAUDE
    assert all(bool(row[15]) == bool(row[11] or row[13]) for row in installed.values())


@pytest.mark.parametrize("language, printed, expected", [
    # u is the vowel of “gun”, ù that of “full”, oo is long; final h is silent, ṇ makes the vowel nasal.
    ("Sh", "durrung", "daraŋ"), ("Sh", "mùkh", "mukʰ"), ("Sh", "mishtùṇ", "miśtũ"), ("Sh", "aghai", "aɣai"),
    # The Shina group has kʰ and gʰ, but x and ɣ in loans; the others have x and ɣ, but gʰ in Torwali ‘horse’.
    ("Chil", "gho", "gʰo"), ("Chil", "pêghul", "pēɣal"), ("Gowro", "khatâr", "kʰatār"), ("Gowro", "khùshâl", "xuśāl"),
    ("Tor", "gho", "gʰo"), ("Tor", "bogho", "boɣo"), ("Kho", "khiyâl", "xiyāl"), ("Yid", "lùghdoh", "luɣdo"),
    # lh is the voiceless l of Kalami and Gawar-Bati, thr the th of English in one Kati word.
    ("Bshk", "lulh", "laɬ"), ("Gaw", "gulh", "gaɬ"), ("Kt", "pùthr", "puθr"),
    ("Kho", "mihter", "mihter"), ("Kt", "j̣î", "źī"), ("Tor", "dunduk-o-bîshi", "dandak-o-bīśi")])
def test_spelling(language, printed, expected):
    assert spelled(language, printed) == nfc(expected)


def test_every_letter_is_known(installed):
    assert set(TOKENIZERS) == {row[0] for row in installed.values()}
    assert [row[2] for row in installed.values() if "�" in spelled(row[0], row[2])] == []


def test_sidecar_holds_the_table_of_links():
    """Raises if a word no longer has the form or meaning of its line. A rebuild writes permanent addresses for records."""
    address = compiled.form_ids()

    def comparable(lines):
        return sorted(sorted({**line, "Etymon_ID": address.get(line["Etymon_ID"], line["Etymon_ID"])}.items()) for line in lines)

    with links.SIDECAR.open(encoding="utf-8", newline="") as stream:
        sidecar = list(csv.DictReader(stream))
    own = links.assignments()
    words = {line["Form_ID"] for line in own}
    assert comparable(line for line in sidecar if line["Form_ID"] in words) == comparable(own)
    # Turner names Biddulph as the source of 45 of the words, so their entry is Turner's own statement.
    turner = [line for line in own if not line["Source"].endswith(source.CLAUDE)]
    assert len({line["Form_ID"] for line in turner}) == 45
    assert all(line["Source"] == f"CDIAL[{line['Etymon_ID']}]" for line in turner)


def test_origins(table):
    def origin(name):
        line = table[key(name)]
        return line["Kind"], line["Target_Form"], line["Status"]

    # The same word in several languages has one entry, and a loan the word that it was borrowed from.
    assert {table[key(name)]["Target"] for name in ("Chil gho", "Tor gho", "Gowro gho", "Gaw ghorah")} == {"4516"}
    assert origin("Kho mihter") == ("borrowed", "mihtar", "accepted")
    # Kati has entries of Turner's, or else an old form of Nuristani alone; Yidgha has old Iranian forms.
    assert origin("Kt pùthr") == ("reflex", "putrá", "accepted") and table[key("Kt j̣î")]["Target_Language"] == "PNur"
    assert {line["Target_Language"] for name, line in table.items() if line["Kind"] == "reflex"
            and name.startswith(key("Yid "))} == {"PIr", "Indo-ir"}
    # The words for ‘short’ with *a* have a set of their own beside Turner's *khuṭṭa.
    assert origin("Gowro katoṇ") == ("reflex", "kʰaṭṭana", "accepted") and origin("Sh kùto") == ("reflex", "*khuṭṭa", "accepted")
    # Where one of Jambu's own sets gets another head, the table has to follow.
    assert not [line["Word"] for line in table.values() if line["Target"].startswith("j") and links.changed(line)]
    # Old forms of one branch have no words of another.
    assert {line["Language"] for line in table.values() if line["Kind"] == "reflex" and line["Target_Language"] in ("PIr", "Indo-ir")} == {"Yid"}


def test_compiled_words(installed, table):
    if compiled.awaits_rebuild(source.STEM, installed):
        return
    built = compiled.by_entry_key(installed)
    assert built.keys() == installed.keys()
    assert all(row["Language_ID"] == installed[name][0] and nfc(row["Original"]) == nfc(installed[name][2])
               and nfc(row["Form"]) == spelled(installed[name][0], installed[name][2]) for name, row in built.items())
    ids = compiled.form_ids()
    for name, line in table.items():
        links_now, targets = compiled.links_of(built[name]["ID"]), line["Target"].split(" + ")
        if line["Language"] == "Kt":
            # nuristani_origins.py says afterwards which Kati words are inherited, and leads those to Proto-Indo-Iranian.
            assert len([link for link in links_now if link["Rank"] == "1"]) >= len(targets), name
        else:
            parents = {(link["Parent_ID"], link["Kind"]) for link in links_now}
            assert all((ids.get(target, target), line["Kind"]) in parents for target in targets), name
