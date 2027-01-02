"""The word table of George Hayward's letters from Gilgit and Yasin: raw_data/hayward_1871/."""

import csv
import importlib.util
import json
import re
import sys
import unicodedata
from pathlib import Path

import pytest
import yaml
from segments import Tokenizer

import compiled

ROOT = Path(__file__).parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/hayward_1871"


def load(name):
    spec = importlib.util.spec_from_file_location(f"hayward_{name}", PACKAGE / f"{name}.py")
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
    """‘shina ek’ -> the Entry_Key of Shina ‘ek’."""
    return source.key(*name.split(" ", 1))


@pytest.fixture(scope="module")
def installed():
    with (FORMS / f"{source.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


@pytest.fixture(scope="module")
def table():
    return {key(f"{line['List']} {line['Word']}"): line for line in links.read_table()}


@pytest.fixture(scope="module")
def sidecar():
    with links.SIDECAR.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_importer_reproduces_the_installed_rows(installed):
    rows, audit = source.prepare()
    summary = source.finish(source.STEM, PACKAGE, source.NAME, rows, audit, seed=1871, inputs={}, install=False)
    assert source.credited(rows) == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / f"{source.NAME}-audit.jsonl").open(encoding="utf-8")]
    assert summary["repeated_words"] == 0
    assert summary["rows_by_language"] == {"Sh": 337, "Bur": 611, "Kho": 274, "Wkh": 89, "Shgh": 89}


def test_what_a_row_holds(installed):
    # A word that stands under two English headwords, and one with a second spelling.
    that = installed[key("khowar hes")]
    assert (that[0], that[3], that[7]) == ("Kho", "he; that", "hayward1871[pp. 22, 27]")
    assert installed[key("shina wai")][6] == "Also written uey."
    # Four columns name places; Khowar and Wakhi are languages without dialects here.
    assert {row[0] for row in installed.values() if "dialect:" not in row[14]} == {"Kho", "Wkh"}
    assert installed[key("yasin jha")][14] == "pron dialect:Bur:hayward1871-yasin:Yasin"
    # A compound leads to its parts, and the link names who found it.
    fifteen = installed[key("khowar zhesh-poonj")]
    assert fifteen[13].split("|") == [key("khowar zhesh"), key("khowar poonj")] and fifteen[15] == source.CLAUDE
    assert all(bool(row[15]) == bool(row[13]) for row in installed.values())
    # One Khowar word is printed in the column of Yasin.
    assert installed[key("khowar íspa hasar")][6] == "Printed in the column of Yasin."


def test_words_follow_the_print():
    """A word is what one of its cells has, apart from capitals and commas; a corrected one quotes the print in its note."""
    def letters(text):
        # The accent of a first vowel is an apostrophe, and on two capitals it follows the letter: ’Achi, ’U′z.
        text = re.sub(r"’?([AEIOU])′|’([AEIOUi])", lambda found: (found[1] or found[2]) + "\u0301", text)
        return nfc(re.sub(r"[ ,’.–\-]", "", text).lower())

    for line in source.read_table():
        cells = [cell.split(": ", 1)[1] for cell in line["Printed"].split(" | ")]
        if found := re.search(r"Printed “([^”]*)”", line["Note"]):
            assert any(found[1] in cell for cell in cells), line
            continue
        # A cell can hold two words, and a second spelling stands in brackets.
        cells = [re.sub(r" \(.*?\)|, &c\.", "", cell).strip("()?") for cell in cells]
        assert letters(line["Form"]) in {letters(part) for cell in cells for part in (cell, *re.split(r", |\. |-", cell))}, line


@pytest.mark.parametrize("language, printed, expected", [
    # The accent is length; ee and oo are the long vowels of English.
    ("Sh", "kitáb", "kitāb"), ("Shgh", "peenz", "pīnz"), ("Kho", "poonj", "pūnj"), ("Bur", "áouting", "āutiŋ"),
    # jh is the j of Burushaski ‘I’ and the French j elsewhere; kh and gh depend on the language.
    ("Bur", "jha", "ja"), ("Kho", "jhen", "źen"), ("Bur", "khat", "kʰat"), ("Bur", "khatt", "xat"), ("Sh", "mukh", "mukʰ"),
    ("Kho", "gham", "ɣam"), ("Sh", "ghí", "gʰī"), ("Kho", "khúngr", "kʰūŋgr"),
    # u before a vowel is v, and th and dh are English sounds in two words of Wakhi and Shughni.
    ("Sh", "wai", "vai"), ("Wkh", "uez", "vez"), ("Wkh", "hath", "haθ"), ("Shgh", "kúdh", "kūð"), ("Bur", "thá", "tʰā"),
    ("Kho", "zhesh-poonj", "źeś-pūnj"), ("Bur", "galtamal eta", "galtamal eta")])
def test_spelling(language, printed, expected):
    assert spelled(language, printed) == nfc(expected)


def test_every_letter_is_known(installed):
    assert set(TOKENIZERS) == {row[0] for row in installed.values()}
    assert [row[2] for row in installed.values() if "�" in spelled(row[0], row[2])] == []


def test_sidecar_holds_the_table_of_links(sidecar):
    """Raises if a word no longer has the form or meaning of its line. A rebuild writes permanent addresses for records."""
    address = compiled.form_ids()

    def comparable(lines):
        return sorted(sorted({**line, "Etymon_ID": address.get(line["Etymon_ID"], line["Etymon_ID"])}.items()) for line in lines)

    own = links.assignments()
    words = {line["Form_ID"] for line in own}
    assert comparable(line for line in sidecar if line["Form_ID"] in words) == comparable(own)
    assert all(line["Source"].split(";")[-1] == source.CLAUDE for line in own)


def test_burushaski_words_lead_to_the_newer_dictionaries(sidecar):
    """Their links come from raw_data/burushaski_links_2026/ and stand in the same file."""
    language = {address: word[0] for address, *word in links.words(source.BOOK).values()}
    ours = [line for line in sidecar if language[line["Form_ID"]] == "Bur"]
    assert {line["Source"].startswith(links.BURUSHASKI) for line in ours} == {True}
    assert {line["Kind"] for line in ours} == {"variant", "derived", "component", "borrowed"}
    assert not any(line["Source"].startswith(links.BURUSHASKI) for line in sidecar if language[line["Form_ID"]] != "Bur")


def test_origins(table):
    def origin(name):
        line = table[key(name)]
        return line["Kind"], line["Target_Form"], line["Status"]

    assert origin("shina dúdh") == ("reflex", "dugdhá", "accepted")
    assert origin("khowar chír") == ("reflex", "kṣīrá", "accepted")
    # Wakhi and Shughni have old Iranian forms, and those no words of Indo-Aryan.
    assert origin("wakhi las") == ("reflex", "*daśa-", "accepted")
    old = {line["List"] for line in table.values() if line["Kind"] == "reflex" and line["Target_Language"] in ("PIr", "Indo-ir")}
    assert old == {"wakhi", "shughni"}
    assert not any(line["Kind"] == "reflex" and line["List"] in old and line["Target_Language"] not in ("PIr", "Indo-ir")
                   for line in table.values())
    # A Persian loan leads to Steingass's dictionary, whose key names the page that the link cites.
    persian = [line for line in table.values() if line["Target"].startswith("steingass1892:p") and " + " not in line["Target"]]
    assert len(persian) == 120 and {line["Kind"] for line in persian} == {"borrowed"}
    for line in persian:
        pages = re.fullmatch(r"steingass1892\[pp?\. (?:\d+–)?(\d+)\];" + source.CLAUDE, line["Source"])
        assert pages and int(pages[1]) == int(line["Target"].split(":")[1][1:]), line


def test_compiled_words(installed, table):
    if compiled.awaits_rebuild(source.STEM, installed):
        return
    built = compiled.by_entry_key(installed)
    assert built.keys() == installed.keys()
    assert all(row["Language_ID"] == installed[name][0] and nfc(row["Original"]) == nfc(installed[name][2])
               and nfc(row["Form"]) == spelled(installed[name][0], installed[name][2]) for name, row in built.items())
    ids = compiled.form_ids()
    for name, line in table.items():
        parents = {(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(built[name]["ID"])}
        addresses = [links.target_of(target)[0] for target in line["Target"].split(" + ")]
        assert all((ids.get(address, address), line["Kind"]) in parents for address in addresses), name
