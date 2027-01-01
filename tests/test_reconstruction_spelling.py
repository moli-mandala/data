"""One spelling for the reconstructions of each family: reconstruction_spelling.py."""

import csv
import re
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reconstruction_spelling as spelling  # noqa: E402

STAROSTIN = "merriam2026dravidiandb[record 8, DEDR 7];starostin2006dravidian"
MERRIAM = "merriam2026dravidiandb[record 1206, DEDR 1126]"
KRISHNAMURTI = "krishnamurti"
OWN = "jambu2026dravidian"


def respelled(form, language, source="", status="", head="", parent=None, original=""):
    row = {"ID": "x", "Language_ID": language, "Form": form, "Original": original, "Source": source, "Status": status}
    rows, parents = [row], {}
    if parent:
        rows.append({"ID": "p", "Language_ID": "Indo-ir", "Form": parent, "Original": "", "Source": "", "Status": "entry"})
        parents["x"] = "p"
    spelling.respell(rows, parents, {"x": head} if head else {})
    return row["Form"], row["Original"]


@pytest.mark.parametrize("before, after", [
    ("*agál-", "*akal-"),  # as Krishnamurti has it
    ("*ak-", "*akk-"),
    ("*bog-", "*pok-"),
    ("*kaɣ-", "*kak-"),
    ("*k̂er_-", "*keṯ-"),
    ("*ńēsir-", "*ñēcir-"),
    ("*majṭ-", "*mayṭṭ-"),
    ("*ǯī̆nṭ- (?)", "*cī̆ṇṭṭ- (?)"),
    ("*bonḍ-k-", "*poṇṭ-k-"),  # no double stop beside another one
    ("*vistar-", "*victar-"),
    ("*manḍ- (caus.*maṭ-)", "*maṇṭ- (caus.*maṭṭ-)"),
    ("*Tok-", "*Tokk-"),  # a capital stands for a class of sounds
])
def test_starostins_proto_dravidian_is_written_in_krishnamurtis_system(before, after):
    assert respelled(before, "PDr", STAROSTIN) == (after, before)
    assert respelled(before, "PDr", "dedr[entry 7];" + STAROSTIN, "entry", "merriam-pdr")[0] == after


def test_a_form_that_is_not_starostins_keeps_its_sounds():
    for source, status, head in ((KRISHNAMURTI, "", ""), (OWN, "", ""), ("dedr[entry 7];" + STAROSTIN, "entry", "jambu-own"),
                                 ("dedr[entry 7];" + STAROSTIN, "entry", "krishnamurti-pfeiffer")):
        assert respelled("*akal-", "PDr", source, status, head) == ("*akal-", "")
    # his forms for the branches change their letters only
    assert respelled("*ed_- (*-r_-)", "PSTDr", STAROSTIN)[0] == "*eḏ- (*-ṟ-)"
    assert respelled("*aǯǯa(i)", "PSTDr", STAROSTIN)[0] == "*ajja(i)"
    assert respelled("*agád-", "PSD1", STAROSTIN) == ("*agád-", "")
    # a cited word that stands at the head of an entry is no reconstruction
    assert respelled("agacu", "PDr", "dedr[entry 2]", "entry", "dedr-reflex") == ("agacu", "")


def test_merriam_and_fuls_own_forms():
    # like Starostin's ...
    assert respelled("*kac-", "PDr", MERRIAM)[0] == "*kacc-"
    # ... but not where Tamil or Malayalam shows that the voiceless stop is the single one, or where it is double already
    for form in ("*kaṭi (-v-, -nt-)", "*ūtu (ūti-)", "*ēkuka", "*koppaḷi (-pp-, -tt-)", "*tattaram"):
        assert respelled(form, "PDr", MERRIAM) == (form, "")
    # and their j may be the affricate
    assert respelled("*gījuga", "PDr", MERRIAM)[0] == "*kīcuka"
    assert respelled("*kal-(aj-)", "PDr", MERRIAM)[0] == "*kal-(ay-)"


def test_remarks_inside_a_form_stay():
    assert respelled("*kuynd- (kuyndi-) (Mercara and Virajpet dial.)", "PSD1", STAROSTIN)[1] == ""
    assert respelled("*tol (obl. *toǯ-)", "PSD2", STAROSTIN)[0] == "*tol (obl. *toj-)"


@pytest.mark.parametrize("language, source, parent, before, after", [
    ("Indo-ir", "", None, "*mr̥tás", "*mr̩tás"),
    ("Indo-Aryan", "CDIAL", None, "√ghr̥", "√gʰr̩"),
    ("Indo-Aryan", "CDIAL", None, "√laṅgh", "√laŋgʰ"),
    ("Indo-Aryan", "CDIAL", None, "*bhanna", "*bʰanna"),
    ("PIr", "novak2013esija", None, "*u̯ai̯-", "*way-"),
    ("PIr", "cheung2007ediv[p. 1]", "*ćak-", "*sak", "*śak-"),
    ("PIr", "cheung2007ediv[p. 1]", "*sad-", "*sad", "*sad-"),
    ("PIr", "cheung2007ediv[p. 1]", None, "*staH", "*staH-"),
    ("PNur", "strand", None, "*aṁṭa", "*aṇṭa"),
    ("PKher", "munda1968", None, "*ɖaɽe", "*ḍaṛe"),
])
def test_the_other_families(language, source, parent, before, after):
    after = unicodedata.normalize("NFC", after)
    assert respelled(before, language, source, parent=parent) == (after, before)


def test_the_book_s_spelling_is_kept():
    assert respelled("*agal-", "PDr", STAROSTIN, original="agal")[1] == "agal"


def test_both_builds_run_the_step_once_ids_are_assigned():
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    at = [number for number, line in enumerate(lines) if line.strip() == "$(PY) assign_form_ids.py"]
    assert len(at) == 2
    assert all(lines[number + 1].strip() == "$(PY) reconstruction_spelling.py" for number in at)


def test_the_tables_have_one_spelling():
    with spelling.FORMS.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["Language_ID"] in spelling.RECONSTRUCTED]
    if not spelling.is_respelled(rows):
        pytest.skip("these tables were built before the step existed")
    signs = {"PDr": "ǯ|ń|[rdt]_|n_|\\*\\*", "Indo-ir": "r̥", "Indo-Aryan": "r̥|ṅ", "PIr": "[ui]̯|ϑ|r̥", "PKher": "[ʈɖɽɳɲɟɡ]"}
    signs |= dict.fromkeys(spelling.BRANCHES, signs["PDr"])
    left = [row["Form"] for row in rows if (row["Language_ID"] != "PDr" or "*" in row["Form"]) and re.search(
        unicodedata.normalize("NFD", signs.get(row["Language_ID"], "$^")), unicodedata.normalize("NFD", row["Form"]))]
    assert left == []
    # nothing is lost: a respelled form has the one of the book beside it
    book = {row["ID"]: row["Original"] for row in rows}
    assert book["d8"] == "*agál-"
