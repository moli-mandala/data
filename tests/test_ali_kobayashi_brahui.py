import csv
import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "data/other/forms/raw_data/ali_kobayashi_brahui.py"
SPEC = importlib.util.spec_from_file_location("ali_kobayashi_brahui_extractor", SCRIPT)
brahui = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = brahui
SPEC.loader.exec_module(brahui)


def test_loan_code_parser_handles_single_and_compound_labels():
    assert brahui.split_loan_codes("n. human [F]") == ("n. human", ["F"])
    assert brahui.split_loan_codes("n. loan [AF]") == ("n. loan", ["A", "F"])
    assert brahui.split_loan_codes("n. native") == ("n. native", [])


def test_line_joining_repairs_prose_but_preserves_analysed_forms():
    assert brahui._join_parts(["a. pros-", "perous [F]"]) == "a. prosperous [F]"
    assert brahui._join_parts(["vi. (=tūl-", "ing)"]) == "vi. (=tūl-ing)"


def test_an_unexplained_loan_sign_names_no_language():
    assert brahui.split_loan_codes("n. corpse [T]") == ("n. corpse", ["T"])
    row, _ = brahui.entry_row(brahui.Entry(711, 26, "lāš", ["n. corpse [T]"]), brahui.Reading("corpse"))
    assert row[9] == "Ali and Kobayashi mark this entry [T]."


def test_word_classes_are_tags():
    assert brahui.word_class("vt. to fulfil") == ["verb", "tr"]
    assert brahui.word_class("int. adv. why") == ["interr", "adv"]
    assert brahui.word_class("(pref)without") == ["prefix"]


@pytest.mark.parametrize("definition, gloss, notes, base, form", [
    ("n. bullet", "bullet", "", "", ""),
    ("int. a. which", "which", "", "", ""),
    ("(phrase)actually", "actually", "", "", ""),
    ("take-PST.3SG (hall-ing)", "to take", "", "hall-ing", "third person singular past"),
    ("COP.NEG.PRS.3SG (ann-ing)", "to be", "", "ann-ing", "third person singular negative present"),
    ("do-PRF.3SG (=karene, kanning)", "to do", "= karene", "kanning", "third person singular perfect"),
    ("n. foot-PL; leg-PL (nat)", "foot; leg", "", "nat", "plural"),
    ("int. pron. which; which.REL", "which", "", "", "relative"),
    ("postp. instead of (GEN)", "instead of", "with the genitive", "", ""),
    ("vt. to hear; listen (bing PST.3SG)", "to hear; listen", "third person singular past: bing", "", ""),
    ("n. loss. (of life)", "loss (of life)", "", "", ""),
    ("n. TV", "TV", "", "", ""),
])
def test_a_definition_is_divided_into_meaning_notes_and_form(definition, gloss, notes, base, form):
    reading = brahui.read_definition(definition)
    assert (reading.gloss, reading.notes, reading.base, reading.form) == (gloss, notes, base, form)


def test_principal_parts_do_not_describe_the_verb_itself():
    entry = brahui.Entry(692, 58, "bin-ing", ["vt. to hear; listen (bing PST.3SG)"])
    row, _ = brahui.entry_row(entry, brahui.read_glossary([entry])[entry.key])
    assert row[14] == "verb tr"


def test_the_shared_meaning_decides_between_homonyms():
    go = brahui.Entry(696, 40, "dann-ing", ["vi. to go (Rakhshān)"])
    take = brahui.Entry(696, 39, "dann-ing", ["vt. to take"])
    form = brahui.Entry(697, 32, "de-k", ["take-PRS.3SG (dann-ing)"])
    readings = brahui.read_glossary([go, take, form])
    assert readings[form.key].parent == take.key
    assert readings[form.key].notes == "third person singular present of dann-ing"
    assert readings[go.key].gloss == "to go"


@pytest.fixture(scope="module")
def rows():
    with brahui.DEFAULT_OUTPUT.open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


def test_the_installed_glossary_is_what_the_audit_gives(tmp_path):
    outputs = tmp_path / "forms.csv", tmp_path / "audit.csv"
    brahui.write_outputs(brahui.entries_from_audit(), *outputs)
    assert outputs[0].read_bytes() == brahui.DEFAULT_OUTPUT.read_bytes()
    assert outputs[1].read_bytes() == brahui.DEFAULT_AUDIT.read_bytes()


def test_generated_brahui_glossary_is_complete_and_traceable(rows):
    with brahui.DEFAULT_AUDIT.open(encoding="utf-8", newline="") as stream:
        audit = {row["Entry_Key"]: row for row in csv.DictReader(stream)}

    assert len(audit) == 3483
    # “habakka mann-ing … to be stunned” had been cut into two articles.
    assert audit.keys() - rows.keys() == {"ali-kobayashi2024:p702:e15"}
    assert all(len(row) == brahui.RICH_COLUMNS for row in rows.values())
    assert all(row[7].startswith("ali-kobayashi2024[p. ") for row in rows.values())
    assert all(row["Definition"] for row in audit.values())
    assert {row["Printed_Page"] for row in audit.values()} == {str(page) for page in range(687, 734)}
    assert audit["ali-kobayashi2024:p687:e3"]["Form"] == "aḍḍ"
    assert audit["ali-kobayashi2024:p690:e53"]["Form"] == "baxā"
    assert sum(bool(row["Loan_Codes"]) for row in audit.values()) == 1206
    assert sum("loanword" in row[14].split() for row in rows.values()) == 1206
    assert sum(any(tag.startswith("dialect:") for tag in row[14].split()) for row in rows.values()) == 3


def test_no_label_is_left_in_a_meaning(rows):
    assert all(row[3] and row[14] for row in rows.values())
    assert not [row[3] for row in rows.values() if brahui.LABEL.match(row[3])]
    assert not [row[3] for row in rows.values() if brahui.GLOSSED.fullmatch(row[3]) or "[" in row[3]]


def test_forms_point_to_their_word(rows):
    variants = {key: row for key, row in rows.items() if row[11]}
    assert len(variants) == 86
    assert all(row[11] == row[13] in rows and not rows[row[11]][11] for row in variants.values())
    bas = rows["ali-kobayashi2024:p690:e39"]
    assert (bas[2], bas[3], rows[bas[11]][2]) == ("bas", "to come", "bann-ing")
    # *et* 'give!' has another root than tin-ing.
    give = rows["ali-kobayashi2024:p699:e21"]
    assert (give[2], give[6], give[11]) == ("et", "imperative of tin-ing", "")


def test_homonyms_stay_apart(rows):
    assert {row[3] for row in rows.values() if row[2] == "nan"} == {"night", "we"}
    assert brahui.DEFAULT_OUTPUT.with_suffix(".yaml").read_text().count("dedupe_by_entry_key: true") == 1
    # A noun beside its own adjective still leads to it, without being a variant of it.
    flower = rows["ali-kobayashi2024:p718:e72"]
    assert (flower[2], flower[3], flower[11], rows[flower[13]][3]) == ("pʰull", "flower", "", "flowery")
