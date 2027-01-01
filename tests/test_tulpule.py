import csv
import importlib.util
import re
import sys
from pathlib import Path

import link_refs


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "data/other/forms/raw_data/tulpule.py"
SPEC = importlib.util.spec_from_file_location("tulpule_importer", SCRIPT)
tulpule = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = tulpule
SPEC.loader.exec_module(tulpule)


SAMPLE = """
<div class="px-4"><hw><b>गाणेंवाणें</b> <b>gāṇēṃvāṇēm</b></hw>
n. [Sk. gāyana-varṇana] <d>गायन आणि वर्णन;</d> singing and praise.
<d>ठाकिती तें गाणांवाणां</d> Jñā. 18.1517</div>
<div class="px-4"><hw><b>गाणा</b> <b>gāṇā</b></hw>
m. [Sk. gāyana/cf. gāṇa] <d>गायक;</d> a singer. <d>गाणे रायातें</d> LU. 173</div>
<div class="px-4"><head><d>अ</d></head><hw><b>अ</b> <b>a</b></hw> prefix [Sk.] <b>1</b>
(<d>अभाववाचक</d>); (a negative). <d>अलणवाह</d> SI. 1;
<b>2</b> (<d>आधिक्यवाचक</d>); (an excessive.) <d>अप्राशे</d> SI. 2</div>
<div><hw><b>कुटिल</b> <b>kuṭila</b>, <b>कुटिळ</b> <b>kuṭiḷa</b></hw>
[Sk. kuṭila] <b>1</b> adj. <d>हीन;</d> evil. <d>example</d> SV. 59;
<b>2</b> n. <d>पाप;</d> evil; sin. <d>example</d> JñāGā. 292</div>
"""


def test_parses_headword_grammar_etymology_and_english_definitions():
    rows = tulpule.parse_page(200, SAMPLE)
    assert rows[0].forms == (("गाणेंवाणें", "gāṇēṁvāṇēṁ"),)
    assert rows[0].grammar == "n."
    assert rows[0].tags == "n noun"
    assert rows[0].etymology == "Sk. gāyana-varṇana"
    assert rows[0].gloss == "singing and praise."
    assert rows[2].tags == "prefix"
    assert rows[2].gloss == "a negative.; an excessive."
    assert rows[3].forms == (("कुटिल", "kuṭila"), ("कुटिळ", "kuṭiḷa"))
    assert rows[3].tags == "n adj noun"
    assert rows[3].gloss == "evil.; evil; sin."


def test_primary_sanskrit_match_is_strict_and_cf_is_not_promoted():
    index = {
        tulpule.normalize_match("gāyana"): [("4136", "gāyana")],
        tulpule.normalize_match("gāṇa"): [("999", "gāṇa")],
        tulpule.normalize_match("gāyana-varṇana"): [("x", "gāyana-varṇana")],
    }
    compound, simple, _ = tulpule.parse_page(200, SAMPLE)[:3]
    assert tulpule.match_etymon(simple, index) == ("4136", ["gāyana"], "matched")
    assert tulpule.match_etymon(compound, index) == ("x", ["gāyana-varṇana"], "matched")


def test_additional_source_grammar_labels_are_canonicalized():
    assert tulpule.grammatical_tags("postpos. of dat.") == "postp dat"
    assert tulpule.grammatical_tags("ind. interrog.") == "indecl interr"
    assert tulpule.grammatical_tags("postpost.") == "postp"


def test_ambiguous_jambu_heads_are_not_ingested():
    entry = tulpule.parse_page(200, SAMPLE)[1]
    key = tulpule.normalize_match("gāyana")
    assert tulpule.match_etymon(entry, {key: [("1", "gāyana"), ("2", "gā́yana")]})[2] == "ambiguous"


def test_build_emits_rich_source_keyed_rows(tmp_path):
    entry = tulpule.parse_page(200, SAMPLE)[1]
    output, audit = tmp_path / "forms.csv", tmp_path / "audit.csv"
    index = {tulpule.normalize_match("gāyana"): [("4136", "gāyana")]}
    counts = tulpule.build([entry], output, audit, index=index)
    row = next(csv.reader(output.open(encoding="utf-8")))
    assert counts == {"matched": 1}
    assert len(row) == 15
    assert row[:5] == ["OM", "4136", "gāṇā", "a singer.", "गाणा"]
    assert row[7] == "tulpule1999[p. 200, entry 2]"
    assert row[9] == "Sk. gāyana/cf. gāṇa"
    assert row[10] == "tulpule:p200:e2:v1"
    assert row[14] == "m noun"


def entry(page, ordinal, forms, etymology, tags="m noun"):
    return tulpule.Entry(page, ordinal, forms, "", tags, etymology, "x")


def build(tmp_path, entries, index):
    output = tmp_path / "forms.csv"
    tulpule.build(entries, output, tmp_path / "audit.csv", index=index)
    return list(csv.reader(output.open(encoding="utf-8")))


def test_a_word_goes_to_the_homonym_that_has_its_meaning(tmp_path):
    # Turner has pravāla 'young shoot' under 8800 and pravāla 'coral' under 8794 pravāḍa
    index = {"pravāla": [("8800", "pravāla¹")], "ādhi": [("1167", "ādhí")]}
    rows = build(tmp_path, [
        entry(415, 8, (("पवळ", "pavaḷa"),), "Sk. pravāla"),
        entry(415, 9, (("पवळ", "pavaḷa"),), "Sk. pravāla"),
        entry(60, 5, (("आधी", "ādhī"),), "Sk. ādhi"),  # 'impatience', no such word in Turner
    ], index)
    assert [row[1] for row in rows] == ["8794", "8800", ""]


def test_the_halves_of_a_phrase_are_one_form(tmp_path):
    index = {"maṅgala": [("9706", "maṅgala")], "kuṭila": [("3231", "kuṭila")]}
    phrase = (("मंगल", "maṅgala"), ("महश्री", "mahaśrī"), ("मंगलं", "maṅgalaṁ"), ("माहाश्री", "māhāśrī"))
    rows = build(tmp_path, [
        entry(528, 1, phrase, "Sk. maṅgala"),
        entry(200, 4, (("कुटिल", "kuṭila"), ("कुटिळ", "kuṭiḷa")), "Sk. kuṭila", "adj"),
    ], index)
    assert [(row[2], row[4], row[10], row[11], row[14]) for row in rows] == [
        ("maṅgala mahaśrī", "मंगल महश्री", "tulpule:p528:e1:v1", "", "m noun multiword-expression"),
        ("maṅgalaṁ māhāśrī", "मंगलं माहाश्री", "tulpule:p528:e1:v3", "tulpule:p528:e1:v1",
         "m noun multiword-expression"),
        ("kuṭila", "कुटिल", "tulpule:p200:e4:v1", "", "adj"),
        ("kuṭiḷa", "कुटिळ", "tulpule:p200:e4:v2", "tulpule:p200:e4:v1", "adj"),
    ]


def test_installed_list_has_the_corrected_homonyms_and_phrases():
    with (ROOT / "data/other/forms/20260810-tulpule-old-marathi.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row[10]: row for row in csv.reader(stream)}
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        numbers = {row[0] for row in csv.reader(stream)}
    for key, number in tulpule.HOMONYMS.items():
        assert rows[f"tulpule:{key}:v1"][1] == number
        assert not number or number in numbers
    assert rows["tulpule:p230:e6:v1"][2] == "cāṅga bōlā"
    with (ROOT / "data/other/form_aliases/20270101-tulpule-phrases.csv").open(encoding="utf-8", newline="") as stream:
        retired = {row["Retired_Source_Key"]: row["Target_Source_Key"] for row in csv.DictReader(stream)}
    assert {key.rsplit(":v", 1)[0].split(":", 1)[1] for key in retired} == tulpule.PHRASES
    assert not retired.keys() & rows.keys() and set(retired.values()) <= rows.keys()


def test_generated_snapshot_is_source_tagged_and_linked_when_present():
    source = ROOT / "data/other/forms/20260810-tulpule-old-marathi.csv"
    if not source.exists():
        return
    rows = list(csv.reader(source.open(encoding="utf-8")))
    assert rows
    assert {len(row) for row in rows} == {15}
    assert {row[0] for row in rows} == {"OM"}
    assert all(row[2] and row[3] for row in rows)
    unlinked = {f"tulpule:{entry}" for entry, number in tulpule.HOMONYMS.items() if not number}
    assert {row[10].rsplit(":v", 1)[0] for row in rows if not row[1]} == unlinked
    assert all(row[7].startswith("tulpule1999[p. ") for row in rows)
    assert all(row[10].startswith("tulpule:p") for row in rows)
    assert len({row[10] for row in rows}) == len(rows)


def test_root_links_lead_to_the_root_that_the_dictionary_names():
    # r1, r2 … is the alphabetical list of the roots in Turner's entries, so a root that is corrected there
    # moves the numbers behind it
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        entries = [{"ID": row[0], "Description": row[3]} for row in csv.reader(stream)]
    roots = {row["ID"]: row["Name"] for row in link_refs.extract_roots(entries)[0]}
    with (ROOT / "data/other/forms/20260810-tulpule-old-marathi.csv").open(encoding="utf-8", newline="") as stream:
        linked = [row for row in csv.reader(stream) if re.fullmatch(r"r\d+", row[1])]
    assert len(linked) == 708
    for row in linked:
        text = row[9].replace("ṃ", "ṁ").replace("√suc", "√śuc")
        assert roots[row[1]].strip("√¹²³⁴⁵") in re.findall(r"√\s*([^\s/;,()?-]+)", text), row[:3]
