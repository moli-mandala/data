"""Callewaert, *Dictionary of Bhakti* (2009): rebuild, registration, decoding and regressions.

Nothing here needs the PDF. The steps that read it are tested on short strings of its own font.
"""
import csv
import gzip
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import _package_modules
import make_cldf
import profile_policy
import source_meta
import tags

ROOT = Path(__file__).resolve().parents[1]
STEM = "20261231-callewaert-bhakti"
PKG = ROOT / "data/other/forms/raw_data/callewaert_bhakti_2009"
FORMS = f"data/other/forms/{STEM}.csv"
KEY = "callewaert2009"
_PACKAGE, (extract, gloss, import_source, layout, model, origin, parse, pavitri, roman) = _package_modules.load(
    PKG, "extract", "gloss", "import_source", "layout", "model", "origin", "parse", "pavitri", "roman")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


@pytest.fixture(scope="module")
def built():
    """The rows and the audit, made again from the records."""
    return import_source.build(extract.load())


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


ROWS = [dict(zip(model.COLUMNS, row)) for row in read(FORMS)]
BY_KEY = {row["Entry_Key"]: row for row in ROWS}
WORDS = [row for row in ROWS if ":donor:" not in row["Entry_Key"]]
DONORS = [row for row in ROWS if ":donor:" in row["Entry_Key"]]
with gzip.open(PKG / "audit.csv.gz", "rt", encoding="utf-8", newline="") as _stream:
    AUDIT = list(csv.DictReader(_stream))
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))


def row(address):
    return BY_KEY[f"{KEY}:{address}"]


def key(address):
    return f"{KEY}:{address}"


# ------------------------------------------------------------------ rebuild and counts


def test_importer_rebuilds_the_installed_files(built):
    assert import_source.table_bytes(built.rows) == (ROOT / FORMS).read_bytes()
    assert [dict(zip(model.AUDIT_COLUMNS, line)) for line in built.audit] == AUDIT
    assert import_source.summary(extract.load(), built) == MANIFEST["counts"]
    for path, digest in MANIFEST["outputs_sha256"].items():
        assert extract.sha256(ROOT / path) == digest, path


def test_counts_and_audit_reconcile():
    assert Counter(r["Language_ID"] for r in ROWS) == {
        "OH": 32579, "OAw": 17056, "Brj": 13306, "OP": 114, "Pers": 551, "Ar": 386}
    assert Counter((a["Kind"], a["Outcome"]) for a in AUDIT) == {
        ("headword", "installed"): 28747, ("form", "installed"): 27844, ("phrase", "audit only"): 3411}
    assert len({a["Entry"] for a in AUDIT}) == 28595
    # every printed form has its rows, and every row its printed form
    keys = [k for a in AUDIT for k in a["Entry_Keys"].split("|") if k]
    assert sorted(keys) == sorted(r["Entry_Key"] for r in WORDS)
    assert all(bool(a["Entry_Keys"]) == (a["Outcome"] == "installed") for a in AUDIT)


def test_manifest_names_the_file_and_its_rights():
    pdf = MANIFEST["pdf"]
    assert (pdf["sha256"], pdf["pages"], pdf["redistributed"]) == (extract.PDF_SHA256, 2205, False)
    assert MANIFEST["licence"].startswith("None given.") and "all rights reserved" in MANIFEST["licence"]
    assert MANIFEST["seeded_sample"] == {"seed": import_source.SAMPLE_SEED, "size": 20, "material_errors": 0}


# ------------------------------------------------------------------ rows


def test_rows_use_registered_languages_tags_and_the_reference():
    languages = {line[0] for line in read("cldf/languages.csv")[1:]}
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"loanword", "uncertain"}
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    entry = re.search(rf"^@book\{{{KEY},$.*?^\}}", bibliography, re.M | re.S).group()
    assert "all rights reserved" in entry and "28,595 entries" in entry
    assert len(BY_KEY) == len(ROWS) and {len(line) for line in read(FORMS)} == {15}
    for r in ROWS:
        assert r["Language_ID"] in languages
        assert set(r["Tags"].split()) <= allowed, r["Entry_Key"]
        assert r["Form"] and "\ufffd" not in "".join(r.values())
        assert all(unicodedata.is_normalized("NFC", value) for value in r.values())


def test_every_row_cites_the_pdf_page_on_which_its_entry_begins():
    """The page numbers of this PDF are not those of the printed book, so the locator says PDF."""
    for r in ROWS:
        page, column = re.match(rf"{KEY}:p(\d{{4}}):c([12]):e\d\d", r["Entry_Key"]).groups()
        assert r["Source"] == f"{KEY}[PDF p. {int(page)}, col. {column}]"
        assert 17 <= int(page) <= 2205 and int(page) != 1325
    assert (WORDS[0]["Native"], WORDS[0]["Source"]) == ("अंइं", f"{KEY}[PDF p. 17, col. 1]")
    assert row("p2205:c2:e01:brj")["Native"] == "ह्री"


def test_the_quoted_text_decides_the_language():
    def languages(*cites, counts=()):
        return model.languages({"cites": cites, "counts": counts})
    assert languages("T7;13;4") == languages("P43;2") == {"OAw"}
    assert languages("Su12;3") == languages("HK7;1") == languages("Ke12;1") == {"Brj"}
    assert languages("Ke111;2") == {"OP"}
    assert languages("AK3;1") == languages("Kp12;3") == languages("GD76") == {"OH"}
    assert languages(counts=["42 in T", "3 in N"]) == {"OAw", "Brj"}
    assert languages(counts=["754"]) == set()                 # no text named: Old Hindi in the end
    assert {r["Native"] for r in WORDS if r["Language_ID"] == "OP"} >= {"भाँउदा"}
    assert row("p1567:c2:e05:s01:op")["Gloss"] == "to be pleasing"


def test_links_are_closed_and_stay_within_a_language():
    for r in ROWS:
        assert r["Variant_Of_Key"] != r["Entry_Key"]
        for parent in [r["Variant_Of_Key"], *r["Derivation_Parent_Keys"].split("|")]:
            assert not parent or BY_KEY[parent]["Language_ID"] == r["Language_ID"], r["Entry_Key"]
        assert bool(r["Borrowed_From_Key"]) == ("loanword" in r["Tags"].split())
        if r["Borrowed_From_Key"]:
            assert BY_KEY[r["Borrowed_From_Key"]]["Language_ID"] in {"Pers", "Ar"}
    assert {r["Entry_Key"] for r in DONORS} == {r["Borrowed_From_Key"] for r in ROWS} - {""}
    assert len({(r["Language_ID"], r["Form"]) for r in DONORS}) == len(DONORS)
    # a variant never leads back to itself
    for r in ROWS:
        seen, at = set(), r
        while at["Variant_Of_Key"]:
            assert at["Entry_Key"] not in seen, r["Entry_Key"]
            seen.add(at["Entry_Key"])
            at = BY_KEY[at["Variant_Of_Key"]]
    # Turner is cited by number once, and no other word is linked to that dictionary by resemblance
    assert {(r["Native"], r["Parameter_ID"]) for r in ROWS if r["Parameter_ID"]} == {("कंध", "2720")}


def test_definitions_are_clean():
    for r in ROWS:
        for text in (r["Gloss"], r["Etymology"]):
            # private-use markers, Arabic letters in their joined shapes, stray punctuation
            assert not re.search(r"[\ue000-\uf8ff\ufb50-\ufdff\ufe70-\ufefc\uffff]|  |[\^{}|_\\]|^[,;.) ]|[,;( ]$", text), (
                r["Entry_Key"], text)
            assert all(text.count(a) == text.count(b) for a, b in ("()", "[]", "“”")), (r["Entry_Key"], text)
        assert not re.search(r"[\u0900-\u097f~<>]|\b(?:v[ti]|ppn|cont|usu|esp|sthg)\.", r["Gloss"]), (
            r["Entry_Key"], r["Gloss"])
        assert not re.search(r"\b(the|and|has|left) \1\b", r["Gloss"]), r["Entry_Key"]
    assert sum(not r["Gloss"] for r in WORDS) == 159


def test_no_verse_is_stored():
    """The book is in copyright and quotes others' editions: addresses of verses are kept, their text is not."""
    for record in extract.load():
        for form in record["forms"]:
            assert set(form) == {"head", "kind", "senses"}
            for sense in form["senses"]:
                assert set(sense) == {"number", "brackets", "pieces", "cites", "counts"}
                assert all(len(p["gloss"]) < 450 for p in sense["pieces"])
                assert not re.search("।", "".join([*sense["brackets"], *(p["gloss"] for p in sense["pieces"])]))


# ------------------------------------------------------------------ regressions, one for each class of error


@pytest.mark.parametrize("address, form, gloss", [
    # a form without a definition takes the general meaning, not a remark on one verse ("to come (of death)")
    ("p0169:c2:e02:s12:oh", "āilā", "to come; be born"),
    # a definition is not cut off at an abbreviation, nor a lead-in read as a sense of its own
    ("p1068:c1:e02:oh", "nārada", "Nārada: 1. a son of Brahmā and great devotee of Hari; 2. a causer of quarrels"),
    ("p0983:c2:e05:oaw", "dekharāi", "to show; cause to see"),
    # an idiom's meaning ("following an order") does not pass to the next form
    ("p0193:c2:e01:s02:oh", "āyasu", "command"),
    # a contextual definition is not the word's only one
    ("p1122:c2:e03:s03:oaw", "naina", "the eye; (contextually) the hole in a thatched roof where the smoke can escape"),
    # a form without a definition of its own in one language takes the general one
    ("p1982:c2:e10:oh", "sa-", "with"),
])
def test_definitions(address, form, gloss):
    assert (row(address)["Form"], row(address)["Gloss"]) == (form, gloss)


def test_the_entry_decides_whether_a_verb_is_transitive():
    # the entry prints "vt." and "vi.", so "to …" alone is neither, and a form follows the word it belongs to
    closed = row("p1723:c2:e05:s05:oaw")
    assert (closed["Native"], closed["Tags"]) == ("मूँदा", "verb tr")
    assert closed["Variant_Of_Key"] == key("p1723:c2:e05:s01:oaw")


def test_a_list_of_spellings_is_one_entry():
    spellings = [r for r in WORDS if r["Entry_Key"].startswith(key("p0560:c1:e03:"))]
    assert len({r["Native"] for r in spellings}) == 16
    assert {r["Variant_Of_Key"] for r in spellings if r["Variant_Of_Key"]} == {
        r["Entry_Key"] for r in spellings if not r["Variant_Of_Key"]}


def test_see_references_join_the_same_word_only():
    son = row("p2113:c1:e09:oh")                              # "[see समधी; also लमधी]"
    assert (son["Native"], son["Variant_Of_Key"], son["Etymology"]) == ("सुवधी", key("p1986:c1:e06:oh"), "")
    assert sum("a different word, not linked" in a["Note"] for a in AUDIT) == 363


def test_compounds_and_derivatives_point_to_the_word_they_are_printed_under():
    sun = row("p0951:c2:e10:s26:oh")                          # "दिनेश [दिन-ईश]" under दिन
    assert (sun["Native"], sun["Derivation_Parent_Keys"]) == ("दिनेश", key("p0951:c2:e10:oh"))
    assert row("p0951:c2:e10:oh")["Native"] == "दिन"


def test_loanwords_name_the_nearest_donor():
    happy = row("p2034:c1:e03:oh")
    donor = BY_KEY[happy["Borrowed_From_Key"]]
    assert (happy["Native"], donor["Language_ID"], donor["Form"], donor["Gloss"]) == (
        "सादील", "Pers", "šād-dil", "cheerful, gay-hearted")
    assert "خالص" in row("p1930:c1:e01:oh")["Etymology"]      # stored in the PDF from left to right


# ------------------------------------------------------------------ the font


@pytest.mark.parametrize("raw, text", [
    ("v¡dojh", "अँकवरी"),
    ("varfj", "अंतरि"),                                       # the short i stands before its consonant
    ("fæf\"V", "द्रिष्टि"),                                      # … or before a cluster
    ("¯prkefu", "चिंतामनि"),                                   # … or carries an anusvara
    ("ÌeZ", "धर्म"),                                          # the reph stands after the syllable
    ("fueZy", "निर्मल"),
    ("}kj", "द्वार"),
    ("çhfr", "प्रीति"),
])
def test_font_decoder(raw, text):
    problems = []
    assert pavitri.decode(raw, problems) == unicodedata.normalize("NFC", text) and problems == []


def test_font_decoder_reports_what_it_does_not_know():
    problems = []
    assert "\ufffd" in pavitri.decode("v\u0416", problems) and problems == [("unknown:\u0416", "v\u0416")]


def test_syllables_split_between_two_type_styles_are_joined():
    assert layout.join_runs([["H", "f"], ["B", "nu "], ["L", "m."]]) == [["B", "fnu "], ["L", "m."]]
    assert layout.opens_entry([["S", "1"], ["H", "fnu"]]) and layout.opens_entry([["D", "l"], ["H", "qf[k;k"]])
    assert not layout.opens_entry([["B", "fnuq"], ["L", " m."]])


# ------------------------------------------------------------------ parsing an entry


ENTRY = ("<H>आपन</H> [अपना] adj. <b>1.</b> one’s own (not another’s) — T1;5;2 आपन करम । P43;2 <b>2.</b> private । "
         "<B>आपनि</B> 3 in N; — S12;3 <B>आपन-पौ</B> [अपनापन] self-respect; pride । "
         "<b>~</b> <B>करना</B> to make one’s own । <B>आपु-आपु</B> — Kp12;3 । Su7;1 ।")


def test_a_made_up_entry_from_print_to_rows():
    _, *forms = extract.split(layout.hidden(ENTRY))
    record = {"id": "p0001:c1:e01", "chapter": "आ", "homonym": "", "note": "", "forms": [
        {"head": head, "kind": kind, "senses": [
            {k: sense[k] for k in ("number", "brackets", "cites", "counts")}
            | {"pieces": gloss.read(sense["text"], sense["implicit"], "-" in head)} for sense in senses]}
        for head, kind, senses, _ in forms]}
    book = model.Dictionary([record], {}, {}, {}, {}, {})
    book.build()
    name = lambda k: k.removeprefix(f"{KEY}:p0001:c1:e01")     # noqa: E731
    own = "1. one’s own (not another’s); 2. private"
    assert [(name(r[10]), r[2], r[3], name(r[11]), name(r[13]), r[14]) for r in book.rows] == [
        (":oaw", "āpana", own, "", "", "adj"),
        (":s01:brj", "āpani", own, "", "", "adj"),
        (":s01:oh", "āpani", own, "", "", "adj"),
        (":s02:oh", "āpana-pau", "self-respect; pride", "", ":s01:oh", "compound"),
        (":s04:brj", "āpu-āpu", own, "", ":s01:brj", "adj reduplicated"),
        (":s04:oh", "āpu-āpu", own, "", ":s01:oh", "adj reduplicated")]
    assert [(a[4], a[7]) for a in book.audit if a[3] == "phrase"] == [("~ करना", "audit only")]


def test_mixed_brackets_are_mended():
    assert parse.repair("क [see ख) ग")[0] == "क [see ख] ग"
    assert parse.repair("क (abc] d")[0] == "क (abc) d"
    assert parse.repair("क [ख [S. ग] घ] x")[0] == "क [ख (S. ग) घ] x"
    with pytest.raises(ValueError):
        parse.repair("क [see ख")


@pytest.mark.parametrize("printed, expected", [
    ("vi. to come (up); to be born 1", [("to come (up)", "verb intr"), ("to be born", "")]),
    ("a horse (in love with the camel!)", [("a horse", "")]),   # a remark on the verse
    ("adj. sweet; pleasant. This word occurs only once.", [("sweet", "adj"), ("pleasant", "")]),
    ("f. (usu.) N. of a river; cont. the the life (see also गंग)", [("name of a river", "noun f"), ("the life", "")]),
    ("ppn. (marker of an oblique case)", [("marker of an oblique case", "postp")]),
    ("a poet, or कवि, of the court", [("a poet of the court", "")]),
    ("(1121 in T) mind", [("mind", "")]),
    ("vt. (and vi.) to break", [("to break", "verb tr intr")]),
])
def test_definition_reader(printed, expected):
    assert [(p["gloss"], " ".join(p["tags"])) for p in gloss.read(printed)] == expected


def test_a_contextual_meaning_is_marked():
    assert [p["cont"] for p in gloss.read("a river; cont. the life")] == [False, True]


@pytest.mark.parametrize("bracket, expected", [
    ("बिसारना; S. वि-स्मृ", {"text": "Khari Boli बिसारना; Sanskrit वि-स्मृ", "words": ["बिसारना"], "sanskrit": ["वि-स्मृ"]}),
    ("P. <I>ḫudā</I>, <I>ḫudāy</I> God", {"text": "Persian ḫudā, ḫudāy God",
                                          "donors": [{"language": "Pers", "form": "ḫudā", "gloss": "God"}]}),
    ("P. <I>x</I><S>w</S><I>āb</I> dream", {"text": "Persian xʷāb dream",
                                           "donors": [{"language": "Pers", "form": "xʷāb", "gloss": "dream"}]}),
    ("see समधी; also लमधी", {"see": [["समधी", "", ""]], "also": [["लमधी", "", ""]]}),
    ("S. अ + P. <I>gul</I>", {"text": "Sanskrit अ + Persian gul", "sanskrit": ["अ"]}),      # half a word is no donor
    ("vt. of टूटना", {"text": "transitive of टूटना", "words": ["टूटना"]}),
    ("चखना, to see", {"text": "Khari Boli चखना, to see", "words": ["चखना"]}),                # not a reference
    ("शोहदा; P. <I>safedī</I>)", {"text": "Khari Boli शोहदा; Persian safedī", "words": ["शोहदा"],
                                 "donors": [{"language": "Pers", "form": "safedī", "gloss": ""}]}),
    ("<I>Ādi-Grantha</I>, p. 1162;1: प्रीति", {"text": "Khari Boli प्रीति", "words": ["प्रीति"]}),
    ("the elephant", {}), ("sic", {}),                        # words put into a verse or a definition
])
def test_origin_reader(bracket, expected):
    assert origin.read([layout.hidden(bracket)]) == expected


# ------------------------------------------------------------------ transcription


@pytest.mark.parametrize("printed, equivalents, form, house", [
    ("देषै", ["देखना"], "dekhai", "dekʰai"),                   # ष written for kh
    ("पुरुष", ["पुरुष"], "puruṣa", "puruṣa"),
    ("गाङना", ["गाड़ना"], "gāṛanā", "gāṛanā"),                 # ङ written for the flap
    ("काङना", ["काढ़ना"], "kāṛhanā", "kāṛʰanā"),
    ("चङ्ग", [], "caṅga", "caŋga"),
    ("गइ", [], "gaï", "gaï"),
    ("पंचामृत", [], "paṃcāmr̥ta", "paṁcāmr̩ta"),
    ("आँखि", [], "ā̃khi", "ā̃kʰi"),
    ("दुःख", [], "duḥkha", "duḣkʰa"),
    ("ब्राह्मण", [], "brāhmaṇa", "brāhmaṇa"),
])
def test_romanisation_and_house_letters(printed, equivalents, form, house):
    text, _ = roman.Reader({}).read(printed, equivalents, not equivalents)
    assert text == form
    assert convert("callewaert-bhakti", text) == unicodedata.normalize("NFC", house)


def convert(profile, form):
    house = Tokenizer(str(ROOT / f"conversion/{profile}.txt"))(
        unicodedata.normalize("NFC", form), column="IPA", segment_separator="", separator=" ")
    return unicodedata.normalize("NFC", house)


def test_house_letters_of_the_donor_words():
    for form, house in {"ḫūb": "xūb", "ǧān": "jān", "ġarīb": "ɣarīb", "šād-dil": "śād-dil", "ʿāšiq": "ʿāśiq",
                        "xʷāb": "xʷāb", "waqt": "vaqt"}.items():
        assert convert("callewaert-bhakti-donors", form) == house


def test_each_language_goes_to_its_profile():
    meta = source_meta.load()
    for language in ("OH", "OAw", "Brj", "OP"):
        assert meta.transcription(KEY, FORMS, language)[0] == "callewaert-bhakti"
    for language in ("Pers", "Ar"):
        assert meta.transcription(KEY, FORMS, language)[0] == "callewaert-bhakti-donors"


@pytest.mark.parametrize("name", ["callewaert-bhakti", "callewaert-bhakti-donors"])
def test_profiles_write_the_house_alphabet_and_have_no_idle_rule(name):
    _, rules = profile_policy.read_profile(ROOT / f"conversion/{name}.txt")
    outputs = {profile_policy.nfc(r[0]): r[1] for r in rules}
    for grapheme, out in (r[:2] for r in rules):
        assert profile_policy.house_output(grapheme, out, outputs, name) == profile_policy.nfc(out)
    donors = name.endswith("donors")
    letters = Tokenizer(str(ROOT / f"conversion/{name}.txt"))
    used = {letter for r in (DONORS if donors else WORDS)
            for letter in letters(r["Form"], column="Grapheme").split(" ")}
    assert set(outputs) <= used | {"#"}, sorted(set(outputs) - used)


def test_every_row_survives_the_conversion_of_the_build():
    errors = io.StringIO()
    converted, counts = make_cldf.parse_file(FORMS, errors, file_num="test")
    assert errors.getvalue() == "" and len(converted) == len(ROWS) == counts["for_conversion"]
    assert all(form.form and "\ufffd" not in form.form for form in converted)
