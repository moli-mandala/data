"""Maniku, A Concise Etymological Vocabulary of Dhivehi Language (2000): source package tests."""

import csv
import hashlib
import json
import re
import shutil
import sys
import unicodedata as ud
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import _package_modules
import burushaski_comparisons
import make_cldf
import unify_cldf
from compiled import as_built, curated_links

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/maniku_dhivehi_2000"
_PACKAGE, (parse, import_source) = _package_modules.load(PKG, "parse_entries", "import_source")
STEM = "20261231-maniku-dhivehi"
FORMS_CSV = ROOT / f"data/other/forms/{STEM}.csv"
DIALECT = re.compile(r"dialect:\S+")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


RAW = read(FORMS_CSV, header=False)
ROWS = [dict(zip(import_source.FORM_FIELDS, row)) for row in RAW]
BY_KEY = {row["Entry_Key"]: row for row in ROWS}
AUDIT = read(PKG / "audit.csv")
LINKS = {row["Key"]: row for row in read(PKG / "links.csv")}


def row(key):
    return BY_KEY[f"maniku2000:{key}"]


def tags(key):
    return row(key)["Tags"].split()


def etymon(line):
    """The kind of link that a row has to CDIAL, and the number."""
    if line["Parameter_ID"]:
        return "reflex", line["Parameter_ID"]
    if line["Borrowed_From_Key"].startswith("id:"):
        return "borrowed", line["Borrowed_From_Key"][3:]
    return "", ""


# ------------------------------------------------------------------ counts and scope


def test_every_entry_of_every_page_is_accounted_for():
    entries = read(PKG / "source_entries.csv")
    manifest = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    assert len(entries) == manifest["headwords"] == 2231
    assert {int(entry["Page"]) for entry in entries} == set(range(1, 262))
    assert len(manifest["pages"]) == manifest["page_count"] == 261
    assert manifest["permission"] == "permission via the SARVA project"
    assert [line["Entry_Key"] for line in AUDIT if line["Kind"] == "headword"] == [
        entry["Key"] for entry in entries]


def test_counts_of_the_audit_and_the_rows_agree():
    assert len(ROWS) == 3137 and {len(line) for line in RAW} == {15}
    assert Counter(line["Kind"] for line in AUDIT) == {
        "headword": 2231, "variant": 602, "word": 202, "donor": 77, "old": 25, "elsewhere": 31}
    assert [line["Entry_Key"] for line in AUDIT if line["Status"] == "ingested"] == list(BY_KEY)
    for line in AUDIT:
        if line["Status"] == "not ingested":        # it names the row where the form stands
            assert line["Kind"] == "elsewhere"
            assert {BY_KEY[key]["Form"] for key in line["Parents"].split("|")} == {line["Form"]}


def test_importer_rebuilds_the_installed_files():
    rows, audit = import_source.build()
    assert [list(line.values()) for line in rows] == RAW
    assert audit == AUDIT


# ------------------------------------------------------------------ keys, locators, languages


def test_keys_and_locators_come_from_page_and_entry():
    assert len(BY_KEY) == len(ROWS)
    for key, line in BY_KEY.items():
        page, entry = re.fullmatch(
            r"maniku2000:p(\d+):e(\d+)(?::(?:variant|word|old|donor):[1-9]\d*)?", key).groups()
        assert line["Source"] == f"maniku2000[p. {page}, entry {entry}]"
    assert row("p1:e1")["Form"] == "a" and row("p261:e7")["Form"] == "zuvaari"
    assert (row("p61:e6")["Form"], row("p61:e6")["Native"]) == ("dhun", "ދުން")
    assert (row("p18:e2")["Form"], row("p18:e2:old:1")["Form"]) == ("asheh", "atu")


def test_parents_exist():
    for line in ROWS:
        for column in ("Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys"):
            for key in filter(None, line[column].split("|")):
                assert key.startswith("id:") or key in BY_KEY and key != line["Entry_Key"]
        if line["Variant_Of_Key"]:
            assert line["Entry_Key"].startswith(line["Variant_Of_Key"] + ":variant:")
        if line["Derivation_Parent_Keys"]:
            assert "|" in line["Derivation_Parent_Keys"] and "compound" in line["Tags"].split()


def test_languages_dialects_and_reference_are_registered():
    assert Counter(line["Language_ID"] for line in ROWS) == {
        "Md": 3035, "OMd": 25, "H": 38, "Eng": 16, "Pers": 12, "Ar": 8, "Tamil": 2, "Port": 1}
    languages = {line["ID"] for line in read(ROOT / "cldf/languages.csv")}
    assert {line["Language_ID"] for line in ROWS} <= languages
    dialects = {line["Tag"]: line for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for line in ROWS for tag in DIALECT.findall(line["Tags"]))
    assert len(used) == 11 and used["dialect:Md:add:Addu"] == 187
    codes = Counter(line["Source_Language_ID"] for line in dialects.values())
    for tag in used:
        assert dialects[tag]["Language_ID"] == "Md" and dialects[tag]["Clade"] == "Insular"
        # A code that a second dialect uses would take over the words of the first in the build.
        assert codes[dialects[tag]["Source_Language_ID"]] == 1
    assert "@book{maniku2000," in (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")


def test_atolls_lie_in_their_order_from_north_to_south():
    places = {line["ID"]: float(line["Latitude"]) for line in read(ROOT / "cldf/dialects.csv")
              if line["Tag"].startswith("dialect:Md:") and line["Latitude"]}
    order = ["dhivehi_minicoy", "dhivehi_thiladhunmathi", "dhivehi_lhaviyani",
             "dhivehi_south_maalhosmadulu", "dhivehi_felidhu", "dhivehi_mulaku",
             "dhivehi_kolhumadulu", "dhivehi_hadhdhunmathi", "huv", "fuv", "add"]
    latitudes = [places[name] for name in order]
    assert latitudes == sorted(latitudes, reverse=True)
    assert places["huv"] > 0 > places["fuv"]        # the equator runs between them


# ------------------------------------------------------------------ meanings, labels, notes


def test_text_is_clean():
    for line in ROWS:
        assert line["Form"], line["Entry_Key"]
        assert line["Gloss"] or line["Language_ID"] == "Eng", line["Entry_Key"]
        assert not re.match(r"(?:n|v|adj|adv)\.", line["Gloss"])
        assert bool(line["Native"]) == (line["Entry_Key"].count(":") == 2)
        assert not re.sub(r"[ހ-ޱ -]", "", line["Native"]), line["Native"]
        for text in line.values():
            assert ud.is_normalized("NFC", text) and "�" not in text and text == text.strip()


def test_senses_and_labels():
    assert row("p86:e9")["Gloss"] == "(1) a thin strip; (2) slice, thin piece"
    # a label inside a definition belongs to the words after it
    assert row("p152:e2")["Gloss"].startswith("short; concise, brief, terse; (n.) dwarf")
    assert tags("p152:e2") == ["adj", "noun"]
    assert tags("p16:e4") == ["noun", "num", "archaic", "loanword"]
    # a definition that begins with a remark (glosses.csv)
    assert row("p21:e3")["Gloss"].startswith("a nakaiy that is no longer used in the system; ")
    assert row("p222:e6")["Gloss"] == "ninety-six" and "num" in tags("p222:e6")
    assert row("p132:e10")["Gloss"] == "Java pepper, cubeb (Piper cubeba)"


def test_notes_say_what_the_other_rows_do_not():
    smoke = row("p61:e6")
    assert smoke["Notes"] == "In a sentence this word would be dhumun, dhumaai, dhumuge etc."
    assert smoke["Etymology"].startswith("Sin. dum, duma: smoke, steam. Sk. dhūmá: smoke")
    dialect = row("p61:e6:variant:1")
    assert (dialect["Form"], dialect["Variant_Of_Key"]) == ("dhume", smoke["Entry_Key"])
    assert dialect["Notes"] == "In Huvadhoo Atoll this word is pronounced as dhume."
    assert dialect["Tags"] == "noun dialect:Md:huv:Huvadhu"
    # one note, three variants, two of them in two places
    assert [tags(f"p230:e1:variant:{number}")[2:] for number in (1, 2, 3)] == [
        ["dialect:Md:huv:Huvadhu"], ["dialect:Md:huv:Huvadhu"],
        ["dialect:Md:fuv:Fuvahmulah", "dialect:Md:add:Addu"]]
    # a word that is used in one place only, and one of which that is true in one sense
    assert tags("p38:e1") == ["noun", "dialect:Md:add:Addu"]
    assert tags("p45:e4") == ["noun"]
    assert row("p45:e4")["Notes"] == "(1) This word in this context is used only in Fua Mulaku."
    assert row("p137:e9")["Notes"] == (
        "Dhivehi verbal root ke-un, present kanee, future kaane, past kaifi or kei.")


def test_words_with_their_own_meaning_have_their_own_row():
    for key, form, gloss in [
        ("p88:e3:word:1", "goh-fulhan'gi", "locust (family: Acrididae)"),
        ("p243:e4:word:1", "ubbathi", "candle"),
        ("p113:e2:word:1", "saari", "four"),
        ("p172:e1:word:1", "mugoshi-meedhaa", "squirrel (family: Sciuridae)"),
    ]:
        assert (row(key)["Form"], row(key)["Gloss"], row(key)["Variant_Of_Key"]) == (form, gloss, "")
    # phrases, inflected forms and added-up numbers stay in the notes
    forms = {line["Form"] for line in ROWS}
    assert forms.isdisjoint({"is-nagaa", "faahithi-asheh", "dhumun", "meedhaluge"})
    assert "is-nagaa: lift the head" in row("p127:e1")["Notes"]


# ------------------------------------------------------------------ relations


def test_links_follow_the_table_and_say_what_they_rest_on():
    assert Counter((link["Basis"], link["Relation"]) for link in LINKS.values()) == {
        ("turner", "inherited"): 426, ("same-words", "inherited"): 403,
        ("learned", "borrowed"): 191, ("turner-loan", "borrowed"): 64,
        ("numeral-series", "borrowed"): 57, ("hindi-word", "borrowed"): 47,
        ("relation-not-stated", "unlinked"): 289}
    for key, link in LINKS.items():
        line, number = BY_KEY[key], link["CDIAL"]
        if link["Relation"] == "borrowed":
            assert (line["Parameter_ID"], line["Borrowed_From_Key"]) == ("", f"id:{number}")
            assert "loanword" in line["Tags"].split()
        elif link["Relation"] == "inherited":
            assert line["Parameter_ID"] == ("" if line["Derivation_Parent_Keys"] else number)
            assert line["Borrowed_From_Key"] == ""
        else:
            assert link["Candidates"] and not number and not line["Parameter_ID"]
    assert {line["Entry_Key"] for line in ROWS if etymon(line)[1] and line["Language_ID"] == "Md"} \
        <= set(LINKS)


def test_links_point_to_cdial_entries():
    numbers = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)}
    for line in ROWS:
        assert not line["Parameter_ID"].startswith(">")       # tagged "marked borrowing" by the build
        number = etymon(line)[1].split("-")[0]
        assert not number or number in numbers, line["Entry_Key"]


def test_inherited_words_loans_and_compounds():
    assert etymon(row("p18:e2")) == ("reflex", "941")                           # aṣṭā́ 'eight'
    assert etymon(row("p227:e7")) == ("borrowed", "13474")                      # learned sundara
    assert etymon(row("p222:e6")) == ("borrowed", "12800")                      # numeral series
    assert etymon(row("p218:e10")) == ("borrowed", "4573")                      # Hindi chatnī
    # one named language: a donor row; several: only the tag
    assert row("p2:e8")["Borrowed_From_Key"] == "maniku2000:p2:e8:donor:1"
    assert (row("p2:e8:donor:1")["Form"], row("p2:e8:donor:1")["Language_ID"]) == ("āg-bōt", "H")
    assert row("p1:e6")["Borrowed_From_Key"] == "" and "loanword" in tags("p1:e6")
    # a compound is linked to its parts, unless Turner prints the whole word
    assert row("p71:e4")["Derivation_Parent_Keys"] == "maniku2000:p71:e3|maniku2000:p87:e3"
    assert row("p26:e3")["Parameter_ID"] == "9354" and "compound" not in tags("p26:e3")
    # homographs: fahanee 'to chase' and 'to sew'
    assert [etymon(row(key))[1] for key in ("p69:e8", "p69:e9")] == ["7990", "8135"]
    # the prefix a- 'not' is not CDIAL's first entry, the pronoun a-
    assert etymon(row("p1:e1")) == ("", "")
    # not decided: kan 'corner' can be kōṇa or kárṇa; the candidates are in the audit
    undecided = next(line for line in AUDIT if line["Entry_Key"] == "maniku2000:p137:e4")
    assert (undecided["Relation"], undecided["Candidates"]) == ("unlinked", "3504|2830")


def test_forms_of_the_copper_plate_are_old_dhivehi():
    old = [line for line in ROWS if ":old:" in line["Entry_Key"]]
    assert len(old) == 25 and {line["Language_ID"] for line in old} == {"OMd"}
    assert all(re.search(r"\(written (?:in )?1194|in the same document", line["Notes"]) for line in old)
    assert etymon(row("p18:e2:old:1")) == ("reflex", "941")
    assert etymon(row("p237:e6:old:2")) == ("", "")         # thuneekotu 'divided into three'
    # 'twenty-five' was inherited in 1194; the word of today is a loan from northern India
    assert etymon(row("p221:e7:old:1")) == ("reflex", "7672")
    assert etymon(row("p221:e7"))[0] == "borrowed"


# ------------------------------------------------------------------ transcription


def profile(name):
    return Tokenizer(str(ROOT / f"conversion/{name}.txt"))


def convert(tokenizer, text):
    return tokenizer(text, column="IPA", segment_separator="", separator=" ")


@pytest.mark.parametrize("thaana, latin, phonemes, form", [
    ("ދުން", "dhun", "d̪un", "dun"),                 # th dh are dental, t d retroflex
    ("އަށެއް", "asheh", "aʂeʔ", "ar̆eʔ"),            # sh is r̆; final h of alifu is ʔ
    ("ފަތްފުށް", "faiyfuh", "fat̪fuʂ", "fatfur̆"),    # final iy is t, final h of shaviyani r̆
    ("އަނބު", "an'bu", "aᵐbu", "aᵐbu"),             # prenasalised stop
    ("ބަންދު", "bandhu", "band̪u", "bandu"),         # nasal and stop
    ("ކައްޗަރު", "kachcharu", "katʃtʃaru", "kaccaru"),
    ("މަހަންޝްރީ", "mahanshree", "mahanʃriː", "mahanśrī"),
    ("ޅަ", "lha", "ɭa", "ḷa"),
])
def test_thaana_gives_the_phonemes_and_the_house_form(thaana, latin, phonemes, form):
    assert parse.thaana_to_phonemes(thaana) == phonemes
    assert parse.same_spelling(thaana, latin)
    assert convert(profile("maniku-dhivehi"), phonemes) == form


def test_final_h_of_a_form_without_thaana_follows_its_model():
    assert row("p33:e7:word:3")["Phonemic"] == "beːs-uʂ"     # beys-uh 'beeswax', uh is އުށް
    assert row("p18:e2:variant:1")["Phonemic"] == "aʔ"       # ah 'eight', of asheh އަށެއް


def test_profiles_cover_every_form():
    dhivehi, donors = profile("maniku-dhivehi"), profile("maniku-donors")
    for line in ROWS:
        if line["Language_ID"] in ("Md", "OMd"):
            form = convert(dhivehi, line["Phonemic"])
            assert re.fullmatch(r"[abcdefghijklmnoprstuvyzāīūēōśñḍṭḷʔᵐⁿ\u0306 -]+", form), form
        elif line["Language_ID"] in ("H", "Pers", "Ar"):
            form = convert(donors, line["Form"])
            assert not line["Phonemic"]
        else:
            continue
        assert "�" not in form, line["Entry_Key"]
    assert convert(donors, "khalāṣi") == "xalāṣi"
    assert convert(donors, "chatnī") == "catnī"


def test_settings_route_each_language_to_its_profile():
    sys.path.insert(0, str(ROOT))
    import source_meta

    meta, path = source_meta.load(), f"data/other/forms/{STEM}.csv"
    assert meta.transcription("maniku2000", path, "Md") == ("maniku-dhivehi", True)
    assert meta.transcription("maniku2000", path, "OMd") == ("maniku-dhivehi", True)
    assert meta.transcription("maniku2000", path, "Pers") == ("maniku-donors", True)


# ------------------------------------------------------------------ corrections and review


def test_corrections_are_visible_in_the_audit():
    fixes = read(PKG / "corrections.csv")
    assert Counter(fix["Field"] for fix in fixes) == {"Text": 212, "Thaana": 41, "Roman": 14}
    assert all(fix["Reason"] and fix["Printed"] != fix["Corrected"] for fix in fixes)
    audit = {line["Entry_Key"]: line for line in AUDIT}
    for fix in fixes:
        line = audit[fix["Key"]]
        assert f"{fix['Field']}: {fix['Printed']} -> {fix['Corrected']}" in line["Corrections"]
        column = {"Text": "Text", "Thaana": "Thaana", "Roman": "Latin"}[fix["Field"]]
        assert fix["Printed"] in line[f"Printed_{column}"]
    assert audit["maniku2000:p231:e3"]["Printed_Latin"] == "TABAH"
    assert row("p231:e3")["Form"] == "thabah"


def test_three_samples_were_reviewed_without_errors():
    review = read(PKG / "sample-review.csv")
    assert Counter(line["Seed"] for line in review) == {"1": 20, "2": 20, "3": 20}
    assert {line["Material_Error"] for line in review} == {"no"}
    assert {line["Entry_Key"] for line in review} <= set(BY_KEY)


# ------------------------------------------------------------------ a small build


def small_build(folder, monkeypatch, lines, numbers):
    """The first two steps of the build, with ``lines`` of this source and the CDIAL entries
    ``numbers`` as the only input.  Returns the words by entry key and the edges of each word."""
    empty = ["data/munda/forms.csv", "data/dedr/dedr_new.csv", "data/dedr/pdr.csv",
             make_cldf.MERRIAM_DRAVIDIAN_DB_FILE, "data/dbia/forms.csv", "data/munda/params.csv",
             "data/dedr/params.csv", "data/dbia/params.csv", "data/etymologies.csv"]
    comparisons = ["data/cross-family-comparisons.csv", "data/manual-cross-family-comparisons.csv",
                   "data/dbia/comparisons.csv"]
    cdial, params, (header, *inferred), sections = (
        read(ROOT / f"data/cdial/{name}.csv", header=False)
        for name in ("cdial", "params", "inferred-extensions", "section-addresses"))
    kept = [place for place, line in enumerate(cdial) if line[1] in numbers]
    moved = {str(old): new for new, old in enumerate(kept)}     # the third table names line numbers
    tables = dict.fromkeys(empty, []) | {
        "data/cdial/cdial.csv": [cdial[place] for place in kept],
        "data/cdial/params.csv": [line for line in params if line[0] in numbers],
        "data/cdial/inferred-extensions.csv": [header] + [
            [moved[line[0]], *line[1:]] for line in inferred if line[0] in moved],
        "data/cdial/section-addresses.csv": sections,
        f"data/other/forms/{STEM}.csv": lines, "data/nuristani_cognates.csv": [["Ancestor_ID"]],
        "data/strand_oia_redirects.csv": [["Strand_ID", "CDIAL_ID"]],
        **dict.fromkeys(comparisons, [make_cldf.CROSS_FAMILY_COLUMNS]),
    }
    for name, content in tables.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        with (folder / name).open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(content)
    (folder / "cldf").mkdir()
    for name in ("languages.csv", "dialects.csv"):
        shutil.copyfile(ROOT / "cldf" / name, folder / "cldf" / name)
    monkeypatch.chdir(folder)
    for name in ("lang_set", "param_set", "included_params"):
        monkeypatch.setattr(make_cldf, name, set())
    monkeypatch.setattr(unify_cldf, "load_burushaski_catalog", lambda: [])
    monkeypatch.setattr(
        unify_cldf, "append_burushaski_comparisons",
        lambda rows: burushaski_comparisons.append_comparisons(rows, folder / "cldf/comparisons.csv"))
    monkeypatch.setattr(
        unify_cldf, "write_burushaski_comparison_audit",
        lambda rows: burushaski_comparisons.write_audit(rows, folder / "data/burushaski-audit.csv"))
    make_cldf.main()
    assert not (folder / "errors.txt").read_text(encoding="utf-8")
    keys = {line["ID"]: line["Entry_Key"] for line in read(folder / "cldf/forms.csv")}
    unify_cldf.main()
    words = {keys[line["ID"]]: line for line in read(folder / "cldf/forms.csv") if keys.get(line["ID"])}
    edges = {}
    for edge in read(folder / "cldf/edges.csv"):
        edges.setdefault(edge["Child_ID"], set()).add((edge["Kind"], edge["Parent_ID"]))
    return words, edges


def test_a_small_build_makes_every_link(tmp_path, monkeypatch):
    numbers = {etymon(line)[1].split("-")[0] for line in ROWS}
    words, edges = small_build(tmp_path, monkeypatch, RAW, numbers)
    assert set(words) == set(BY_KEY)
    for key, line in BY_KEY.items():
        expected = {etymon(line)}
        if line["Variant_Of_Key"]:
            expected = {("variant", words[line["Variant_Of_Key"]]["ID"])}
        elif line["Derivation_Parent_Keys"]:
            expected = {("component", words[parent]["ID"])
                        for parent in line["Derivation_Parent_Keys"].split("|")}
        elif line["Borrowed_From_Key"] in words:
            expected = {("borrowed", words[line["Borrowed_From_Key"]]["ID"])}
        assert edges.get(words[key]["ID"], {("", "")}) == expected, key
        # the build adds no tag of its own
        assert set(words[key]["Tags"].split()) == set(line["Tags"].split()), key
    # a loan from the second head-form of CDIAL 13574, sūrya
    assert edges[words["maniku2000:p226:e8"]["ID"]] == {("borrowed", "13574-2")}


def test_a_link_to_a_head_form_that_does_not_exist_stops_the_build(tmp_path, monkeypatch):
    line = list(RAW[list(BY_KEY).index("maniku2000:p226:e8")])
    line[import_source.FORM_FIELDS.index("Borrowed_From_Key")] = "id:13574-9"
    with pytest.raises(ValueError, match="13574-9: parent not a node"):
        small_build(tmp_path, monkeypatch, [line], {"13574"})


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The rows of this source in cldf/, by entry key, and their rank-1 edges."""
    forms = ROOT / "cldf/forms.csv"
    with forms.open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle)
                 if "maniku2000[" in line["Source"] and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    legacy = {line["Source_Key"]: line["Legacy_ID"]
              for line in read(ROOT / "cldf/form-source-keys.csv")
              if line["Source_Key"].startswith("maniku2000:")}
    # An address made from the etymon (13574-2-1) could already belong to an older word.
    assert all(re.fullmatch(STEM + r"-\d+", name) for name in legacy.values())
    aliases = {line["Legacy_ID"]: line["Form_ID"]
               for line in read(ROOT / "cldf/form-id-aliases.csv") if STEM in line["Legacy_ID"]}
    ids = {key: aliases[name] for key, name in legacy.items()}
    edges = {}
    for edge in read(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in nodes:
            edges.setdefault(edge["Child_ID"], []).append(edge)
    return nodes, ids, edges


def test_every_row_survives_the_build(compiled):
    nodes, ids, _ = compiled
    assert set(ids) == set(BY_KEY)
    assert set(ids.values()) == set(nodes) and len(nodes) == len(ROWS)
    for key, line in BY_KEY.items():
        node = nodes[ids[key]]
        for column in ("Language_ID", "Gloss", "Native", "Source", "Etymology"):
            assert node[column] == line[column], (key, column)
        assert node["Original"] == line["Form"]
        assert set(line["Tags"].split()) <= set(node["Tags"].split())
    assert nodes[ids["maniku2000:p18:e2"]]["Form"] == "ar̆eʔ"


# "To lie", now under svápati (CDIAL 13902), where Turner has it. The next build brings the link in.
AWAITING_REBUILD = {"maniku2000:p198:e6"}


def test_relations_survive_the_build(compiled):
    nodes, ids, edges = compiled
    kinds = Counter()
    for key, line in BY_KEY.items():
        found = {(edge["Kind"], edge["Parent_ID"]) for edge in edges.get(ids[key], [])
                 if edge["Kind"] == "component" or edge["Rank"] == "1"}
        if etymon(line)[1]:
            own = {etymon(line)}
        elif line["Derivation_Parent_Keys"]:
            own = {("component", ids[parent]) for parent in line["Derivation_Parent_Keys"].split("|")}
        elif line["Variant_Of_Key"] or line["Borrowed_From_Key"]:
            parent = line["Variant_Of_Key"] or line["Borrowed_From_Key"]
            own = {("variant" if line["Variant_Of_Key"] else "borrowed", ids[parent])}
        else:
            own = set()
        # links that were added after the import
        later = as_built(ids[key], {(kind, parent) for parent, kind in curated_links(ids[key])})
        own = as_built(ids[key], own)
        assert found == own or found & later and found <= own | later or key in AWAITING_REBUILD, key
        assert found or nodes[ids[key]]["Status"] == "unlinked", key
        kinds.update(kind for kind, _ in found)
    assert kinds["variant"] == 602


def test_source_pages_were_read_unchanged():
    """The extracted text is pinned, so that a change to it has to be made in corrections.csv."""
    text = (PKG / "source_entries.csv").read_bytes()
    assert hashlib.sha256(text).hexdigest() == "ed52c833ab684db484193c5aafc1e41109134e938673e3eda5f4cc068af2f418"
