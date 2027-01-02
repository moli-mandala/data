"""Sheth's Prakrit dictionary: segmentation, repairs, rows and audit of its two parts."""
import csv
import gzip
import importlib.util
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/other/forms/raw_data"
PACKAGE = RAW / "sheth_2026"


def load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RAW / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = load("sheth_rows")
S = C.segment
R = C.references_of
PLAIN, COMPLEX = C.PARTS
ROWS = {"plain": 42605, "complex": 42207}
STEMS = [part.stem + end for part in C.PARTS for end in ("", "-sanskrit")]
COLUMNS = {"form": 2, "gloss": 3, "native": 4, "notes": 6, "source": 7, "etymology": 9, "tags": 14}


def table(path, delimiter="\t"):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def source_rows(stem):
    with (RAW.parent / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@pytest.fixture(scope="module")
def articles():
    return list(C.snapshot())


@pytest.fixture(scope="module")
def built(articles, tmp_path_factory):
    """One full run of the importer into a scratch folder (about a minute)."""
    output = tmp_path_factory.mktemp("sheth")
    reports, results = C.run(output, 20261231)
    return output, reports, results


@pytest.fixture(scope="module")
def parser(articles):
    return C.make_parser(articles)


@pytest.fixture(scope="module")
def parse(parser):
    return lambda body, key="": parser.parse(f"<div>{body}</div>", key)


@pytest.fixture(scope="module")
def read(parse, parser):
    """The rows of an article made up for a test, each as a dictionary."""
    def rows(body):
        key = "sheth1923:p0:e9"
        entries = parse(body, key)
        builder = C.Builder(parser, {key: ("", "")})
        audit = builder.article({"entry_key": key, "page": 0, "ordinal": 9}, entries, parser.tokens)
        assert not audit["unresolved"], audit
        names = ("language", "form", "gloss", "native", "notes", "etymology", "key", "variant", "parent", "tags")
        return [dict(zip(names, (row[i] for i in (0, 2, 3, 4, 6, 9, 10, 11, 13, 14)))) for row in builder.rows]
    return rows


@pytest.mark.parametrize("part", C.PARTS, ids=lambda part: part.name)
def test_installed_files_are_what_the_importer_writes(built, part):
    output, reports, _ = built
    for stem in (part.stem, part.stem + "-sanskrit"):
        assert (output / f"{stem}.csv").read_bytes() == (RAW.parent / f"{stem}.csv").read_bytes()
    comparisons = ROOT / f"data/other/comparisons/{part.stem}-sanskrit.csv"
    assert (output / f"{part.name}-comparisons.csv").read_bytes() == comparisons.read_bytes()
    for kind in ("report", "sample"):
        name = f"{part.name}-{kind}.json"
        assert (output / name).read_text(encoding="utf-8") == (PACKAGE / name).read_text(encoding="utf-8")
    with gzip.open(output / f"{part.name}-audit.jsonl.gz") as new, \
            gzip.open(PACKAGE / f"{part.name}-audit.jsonl.gz") as old:
        assert new.read() == old.read()
    assert reports[part.stem]["counts"]["rows"] == len(source_rows(part.stem)) == ROWS[part.name]


def test_every_article_is_accounted_for(articles, built):
    results = built[2]
    assert Counter(article["status"] for article in articles) == {PLAIN.status: 31501, COMPLEX.status: 10137}
    assert [article["entry_key"] for article, *_ in results] == [article["entry_key"] for article in articles]
    without = {article["entry_key"] for article, audit, rows, _ in results if not rows}
    # the ends of three articles that DDSA cuts in two, and the copies of eight that it has twice
    assert without == {f"sheth1923:{key}" for key in ("p133:e24", "p281:e20", "p636:e41", *S.REPEATED)}
    assert all(audit["status"] == ("installed-input" if rows else "audit-only") for _, audit, rows, _ in results)
    left = {audit["entry_key"]: audit["unresolved"] for _, audit, _, _ in results if audit["unresolved"]}
    assert left == {}, "text that no rule reads"


def test_gone_rows_lead_to_the_same_word():
    """data/other/form_aliases keeps the addresses of rows that the book has only once."""
    words = {row[10]: row[2] for stem in STEMS for row in source_rows(stem)}
    gone = table(ROOT / "data/other/form_aliases/20270101-sheth.csv", ",")
    assert len(gone) == 24
    for row in gone:
        old, new = row["Retired_Source_Key"], row["Target_Source_Key"]
        assert old not in words and new in words
        assert old.endswith(":sanskrit") == new.endswith(":sanskrit")


def test_rows_have_registered_metadata_parents_and_clean_text():
    rows = [row for part in C.PARTS for row in source_rows(part.stem)]
    keys = {row[10] for row in rows}
    assert len(keys) == len(rows)
    dialects = {row["Tag"]: row["Language_ID"] for row in table(ROOT / "cldf/dialects.csv", ",")}
    assert set(row[0] for row in rows) == {"Pk", "Ap", "As"}
    works = set(C.catalogue.LABELS)
    for row in rows:
        assert row[2] and row[4] and row[7].startswith("sheth1923[DDSA web page "), row
        assert not re.search(r"°[।|]|[|<>{}\u093c]", row[4]) and "�" not in "".join(row), row
        assert not re.search(r"°[।|]|[<>{}]|\s{2}|^\s|\s$|---", row[3]), row
        assert not row[11] or row[11] in keys
        assert all(key in keys for key in row[13].split("|") if key)
        assert not (row[11] and row[13]) and not row[1] and not row[8], row
        for tag in row[14].split():
            assert not tag.startswith("dialect:") or dialects[tag] == row[0]
            assert not tag.startswith("Sheth:") or tag in works, tag
        kind, relation = row[10].split(":", 3)[3], {"compound", "derived"} & set(row[14].split())
        if "paradigm" in kind:
            assert row[13] and relation == {"derived"} and "Printed" in row[9], row
            assert not row[3] or row[9].startswith("Printed feminine"), row  # अजरामरा, आहीरी
        elif "sub" in kind:  # a second spelling hangs on the first one, not on the headword
            assert bool(row[13]) != bool(row[11]) and len(relation) == 1, row
        else:  # a headword has a parent only where DDSA made an article of a compound
            assert bool(row[13]) == bool(relation), row


@pytest.mark.parametrize("stem", STEMS)
def test_every_form_has_a_sound_profile_route(stem):
    import io
    import make_cldf
    errors = io.StringIO()
    parsed, stats = make_cldf.parse_file(str(RAW.parent / f"{stem}.csv"), errors, file_num=stem)
    assert not errors.getvalue()
    assert len(parsed) == stats["converted"] == len(source_rows(stem))
    assert not any("�" in row.form for row in parsed)


@pytest.fixture(scope="module")
def by_key(built):
    return {row[10]: row for _, _, rows, _ in built[2] for row in rows}


CASES = table(PACKAGE / "cases.tsv")


@pytest.mark.parametrize("case", CASES, ids=[f"{case['class']}-{case['key'].split(':', 1)[1]}" for case in CASES])
def test_reading_that_once_went_wrong(case, by_key):
    """One or more places for each kind of error found while the output was read against the book."""
    assert by_key[case["key"]][COLUMNS[case["column"]]] == case["value"]


# ------------------------------------------------------------------ signs and letters

@pytest.mark.parametrize("ddsa, right", [
    ("छ: दिन", "छः दिन"), ("मन:पर्यव", "मनःपर्यव"),  # the visarga typed as a colon
    ("थिः 'एसो'", "थि; 'एसो'"),  # and the semicolon before an example taken for a visarga
    ("मज्भ", "मज्झ"), ("गव्भ", "गब्भ"), ("अङ्ग", "अङ्ग"), ("अङग", "अङ्ग"),
    ("ा्", "ा"), ("काी", "की"), ("किी", "की"),
])
def test_signs(ddsa, right):
    assert S.repair_signs(ddsa) == right


def test_a_colon_after_a_space_or_a_nasal_stays():
    assert S.repair_signs("ये हैं: एक") == "ये हैं: एक"


MARKUP = "<div><hw><b>अ</b> <b>a</b>, <b>इ</b> <b>i</b></hw> गुरू और गुरू</div>"


def test_repairs_must_match_the_frozen_text_once(monkeypatch):
    monkeypatch.setitem(S.REPAIRS, "p0:e1", [("नहीं", "है")])
    with pytest.raises(ValueError, match="no longer matches"):
        S.repaired(MARKUP, "sheth1923:p0:e1")
    monkeypatch.setitem(S.REPAIRS, "p0:e1", [])
    monkeypatch.setitem(S.DEFINITIONS, "p0:e1", [(0, "गुरू", "गुरु")])
    with pytest.raises(ValueError, match="2 times"):
        S.repaired(MARKUP, "sheth1923:p0:e1")
    monkeypatch.setitem(S.DEFINITIONS, "p0:e1", [(2, "गुरू", "गुरु")])
    assert S.repaired(MARKUP, "sheth1923:p0:e1")[0].count("गुरु") == 1
    monkeypatch.setitem(S.DEFINITIONS, "p0:e1", [(0, "गुरू और", "गुरु और"), (1, "गुरू", "गुरु")])
    with pytest.raises(ValueError, match="corrected twice"):
        S.repaired(MARKUP, "sheth1923:p0:e1")


def test_headwords_are_corrected_by_their_number_and_lost_ones_come_last(monkeypatch):
    monkeypatch.setitem(S.HEADWORDS, "p0:e1", [(2, "इ", "ई"), (3, "", "उ")])
    markup, issues = S.repaired(MARKUP, "sheth1923:p0:e1")
    assert [native for native, _ in S.headwords(markup, "sheth1923:p0:e1")[0]] == ["अ", "ई", "उ"]
    assert issues == ["repaired-by-hand:इ>ई", "repaired-by-hand:>उ"]
    for wrong in [(1, "इ", "ई"), (3, "इ", "ई"), (2, "", "उ")]:
        monkeypatch.setitem(S.HEADWORDS, "p0:e1", [wrong])
        with pytest.raises(ValueError, match="headword"):
            S.repaired(MARKUP, "sheth1923:p0:e1")


def test_corrections_change_a_whole_word_only(monkeypatch):
    monkeypatch.setitem(S.DEFINITIONS, "p0:e2", [(0, "मेघा", "मेधा")])
    markup, issues = S.repaired("<div><hw><b>अ</b><b>a</b></hw> मेघा, मेघावी</div>", "sheth1923:p0:e2")
    assert markup.endswith("मेधा, मेघावी</div>") and issues == ["definition-corrected:मेघा>मेधा"]


def test_tables_name_articles_and_have_no_empty_or_repeated_corrections(articles):
    status = {article["entry_key"].split(":", 1)[1]: article["status"] for article in articles}
    for name in ("headwords", "definition-words", "quotation-words", "sanskrit-words"):
        seen = set()
        for row in table(PACKAGE / f"{name}.tsv"):
            assert row["printed"] and row["ddsa"] != row["printed"] and (row["ddsa"] or name == "headwords"), row
            place = row["article"], row["nth"], row["ddsa"] if name != "headwords" else ""
            assert row["article"] in status and place not in seen, row
            seen.add(place)
    assert set(S.REPAIRS) <= set(status)
    for names in (S.WORDS, S.JOINTS):  # kinds of error that only the articles of the second part can have
        assert {status[key] for key in names} == {COMPLEX.status}


def test_repairs_have_one_entry_for_each_article():
    """A second entry for the same article would silently replace the first."""
    text = (RAW / "sheth_segment.py").read_text(encoding="utf-8")
    body = text.split("\nREPAIRS = {\n", 1)[1].split("\n}\n", 1)[0]
    keys = re.findall(r'^    "(p\d+:e\d+)": ', body, re.M)
    assert len(keys) == len(set(keys)) == len(S.REPAIRS), [k for k, n in Counter(keys).items() if n > 1]


# ------------------------------------------------------------------ segmentation

HEAD = "<hw><b>कर</b> <b>kara</b></hw> "


def test_a_label_holds_until_the_next_one(parse, by_key):
    entry, = parse(HEAD + "<category>पुं</category> <definition>१ हाथ</definition>। <definition>२ किरण</definition>। "
                   "<definition>३ वि. करनेवाला</definition>।")
    assert entry.tags == ["noun", "m"]
    assert [(sense.number, sense.gloss, sense.tags) for sense in entry.senses] == [
        ("१", ["हाथ"], []), ("२", ["किरण"], []), ("३", ["करनेवाला"], ["adj"])]
    # अंजण: "पुं" before the first meaning, "५ न." before the fifth of twelve
    tags = [by_key[f"sheth1923:p8:e1:s{i}:v1"][14].split()[:2] for i in range(1, 13)]
    assert tags == [["noun", "m"]] * 4 + [["noun", "n"]] * 8


def test_compounds_and_verb_forms_are_entries_and_forms_of_their_own(parse):
    entries = parse(HEAD + "<category>सक</category> <etymology>कृ</etymology> करना <reference>(हे ४, ६५)</reference>। "
                    "करइ <reference>(महा)</reference>। वकृ. करंत <reference>(गउड)</reference>। "
                    "°यल पुं <etymology>°तल</etymology> हथेली <reference>(कुमा)</reference>।")
    head, compound = entries
    assert [form.native for form in head.forms] == ["करइ", "करंत"]
    assert compound.kind == "compound" and compound.printed == ["°यल"] and compound.senses[0].gloss == ["हथेली"]


def test_a_compound_in_a_paragraph_of_its_own_hangs_on_the_headword_before(by_key):
    """"°यारिआ … °उत्त … °कुमार" (p18:e1) goes on with अग्गि 'fire', the last article of the page before."""
    headword = "sheth1923:p17:e35:s1:v1"
    assert by_key[headword][4] == "अग्गि"
    rows = [row for key, row in by_key.items() if key.startswith("sheth1923:p18:e1:") and ":s1:v1" in key]
    assert [row[4] for row in rows[:3]] == ["अग्गिआरिआ", "अग्गिउत्त", "अग्गिकुमार"]
    assert {row[13] for row in rows} == {headword}


H1 = "<hw><b>अ</b><b>a</b></hw>"
ARTICLES = {  # markup -> [(key, language, native, gloss, tags)]
    "brace and language before the label": (
        "<hw><b>एवं</b><b>ēvam</b>, <b>एव</b><b>ēva</b></hw> } <reference>(अप)</reference><category>अ</category>"
        "इस प्रकार<reference>(हे ४, ३)</reference>।",
        ["s1:v1 Ap एवं|इस प्रकार|indecl Sheth:हे", "s1:v2 Ap एव|इस प्रकार|indecl Sheth:हे"]),
    "a language label stands alone": (
        H1 + "<category>वि</category><definition>१ पहला<reference>(अप १२)</reference></definition>"
        "<definition>२ <reference>(शौ)</reference>दूसरा</definition>",
        ["s1:v1 Pk अ|पहला|adj", "s2:v1 Pk अ|दूसरा|adj dialect:Pk:s:Shauraseni"]),
    "a language label inside a sense": (
        H1 + "<category>वि</category><definition>१ पहला</definition><definition><meaning>२ <category>(अप) पुं</category>"
        "दूसरा</meaning></definition>",
        ["s1:v1 Pk अ|पहला|adj", "s2:v1 Ap अ|दूसरा|noun m"]),
    "a reference without its bracket": (
        H1 + "तदासक्त विपा १, २; राज)", ["s1:v1 Pk अ|तदासक्त|Sheth:विपा Sheth:राज"]),
    "works follow their sense, and दे names no work": (
        H1 + "<reference>(अप)</reference><category>वि</category><etymology>दे</etymology><definition>१ पहला"
        "<reference>(हे १)</reference></definition><definition>२ <category>पुं</category>दूसरा<reference>(गा २)"
        "</reference></definition>",
        ["s1:v1 Ap अ|पहला|adj Sheth:हे", "s2:v1 Ap अ|दूसरा|noun m Sheth:गा"]),
    "an element that is no label": (H1 + "<category>१ गाढा लाल ।</category>", ["s1:v1 Pk अ|गाढा लाल|"]),
    "a meaning inside a definition": (
        H1 + "<category>अ</category><definition><meaning>१ निषेध</meaning><reference>(सुर ७)</reference></definition>"
        "<definition><meaning>२ विरोध</meaning></definition>",
        ["s1:v1 Pk अ|निषेध|indecl Sheth:सुर", "s2:v1 Pk अ|विरोध|indecl"]),
    "a quoted word that the definition needs": (
        "<hw><b>उवह</b> <b>uvaha</b></hw><category>अ</category><etymology>दे</etymology>'देखो' अर्थं को बतलानेवाला अव्यय"
        "<reference>(षड्)</reference>।", ["s1:v1 Pk उवह|'देखो' अर्थ को बतलानेवाला अव्यय|indecl Sheth:षड्"]),
    "a compound inside the definition": (
        "<hw><b>णड</b><b>ṇaḍa</b></hw><category>पुं</category><etymology>नट</etymology><definition>१ नट । °खाइया स्त्री"
        "<etymology>°खादिता</etymology>दीक्षा-विशेष</definition>",
        ["s1:v1 Pk णड|नट|noun m", "sub:1:s1:v1 Pk णडखाइया|दीक्षा-विशेष|noun f compound"]),
}


@pytest.mark.parametrize("body, expected", ARTICLES.values(), ids=ARTICLES)
def test_article(read, body, expected):
    rows = read(body)
    assert [f"{row['key'][16:]} {row['language']} {row['native']}|{row['gloss']}|{row['tags']}" for row in rows] == expected
    for row in rows:  # a second spelling hangs on the first, a compound on its headword
        assert row["variant"] == (rows[0]["key"] if row["key"].endswith("v2") else "")
        assert row["parent"] == (rows[0]["key"] if ":sub:" in row["key"] else "")


def test_equivalents_stay_with_their_own_word(read):
    head, compound = read("<hw><b>णड</b><b>ṇaḍa</b></hw><category>पुं</category><etymology>नट</etymology>नट। °खाइया स्त्री "
                          "<etymology>°खादिता</etymology>दीक्षा-विशेष")
    assert (head["etymology"], compound["etymology"]) == ("नट", "°खादिता")
    assert read("<hw><b>°अ</b><b>°a</b></hw><category>वि</category><etymology>°ज</etymology>उत्पन्न, जात")[0][
        "etymology"] == "°ज"


@pytest.mark.parametrize("body, notes", [
    ("<definition>१ पहला</definition><definition>२ <var>देखो इ</var></definition>",
     ["", "Source cross-reference: देखो इ"]),
    ("<var>देखो इ</var><definition>२ दूसरा</definition>", ["Source cross-reference: देखो इ", ""]),
    ("ऊपर देखो<reference>(पउम २, ६३)</reference>।", ["Source cross-reference: ऊपर देखो"]),
    ("<var>देखो पउम;</var> 'जहा पोमं जले जायं'<reference>(उत्त २५, २७)</reference>।",
     ["'जहा पोमं जले जायं' Source cross-reference: देखो पउम"]),
])
def test_see_is_no_definition_and_belongs_to_its_sense(read, body, notes):
    rows = read(H1 + body)
    assert [row["notes"] for row in rows] == notes
    assert all(not row["gloss"] for row in rows if "देखो" in row["notes"])


# ------------------------------------------------------------------ cited works

@pytest.fixture(scope="module")
def works():
    return R.CitedWorks()


@pytest.mark.parametrize("reference, tags", [
    ("(महा, कप्प)", "Sheth:महा Sheth:कप्प"),  # a comma for the semicolon
    ("(औप प्रासू १५१)", "Sheth:औप Sheth:प्रासू"),  # no sign at all
    ("(उप ७२८; टी)", "Sheth:उप:commentary"),
    ("(ठा ४, २; पत्र २२६)", "Sheth:ठा"),
    ("(नाट — मृच्छ ३५; सुपा ३४)", "Sheth:नाट Sheth:नाट:मृच्छ Sheth:सुपा"),
])
def test_references_that_ddsa_misprints(works, reference, tags):
    assert works.tags("sheth1923:p0:e0", [reference])[0] == tags.split()


def test_a_bracket_that_names_no_work_gives_a_claim_without_a_tag(works):
    tags, claims = works.tags("sheth1923:p170:e34", ["(दे)"])
    assert not tags and [claim["status"] for claim in claims] == ["no-reference"]
    assert works.tags("sheth1923:p0:e0", ["(दे १)"])[0] == ["Sheth:दे"]


def test_a_passage_of_the_table_that_is_not_found_stops_the_import():
    reader = R.CitedWorks()
    article = next(iter(reader.passages))
    with pytest.raises(ValueError, match="without a match"):
        reader.check([article])


def test_labels_are_no_works(works):
    for label in ("(मा)", "(शौ)", "(पै)", "(अप)"):
        assert not works.tags("sheth1923:p0:e0", [label])[0]


# ------------------------------------------------------------------ the readings checked in the book

def test_table_of_readings_names_articles_and_known_kinds(articles):
    keys = {article["entry_key"].split(":", 1)[1] for article in articles}
    kinds = Counter()
    for row in table(PACKAGE / "print-review.tsv"):
        assert row["article"] in keys, row
        kinds[row["kind"]] += 1
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")
    assert all(f"| `{kind}` | {count} |" in readme for kind, count in kinds.items()), dict(kinds)


# ------------------------------------------------------------------ the build

def test_source_only_build_preserves_homographs_variants_and_stable_ids(tmp_path, monkeypatch):
    import burushaski_comparisons
    import cognate_sets
    import make_cldf
    import unify_cldf
    from assign_form_ids import assign_ids

    def rows(path):
        return table(path, ",")

    installed = [row for part in C.PARTS for row in source_rows(part.stem)]  # a compound of one may belong to a word of the other
    empty = ["data/cdial/cdial.csv", "data/munda/forms.csv", "data/dedr/dedr_new.csv", "data/dedr/pdr.csv",
             make_cldf.MERRIAM_DRAVIDIAN_DB_FILE, "data/dbia/forms.csv", "data/cdial/params.csv",
             "data/munda/params.csv", "data/dedr/params.csv", "data/dbia/params.csv", "data/etymologies.csv",
             *make_cldf.WESTERN_SURVEY_FILES, *make_cldf.MANUAL_SURVEY_FILES]
    for name in empty:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "cldf").mkdir()
    for name in ["cldf/languages.csv", "cldf/dialects.csv", *(f"data/other/forms/{part.stem}.csv" for part in C.PARTS)]:
        shutil.copyfile(ROOT / name, tmp_path / name)
    (tmp_path / "data/nuristani_cognates.csv").write_text("Ancestor_ID\n")
    for name in ["data/cross-family-comparisons.csv", "data/manual-cross-family-comparisons.csv",
                 "data/dbia/comparisons.csv"]:
        (tmp_path / name).write_text(",".join(make_cldf.CROSS_FAMILY_COLUMNS) + "\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cognate_sets, "FOLDER", tmp_path / "data/cognate-sets")
    for name in ["lang_set", "param_set", "included_params"]:
        monkeypatch.setattr(make_cldf, name, set())
    make_cldf.main()
    compiled = rows("cldf/forms.csv")
    assert not Path("errors.txt").read_text()
    by_key = {row["Entry_Key"]: row for row in compiled}
    assert set(by_key) == {row[10] for row in installed} and len(compiled) == len(installed)
    parents = [(row, row["Variant_Of_Key"] or row["Derivation_Parent_Keys"]) for row in compiled]
    expected = {(row["ID"], by_key[parent]["ID"]) for row, parent in parents if parent}
    Path("data/strand_oia_redirects.csv").write_text("Strand_ID,CDIAL_ID\n")
    monkeypatch.setattr(unify_cldf, "load_burushaski_catalog", lambda: [])
    monkeypatch.setattr(unify_cldf, "append_burushaski_comparisons",
                        lambda r: burushaski_comparisons.append_comparisons(r, tmp_path / "cldf/comparisons.csv"))
    monkeypatch.setattr(unify_cldf, "write_burushaski_comparison_audit",
                        lambda r: burushaski_comparisons.write_audit(r, tmp_path / "data/burushaski-audit.csv"))
    unify_cldf.main()
    unified, edges = rows("cldf/forms.csv"), rows("cldf/edges.csv")
    assert len(unified) == len(installed)
    assert {(edge["Child_ID"], edge["Parent_ID"]) for edge in edges} == expected and len(edges) == len(expected)
    assert {edge["Kind"] for edge in edges} == {"variant", "derived"}
    keys = {row["ID"]: row["Entry_Key"] for row in compiled}
    ids, registry = assign_ids(unified, [], keys)
    changed = [dict(row, Form=row["Form"] + "x", Original=row["Original"] + "x", Gloss=row["Gloss"] + " corrected")
               for row in reversed(unified)]
    assert assign_ids(changed, registry, keys)[0] == ids
