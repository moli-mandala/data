"""The Sheth articles that the first import held back: segmentation, repairs, rows and audit."""
import csv
import gzip
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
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


C = load("sheth_complex")
S = C.segment
R = C.references_of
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
    """One full run of the importer into a scratch folder (about 30 seconds)."""
    output = tmp_path_factory.mktemp("sheth")
    report, results = C.run(output, 20261231)
    return output, report, results


@pytest.fixture(scope="module")
def parse(articles):
    parser = C.make_parser(articles)

    def one(body, key=""):
        return parser.parse(f"<div>{body}</div>", key)
    return one


def test_installed_files_are_what_the_importer_writes(built):
    output, report, _ = built
    for stem in (C.STEM, C.SANSKRIT):
        assert (output / f"{stem}.csv").read_bytes() == (RAW.parent / f"{stem}.csv").read_bytes()
    assert (output / "comparisons.csv").read_bytes() == C.COMPARISONS.read_bytes()
    for name in ("complex-report.json", "complex-sample.json"):
        assert (output / name).read_text(encoding="utf-8") == (PACKAGE / name).read_text(encoding="utf-8")
    with gzip.open(output / "complex-audit.jsonl.gz") as new, gzip.open(PACKAGE / "complex-audit.jsonl.gz") as old:
        assert new.read() == old.read()
    assert report["counts"]["rows"] == 42210


def test_every_article_is_accounted_for(articles, built):
    _, report, results = built
    held = {article["entry_key"] for article in articles if article["status"] == "audit-only"}
    assert len(articles) == 41638 and len(held) == 10137
    assert {article["entry_key"] for article, *_ in results} == held
    without = {article["entry_key"] for article, audit, rows, _ in results if not rows}
    # two halves of a neighbour's text and a line of the page head
    assert without == {"sheth1923:p133:e24", "sheth1923:p281:e20", "sheth1923:p636:e41"}
    assert all(audit["status"] == ("installed-input" if rows else "audit-only") for _, audit, rows, _ in results)
    first = {row[10] for article in articles for row in article["rows"]}
    new = [row[10] for row in source_rows(C.STEM)]
    assert len(new) == len(set(new)) and not first & set(new)


def test_rows_have_registered_metadata_parents_and_clean_text():
    rows = source_rows(C.STEM)
    keys = {row[10] for row in rows} | {row[10] for row in source_rows("20260914-sheth")}
    dialects = {row["Tag"]: row["Language_ID"] for row in table(ROOT / "cldf/dialects.csv", ",")}
    assert Counter(row[0] for row in rows) == {"Pk": 41915, "Ap": 290, "As": 5}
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


def test_every_form_has_a_sound_profile_route(monkeypatch):
    import io
    import make_cldf
    for stem in (C.STEM, C.SANSKRIT):
        errors = io.StringIO()
        parsed, stats = make_cldf.parse_file(str(RAW.parent / f"{stem}.csv"), errors, file_num=stem)
        assert not errors.getvalue()
        assert len(parsed) == stats["converted"] == len(source_rows(stem))
        assert not any("�" in row.form for row in parsed)


@pytest.fixture(scope="module")
def by_key(built):
    return {row[10]: row for _, _, rows, _ in built[2] for row in rows}


CASES = table(PACKAGE / "complex-cases.tsv")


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


def test_repairs_must_match_the_frozen_text_once(monkeypatch):
    markup = "<div><hw><b>अ</b><b>a</b></hw> गुरू और गुरू</div>"
    monkeypatch.setitem(S.REPAIRS, "p0:e1", [("नहीं", "है")])
    with pytest.raises(ValueError, match="no longer matches"):
        S.repaired(markup, "sheth1923:p0:e1")
    monkeypatch.setitem(S.REPAIRS, "p0:e1", [])
    monkeypatch.setitem(S.DEFINITIONS, "p0:e1", [("गुरू", 0, "गुरु")])
    with pytest.raises(ValueError, match="2 times"):
        S.repaired(markup, "sheth1923:p0:e1")
    monkeypatch.setitem(S.DEFINITIONS, "p0:e1", [("गुरू", 2, "गुरु")])
    assert S.repaired(markup, "sheth1923:p0:e1")[0].count("गुरु") == 1
    monkeypatch.setitem(S.DEFINITIONS, "p0:e1", [("गुरू और", 0, "गुरु और"), ("गुरू", 1, "गुरु")])
    with pytest.raises(ValueError, match="corrected twice"):
        S.repaired(markup, "sheth1923:p0:e1")


def test_corrections_change_a_whole_word_only(monkeypatch):
    monkeypatch.setitem(S.DEFINITIONS, "p0:e2", [("मेघा", 0, "मेधा")])
    markup, issues = S.repaired("<div><hw><b>अ</b><b>a</b></hw> मेघा, मेघावी</div>", "sheth1923:p0:e2")
    assert markup.endswith("मेधा, मेघावी</div>") and issues == ["definition-corrected:मेघा>मेधा"]


def test_tables_have_no_empty_or_repeated_corrections():
    for name in ("definition-words", "quotation-words"):
        seen = set()
        for row in table(PACKAGE / f"{name}.tsv"):
            assert row["ddsa"] and row["printed"] and row["ddsa"] != row["printed"], row
            place = row["article"], row["ddsa"], row["nth"]
            assert place not in seen, row
            seen.add(place)
    held = {json.loads(line)["entry_key"].split(":", 1)[1]
            for line in gzip.open(PACKAGE / "complex-audit.jsonl.gz", "rt", encoding="utf-8")}
    for name in ("definition-words", "quotation-words", "joint-vowels"):
        assert {row["article"] for row in table(PACKAGE / f"{name}.tsv")} <= held
    assert set(S.REPAIRS) | set(S.HEADWORDS) | set(S.WORDS) <= held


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
    tags, claims = works.tags("sheth1923:p192:e7", ["(जीव)"])
    assert not tags and [claim["status"] for claim in claims] == ["no-reference"]
    assert works.tags("sheth1923:p0:e0", ["(जीव १)"])[0] == ["Sheth:जीव"]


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
    held = {article["entry_key"].split(":", 1)[1]: article["status"] == "audit-only" for article in articles}
    kinds = defaultdict(int)
    for row in table(PACKAGE / "print-review.tsv"):
        assert row["article"] in held, row
        kinds[row["kind"]] += 1
        assert row["kind"] != "installed" or not held[row["article"]], row
    readme = (PACKAGE / "README.md").read_text(encoding="utf-8")
    assert all(f"| `{kind}` | {count} |" in readme for kind, count in kinds.items()), dict(kinds)
