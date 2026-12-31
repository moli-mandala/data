import csv
import importlib.util
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DBIA = ROOT / "data" / "dbia"
ALIASES = ROOT / "data/other/form_aliases/20261231-dbia.csv"


def load_parser():
    spec = importlib.util.spec_from_file_location("dbia_parse", DBIA / "parse.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_words():
    """The installed words: ``{key: (language, article, form, gloss, notes, variant of, tags)}``."""
    with (DBIA / "forms.csv").open(encoding="utf-8", newline="") as handle:
        return {row[10]: (*row[:4], row[6], row[11], row[14]) for row in csv.reader(handle)}


def test_every_article_and_part_is_extracted_and_audited():
    parser = load_parser()
    entries = parser.extract_entries((DBIA / "dbia.txt").read_text(encoding="utf-8"))
    numbers = [(number, letter) for number, letter, _page, _text in entries]

    assert numbers == sorted(set(numbers))
    assert {number for number, _letter in numbers} == set(range(1, 338))
    assert {number for number, letter in numbers if letter} == {79, 233, 240, 269, 316, 323}
    assert len(entries) == 343
    # The donor that article 240 prints after part b is that of both parts.
    texts = {f"{number}{letter}": text for number, letter, _page, text in entries}
    assert "Skt. pața-" in texts["240a"] and "Skt. pața-" in texts["240b"]
    assert "sackcloth" not in texts["240a"]

    with (DBIA / "parse_audit.csv").open(encoding="utf-8") as handle:
        audit = list(csv.DictReader(handle))
    missing = {row["Number"] for row in audit if row["Decision"] == "OCR entry boundary not recoverable"}
    assert not missing
    assert {"dbia18", "dbia22", "dbia40", "dbia43", "dbia51", "dbia300"} <= {
        row["DBIA_ID"] for row in audit
    }


def test_dbia_articles_are_blank_loan_sets_and_only_open_ones_are_compared():
    with (ROOT / "data" / "dravidian-loan-sets.csv").open(encoding="utf-8") as handle:
        sets = {row["Set_ID"]: row for row in csv.DictReader(handle)}
    with (ROOT / "data" / "cdial" / "params.csv").open(encoding="utf-8") as handle:
        cdial_ids = {row[0] for row in csv.reader(handle)}
    with (DBIA / "params.csv").open(encoding="utf-8") as handle:
        params = {row[0]: row for row in csv.reader(handle)}
    with (DBIA / "comparisons.csv").open(encoding="utf-8") as handle:
        comparisons = list(csv.DictReader(handle))

    assert len(params) == 343
    assert {(row[1], row[2]) for row in params.values()} == {("", "PDr")}
    # A set with a settled donor is linked to it as a loan, so it needs no comparison.
    assert {row["Entry_ID"]: row["Compared_Entry_ID"] for row in comparisons} == {
        set_id: row["Donor_ID"] for set_id, row in sets.items()
        if set_id in params and row["Decision"] == "open" and row["Donor_ID"]
    } == {
        "dbia73": "4053", "dbia80": "2740", "dbia104": "3893", "dbia134": "5329",
        "dbia184": "5566", "dbia196": "6215", "dbia336": "12115",
    }
    assert {row["Compared_Entry_ID"] for row in comparisons} <= cdial_ids
    assert {row["Relation"] for row in comparisons} == {"loan"}
    assert {row["Direction"] for row in comparisons} == {"entry-from-compared"}
    assert {row["Confidence"] for row in comparisons} <= {"high", "medium", "low"}
    assert all(row["Evidence"].strip() for row in comparisons)


def test_a_citation_gives_one_row_for_each_word():
    parser = load_parser()

    def read(language, *citations):
        rows = [
            row for number, text in enumerate(citations, 1)
            for row in parser.citation_rows({
                "Source_Key": f"key-{number}", "DBIA_ID": "dbia1", "Language": language,
                "Citation": text, "Note": "",
            }, "dbia[p. 9, no. 1]")
        ]
        parser.resolve_idem(rows)
        assert {(row[1], row[7]) for row in rows} == {("dbia1", "dbia[p. 9, no. 1]")}
        return [
            (row[10], row[0], row[2], row[3], row[6], row[11], row[14].removeprefix("loanword").strip())
            for row in rows
        ]

    # Optional letters give a variant, and a label belongs to the word after it.
    assert read("Te", "kup(p)asamu, kubusamu, (K also) kūsamu = half-jacket, woman's bodice") == [
        ("key-1", "Telugu", "kupasamu", "half-jacket, woman's bodice", "printed kup(p)asamu", "", ""),
        ("key-1:2", "Telugu", "kuppasamu", "half-jacket, woman's bodice", "printed kup(p)asamu",
         "key-1", ""),
        ("key-1:3", "Telugu", "kubusamu", "half-jacket, woman's bodice", "", "", ""),
        ("key-1:4", "Telugu", "kūsamu", "half-jacket, woman's bodice", "K. also", "", ""),
    ]
    # Forms without a meaning have that of the word before, and id. repeats the one before that.
    assert read("Ko", "da·cn = beggar | da·c (fem.) // < da·c-y", "artm (obl. art(t)-) = id.") == [
        ("key-1", "Kota", "da·cn", "beggar", "", "", ""),
        ("key-1:2", "Kota", "da·c", "beggar", "", "", "f"),
        ("key-2", "Kota", "artm (art-, artt-)", "beggar", "", "", "obl"),
    ]
    assert read("Ka", "saḍlu = to relax | saḍilcu, saḍlisu (caus.)")[1:] == [
        ("key-1:2", "Kannada", "saḍilcu", "to relax", "", "", "caus"),
        ("key-1:3", "Kannada", "saḍlisu", "to relax", "", "", "caus"),
    ]
    # Tamil verbs have the class tags of DEDR's, and dialect labels its dialects.
    assert read("Ta", "caki (-pp-, -tt-) = to endure") == [
        ("key-1", "Tam", "caki", "to endure", "(-pp-, -tt-)", "", "verb Tamil-class-6 strong"),
    ]
    assert read("Go", "gohk (pl.), (Pat.) gohku = wheat") == [
        ("key-1", "Gondi", "gohk", "wheat", "", "", "pl"),
        ("key-1:2", "chanda", "gohku", "wheat", "Pat.", "", ""),
    ]
    assert read("Kod", "go·due (? go·dve) = wheat", "? go·dve = id.") == [
        ("key-1", "Kodagu", "go·due", "wheat", "? go·dve", "", ""),
        ("key-2", "Kodagu", "go·dve", "wheat", "printed with a question mark", "", "uncertain"),
    ]


def test_words_are_those_of_the_reviewed_citations():
    parser = load_parser()
    with (DBIA / "citations.csv").open(encoding="utf-8", newline="") as handle:
        citations = {row["Source_Key"]: row for row in csv.DictReader(handle)}
    words = read_words()
    assert (len(citations), len(words)) == (1828, 3345)
    assert citations.keys() == {key.split(":")[0] for key in words}
    for key, (language, article, form, gloss, _notes, variant_of, tags) in words.items():
        citation = citations[key.split(":")[0]]
        assert article == citation["DBIA_ID"], key
        assert language in {
            parser.BORROWER_LANGUAGES[citation["Language"]], *parser.DIALECTS.values(),
        }, key
        assert form and gloss and "loanword" in tags.split(), key
        assert not variant_of or variant_of in words, key
        # The first import stored the whole citation as the meaning.
        assert not re.match(rf"{re.escape(form.split(' (')[0])}(?!\w)", gloss), key
        assert not re.search(r"\bid\b| \| | // ", gloss), key


def test_permanent_addresses_survive_the_new_reading():
    words = read_words()
    with ALIASES.open(encoding="utf-8", newline="") as handle:
        retired = {row["Retired_Source_Key"]: row["Target_Source_Key"] for row in csv.DictReader(handle)}
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        published = {
            row["Source_Key"] for row in csv.DictReader(handle) if row["Source_Key"].startswith("dbia-")
        }
    assert len(published) >= 1692
    assert published <= words.keys() | retired.keys()
    assert not words.keys() & retired.keys()
    assert set(retired.values()) <= words.keys()


def test_old_numbered_addresses_keep_their_word():
    # Addresses such as dbia1-2 count the rows of an article, and the keys hold that number.
    places, moved = Counter(), set()
    for key, (_language, article, *_rest) in read_words().items():
        places[article] += 1
        if ":" not in key and key.rsplit("-", 1)[1] != str(places[article]):
            moved.add(article)
    # Two parts b, whose words stood in part a, and an article that lost two of its keys.
    assert moved == {"dbia240b", "dbia316b", "dbia293"}
