"""Caughley's Chepang dictionary of 2000: the source file, its audit, its meanings and its links."""

import csv
import importlib.util
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/caughley_2000"
STEM = "20270102-caughley-chepang"
KEY = "caughley2000chepang"
CLAUDE = "claude-opus-5-6"
DICTIONARIES = ("20261231-turner-nepali", "20261231-platts-urdu", "20270101-hale-1973")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def column(path, number=0):
    with open(path, encoding="utf-8", newline="") as stream:
        return {line[number] for line in csv.reader(stream) if len(line) > number}


@pytest.fixture(scope="module")
def importer():
    spec = importlib.util.spec_from_file_location("caughley_import", PACKAGE / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(importer):
    with open(FORMS / f"{STEM}.csv", encoding="utf-8", newline="") as stream:
        return [dict(zip(importer.FIELDS, row, strict=True)) for row in csv.reader(stream)]


@pytest.fixture(scope="module")
def by_key(rows):
    return {row["Entry_Key"].removeprefix(KEY + ":"): row for row in rows}


@pytest.fixture(scope="module")
def profile():
    table = Tokenizer(str(ROOT / "conversion/caughley-chepang.txt"))
    return lambda form: unicodedata.normalize("NFC", " ".join(
        table(word, column="IPA").replace(" ", "") for word in unicodedata.normalize("NFC", form).split(" ")))


def test_installed_files_are_what_the_importer_writes(importer, rows):
    built, audit = importer.build()
    importer.check(built, audit)
    assert [dict(zip(importer.FIELDS, row, strict=True)) for row in built] == rows
    assert read(PACKAGE / "audit.csv") == [{name: item[name] for name in importer.AUDIT} for item in audit]


def test_every_record_is_accounted_for(importer, rows, by_key):
    records = read(PACKAGE / "stedt.csv")
    audit = read(PACKAGE / "audit.csv")
    assert len(records) == 9286 and [item["Record"] for item in audit] == [item["Record"] for item in records]
    assert Counter(item["Status"].split(":")[0] for item in audit) == {"installed": 8954, "given again": 331, "left out": 1}
    cited = [record for row in rows if not row["Variant_Of_Key"] for record in re.findall(r"STEDT record (\d+)\]", row["Source"])]
    assert sorted(cited) == sorted(item["Record"] for item in audit if not item["Status"].startswith("left out"))
    for item in audit:  # a record that repeats another one is cited by that one's row
        if item["Status"].startswith("given again: "):
            assert importer.cite(item["Record"]) in by_key[item["Status"].split(": ")[1]]["Source"].split(";"), item
    assert len(rows) == len(by_key) == 8997 and {row["Language_ID"] for row in rows} == {"Chepang"}
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["records"] == 9286 and manifest["installed_rows"] == 8997 and manifest["corrections"] == 113


def test_repeated_records_have_the_same_word(importer):
    entries = {item["Record"]: item for item in read(PACKAGE / "stedt.csv")}
    importer.correct(entries)
    for item in read(PACKAGE / "same.csv"):
        forms = {re.sub(r"[. ]", "", entries[item[name]]["Form"]) for name in ("Record", "Same_As")}
        assert len(forms) == 1, item


def test_meanings_are_in_plain_words(rows):
    registered = column(ROOT / "cldf/tags.csv")
    for row in rows:
        tags = row["Tags"].split()
        assert {tag for tag in tags if ":" not in tag} <= registered, row
        # a verb is "to …", or an adjective in English: then it has that tag too
        assert row["Gloss"].startswith("to ") <= ("verb" in tags) and ("verb" not in tags or row["Gloss"].startswith("to ") or "adj" in tags), row
        assert not re.search(r"\((?:sp|ch|ext|gen|met|arch|myth|B|WD|ED|SW|NED|FE)\b\.?\??\)|<|\{|  |especially\w|�", row["Gloss"]), row
        # what follows "a kind of plant," names the plant; its description stands in brackets
        assert not re.match(r"a kind of [a-z ]+, (?:very |large|small|black|white|red|yellow|green|tall|edible)[a-z]*(?:,|$)", row["Gloss"]), row
    counts = Counter(tag for row in rows for tag in row["Tags"].split())
    assert sum(number for tag, number in counts.items() if tag.startswith("dialect:")) == 233
    assert {tag for tag in counts if tag.startswith("dialect:")} <= {row["Tag"] for row in read(ROOT / "cldf/dialects.csv")}


def test_links_have_one_kind_and_lead_somewhere(rows, by_key):
    words = {row["Entry_Key"] for row in rows}.union(*(column(FORMS / f"{stem}.csv", 10) for stem in DICTIONARIES))
    turner = column(ROOT / "data/cdial/params.csv")
    kinds = Counter()
    for row in rows:
        kind = [name for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys") if row[name]]
        assert len(kind) <= 1, row
        kinds.update(kind)
        assert not row["Borrowed_From_Key"] or "loanword" in row["Tags"].split(), row
        for target in filter(None, (row["Variant_Of_Key"], row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|"))):
            assert target != row["Entry_Key"] and (target in words or target.startswith("id:") and target[3:] in turner), row
        assert bool(row["Link_Source"]) == bool(set(kind) - {"Variant_Of_Key"}), row
        # a link names the dictionary, or the version of Claude that found it, or both
        assert not row["Link_Source"] or row["Link_Source"].startswith(KEY) or row["Link_Source"].split(";")[-1] == CLAUDE, row
    assert kinds == {"Derivation_Parent_Keys": 68, "Borrowed_From_Key": 355, "Variant_Of_Key": 43}
    assert sum("loanword" in row["Tags"].split() for row in rows) == 383


def test_what_the_dictionary_says_on_origins_stands_in_its_column(rows, by_key):
    remarks = {item["Record"]: item for item in read(PACKAGE / "origins.csv")}
    texts = {item["Record"]: item["Gloss"] for item in read(PACKAGE / "stedt.csv")}
    assert len(remarks) == 381 and sum(bool(row["Etymology"]) for row in rows) >= 375
    for change in read(PACKAGE / "corrections.csv"):
        if change["Column"] == "Gloss":
            texts[change["Record"]] = texts[change["Record"]].replace(change["From"], change["To"])
    assert all(item["Remark"] in texts[key] for key, item in remarks.items())
    assert by_key["484629"]["Etymology"] == "from Nepali bəḍhnu ‘increase’"
    assert by_key["482031"]["Etymology"] == "compare Nepali tipo"  # Turner has tip too, with the same meaning
    assert by_key["482031"]["Borrowed_From_Key"] == "turner1931:p283:e43" and by_key["482031"]["Link_Source"] == CLAUDE


def test_known_words(by_key):
    assert by_key["483520"]["Form"] == "pəy.sa" and by_key["483520"]["Link_Source"] == f"{KEY}[STEDT record 483520]"  # Nepali paisā
    assert by_key["482653"]["Borrowed_From_Key"] == "turner1931:p310:e19" and by_key["482653"]["Link_Source"] == CLAUDE  # da.hre, the tusked deer
    assert by_key["483521"]["Derivation_Parent_Keys"].split("|") == [f"{KEY}:483520", f"{KEY}:480767"]  # pəy.sa.ŋaʔ 'money-fish'
    assert by_key["479204"]["Tags"].split()[-4:] == ["loanword", "loan:Nepali", "loan:English", "uncertain"]  # kan.tin, English canteen
    # an entry with two forms and a meaning for each
    assert by_key["480288"]["Gloss"] == "sky god, creator spirit" and by_key["480288:2"]["Form"] == "gu.mi.ma"
    assert by_key["480288:2"]["Gloss"] == "earth goddess, creator spirit" and by_key["480288:2"]["Variant_Of_Key"] == f"{KEY}:480288"
    # an abbreviation, a dialect, and a compound that the dictionary gives twice
    assert by_key["484233"]["Gloss"] == "a kind of plant, a variety of taro (in chants)"
    assert "dialect:Chepang:chepang_bujheli:Bujheli" in by_key["486634"]["Tags"].split()
    assert by_key["486194"]["Notes"] == "also given as “behind, later time”" and by_key["486194"]["Source"].count("STEDT record") == 2
    assert "479536" not in by_key


@pytest.mark.parametrize("form, spelled", [
    ("bamh.ʔa.re", "bāmʰʔāre"), ("cəyŋh-", "cayŋʰ-"), ("hŋi.ŋat", "hŋiŋāt"), ("dhus.hmit", "dʰushmit"), ("krən.krən", "krankran"),
    ("gay.(syaʔ)", "gāy(syāʔ)"), ("hluŋ glyan-", "hluŋ glyān-"), ("kewh-", "kevʰ-"), ("ban.ha", "bānhā"), ("-ʔu", "-ʔu"), ("khor(h)", "kʰor(h)"),
    ("jhyaw-", "jʰyāv-"), ("sərh-", "sarʰ-"), ("phya.tol", "pʰyātol"), ("lonh", "lonʰ"),
])
def test_spelling(profile, form, spelled):
    assert profile(form) == unicodedata.normalize("NFC", spelled)


def test_no_letter_is_without_a_rule(rows, profile):
    assert not [row["Form"] for row in rows if "�" in profile(row["Form"])]


def test_the_sample_is_the_one_that_was_read(rows):
    sample = read(PACKAGE / "sample.csv")
    installed = {row["Entry_Key"]: row for row in rows}
    assert len(sample) == 50 and all(all(item[name] == installed[item["Entry_Key"]][name] for name in item) for item in sample)
