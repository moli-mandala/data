"""Where the Burushaski words belong: the three tables of raw_data/burushaski_links_2026."""

import csv
import importlib.util
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

import compiled

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/burushaski_links_2026"
SIDECARS = ROOT / "data/other/forms/etymologies"

SPEC = importlib.util.spec_from_file_location("burushaski_links", PACKAGE / "build_links.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


@pytest.fixture(scope="module")
def words():
    return [line for table in ("words.tsv", "second-look.tsv") for line in source.read(PACKAGE / table, delimiter="\t")]


@pytest.fixture(scope="module")
def loans():
    return source.read(PACKAGE / "loans.tsv", delimiter="\t")


@pytest.fixture(scope="module")
def links():
    """Every link of the three tables. Raises if a word no longer has the form or meaning of its table."""
    result = source.links()
    for stem, own in source.loans()[0].items():
        result.setdefault(stem, []).extend(own)
    return result


def test_etymology_files_hold_the_tables(links):
    def comparable(lines):
        # A rebuild writes the permanent address of a foreign word in place of the name of its record.
        address = compiled.form_ids()
        return sorted(sorted({**line, "Etymon_ID": address.get(line["Etymon_ID"], line["Etymon_ID"])}.items())
                      for line in lines)

    for stem, own in links.items():
        installed = [line for line in source.read(SIDECARS / f"{stem}.csv") if line["Source"].startswith(source.SOURCE)]
        assert comparable(installed) == comparable(own), stem


def test_foreign_words_are_installed_and_used(loans):
    with source.DONORS.open(encoding="utf-8", newline="") as stream:
        donors = list(csv.reader(stream))
    assert donors == source.loans()[1]
    used = [line["Donor"] for line in loans if line["Donor"].startswith("loan-bur-")]
    assert sorted(row[0] for row in donors) == sorted({*used, *(row[0] for row in source.KEPT)})
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as stream:
        languages = {row["ID"] for row in csv.DictReader(stream)}
    assert {line["Donor_Language"] for line in loans if line["Donor"]} <= languages
    # A loan of Berger's without a foreign word says why.
    assert all(line["Note"] for line in loans if not line["Donor"])


def test_a_word_has_one_origin(links, words, loans):
    lines = [line for own in links.values() for line in own]
    kinds = {}
    for line in lines:
        kinds.setdefault(line["Form_ID"], Counter())[line["Kind"]] += 1
    assert all(count == 1 or kind == "component" for found in kinds.values() for kind, count in found.items())
    # A word is either formed in Burushaski or borrowed, and nothing leads to itself.
    assert not {line["Word"] for line in words} & {line["Word"] for line in loans if line["Donor"]}
    assert all(line["Form_ID"] != line["Etymon_ID"] for line in lines)


def test_no_word_leads_back_to_itself(links):
    """Two words that are each derived from the other would be an etymology in a circle."""
    parents = {}
    for own in links.values():
        for line in own:
            parents.setdefault(line["Form_ID"], set()).add(line["Etymon_ID"])
    address = {key: word[0] for key, word in source.berger().items()}
    for row in source.read(ROOT / "data/other/forms/raw_data/berger_reading_2026/reading.csv"):
        if upper := row["of"] or row["base"]:
            parents.setdefault(address[row["key"]], set()).add(address[upper])
    for word in parents:
        above, todo = set(), set(parents[word])
        while todo:
            step = todo.pop()
            assert step != word, word
            if step not in above:
                above.add(step)
                todo |= parents.get(step, set())


def test_representative_words(words, loans):
    of = {(line["Source"], line["Word"]): line for line in words}
    # ‘cow’ of Yoshioka and of the Linguistic Survey is Berger's buá.
    cow = [of["20260726-yoshioka-eastern-burushaski", "yoshioka-entry-341"],
           of["20260813-grierson-lsi", "grierson-lsi1928:BURUSHASKI-85_cow-1"]]
    assert [(unicodedata.normalize("NFC", line["Form"]), line["Kind"], line["Berger_Form"]) for line in cow] == [
        ("buá", "variant", "buá"), ("buvā", "variant", "buá")]
    # A word that the survey of 1992 has from Yasin leads to the Yasin form, where Berger cites one.
    reading = {row["key"]: row for row in source.read(ROOT / "data/other/forms/raw_data/berger_reading_2026/reading.csv")}
    kinds = Counter((line["Dialect"] in {"ThuiYasin", "YasinCenter"}, reading.get(line["Berger"], {}).get("kind"))
                    for line in words if line["Source"] == "20230416-northern" and line["Kind"] == "variant")
    assert {key: count for key, count in kinds.items() if key[1]} == {
        (True, "yasin"): 294, (True, "entry"): 26, (False, "entry"): 1216, (False, "variant"): 7}
    # The others are words that Berger lacks, such as ‘roof’, and lead to Lorimer's Yasin vocabulary or to Yoshioka.
    roof = [line for line in words if line["Source"] == "20230416-northern" and line["Gloss"] == "roof"
            and line["Berger"] == "lorimer1962:šolt"]
    assert {line["Dialect"] for line in roof} == {"ThuiYasin", "YasinCenter"}
    # A compound leads to its parts, in order; the homonym is the one that Berger numbers.
    gusset = of["20260726-berger-auto", "berger-entry-3687"]
    assert (gusset["Form"], gusset["Kind"], gusset["Berger_Form"]) == ("haġurċáp", "component", "haġúr + sap")
    hoof = source.words()[gusset["Berger"].split(" + ")[1]]
    assert hoof[2].startswith("hoof")
    lent = {line["Form"]: line for line in loans}
    # Berger cites Shina, Khowar and Urdu beside the Turkic word from which the choga has its name.
    assert (lent["śuqá"]["Donor_Language"], lent["śuqá"]["Donor_Form"]) == ("TurkicUnspec", "coka")


def test_links_name_the_version_of_claude(links):
    """Loans, the links of new sources and those of the second look do, those of the first round from before the rule do not."""
    second = {source.words()[line["Word"]][0] for line in source.read(PACKAGE / "second-look.tsv", delimiter="\t")}
    for stem, own in links.items():
        for line in own:
            named = stem in source.NEW or line["Form_ID"] in second or line["Kind"] == "borrowed"
            assert line["Source"].endswith(";" + source.CLAUDE) == named, line
    keys = {line.partition("{")[2].strip().rstrip(",") for line in (ROOT / "cldf/sources.bib").open(encoding="utf-8")
            if line.startswith("@")}
    assert source.CLAUDE in keys


def test_built_tables_hold_the_reviewed_links(links):
    donors = [row[0] for row in source.loans()[1]]
    if compiled.awaits_rebuild("where the Burushaski words belong", donors):
        return
    for own in links.values():
        for line in own:
            target = compiled.home(compiled.form_ids().get(line["Etymon_ID"], line["Etymon_ID"]))
            assert any((link["Parent_ID"], link["Kind"]) == (target, line["Kind"])
                       for link in compiled.links_of(line["Form_ID"])), line
