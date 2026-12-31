"""The Munda sources installed on 2026-12-31: rebuilds, registration, links and regressions.

One file for the batch, because its importers share ``raw_data/munda_batch_2026/common.py``.
"""
import csv
import importlib.util
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

import tags
from source_meta import SourceMeta

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
RAW = FORMS / "raw_data"
BATCH = RAW / "munda_batch_2026"

# Package -> stem -> (records in the source file, installed rows).
PACKAGES = {
    "orissa_munda_2002": {"20261231-orissa-munda": (2750, 2826)},
    "turi_osada_1991": {"20261231-osada-turi": (515, 525)},
    "kherwarian_kobayashi_2003": {"20261231-kobayashi-kherwarian": (3300, 3517)},
    "korku_nagaraja_1999": {"20261231-nagaraja-korku": (2425, 2493)},
    "gta_mahapatra_ms": {"20261231-mahapatra-gta": (1345, 1304)},
    "santali_minegishi_murmu_2001": {"20261231-minegishi-santali": (1266, 1262)},
    "munda_lexical_archive_2004": {
        "20261231-donegan-stampe-sora": (7955, 6000),
        "20261231-donegan-stampe-gutob": (3227, 2532),
        "20261231-donegan-stampe-korku": (3258, 2897),
        "20261231-donegan-stampe-juang": (3898, 1896),
        "20261231-donegan-stampe-remo": (4922, 1401),
    },
    "munda_living_2026": {
        "20261231-gutob-living": (13338, 7518),
        "20261231-gta-living": (6378, 6279),
        "20261231-remo-living": (5138, 950),
        "20261231-ho-living": (3029, 2856),
        "20261231-sora-living": (1417, 1303),
        "20261231-santali-living": (463, 480),
        "20261231-korku-living": (69, 68),
    },
    "peterson_kharia_2009": {"20261231-peterson-kharia": (6755, 7290)},
}
STEMS = [stem for stems in PACKAGES.values() for stem in stems]


def load(path):
    name = "_".join(path.relative_to(RAW).with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def rows(stem):
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def entry(key):
    """The one installed row with this Entry_Key."""
    found = [row for stem in STEMS for row in rows(stem) if row[10] == key]
    assert len(found) == 1, key
    return found[0]


def table(path, **options):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, **options))


def plain_rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@pytest.mark.parametrize("package", PACKAGES)
def test_importer_rebuilds_the_installed_files(package, monkeypatch):
    if package == "peterson_kharia_2009" and not (RAW / package / "lines.jsonl.gz").exists():
        pytest.skip("the text of the copyrighted lexicon is not in the repository")
    importer = load(RAW / package / "import_source.py")
    common = sys.modules["common"]
    built = {}

    def compare(stem, here, name, new, audit, *, install, **options):
        summary = common.finish(stem, here, name, new, audit, install=False, **options)
        assert new == rows(stem)
        assert [{k: v for k, v in item.items() if k[0] != "_"} for item in audit] == common.read_jsonl(
            here / f"{name}-audit.jsonl")
        assert summary == common.json.loads((here / f"{name}-manifest.json").read_text(encoding="utf-8"))
        assert common.sample(new, audit, options["seed"]) == common.json.loads(
            (here / f"{name}-sample.json").read_text(encoding="utf-8"))
        built[stem] = summary["source_records"], summary["installed_rows"]
        return summary

    monkeypatch.setattr(importer, "finish", compare)
    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    importer.main()
    assert built == PACKAGES[package]


@pytest.mark.parametrize("stem", STEMS)
def test_rows_use_registered_languages_dialects_tags_and_references(stem):
    languages = {item["ID"] for item in table("cldf/languages.csv")}
    dialects = {item["Tag"]: item["Language_ID"] for item in table("cldf/dialects.csv")}
    declared = set(SourceMeta([FORMS / f"{stem}.yaml"]).sources)
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"loanword", "uncertain"}
    installed = rows(stem)
    keys = {row[10] for row in installed}
    assert len(keys) == len(installed)
    assert {len(row) for row in installed} == {15}
    assert {row[7].split("[")[0] for row in installed} == declared
    assert all(re.search(rf"^@\w+\{{{re.escape(key)},$", bibliography, re.M) for key in declared)
    for row in installed:
        assert row[0] in languages
        assert all(re.fullmatch(r"[\w-]+\[[^\[\]]+\]", citation) for citation in row[7].split(";")), row[7]
        assert {parent for parent in [row[11], *row[13].split("|")] if parent} <= keys
        for tag in row[14].split():
            assert dialects[tag] == row[0] if tag.startswith("dialect:") else tag in allowed, tag


@pytest.mark.parametrize("stem", STEMS)
def test_text_has_no_open_brackets_or_editors_marks(stem):
    for row in rows(stem):
        for text in (row[3], row[6], row[9]):
            for opening, closing in ("()", "[]", "‘’", "“”"):
                # An apostrophe is a closing mark too: ‘bachelors’ dormitory’.
                assert text.count(opening) <= text.count(closing) if closing == "’" else (
                    text.count(opening) == text.count(closing)), (row[10], text)
            assert not re.search(r"\?\?|``|''|\\|_|[<>^{}|]|HEADWORD|SEE FILE|^[,;.) ]|[,;(]$", text), (row[10], text)


@pytest.mark.parametrize("stem", STEMS)
def test_a_word_that_a_source_lists_twice_is_one_row(stem):
    dialects = [frozenset(tag for tag in row[14].split() if tag.startswith("dialect:")) for row in rows(stem)]
    seen = Counter((row[0], *row[2:6], heard) for row, heard in zip(rows(stem), dialects))
    assert not [word for word, times in seen.items() if times > 1]


def test_a_repeated_word_cites_both_places():
    # Peterson has jiyom ajoˀɖ 'die' under ajoˀɖ and under jiyom.
    die = entry("peterson2009-kharia:p003.09")
    assert (die[2], die[3], die[7]) == ("jiyom ajoˀɖ", "die", "PKED[p. 3];PKED[p. 87]")
    assert die[13] == "peterson2009-kharia:p003.07|peterson2009-kharia:p087.22"
    installed = {row[10] for stem in STEMS for row in rows(stem)}
    for path in (path for package in PACKAGES for path in (RAW / package).glob("*-audit.jsonl")):
        for item in sys.modules["common"].read_jsonl(path):
            assert set(item.get("repeats", {}).values()) <= installed, item["keys"]
            assert not set(item.get("repeats", {})) & installed, item["keys"]


def test_links_rest_on_what_the_sources_say():
    links = table(BATCH / "links.tsv", delimiter="\t")
    assert Counter(item["Route"] for item in links) == {"rau": 116, "munda1968": 89, "pinnow": 37}
    installed = {row[10]: row for stem in STEMS for row in rows(stem)}
    linked = {item["Entry_Key"]: item["Parameter_ID"] for item in links}
    assert len(linked) == len(links)
    # Nothing else in the batch has an etymon, apart from the variants of a linked word.
    assert {key for key, row in installed.items() if row[1]} == {
        key for key, row in installed.items() if key in linked or row[11] in linked}

    # Rau's table: one line for each etymon, in the order of data/munda/params.csv.
    sigla = {"kh": "PKED", "gu": "DSGU", "ko": "DSKO", "ju": "DSJU", "re": "DSRE"}
    rau = {f"m{int(item['ID'][2:])}": item for item in table("data/munda/rau_2019.csv")}
    pinnow = {(item["Pinnow_Set"].replace(" ", ""), item["Parameter_ID"])
              for item in table("data/other/forms/raw_data/20260828-pinnow-munda-audit.csv")}
    munda = {row[0]: row for row in plain_rows("data/other/params/20260828-munda-proto-kherwarian.csv")}
    for item in links:
        row, etymon = installed[item["Entry_Key"]], item["Parameter_ID"]
        assert row[1] == etymon
        if item["Route"] == "rau":
            line = rau[etymon]
            cited = re.fullmatch(r"(\w+)[.#](.*)", line[f"{row[0]}_source"])
            assert f"{cited[1]}[{cited[2]}]".replace("DSKH#3721", "DSKH[3721]") == item["Evidence"]
            assert line[f"{row[0]}_form"] == item["Rau_Form"] and item["Evidence"].startswith(sigla[row[0]])
        elif item["Route"] == "pinnow":
            assert (item["Evidence"].replace("-", ""), etymon) in pinnow
            assert item["Evidence"].replace("-", "") in row[9].replace("-", "").replace(" ", "")
        else:
            page = item["Evidence"].removeprefix("p. ")
            assert re.search(rf"\bp\. {page}\b", munda[etymon][4])
            assert re.search(rf"Munda 1968: [\d, ]*\b{page}\b", row[9])


def test_a_linked_word_replaces_the_excerpt_that_jambu_had():
    excerpts = {(row[0], row[1]) for row in plain_rows("data/munda/forms.csv")
                if row[7].split("[")[0] in {"PKED", "DSGU", "DSKO", "DSJU", "DSRE"}}
    linked = {(row[0], row[1]) for stem in STEMS for row in rows(stem) if row[1] and row[0] != "Turi"}
    assert not excerpts & linked
    # Eight citations have no entry of their own in the full sources, or could be either of two.
    assert excerpts == {("kh", "m10"), ("kh", "m13"), ("kh", "m76"), ("kh", "m93"), ("kh", "m115"),
                        ("gu", "m115"), ("ko", "m66"), ("ju", "m91")}


def test_a_replaced_excerpt_sends_its_old_address_to_the_full_entry():
    from source_key_aliases import apply_source_key_aliases

    path = ROOT / "data/other/form_aliases/20261231-munda.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        redirects = list(csv.DictReader(handle))
    assert len({row["Retired_Form_ID"] for row in redirects}) == len(redirects) == 88
    previous = [{"Form_ID": row["Retired_Form_ID"], "Source_Key": ""} for row in redirects]
    # ``entry`` finds every target among the installed rows.
    current = [{"Form_ID": f"new {key}", "Source_Key": entry(key)[10], "Status": "active"}
               for key in {row["Target_Source_Key"] for row in redirects}]
    aliases = {"m1-6": "f_nl2t3fdcwfkls"}
    assert apply_source_key_aliases(aliases, previous, current, set(), [path]) == 88
    assert aliases["f_nl2t3fdcwfkls"] == aliases["m1-6"] == "new peterson2009-kharia:p041.05"
    # The broken pieces of "jhelo(g, b, m)" all lead to the one entry.
    assert Counter(aliases.values())["new peterson2009-kharia:p092.16"] == 3
    with pytest.raises(ValueError, match="unknown retired ID"):
        apply_source_key_aliases({}, previous[1:], current, set(), [path])
    with pytest.raises(ValueError, match="active ID"):
        apply_source_key_aliases({}, previous, current, {previous[0]["Form_ID"]}, [path])


def test_archive_records_are_read_whole():
    # A sense, not a second word; the archive leaves its bracket open.
    assert entry("sora-mla2004:1715")[2:4] == [
        "tAb+b-Da", "to sink, to be immersed, to drown, spec. in water"]
    # Two records run together in the file are two entries here.
    assert entry("sora-mla2004:unnumbered:Ol")[2:4] == ["Ola", "page, paper, letter, book"]
    combining = entry("sora-mla2004:unnumbered:Ol:v2")
    assert (combining[2], combining[6], combining[11]) == ("Ol", "combining form", "sora-mla2004:unnumbered:Ol")
    assert entry("juang-mla2004:909")[3] == "bachelors' dormitory and club for Juangs in the village"
    market = entry("gutob-mla2004:145")
    assert market[2:4] == ["aT", "market"] and market[9] == "From Desia" and "loanword" in market[14]


def test_archive_commentary_goes_into_its_own_fields():
    # "??" after one word of a comparison doubts that word and does not end the list.
    assert entry("juang-mla2004:644")[9] == (
        "Cf. Kharia cʰata, Santali cʰata, Sora sata (?), Bengali cʰata, Santali, Mundari cʰatar, "
        "Oriya cʰɔta, Sanskrit cʰəttrəkə")
    # A second sense may stand after the nominal form.
    assert entry("sora-mla2004:5221")[3] == "to kick like cow or horse; to kick"
    # English words are not in the archive's letters.
    assert entry("juang-mla2004:1367")[9] == "Cf. English school"
    assert entry("gutob-mla2004:54")[6] == "analysis: a-kud"
    echo = entry("sora-mla2004:14")
    assert echo[9] == "" and "onomatopoeia" in echo[14]


def test_archive_copies_and_known_witnesses_are_not_installed_twice():
    archive = load(RAW / "munda_lexical_archive_2004/import_source.py")
    common = sys.modules["common"]
    for name, letter in (("juang", "P"), ("remo", "B")):
        audit = common.read_jsonl(archive.HERE / f"{name}-audit.jsonl")
        assert any(f"({letter})" in item["raw"] and item["status"] == "excluded" for item in audit)
    copies = [item for item in common.read_jsonl(archive.HERE / "gutob-audit.jsonl") if item["status"] == "copy"]
    assert len(copies) == 742 and not any(item.get("keys") for item in copies)


def test_living_dictionaries_keep_words_and_leave_sentences():
    axe = entry("living-gutob2026:QtLESsEX1fh6I5REY75k")
    assert axe[2:4] == ["kuraɽi boɽoŋ goiʔ=nai", "to chop, with axe"]
    # The transcriber without a dialect label writes j for the affricate that others write dʒ.
    heron = entry("living-gta2026:1V6EBBFkyUz3wKGJ9ib9")
    assert (heron[2], heron[5]) == ("joŋgukʰoʔɽeʔ", "dʒoŋgukʰoʔɽeʔ")
    audit = sys.modules["common"].read_jsonl(RAW / "munda_living_2026/remo-audit.jsonl")
    assert Counter(item["status"] for item in audit) == {
        "copy of Bhattacharya 1968": 2798, "sentence": 1381, "ingested": 946, "repeat": 7, "no gloss": 6}


def test_peterson_separates_meaning_sources_and_loans():
    answer = entry("peterson2009-kharia:p085.24")
    assert answer[2:4] == ["jawab", "answer (n.)"]
    assert answer[6] == "Pinnow 1965b: 42,9 / 56,50"
    assert answer[9] == "Probably borrowed; compare Sadani jabāb ‘answer’" and "loanword" in answer[14]
    leave = entry("peterson2009-kharia:p133.31")
    assert leave[3] == "leave (itr/tr), miss (a train, etc.); from (postposition)"
    assert leave[6].endswith("‘ask someone to quit (a job, etc.)’")
    assert entry("peterson2009-kharia:p180.19")[3].startswith("Sembho, name of a mythological personage")
    # Homonyms keep their own meanings, and remarks stay out of the gloss.
    assert entry("peterson2009-kharia:p004.06")[3] == "secret"
    assert entry("peterson2009-kharia:p004.08")[3].startswith("stay, wait")
    assert entry("peterson2009-kharia:p004.31")[3].startswith("2nd person pro-form")
    ending = entry("peterson2009-kharia:p075.16")
    assert ending[3] == "third-person, plural ending of heke"
    assert ending[6] == "the usual form is hekeki or hekemay; see also heke" and ending[9] == "Probably from Sadani"
    # Labels such as "conj. v." and "No CAUS form of X", and stems named before a sense, are not meanings.
    assert entry("peterson2009-kharia:p129.09")[2:4] == ["main susray", "honor"]
    assert entry("peterson2009-kharia:p036.08")[2:4] == ["cette", "worry; understand"]
    assert entry("peterson2009-kharia:p014.19")[3] == (
        "(baɲce) be saved; be left; escape; (baɲcay) take a long time in saving")
    assert [entry(f"peterson2009-kharia:p205.26{suffix}")[2:4] for suffix in ("", ":v1", ":v2", ":v3")] == [
        [form, "nowadays; modern"] for form in ("ubroŋ", "ubhroŋ", "ubhroŋa", "ubaroŋ")]
    assert entry("peterson2009-kharia:p210.21")[2] == "uwaʔ uwiʔ"
    labels = {"conj", "pred", "adj", "adv", "masdar", "noun", "verb"}
    assert not [row for row in rows("20261231-peterson-kharia") if row[3].strip(" .").lower() in labels]


def test_slips_of_the_digital_copies_are_not_taken_over():
    # SEAlang leaves this Turi entry out, and shifts one Mundari speaker's answers for 'egg'.
    assert entry("osada-turi-1991:40")[2:4] == ["alum rage", "to lament, weep"]
    # The word as heard is the main row and the word as written its variant.
    written = entry("kobayashi-kherwarian-2003:Sm1:128:written")
    assert written[2:4] == ["bakˈlaːʔ", "bark"] and written[11] == "kobayashi-kherwarian-2003:Sm1:128"
    assert entry(written[11])[2] == "bakˈlaː"
    assert Counter(row[0] for row in rows("20261231-orissa-munda")) == {
        "mu": 508, "go": 264, "ju": 264, "gt": 263, "ho": 262, "re": 255, "so": 255, "gu": 253, "sa": 252, "kh": 250}
