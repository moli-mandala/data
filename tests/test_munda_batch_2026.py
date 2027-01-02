"""The Munda sources installed on 2026-12-31 and 2027-01-01: rebuilds, registration, links and regressions.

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

import compiled
import tags
from assign_form_ids import fingerprint, mint_id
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
    "campbell_santali_1899": {"20261231-campbell-santali": (19497, 24198)},
    "bhaduri_mundari_1931": {"20261231-bhaduri-mundari": (6140, 6691)},
    "burrows_ho_1915": {"20261231-burrows-ho": (1860, 1904)},
    "ramamurti_sora_1938": {"20270101-ramamurti-sora": (10686, 12809)},  # test_ramamurti_sora_1938.py has more
    "tickell_ho_1840": {"20270101-tickell-ho": (1140, 1119)},  # test_tickell_ho_1840.py has more
    "bodding_santal_5_1936": {"20270102-bodding-santal-5": (8036, 8359)},  # test_bodding_santal_5_1936.py has more
}
STEMS = [stem for stems in PACKAGES.values() for stem in stems]
# A source whose rows also name words of another one: Jambu has only the last of Bodding's five volumes, so the parts
# of a phrase that stand in the other four are Campbell's words.
NEIGHBOUR = {"20270102-bodding-santal-5": "20261231-campbell-santali"}

# Loans in the 19 lists other than the books of Campbell, Bhaduri, Burrows, Ramamurti, Tickell and Bodding: (words
# with an entry in Turner, words without one).
LOANS = {
    "20261231-donegan-stampe-sora": (186, 32),
    "20261231-donegan-stampe-gutob": (341, 17),
    "20261231-donegan-stampe-korku": (427, 120),
    "20261231-donegan-stampe-juang": (506, 44),
    "20261231-donegan-stampe-remo": (126, 11),
    "20261231-gutob-living": (717, 69),
    "20261231-gta-living": (387, 63),
    "20261231-remo-living": (31, 2),
    "20261231-ho-living": (245, 117),
    "20261231-sora-living": (24, 7),
    "20261231-santali-living": (51, 4),
    "20261231-korku-living": (13, 2),
    "20261231-peterson-kharia": (1239, 302),
    "20261231-kobayashi-kherwarian": (560, 124),
    "20261231-orissa-munda": (381, 49),
    "20261231-nagaraja-korku": (436, 95),
    "20261231-mahapatra-gta": (50, 3),
    "20261231-minegishi-santali": (200, 46),
    "20261231-osada-turi": (65, 10),
}
UNRIPE_MANGO = "f_onr3m67gqsqgk"  # Proto-Munda *k₂aˀc[e/ə]r, Rau 2019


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


@cache
def linked_later():
    """Words that got their link, or another one, from another dictionary in January 2027: test_shared_origins.py."""
    return {row["Form_ID"] for row in table("data/other/forms/raw_data/shared_origins_2027/words.csv")}


def links_of(stem):
    """A source's link file, without the words that were linked later."""
    links = compiled.without_version(table(f"data/other/forms/etymologies/{stem}.csv"))
    return [link for link in links if link["Form_ID"] not in linked_later()]


@cache
def entries_of_turner():
    """The numbers of CDIAL, without the entries of the Addenda that stand under another one."""
    return {row[0] for row in plain_rows("data/cdial/params.csv")} - {
        row["Addendum_ID"] for row in table("cldf/merges.csv")}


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
    neighbours = {row[10] for row in rows(NEIGHBOUR[stem])} if stem in NEIGHBOUR else set()
    assert len(keys) == len(installed)
    assert {len(row) for row in installed} == {16 if stem == "20270102-bodding-santal-5" else 15}  # with Link_Source
    assert {row[7].split("[")[0] for row in installed} == declared
    assert all(re.search(rf"^@\w+\{{{re.escape(key)},$", bibliography, re.M) for key in declared)
    for row in installed:
        assert row[0] in languages
        assert all(re.fullmatch(r"[\w-]+\[[^\[\]]+\]", citation) for citation in row[7].split(";")), row[7]
        assert not row[11] or row[11] in keys
        assert {parent for parent in row[13].split("|") if parent} <= keys | neighbours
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
    assert Counter(item["Route"] for item in links) == {"rau": 356, "munda1968": 89, "pinnow": 37}
    installed = {row[10]: row for stem in STEMS for row in rows(stem)}
    linked = {item["Entry_Key"]: item["Parameter_ID"] for item in links}
    assert len(linked) == len(links)
    # Nothing else in the batch has an etymon, apart from the variants of a linked word.
    assert {key for key, row in installed.items() if row[1]} == {
        key for key, row in installed.items() if key in linked or row[11] in linked}

    # Rau's table: one line for each etymon, in the order of data/munda/params.csv.
    sigla = {"kh": "PKED", "gu": "DSGU", "ko": "DSKO", "ju": "DSJU", "re": "DSRE", "sa": ("CSED", "CDSE", "BSDV5"),
             "mu": "BMED", "so": "RSED"}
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
                if row[7].split("[")[0] in {"PKED", "DSGU", "DSKO", "DSJU", "DSRE", "CSED", "CDSE", "BMED", "BSDV5"}
                or row[0] == "so" and row[7].startswith("RSED[")}
    linked = {(row[0], row[1]) for stem in STEMS for row in rows(stem) if row[1] and row[0] != "Turi"}
    assert not excerpts & linked
    # 15 citations have no entry of their own in the full sources, could be either of two, or are loans there.
    # Mundari rimil 'cloud' and Sora bəru: 'hill, forest' are cited for two etyma, and the entry of each has the
    # other one.
    assert excerpts == {("kh", "m10"), ("kh", "m13"), ("kh", "m76"), ("kh", "m93"), ("kh", "m115"),
                        ("gu", "m115"), ("ko", "m66"), ("ju", "m91"), ("sa", "m85"), ("sa", "m97"),
                        ("mu", "m34"), ("mu", "m53"), ("mu", "m68"), ("mu", "m85"), ("so", "m115")}


def test_a_replaced_excerpt_sends_its_old_address_to_the_full_entry():
    from source_key_aliases import apply_source_key_aliases

    path = ROOT / "data/other/form_aliases/20261231-munda.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        redirects = list(csv.DictReader(handle))
    assert len({row["Retired_Form_ID"] for row in redirects}) == len(redirects) == 322
    previous = [{"Form_ID": row["Retired_Form_ID"], "Source_Key": ""} for row in redirects]
    # ``entry`` finds every target among the installed rows.
    current = [{"Form_ID": f"new {key}", "Source_Key": entry(key)[10], "Status": "active"}
               for key in {row["Target_Source_Key"] for row in redirects}]
    aliases = {"m1-6": "f_nl2t3fdcwfkls"}
    assert apply_source_key_aliases(aliases, previous, current, set(), [path]) == 322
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


def test_campbell_keeps_the_words_and_reads_his_references():
    def word(key):
        return entry(f"campbell1899santali:{key}")

    whole = rows("20261231-campbell-santali")
    assert (whole[0][2], whole[0][7]) == ("a", "CSED[p. 1]") and (whole[-1][2], whole[-1][7]) == ("unimre", "CSED[p. 707]")
    # The supplement begins the alphabet again on p. 677.
    assert word("677a01")[2:4] == ["abaṛ", "to cry, to be peevish"]
    # A brace joins spellings, the words for a man and a woman, or a verb and its middle voice.
    assert [word("187a04" + suffix)[2:4] for suffix in ("", ":v2")] == [
        [form, "including, reckoning, enumerating"] for form in ("ghalok̓", "ghalok̓te")]
    blind = word("013b12:v2")
    assert (blind[2], blind[11], blind[14]) == ("ạndhri", "campbell1899santali:013b12", "f")
    washed = word("001b15:v2")
    assert (washed[2], washed[11], washed[13]) == ("abukok̓", "", "campbell1899santali:001b15")
    # Once it joins two words with a meaning each, and three times two names of one sept.
    assert [word("146b08" + suffix)[3] for suffix in ("", ":v2")] == ["bachelorhood", "spinsterhood"]
    assert word("405b10:v2")[2:4] == ["mạńjhi khil guạ soren", "a sub-sept of the Santal sept Cõṛẽ or Guạ Soren"]
    # "Cf." alone gives a word the meaning of the entry that it names, and a note says so.
    freed = word("017b13")
    assert freed[2:4] == ["apaṛak̓", word("019a02")[3]] and freed[6] == "Campbell gives only “Cf. aṛak̓”."
    assert freed[13] == "campbell1899santali:019a02" and freed[14] == "reciprocal"
    # After a meaning it is a cross-reference, and "emphatic form of" names the parent.
    assert word("707b09")[3] == "then" and word("707b09")[6] == "Cf. unre."
    assert word("041b01")[13:] == ["campbell1899santali:040b15", "emph"]
    beam = word("062a07")
    assert beam[2:4] == ["bhim", "beam"] and beam[9] == "Corruption of English “beam”." and beam[14] == "loanword"
    assert word("232b10")[2:4] == ["hõbaṅ … hõbaṅ", "neither … nor"]


def test_campbell_links_lead_to_munda_etyma_and_to_entries_of_turner():
    stem, book = "20261231-campbell-santali", "campbell1899santali:"
    installed = {row[10].removeprefix(book): row for row in rows(stem)}
    # The ID of a new word follows from its Entry_Key and its place in the file.
    key_of = {mint_id(fingerprint({}, book + key), f"{stem}-{i}", set()): key for i, key in enumerate(installed)}
    links = links_of(stem)
    etymon = {key_of[link["Form_ID"]]: link["Etymon_ID"] for link in links}
    assert len(etymon) == len(links)
    assert Counter(link["Kind"] for link in links) == {"reflex": 579, "borrowed": 1801}
    assert {(link["Rank"], link["Status"]) for link in links} == {("1", "accepted")}
    # A linked word has no other parent; its variants and derivatives follow it.
    assert not [key for key in etymon if any(installed[key][i] for i in (1, 8, 11, 12, 13))]

    loans = [link for link in links if link["Kind"] == "borrowed"]
    assert {link["Etymon_ID"].split("-")[0] for link in loans} <= entries_of_turner()
    assert len({link["Etymon_ID"] for link in loans}) == 1361
    for link in loans:
        form = installed[key_of[link["Form_ID"]]][2]
        assert link["Source"] == f"CDIAL[{link['Etymon_ID']}]"
        assert link["Notes"].startswith(f"No origin in the dictionary; sound and meaning match Turner's entry; {form} < ")
    # sakar < śarkarā, porob < párvan, chạti 'breast' < *chātti, joṛao 'to join' < *yōṭayati
    assert [etymon[key] for key in ("552b04", "510b07", "099b01", "701a15")] == ["12338", "7947", "5014", "10496-4"]
    # kaḍa 'buffalo' and gaḍa 'pit' may as well be native, dhak dhak 'to throb' is a sound imitation, kusum
    # 'Schleichera' is not Turner's safflower, and nandan 'poor' fits two words.
    assert not {"288a04", "170a11", "130a02", "349b15", "435a03"} & set(etymon)
    # sutạm 'thread' is Sanskrit sūtram with its ending, like datrom, catom, gotom, disom and others.
    assert etymon["605a06"] == "13561" and sum("the Sanskrit ending -am" in link["Notes"] for link in loans) == 9


def test_bhaduri_keeps_the_words_and_reads_his_remarks():
    def word(key):
        return entry(f"bhaduri1931mundari:{key}")

    whole = rows("20261231-bhaduri-mundari")
    assert (whole[0][2], whole[0][7]) == ("ā", "BMED[p. 1]") and (whole[-1][2], whole[-1][7]) == ("uṭungi", "BMED[p. 229]")
    # An italic n makes the vowel beside it nasal, and the sign ' marks a checked sound.
    assert word("004-24")[2] == "ākid'" and word("006-22")[2] == "ā̃chal"
    # "M." and "F." name the words for a man and a woman.
    assert [(word("042-04" + suffix)[2], word("042-04" + suffix)[14]) for suffix in ("", ":v2")] == [
        ("ḍhāḍra", "m"), ("ḍhāḍri", "f")]
    # A brace joins spellings of one word, or two words with the same meaning, and a note says so.
    assert word("121-19")[2:4] == ["muhu", "nose"]
    friend = word("143-16:v3")
    assert friend[2:4] == ["dudmul", "a dove; a pigeon"] and friend[11] == ""
    assert friend[6] == "In the book one entry with pā̃ṛki."
    # One entry may give two words that are only spelt alike.
    assert [word("031-09" + part)[2:4] for part in ("", ":b")] == [["chundi", "pig-tail"], ["chundi", "musk rat"]]
    assert [word("214-30" + part)[3] for part in ("", ":b", ":c")] == [
        "moisture", "condition; recent; news; information", "tire of a wheel"]
    # "see Aṛgom" gives a word the meaning of the other entry, and a note says so.
    harrow = word("013-01")
    assert harrow[2:4] == ["ātāṛāgom", word("010-12")[3]] and harrow[6] == "The entry says only “see Aṛgom”."
    assert harrow[11] == "bhaduri1931mundari:010-12"
    command = word("008-18")
    assert command[2:4] == ["āpāchu", "to command each other"] and command[6] == "Reciprocal form of āchu."
    assert command[13:] == ["bhaduri1931mundari:002-07", "reciprocal"]
    # His "B." is Birhor and not Bengali, "S." is Santali, and he calls few words loans.
    assert word("049-24:v2")[2:4] == ["ḍuki", "to urinate; urine"] and word("049-24:v2")[9] == "Compare Birhor aru."
    assert word("012-16:b")[2:4] == ["āṭā", "gum"] and word("012-16:b")[9] == "Also in Santali and Hindi."
    assert word("047-22")[9] == "Corruption of English “decree”." and word("047-22")[14] == "loanword"
    assert sum("loanword" in row[14].split() for row in whole) == 20


def test_bhaduri_links_lead_to_munda_etyma_to_turner_and_to_source_words():
    stem, book = "20261231-bhaduri-mundari", "bhaduri1931mundari:"
    installed = {row[10].removeprefix(book): row for row in rows(stem)}
    key_of = {mint_id(fingerprint({}, book + key), f"{stem}-{i}", set()): key for i, key in enumerate(installed)}
    links = links_of(stem)
    etymon = {key_of[link["Form_ID"]]: link for link in links if link["Rank"] == "1"}
    # A linked word has no other parent; its variants and derivatives follow it.
    assert not [key for key in etymon if any(installed[key][i] for i in (1, 8, 11, 12, 13))]
    assert Counter((link["Kind"], link["Status"]) for link in etymon.values()) == {
        ("reflex", "accepted"): 641, ("reflex", "uncertain"): 14,
        ("borrowed", "accepted"): 2027, ("borrowed", "uncertain"): 135}
    # Only one word has a second origin. Rau cites pārom 'across' for *pəˀt 'cross', but it is more likely Sanskrit pāram.
    second, = [link for link in links if link["Rank"] != "1"]
    assert key_of[second["Form_ID"]] == "144-21" and [second[name] for name in ("Rank", "Kind", "Source")] == [
        "2", "reflex", "rau"]
    assert (etymon["144-21"]["Etymon_ID"], etymon["144-21"]["Status"]) == ("8100", "uncertain")

    donors = {row[0]: row for path in ("20261231-munda-loan-donors", "20261231-bhaduri-loan-donors",
                                       "20260901-nihali-provisional")
              for row in plain_rows(f"data/other/params/{path}.csv")}
    loans = {key: link for key, link in etymon.items() if link["Kind"] == "borrowed"}
    assert sum(link["Source"].startswith("CDIAL[") for link in loans.values()) == 1523
    for key, link in loans.items():
        assert f"; {installed[key][2]} < " in link["Notes"]
        if link["Source"].startswith("CDIAL["):
            number = link["Source"].removeprefix("CDIAL[").removesuffix("]")
            assert number.split("-")[0] in entries_of_turner() and link["Etymon_ID"] == number
            # What the note says of the book is what the row has from it.
            remark = installed[key][9]
            marked = "loanword" in installed[key][14] or "Corruption" in remark
            named = any(name in remark for name in ("Hindi", "Bengali", "Sanskrit", "Nagpuria"))
            assert link["Notes"].startswith(
                "The source marks the word as a loan; " if marked else
                "The source marks or compares an Indo-Aryan word; " if named else "The source gives no origin; ")
        elif link["Etymon_ID"] in donors:  # until a rebuild of the tables puts the permanent ID in its place
            donor = donors[link["Etymon_ID"]]
            assert link["Source"] == donor[4] and link["Notes"].endswith(f" < {donor[2]}")
        else:
            assert link["Etymon_ID"].startswith("f_")
    # chānḍu 'moon' < candrá; sutām 'thread' < sūtram, which Bhaduri compares himself; khabar 'news' from Arabic
    assert [etymon[key]["Etymon_ID"] for key in ("027-19", "178-22")] == ["4661", "13561"]
    assert etymon["178-22"]["Notes"].endswith("sutām < sū́tra, with the Sanskrit ending -am")
    assert etymon["047-22"]["Notes"] == "An English word; ḍigri < decree"
    assert etymon["093-15"]["Notes"].startswith("A word of foreign origin") and etymon["093-15"]["Notes"].endswith("< xabar")
    # Hand links say with which word of the set they go.
    by_hand = [link for link in etymon.values() if link["Kind"] == "reflex"
               and not link["Notes"].startswith("munda_etyma_1985: ")]
    assert len(by_hand) == 157 and all(link["Notes"] and link["Source"] for link in by_hand)


def test_source_words_of_bhaduris_loans_are_listed_once_and_used():
    words = plain_rows("data/other/params/20261231-bhaduri-loan-donors.csv")
    assert len(words) == len({row[0] for row in words}) == 329 and {len(row) for row in words} == {5}
    before = {(row[1], row[2]) for path in ("20261231-munda-loan-donors", "20260901-nihali-provisional")
              for row in plain_rows(f"data/other/params/{path}.csv")}
    assert not before & {(row[1], row[2]) for row in words}
    assert all(row[0].startswith("loan-munda-") and re.fullmatch(r"(platts1884|mcgregor|BMED)\[p\. \d+, s\.v\. .+\]", row[4])
               for row in words)


def test_burrows_keeps_the_words_and_their_remarks():
    def word(key):
        return entry(f"burrows1915ho:{key}")

    whole = rows("20261231-burrows-ho")
    assert (whole[0][2], whole[0][7]) == ("abárum", "burrows1915ho[p. 149]")
    assert (whole[-1][2], whole[-1][7]) == ("uuchi", "burrows1915ho[p. 183]")
    # Further spellings of a word stand after a comma or under a brace.
    assert [word("160-14" + suffix)[2] for suffix in ("", ":v2", ":v3")] == ["haigore", "hainá", "hainágore"]
    # Remarks and examples are notes and not part of the meaning.
    assert word("149-02")[3] == "to wash the hands, feet or face"
    assert word("149-02")[6] == "Sometimes used also for the whole body."
    assert word("151-24")[2:4] == ["bamal", "lost"] and word("151-24")[6] == "Bamal sádom ‘the lost horse’."
    # One entry may give two words that are only spelt alike.
    assert word("153-24")[2:4] == ["bu", "to bark"] and word("153-24:b")[3].startswith("to bore, make a hole")
    assert word("153-24:b")[6] == "In the book one entry with bu ‘to bark’."
    # He spells a checked vowel twice where two words would look the same, and hears animate from inanimate nouns.
    assert [(word(key)[2], word(key)[3]) for key in ("182-44", "182-47")] == [
        ("uru", "a beetle"), ("uruu", "to remember, be careful")]
    assert word("154-05")[2:4] == ["chánḍu", "the moon, a month"] and word("154-05")[14] == "noun animate"
    # ir-sengel 'matches' is formed from ir 'to rub' and sengel 'fire'.
    matches, = [row for row in whole if row[2] == "ir-sengel"]
    assert [entry(key)[2] for key in matches[13].split("|")] == ["ir", "sengel"]


def test_burrows_links_lead_to_munda_etyma_to_turner_and_to_source_words():
    stem, book = "20261231-burrows-ho", "burrows1915ho:"
    installed = {row[10].removeprefix(book): row for row in rows(stem)}
    key_of = {mint_id(fingerprint({}, book + key), f"{stem}-{i}", set()): key for i, key in enumerate(installed)}
    links = table(f"data/other/forms/etymologies/{stem}.csv")
    etymon = {key_of[link["Form_ID"]]: link for link in links}
    assert len(etymon) == len(links) and {link["Rank"] for link in links} == {"1"}
    # A linked word has no other parent; its variants and the words formed from it follow it.
    assert not [key for key in etymon if any(installed[key][i] for i in (1, 8, 11, 12, 13))]
    assert Counter((link["Kind"], link["Status"]) for link in links) == {
        ("reflex", "accepted"): 535, ("reflex", "uncertain"): 9,
        ("borrowed", "accepted"): 316, ("borrowed", "uncertain"): 8}
    by_hand = [link for link in links if link["Kind"] == "reflex" and not link["Notes"].startswith("munda_etyma_1985: ")]
    claude = ";claude-opus-5-6"  # the version that judged, after the work that the link rests on
    assert len(by_hand) == 174 and all(link["Notes"] and link["Source"].endswith(claude) for link in by_hand)

    donors = {row[0]: row for name in ("20261231-munda-loan-donors", "20261231-bhaduri-loan-donors",
                                       "20261231-burrows-loan-donors", "20260901-nihali-provisional")
              for row in plain_rows(f"data/other/params/{name}.csv")}
    loans = {key: link for key, link in etymon.items() if link["Kind"] == "borrowed"}
    assert sum(link["Source"].startswith("CDIAL[") for link in loans.values()) == 255
    for key, link in loans.items():
        if link["Source"].startswith("CDIAL["):
            number = link["Source"].removeprefix("CDIAL[").removesuffix("]" + claude)
            assert number.split("-")[0] in entries_of_turner() and link["Etymon_ID"] == number
            assert link["Notes"].startswith("The source gives no origin; sound and meaning match Turner's entry; ")
        elif link["Etymon_ID"] in donors:  # until a rebuild of the tables puts the permanent ID in its place
            donor = donors[link["Etymon_ID"]]
            # A note may go on with ", here with āgu ‘to bring’".
            assert link["Source"] == donor[4] + claude
            assert link["Notes"].split(", here with ")[0].endswith(f" < {donor[2]}")
        else:
            assert link["Etymon_ID"].startswith("f_") and link["Source"].endswith(claude)
    # chánḍu 'moon' < candrá; káni 'tale' < kathānaka; saitibá 'to keep' < Odia sāitibā; kitáb 'book', from Arabic
    assert [etymon[key]["Etymon_ID"] for key in ("154-05", "165-55")] == ["4661", "2705"]
    assert etymon["176-11"]["Notes"] == "An Indo-Aryan word without an entry in Turner; saitibā < sāitibā"
    assert etymon["166-38"]["Notes"].startswith("A word of foreign origin")


def test_source_words_of_burrowss_loans_are_listed_once_and_used():
    words = plain_rows("data/other/params/20261231-burrows-loan-donors.csv")
    assert len(words) == len({row[0] for row in words}) == 3 and {len(row) for row in words} == {5}
    before = {(row[1], row[2]) for name in ("20261231-munda-loan-donors", "20261231-bhaduri-loan-donors",
                                            "20260901-nihali-provisional")
              for row in plain_rows(f"data/other/params/{name}.csv")}
    assert not before & {(row[1], row[2]) for row in words}
    assert all(row[0].startswith("loan-munda-") and re.fullmatch(r"platts1884\[p\. \d+, s\.v\. .+\]", row[4])
               for row in words)


@pytest.mark.parametrize("stem", LOANS)
def test_loans_lead_to_turner_or_to_a_word_of_the_lending_language(stem):
    installed, key_of = {row[10]: row for row in rows(stem)}, {i: key for key, i in compiled.form_ids().items()}
    donors = {row[0]: row for name in ("20261231-munda-loan-donors", "20260901-nihali-provisional")
              for row in plain_rows(f"data/other/params/{name}.csv")}
    links = links_of(stem)
    assert max(Counter(link["Form_ID"] for link in links).values()) == 1  # Munda or borrowed, not both
    loans = [link for link in links if link["Kind"] == "borrowed"]
    turner = [link for link in loans if link["Source"].startswith("CDIAL[")]
    assert (len(turner), len(loans) - len(turner)) == LOANS[stem]
    for link in loans:
        row, etymon = installed[key_of[link["Form_ID"]]], link["Etymon_ID"]
        assert not any(row[i] for i in (1, 8, 11, 12, 13))
        assert f"; {row[2]} < " in link["Notes"] and link["Rank"] == "1"
        if link["Source"].startswith("CDIAL["):
            number = link["Source"].removeprefix("CDIAL[").removesuffix("]")
            # f_… is a word that Turner prints inside the entry, such as kapāṭa 'door' in 2963.
            assert number.split("-")[0] in entries_of_turner() and (etymon == number or etymon.startswith("f_"))
        elif etymon in donors:  # until a rebuild of the tables puts the permanent ID in its place
            assert link["Source"] == donors[etymon][4] and link["Notes"].endswith(f" < {donors[etymon][2]}")
        else:
            assert etymon.startswith("f_")


def test_examples_of_loans_in_the_other_lists():
    note = {}
    for stem in LOANS:
        note |= {link["Form_ID"]: (link["Etymon_ID"], link["Notes"])
                 for link in compiled.without_version(table(f"data/other/forms/etymologies/{stem}.csv")) if link["Kind"] == "borrowed"}
    ids = compiled.form_ids()
    # Santali sutəm 'thread' < sūtram, disom 'country' < dēśam, parwa 'pigeon' < pārāvata, Kharia kubi 'cauliflower' < gobhī
    assert [note[ids[key]][0] for key in (
        "minegishi-santali-2001:p180.08", "minegishi-santali-2001:p105.06", "minegishi-santali-2001:p117.07",
        "peterson2009-kharia:p108.33")] == ["13561", "6547", "8109", "4270"]
    # Kharia sadi 'to marry' < śādī, Gutob silku < English silk
    assert note[ids["peterson2009-kharia:p172.16"]][1].endswith("another Indo-Aryan language; sadi < śādī")
    assert note[ids["living-gutob2026:DPeNINTbwIb47hWLoQKu"]][1] == "An English word; silku < silk"


def test_keri_mango_may_come_from_munda():
    """Decided with the maintainer on 2026-12-31: kerī/kairī 'mango' is an uncertain loan from the Munda word for
    'unripe mango', with the caper bush, from which Platts derives it, second. The lion (3475) is no longer named."""
    words = {}
    for stem in ("20230521-rajasthani", "20260828-sil-bareli-pauri", "20260828-sil-nimadi", "20260828-sil-malvi",
                 "20260829-sil-noira", "20260911-nirmaan-mewari", "20261231-callewaert-bhakti"):
        links = compiled.without_version(table(f"data/other/forms/etymologies/{stem}.csv"))
        assert not [link for link in links if "*kehari > kerī" in link["Notes"]]
        found = {link["Form_ID"] for link in links if link["Etymon_ID"] == UNRIPE_MANGO}
        words |= {word: [link for link in links if link["Form_ID"] == word] for word in found}
    assert len(words) == 39
    for first, second in words.values():
        assert [first[name] for name in ("Kind", "Rank", "Status", "Source")] == ["borrowed", "1", "uncertain", "rau"]
        assert [second[name] for name in ("Etymon_ID", "Kind", "Rank", "Status")] == ["2805", "reflex", "2", "accepted"]
    # The Munda words of the same sound and meaning that Rau does not name are linked to his set.
    munda = [link for path in (FORMS / "etymologies").glob("*.csv") for link in compiled.without_version(table(path.relative_to(ROOT)))
             if link["Etymon_ID"] == UNRIPE_MANGO and link["Notes"].startswith("Same sound and meaning")]
    assert len(munda) == 4 and {(link["Kind"], link["Source"]) for link in munda} == {
        ("reflex", "jambu2026munda")}
