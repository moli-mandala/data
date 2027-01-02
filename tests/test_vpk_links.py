"""Origins in the four Telugu occupational dictionaries (Māṇḍalika Vṛttipadakōśam 1, 3, 6 and 15).

The rows say what the reviewed tables say, every address exists, and every link names who made it."""
import csv
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import pytest
from pybtex.database import parse_file as parse_bibliography

from compiled import form_ids

ROOT = Path(__file__).resolve().parents[1]
CLAUDE = "claude-opus-5-6"
VOLUMES = {"VPK-Telugu": ("20261231-krishnamurti-vpk-agriculture", "vpk_agriculture_1974"),
           "VPK3-Telugu": ("20270101-donappa-vpk-fisheries", "vpk_fisheries_1991"),
           "VPK15-Telugu": ("20270101-radhakrishna-vpk-arts", "vpk_arts_1997"),
           "VPK6-Telugu": ("20270102-dakshinamurthi-vpk-baskets", "vpk_baskets_1992")}
ETYMON, CITED, ETYMOLOGY, KEY, VARIANT, DONOR, PARENTS, TAGS, LINK_SOURCE = 1, 7, 9, 10, 11, 12, 13, 14, 15  # columns of a source file
# The dictionaries that have a borrowed word, or a borrowed part of a compound, as an entry of their own.
DICTIONARIES = ("20261231-platts-urdu", "20261231-platts-urdu-persoarabic", "20261231-mcgregor-hindi", "20261231-molesworth-marathi",
                "20261231-kittel-kannada", "20261231-praharaj-odia", "20261231-tamil-lexicon", "20261231-sen-bengali",
                "20261231-callewaert-bhakti", "20260912-keed", "20260913-zoller-linguistic-data", "20261231-gwynn-telugu",
                "20260725-bashir-khowar", "20220913-kholosi")
# Links to DEDR and DBIA, loans with the source word, and words divided into their parts.
COUNTS = {"VPK-Telugu": (970, 333, 2852), "VPK3-Telugu": (934, 354, 4337), "VPK15-Telugu": (1187, 836, 3133), "VPK6-Telugu": (1049, 261, 3542)}
SOUTH = {"Tam", "Mal", "Kannada", "Tulu", "Kota", "Toda", "Kodagu"}
each_volume = pytest.mark.parametrize("source", VOLUMES)


def lines(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@cache
def rows(source):
    return {row[KEY].removeprefix(f"{source}:"): row for row in lines(f"data/other/forms/{VOLUMES[source][0]}.csv")}


@cache
def package(source, name):
    with (ROOT / f"data/other/forms/raw_data/{VOLUMES[source][1]}/{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@cache
def languages():
    """The languages that have a word under each number of DEDR."""
    found = defaultdict(set)
    for row in lines("data/dedr/dedr_new.csv"):
        found[row[1]].add(row[0])
    return found


@cache
def turner():
    """Turner's numbers.  A number that was joined with another entry leads nowhere."""
    with (ROOT / "cldf/merges.csv").open(encoding="utf-8", newline="") as stream:
        merged = {next(iter(item.values())) for item in csv.DictReader(stream)}
    return {row[1].split("-")[0] for row in lines("data/cdial/cdial.csv")} - merged


@cache
def records():
    """The words outside Turner and DEDR by their address, each with its source: the lists in data/other/params and the entries of
    other dictionaries."""
    found = {row[0]: row[4] for path in sorted((ROOT / "data/other/params").glob("*.csv")) for row in lines(path) if len(row) > 4}
    for name in DICTIONARIES:
        found |= {row[KEY]: row[CITED] for row in lines(f"data/other/forms/{name}.csv")}
    return found


def etyma(number):
    """Is this a number of DEDR or of DBIA?"""
    return number in languages() or number in {row[1] for row in lines("data/dbia/forms.csv")}


def exists(address):
    number = address.removeprefix("id:")
    return number in records() or number.split("-")[0] in turner() or etyma(number)


def decisions(source):
    """Every reviewed link: its place in the book, its kind, where it leads to and who made it."""
    for item in package(source, "links"):
        yield item["Entry_Key"], ETYMON, item["Parameter_ID"], item["Source"]
    for item in package(source, "loans"):
        if item["Borrowed_From"]:
            yield item["Entry_Key"], DONOR, item["Borrowed_From"], item["Source"]
    for item in package(source, "compounds"):
        yield item["Entry_Key"], PARENTS, item["Parts"], item["Source"]


@each_volume
def test_rows_say_what_the_tables_say(source):
    decided = {key: (kind, leads_to, made_by) for key, kind, leads_to, made_by in decisions(source)}
    assert len(decided) == len(list(decisions(source)))  # a word has one origin
    assert Counter(kind for kind, _, _ in decided.values()) == dict(zip((ETYMON, DONOR, PARENTS), COUNTS[source]))
    printed_under, used = {item["Key"]: item["Parent"] for item in package(source, "entries")}, set()
    for key, row in rows(source).items():
        # A decision can hold for all senses of a word.
        place = key if key in decided else re.sub(r"-s\d+$", "", key)
        kind, leads_to, made_by = decided.get(place, (None, "", ""))
        found = {column: "|".join(part.removeprefix(f"{source}:") for part in row[column].split("|")) for column in (ETYMON, DONOR, PARENTS)}
        if row[VARIANT]:  # a spelling has the origin of its word, also where the book prints it at the spelling
            main = rows(source)[row[VARIANT].removeprefix(f"{source}:")]
            assert not any(found.values()) and not row[LINK_SOURCE], row
            assert key not in decided or leads_to in main[DONOR].split("|") + main[PARENTS].split("|"), (row, main)
            used |= {key} & set(decided)
        elif kind:
            used.add(place)
            assert found.pop(kind) == leads_to and not any(found.values()) and row[LINK_SOURCE] == made_by, row
        else:  # the book itself prints a sub-entry under its headword
            headword = printed_under[key]
            assert not found[ETYMON] and not found[DONOR] and not row[LINK_SOURCE], row
            assert found[PARENTS] in {headword, rows(source)[headword][VARIANT].removeprefix(f"{source}:")} if headword else not found[PARENTS], row
        # "with Engl. lace": a word that contains a borrowed one is a compound too, also where no part has an entry.
        assert row[VARIANT] or ("compound" in row[TAGS].split()) == bool(row[PARENTS] or row[ETYMOLOGY].startswith("with ")), row
        assert not row[DONOR] or "loanword" in row[TAGS].split(), row
    assert used == set(decided)


def test_no_other_file_links_a_word_that_has_its_link_here():
    """A link for the same word in data/other/forms/etymologies takes the place of this one without an error, two sets of parts stop
    the build, and a word that one of Jambu's own cognate sets has taken would stand under two entries."""
    others = [*(ROOT / "data/cognate-sets").glob("*-words.csv"), *(ROOT / "data/other/forms/etymologies").glob("*-vpk-*.csv")]
    elsewhere = {row[0] for path in others for row in lines(path)}
    for source in VOLUMES:
        linked = [key for key, row in rows(source).items() if row[ETYMON] or row[VARIANT] or row[DONOR] or row[PARENTS]]
        assert not [key for key in linked if form_ids().get(f"{source}:{key}") in elsewhere], source


@each_volume
def test_links_are_the_accepted_candidates(source):
    """Words of other dictionaries and of the lists of donors are not among the candidates, and volume 1 has none for its loans."""
    accepted = {(item["Entry_Key"], item["Parameter_ID"]) for item in package(source, "link_candidates") if item["Linked"] == "yes"}
    assert {(key, number) for key, kind, number, _ in decisions(source) if kind == ETYMON} <= accepted
    assert accepted <= {(key, leads_to.removeprefix("id:")) for key, kind, leads_to, _ in decisions(source) if kind != PARENTS}
    assert all(item["Same_Word"] for item in package(source, "links"))


@each_volume
def test_every_address_exists(source):
    """An address that does not exist would lead nowhere without an error."""
    for key, kind, leads_to, _ in decisions(source):
        for part in leads_to.split("|"):
            own = rows(source).get(part)
            assert (kind != ETYMON or etyma(part)) and (own[VARIANT] == "" if own else exists(part)), (key, leads_to)
        assert kind == ETYMON or all(part in rows(source) or ":" in part for part in leads_to.split("|")), (key, leads_to)
        assert len(set(leads_to.split("|"))) == len(leads_to.split("|")), (key, leads_to)


@each_volume
def test_every_link_names_who_made_it(source):
    """Link_Source holds the works that support a link and then the version of Claude that worked it out
    (data/cognate-sets/README.md).  The book stands first where it gives the origin itself."""
    printed = {item["Key"]: item["Origin"] for item in package(source, "entries")}
    stated = {item["Entry_Key"]: item["Statement"] for item in package(source, "loans")}
    bibliography, by_dedr = parse_bibliography(str(ROOT / "cldf/sources.bib")).entries, 0
    for key, kind, leads_to, made_by in decisions(source):
        cited, number = made_by.split(";"), leads_to.removeprefix("id:")
        assert all(re.sub(r"\[.*", "", name) in bibliography for name in cited), (key, made_by)
        if kind == PARENTS:
            support = []
        elif number in records():
            # A list can rest on a book of a third language that borrowed the word too.  Such a book is not named here.
            support = [name for name in records()[number].split(";") if name != CLAUDE and (":" in number or name in cited)]
        elif number.startswith("dbia"):
            support = [name for name in cited if re.fullmatch(rf"dbia\[p\. \d+, no\. {number[4:]}\]", name)][:1] or ["dbia"]
        else:
            work = "CDIAL[" if number[0].isdigit() else "dedr[appendix entry " if number.startswith("da") else "dedr[entry "
            support = [work + number.lstrip("da") + "]"]
        if cited[-1] != CLAUDE:  # DEDR quotes the word from the book
            by_dedr += 1
            assert source == "VPK-Telugu" and cited == support and cited[0].startswith("dedr["), (key, made_by)
            continue
        book = []
        if printed.get(key) or printed.get(f"{key}-s1"):
            book = [f"{source}[p. {int(key[:3])}]"]
        elif page := re.search(r"\(introduction, p\. (\d+)\)$", stated.get(key, "")):
            book = [f"{source}[introduction, p. {page[1]}]"]
        assert cited == [*book, *support, CLAUDE], (key, made_by)
    assert by_dedr == (66 if source == "VPK-Telugu" else 0)


@each_volume
def test_inherited_words_belong_to_more_than_the_southern_branch(source):
    """A word that Telugu has inherited belongs to an entry that also has a word of Telugu or of a language outside South Dravidian
    I.  The build would otherwise take the reconstruction of that branch from the head of the entry.  Such entries also betray a
    wrong number: irusu 'axle' is 484 and not 482, the southern ironwood."""
    linked = {number for _, kind, number, _ in decisions(source) if kind == ETYMON}
    assert {number for number in linked if languages().get(number, {"Telugu"}) <= SOUTH} <= {"d5360"}  # vāra 'side' is in Gwynn
    parts = {part.removeprefix("id:") for _, kind, leads_to, _ in decisions(source) if kind == PARENTS for part in leads_to.split("|")}
    lent = {"VPK3-Telugu": {"d2203", "d2910"}, "VPK15-Telugu": {"d3080", "d4642"}}  # Tamil words: west wind, sun; Tamil, peacock
    assert {number for number in parts & languages().keys() if "Telugu" not in languages()[number]} == lent.get(source, set())


def test_words_that_stood_under_a_look_alike_have_their_own_origin():
    """Samples and the tests above had passed some forty wrong links.  Three comparisons showed them: of each meaning with the text of
    its article, of words that two of the volumes or Gwynn's dictionary share, and of each compound with the others that have
    the same part."""
    right = {
        # Gwynn's headword balla 'board' stands under DEDR 3995 only for its sense 'enlargement of the spleen', and palaka
        # 'board' (DBIA 257) is no tooth (3986).  A flute and a wrist have entries beside those of their first parts.
        "VPK15-Telugu": {"056-1-11-s1": "", "047-2-06-s1": "dbia257", "201-2-16-s2": "dbia257", "049-2-23": "d4197",
                         "060-2-19": "d4673", "166-1-18": "d2119", "188-1-26": "d3482", "209-2-17-s1": "",
                         "015-2-10-s1": "id:d1134|017-1-11", "232-1-12": "070-1-08"},
        # Clouds are no raft, āgu 'to stop' is not 'to become', and raŋgu is the colour of silk here, not the fish of that name.
        "VPK3-Telugu": {"193-1-09": "", "015-1-39": "id:d340|id:d3675", "388-2-28": "id:loan-munda-en-silk|id:10560",
                        "332-1-05": "id:10158", "191-1-05": "id:d3399|id:d5044"},
        # An ear of grain in its sheath is no belly, a ridge no hair knot, and an axle no ironwood.
        "VPK-Telugu": {"317-1-12": "", "144-2-20": "d4482", "057-2-37": "d2156", "037-1-35": "024-1-16-s2",
                       "120-2-08": "109-1-15"}}
    for source, origins in right.items():
        for key, leads_to in origins.items():
            row = rows(source)[key]
            assert (row[ETYMON] or row[DONOR] or row[PARENTS]).replace(f"{source}:", "") == leads_to, row
