"""Lasa Majhi's Santali-Odia dictionary (1995), read from the scan of its printing of 2018."""

import csv
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import pytest

import compiled
from assign_form_ids import fingerprint, mint_id

ROOT = Path(__file__).resolve().parents[1]
STEM = "20270102-majhi-santali"
NAME = "majhi-santali"
PKG = ROOT / "data/other/forms/raw_data/majhi_santali_2018"
MUNDA_SETS = {"jambu2026munda", "munda1968proto", "pinnow1959versuch", "rau", "stampe1985etyma"}


def table(path, header=True):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream) if header else csv.reader(stream))


def load_importer():
    spec = importlib.util.spec_from_file_location("majhi_santali_2018_import", PKG / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


importer = load_importer()
ROWS = table(f"data/other/forms/{STEM}.csv", header=False)
BY_KEY = {row[10]: row for row in ROWS}
SIDECAR = table(f"data/other/forms/etymologies/{STEM}.csv")
DONORS = {row[0]: row for row in table(f"data/other/params/{STEM}-loan-donors.csv", header=False)}
ENTRIES = {f"{importer.SOURCE}:p{entry['page']}:{entry['item']}": entry for entry in table(PKG / "entries.csv")}
ENGLISH = {key for key, entry in ENTRIES.items() if importer.ENGLISH.search(entry["odia"])}  # marked so by the book


def key(place):
    return f"{importer.SOURCE}:{place}"


def word(place):
    """Form, meaning and spelling of an installed word."""
    row = BY_KEY[key(place)]
    return row[2], row[3], row[4]


@cache
def key_of():
    """Permanent ID -> Entry_Key. Until a rebuild has registered a row, its ID is the one that the build will give."""
    known = compiled.form_ids()
    return {known.get(row[10]) or mint_id(fingerprint({}, row[10]), f"{STEM}-{i}", set()): row[10]
            for i, row in enumerate(ROWS)}


@cache
def links():
    return {key_of()[link["Form_ID"]]: link for link in SIDECAR}


@cache
def own_sets():
    """Jambu's own cognate sets: most have a number such as j20, two stand under the address of a reconstructed form."""
    return {row["Etymon_ID"] for path in (ROOT / "data/cognate-sets").glob("2*-words.csv") for row in table(path)}


def donor(link):
    """Name of the source word of this book that a link leads to. A rebuild writes its permanent ID in place of the name."""
    known = compiled.form_ids()
    return {known.get(name, name): name for name in DONORS}.get(link["Etymon_ID"]) or (
        link["Etymon_ID"] if link["Etymon_ID"] in DONORS else None)


# ------------------------------------------------------------------ the installed files


def test_the_importer_gives_the_installed_files(monkeypatch):
    common = sys.modules["common"]

    def compare(stem, here, name, rows, audit, *, install, **options):
        summary = common.finish(stem, here, name, rows, audit, install=False, **options)
        assert stem == STEM and rows == ROWS
        assert audit == common.read_jsonl(PKG / f"{NAME}-audit.jsonl")
        assert summary == json.loads((PKG / f"{NAME}-manifest.json").read_text(encoding="utf-8"))
        assert common.sample(rows, audit, options["seed"]) == json.loads(
            (PKG / f"{NAME}-sample.json").read_text(encoding="utf-8"))
        return summary

    monkeypatch.setattr(importer, "finish", compare)
    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    importer.main()


def test_every_entry_of_the_book_is_accounted_for():
    audit = [json.loads(line) for line in (PKG / f"{NAME}-audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(item["status"] for item in audit) == {"ingested": 18376, "repeat": 15}
    assert [item["record"] for item in audit] == list(ENTRIES)
    assert [name for item in audit for name in item["keys"]] == list(BY_KEY)
    assert {name for item in audit for name in item.get("repeats", {}).values()} <= set(BY_KEY)
    # every page but 307, which the scan lacks, and on each page the entries without a gap
    pages = defaultdict(list)
    for entry in ENTRIES.values():
        pages[int(entry["page"])].append(int(entry["item"]))
    assert list(pages) == [page for page in range(1, 419) if page != 307]
    assert all(items == list(range(1, len(items) + 1)) for items in pages.values())
    assert word("p306:47")[2] == "ମାଣ୍ଡିଆୱ" and word("p308:1")[2] == "ମାସୁଲ୍"


def test_rows_use_what_is_registered():
    tags = {row["Tag"] for row in table("cldf/tags.csv")}
    assert len(BY_KEY) == len(ROWS) == 19245 and {len(row) for row in ROWS} == {15}
    for row in ROWS:
        assert row[0] == "sa" and row[2] and row[3] and not any(row[i] for i in (1, 5, 8, 9, 12, 13)), row
        page = re.fullmatch(rf"{importer.SOURCE}:p(\d+):\d+(?::v\d+)?", row[10])[1]
        # the page of the entry, and that of another one which repeats it
        assert re.fullmatch(rf"{importer.SOURCE}\[p\. {page}\](;{importer.SOURCE}\[p\. \d+\])*", row[7]), row
        assert set(row[14].split()) <= tags and (not row[11] or not BY_KEY[row[11]][11]), row


def test_examples_belong_to_an_entry():
    examples = table(PKG / "examples.csv")
    assert len(examples) == 1313 and all(all(example.values()) for example in examples)
    places = {key(f"p{example['page']}:{example['item']}") for example in examples}
    assert len(places) == 1204 and places <= set(ENTRIES)


# ------------------------------------------------------------------ letters


def test_spelling_and_meaning():
    for row in ROWS:
        assert row[2] == unicodedata.normalize("NFC", row[2]) and re.fullmatch(r"[\u0b00-\u0b7f\u200c∞’. -]+", row[4]), row
        assert not re.search(r"[\u0b00-\u0b7f]|(^|; )\?|English word|^[,;. ]|[,;( ]$", row[3]), row
        assert row[3].count("(") == row[3].count(")"), row


@pytest.mark.parametrize("native,form", [
    ("ଆ.ତୁ", "ạtu"),  # the point makes ā another vowel
    ("ଆ.ଡ଼ି ବାଳି.ଜ୍", "ạṛi bāṛic’"),  # behind i it does not; before a last ଜ୍ it makes this a checked consonant
    ("ଇତୁ-ଦ୍", "itut’"),  # so does a hyphen
    ("ମିଦ୍", "mid"),  # a plain ଦ୍ stays, although this word, 'one', ends in the same sound
    ("ଦା∞", "dāk’"),
    ("କିରିଞ୍ଆଃ", "kiriñāḥ"),  # ଃ is a checked k too
    ("ଆଃ", "āh"),  # but not in the exclamations
    ("ଚାପଅ", "cāpaa"),  # one vowel in the sound profile
    ("ମାଣ୍ଡିଆୱ", "māṇḍiāw"),
    ("ତାୟମ୍", "tāyam"),  # a glide that is followed by the last consonant keeps its vowel
    ("ଅନାତାୟମ୍", "anātāyam"),
    ("ବେୱଜିବ୍", "bewajib"),
    ("ନାଁ.ତୁ", "nạ̃tu"),
    ("ଗାଂ", "gāṁ"),
])
def test_letters(native, form):
    assert importer.letters(native, [False] * native.count("ଳ")) == form


def test_the_letter_that_is_an_r_or_an_l():
    assert importer.letters("ହେଳେ", [False]) == "heṛe"  # 'black'
    assert importer.letters("ତୁଳା.", [True]) == "tuḷạ"  # 'market toll', from tōláyati
    assert word("p219:19")[0] == "heṛe dʰiri" and word("p180:2")[0] == "tuḷạ"
    lateral = [entry for entry in ENTRIES.values() if entry["lateral"]]
    assert len(lateral) == 212 and all("ଳ" in entry["word"] for entry in lateral)
    assert {re.sub(r":v\d+$", "", row[10]) for row in ROWS if "ḷ" in row[2]} == {
        name for name, entry in ENTRIES.items() if entry["lateral"]} - {key("p292:22")}  # its second spelling is p285:10


def test_an_unknown_sign_stops_the_import():
    with pytest.raises(ValueError):
        importer.letters("କ□", [])


def test_entries_with_several_words():
    # one word in two spellings, and two words with one meaning
    assert word("p411:36")[:2] == ("huḍ pi", "small round basket with a lid (for keeping snakes)")
    assert word("p411:36:v2")[0] == "huṛ pi" and BY_KEY[key("p411:36:v2")][11] == key("p411:36")
    assert word("p98:5")[:2] == ("culhạ", "a hearth")
    assert word("p98:5:v2")[:2] == ("cʰārāni", "a hearth") and not BY_KEY[key("p98:5:v2")][11]


# ------------------------------------------------------------------ meanings


def test_doubtful_meanings_say_what_is_doubtful():
    doubtful = [row for row in ROWS if "uncertain" in row[14].split()]
    assert len(doubtful) == 34 and all("ncertain" in row[6] for row in doubtful)


def test_misprints_are_named():
    assert word("p119:17") == ("jirạ", "cumin", "ଜିରା.") and BY_KEY[key("p119:17")][6].endswith("Printed ଜାରା.")
    assert word("p235:31")[:2] == ("pastāna", "repentance; to repent")
    assert "a misprint of Cuon rutilans" in BY_KEY[key("p168:14")][6]


def test_english_words_are_marked():
    """Those that the book marks, and the others that lead to an English word."""
    known = compiled.form_ids()
    records = {name for path in (ROOT / "data/other/params").glob("*loan-donors.csv")
               for row in table(path, header=False) if row[1] == "Eng" for name in (row[0], known.get(row[0]))}
    from_english = {name for name, link in links().items() if link["Etymon_ID"] in records}
    marked = {row[10] for row in ROWS if "loanword" in row[14].split() and not row[11]}
    assert len(ENGLISH) == 165 and len(from_english) > 150 and ENGLISH | from_english <= marked


# ------------------------------------------------------------------ origins


def test_links_have_the_right_kind():
    assert len(links()) == len(SIDECAR) == 7479
    kinds = Counter()
    for name, link in links().items():
        works = link["Source"].split(";")
        # the work that supports the link, then the version of Claude that made it; the book alone for what it says itself
        if works[-1] != "claude-opus-5-6":
            assert name in ENGLISH and link["Source"] == BY_KEY[name][7], link
        assert link["Notes"].startswith("The book marks it as an English word") == (
            name in ENGLISH and not (link["Status"] == "uncertain" or link["Etymon_ID"] == "9310")), link
        native = re.split(r"[\[;]", works[0])[0] in MUNDA_SETS
        kinds[link["Kind"], "CDIAL" if works[0].startswith("CDIAL[") else "Munda set" if native else
              "Jambu's set" if link["Etymon_ID"] in own_sets() else "own" if donor(link) else "word"] += 1
        assert link["Rank"] == "1" and link["Status"] in {"accepted", "uncertain"} and not BY_KEY[name][11], link
        assert BY_KEY[name][2] in link["Notes"] or "formed from" in link["Notes"], link
        if works[0].startswith("CDIAL["):
            number = works[0].removeprefix("CDIAL[").removesuffix("]")
            assert link["Etymon_ID"] == number or link["Etymon_ID"].startswith("f_"), link  # a word inside the entry
    assert kinds == {("reflex", "Munda set"): 1139, ("borrowed", "CDIAL"): 4236, ("borrowed", "Jambu's set"): 56,
                     ("borrowed", "own"): 114, ("borrowed", "word"): 1934}
    assert sum(link["Status"] == "uncertain" for link in SIDECAR) == 117
    assert all(("not certain" in link["Notes"]) == (link["Status"] == "uncertain") for link in SIDECAR)


def test_source_words_are_used_and_cite_a_page():
    used = Counter(filter(None, map(donor, SIDECAR)))
    assert len(DONORS) == 114 and set(used) == set(DONORS)
    for name, language, form, meaning, source in DONORS.values():
        assert language == "Eng" and form and meaning and re.fullmatch(rf"{importer.SOURCE}\[p\. \d+\]", source), name


def test_examples_of_origins():
    def origin(place):
        link = links()[key(place)]
        return link["Etymon_ID"], link["Kind"]

    assert origin("p379:11") == ("f_5gnwvgfbjyayk", "reflex")  # setā 'dog', *sɛta
    assert origin("p11:6") == ("f_cvwi3u764jr7w", "reflex")  # ạtu 'village'
    assert origin("p11:8") == ("f_sipdkmeo2vqek", "reflex")  # ạtu 'to flow'
    assert origin("p271:23") == ("f_wlallxv4a5jam", "reflex")  # bār 'two'
    assert origin("p271:24") == ("11547", "borrowed")  # bār 'day', vā́ra
    assert origin("p308:26") == ("9804", "borrowed")  # māñjʰi 'village headman', mádhya
    assert origin("p345:27") == ("7577", "borrowed")  # lupʰura 'little bells', nūpura
    assert origin("p47:15") == origin("p47:17") == ("3447", "borrowed")  # kisạṇ 'rich man' and 'master', the word for 'ploughman'
    assert donor(links()[key("p384:35")]) == "loan-majhi-en-herschel"  # harsel 'Uranus'
    assert {link["Etymon_ID"] for name, link in links().items() if BY_KEY[name][2] in ("balam", "baralām")} == {"j92"}  # 'spear'


def test_words_of_songs_have_the_origin_of_the_everyday_word():
    """They have n- before the first vowel."""
    for song, everyday in {"p232:7": "p34:30",  # nerā, erā 'wife'
                           "p224:46": "p11:6"}.items():  # nạ̃tu, ạtu 'village'
        assert word(song)[0].replace("\u0303", "") == "n" + word(everyday)[0]
        assert links()[key(song)]["Etymon_ID"] == links()[key(everyday)]["Etymon_ID"]


def test_like_words_have_like_origins():
    origins = defaultdict(set)
    for row in ROWS:
        if not row[11]:
            origins[row[2], row[3]].add(links().get(row[10], {}).get("Etymon_ID"))
    assert [pair for pair, found in origins.items() if len(found) > 1] == []


# ------------------------------------------------------------------ texts about the source


def test_the_bibliography_has_the_book():
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    record = re.search(rf"^@book\{{{importer.SOURCE},\n(.*?)\n\}}", bibliography, re.M | re.S)[1]
    assert "in.gov.tribals.74230}" in record and "CC BY 4.0" in record
    assert f"{len(ENTRIES):,} entries ({len(ROWS):,} rows)" in record


def test_the_readme_has_the_present_numbers():
    readme = (PKG / "README.md").read_text(encoding="utf-8")
    marked = [row for row in ROWS if "loanword" in row[14].split() and not row[11]]
    for line in (f"| entries | {len(ENTRIES):,} |", f"| rows | {len(ROWS):,} |",
                 f"| of these further spellings of the word above them | {sum(bool(row[11]) for row in ROWS)} |",
                 f"| words with an origin | {len(SIDECAR):,} |", f"The book marks {len(ENGLISH)} words as English",
                 f"All {len(marked)} have the tag `loanword`"):
        assert line in " ".join(readme.split()) or line in readme, line


def test_the_sample_was_compared_with_the_pages():
    sample = {item["entry_key"] for item in json.loads((PKG / f"{NAME}-sample.json").read_text(encoding="utf-8"))}
    review = table(PKG / "sample-review.csv")
    assert len(review) == 20 and {item["Unit_ID"] for item in review} == sample
    assert {item["Material_Error"] for item in review} == {"no"}


def test_campbells_words_have_the_origin_of_the_same_word_here():
    """Words of Campbell's Santali dictionary (1899) that had no link and got one from the comparison with this book."""
    words, links_of_campbell, known = table(PKG / "campbell-words.csv"), defaultdict(list), compiled.form_ids()
    for link in table("data/other/forms/etymologies/20261231-campbell-santali.csv"):
        links_of_campbell[link["Form_ID"]].append(link)
    assert len(words) == len({row["Form_ID"] for row in words}) == 542
    for row in words:
        link, = links_of_campbell[row["Form_ID"]]
        assert link["Notes"].startswith("No origin in the dictionary; ") and f"; {row['Word']} < " in link["Notes"], link
        assert link["Source"].split(";")[-1] == "claude-opus-5-6" and link["Rank"] == "1", link
        assert ("not certain" in link["Notes"]) == (link["Status"] == "uncertain"), link
        if row["Majhi_Key"]:  # a further spelling has the origin of the word above it
            here = links().get(row["Majhi_Key"]) or links()[re.sub(r":v\d+$", "", row["Majhi_Key"])]
            assert known.get(here["Etymon_ID"], here["Etymon_ID"]) == known.get(link["Etymon_ID"], link["Etymon_ID"]), row
            assert BY_KEY[row["Majhi_Key"]][2:4] == [row["Majhi_Word"], row["Majhi_Gloss"]]
    assert sum(not row["Majhi_Key"] for row in words) == 28  # they fit an older word, but not one of this book
