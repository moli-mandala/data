"""Biswas, Samsad Bengali-English Dictionary (3rd edition, 2000): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short articles in the book's style. The installed
files are checked against the audit, which has a line for every article, with the checksum of its text.
"""

import csv
import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest
from segments.tokenizer import Tokenizer

import _package_modules
from compiled import as_built, awaiting_rebuild, unsettled_links, without_version
from gloss_policy import public_gloss
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/biswas_bengali_2000"
STEM = "20261231-biswas-bengali"
_PACKAGE, (book, extract, labels, link, meaning, parse, repair, romanise, rows, words) = _package_modules.load(
    PKG, "book", "extract", "labels", "link", "meaning", "parse", "repair", "romanise", "rows", "words")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, fields=None):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, fields))


ROWS = read(ROOT / f"data/other/forms/{STEM}.csv", rows.FIELDS)
BY_KEY = {row["Entry_Key"]: row for row in ROWS}
TEXTS = {text["Entry_Key"]: text for text in read(ROOT / f"data/other/entry_texts/{STEM}.csv")}
SIDECAR = without_version(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv"))
LINKS = [link.Link(**line) for line in read(PKG / "links.csv")]
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = [json.loads(line) for line in _handle]
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))


def key(place, tail=""):
    """``key("297.17", "sub:1")`` → biswas2000:p297:e17:sub:1"""
    page, number = place.split(".")
    return f"biswas2000:p{page}:e{number}" + (f":{tail}" if tail else "")


def row(place, tail=""):
    return BY_KEY[key(place, tail)]


def words_of(place):
    """The spellings of all rows of an article"""
    return [line["Form"] for name, line in BY_KEY.items() if name == key(place) or name.startswith(key(place) + ":")]


@cache
def permanent_ids():
    """The f_… IDs of the words with a line in the sidecar, as a build gives them"""
    return link.permanent_ids(STAND_IN, {found.key for found in LINKS if not found.in_table}, STEM, ROOT)


def origins(place, tail=""):
    """The entries that the sidecar names for a word, the likeliest first"""
    ident = permanent_ids()[key(place, tail).removeprefix("biswas2000:")]
    return [(line["Etymon_ID"], line["Kind"]) for line in SIDECAR if line["Form_ID"] == ident]


STAND_IN = SimpleNamespace(rows=[SimpleNamespace(key=name.removeprefix("biswas2000:")) for name in BY_KEY])
SHOWN = ("Form", "Gloss", "Notes", "Tags", "Variant_Of_Key", "Derivation_Parent_Keys")


def build(*articles, decisions=(), native=False):
    """The rows that short articles give, without the empty fields.

    An article is "headword = text". 【…】 is bold Bengali, ⟨…⟩ is Bengali in an example, _…_ is italic and ^2^ raised, as in
    DSAL's text. ``decisions`` are lines of editorial.csv: (article, word, field, value).
    """
    def marked(text):
        for sign, mark in (("【", "<d><b>"), ("】", "</b></d>"), ("⟨", "<d>"), ("⟩", "</d>")):
            text = text.replace(sign, mark)
        return re.sub(r"\^(\d)\^", r"<sup>\1</sup>", re.sub(r"_([^_]+)_", r"<i>\1</i>", text))

    found = []
    for number, article in enumerate(articles, 1):
        headword, text = map(marked, article.split(" = ", 1))
        found.append(parse.read_article(1000, number, *extract.divide(repair.by_rule(f"<hw>{headword}</hw> <b></b></hw> {text}"))))
    made = rows.Rows(words.Words(book.Book(found), [
        {"page": "1000", "entry": str(number), "word": word, "field": field, "value": value} for number, word, field, value in decisions]))
    made.build()
    usage, out = {text["Entry_Key"]: text["Content"] for text in made.texts()}, []
    for line in (made_row.fields() for made_row in made.rows):
        short = {name: line[name] for name in SHOWN + (("Native",) if native else ()) if line[name]}
        out.append(short | ({"usage": usage[line["Entry_Key"]]} if line["Entry_Key"] in usage else {}))
    return out


def in_a_line(line):
    """A row: form ‘meaning’ (tags) [notes] its base word"""
    parts = [line["Form"], *(form.format(line[name]) for name, form in (("Gloss", "‘{}’"), ("Tags", "({})"), ("Notes", "[{}]")) if line.get(name))]
    parts += [f"{word} {re.sub('biswas2000:(?:p1000:)?', '', line[name])}"
              for name, word in (("Variant_Of_Key", "variant of"), ("Derivation_Parent_Keys", "from")) if line.get(name)]
    return " ".join(parts)


def shown(*articles, **more):
    """The rows of short articles, one line each, with their phrases and examples"""
    return [in_a_line(line) + (f" | {line['usage']}" if "usage" in line else "") for line in build(*articles, **more)]


def meaning_of(text, headword="মন"):
    """The meaning that one article gives"""
    return build(f"{headword} = {text}")[0].get("Gloss", "")


# ------------------------------------------------------------------ counts and scope


def test_counts_of_the_audit_the_rows_and_the_manifest_agree():
    counts = MANIFEST["counts"]
    assert Counter(a["status"] for a in AUDIT) == counts["articles"] == {"entry": 21026, "variant": 2409, "reference": 786, "merged": 29}
    assert len(ROWS) == len(BY_KEY) == counts["rows"] == sum(counts["row_kinds"].values()) == sum(counts["row_relations"].values()) == 51318
    assert len(TEXTS) == counts["entry_texts"] == 7423 and counts["linked_words"] == len(LINKS) == sum(counts["links"].values())
    assert counts["row_relations"] == Counter(
        "variant" if line["Variant_Of_Key"] else "derived" if line["Derivation_Parent_Keys"] else "none" for line in ROWS)


def test_every_article_is_accounted_for_once():
    assert len(AUDIT) == len({a["entry"] for a in AUDIT}) == extract.ARTICLES == 24250
    made = [f"biswas2000:{name}" for a in AUDIT for name in a.get("rows", [])]
    assert len(made) == len(ROWS) and set(made) == set(BY_KEY)
    assert {a["status"] for a in AUDIT if not a.get("rows")} == {"merged"}                          # its word has its row elsewhere
    assert all(re.fullmatch("[0-9a-f]{64}", a["sha256"]) for a in AUDIT)
    # twelve of DSAL's pages have no text: an article that runs over several pages stands on the last one
    pages = {int(a["entry"].split(":")[0][1:]) for a in AUDIT}
    assert set(range(1, extract.PAGES + 1)) - pages == {108, 179, 180, 394, 475, 534, 535, 693, 848, 849, 909, 996}


def test_the_text_itself_is_not_redistributed():
    assert not {name for a in AUDIT for name in a} - {
        "entry", "headword", "status", "sha256", "corrections", "rows", "remarks", "links", "not_linked"}
    assert MANIFEST["source"]["redistributed"] is False and not list(PKG.glob("*.html")) + list(PKG.glob("*.xz"))


def test_rows_name_their_page_and_headword():
    heads = {}
    for line in ROWS:
        assert line["Language_ID"] == "B" and line["Form"].strip() == line["Form"] != "" and line["Native"].strip()
        found = re.fullmatch(r"biswas2000\[p\. (\d+), s\.v\. (\S.*?)([⁰¹²³⁴⁵⁶⁷⁸⁹]*)\]", line["Source"])
        assert found and line["Entry_Key"].startswith(f"biswas2000:p{found[1]}:e"), line["Entry_Key"]
        heads.setdefault(":".join(line["Entry_Key"].split(":")[:3]), set()).add(line["Source"])
    assert all(len(sources) == 1 for sources in heads.values())
    assert row("297.6")["Source"] == "biswas2000[p. 297, s.v. gadā]" and row("300.1")["Source"] == "biswas2000[p. 300, s.v. gargar²]"
    assert ROWS[0]["Source"] == "biswas2000[p. 1, s.v. a¹]" and ROWS[-1]["Source"] == "biswas2000[p. 1064, s.v. hlād]"


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    for line in ROWS:
        gloss, name = line["Gloss"], line["Entry_Key"]
        gloss = re.sub(r"'?[ঁংঃিীুেৈোৌ]'?", "sign", gloss)                                           # articles on these signs
        gloss = re.sub(r"^\(with <i>(\w+)</i>\) ", "", gloss)
        gloss = gloss.replace("an asterisk *", "an asterisk")                                       # 457.15
        assert not re.search(r"[\u0980-\u09ff<>{}\[\]~|_*□☐�]|\s{2}|\s[,;:)]|\s\.(?!\d)|\(\s|--|[,;:]{2}|^\W*$", gloss) or not gloss, (name, gloss)
        assert not re.search(r"\b(?:fig|esp|usu|obs|poet|coll|corrup|var|lit|dero|loos|gram|masc|fem|pl|sfx|pfx)\.", gloss), (name, gloss)
        assert not re.search(r"\.-| - |\bas\.", gloss), (name, gloss)
        assert not re.match(r"[,;:.)]", gloss) and not re.search(r"[,;:(—–]$|\W-$", gloss), (name, gloss)
        assert gloss.count("(") == gloss.count(")") and gloss.count("“") == gloss.count("”"), (name, gloss)
        parts = meaning.senses(gloss)
        assert len(parts) == len(set(parts)), (name, gloss)                                         # nothing is said twice


def test_a_word_without_a_meaning_says_why():
    blank = [line for line in ROWS if not line["Gloss"]]
    assert len(blank) == MANIFEST["counts"]["without_gloss"] == 63
    assert not [line["Entry_Key"] for line in blank if not (
        line["Notes"] or line["Entry_Key"] in TEXTS or line["Derivation_Parent_Keys"] or line["Variant_Of_Key"])]
    assert (row("490.1", "sub:18")["Form"], row("490.1", "sub:18")["Notes"]) == ("daśabal", "see <i>bal</i>")


def test_notes_are_clean():
    for line in ROWS:
        note = line["Notes"]
        assert note.count("<i>") == note.count("</i>") and not re.search(r"<(?!/?i>)|[{}\[\]~|�]|\s{2}|\s[,;:.)]|^[,;:]|[,;:]$", note), line["Entry_Key"]
    # a word that sounds like the row itself is named in Bengali letters
    assert row("187.15")["Notes"] == "spelling of অইছন" and row("284.28")["Notes"] == "rejected spelling of খুরমা"


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS or re.fullmatch(r"loan:[A-Z][a-z]+", tag), tag
    for line in ROWS:
        tags = line["Tags"].split()
        assert len(tags) == len(set(tags)) and ("alternate" in tags) <= bool(line["Variant_Of_Key"]), line["Entry_Key"]
        assert ("multiword-expression" in tags) == (" " in line["Native"]), line["Entry_Key"]


def test_the_script_and_the_roman_spelling_belong_together():
    for line in ROWS:
        assert re.fullmatch(r"[\u0980-\u09ff\u200c\u200d ',?!()-]+", line["Native"]), (line["Entry_Key"], line["Native"])
        assert re.fullmatch(r"[a-zāäãĩĪīũūẽõṭḍṇṛṅñśṣḥṃṁr̥l̥̃̄̈̐ ',?!()-]+", line["Form"]), (line["Entry_Key"], line["Form"])


SPELLINGS = {
    # the last vowel: silent after one consonant, spoken after two, after h and ḍh, in one-syllable words with r̥ and in participles
    "হল": "hal", "পণ্ডিত": "paṇḍit", "অতীত": "atīt", "তিন": "tin", "কর্ম": "karma", "বাংলা": "bāṅlā", "বিবাহ": "bibāha", "স্নেহ": "sneha",
    "কুৎসিত": "kutsit", "খাত": "khāt", "তৌল": "taul", "ভূত": "bhūt", "প্রভূত": "prabhūta", "খর": "khara", "দড়": "daṛa",
    "কৃত": "kr̥ta", "তৃণ": "tr̥ṇa", "গৃহ": "gr̥ha", "শাখামৃগ": "śākhāmr̥ga", "সদৃশ": "sadr̥ś", "পৈতৃক": "paitr̥k", "মসৃণ": "masr̥ṇ", "দৃক": "dr̥k",
    "দৈব": "daiba", "মৌন": "mauna", "অশুভ": "aśubha", "অসম": "asama", "অপ্রস্তুত": "aprastut", "বড়": "baṛa", "মত": "mata", "প্রিয়": "priya",
    # the vowel between two syllables, and at the end of the first part of a compound
    "শ্যামলতা": "śyāmalatā", "স্ফুটনাঙ্ক": "sphuṭanāṅka", "প্রকাশনালয়": "prakāśanālay", "শতরঞ্জ": "śatarañja", "মাননীয়": "mānanīya",
    "বিচারণীয়": "bicāraṇīya", "পণ্ডিতপ্রবর": "paṇḍitaprabar", "সন্দেহস্থলে": "sandehasthale", "পরাগস্থালী": "parāgasthālī",
    "জলপাত্র": "jalapātra", "জনগণ": "janagaṇ", "পদচিহ্ন": "padacihna", "ক্রয়মূল্য": "krayamūlya", "বিক্রয়মূল্য": "bikraymūlya",
    "ঋণদান": "r̥ṇdān", "ঋণগ্রস্ত": "r̥ṇagrasta", "অজাতশত্রু": "ajātaśatru", "জাতভাই": "jātbhāi", "রাজদরবার": "rājdarbār",
    "ভূতপূর্ব": "bhūtapūrba", "ভূতপ্রেত": "bhūtpret", "সমদূরবর্তী": "samadūrbartī", "স্বপরাগযোগ": "svaparāgjog", "অপরিণামদর্শী": "apariṇāmdarśī", "কর্মকার": "karmakār",
    # ব is v after a consonant, but b where a compound is divided and in a few words
    "বিদ্বান": "bidvān", "দ্বার": "dvār", "জিহ্বা": "jihvā", "বিশ্ব": "biśva", "উদ্বিগ্ন": "udbigna", "ঔদ্বাহিক": "audbāhik",
    "জগদ্বিখ্যাত": "jagadbikhyāta", "পশ্চাদ্বর্তী": "paścādbartī", "বুদ্বুদ": "budbud", "বাল্ব": "bālb",
    # other letters
    "দুঃখ": "duḥkha", "সংশয়": "saṅśay", "চাঁদ": "cā̃d", "অ্যাসিড": "äsiḍ", "ওয়াকফ": "oyākaph", "জ্ঞান": "jñān", "ফিলম": "philam", "ফিল্ম": "philm",
    "এখনই": "ekhani", "সাতই": "sātai", "বই": "bai",
}


def test_the_roman_spelling():
    """DSAL's own roman spelling writes every vowel, also those that are not spoken."""
    found = defaultdict(set)
    for line in ROWS:
        found[line["Native"]].add(line["Form"])
    assert {word: found[unicodedata.normalize("NFC", word)] for word in SPELLINGS} == {word: {roman} for word, roman in SPELLINGS.items()}


@cache
def profile():
    return Tokenizer(str(ROOT / "conversion/cdial.txt"))


def house(form):
    """A word in Jambu's letters, as a build writes it"""
    return profile()(form, column="IPA").replace(" ", "").replace("#", " ")


def test_the_profile_covers_every_form():
    letters = {word for line in ROWS for word in re.split("[ -]", line["Form"])}
    assert not [word for word in letters if "�" in house(word)]
    for biswas, jambu in {"kr̥ṣṇa": "kr̩ṣṇa", "ghoṛā": "gʰoṛā", "aṅka": "aŋka", "duḥkha": "duḣkʰa", "saṃśay": "saṁśay", "äsiḍ": "æsiḍ"}.items():
        assert house(biswas) == jambu


def test_usage_texts_belong_to_rows():
    assert {(text["Kind"], text["Format"], text["Position"], text["Form_ID"]) for text in TEXTS.values()} == {("usage", "markdown", "20", "")}
    for name, text in TEXTS.items():
        content = text["Content"]
        assert content.count("*") % 2 == 0 and content.count("(") == content.count(")"), name
        assert not re.search(r"[{}~□☐�>]|<(?! )|--|\s$", content), name
        assert "\n" not in content or all(line.startswith(("- ", "  - ")) for line in content.split("\n")), name
    # a phrase can stand in the article of another word: the text names that article
    moved = {name: text["Source"] for name, text in TEXTS.items() if text["Source"] != BY_KEY[name]["Source"]}
    assert len(moved) == 15 and moved["biswas2000:p194:e17"] == "biswas2000[p. 194, s.v. kaṭ¹]"
    assert {source for sources in moved.values() for source in sources.split(";")} <= {line["Source"] for line in ROWS}


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_entries():
    # a number of the Addenda is good too: the build leads its words to the main entry
    turner = {line["ID"] for line in read(ROOT / "data/cdial/params.csv", ["ID"])}
    donors = {line["ID"] for line in read(ROOT / "data/other/params/20261231-dravidian-loan-donors.csv", ["ID"])}
    source_words = {line["Entry_Key"] for line in read(ROOT / "data/other/forms/20261231-sen-bengali.csv", rows.FIELDS) if ":donor:" in line["Entry_Key"]}
    for line in ROWS:
        name, parent, lender = line["Entry_Key"], line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or parent.split("-")[0] in turner, name
        # a build drops id:97-2x, id:12958a-2 and an unknown key without an error
        assert not lender or lender in source_words or re.fullmatch(r"id:(\d+(-\d+|[a-z]?)|loan-\S+)", lender), name
        assert not lender or lender in source_words or lender[3:] in donors or lender[3:].split("-")[0] in turner, name
        assert bool(parent) + bool(lender) + bool(line["Variant_Of_Key"]) + bool(line["Derivation_Parent_Keys"]) < 2, name
        for other in filter(None, [line["Variant_Of_Key"], *line["Derivation_Parent_Keys"].split("|")]):
            assert other in BY_KEY and other != name and not BY_KEY[other]["Variant_Of_Key"], name
    for line in SIDECAR:
        etymon = line["Etymon_ID"]
        assert etymon.startswith("f_") or re.fullmatch(r"\d+[a-z]?(-\d+x?)?", etymon) and etymon.split("-")[0] in turner, line


def test_links_follow_their_table():
    counts = Counter()
    for found in LINKS:
        line = BY_KEY[f"biswas2000:{found.key}"]
        assert line["Native"] == found.word and not line["Variant_Of_Key"] and not line["Derivation_Parent_Keys"], found
        assert (line["Parameter_ID"] or line["Borrowed_From_Key"].removeprefix("id:")) == (found.etyma if found.in_table else ""), found
        assert bool(line["Borrowed_From_Key"]) == (found.in_table and found.relation == "borrowed"), found
        counts[" ".join(filter(None, [found.relation, found.lender, "by", found.basis]))] += 1
    assert counts == {
        "borrowed Sanskrit by sanskrit": 3930, "borrowed Sanskrit by turner": 195, "borrowed Sanskrit by sen": 123, "borrowed Sanskrit by jambu": 6,
        "inherited by turner": 2515, "inherited by sen": 270, "inherited by jambu": 52, "derived by turner": 101, "derived by jambu": 2,
        "borrowed Persian by sen": 259, "borrowed Arabic by sen": 148, "borrowed Portuguese by sen": 13, "borrowed Turkish by sen": 4,
        "borrowed Hindi by sen": 3, "borrowed French by sen": 1, "borrowed English by sen": 1,
        "borrowed Hindi by turner": 17, "borrowed Punjabi by turner": 4}
    assert {line["Entry_Key"] for line in ROWS if line["Parameter_ID"] or line["Borrowed_From_Key"]} == {
        f"biswas2000:{found.key}" for found in LINKS if found.in_table}


def test_sidecar_ids_are_those_of_a_build():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file. Later work may add rows to this file."""
    expected = link.sidecar(STAND_IN, LINKS, STEM, ROOT)
    assert len(expected) == 679 and {tuple(line.values()) for line in expected} <= {tuple(line.values()) for line in SIDECAR}
    assert len({line["Form_ID"] for line in expected}) == sum(not found.in_table for found in LINKS)
    assert {line["Kind"] for line in expected} == {"reflex", "borrowed", "derived"} and all(line["Source"] for line in expected)
    ranks = {}
    for line in expected:
        ranks.setdefault(line["Form_ID"], []).append(int(line["Rank"]))
    assert all(found == list(range(1, len(found) + 1)) for found in ranks.values())


@pytest.mark.parametrize("place, form, parent", [
    ("339.1", "ghoṛā", "4516"),                                                                     # 'horse'
    ("804.16:synonym:1", "bhaṛak", "9365-3"),                                                       # not bhaṛaṅ, the other word there
    ("256.47:homonym:2", "koṭāl", "3501"),                                                          # 'watchman', not koṭāl 'spring tide'
    ("963.3", "sai", "13074-2"),                                                                    # 'a female friend', not sai 'signature'
    ("883.19", "monā", "10356"),                                                                    # 'pestle'
    ("391.8", "jamā", "10428"),
    # Spelled like a Sanskrit headword, but Turner or Sen lists the Bengali word itself.
    ("401.16", "jāli", "5213"), ("497.2", "dāl", "6309"), ("518.7", "deśi", "6555"), ("540.15", "dhār", "6788-2"),
    # Sections of an entry, and words, as Turner's text has them since data PR 85.
    ("423.24:synonym:1", "ṭiṭir", "5461-3"), ("371.26", "copāno", "4863-2"), ("930.4", "lei", "11110"), ("787.30", "benā", "12057"),
])
def test_inherited_words(place, form, parent):
    line = row(*place.split(":", 1))
    assert (line["Form"], line["Parameter_ID"], line["Borrowed_From_Key"]) == (form, parent, "") and "loanword" not in line["Tags"]


@pytest.mark.parametrize("place, form, lender", [
    ("912.3", "rātri", "10702"), ("530.23", "dhanī", "6722"), ("243.28", "kumārī", "3303"), ("659.2", "puṣyā", "8307"), ("269.1", "kṣut", "3716"),
    ("214.3", "kaṣ", "2970"),                                                                       # 'touchstone', learned beside the inherited kaṣ
    ("350.8", "carpaṭ", "4696-2"), ("463.15", "tuṅga", "5423-14"),
    ("159.16", "unnati", "2099"),                                                                    # Turner's table once had it under 1930 'well'
    ("341.12", "cakita", "4537"), ("151.11", "utsuk", "1886"), ("135.4", "āhlād", "1549"),          # named only inside an entry of Turner's
    ("4.23", "akram", "loan-dbia-3"), ("924.20", "lampaṭ", "loan-dedr-236"),                        # Sanskrit words that Turner lacks
])
def test_loans_from_sanskrit(place, form, lender):
    line = row(place)
    assert (line["Form"], line["Parameter_ID"], line["Borrowed_From_Key"]) == (form, "", f"id:{lender}")
    assert line["Tags"].endswith("loanword loan:Sanskrit")


def test_origins_that_the_forms_table_cannot_hold():
    assert origins("99.14") == [("11", "borrowed")]                                                 # ākāl 'famine': by Sen's etymology
    assert origins("911.15") == [("10702", "reflex")]                                               # rāti 'night', beside the learned rātri
    assert origins("98.3") == [("4", "reflex"), ("1256", "reflex")]                                 # two entries of Turner's have the word
    assert origins("97.9") == [("178", "derived")] and origins("468.21") == [("5958", "derived")]   # formed from words that only Turner has
    assert origins("121.21") == [("988-2", "reflex")]                                               # āmrā: as Jambu has it for Sen's word
    assert origins("324.5") == [("4321", "reflex")] and "loanword" not in row("324.5")["Tags"]      # gol 'round', which looks like Sanskrit too
    assert origins("8.13") == [("97-2x", "borrowed")]                                               # agriya
    # a Hindi or Punjabi word that Turner names as the source
    assert origins("428.11") == [("f_7s6lwotgtunly", "borrowed")] and row("428.11")["Tags"].endswith("loanword loan:Hindi")
    assert origins("922.1") == [("f_ts6ijrhykq62u", "borrowed")] and row("922.1")["Tags"].endswith("loanword loan:Punjabi uncertain")
    assert origins("842.2") == [("f_75svcbxkh53zi", "borrowed")]                                    # maylā 'dirt'
    assert origins("523.10") == origins("523.12") == [("f_ina5n5kvv235k", "borrowed")]              # dauṛ 'a run', dauṛāno 'to run'
    assert origins("214.6") == [("f_biaxmnjoqog4i", "derived")]                                     # kaṣan 'tightening', from Turner's kasā
    assert origins("1007.17") == [("12961-2", "reflex"), ("12962-2", "reflex"), ("13015", "reflex")]                                # sāmlāno


def test_loans_from_other_languages():
    """They lead to the source word that Sen names, which is a row of Sen's own file."""
    assert row("453.3")["Borrowed_From_Key"] == "sen1971bengali:donor:Pers:tā" and row("453.3")["Tags"].endswith("loanword loan:Persian")
    found = Counter(line["Borrowed_From_Key"].split(":")[2] for line in ROWS if line["Borrowed_From_Key"].startswith("sen1971bengali:donor:"))
    assert found == {"Pers": 259, "Ar": 148, "Port": 13, "Tr": 4, "Fr": 1, "H": 1, "Eng": 1}


def test_variants_of_a_loan_are_loans_and_derived_words_are_not():
    loans = {f"biswas2000:{found.key}": ["loanword", f"loan:{found.lender}"] for found in LINKS if found.relation == "borrowed"}
    for line in ROWS:
        base = loans.get(line["Variant_Of_Key"]) or loans.get(line["Entry_Key"], [])
        assert [tag for tag in line["Tags"].split() if tag.startswith("loan")] == base, line["Entry_Key"]


def test_words_whose_origin_turner_or_sen_doubts_are_uncertain():
    doubted = [line for line in ROWS if "uncertain" in line["Tags"].split() and not line["Variant_Of_Key"]]
    assert [line["Form"] for line in doubted] == ["abāk", "ām", "indhan", "upā", "car", "cācā", "ṭhikā", "ṭhikānā", "ḍuli", "thali", "dhan", "maynā", "lakhā"]
    assert sum(line["Status"] == "uncertain" for line in SIDECAR) == 5                              # the loans from Hindi and Punjabi among them


def test_a_linked_word_is_not_among_those_left_out():
    left = read(PKG / "candidates.csv")
    assert Counter(line["status"] for line in left) == MANIFEST["counts"]["words_compared_and_not_linked"] == {"rejected": 3803, "doubtful": 105}
    linked = {(found.key, etymon) for found in LINKS for etymon in found.etyma.split()}
    assert not [line for line in left if (line["key"], line["etymon"]) in linked]
    assert all(line["reason"] for line in left if line["status"] == "doubtful")


# ------------------------------------------------------------------ corrections and decisions


def test_corrections_apply_exactly_once():
    fixes, audit = read(PKG / "corrections.csv"), {a["entry"]: a for a in AUDIT}
    assert len(fixes) == repair.NUMBER == MANIFEST["counts"]["corrections"] == sum(len(a.get("corrections", [])) for a in AUDIT) == 2396
    for fix in fixes:
        assert f"p{fix['page']}:e{fix['entry']}" in audit and int(fix["times"]) > 0 and fix["find"] != fix["replace"] and fix["reason"], fix


def test_a_correction_that_does_not_fit_stops_the_import():
    def fix(find, replace, times=1):
        return {"page": "1", "entry": "1", "find": find, "replace": replace, "times": str(times)}

    assert repair.repair("a maund = 4 seers", [fix("4 seers", "40 seers")]) == "a maund = 40 seers"
    assert repair.repair("a club; a mace", [fix("a ", "the ", 2)]) == "the club; the mace"
    for wrong in (fix("5 seers", "50 seers"), fix("a", "the")):                                     # absent; four times instead of once
        with pytest.raises(SystemExit):
            repair.repair("a maund = 4 seers", [wrong])


def test_letters_that_dsal_exchanges():
    assert repair.by_rule("স্হান অন্কন পক্ক গ্রন্হ দন্ড গুন্ডা লন্ঠন") == repair.compose("স্থান অঙ্কন পক্ব গ্রন্থ দণ্ড গুন্ডা লন্ঠন")


def test_the_digit_zero_is_back():
    """DSAL's text has no 0 at all: "a maund = 4 seers"."""
    assert row("835.10")["Gloss"] == "a measure of weight (=40 seers or about 82 lbs.), a maund"
    assert "109350 foot-soldiers, 65610 cavalrymen, 21870 fighters" in row("5.18")["Gloss"]


def test_decisions_are_recorded():
    made = read(PKG / "editorial.csv")
    assert len(made) == 1228 and all(line["reason"] for line in made)
    assert {line["field"] for line in made} == {"gloss", "tags", "link", "stand", "base", "from", "note", "form"}
    # a feminine loses the meanings that fit only a man, and the word class that goes with them
    assert (row("6.20", "sub:4")["Gloss"], row("6.20", "sub:4")["Tags"]) == ("incestuous; an incestuous man", "adj m noun")
    assert (row("6.20", "sub:1")["Gloss"], row("6.20", "sub:1")["Tags"]) == ("incestuous", "adj f")
    assert (row("203.13")["Form"], row("203.14")["Form"]) == ("kamalā", "kamlā")                    # the goddess and the orange


def test_a_decision_without_effect_stops_the_import():
    article = "মন = _n_. the mind."
    assert shown(article, decisions=[(1, "মন", "gloss", "the soul")]) == ["man ‘the soul’ (noun)"]
    for wrong in [(1, "বন", "gloss", "the soul"), (2, "মন", "gloss", "the soul")]:
        with pytest.raises(ValueError):
            build(article, decisions=[wrong])


@pytest.mark.parametrize("place, expected", [
    # words that share an article, a heading or a spelling
    ("119.11:sub:3:synonym:1", "ābiṣkārak ‘a discoverer; an inventor’ (noun) from p119:e11"),
    ("406.19:variant:1", "jeṭhī ‘the common lizard found in dwelling-houses’ (noun alternate) variant of p406:e19"),
    ("406.20", "jeṭhī ‘the wife of an elder brother of one's father, an aunt’ (noun f alternate) [rejected spelling of <i>jeṭhi</i>] variant of p406:e18"),
    ("414.30", "jhā̃jh ‘strong heat; a strong pungent aroma or taste; severity or harshness’ (noun alternate) variant of p414:e22"),
    ("414.30:homonym:2", "jhā̃jh ‘a dish-shaped musical instrument played at the time of worshipping a deity’ (noun alternate) variant of p414:e23"),
    ("414.30:homonym:3", "jhā̃jh ‘a kind of shaggy fibrous rush or sedge growing in water’ (noun alternate) variant of p414:e29"),
    ("449.9:homonym:2", "-tamī ‘forming superlative adjectives’ (suffix f) [feminine of <i>tam</i>] variant of p448:e33"),
    ("733.16", "bāin ‘the eel’ (noun alternate) [compare the lamprey] variant of p743:e3"),
    ("733.16:homonym:2", "bāin ‘a player on a musical instrument of percussion’ (noun alternate) variant of p745:e15"),
    # references to the number that a homonym had in an older edition
    ("744.27", "bām ‘a fathom’ (noun alternate) variant of p734:e2"),
    ("922.8", "lagnā ‘attached or adhering or leaning to’ (adj f loanword loan:Sanskrit) [feminine of <i>lagna</i>] variant of p922:e6"),
    # labels: that of the main word, not "older"; "formal" only if it covers the word, and not on its colloquial form
    ("140.27", ("istri ‘a wife; a married woman; a woman; (used as a prefix) female, she-’ (noun adj vulgar alternate loanword loan:Sanskrit) "
                "variant of p1031:e5")),
    ("203.4", "kabhu ‘ever, at any time’ (adv poetic formal)"),
    ("304.6", "gahanā ‘an ornament’ (noun formal)"),
    ("299.11", "gaynā ‘an ornament’ (noun colloquial alternate) [colloquial corruption of <i>gahanā</i>] variant of p304:e6"),
    ("285.16:synonym:1", "khego ‘indicating: one who eats up, consuming, devouring’ (suffix m) [masculine of <i>khāgi</i>] variant of p277:e14"),
    ("478.13", "thāmāl ‘(architecture) plinth’ (noun)"),
    # vowel signs that DSAL's text has lost, and a headword that it has run into the article before
    ("380.11:sub:3", "chidrānusandhān ‘act of looking for others' fault’ (noun) from p380:e11"),
    ("900.1:sub:95", "raktātisār ‘blood-dysentery; bacillary dysentery; the bloody flux’ (noun) from p900:e1"),
    ("189.33:sub:3", "oyākiphhāl ‘conversant with the situation; well-informed of the situation’ (adj) from p189:e33:sub:2"),
    # a word that DSAL's text has lost, and feminines that the book prints after the abstract noun instead of their adjective
    ("53.13:sub:2", "abaguṇṭhita ‘veiled; concealed’ (adj) from p53:e13"),
    ("53.13:sub:2:inflection:1", "abaguṇṭhitā ‘veiled; concealed’ (adj f) [feminine of <i>abaguṇṭhita</i>] variant of p53:e13:sub:2"),
    ("828.33:sub:1:inflection:1", ("magnā ‘drowned; sunken; submerged; engrossed, absorbed; overwhelmed; latent, dormant’ (adj f) "
                                   "[feminine of <i>magna</i>] variant of p828:e33")),
    ("1005.21:sub:2:inflection:2", "sāntvanādātrī ‘one who consoles’ (adj noun f) [feminine of <i>sāntvanādātā</i>] variant of p1005:e21:sub:2:synonym:1"),
    # "or", "of" and "form" typed for one another, and two words in one
    ("582.7", "nirikh ‘rate or price’ (noun)"),
    ("466.8:sub:3", "tr̥ptikar ‘gratifying, satisfactory, satiating; highly pleasing or agreeable’ (adj) from p466:e8"),
    ("674.19:sub:1:synonym:1", ("pratāpānvita ‘mighty, powerful; domineeringly influential; (of the sun etc.) strongly burning or shining’ (adj) from p674:e19")),
])
def test_words_that_were_once_wrong(place, expected):
    assert in_a_line(row(*place.split(":", 1))) == expected


@pytest.mark.parametrize("place, expected", [
    ("97.10", "*ā̃ṭkuṛer beṭā* (আঁটকুড়ের বেটা) a barren woman's son, a monstrosity (a term of abuse); feminine *ā̃ṭkuṛer beṭi* (আঁটকুড়ের বেটি)"),
    ("236.18", "- *kī sundar!* (কী সুন্দর!) how beautiful!"),
    ("352.8", "*kī cāi* or *kī cāo* (কী চাই, কী চাও) what do you want?"),
    ("689.5", "*praśānta mahāsāgar* (প্রশান্ত মহাসাগর) the Pacific Ocean, the Pacific"),
    ("967.17", "- self-restraint, continence, temperance, sparingness: *bāksaṅjam* (বাক্‌সংযম)"),
])
def test_phrases_and_examples(place, expected):
    assert unicodedata.normalize("NFC", expected) in TEXTS[key(place)]["Content"]


# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize("articles, expected", [
    # compounds with a sign for the headword; examples and phrases go to a text
    (["গদা = _n_. a club; a mace. 【~ঘাত】 _n_. a stroke with a mace. 【~যুদ্ধ】 _n_. a fight with maces."],
     ["gadā ‘a club; a mace’ (noun)", "gadāghāt ‘a stroke with a mace’ (noun) from e1", "gadājuddha ‘a fight with maces’ (noun) from e1"]),
    (["মন = _n_. the mind (⟨মন ভালো নেই⟩). 【মন করা】 _v_. to intend. 【মন উঠা】 _v_. (fig.) to be satisfied. 【মনমরা】 _a_. sad."],
     ["man ‘the mind’ (noun) | - *man bhālo nei* (মন ভালো নেই)\n- *man karā* (মন করা) to intend\n- *man uṭhā* (মন উঠা) (figurative) to be satisfied",
      "manamrā ‘sad’ (adj) from e1"]),
    (["কী = _int_. how (⟨কী সুন্দর !⟩ how beautiful!); what (⟨কী কথা⟩ = what words)."],
     ["kī ‘how; what’ (interj) | - *kī sundar!* (কী সুন্দর!) how beautiful!\n- *kī kathā* (কী কথা) what words"]),
    (["কী = _pro_. what (⟨কী চাও ?⟩, ⟨' কী হে ! '⟩)."], ["kī ‘what’ (pron) | - *kī cāo?* (কী চাও?)\n- *'kī he!'* ('কী হে!')"]),
    (["চালানো = _v_. to introduce (⟨নোতুন নিয়ম চালানো,⟩.)."], ["cālāno ‘to introduce’ (verb) | *notun niyam cālāno* (নোতুন নিয়ম চালানো)"]),
    (["কাজ = _n_. work. 【(কোনো) কাজ করা】 _v_. to do something."], ["kāj ‘work’ (noun) | *(kono) kāj karā* ((কোনো) কাজ করা) to do something"]),
    (["বলা = _v_. to say. 【বলা যায়, বলা চলে】 it may be said."],
     ["balā ‘to say’ (verb) | *balā jāy* or *balā cale* (বলা যায়, বলা চলে) it may be said"]),
    (["কম = _a_. less. 【~সে কম】 at least."], ["kam ‘less’ (adj) | *kamse kam* (কমসে কম) at least"]),
    (["চৈত্র = _n_. the last month of the Bengali year, Chaitra (⟨চৈত্র⟩)."],                          # the name again, no example
     ["caitra ‘the last month of the Bengali year, Chaitra’ (noun)"]),
    # several words before one meaning: spellings are variants, other words stand alone
    (["বাড়ি, বাড়ী = _n_. a house."], ["bāṛi ‘a house’ (noun)", "bāṛī ‘a house’ (noun alternate) variant of e1"]),
    (["সূর্য, রবি = _n_. the sun."], ["sūrya ‘the sun’ (noun)", "rabi ‘the sun’ (noun)"]),
    (["সীসক, সীসা = , (coll.) 【সীসে】 _n_. lead."], ["sīsak ‘lead’ (noun)", "sīsā ‘lead’ (noun)", "sīse ‘lead’ (noun colloquial)"]),
    (["জল = _n_. water. 【~পাত্র, ~ভাণ্ড】 _n_. a pot of water."],
     ["jal ‘water’ (noun)", "jalapātra ‘a pot of water’ (noun) from e1", "jalbhāṇḍa ‘a pot of water’ (noun) from e1"]),
    (["বই = _n_. (also 【বহি】) a book."], ["bai ‘a book’ (noun)", "bahi ‘a book’ (noun) from e1"]),
    # the sign can stand for a stem that sounds otherwise; a word in two articles whose meaning is the same has one row
    (["শ্যাম = _a_. dark. 【~লতা】 _n_. a creeper. 【~বর্ণ】 _a_. dark-coloured."],
     ["śyām ‘dark’ (adj)", "śyāmalatā ‘a creeper’ (noun) from e1", "śyāmbarṇa ‘dark-coloured’ (adj) from e1"]),
    (["ছেঁড়া, = (coll.) 【ছেঁড়ো】 _a_. torn.", "ফাটা, = (coll.) 【ছেঁড়ো】 _a_. torn."],
     ["chẽṛā ‘torn’ (adj)", "chẽṛo ‘torn’ (adj colloquial alternate) variant of e1", "phāṭā ‘torn’ (adj)"]),
    # affixes keep their hyphen
    (["অ- = _pfx_. un-, in-. 【-ময়】 _sfx_. full of."], ["a- ‘un-, in-’ (prefix)", "-may ‘full of’ (suffix) from e1"]),
    (["-জ = _a_. (_in comp_.) born of."], ["-ja ‘born of’ (adj) [in compounds]"]),
])
def test_articles(articles, expected):
    assert shown(*articles) == expected


@pytest.mark.parametrize("articles, expected", [
    (["বিড়াল = _n_. the cat. _fem_. 【বিড়ালী】."],
     ["biṛāl ‘the cat’ (noun)", "biṛālī ‘the cat’ (noun f) [feminine of <i>biṛāl</i>] variant of e1"]),
    # the feminine that the book gives, in the text or after the form
    (["রাজা = _n_. a king (_fem_. a queen), a ruler. _fem_. 【রানি】."],
     ["rājā ‘a king (feminine: a queen), a ruler’ (noun)", "rāni ‘a queen, a ruler’ (noun f) [feminine of <i>rājā</i>] variant of e1"]),
    (["রানি = _n. fem_. a queen. _masc_. 【রাজা】 a king."],
     ["rāni ‘a queen’ (noun f)", "rājā ‘a king’ (noun m) [masculine of <i>rāni</i>] variant of e1"]),
    # only the meanings of its word class; a feminine at the end of the noun is also that of the adjective before it
    (["বীর = _n_. a hero. ☐ _a_. brave.", "বীরা = _a. fem_. of 【বীর ।】"],
     ["bīr ‘a hero; brave’ (noun adj)", "bīrā ‘brave’ (adj f) [feminine of <i>bīr</i>] variant of e1"]),
    (["খেপা = _v_. to go mad. ☐ _a_. mad. _fem_. 【খেপি】."],
     ["khepā ‘to go mad; mad’ (verb adj)", "khepi ‘mad’ (adj f) [feminine of <i>khepā</i>] variant of e1"]),
    # a feminine with a meaning of its own, and two at once
    (["আত্মজ = _a. & n._ self-begotten; a son. _fem_. 【আত্মজা】 a daughter."],
     ["ātmaj ‘self-begotten; a son’ (adj noun)", "ātmajā ‘a daughter’ (noun f) [feminine of <i>ātmaj</i>] variant of e1"]),
    (["ঘোড়া = _n_. the horse. _fem_. 【ঘোড়ি, ঘুড়ি】 the mare."],
     ["ghoṛā ‘the horse’ (noun)", "ghoṛi ‘the mare’ (noun f) [feminine of <i>ghoṛā</i>] variant of e1",
      "ghuṛi ‘the mare’ (noun f alternate) [feminine of <i>ghoṛā</i>] variant of e1"]),
    (["পণ্ডিত = _n_. a scholar. _fem_. 【পণ্ডিতা, পণ্ডিতানী】."],
     ["paṇḍit ‘a scholar’ (noun)", "paṇḍitā ‘a scholar’ (noun f) [feminine of <i>paṇḍit</i>] variant of e1",
      "paṇḍitānī ‘a scholar’ (noun f) [feminine of <i>paṇḍit</i>] variant of e1"]),
    (["নাগ = _n_. the snake.", "নাগিনী, নাগী = _fem_. forms of 【নাগ ।】"],
     ["nāg ‘the snake’ (noun)", "nāginī ‘the snake’ (noun f) [feminine form of <i>nāg</i>] variant of e1",
      "nāgī ‘the snake’ (noun f) [feminine form of <i>nāg</i>] variant of e1"]),
    # "X see Y", and the article of Y has it as a feminine: one row, which belongs to Y
    (["অজ = _n_. the ram. _fem_. 【অজা】 the ewe.", "অজা = see 【অজ ।】"],
     ["aj ‘the ram’ (noun)", "ajā ‘the ewe’ (noun f) [feminine of <i>aj</i>] variant of e1"]),
    # the masculine of a feminine is not feminine
    (["খাকি = _sfx. fem_. one who eats.", "খেকো = _masc_. of 【খাকি ।】"],
     ["khāki ‘one who eats’ (suffix f)", "kheko ‘one who eats’ (suffix m) [masculine of <i>khāki</i>] variant of e1"]),
    # the form belongs to the last word, not to the phrase between them; a phrase can have a feminine of its own
    (["সাহস = _n_. courage. 【সাহসী】 _a_. brave. 【সাহসী হওয়া】 _v_. to be brave. _fem_. 【সাহসিনী】."],
     ["sāhas ‘courage’ (noun) | *sāhasī haoyā* (সাহসী হওয়া) to be brave", "sāhasī ‘brave’ (adj) from e1",
      "sāhasinī ‘brave’ (adj f) [feminine of <i>sāhasī</i>] variant of e1:sub:1"]),
    (["গৃহ = _n_. a house. 【গৃহের কর্তা】 a householder. _fem_. 【গৃহের কর্ত্রী】."],
     ["gr̥ha ‘a house’ (noun) | *gr̥her kartā* (গৃহের কর্তা) a householder; feminine *gr̥her kartrī* (গৃহের কর্ত্রী)"]),
    (["আমি = _pro_. I. _pl_. 【আমরা】 we."], ["āmi ‘I’ (pron)", "āmrā ‘we’ (pron pl) [plural of <i>āmi</i>] variant of e1"]),
    (["তাহাকে = _pro_. him. _pl_. 【তাহাদিগকে】, (rej.) 【তাহাদেরকে】 them."],
     ["tāhāke ‘him’ (pron)", "tāhādigke ‘them’ (pron pl) [plural of <i>tāhāke</i>] variant of e1",
      "tāhāderke ‘them’ (pron pl) [plural of <i>tāhāke</i>; rejected spelling] variant of e1"]),
    (["আগলা = _v_. to guard.", "আগলি = _imperf_. form of 【আগলা ।】"],
     ["āglā ‘to guard’ (verb)", "āgli ‘to guard’ (verb conjunctive-participle) [conjunctive participle form of <i>āglā</i>] variant of e1"]),
    (["চাওয়া = _v_. to want.", "চাই, চায় = (_pr. t_.) forms of 【চাওয়া ।】"],
     ["cāoyā ‘to want’ (verb)", "cāi ‘to want’ (verb pres) [present form of <i>cāoyā</i>] variant of e1",
      "cāy ‘to want’ (verb pres) [present form of <i>cāoyā</i>] variant of e1"]),
])
def test_inflected_forms(articles, expected):
    assert shown(*articles) == expected


@pytest.mark.parametrize("articles, expected", [
    (["আসা = _v_. to come.", "আইসা = obs. form of 【আসা ।】"], "āisā ‘to come’ (verb archaic alternate) variant of e1"),
    (["মূর্তি = _n_. an image.", "মুরতি = poet. corrup. of 【মূর্তি ।】"],
     "murati ‘an image’ (noun poetic alternate) [poetic corruption of <i>mūrti</i>] variant of e1"),
    (["কাঁচি = _n_. scissors.", "কাঁচিয়া = older form of 【কাঁচি】 (dial.)."],
     "kā̃ciyā ‘scissors’ (noun dialectal alternate) [older form of <i>kā̃ci</i>] variant of e1"),
    (["টস = _int_. expressing the sound of dripping.", "টুস = a milder form of 【টস ।】"],
     "ṭus ‘expressing the sound of dripping’ (interj alternate) [milder form of <i>ṭas</i>] variant of e1"),
    (["গাঁদা = _n_. the marigold.", "গেঁদা = _rej_. form of 【গাঁদা ।】"],
     "gẽdā ‘the marigold’ (noun alternate) [rejected form of <i>gā̃dā</i>] variant of e1"),
    (["মেষ = _n_. the ram. _fem_. 【মেষী】 the ewe.", "মেষি = var. of 【মেষী ।】"], "meṣi ‘the ewe’ (noun f alternate) variant of e1"),
    # "see" and "same as" lead to another spelling or to another word
    (["পাখি = _n_. a bird.", "পাখী = see 【পাখি ।】"], "pākhī ‘a bird’ (noun alternate) variant of e1"),
    (["টা-টা = _int_. good-bye.", "টা টা = same as 【টা-টা ।】"], "ṭā ṭā ‘good-bye’ (interj alternate multiword-expression) variant of e1"),
    (["দিগঙ্গনা = _n_. a nymph of a quarter.", "দিকবধূ = same as 【দিগঙ্গনা ।】"], "dikabdhū ‘a nymph of a quarter’ (noun) [same as <i>digaṅganā</i>]"),
    (["তবলচি = see 【তবলা ।】"], "tabalci [see <i>tablā</i>]"),                                      # no article for it: no meaning
    # a variant of a variant hangs on the main word and keeps the label; a colloquial spelling does not take over "formal"
    (["স্ত্রী = _n_. a wife.", "ইস্তিরি = vul. corrup. of 【স্ত্রী ।】", "ইস্ত্রি = var. of 【ইস্তিরি ।】"], "istri ‘a wife’ (noun vulgar alternate) variant of e1"),
    (["নাহি = (for. & poet.) _v_. is not. ☐ _adv_. (rare.) not.", "নাই = pop. corrup. of 【নাহি ।】"],
     "nāi ‘is not; (rare) not’ (verb adv colloquial alternate) [popular corruption of <i>nāhi</i>] variant of e1"),
])
def test_cross_references(articles, expected):
    assert shown(*articles)[-1] == expected


def test_a_reference_to_two_words_gives_a_row_for_each():
    assert shown("ডেঁয়ে^1^ = _n_. an ant.", "ডেঁয়ে^2^ = _n_. a fruit.", "ডেয়ে, ডেয়ো = var. of 【ডেঁয়ে^1^】 & 【ডেঁয়ে^2^】.")[2:] == [
        "ḍeye ‘an ant’ (noun alternate) variant of e1", "ḍeye ‘a fruit’ (noun alternate) variant of e2",
        "ḍeyo ‘an ant’ (noun alternate) variant of e1", "ḍeyo ‘a fruit’ (noun alternate) variant of e2"]
    assert shown("কষ = _n_. tannin.", "কশ = _n_. the corner of the mouth.", "কস = var. of 【কষ】 & 【কশ】.")[2:] == [
        "kas ‘tannin’ (noun alternate) variant of e1", "kas ‘the corner of the mouth’ (noun alternate) variant of e2"]
    assert shown("পড়া^1^ = _v_. to fall. 【পড়ানো】 _v_. to fell.", "পড়া^2^ = _v_. to read. 【পড়ানো】 _v_. to teach.",
                 "পড়ানো = see 【পড়া^1^】 & 【পড়া^2^】.")[2:] == ["paṛāno ‘to fell’ (verb) from e1", "paṛāno ‘to teach’ (verb) from e2"]
    # but one row is enough if they mean the same
    assert shown("আলো = _n_. light; lustre.", "আলোক = _n_. light; lustre.", "আল = var. of 【আলো】 & 【আলোক】.")[2:] == [
        "āl ‘light; lustre’ (noun alternate) variant of e1"]


def test_a_word_in_two_articles_has_one_row():
    assert shown("নামা = _v_. to go down. 【নামানো】 _v_. to bring down.", "নামানো = _v_. to bring down.") == [
        "nāmā ‘to go down’ (verb)", "nāmāno ‘to bring down’ (verb) from e1"]
    # the label that only one of them gives is kept
    assert shown("বেটা = _n_. a son. 【বেটাছেলে】 _n_. a male.", "বেটাছেলে = (vul.) _n_. a male.")[1:] == ["beṭāchele ‘a male’ (noun vulgar) from e1"]
    assert row("785.18")["Tags"] == "noun vulgar"


def test_base_words():
    # a compound that stands in the articles of both its parts comes from both, any other word from the one that it contains
    assert shown("হাল = _n_. the present time. 【হালখাতা】 _n_. a new ledger. 【হালচাল】 _n_. manners.",
                 "খাতা = _n_. a ledger. 【হালখাতা, হালচাল】 _n_. a new ledger.") == [
        "hāl ‘the present time’ (noun)", "hālkhātā ‘a new ledger’ (noun) from e1|e2", "hālcāl ‘manners’ (noun) from e1", "khātā ‘a ledger’ (noun)"]
    assert "trikoṇī ‘three-cornered’ (adj) from e2" in shown(
        "কোণ = _n_. an angle. 【ত্রিকোণী】 _a_. three-cornered.", "ত্রিকোণ = _n_. a triangle. 【ত্রিকোণী】 _a_. three-cornered.")
    # of several headwords the nearest one
    assert shown("গোপিনী, গোপী = _n_. a milkmaid. 【গোপীচন্দন】 _n_. a white clay. 【গোপিনীবল্লভ】 _n_. Krishna.")[2:] == [
        "gopīcandan ‘a white clay’ (noun) from e1:synonym:1", "gopinīballabh ‘Krishna’ (noun) from e1"]
    # an article that DSAL has run into the one before: a decision sets it apart
    assert shown("লাবণ্য = _n_. grace. 【~ময়】 _a_. graceful. 【লাভ】 _n_. profit. 【লাভকর】 _a_. profitable.",
                 decisions=[(1, "লাভ", "from", "-"), (1, "লাভকর", "from", "লাভ@1000.1")])[1:] == [
        "lābaṇyamay ‘graceful’ (adj) from e1", "lābh ‘profit’ (noun)", "lābhkar ‘profitable’ (adj) from e1:sub:2"]
    # in the dictionary
    assert {tail: row("927.21", tail)["Derivation_Parent_Keys"] for tail in ("sub:1", "sub:2", "sub:5", "sub:6:synonym:1")} == {
        "sub:1": key("927.21"), "sub:2": "", "sub:5": key("927.21", "sub:2"), "sub:6:synonym:1": key("927.21", "sub:2")}
    assert row("322.14", "sub:2")["Derivation_Parent_Keys"] == key("322.14", "synonym:1")            # gopīcandan
    assert row("630.13", "sub:1")["Derivation_Parent_Keys"] == key("630.10")                         # paścādgaman, from paścāt


@pytest.mark.parametrize("text, tags", [
    ("_v. imperf_. having done.", "verb conjunctive-participle"), ("_n. & a_. two.", "noun adj"), ("_n. pl_. men.", "noun pl"),
    ("_a_. (also _adv_.) strongly.", "adj adv"), ("_a. (also adv.)_ strong.", "adj adv"),
    # a label is a tag only if it covers all meanings
    ("_n_. (poet.) the eye.", "noun poetic"), ("_n_. (poet.) the eye; (poet.) sight.", "noun poetic"), ("_n_. the eye; (poet.) sight.", "noun"),
    ("_n_. (High Beng.) a house.", "noun formal"), ("_n_. (ind.) a wife.", "noun vulgar"), ("_n_. (dero.) a fellow.", "noun pejorative"),
])
def test_word_classes_and_labels(text, tags):
    assert build(f"মন = {text}")[0]["Tags"] == tags


@pytest.mark.parametrize("text, expected", [
    ("_n_. the eye; (poet.) sight.", "the eye; (poetic) sight"),
    ("_n_. work; (gr.) the object.", "work; (grammar) the object"),
    ("_n_. a pot (esp. of metal); usu. a bowl; (loos.) a man.", "a pot (especially of metal); usually a bowl; (loosely) a man"),
    ("_n_. (bot.) (of trees (esp. fruit)) the plum.", "(botany) (of trees (especially fruit)) the plum"),
    ("_n_. a title, a surname etc.; an M.A., a degree.", "a title, a surname etc.; an M.A., a degree"),
    ("_n_. an era beginning from 78 A.D.. , used in India.", "an era beginning from 78 A.D., used in India"),
    ("_n_. a king; a ruler. ☐ _a_. ruling; a king.", "a king; a ruler; ruling"),
    ("_n_. the letter ⟨ক⟩; used like ⟨খাট⟩.", "the letter ka; used like khāṭ"),
    # the same abbreviation for two words, and a label with what it applies to
    ("_n_. (of lit. composition) a style.", "(of literary composition) a style"),
    ("_n_. (pol. parties) a union.", "(political parties) a union"),
    ("_a_. (gr.—of a sentence) having no verb.", "(grammar, of a sentence) having no verb"),
])
def test_meanings(text, expected):
    assert meaning_of(text) == expected


# ------------------------------------------------------------------ the review and the compiled tables


def test_the_last_sample_has_no_material_error():
    verdicts, rounds = read(PKG / "sample-review.csv"), MANIFEST["review_samples"]
    assert Counter(line["Seed"] for line in verdicts) == {found["seed"]: found["size"] for found in rounds}
    assert rounds[-1]["size"] == 20 and rounds[-1]["material_errors"] == 0
    assert {line["Entry"] for line in verdicts} <= {article["entry"] for article in AUDIT}
    assert all(line["Material_Error"] == "no" or line["Review_Note"] for line in verdicts)


@pytest.fixture(scope="module")
def compiled():
    """What a build made of this source: the nodes by Entry_Key, the links that start there, and the IDs of entries and of Sen's source words."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if "biswas2000[" in line["Source"] and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    keys = {line["Form_ID"]: line["Source_Key"] for line in read(ROOT / "data/form-identities.csv")
            if line["Form_ID"] in nodes or line["Source_Key"].startswith("sen1971bengali:donor:") and line["Status"] == "active"}
    links = defaultdict(set)
    for edge in read(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in nodes:
            links[keys[edge["Child_ID"]]].add((edge["Kind"], edge["Parent_ID"]))
    ids = {line["Legacy_ID"]: line["Form_ID"] for line in read(ROOT / "cldf/form-id-aliases.csv")}
    return {keys[ident]: node for ident, node in nodes.items()}, links, ids | {name: ident for ident, name in keys.items()}


# Corrected here after the tables were built last: sastā, also written śastā, is a loan, and beṇi 'braid, tress' led to
# the confluence of two rivers. The next build brings it in.
AWAITING_REBUILD = {"biswas2000:p998:e4", "biswas2000:p940:e26", "biswas2000:p785:e32"}


def test_every_row_survives_the_build(compiled):
    nodes, _, _ = compiled
    unsettled = unsettled_links(STEM)                             # a doubtful link, also one from Jambu's own sets, gives a tag
    waiting = {word for word, _, _ in awaiting_rebuild()}         # and a new one only with the next build
    assert set(nodes) == set(BY_KEY)
    for name, node in nodes.items():
        line = BY_KEY[name]
        assert all(node[field] == line[field] for field in ("Language_ID", "Native", "Etymology", "Source")), name
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]), name
        assert (node["Description"], node["Original"], node["Form"]) == (line["Notes"], line["Form"], house(line["Form"])), name
        tags = set(line["Tags"].split()) | ({"uncertain"} if node["ID"] in unsettled else set())
        assert set(node["Tags"].split()) == tags or name in AWAITING_REBUILD or node["ID"] in waiting, name


def test_every_link_survives_the_build(compiled):
    nodes, links, ids = compiled
    sidecar = defaultdict(set)
    for line in SIDECAR:
        sidecar[line["Form_ID"]].add((line["Kind"], ids.get(line["Etymon_ID"], line["Etymon_ID"])))
    for name, line in BY_KEY.items():
        lender, parents = line["Borrowed_From_Key"].removeprefix("id:"), line["Derivation_Parent_Keys"].split("|")
        if line["Parameter_ID"]:
            expected = {("reflex", line["Parameter_ID"])}
        elif lender:
            expected = {("borrowed", ids.get(lender, lender) if lender.startswith(("loan-", "sen1971")) else lender)}
        elif line["Variant_Of_Key"]:
            expected = {("variant", nodes[line["Variant_Of_Key"]]["ID"])}
        elif line["Derivation_Parent_Keys"]:
            expected = {("derived" if len(parents) == 1 else "component", nodes[parent]["ID"]) for parent in parents}
        else:
            expected = sidecar[nodes[name]["ID"]]
        expected = as_built(nodes[name]["ID"], expected)
        assert links[name] == expected or name in AWAITING_REBUILD or links[name] <= expected and {
            (nodes[name]["ID"], parent, kind) for kind, parent in expected - links[name]} <= awaiting_rebuild(), name
