"""Platts, A Dictionary of Urdū, Classical Hindī, and English (1884): source package tests."""

import csv
import gzip
import hashlib
import io
import json
import lzma
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, form_ids, home, without_persian_arabic_loans
from gloss_policy import public_gloss, spelt_as_meant
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/platts_urdu_1884"
STEMS = ("20261231-platts-urdu", "20261231-platts-urdu-persoarabic")                  # Indic words; Persian and Arabic ones
REGISTRY = ROOT / "data/form-identities.csv"
_PACKAGE, (articles, cited, describe, entries, extract, link, lookup, match, origins, outputs, parse, refer, regular, relate, rows, scripts,
           spelling) = _package_modules.load(
    PKG, "articles", "cited", "describe", "entries", "extract", "link", "lookup", "match", "origins", "outputs", "parse", "refer", "regular",
    "relate", "rows", "scripts", "spelling")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


def is_pointer(path):
    with Path(path).open("rb") as handle:
        return handle.read(20).startswith(b"version https://git")


FILES = {stem: read(ROOT / f"data/other/forms/{stem}.csv", header=False) for stem in STEMS}
ROWS = [dict(zip_longest(rows.FIELDS, line, fillvalue="")) for stem in STEMS for line in FILES[stem]]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
PROFILE = {line[10]: profile for profile, stem in rows.STEMS.items() for line in FILES[stem]}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEMS[0]}.csv")
SIDECARS = {stem: without_persian_arabic_loans(read(ROOT / f"data/other/forms/etymologies/{stem}.csv")) for stem in STEMS}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
PLACE = re.compile(r"platts1884:p(\d{4}):e(\d{3})(:.+)?")


@lru_cache(maxsize=1)
def audit():
    with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


@lru_cache(maxsize=1)
def identifiers():
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give it."""
    known = {} if is_pointer(REGISTRY) else form_ids()
    return {line[10]: known.get(line[10]) or mint_id(fingerprint({}, line[10]), f"{stem}-{i}", set())
            for stem in STEMS for i, line in enumerate(FILES[stem])}


@lru_cache(maxsize=1)
def sidecar_links():
    """Form_ID → its lines in the sidecar, best first."""
    found = defaultdict(list)
    for stem in STEMS:
        for line in SIDECARS[stem]:
            found[line["Form_ID"]].append(line)
    return {ident: sorted(lines, key=lambda line: int(line["Rank"])) for ident, lines in found.items()}


def key(place):
    """``72/12`` → the Entry_Key of the twelfth article on page 72; ``72/12:compound:3`` → of the third compound in it."""
    page, number, rest = re.fullmatch(r"(\d+)/(\d+)(:.+)?", place).groups()
    return f"platts1884:p{int(page):04d}:e{int(number):03d}{rest or ''}"


def place(name):
    page, number, rest = PLACE.fullmatch(name).groups()
    return f"{int(page)}/{int(number)}{rest or ''}"


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


def loans(line):
    return [tag[5:] for tag in line["Tags"].split() if tag.startswith("loan:")]


# ------------------------------------------------------------------ the installed files


@pytest.fixture(scope="module")
def made():
    """What the importer makes of the saved articles and the tables, with the links that the audit file records for them.

    It reads the whole dictionary, which takes a minute.  The links are not looked up again: on later tables of CDIAL
    the importer can find others.
    """
    def recorded(found):
        return link.Link(found.get("parent", ""), found.get("kind", ""), found.get("rule", ""), [tuple(pair) for pair in found.get("others", [])],
                         found.get("rejected", []), lender=found.get("lender", ""), by=found.get("by", ""))

    second = {}                                                 # second spellings that CDIAL has under an entry of their own
    for name, line in BY_KEY.items():
        if re.search(r":e\d+(?::[b-z])?:alternate:\d+$", name) and (found := own_links(name)):
            second[entries.house(line["Form"], PROFILE[name]), line["Gloss"]] = link.Link(*found[0], others=found[1:], by="CDIAL")
    book = entries.Dictionary(articles.load())
    book.build()
    links = {entry: recorded(line.get("link", {})) for entry, line in zip(book.entries, audit(), strict=True)}
    decisions = {line["Entry_Key"]: link.decided(line) for line in read(PKG / "links_by_hand.csv")}
    links |= {new: decisions[new.key] for entry in book.entries for new in entry.compounds if new.key in decisions}
    linker = SimpleNamespace(printed=lambda form, meaning: second.get((form, meaning), link.Link()),
                             chosen=lambda name: decisions.get(name, link.Link()))
    noted = {(line["Entry_Key"], line["Etymon_ID"]) for line in read(PKG / "link_notes.csv")}
    return rows.Rows(book, links, linker, noted).build()


# The note of a link that was added after the import begins with the word itself: "sĩhāsan < siṁhāsana; a learned word".
ADDED_LATER = re.compile(r"(?:perhaps )?\S.*?(?: < |, derived from )")


def own_links(name, later=False):
    """(parent, kind) of the older words that a row hangs on, best first. Links added after the import count only with ``later``."""
    line = BY_KEY[name]
    if line["Parameter_ID"]:
        return [(line["Parameter_ID"], "reflex")]
    if line["Borrowed_From_Key"]:
        return [(line["Borrowed_From_Key"].removeprefix("id:"), "borrowed")]
    return [(found["Etymon_ID"], found["Kind"]) for found in sidecar_links().get(identifiers()[name], [])
            if later or not ADDED_LATER.match(found["Notes"])]


def at_home(links):
    """These links with the entry that has the words of a joined one. Its number may be a permanent ID in the sidecar since a build."""
    return [(home(parent), kind) for parent, kind in links]


def test_the_importer_gives_the_installed_rows_and_texts(made):
    for stem, mine in outputs.by_file(made).items():
        for row, line in zip(mine, FILES[stem], strict=True):
            assert list(row.values.values()) == line + [""] * (len(rows.FIELDS) - len(line))
    for text, line in zip(made.texts, TEXTS, strict=True):
        assert text == line


def test_the_audit_file_has_what_became_of_each_article(made):
    found = outputs.rows_of(made)
    for entry, line in zip(made.dictionary.entries, audit(), strict=True):
        assert json.loads(json.dumps(outputs.record(made, entry, found[entry]))) == line
    assert sorted(name for line in audit() for name in line["rows"]) == sorted(BY_KEY)


def test_the_sidecars_have_the_links_that_the_rows_cannot_hold(made):
    """Links that somebody adds later belong to other words, and the importer keeps them."""
    own = defaultdict(list)
    names = {ident: name for name, ident in identifiers().items()}
    for stem, mine in outputs.by_file(made).items():
        linked = {row.key: row.links for row in mine if outputs.in_sidecar(row)}
        for line in SIDECARS[stem]:
            name = names[line["Form_ID"]]
            assert not any(BY_KEY[name][field] for field in ("Parameter_ID", "Borrowed_From_Key", "Variant_Of_Key")), line
            if name in linked:
                own[stem].append(line)
        assert {name: at_home(own_links(name)) for name in linked} == {name: at_home(links) for name, links in linked.items()}
    assert outputs.statistics(made, own) == MANIFEST["counts"]


def test_the_articles_are_those_of_the_saved_pages():
    pages = read(PKG / "pages.csv")
    found = Counter(page for page, _, _ in extract.articles())
    assert [int(page["Page"]) for page in pages] == list(range(1, 1255))
    assert found == {int(page["Page"]): int(page["Entries"]) for page in pages if page["Entries"] != "0"}
    assert [page["Page"] for page in pages if page["Entries"] == "0"] == ["202", "203", "1082", "1097", "1110"]       # the middle of long articles
    assert found.total() == MANIFEST["source"]["articles"] == 56282 and len(audit()) == MANIFEST["counts"]["articles"] == 56285
    assert hashlib.sha256((PKG / "articles.jsonl.xz").read_bytes()).hexdigest() == MANIFEST["source"]["articles_sha256"]
    # an article that holds further headwords
    assert [line["entry"] for line in audit() if not line["entry"].split("/")[1].isdigit()] == ["1010/17b", "1068/3b", "1068/3c"]


def test_rows_cite_the_page_and_the_entry():
    """An article that runs over a page break stands on DSAL's page where it ends, and cites all of its pages."""
    assert len(ROWS) == len(BY_KEY) and {len(line) for stem in STEMS for line in FILES[stem]} == {15, 16}
    spans = Counter()
    for line in ROWS:
        page, number, rest = PLACE.fullmatch(line["Entry_Key"]).groups()
        first, last, entry, part = re.fullmatch(r"platts1884\[pp?\. (\d+)(?:–(\d+))?, entry (\d+)([bc]?)\]", line["Source"]).groups()
        assert (int(page), int(number), (rest or "")[1:2] if part else "") == (int(last or first), int(entry), part)
        assert line["Language_ID"] == "H" and not line["Phonemic"] and not line["Cognateset"]
        spans[int(last or first) - int(first)] += not rest
    assert spans[0] > 55000 and max(spans) == 3


def test_the_bibliography_has_the_source():
    record = re.search(r"@book\{platts1884,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[1]
    assert "permission via the SARVA project" in record and f"{len(audit()):,}" in record and f"{len(ROWS):,}" in record


def gives(text, number):
    return re.search(rf"(?<!\d)(?<!\d,){number:,}(?!,?\d)", text)


def test_the_notes_give_the_present_numbers():
    notes, counts = (PKG / "README.md").read_text(encoding="utf-8"), MANIFEST["counts"]
    tables = re.findall(r"^\| `(\w+\.csv)` \| ([\d,]+) \|", notes, re.M)
    assert len(tables) == 11
    for name, number in tables:
        assert int(number.replace(",", "")) == len(read(PKG / name)), name
    words = Counter(letters for line in audit() for letters in [line.get("letters", "")])
    formed = [line for line in ROWS if parents(line)]
    unlinked = Counter(line.get("letters", "") for line in audit() if line["status"] == "no link")
    for number in (
            len(ROWS), *counts["rows_by_file"].values(), *counts["rows_by_kind"].values(), *counts["sidecar_links"].values(),
            *counts["entry_texts"].values(), counts["compounds"]["without a word class: in the article only"],
            counts["compounds"]["printed twice, one row"], counts["without_gloss"], *(words[letter] for letter in "HSPA"),
            sum("loanword" in line["Tags"].split() for line in ROWS), len(formed), sum(":compound:" not in line["Entry_Key"] for line in formed),
            unlinked.total(), unlinked["H"], unlinked["S"], sum(len(line["Gloss"]) > 110 for line in ROWS)):
        assert gives(notes, number), number
    section = re.search(r"^## Platts's Urdu dictionary .*?(?=^## )", (ROOT / "README.md").read_text(encoding="utf-8"), re.M | re.S)[0]
    kinds, links = counts["rows_by_kind"], counts["row_links"]
    older = links["under a CDIAL entry"] + links["borrowed from a CDIAL headword"] + links["linked in the etymology sidecar"]
    for number in (len(ROWS), kinds["headword"], kinds["compound"], len(read(PKG / "headword_corrections.csv")), older,
                   len(formed), links["variant of another word"], links["no link"]):
        assert gives(section, number), number


# ------------------------------------------------------------------ columns


def test_meanings_are_clean():
    for line in ROWS:
        gloss, name = line["Gloss"], line["Entry_Key"]
        assert not re.search(r"[«»‹›⟦⟧{}<>|_\ufffd]|\s{2}|^\W*\s|\s[,;:.)]|\(\s|[,;:(]$|,,|,(?=[a-z])|ooneself|\bun (?=even\b)", gloss), (name, gloss)
        assert not re.search(r"(?:\bor void of|\bviz\.|\bq\.v\.?|\S the)$|^(?:&c|q\.v|i\.e|= )", gloss), (name, gloss)
        assert gloss.count("(") == gloss.count(")"), (name, gloss)
        senses = [sense.strip().casefold() for sense in gloss.split(";")]
        assert len(senses) == len(set(senses)) and public_gloss(gloss, line["Source"]) == spelt_as_meant(gloss), (name, gloss)


def test_words_without_a_meaning():
    """Articles that only point to a word that is no headword, or that give no meaning."""
    assert " ".join(sorted((place(line["Entry_Key"]) for line in ROWS if not line["Gloss"]),
                           key=lambda at: [int(n) for n in re.findall(r"\d+", at)])) == (
        "3/53 7/29 7/42 43/29 43/31 43/32 44/43 44/44 56/19 88/24 101/11 121/17 128/3 131/24 135/49 230/29 258/23 279/8:compound:4 281/54 "
        "320/31 340/7 362/1 370/7 395/22:compound:2 395/22:compound:2:alternate:2 521/1:compound:17 589/26 654/22 715/37 812/15 821/61 843/44 "
        "895/8 961/27 1069/1:compound:5 1069/1:compound:5:alternate:2 1069/1:compound:41 1093/16 1118/1:compound:18 1123/1 1195/7 1252/56")


def test_spellings():
    letters, scripts_used = Counter(), Counter()
    for line in ROWS:
        name, form = line["Entry_Key"], line["Form"]
        assert form == unicodedata.normalize("NFC", form) and re.fullmatch(r"\S+(?: \S+)*", form), (name, form)
        letters.update(unicodedata.normalize("NFD", form))
        assert ":compound:" not in name or not line["Native"], name                       # compounds are printed in roman letters
        for native in filter(None, line["Native"].split("; ")):
            script = "Deva" if re.fullmatch(r"[\u0900-\u097f\u200c\u200d ().-]+", native) else "Arab"
            assert script == "Deva" or re.fullmatch(r"[\u0600-\u06ff\u200c ()-]+", native), (name, native)
            assert not re.search("[ٿڐڙ]", native), (name, native)                          # the letters that DSAL types for ٹ ڈ ڑ
            scripts_used[script] += 1
    assert not re.search("[\u0400-\u04ffụ]", "".join(line["Form"] for line in ROWS))
    assert scripts_used["Arab"] > 60000 and scripts_used["Deva"] > 40000
    assert set("".join(letters)) <= set("abcdefghijklmnopqrstuvwxyz -ʻʼ" "\u0300\u0301\u0303\u0304\u0306\u0307\u030c\u0323\u0324\u0325\u0331\u0320\u0332\u035f"), \
        sorted(letters)


def test_origins_and_notes():
    """The brackets are printed evenly, and typing errors of DSAL in the Devanagari are gone."""
    bare = GRAMMATICAL_TAGS | {"nom", "permissive", "completive"}
    for line in ROWS:
        name, origin, note = line["Entry_Key"], line["Etymology"], line["Notes"]
        for text in (origin, note):
            assert not re.search(r"[«»‹›⟦⟧{}<>|_\ufffdٿڐڙ]|\s{2}|;;|,,|\( =", text), (name, text)
        assert not re.search(r"श्र्च|श्ट|ण्म|त्त्त्र|ष्द्र|व्ह|(?<![\u0900-\u097f])ल्क|णृ|[\u0400-\u04ff]", origin), (name, origin)
        assert not re.search(r"\bS\.(?=[\u0900-\u097f])|\bS (?=[\u0900-\u097f])|(?<![;,])\s\+|\+\s", origin), (name, origin)
        assert re.sub("[^()]", "", origin).replace("()", "").replace("()", "") == "", (name, origin)
        assert not any(part.rstrip(".") in bare for part in note.split("; ")), (name, note)


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    assert all(tag in GENDER_TAGS | GRAMMATICAL_TAGS or re.fullmatch(r"loan:[A-Z][a-z]+", tag) for tag in used), used
    assert {tag for tag in used if tag.startswith("loan:")} == {f"loan:{name}" for name in (
        "Sanskrit Prakrit Persian Arabic Turkish English Portuguese French Greek Malay Chinese Punjabi Lahnda Gujarati Sindhi Pashto Telugu").split()}


def test_phrases_have_the_form_that_their_word_class_asks_for():
    """A verb phrase ends in an infinitive; where it did not, DSAL or the book had an error."""
    phrases = {place(line["Entry_Key"]): line["Form"] for line in ROWS if ":compound:" in line["Entry_Key"] and "verb" in line["Tags"].split()}
    assert len(phrases) > 5000
    assert {name: form for name, form in phrases.items() if not re.search(r"n[āaie]ṅ?$", form)} == {
        "222/1:compound:4": "pānī bhar-ānā muṅh-meṅ", "355/1:compound:1": "ṭāṅḍā"}


def test_the_build_reads_every_form():
    for stem, lines in FILES.items():
        errors = io.StringIO()
        parsed, _ = parse_file(str(ROOT / f"data/other/forms/{stem}.csv"), errors, file_num=stem)
        assert len(parsed) == len(lines) and not errors.getvalue()
        for node in parsed:
            line = BY_KEY[node.entry_key]
            assert set(node.tags.split()) == set(line["Tags"].split()) and node.native == line["Native"], node.entry_key
            assert "\ufffd" not in node.form and not re.search(r"[ćwʻẕẓḵ]", node.form), (node.entry_key, node.form)
            assert unicodedata.normalize("NFC", node.form) == unicodedata.normalize("NFC", entries.house(line["Form"], PROFILE[node.entry_key]))


def test_texts_belong_to_headwords():
    """The full article where it says more than the row, and its compounds and phrases."""
    assert list(TEXTS[0]) == list(rows.TEXT_FIELDS)
    assert len({(text["Entry_Key"], text["Kind"]) for text in TEXTS}) == len(TEXTS)
    for text in TEXTS:
        line, content = BY_KEY[text["Entry_Key"]], text["Content"]
        assert ":compound:" not in text["Entry_Key"] and not text["Form_ID"] and text["Source"] == line["Source"]
        assert (text["Kind"], text["Position"], text["Format"]) in {("definition", "10", "markdown"), ("usage", "11", "markdown")}
        assert not re.search(r"[«»‹›⟦⟧{}_\ufffdٿڐڙ]|</?\w|  |\( =", content), text["Entry_Key"]
        assert text["Kind"] == "definition" or all(part.startswith("- ") for part in content.split("\n")), text["Entry_Key"]


FIELDS = """
# the meaning: the first senses, without what the article says about them
778/37 | farzīn | Gloss | the queen (at chess)
72/23 | aghan | Gloss | the name of the eighth month of the luni-solar year of the Hindūs (Nov.-Dec.)
1142/12 | naṣārā | Gloss | Nazareth; Nazarenes, Christians
895/1 | gāʼīda | Gloss | (a woman) who has lost her virginity, vel quae cum viro concumbit
130/31 | bibiyā | Gloss | lady; the queen (at cards)
879/33 | kham | Gloss | upper arm
132/12 | battī | Gloss | wick, candle, light, lamp; match; slip of bamboo; bundle of bamboos
220/10 | pāṅć | Gloss | five; equal to, or as good as, five; sharp, astute
624/6 | sār | Gloss | head; top, summit
374/51 | jāʼe-phal | Gloss | nutmeg, Myristica moschata
182/49 | bhaṭṭā | Gloss | advances to ploughmen without interest; cooked rice; the egg-plant, Solanum melongena
182/48 | bhaṭṭā | Gloss | bellows; a yellow clay used as whitewash
934/1:compound:1 | ghaṛī-bhar-meṅ | Gloss | in a moment, in a trice
1246/37:compound:2 | yā yā | Gloss | either … or
96/4 | āṅkh | Gloss | sprout, shoot; sprout or shoot in the joint of sugar-cane
528/33 | daṅshṭrā | Gloss | a large tooth, tusk, fang
580/3 | rājā | Gloss | king, sovereign, monarch, prince, lord, master, governor
1/2 | ab | Gloss | now, presently, just now, now-a-days, a little while ago, recently
721/22:compound:2 | shubha-ě-qatl | Gloss | homicide
888/56 | kairī | Gloss | a small unripe mango
72/12 | ughāṛnā | Gloss | to uncover, unveil, unclose, open, lay bare, expose
73/13 | al | Gloss | the
84/1 | anna | Gloss | food, nourishment, victuals, bread; grain, corn; boiled rice
120/49 | bārawāṅ | Gloss | twelfth
134/49 | bajoṛnā | Gloss | to beat severely; to give (one) a good hiding or dressing
133/45 | baṭiyā | Gloss | path, footpath, pathway, narrow passage
131/41 | batakkaṛ | Gloss | garrulous, loquacious; great talker
667/37 | sa-garbh | Gloss | pregnant; a brother by the same father and mother, a brother of whole blood
888/25 | kaiṭabh | Gloss | name of an Asur or demon (slain by Vishnu)
1154/4 | namrūd | Gloss | Nimrod
1249/1 | yathā | Gloss | in which manner, as, like as, like, according to; thus, so
1249/1:compound:3 | yathā tathā | Gloss | as … so, or just so
152/1:compound:11 | baṛā samundar | Gloss | the ocean
431/4:compound:4 | ćaraṇāmr̤it | Gloss | the water in which the feet of an idol, a priest, a guru, a husband, or a guest have been washed
431/4:compound:17 | ćaraṇodak | Gloss | the water in which the feet of an idol, a priest, a guru, a husband, or a guest have been washed
1080/29:compound:13 | maṅgal-kalas | Gloss | a kind of vessel in which a light is placed, held on the head by women at a wedding as a good omen
18/50 | ātī-pātī | Gloss | a game played by children, not unlike the Eng. game of 'Hot beans and butter'
389/4 | jumʻa-rāt | Gloss | Thursday
205/46:compound:9 | baituʼl-muqaddas | Gloss | the temple or city of Jerusalem
# notes: the literal meaning, a word of the same meaning, a form
431/4:compound:4 | ćaraṇāmr̤it | Notes | lit. 'foot-nectar'
389/4 | jumʻa-rāt | Notes | lit. 'Friday-eve'
84/1 | anna | Notes | lit. 'eaten' from rt. ad
18/50 | ātī-pātī | Notes | lit. 'come, find'
847/2 | ka-mā | Notes | lit. 'the like of what'
559/2:compound:1 | dev-bād | Notes | lit. 'a devil's wind'
388/35 | jamadagni | Notes | lit. 'blazing fire'
182/49 | bhaṭṭā | Notes | = bhātā
20/32:compound:2:alternate:2 | aṭhārah-goṭī | Notes | = aṭhārah-kankarā
109/3 | āwa | Notes | = āwā
213/20 | pāpā | Notes | = bābā
304/29 | tār | Notes | = tāṛ
416/14 | ćāpātī | Notes | = ćapātī
1173/21 | wār | Notes | = bār
424/4 | ćitrā | Notes | f. -ī; = ćitra
568/39 | ḍolćā | Notes | = ḍol-ća
1/2:compound:9 | ab-kā | Notes | f. -kī
1/2:compound:12:alternate:2 | ab-loṅ | Notes | = ab-lag
# native spellings
983/18 | māl-kaṅgunī | Native | مال کنگنی; मालकंगुनी
1084/16 | manī-thanī | Native | منی تھنی; मनी थनी
45/2 | az | Native | از
96/4 | āṅkh | Native | آنکھ; आंख
170/17 | banda | Native | بندہ
133/45 | baṭiyā | Native | بٹیا; बटिया
# origins, as the book prints them
976/3 | lenā | Etymology | le˚ = Prk. ले(इ) = लह(इ) = S. लभ(ते), rt. लभ्; +nā = Prk. अणअं = S. अनीयं
826/33 | karkarāhaṭ | Etymology | karkarā(nā)+āhaṭ = āwat = Prk. एअव्वअट्टं = S. (इ)तव्य+क+त्वं
949/18 | labdār | Etymology | S. लब्धि (rt. लभ्)+आलः
916/1:compound:5 | guṇānuvād | Etymology | guṇa+anuvād
916/1:compound:5:variant:2 | guṇāvād | Etymology | guṇa+āvād
513/24:compound:1 | durgādhikārī | Etymology | durga+adhikārī
142/27:compound:2 | bidyārthī | Etymology | vidyā+arthī
152/48:compound:1 | baṛwāgni | Etymology | vaḍavā+agni
119/2:compound:1 | bādānubād | Etymology | i.e. vāda+anuvāda
547/6:compound:10 | dhanāśā | Etymology | dhana+āśā
288/11:compound:9 | phal-pākāntā | Etymology | i.e. pāka+antā
399/35 | jauhar | Etymology | the P. gauhar arabicized
63/4 | aflāt̤ūn | Etymology | Gr. Πλατων Arabicized
97/14 | angrez | Etymology | corr. of 'English'
888/56 | kairī | Etymology | S. करीर+इका
604/22 | roj | Etymology | Prk. रुज्ज, fr. S. रुद्य˚ (fr. रुद्यते, pass. of rt. रुद्)
532/1 | dvitīyā | Etymology | fem. of dvitīya
# word classes and tags
395/9 | jawāhir | Tags | noun m pl loanword loan:Arabic
114/1 | ek | Tags | adj pron
401/7 | jahāṅ | Tags | adv
222/1:compound:4 | pānī bhar-ānā muṅh-meṅ | Tags | verb intr multiword-expression
519/23:compound:4 | sar-ě-daftar | Tags | noun m compound
279/8:compound:9 | pūrṇ-ćandra | Tags | noun m compound
7/1 | ubhaya | Tags | adj loanword loan:Sanskrit
632/6 | sib | Tags | noun m archaic loanword loan:Sanskrit
1/3 | ab | Tags | noun m loanword loan:Arabic
964/5 | lambar | Tags | noun f loanword
1100/2 | mihrbān | Tags | adj loanword loan:Persian
159/18 | ba-qadr | Tags | adv loanword loan:Persian loan:Arabic
"""


@pytest.mark.parametrize("at, form, column, value", [
    [cell.strip() for cell in line.split(" | ", 3)] for line in FIELDS.strip().splitlines() if not line.startswith("#")])
def test_what_a_column_has(at, form, column, value):
    assert (BY_KEY[key(at)]["Form"], BY_KEY[key(at)][column]) == (form, value)


# ------------------------------------------------------------------ parsing


def article(html):
    return parse.read_article(1, 1, f'<entry> <span class="new_p">{html}</span>')


def test_an_article_is_read_in_its_parts():
    found = article("H <hw><pa>آگ</pa> <d>आग</d> <i>āg</i></hw> [Prk. <d>अग्गी</d>; S. <d>अग्नि</d>], s.f. Fire; flame: — <i>āg-bagūlā</i>, "
                    "or <i>babūlā</i>, <i>honā</i>, v.n. To be in a rage: — <i>pānī ćuʼānā</i> (<i>meṅ</i>), v.t. To drip.")
    assert (found.label, found.word_class, found.text) == ("H", "s.f.", "Fire; flame")
    assert [(head.roman, head.deva, head.arab) for head in found.heads] == [("āg", ["आग"], ["آگ"])]
    assert found.own.brackets == ["[Prk. {d:अग्गी}; S. {d:अग्नि}]"]
    assert [(sub.forms, sub.remarks, sub.word_class, sub.text) for sub in found.subs] == [
        (["āg-bagūlā", "babūlā", "honā"], ["", "or", ""], "v.n.", "To be in a rage"), (["pānī ćuʼānā"], [""], "v.t.", "To drip.")]


def test_a_second_spelling_and_a_compound_without_a_word_class():
    found = article("S <hw><pa>انجلي</pa> <d>अञ्जलि</d> <i>anjali</i>, vulg. <d>अंजली</d> <i>aṅjalī</i></hw>, s.f. The cavity: — <i>ā-jānā</i>, To arrive.")
    assert [(head.roman, head.remark) for head in found.heads] == [("anjali", ""), ("aṅjalī", "vulg")]
    assert [(sub.forms, sub.word_class) for sub in found.subs] == [(["ā-jānā"], "")]


@pytest.mark.parametrize("label, tags", [
    ("s.m.", "noun m"), ("adj. & s.m.", "adj noun m"), ("v.n.", "verb intr"), ("v.n. & t.", "verb tr intr"), ("s.m. pl.", "noun m pl"),
    ("prop. n.", "noun proper-noun"), ("postpn.", "postp"), ("conj. part.", "conjunctive-participle"), ("act. part.", "participle"),
    ("intj.", "interj"), ("s.m.f.", "noun mf"), ("num. adj.", "num adj")])
def test_word_classes(label, tags):
    assert " ".join(describe.class_tags(label)) == tags


def test_remarks_on_use():
    assert describe.remark_tags("vulg.") == ["colloquial"] and describe.remark_tags("dialec.") == ["dialectal"]


# ------------------------------------------------------------------ meanings


@pytest.mark.parametrize("text, short, literal", [
    ("Fire; flame", "fire; flame", ""),
    ("1˚ Fire; 2˚ flame", "fire; flame", ""),
    ("Darkness; darkness, obscurity; gloom", "darkness, obscurity; gloom", ""),
    ("The liver; the liver, lungs, and heart collectively", "the liver; the liver, lungs, and heart collectively", ""),
    ("Son; child (also, a term of endearment used by elders); boy", "son; child; boy", ""),
    ("Little; (met.) mean; — small; young", "little; (met.) mean; small; young", ""),                  # not "lit."
    ("Fire, &c. = {i:āg}, q.v.", "fire", ""),
    ("= {i:āg}, q.v.", "", ""),
    ("corr. of {i:sīr}, q.v.; milk", "milk", ""),
    ("(Persian) A kind of sweetmeat", "(Persian) a kind of sweetmeat", ""),
    # a translation in quotation marks is a literal one, if a meaning follows it
    ("'Lord of the earth,' prince, king, sovereign", "prince, king, sovereign", "'lord of the earth'"),
    ("{i:lit}. 'Extravagances of a court,' lavish expenditure", "lavish expenditure", "'extravagances of a court'"),
    ("'The imparting life' (to an idol), the ceremony of consecrating an idol", "the ceremony of consecrating an idol", "'the imparting life' (to an idol)"),
    ("'Friday-eve,' i.e. Thursday.", "Thursday", "'Friday-eve'"),
    ("'Thousand-faced'; 'thousand-mouthed'; — s.m. 'The thousand-faced one,' an epithet of Vishṇu", "an epithet of Vishṇu",
     "'thousand-faced', 'thousand-mouthed', 'the thousand-faced one'"),
    ("'lord of the animals,' or 'lord of a servant named Paśu', an epithet of Śiva", "an epithet of Śiva",
     "'lord of the animals' or 'lord of a servant named Paśu'"),
    ("{i:lit}. 'To cause to ring or resound by beating' to beat severely", "to beat severely", "'to cause to ring or resound by beating'"),
    ("'The three (original) letters of {i:laʻnatʼ}; (hence) imprecation, abuse", "imprecation, abuse", "'the three (original) letters of laʻnat'"),
    # and a meaning like others, if nothing follows, or if the sentence goes on
    ("'Dog-trot'", "dog-trot", ""),
    ("'Destroying spleen,' or 'enemy to spleen'", "destroying spleen, or enemy to spleen", ""),
    ("'heads' or 'tails' in a game", "'heads' or 'tails' in a game", ""),
    ("Affectionate and kind friend; 'dear Sir.'", "affectionate and kind friend; dear Sir", ""),
])
def test_short_meanings(text, short, literal):
    marked, case = parse.mark(text), describe.Case(["came with the Persian on Friday or on Thursday"])        # words with a capital of their own
    assert (describe.short_meaning(marked, case)[0], describe.literal_meaning(marked, case)) == (short, literal)


def test_article_texts_are_written_in_markdown():
    assert describe.markdown("To burn; {i:āg lagnā} {p:آگ} (S. {d:अग्नि})") == "To burn; *āg lagnā* آگ (S. अग्नि)"


# ------------------------------------------------------------------ references to other words


@pytest.mark.parametrize("text, kind, targets, whole", [
    ("= <i>āg</i>, q.v.", "same", ["āg"], True),
    ("see <i>ūṅṭ</i>, s.v. <i>uṅṭ</i>", "see", ["ūṅṭ"], True),
    ("corr. of <i>sīr</i>, q.v.", "corruption", ["sīr"], True),
    ("fem. of <i>bhaṅgī</i>", "feminine", ["bhaṅgī"], True),
    ("caus. of <i>ćaṛhnā</i>, q.v.", "causative", ["ćaṛhnā"], True),
    ("= <i>khāṅsnā</i>, <i>khāṅsī</i>, qq.v.", "same", ["khāṅsnā", "khāṅsī"], True),
])
def test_articles_that_only_point_to_another_word(text, kind, targets, whole):
    (found,), all_read = refer.read_references(parse.mark(text))
    assert (found.kind, [roman for roman, _, _ in found.targets], all_read) == (kind, targets, whole)


@pytest.mark.parametrize("text", ["Fire; flame", "To go (= <i>jānā</i>)", "dim. of <i>ḍolā</i>; a litter"])
def test_articles_with_a_meaning_of_their_own(text):
    assert refer.read_references(parse.mark(text)) == ([], False)


@pytest.mark.parametrize("text, target, quoted", [
    ("Fire, &c. = <i>āg</i>, q.v.", "āg", "Fire"),
    ("Rice, &c. ( = <i>bhāt</i>, q.v.); food", "bhāt", "Rice"),
    ("A bite ( = <i>kāṭ</i>)", "kāṭ", "A bite"),
])
def test_a_word_of_the_same_meaning(text, target, quoted):
    found = refer.equals(parse.mark(text))
    assert (found.targets[0][0], found.quoted) == (target, quoted) and refer.equals("Fire; flame") is None


@pytest.mark.parametrize("bracket, word_class, form, kind, word, tags", [
    ("(caus. of {i:ćaṛhnā})", "v.t.", "ćaṛhānā", "causative", "ćaṛhnā", ["caus"]),
    ("[{i:lambā}, q.v.+āʼī = Prk. अइआ]", "s.f.", "lambāʼī", "sum", "lambā", []),
    ("[pel˚, rt. of {i:pelnā}, q.v.+ū = Prk. इउओ]", "s.m.", "pelū", "sum", "pelnā", []),
    ("[rel. n. fr. {i:ʻālam}, q.v.]", "adj.", "ʻālamī", "adjective", "ʻālam", []),
    ("(fem. of {i:bhaṅgī}, q.v.)", "s.f.", "bhaṅgan", "feminine", "bhaṅgī", ["f"]),
    ("[{i:khā(nā)}, q.v.+ū]", "s.m.", "khāʼū", "sum", "khā(nā)", []),
])
def test_brackets_that_derive_a_word_from_another_one(bracket, word_class, form, kind, word, tags):
    found = relate.relations(bracket, word_class, form)
    assert (found.kind, found.words[0].roman, found.tags) == (kind, word, tags)


@pytest.mark.parametrize("bracket", ["[˚pan = Prk. प्पणं]", "[S. अग्नि]", "[prob. fr. {i:X}, q.v.]"])
def test_brackets_that_name_no_word_of_the_book(bracket):
    assert relate.relations(bracket, "s.m.", "X") is None


# ------------------------------------------------------------------ origins


@pytest.mark.parametrize("bracket, forms, bases, parts, doubtful, prakrit", [
    ("S. कण्ट+कः", ["kaṇṭakaḥ"], ["kaṇṭa"], 1, False, False),
    ("Prk. अग्गी; S. अग्निः", ["agniḥ"], [], 1, False, True),
    ("S. व्याघ्र+नखः", ["vyāghranakhaḥ"], [], 2, False, False),
    ("S. अग्नि (?)", ["agni"], [], 1, True, False),
    ("prob. S. अग्नि", ["agni"], [], 1, True, False),
])
def test_the_sanskrit_word_that_a_bracket_cites(bracket, forms, bases, parts, doubtful, prakrit):
    found = cited.cited(bracket)
    assert (found.forms, found.bases, found.parts, found.doubtful, found.prakrit) == (forms, bases, parts, doubtful, prakrit)
    assert cited.cited("P. آب") is None


@pytest.mark.parametrize("letters, brackets, languages", [
    ("S", [], ["Sanskrit"]), ("P A", [], ["Persian", "Arabic"]), ("T", [], ["Turkish"]), ("E", [], ["English"]),
    ("H", ["[Port. mesa]"], ["Portuguese"]), ("H", ["[P. آب]"], ["Persian"]), ("H", ["[S. अग्नि]"], []),
    ("H", ["(A. qarn, 'a horn'+P. nāy or nāʼe, q.v.)"], ["Arabic", "Persian"]),
    ("H", ["(corr. of 'English')"], ["English"]), ("A", ["(Gr. Πλατων Arabicized)"], ["Arabic", "Greek"]),
    ("P H", ["[from the Persian; prob. akin to S. रक्त]"], ["Persian"]), ("P H", ["[S. रक्त]"], []),
    # an Indian ending makes the word a formation of the language itself, and "also" names no source
    ("H", ["[P. bāg̠+H. iyā = S. dim. aff. इकः]"], []), ("H", ["(P. also malang)"], []),
])
def test_the_languages_that_a_loan_comes_from(letters, brackets, languages):
    assert [tag.removeprefix("loan:") for tag in origins.loan_tags(letters, brackets) if tag != "loanword"] == languages


@pytest.mark.parametrize("printed, even", [
    ("S.अर्ध", "S. अर्ध"), ("a+ b", "a+b"), ("S. हस्त +क", "S. हस्त+क"), ("( = X", "(= X"), ("P.sāla", "P. sāla"),
])
def test_brackets_are_printed_evenly(printed, even):
    assert origins.evenly(printed) == even


@pytest.mark.parametrize("printed, closed", [
    ("S. लब्धि (rt. लभ्+आलः", "S. लब्धि (rt. लभ्)+आलः"), ("S. त्वं (Vedic त्वनं", "S. त्वं (Vedic त्वनं)"),
    ("S. अव+तारणीयं], rt. तॄ", "S. अव+तारणीयं, rt. तॄ"), ("kah(nā+uʼā = Prk. इउओ", "kah(nā)+uʼā = Prk. इउओ"),
])
def test_parentheses_come_in_pairs(printed, closed):
    assert origins.paired(origins.evenly(printed)) == closed


def test_a_note_names_a_word_in_roman_letters_once():
    assert origins.in_roman("also हट haṭ") == "also haṭ" and origins.in_roman("lit. कान ear") == "lit. कान ear"


@pytest.mark.parametrize("form, printed, head, joint", [
    ("dhanāśā", "na+āśā", "dhan", "dhana+āśā"), ("hastākshar", "˚ta+ak˚", "", "hasta+akshar"), ("guṇāvād", "˚ṇa+āv˚", "guṇ", "guṇa+āvād"),
    ("vidyālay", "yā+āl", "vidyā", "vidyā+ālay"), ("samudrāru", "˚ra+aru or āru", "samudr", "samudra+aru"),
    ("vidyā-ghar", "yā+āl", "vidyā", ""), ("śiro-rog", "˚ras+ar˚", "śir", ""),                   # the note belongs to another compound
])
def test_shortened_joints_are_written_out(form, printed, head, joint):
    assert origins.joint(form, printed, head) == joint


@pytest.mark.parametrize("found, forms, head, etymology, others", [
    (["(ṇa+an˚)", "(˚ṇa+āv˚)"], ["guṇānuvād", "guṇāvād"], "guṇ", ["guṇa+anuvād"], {"guṇāvād": "guṇa+āvād"}),
    (["(pāka+antā)"], ["phal-pākāntā"], "phal", ["pāka+antā"], {}),                                   # not written out: "phala+…" is not printed
    (["(samāṅ = samay)"], ["mahṅg-samāṅ"], "mahṅgā", ["samāṅ = samay"], {}),
])
def test_joints_of_a_compound(found, forms, head, etymology, others):
    said = origins.read(found, forms, head, compound=True)
    assert (said.etymology, said.others) == (etymology, others)


@pytest.mark.parametrize("bracket, etymology, notes, tags", [
    ("(f. -{i:ī})", [], ["f. -ī"], []), ("(met.)", [], [], ["figurative"]), ("(vulg.)", [], [], ["colloquial"]),
    ("({i:lit}. 'eight limbs')", [], ["lit. 'eight limbs'"], []), ("(pl. of {i:ḥarf})", ["pl. of ḥarf"], [], []), ("(used in comp.)", [], [], []),
])
def test_remarks_in_brackets(bracket, etymology, notes, tags):
    said = origins.read([bracket], ["X"])
    assert (said.etymology, said.notes, said.tags) == (etymology, notes, tags)


# ------------------------------------------------------------------ spellings


@pytest.mark.parametrize("one, other, same", [
    ("bāćh", "bāćhā", True), ("nāhīṅ", "nahīṅ", True), ("bājū", "bāzū", True), ("akelā", "ikellā", True), ("kān", "nāk", False),
])
def test_forms_of_one_word(one, other, same):
    assert lookup.kin(entries.house(one, "indic"), entries.house(other, "indic"), False, headword=True) is same


@pytest.mark.parametrize("first, printed, full", [
    ("āg-lagnā", "lag-jānā", "āg-lag-jānā"), ("pāṅw ukhaṛnā", "ukhaṛ jānā", "pāṅw ukhaṛ jānā"), ("ḥisāb-par ćaṛhānā", "darj karnā", "ḥisāb-par darj karnā"),
    ("akshay-vaṭ", "br̤iksh", "akshay-br̤iksh"), ("multānī maṭṭī", "miṭṭī", "multānī miṭṭī"), ("gr̤iha-stha", "girhast", "girhast"),
    ("rū-māl", "rumāl", "rumāl"),
])
def test_shortened_second_forms_are_written_out(first, printed, full):
    """ "āg-lagnā or lag-jānā" are āg-lagnā and āg-lag-jānā."""
    assert lookup.complete(first, printed) == full


def test_scripts_are_compared_by_their_sounds():
    for native, roman in (("आँख", "āṅkh"), ("अग्नि", "agni"), ("पांच", "pāṅć"), ("कृष्ण", "kr̤ishṇ")):
        assert scripts.deva_key(native) == scripts.roman_key(roman), native


@pytest.mark.parametrize("form, native, letters, profile", [
    ("shāl", ["शाल"], "", "perso"), ("shāl", [], "P", "perso"), ("kāṅṭhī", ["कांठी"], "H", "indic"),
])
def test_the_profile_that_reads_a_form(form, native, letters, profile):
    assert spelling.route(form, native, letters) == profile


@pytest.mark.parametrize("form, profile, house", [
    ("ćhoṭā", "indic", "cʰoṭā"), ("wāʼū", "indic", "vāū"), ("dosh", "indic", "doṣ"), ("pāṅć", "indic", "pā̃c"), ("aṅg", "indic", "aŋg"),
    ("kr̤ishṇ", "indic", "kriṣṇ"), ("jñān", "indic", "jñān"), ("rāt-din", "indic", "rāt-din"),
    ("shāh", "perso", "śāh"), ("ʻālam", "perso", "ʿālam"), ("ḵẖāṣṣ", "perso", "xāss"), ("g̠ulām", "perso", "ɣulām"), ("zhālā", "perso", "źālā"),
    ("ṣāḥib", "perso", "sāhib"),
])
def test_platts_spelling_in_that_of_jambu(form, profile, house):
    assert unicodedata.normalize("NFC", entries.house(form, profile)) == unicodedata.normalize("NFC", house)


# ------------------------------------------------------------------ finding a word in CDIAL


@pytest.mark.parametrize("one, other, same", [
    ("repentance", "to repent", True), ("butter-milk", "milk", True), ("river", "a river-bank", True), ("water", "fire", False),
    ("a kind of tree", "a kind of fish", False), ("to burn", "burnt", False), ("chick-pea", "gram", False),
])
def test_meanings_are_compared_by_their_words(one, other, same):
    assert bool(match.shares(one, other)) is same


@pytest.mark.parametrize("source, form, learned", [
    ("kṣetra", "khetr", True), ("putra", "putr", True), ("doṣa", "doṣ", True), ("ājñā", "āgyā", True),
    ("putra", "pūt", False), ("śālā", "śālā", False), ("rakta", "rakt", False),
])
def test_sounds_that_only_a_learned_word_keeps(source, form, learned):
    """A stop beside r, ṣ, or jñ; the other words are judged by their distance from the regular outcome."""
    assert link.kept(source, form) is learned


# ------------------------------------------------------------------ relations and links


def table(text, cells):
    """Lines of a table whose cells stand two or more blanks apart; the lines with # name its parts."""
    lines = [re.split(r"\s{2,}", line.strip()) for line in text.strip().splitlines() if not line.startswith("#")]
    return [line + [""] * (cells - len(line)) for line in lines]


def relation(name):
    """What a row hangs on: a main form, words of the book, or older words ("?" after a doubtful one)."""
    line = BY_KEY[name]
    if line["Variant_Of_Key"]:
        return "variant " + place(line["Variant_Of_Key"])
    if parents(line):
        return "from " + " ".join(map(place, parents(line)))
    doubt = {found["Etymon_ID"] for found in sidecar_links().get(identifiers()[name], []) if found["Status"] != "accepted"}
    return ", ".join(f"{kind} {parent}" + " ?" * (parent in doubt) for parent, kind in own_links(name)) or "-"


# the last column has the languages that a loan comes from, "?" for a loan whose source the table of tags does not name
WORDS = """
# forms of one word, and words of the same meaning
182/48            bhaṭṭā       variant 178/1
182/49            bhaṭṭā       reflex 9468
573/45            ḍhok         from 573/50
118/35            bāćh         reflex 12080
840/8             kukrī        reflex 3208
261/28            paṛhan       from 261/30
879/33            kham         variant 493/26   Persian
995/1             mutafarriqa  variant 994/28   Arabic
1225/24           hariś        variant 1225/16
1183/44           vi-diśā      variant 1183/42  Sanskrit
1168/38           nīla         from 1168/6      Persian
716/15            śāṭak        variant 716/14   Sanskrit
1162/4            nahār        reflex 13794
80/23             amb          variant 79/24
348/19            thambnā      variant 348/21
200/37            bhekh        variant 200/25
208/18            bīrām        variant 211/14   Persian
155/3             bisāʼind     variant 154/48
939/51            ghūṅsā       variant 939/1
388/24:variant:2  jambū        variant 388/24   Sanskrit
388/25            jambū        reflex 5132
183/29            bhaṭiyāran   variant 183/18
222/40            pāʼeća       from 222/33      Persian
901/13            gar          variant 70/21    Persian
1167/19           nīk          variant 1167/23
1163/34           nahīṅ        variant 1120/6
937/60            ghanerā      variant 937/59
632/6             sib          variant 735/9    Sanskrit
1161/12           naunī        from 1161/3
307/26            tāṅḍā        variant 355/1
812/47            katuʼā       variant 332/11
1236/16           hanān        variant 1162/17
681/33            sanjhā       variant 628/48
212/3             baingan      variant 210/30
953/6             laṭṭhī       variant 944/17
118/28            bājū         variant 122/8    Persian
361/35            ṭhālī        variant 361/34
108/11            ūṅṭ          reflex 2387
88/15             uṅṭ          variant 108/11
231/40            paćhiyāʼo    variant 231/39
401/7             jahāṅ        reflex 10391
409/10            jahwāṅ       variant 401/7
1240/48           hauda        variant 1240/47  Arabic
1030/11           masālā       variant 1041/26  Arabic
937/62            ghaneś       variant 937/61   Sanskrit
846/24            kam          variant 847/2    Arabic
916/12            gumbaẕ       variant 916/11   Persian
620/10            zīj          variant 620/11   Persian
735/3             śanai        variant 735/4    Sanskrit
1224/21           harbom       variant 1224/20
40/44             arist̤ū      variant 40/43    Arabic Greek
527/31            dantelā      variant 527/30
# one spelling, several words
424/3    ćitrā      borrowed 4812   Sanskrit
424/4    ćitrā      borrowed 4803   Sanskrit
822/1    kar        borrowed 2780   Sanskrit
821/63   kar        borrowed 2779   Sanskrit
822/4    kar        borrowed 2639   ?
1220/32  haṭh       borrowed 13942  Sanskrit
1220/33  haṭh       borrowed 13942  Sanskrit
1162/2   nahār      reflex 299
1162/1   nahār      -               Arabic
1168/6   nīl        reflex 7563
1168/8   nīl        -               Arabic
1169/1   nīlī       from 1168/6     Persian
1169/2   nīlī       borrowed 7568   Sanskrit
1169/3   nīlī       from 1168/8     Arabic
623/11   sādh       reflex 12678
623/12   sādh       from 623/21
623/13   sādh       reflex 12691
302/26   pīnnā      borrowed 8159   ?
274/59   pinnā      from 302/26
270/12   pinnā      borrowed 8168   Punjabi
668/30   sal        -               Sanskrit
668/27   sal        reflex 12347
668/28   sal        reflex 12343
668/29   sal        variant 690/35
872/25   khujhrāhā  -
873/44   kharā      reflex 3819
873/45   kharā      variant 875/37
133/45   baṭiyā     from 118/7
133/46   baṭiyā     from 132/27
131/41   batakkaṛ   from 118/1
# words formed from another word: the book says it, or the ending shows it
193/43   bhaṅgan          from 193/49
193/44   bhaṅgan          from 193/50
874/11   kharāʼī          from 873/44
964/3    lambāʼī          from 963/40
301/17   pelū             from 301/15
611/5    retlī            from 610/49
411/41   jahīṅ            from 401/7
799/7    kājan            from 799/1
1220/20  haṭāʼū           from 1215/9
812/26   katrū            from 812/23
657/45   saro-ruh         from 653/29        Sanskrit
757/34   ʻālamī           from 757/31        Persian
15/27    uttarā           from 15/26         Sanskrit
1007/18  maḥbūbīyat       from 1007/14       Persian Arabic
159/15   baqqālnī         from 159/14
399/37   jauharī          from 399/35        Arabic
752/2    t̤arrāra         from 752/1         Persian Arabic
3/5      abtarī           from 3/4           Arabic Persian
556/18   dīdanī           from 556/17        Persian
1105/4   medhī            from 1105/1        Sanskrit
646/10   su-din           from 527/6         Sanskrit
855/8    kan-khajūrā      from 872/20 806/1
155/37   bastī            from 156/21
147/25   baraswāṅ         from 147/3
1084/16  manī-thanī       from 1084/1
9/6      upaj             from 9/14
1246/17  haiṅge           from 1245/43
98/54    anu-maraṇ        from 1025/31       Sanskrit
220/28   pānṛī            from 219/46
384/42   jagah            from 375/6         Persian
232/20   padakkaṛ         from 216/10
302/44   pīwakkaṛ         from 301/39
433/33   ćusakkaṛ         from 451/36
554/4    dhīratā          from 553/40        Sanskrit
159/7    bag̠iyā          from 123/5
330/16   taqrīrī          from 330/13
183/17   bhaṭhiyār-ḵẖānā  from 183/15 486/9
45/36    azmina           from 617/20        Arabic
606/21   rokan            from 606/22
543/9    dharnā           from 543/8
547/16   dhannā           variant 543/9
814/45   kaṭkhanā         from 814/42
966/24   lo               variant 976/3
29/44    aḵẖbār           from 486/23        Arabic
29/24    aḥqar            from 479/14        Arabic
1157/14  nawāḥī           from 1112/34       Arabic
846/12   kulīnatā         from 846/9         Sanskrit
# inherited
176/10   bolnā        reflex 9321
220/10   pāṅć         reflex 7655
206/13   beṭā         reflex 9238-2
68/47    akelā        reflex 2506-2
284/41   phaṭnā       reflex 13825
165/34   bilagnā      reflex 11880
109/43   uhār         reflex 418
504/27   dāwnā        reflex 6285
1116/1   nāk          reflex 6909
957/11   lassī        borrowed 10998              Punjabi
96/4     āṅkh         reflex 23
126/49   bāṅćnā       reflex 11208
136/29   baćnā        reflex 11208-2
136/1    baćānā       reflex 11208-2
280/13   poṛhā        reflex 9021-2
384/20   jagmag       reflex 5076
888/37   ker          reflex 3078-2
890/47   keoṛā        reflex 3462-2
416/42   ćāćā         reflex 4734
374/51   jāʼe-phal    reflex 5189
198/13   bhoṅkas      reflex 9313
32/41    ādarnā       reflex 1161-2
161/45   bigāṛ        reflex 11673-3
209/46   bīswāṅ       reflex 11618-2
277/35   poṭā         reflex 8399-6
344/29   tomṛā        reflex 5868-2
426/1    ćaṭaknā      reflex 4570-2
713/20   seṅbal       reflex 12351-3
701/35   soṅṭh        reflex 12515-2
940/37   ghīć         reflex 4472
1162/44  nihuṛnā      reflex 7227-2, reflex 7214
1102/29  maher        reflex 9767-3
873/18   khadkhadānā  reflex 3803
453/15   ćūlhā        reflex 4879
134/40   bujnā        reflex 9267-3
169/30   bandar       reflex 11515
165/38   balam        reflex 11428
437/35   ćakhnā       reflex 4557
97/7     angarkhā     reflex 120
856/40   kanhār       reflex 2836
199/13   bheṭ         reflex 9490-4
233/16   par          reflex 2333
112/22   īṭhī         reflex 2461
342/55   toṛā         reflex 6077
68/46    ikkīs        reflex 2476
169/4    banjārā      reflex 11234
966/5    laṅgoṭ       reflex 10903
829/21   karwaṭ       reflex 2635
569/53   ḍhāk         reflex 6702
132/12   battī        reflex 11359
72/23    aghan        reflex 88
397/32   jokhim       reflex 10527
517/37   daswīṅ       reflex 6234
428/32   ćirāʼetā     reflex 3174-2
428/8    ćirātā       variant 428/32
277/28   potiyā       reflex 8400-2
354/29   ṭālnā        reflex 5450-2
374/1    jāṅgalī      reflex 5177
1060/14  makhnā       reflex 9748
983/18   māl-kaṅgunī  reflex 10096
465/49   ćhopnā       reflex 5058-2
441/34   ćimaṭnā      reflex 4822
361/30   ṭhākurāʼin   reflex 5488
1237/2   huṇḍā        reflex 14087-3
582/37   rākhī        reflex 10557
582/28   rākhā        variant 582/37
560/7    dewālaʼī     reflex 6542
462/6    ćhaṛnā       reflex 4965
875/43   khaṛāṅʼo     reflex 3127
471/36   ćailā        reflex 4725
# inherited, though the book marks it as Sanskrit
114/1   ek    reflex 2462-2
276/9   pūʼā  reflex 491-2
296/5   peṭ   reflex 8376
626/31  sāl   reflex 12412
# learned words: the sounds are those of Sanskrit, or Turner or McGregor calls the word a loan
6/11     abhrak       borrowed 550                        Sanskrit
528/33   daṅshṭrā     borrowed 6250                       Sanskrit
468/23   ćhīr         borrowed 3696                       Sanskrit
57/62    aśan         borrowed 963                        Sanskrit
1127/30  nadī         borrowed 6943                       Sanskrit
875/21   kharī        borrowed 3818                       Sanskrit
9/26     āpad         borrowed 1196                       Sanskrit
337/7    tamas        borrowed 5689                       Sanskrit
352/22   tīkshṇa      borrowed 5839                       Sanskrit
838/21   kshetrik     borrowed 3736                       Sanskrit
424/28   ćitwāriṅśat  borrowed 4656                       Sanskrit
160/22   bikrī        borrowed 11638                      Sanskrit
580/18   rājnā        borrowed 10583                      Sanskrit
248/42   parasnā      borrowed 13811                      Sanskrit
580/3    rājā         borrowed 10679                      Sanskrit
179/15   bhāg         borrowed 9430                       Sanskrit
626/23   sāg          borrowed 12370                      Sanskrit
808/56   kāyā         borrowed 3049                       Sanskrit
894/25   gāhak        borrowed 4382                       Sanskrit
531/57   dūtiyā       borrowed 6680                       Sanskrit
798/12   kāphal       borrowed 2649                       Sanskrit
888/56   kairī        borrowed f_onr3m67gqsqgk ?, reflex 2805
668/41   salāḵẖ       borrowed 12349                      Sanskrit
188/48   bhasma       borrowed 9425                       Sanskrit
1253/22  yuva-rāj     borrowed 10509                      Sanskrit
522/25   dugan        borrowed 6677                       Sanskrit
535/25   dūnā         reflex 6390
# marked as Sanskrit beside an inherited word
80/19    amāvāsī   borrowed 565    Sanskrit
80/21    amāvasyā  borrowed 565    Sanskrit
402/47   jhaṭiti   borrowed 5327   Sanskrit
553/38   dhīdā     borrowed 6481   Sanskrit
555/31   dīpālī    borrowed 6358   Sanskrit
643/16   sajjanā   borrowed 13090  Sanskrit
688/17   sange     borrowed 13082  Sanskrit
814/10   kaṭ-phal  borrowed 2649   Sanskrit
913/41   gulunća   borrowed 4188   Sanskrit
1161/47  nahi      borrowed 7035   Sanskrit
1175/19  vāsī      borrowed 11605  Sanskrit
1185/14  waḍā      borrowed 11213  Sanskrit
1202/34  vi-nati   borrowed 11763  Sanskrit
1247/34  yāćanā    -               Sanskrit
521/23   dukhin    -               Sanskrit
# loans from other languages of India
172/15  bannā    reflex 11260
167/40  bannā    variant 172/15
316/46  turupnā  borrowed 6068             Punjabi
600/49  raṇḍī    borrowed 10593            Punjabi
896/21  gaṭṭā    borrowed 3965             Punjabi
46/33   usās     borrowed 1868             Lahnda
176/14  bonā     borrowed 11282            Gujarati
964/5   lambar   borrowed f_2r3pngiefhuo2  ?
# Persian, Arabic, Turkish and European words
786/22   qāʻida      -                         Persian Arabic
147/48   bar-t̤arfī  -                         Persian Arabic
499/15   dātā        -                         Sanskrit
1015/24  muddaʻī     -                         Persian Arabic
710/24   saiyid      -                         Arabic
1091/8   mūsh        -                         Persian
1088/26  mūẕī        -                         Persian Arabic
163/26   balādur     borrowed f_k3wfbajxueuna  Persian
198/41   bihī        borrowed f_u6zi5wn7fppli  Persian
718/22   shāl        borrowed f_gvlduyb7ckchg  Persian
300/26   paig̠ām     borrowed f_csecdhvg5sztu  Persian
295/16   payām       variant 300/26            Persian
219/12   pālān       borrowed 7966             Persian
859/6    kotwāl      borrowed 3501             Persian
143/13   barābar     borrowed f_odkzxsetllmtk  Persian
917/37   gand        borrowed f_2qjd5qbqvxfn4  Persian
309/1    tap         borrowed f_i3nq64geczlzs  Persian
401/8    jahān       -                         Persian
606/4    raushan     -                         Persian
45/2     az          -                         Persian
300/18   peshaur     -                         Persian
1160/5   naushādar   variant 1160/1            Persian
399/35   jauhar      from 928/1                Arabic Persian
395/9    jawāhir     from 399/35               Arabic
66/15    ik-sar      -                         Persian
790/30   qarnā       from 790/29 1120/8        Arabic Persian
620/11   zīć         from 619/13               Persian
626/27   sāgū        -                         Malay
974/29   līćī        -                         Chinese
980/14   mārtol      -                         Portuguese
97/14    angrez      -                         Portuguese
125/1    bāltī       -                         Portuguese
947/18   lām         -                         French
800/11   kārtūs      -                         French
776/34   fuṭ         -                         English
946/15   lāl         -                         Persian
337/44   tamīz       -                         Persian Arabic
63/4     aflāt̤ūn    -                         Arabic Greek
1235/56  hamel       -                         Arabic
135/36   baććā       -                         Persian
946/19   lālā        -                         Persian
777/26   farāsīs     -                         ?
485/25   ḵẖāmushī    variant 485/28            Persian
485/28   ḵẖāmoshī    from 485/27               Persian
778/37   farzīn      variant 778/36            Persian
778/36   farzī       -                         Persian
620/16   zīrā-ki     from 45/2                 Persian
430/2    ćarḵẖā      from 430/1                Persian
637/19   sitār       from 704/41 304/26        Persian
1103/1   mahīnā      from 987/8                Persian
17/47    uttū        -                         Persian
153/57   bazzāza     variant 153/56            Arabic Persian
# marked as Persian beside an inherited word
42/29    arra     borrowed f_jgh5v2mttujbm  Persian
109/3    āwa      -                         Persian
213/20   pāpā     -                         Persian
226/33   patīla   -                         Persian
304/29   tār      -                         Persian
394/34   jawānā   -                         Persian
416/14   ćāpātī   -                         Persian
530/2    du       -                         Persian
795/24   qinnauj  -                         Persian
1111/4   nāb      -                         Persian
1163/40  ne       -                         Persian
267/25   palān    variant 219/12            Persian
668/47   salāk    variant 668/41            Persian
1173/21  wār      variant 120/5             Persian
# without an origin
34/19    adhipa      -               Sanskrit
1205/18  vi-hāyas    -               Sanskrit
388/35   jamadagni   -               Sanskrit
333/19   tilā        -               Arabic
1036/30  masosnā     -
658/44   sariyā      variant 625/14
1244/37  hīḍnā       -
873/9    khadbadānā  -
1/1      a           -
# compounds and second forms that Turner has in an entry of their own
447/2:compound:15              ćau-pās         reflex 4647
592/49:variant:2               rusnā           reflex 10794
914/16:variant:2               gallī           borrowed f_dii2mrelchbzq     Sindhi
90/18:compound:10              indra-dhanush   borrowed 1577                Sanskrit
921/1:compound:35:alternate:2  gau-śāl         borrowed 4334                Sanskrit
515/41:compound:16             dus-sah         borrowed 6388                Sanskrit
515/41:compound:16:variant:2   duh̥-sah        variant 515/41:compound:16   Sanskrit
453/5                          ćaugnā          variant 447/2:compound:55
# compounds and phrases
20/32:compound:2              aṭhārah-kankarā   from 20/32
20/32:compound:2:alternate:2  aṭhārah-goṭī      from 20/32
516/11:compound:15            dast-bardārī      from 516/11
279/8:compound:9              pūrṇ-ćandra       from 279/8
519/23:compound:4             sar-ě-daftar      from 649/1 519/23
727/28:compound:1:variant:2   shash-pahlū       variant 727/28:compound:1
818/1:compound:5:variant:2    kaććā dhāgā       variant 818/1:compound:5
877/4                         khas-khas         variant 489/49:compound:2
489/49:compound:2             ḵẖas-ḵẖas         from 489/49
570/35:compound:1             ḍhab bannā        from 570/35
559/3:compound:6              daiv-saṅyog       from 559/3
616/1:compound:2              zar-ě-amānat      from 616/1
110/15:compound:39            ahl-ě-ʻurf        from 110/15
152/1:compound:11             baṛā samundar     from 152/1
227/27:compound:2             paṭrā kar-denā    from 227/27
1249/1:compound:3             yathā tathā       from 1249/1
205/46:compound:9             baituʼl-muqaddas  from 205/46
"""


@pytest.mark.parametrize("at, form, hangs_on, languages", table(WORDS, 4))
def test_what_a_word_hangs_on(at, form, hangs_on, languages):
    line = BY_KEY[key(at)]
    assert (line["Form"], relation(key(at))) == (form, hangs_on)
    assert ("loanword" in line["Tags"].split(), loans(line)) == (bool(languages), languages.replace("?", "").split())


def test_every_relation_leads_to_a_word_of_the_book():
    """Without a circle, from a second form straight to the main one, and no word hangs on a word of the book and an older one."""
    above, heights = {}, {}
    for name, line in BY_KEY.items():
        above[name] = [line["Variant_Of_Key"]] if line["Variant_Of_Key"] else parents(line)
        assert all(part in BY_KEY for part in above[name]) and len(above[name]) == len(set(above[name])), name
        assert not (line["Variant_Of_Key"] and (parents(line) or BY_KEY[line["Variant_Of_Key"]]["Variant_Of_Key"])), name
        assert not (above[name] and own_links(name)), name

    def height(name, below=()):
        assert name not in below, name
        if name not in heights:
            heights[name] = 1 + max((height(part, (*below, name)) for part in above[name]), default=0)
        return heights[name]

    assert max(map(height, above)) < 12


def test_loans_are_marked_and_inherited_words_are_not():
    kairi, lat = key("888/56"), key("952/2")
    for name, line in BY_KEY.items():
        kinds, marked = {kind for _, kind in own_links(name)}, "loanword" in line["Tags"].split()
        # a word may also hang on what it is formed from, which was added later
        assert name in (kairi, lat) or kinds - {"derived", "component", "variant"} in (set(), {"reflex"}, {"borrowed"}), name
        assert name == kairi or marked or "borrowed" not in kinds, name
        assert name == lat or not (marked and "reflex" in kinds), name
        assert marked or not loans(line), name
    assert own_links(kairi) == [("f_onr3m67gqsqgk", "borrowed"), ("2805", "reflex")]      # from a Munda word, or inherited
    assert own_links(lat) == [("10915b", "borrowed"), ("10917", "reflex")]                # 'fool' is Sanskrit, 'fault' inherited


def test_words_that_the_book_marks_as_foreign_are_loans():
    """The letter before a headword names the language it belongs to.  CDIAL goes first for the words of this list."""
    unmarked, marked = [], Counter()
    for line in audit():
        letters = set(line.get("letters", "").split())
        if letters and not letters & {"H", "?"}:
            for name in line["rows"]:
                if re.search(r":e\d+(?::[bc])?$", name):
                    marked[line["letters"]] += 1
                    if "loanword" not in BY_KEY[name]["Tags"].split():
                        unmarked.append(place(name))
    assert unmarked == ["114/1", "276/9", "296/5", "582/28"]                                        # ek, pūʼā, peṭ, rākhā
    assert marked["S"] > 11000 and marked["P"] > 7000 and marked["A"] > 6000 and marked["T"] > 70


def test_links_that_somebody_adds_later_stay(tmp_path):
    """The importer writes its sidecar anew and keeps the lines for words that it links to nothing."""
    stem = STEMS[0]
    (tmp_path / "data").mkdir()
    (tmp_path / "data/form-identities.csv").write_text(
        "Form_ID,Source_Key,Status\nf_first,platts1884:p0001:e001,active\nf_second,platts1884:p0001:e002,active\n", encoding="utf-8")
    sidecar = tmp_path / "sidecar.csv"
    line = dict(zip(SIDECARS[stem][0], ["f_first", "10", "reflex", "1", "accepted", "somebody", "", ""]))
    with sidecar.open("w", encoding="utf-8", newline="") as handle:
        out = csv.DictWriter(handle, line)
        out.writeheader()
        out.writerows([line, {**line, "Form_ID": "f_second"}])
    made = [SimpleNamespace(key=f"platts1884:p0001:e00{i}", values={"Parameter_ID": parent, "Borrowed_From_Key": "", "Variant_Of_Key": ""})
            for i, parent in ((1, ""), (2, "20"))]
    assert [found["Form_ID"] for found in outputs.with_later_links([], sidecar, made, stem, tmp_path)] == ["f_first"]


# ------------------------------------------------------------------ the text and its repairs


# what DSAL types, and what the page has
REPAIRS = """
888/25   (slam by Vishnu)                        (slain by Vishnu)
2/1      louging                                 longing
1060/21  fllthy                                  filthy
492/6    un feigned                              unfeigned
472/22   de parture                              departure
487/24   God. ship                               Godship
737/27   stinginess niggardliness                stinginess, niggardliness
1167/1   dart <pb                                dart, <pb
504/2    dāṅʼo tākna                             dāṅʼo tāknā
218/19   pākhand maćānā                          pākhanḍ maćānā
107/28   uluʼl-azmī                              uluʼl-ʻazmī
198/8    <d>स्स्पृक्</d>                             <d>स्पृक्</d>
491/17   Althœa                                  Althæa
983/27   Echitis caryophyllata                   Echites caryophyllata
32/50    </span> <pa>گدڙ</pa> or                  </span> (<pa>گدڙ</pa> or
"""


@lru_cache(maxsize=1)
def corrected():
    """page/number of the article → (DSAL's text, the text with its corrections)."""
    found = defaultdict(lambda: ("", ""))
    for page, number, _part, raw, html, _fixes in extract.corrected(PKG / "corrections.csv", PKG / "word_corrections.csv"):
        found[f"{page}/{number}"] = (unicodedata.normalize("NFC", raw), " ".join(filter(None, (found[f"{page}/{number}"][1], html))))
    return found


@pytest.mark.parametrize("at, wrong, right", table(REPAIRS, 3))
def test_errors_of_the_digital_text_are_corrected(at, wrong, right):
    raw, text = (unicodedata.normalize("NFC", part) for part in corrected()[at])
    assert wrong in raw and right not in raw and right in text and wrong not in text


def test_a_correction_must_find_its_text(tmp_path):
    """Each row names an article and says how often its text stands there, so none can go stale without a message."""
    source, repairs, words = (tmp_path / name for name in ("articles.jsonl.xz", "corrections.csv", "words.csv"))
    with lzma.open(source, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps([7, 1, "<entry> <i>āg</i> Fire; fire"]) + "\n" + json.dumps([7, 2, "<entry> <i>Fir</i> Fir; tree"]) + "\n")

    def made_with(fixes="", spellings=""):
        repairs.write_text("Page,Entry,Count,Find,Replace,Reason,Evidence\n" + fixes, encoding="utf-8")
        words.write_text("Page,Entry,DSAL,Corrected,Count\n" + spellings, encoding="utf-8")
        return [html for *_, html, _fixes in extract.corrected(repairs, words, source)]

    assert made_with("7,1,1,; fire,,,\n", "7,2,Fir,Fire,1\n") == ["<entry> <i>āg</i> Fire", "<entry> <i>Fir</i> Fire; tree"]
    assert made_with("7,2,1,; tree,; <entry> <i>taru</i> tree,,\n")[1:] == ["<entry> <i>Fir</i> Fir;", "<entry> <i>taru</i> tree"]      # two articles in one
    for fixes, spellings in (("7,1,1,water,,,\n", ""), ("7,1,2,Fire,,,\n", ""), ("7,3,1,Fire,,,\n", ""), ("", "7,1,Fir,Fire,1\n")):
        with pytest.raises(ValueError):
            made_with(fixes, spellings)


# ------------------------------------------------------------------ decisions by hand


WHO = {
    "453/15": "CDIAL[4879]",                                                # Turner prints the word
    "3/56": "platts1884[p. 3, entry 56];claude-opus-5-6",                   # the book names a word that Turner has; regular.py calls it a loan
    "7/39": "CDIAL[1135];claude-opus-5-6", "7/6": "mcgregor[p. 131, s.v. ubhiyānā];claude-opus-5-6",              # read by hand
    "1171/2": "monier-williams1899[p. 524, s.v. nakulaka];claude-opus-5-6",
    "401/7": "claude-opus-5-6",                                             # an origin that no book gives
    "3/17": "claude-opus-5-6",                                              # formed from another word by its form and meaning alone
    "542/2": "", "159/15": ""}                                              # a Sanskrit word; the wife of a baqqāl


def hand(name):
    """The rows of a table of decisions, each with the Entry_Key that it is about."""
    return [(line.get("Entry_Key") or f"platts1884:{line['Entry']}", line) for line in read(PKG / f"{name}.csv")]


def test_tables_of_decisions_are_in_order_and_complete():
    def order(line):
        return [int(number) for number in re.findall(r"\d+", line.get("Entry_Key", "").removeprefix("platts1884:") or line["Entry"])]

    for name, one, kinds in (
            ("links_by_hand", ("Entry_Key",), None), ("same_word_by_hand", ("Entry",), ("Same", {"yes", "no"})),
            ("sources_by_hand", ("Entry",), ("Relation", {"derived", "variant", "none"})), ("sources_by_form", ("Entry",), None),
            ("meanings_by_hand", ("Entry",), None), ("homonyms_by_hand", ("Entry", "Word"), None), ("link_notes", ("Entry_Key", "Etymon_ID"), None)):
        lines = [line for _, line in hand(name)]
        assert lines == sorted(lines, key=order), name
        assert len({tuple(line[field] for field in one) for line in lines}) == len(lines), name
        assert kinds is None or {line[kinds[0]] for line in lines} == kinds[1], name
    assert not {line["Entry"] for _, line in hand("sources_by_form")} & {line["Entry"] for _, line in hand("sources_by_hand")}
    for _, line in hand("links_by_hand"):
        assert line["Reason"] and bool(line["Etymon_ID"]) == bool(line["Kind"]), line
        assert set(line["Kind"].split()) <= {"reflex", "borrowed"} and not (line["Lender"] and line["Kind"] == "reflex"), line


def test_decisions_by_hand_are_carried_out():
    """Each word of the tables has the relation, the origin or the meaning that somebody chose for it."""
    def main(name):
        return BY_KEY[name]["Variant_Of_Key"] or name

    missed, forms = defaultdict(list), defaultdict(set)
    for name, line in BY_KEY.items():
        forms[line["Form"]].add(main(name))
    for table_name, field in (("links_by_hand", "Form"), ("sources_by_form", "Headword"), ("sources_by_hand", "Headword"),
                              ("same_word_by_hand", "Headword"), ("meanings_by_hand", "Headword"), ("homonyms_by_hand", "Headword")):
        for name, line in hand(table_name):
            if name not in BY_KEY:
                missed[f"{table_name}: no row"].append(place(name))              # a compound without a word class
            else:
                assert BY_KEY[name]["Form"] == line[field], (table_name, name)
    for name, line in hand("links_by_hand"):
        kinds, parts = line["Kind"].split(), line["Etymon_ID"].split()
        chosen = list(zip(parts, kinds if len(kinds) > 1 else kinds * len(parts), strict=True))
        # a second form goes with its main word, which has the same origin
        assert own_links(name) == chosen or chosen and [(parent.split("-")[0], kind) for parent, kind in own_links(main(name))][:1] == [
            (chosen[0][0].split("-")[0], chosen[0][1])], name
    for table_name in ("sources_by_form", "sources_by_hand"):
        for name, line in hand(table_name):
            chosen = [f"platts1884:{part}" for part in line["Source"].split("|") if part]
            if line.get("Relation") == "variant":
                if main(name) != main(chosen[0]):
                    missed["second form, with an origin of its own"].append(place(name))
            elif parents(BY_KEY[name]) != chosen:
                assert own_links(name) or sorted(parents(BY_KEY[name])) == sorted(chosen), name                 # an older word goes first
    for name, line in hand("same_word_by_hand"):
        found = BY_KEY[name]
        if line["Same"] == "no":
            assert not found["Variant_Of_Key"] or BY_KEY[found["Variant_Of_Key"]]["Form"] != line["Word"], name
        elif main(name) not in forms[line["Word"]] and not own_links(name):
            missed["same word, without the relation"].append(place(name))
    for name, line in hand("meanings_by_hand"):
        if name in BY_KEY and line["Gloss"]:
            assert BY_KEY[name]["Gloss"] == line["Gloss"], name
        if name in BY_KEY:
            assert set(line["Tags"].split()) <= set(BY_KEY[name]["Tags"].split()), name
    assert missed == {
        # a second form stands apart if Turner has the two words under different headwords
        "second form, with an origin of its own": ["69/14"],
        # words that the book equates with two others, or with one that is formed from them
        "same word, without the relation": ["354/37", "538/38"],
        # compounds without a word class get no row
        "homonyms_by_hand: no row": ["1143/4:compound:16"],
        "meanings_by_hand: no row": [
            "72/26:compound:1", "336/2:compound:5", "381/30:compound:14", "390/5:compound:1", "515/40:compound:3", "555/30:compound:1",
            "629/3:compound:1", "706/43:compound:14", "711/50:compound:1", "850/28:compound:1", "888/25:compound:1", "1176/27:compound:6",
            "1235/9:compound:1"]}


def test_a_link_says_who_made_it():
    """``Link_Source`` names the work that gives an origin and the version of Claude that worked it out.

    It is empty where the book itself does: for a word of Sanskrit, Persian or Arabic, and for words formed from others.
    """
    who = {place(name): line["Link_Source"] for name, line in BY_KEY.items()}
    assert {name: who[name] for name in WHO} == WHO
    by_form = {name for name, _ in hand("sources_by_form")}
    for name, line in BY_KEY.items():
        number, found = line["Parameter_ID"] or line["Borrowed_From_Key"].removeprefix("id:"), line["Link_Source"]
        if parents(line):
            assert found == (link.CLAUDE if name in by_form else ""), name
        elif number and found:
            work, _, version = found.partition(f";{link.CLAUDE}") if link.CLAUDE in found else (found, "", None)
            assert work == f"CDIAL[{number}]" or version == "" and (
                work in (line["Source"], link.CLAUDE) or re.fullmatch(r"(?:mcgregor|monier-williams1899)\[p\. \d+, s\.v\. [^\]]+\]", work)), name
        else:
            assert not found and (not number or line["Borrowed_From_Key"]), name
    for stem in STEMS:
        assert all(line["Source"] for line in SIDECARS[stem])


def test_the_samples_were_reviewed():
    reviewed = read(PKG / "sample-review.csv")
    assert len(reviewed) == 40 and {line["Material_Error"] for line in reviewed} == {"no"}


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The IDs of this source's rows, their nodes in cldf/, and the edges that start there.

    Other words cite the dictionary too, source words of loans for example, so the column Source does not tell which are its own.
    """
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the Git LFS files are not downloaded")
    idents = {name: ident for name, ident in form_ids().items() if name.startswith("platts1884:")}
    if not idents:
        pytest.skip("cldf/ was built before this source was added")
    mine, edges = set(idents.values()), defaultdict(set)
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["ID"] in mine}
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in mine:
                edges[edge["Child_ID"]].add((edge["Kind"], edge["Parent_ID"]))
    return idents, nodes, edges


def test_every_row_survives_the_build(compiled):
    idents, nodes, _ = compiled
    assert set(idents) == set(BY_KEY) and set(idents.values()) == set(nodes) and set(sidecar_links()) <= set(nodes)
    for name, line in BY_KEY.items():
        node = nodes[idents[name]]
        assert all(node[column] == line[column] for column in ("Language_ID", "Native", "Source")), name
        assert node["Gloss"] == public_gloss(line["Gloss"], line["Source"]), name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()) and "marked borrowing" not in node["Tags"], name


def test_every_link_survives_the_build(compiled):
    idents, _, edges = compiled
    linked_here = {line["rows"][0] for line in audit() if line["rows"] and line.get("link", {}).get("parent")}
    for name, line in BY_KEY.items():
        parts, found = parents(line), edges[idents[name]]
        relation = {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else {
            ("derived" if len(parts) == 1 else "component", idents[part]) for part in parts}
        older = as_built(idents[name], {(kind, parent) for parent, kind in own_links(name, later=True)})
        # a link that somebody has added to the sidecar since comes into the tables with the next build
        assert found == relation | older or found == relation and name not in linked_here or relation and found == older, name
