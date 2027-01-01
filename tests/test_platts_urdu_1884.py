"""Platts, A Dictionary of Urdū, Classical Hindī, and English (1884): source package tests."""

import csv
import gzip
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import form_ids
from gloss_policy import public_gloss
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
ROWS = [dict(zip(rows.FIELDS, line)) for stem in STEMS for line in FILES[stem]]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
PROFILE = {line[10]: profile for profile, stem in rows.STEMS.items() for line in FILES[stem]}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEMS[0]}.csv")
SIDECARS = {stem: read(ROOT / f"data/other/forms/etymologies/{stem}.csv") for stem in STEMS}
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
                         found.get("rejected", []), lender=found.get("lender", ""))

    second = {}                                                 # second spellings that CDIAL has under an entry of their own
    for name, line in BY_KEY.items():
        if re.search(r":e\d+(?::[b-z])?:alternate:\d+$", name) and (found := own_links(name)):
            second[entries.house(line["Form"], PROFILE[name]), line["Gloss"]] = link.Link(*found[0], others=found[1:])
    book = entries.Dictionary(articles.load())
    book.build()
    links = {entry: recorded(line.get("link", {})) for entry, line in zip(book.entries, audit(), strict=True)}
    linker = SimpleNamespace(printed=lambda form, meaning: second.get((form, meaning), link.Link()))
    return rows.Rows(book, links, linker).build()


def own_links(name):
    """(parent, kind) of the older words that a row hangs on, best first."""
    line = BY_KEY[name]
    if line["Parameter_ID"]:
        return [(line["Parameter_ID"], "reflex")]
    if line["Borrowed_From_Key"]:
        return [(line["Borrowed_From_Key"].removeprefix("id:"), "borrowed")]
    return [(found["Etymon_ID"], found["Kind"]) for found in sidecar_links().get(identifiers()[name], [])]


def test_the_importer_gives_the_installed_rows_and_texts(made):
    for stem, mine in outputs.by_file(made).items():
        for row, line in zip(mine, FILES[stem], strict=True):
            assert list(row.values.values()) == line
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
        assert {name: own_links(name) for name in linked} == linked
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
    assert len(ROWS) == len(BY_KEY) and {len(line) for stem in STEMS for line in FILES[stem]} == {15}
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
        assert re.search(rf"(?<![\d,]){number:,}(?![\d,])", notes), number


# ------------------------------------------------------------------ columns


def test_meanings_are_clean():
    for line in ROWS:
        gloss, name = line["Gloss"], line["Entry_Key"]
        assert not re.search(r"[«»‹›⟦⟧{}<>|_\ufffd]|\s{2}|^\W*\s|\s[,;:.)]|\(\s|[,;:(]$|,,|,(?=[a-z])|ooneself|\bun (?=even\b)", gloss), (name, gloss)
        assert not re.search(r"(?:\bor void of|\bviz\.|\bq\.v\.?|\S the)$|^(?:&c|q\.v|i\.e|= )", gloss), (name, gloss)
        assert gloss.count("(") == gloss.count(")"), (name, gloss)
        senses = [sense.strip().casefold() for sense in gloss.split(";")]
        assert len(senses) == len(set(senses)) and public_gloss(gloss, line["Source"]) == gloss, (name, gloss)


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
        "Sanskrit Persian Arabic Turkish English Portuguese French Greek Malay Chinese Punjabi Lahnda Gujarati").split()}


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
