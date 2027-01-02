"""Steingass, A Comprehensive Persian-English Dictionary (1892): source package tests."""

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
from pathlib import Path

import pytest

import _package_modules
from compiled import form_ids
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/steingass_persian_1892"
STEM = "20270101-steingass-persian"
INSTALLED = ROOT / f"data/other/forms/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
_PACKAGE, (describe, entries, extract, outputs, parse, profiles, relate, rows, script) = _package_modules.load(
    PKG, "describe", "entries", "extract", "outputs", "parse", "profiles", "relate", "rows", "script")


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


LINES = read(INSTALLED, header=False)
ROWS = [dict(zip(rows.FIELDS, line)) for line in LINES]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
PLACE = re.compile(r"steingass1892:p(\d{4}):e(\d{3})(:.+)?")


@lru_cache(maxsize=1)
def audit():
    with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def key(place):
    """``949/12`` → the Entry_Key of the twelfth article on page 949; ``949/12:word:2`` → of the word in its second part."""
    page, number, rest = re.fullmatch(r"(\d+)/(\d+)(:.+)?", place).groups()
    return f"steingass1892:p{int(page):04d}:e{int(number):03d}{rest or ''}"


def place(name):
    page, number, rest = PLACE.fullmatch(name).groups()
    return f"{int(page)}/{int(number)}{rest or ''}"


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


def table(text, cells):
    """Lines of cells with two spaces or more between them; an empty cell is written "-"."""
    lines = [re.split(r"\s{2,}", line.strip()) for line in text.strip().split("\n")]
    assert all(len(line) == cells for line in lines), [line for line in lines if len(line) != cells]
    return [[cell if cell != "-" else "" for cell in line] for line in lines]


# ------------------------------------------------------------------ the installed files


@pytest.fixture(scope="module")
def made():
    """What the importer makes of the saved articles and the tables; it takes half a minute."""
    return rows.build()


def test_the_importer_gives_the_installed_rows_and_texts(made):
    for row, line in zip(made.rows, LINES, strict=True):
        assert list(row.values.values()) == line
    for text, line in zip(made.texts, TEXTS, strict=True):
        assert text == line


def test_the_audit_file_has_what_became_of_each_article(made):
    found = outputs.rows_of(made)
    for article, line in zip(made.d.articles, audit(), strict=True):
        fixes = made.d.fixes.get((article.page, article.number), [])
        assert json.loads(json.dumps(outputs.record(made, article, found, fixes))) == line
    assert [word["row"] for line in audit() for word in line["words"]] == [
        name.removeprefix("steingass1892:") for name in BY_KEY if not re.search(r":(?:variant|alternate|form):\d+$", name)]


def test_the_reviewed_sample_is_that_of_the_manifest(made):
    """The last random sample: its articles had no error, and their rows are still those that were read."""
    verdicts = {line["Unit_ID"]: line for line in read(PKG / "sample-review.csv")}
    last = MANIFEST["seeded_sample_history"][-1]
    assert outputs.sample(made, verdicts, last["seed"], last["size"]) == read(PKG / "sample.csv")
    assert len(verdicts) == 40 and {line["Material_Error"] for line in verdicts.values()} == {"no"}
    assert outputs.statistics(made) == MANIFEST["counts"]


def test_the_articles_are_those_of_the_saved_pages():
    pages, found = read(PKG / "pages.csv"), Counter(page for page, _, _ in extract.articles())
    assert [int(page["Page"]) for page in pages] == list(range(1, 1540))
    assert found == {int(page["Page"]): int(page["Entries"]) for page in pages if page["Entries"] != "0"}
    assert [page["Page"] for page in pages if page["Entries"] == "0"] == EMPTY_PAGES.split()                # the middle of long articles
    assert found.total() == MANIFEST["source"]["articles"] == len(audit()) == 69888
    assert hashlib.sha256((PKG / "articles.jsonl.xz").read_bytes()).hexdigest() == MANIFEST["source"]["articles_sha256"]


EMPTY_PAGES = "2 41 486 520 665 666"


def test_rows_cite_the_page_and_have_one_key():
    """An article that runs over a page break stands on DSAL's page where it ends, and cites both."""
    assert len(ROWS) == len(BY_KEY) and {len(line) for line in LINES} == {16}
    first = {int(page["Page"]): page["First_Entry_From"] for page in read(PKG / "pages.csv")}
    for line in ROWS:
        page, number, _ = PLACE.fullmatch(line["Entry_Key"]).groups()
        over = first[int(page)] if number == "001" else ""
        assert line["Source"] == (f"steingass1892[pp. {over}–{int(page)}]" if over else f"steingass1892[p. {int(page)}]")
        assert line["Language_ID"] == "Pers" and not any(line[name] for name in ("Parameter_ID", "Phonemic", "Cognateset"))


def test_the_bibliography_has_the_source():
    record = re.findall(r"@book\{steingass1892,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)
    assert len(record) == 1 and "permission via the SARVA project" in record[0] and "Claude Opus 5.6" in record[0]
    assert all(f"{number:,}" in record[0] for number in (len(audit()), len(ROWS), MANIFEST["counts"]["rows_by_kind"]["word"]))


def test_the_notes_give_the_present_numbers():
    def gives(text, number):
        return re.search(rf"(?<!\d)(?<!\d,){number:,}(?!,?\d)", text)

    notes, counts = (PKG / "README.md").read_text(encoding="utf-8"), MANIFEST["counts"]
    tables = re.findall(r"^\| `(\w+\.csv)` \| ([\d,]+) \|", notes, re.M)
    assert len(tables) == 7
    for name, number in tables:
        assert int(number.replace(",", "")) == len(read(PKG / name)), name
    words = counts["words"]
    for number in (*counts["rows_by_kind"].values(), *words.values(), counts["rows"], *counts["row_links"].values(), *counts["entry_texts"].values(),
                   counts["phrases_in_the_article_texts"], counts["marked_as_foreign"]["Arabic"], *counts["repairs"]["headwords"].values(),
                   sum("loanword" in line["Tags"].split() for line in ROWS), sum(len(line["Gloss"]) > 110 for line in ROWS)):
        assert gives(notes, number), number
    section = re.search(r"^## Steingass's Persian dictionary .*?(?=^## )", (ROOT / "README.md").read_text(encoding="utf-8"), re.M | re.S)[0]
    links = counts["row_links"]
    for number in (counts["rows"], counts["articles"], counts["marked_as_foreign"]["Arabic"], counts["phrases_in_the_article_texts"],
                   links["formed from another word"] + links["compound of other words"], links["another form of a word"],
                   sum(counts["repairs"]["headwords"].values()), counts["repairs"]["passages"]):
        assert gives(section, number), number


# ------------------------------------------------------------------ columns


def test_meanings_are_clean():
    for line in ROWS:
        gloss, name = line["Gloss"], line["Entry_Key"]
        assert not re.search(r"[«»‹›⟦⟧{}<>|_/\[\]\ufffd\u0640\u064b-\u0652]|\s{2}|^\W*\s|\s[,;:.)]|\(\s|[,;:(]$|,,", gloss.replace("¹/₂₅₉₂₀", "a")), (name, gloss)
        assert not re.search(r"[\u0600-\u06ff]", gloss) or re.search(r"\bletters?\b|silent|mute|hamzah", gloss), (name, gloss)
        assert not re.search(r"\bq\. ?v\.?|\bm\. ?c\.|^(?:&c|i\.e|= |see |for the preceding)", gloss), (name, gloss)
        meant = gloss.replace("earthern", "earthen").replace("langour", "languor")     # two misprints that the tables spell right
        assert gloss.count("(") == gloss.count(")") and public_gloss(gloss, line["Source"]) == meant, (name, gloss)
    assert [place(line["Entry_Key"]) for line in ROWS if not line["Gloss"]] == [                           # the word they name is not in the book
        "36/28", "337/38", "946/14", "1025/31", "1221/42", "1369/3", "1534/34"]


def test_spellings():
    letters = Counter()
    for line in ROWS:
        name, form = line["Entry_Key"], line["Form"]
        assert form == unicodedata.normalize("NFC", form) and re.fullmatch(r"[^\s-]+(?:[ -][^\s-]+)*-?", form), (name, form)
        letters.update(unicodedata.normalize("NFD", form))
        for native in filter(None, line["Native"].split("; ")):
            assert re.fullmatch(r"[\u0621-\u063a\u0641-\u0652\u0670پچژکگیۀ ]+", native) and not re.search("[كيى]", native), (name, native)
    assert set("".join(letters)) <= set("abcdefghijklmnopqrstuvwxyz -ʻʼˌ" "\u0301\u0304\u0306\u0323\u0324\u0331\u0332\u0320"), sorted(letters)
    assert sum(not line["Native"] for line in ROWS) < 1100


def test_origins_and_notes():
    for line in ROWS:
        for text in (line["Etymology"], line["Notes"]):
            assert not re.search(r"[«»‹›⟦⟧{}<>|_\ufffd]|\s{2}|;;|,,|/\?/|^[;,]|[;,]$|\bq\. ?v\b", text), (line["Entry_Key"], text)


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    languages = {tag for tag in used if tag.startswith("loan:")}
    assert set(used) - languages <= GENDER_TAGS | GRAMMATICAL_TAGS, used
    assert languages <= {f"loan:{name}" for name in (*rows.IN_REMARKS.values(), "German")}
    for line in ROWS:
        tags = line["Tags"].split()
        assert ("loanword" in tags) == any(tag.startswith("loan:") for tag in tags) and len(tags) == len(set(tags)), line["Entry_Key"]
        assert "compound" not in tags or len(parents(line)) >= 2 or len(set(line["Form"].split("-"))) == 1 or ":" in place(line["Entry_Key"]), line["Entry_Key"]


def test_the_build_reads_every_form():
    """Each sign of the book has a sound, and hyphens stay."""
    errors = io.StringIO()
    parsed, _ = parse_file(str(INSTALLED), errors, file_num=STEM)
    assert len(parsed) == len(ROWS) and not errors.getvalue()
    sounds = {}
    for node in parsed:
        line = BY_KEY[node.entry_key]
        assert "\ufffd" not in node.form and not re.search("[\u0304\u0331\u0332\u0324w]", unicodedata.normalize("NFD", node.form).replace("a\u0304", "a").replace(
            "i\u0304", "i").replace("u\u0304", "u").replace("e\u0304", "e").replace("o\u0304", "o")), (node.entry_key, node.form)
        assert node.native == line["Native"] and node.form.count("-") == line["Form"].count("-"), node.entry_key
        sounds[place(node.entry_key)] = node.form
    for name, form in table(SOUNDS, 2):
        assert sounds[name] == form, name


SOUNDS = """
945/5                   fīl
773/1                   śēr
1/2                     ā
"""


def test_the_sound_profile_is_the_one_that_the_importer_writes(tmp_path):
    profiles.write(tmp_path / "profile.txt")
    assert (tmp_path / "profile.txt").read_bytes() == profiles.PROFILE.read_bytes()


def test_texts_belong_to_words():
    """The full article where it says more than the row, and its phrases."""
    assert list(TEXTS[0]) == list(rows.TEXT_FIELDS)
    assert len({(text["Entry_Key"], text["Kind"]) for text in TEXTS}) == len(TEXTS)
    for text in TEXTS:
        line, content = BY_KEY[text["Entry_Key"]], text["Content"]
        assert not text["Form_ID"] and text["Source"] == line["Source"] and not re.search(r":(?:variant|alternate|form):", text["Entry_Key"])
        assert (text["Kind"], text["Position"], text["Format"]) in {("definition", "10", "markdown"), ("usage", "11", "markdown")}
        assert not re.search(r"[«»‹›⟦⟧{}\ufffd]|</?\w|  |/\?/", content), text["Entry_Key"]
        assert text["Kind"] == "definition" or all(part.startswith("- ") for part in content.split("\n")), text["Entry_Key"]


# ------------------------------------------------------------------ words, read in the book


def test_words_and_what_they_hang_on():
    """Kind of relation and the words; capital letters of the article as languages."""
    for name, form, hangs_on, languages in table(WORDS, 4):
        line = BY_KEY[key(name)]
        relations = ([f"borrowed {place(line['Borrowed_From_Key'])}"] if line["Borrowed_From_Key"] else []) + (
            [f"variant {place(line['Variant_Of_Key'])}"] if line["Variant_Of_Key"] else []) + (["from " + " + ".join(map(place, parents(line)))] if parents(line) else [])
        assert (line["Form"], "; ".join(relations)) == (form, hangs_on), name
        assert [tag.removeprefix("loan:") for tag in line["Tags"].split() if tag.startswith("loan:")] == languages.split(), name


WORDS = """
945/5                   fīl             borrowed 269/16                     Arabic
379/31                  jauhar          borrowed 1106/14                    Arabic
796/14                  ṣaulajān        borrowed 403/2                      Arabic
1514/11                 handasat        borrowed 108/7                      Arabic
942/22                  fūlāẕ           borrowed 261/1                      Arabic
8/6                     ibrīq           borrowed 7/51                       Arabic
136/10                  bābūnaj         borrowed 136/11                     Arabic
790/30:homonym:1b       ṣakk            borrowed 396/41                     Arabic
161/2:homonym:2b        budd            borrowed 154/47:word:2              Arabic
595/39:homonym:1b       raut̤            borrowed 592/13                     Arabic
990/42                  qandafīr        borrowed 1054/40                    Arabic
1396/33                 nazākat         borrowed 1371/45                    Arabic
231/30                  pāshā           borrowed 147/26:homonym:1b          Turkish
614/38                  zard-chūl       from 614/24                         -
353/12                  jān-dar         from 352/19 + 506/7:word:33         -
353/12:homonym:1b       jān-dar         variant 353/8                       -
1366/44                 nā-bī           from 1365/31:homonym:1e + 225/54    -
1516/13                 hawā-ḵẖẉāh       from 1516/4 + 481/24                -
265/16                  pīr-zan         from 264/18 + 623/1                 -
247/57                  parī-shab       from 246/40:homonym:1b + 729/10     -
544/27                  dost-kān        from 544/11                         -
581/35                  raft-āwarī      from 581/32 + 118/53:homonym:1b     -
113/34                  inkisārī        from 113/33                         -
649/18                  sabuk-pai       from 649/11 + 262/13                -
631/27                  zih-gīr         from 630/5:word:5 + 1108/46         -
675/4:word:2            sarishta        variant 674/20:alternate:2          -
19/36                   aḥādīs̤          from 21/7                           Arabic
19/36:homonym:2b        aḥādīs̤          from 413/35                         Arabic
121/54                  aulād           from 1480/13                        Arabic
99/27:word:3            umarāʼ          from 102/8                          Arabic
734/41                  shutur-murg̠ẖ    from 734/1:word:3 + 1217/1:word:2   -
269/28                  pīl-pāya        from 269/16 + 236/21                -
544/21                  dost-dār        from 544/11 + 495/42:homonym:1b     -
1366/50                 nā-pāk          from 1365/31:homonym:1e + 231/58    -
216/32                  bī-chāra        from 213/3 + 385/43                 -
1002/31                 kār-ḵẖāna        from 1002/1 + 444/4                 -
188/23                  basech          variant 188/19                      -
530/6:variant:2         dukān           variant 530/6                       Arabic
263/2                   pai-bā          -                                   French
499/35                  dām dunor       -                                   French
690/25:homonym:1b       sigār           -                                   French English
1076/35                 grāf            -                                   German
1049/28                 kam-zār         -                                   -
"""


def test_a_link_names_claude_where_the_book_does_not_make_it():
    """The parts of compounds were found by this import; every other link is a remark of the book."""
    linked = [line for line in ROWS if line["Variant_Of_Key"] or line["Borrowed_From_Key"] or parents(line)]
    assert Counter(line["Link_Source"] for line in linked) == {"": 14829, rows.CLAUDE: MANIFEST["counts"]["links_worked_out_by_claude"]}
    assert all(parents(line) for line in ROWS if line["Link_Source"])
    for name, form, by in table(MADE_BY, 3):
        line = BY_KEY[key(name)]
        assert (line["Form"], line["Link_Source"]) == (form, by), name


MADE_BY = """
269/28            pīl-pāya      claude-opus-5-6
216/32            bī-chāra      claude-opus-5-6
544/27            dost-kān      claude-opus-5-6
945/5             fīl           -
19/36             aḥādīs̤        -
113/34            inkisārī      -
530/6:variant:2   dukān         -
"""


def test_columns_of_single_words():
    for name, form, column, value in table(FIELDS, 4):
        line = BY_KEY[key(name)]
        assert (line["Form"], line[column]) == (form, value), name


FIELDS = """
945/5                 fīl         Gloss       an elephant; heavy; base, ignoble
945/5                 fīl         Native      فیل
945/5                 fīl         Etymology   for Persian pīl
942/22                fūlāẕ       Etymology   from Persian پولاد
1076/35               grāf        Etymology   from German Graf
1076/35               grāf        Gloss       count, earl
19/36                 aḥādīs̤      Gloss       stories, tales
19/36                 aḥādīs̤      Tags        pl loanword loan:Arabic
19/36:homonym:2b      aḥādīs̤      Gloss       news, things which have recently happened
19/36:homonym:2b      aḥādīs̤      Etymology   plural of ḥadīs̤
24/27                 iḵẖtilāl     Etymology   verbal noun (form 8) of خلّ
1516/13               hawā-ḵẖẉāh   Etymology   partly or perhaps Arabic
614/38                zard-chūl   Notes       doubtful
614/38                zard-chūl   Tags        uncertain
581/35                raft-āwarī  Notes       = raft-āmad
631/38                zˌhwār      Notes       the book prints no vowels
325/9                 tamfoz      Gloss       the parts round the mouth; the beak of a bird
135/1                 b           Source      steingass1892[pp. 134–135]
135/1:word:3          bi-         Gloss       prefix of certain tenses of the verb
1046/13:word:10       kim         Etymology   = ki + the pronominal affix of the first person in various combinations
88/53                 akt         Gloss       act (of a play)
88/53                 akt         Tags        loanword loan:French loan:English colloquial
698/49:homonym:1b     san         Gloss       the stage (in a theatre)
3/11                  abāḥīyat    Native      اباحیة
9/29                  abqá        Native      ابقیٰ
263/2                 pai-bā      Gloss       Holland
"""


def test_an_article_keeps_its_phrases():
    usage = {text["Entry_Key"]: text["Content"].split("\n") for text in TEXTS if text["Kind"] == "usage"}
    assert usage[key("945/5")] == ["- *fīl afgandan*, To subdue, conquer, vanquish", "- *fīli daryā*, Walrus", "- *ẕātu ʼl-fīl*, Elephantiasis",
                                   "- *nābu ʼl-fīl*, The tusks of an elephant, ivory"]
    assert sum(map(len, usage.values())) == MANIFEST["counts"]["phrases_in_the_article_texts"]


def test_no_word_hangs_on_itself():
    open_ = {name: {part for part in (line["Variant_Of_Key"], line["Borrowed_From_Key"], *parents(line)) if part} for name, line in BY_KEY.items()}
    assert all(line["Variant_Of_Key"] != name for name, line in BY_KEY.items())
    while free := {name for name, others in open_.items() if not others & open_.keys()}:
        open_ = {name: others for name, others in open_.items() if name not in free}
    assert not open_, [place(name) for name in open_][:10]


# ------------------------------------------------------------------ decisions made by reading


def test_every_decision_is_carried_out(made):
    """The tables are in the order of the book without doubles, and each line of them has an effect."""
    at = {entry.place: entry for entry in made.d.entries}

    def name(line):
        return f"{line['Page']}.{line['Entry']}" + (f":{line['Part']}" if line["Part"] else "")

    for file, fields in {"headword_corrections.csv": ("DSAL", "Column"), "corrections.csv": ("Find",), "splits.csv": ("From",), "unprinted.csv": ("DSAL",),
                         "relations.csv": ("Part", "Printed"), "glosses.csv": ("Part",)}.items():
        found = [(int(line["Page"]), int(line["Entry"]), *(line.get(field) for field in fields)) for line in read(PKG / file)]
        assert len(found) == len(set(found)), file
    for line in read(PKG / "glosses.csv"):
        assert at[name(line)].gloss == (line["Gloss"] or at[line["Meaning_Of"]].gloss), name(line)
    for line in read(PKG / "relations.csv"):
        entry, wanted = at[name(line)], [at[word] for word in line["Leads_To"].split()]
        mains = [word.variant_of or word for word in wanted]                            # a spelling of another spelling leads to the main word
        if line["Printed"] == "members":
            assert entry.derived_from == wanted, name(line)
        elif line["Printed"] == "variant":
            assert [word for word in [entry.variant_of] if word] == mains, name(line)
        else:
            found = [entry.variant_of, entry.borrowed_from, entry.meaning_of, *entry.derived_from]
            assert all(word in found or main in found for word, main in zip(wanted, mains)), name(line)
    split = {(entry.article.page, entry.article.number) for entry in made.d.entries if entry.word.kind == "homonym"}
    assert {(int(line["Page"]), int(line["Entry"])) for line in read(PKG / "splits.csv")} <= split


# ------------------------------------------------------------------ the parts of the program


def test_reading_an_article():
    """Forms, meanings, phrases, and the words inside it."""
    article = parse.read_article(1, 1, "<lang>a</lang> <hw><pa>کم</pa> <i>kam</i></hw> (pl. <i>kamān</i>), Few; little; — <i>kam goftan</i>, To speak little; — <i>kum</i>, A thorn; "
                                       "(for <pa>قم</pa> <i>qum</i>) a city; — <pa>کام</pa> <i>kām</i>, Palate")
    assert article.letter == "a"
    assert [(word.kind, word.part, [form.roman for form in word.forms], word.meanings, word.phrases) for word in article.words] == ARTICLE


ARTICLE = [
    ("head", "", ["kam"], ["Few; little"], ["{i:kam goftan}, To speak little"]),
    ("letters", "3", ["kum"], ["A thorn"], []),                                 # other vowels, the same letters
    ("homonym", "3b", ["kum"], ["a city"], []),                                 # a meaning with an origin of its own
    ("letters", "4", ["kām"], ["Palate"], []),
]


def test_short_meanings():
    case = describe.Case(["a lion and the English Lion", "the lion"])
    for text, gloss in table(MEANINGS, 2):
        assert describe.short_meaning(text, case) == gloss, text


MEANINGS = """
An elephant; (met.) heavy; base, ignoble                                       an elephant; heavy; base, ignoble
Act (of a play, m.c. from Fr. or E.)                                           act (of a play)
A senator (Lat. through R., m.c.)                                              a senator
(m.c.) A bottle (see {p:بطری})                                                 a bottle
Friend, lover; friend; pl. of {i:ḥadīs̤}                                        friend, lover
= {p:کار} {i:kār} q.v.                                                         -
Resembling, as {i:mard-āsā}, Manly                                             resembling
Affirmation (in opp. to negation)                                              affirmation (as opposed to negation)
The third letter of the Persian alphabet, which the Arabs do not have          the third letter of the Persian alphabet
To open, unfold; to conquer, subdue, take (a town); to begin, set about        to open, unfold; to conquer, subdue, take (a town); to begin, set about
To open, unfold; to conquer, subdue, take (a town); to explain, lay open, solve a difficulty     to open, unfold; to conquer, subdue, take (a town)
"""


def test_article_texts_are_markdown():
    assert describe.markdown("A lion; {i:sheri nar} ({p:شیر} {i:nar}), [q.v.] * _") == r"A lion; *sheri nar* (شیر *nar*), \[q.v.\] \* \_"


def test_persian_and_roman_spellings_are_compared():
    for persian, roman, fits in table(SPELLINGS, 3):
        assert script.fits(persian, roman) == (fits == "yes"), (persian, roman)
    for one, other, same in table(FORMS, 3):
        assert relate.same_word(one, other) == (same == "yes"), (one, other)


SPELLINGS = """
خواب          ḵẖẉāb          yes
خواب          ḵẖāb           no
حدیث          ḥadīs̤          yes
حدیث          ḥadīs          no
کم            kum            yes
هندسة         handasat       yes
هندسة         handasa        yes
بالکل         biʼl-kull      yes
الشمس         ash-shams      yes
زهوار         zˌhwār         yes
ژوار          zˌhwār         no
این           ʻain           no
انبار         aṃbār          yes
موسی          mūsá           yes
دوست          dost           yes
دست           dost           no
"""

FORMS = """
dukkān          dukān            yes
abqat           abqa             yes
ibrīq           ibrīk            yes
basech          basej            yes
shīr            sher             yes
āb-dār          āb-dān           no
siyāh-ḵẖāna      siyāh-ḵẖaima      no
kam-go          kam-goy          no
fūlāẕ           pūlād            no
jauhar          gohar            no
"""
