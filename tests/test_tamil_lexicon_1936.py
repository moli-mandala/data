"""*Tamil Lexicon* (University of Madras, 1924-1936, with its Supplement of 1939): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short pieces and on a book of a few articles in
DSAL's HTML. The installed files are checked against the audit and the tables of decisions beside the importer.
"""

import csv
import gzip
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

import _package_modules
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/tamil_lexicon_1936"
STEM = "20261231-tamil-lexicon"
_PACKAGE, (import_source, book, citations, english, extract, link, origin, parse, rows, senses, tamil, wording, match) = _package_modules.load(
    PKG, "import_source", "book", "citations", "english", "extract", "link", "origin", "parse", "rows", "senses", "tamil", "wording",
    "match")  # of the package turner_nepali_1931


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    opened = gzip.open(path, "rt", encoding="utf-8", newline="") if path.suffix == ".gz" else path.open(encoding="utf-8", newline="")
    with opened as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


RAW = read(ROOT / f"data/other/forms/{STEM}.csv", header=False)
ROWS = [dict(zip(rows.FORM_FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = [json.loads(line) for line in _handle]
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
COUNTS = MANIFEST["counts"]


def key(place):
    page, entry = place.split(".")
    return f"tamil-lexicon:p{page}:e{entry}"


def row(place):
    """The row of an article, named by DSAL's page and its number there: ``row("1177.9")``."""
    return BY_KEY[key(place)]


def parents(place):
    return row(place)["Derivation_Parent_Keys"].split("|")


# ------------------------------------------------------------------ counts and scope


def test_counts_of_the_audit_the_rows_and_the_manifest_agree():
    assert len(AUDIT) == 117804 and len(ROWS) == len(BY_KEY) == 117480 and {len(line) for line in RAW} == {15}
    assert Counter(a["status"] for a in AUDIT) == {
        "installed": 117480, "left out: a letter of the alphabet or a syllable": 318, "left out: a sign for a number": 6}
    assert (COUNTS["articles"], COUNTS["main_work"], COUNTS["supplement"], COUNTS["rows"]) == (117804, 104614, 13190, 117480)
    assert [a["key"] for a in AUDIT if a["status"] == "installed"] == list(BY_KEY)
    assert sum(part["found"] for part in COUNTS["articles_by_part"].values()) == 117804
    for name in ("references", "homonyms", "dedr", "loans", "editorial"):
        assert COUNTS["decisions"][name] == len(read(PKG / f"{name}.csv")), name


def test_every_page_and_every_article_is_there_once():
    last = {}
    for a in AUDIT:
        page, entry = map(int, re.fullmatch(r"tamil-lexicon:p(\d+):e(\d+)", a["key"]).groups())
        assert entry == last.get(page, 0) + 1, a["key"]
        last[page] = entry
        assert a["printed_page"] == (str(page) if page <= 3928 else f"Supplement {page - 3928}")
    assert list(last) == list(range(1, 4352))


def test_rows_name_their_page_and_headword():
    for line in ROWS:
        page = int(line["Entry_Key"].split(":")[1][1:])
        found = re.fullmatch(r"madras-tamil-lexicon\[(Supplement )?p\. (\d+)(?:, s\.v\. (\S+?)([⁰¹²³⁴⁵⁶⁷⁸⁹]+))?\](?:;dedr\[(App\. )?(\d+[a-z]?)\])?", line["Source"])
        assert found and line["Language_ID"] == "Tamil", line
        assert int(found[2]) + (3928 if found[1] else 0) == page and found[3] in (None, line["Form"]), line["Source"]
        assert line["Parameter_ID"] == (f"d{'a' if found[5] else ''}{found[6]}" if found[6] else ""), line["Source"]
    assert row("1177.9")["Source"] == "madras-tamil-lexicon[p. 1177, s.v. kōṭaram²]"
    assert row("3929.1")["Source"] == "madras-tamil-lexicon[Supplement p. 1, s.v. a¹]"
    assert row("1943.3")["Source"] == "madras-tamil-lexicon[p. 1943];dedr[3268]"


def test_homonyms_are_told_apart():
    named = Counter(line["Source"].split("]")[0] for line in ROWS if "s.v." in line["Source"])
    assert len(named) == sum(named.values()) == 15877                 # no page has one word twice with the same number


# ------------------------------------------------------------------ the installed columns


def test_headwords_are_spelled_alike_in_both_scripts():
    assert not [line for line in ROWS if tamil.roman(line["Native"]).replace(" ", "") != line["Form"].replace("-", "")]
    # the script shows where a word begins with a vowel: carva-iṉām is not *carvaiṉām with ai
    assert sum(tamil.script(line["Form"]) != line["Native"] for line in ROWS) == 11 and row("1308.6")["Native"] == "சர்வஇனாம்"
    assert not [line for line in ROWS if re.search(r"[^\u0b80-\u0bff ]", line["Native"]) or not line["Native"]]
    fixed = read(PKG / "headwords.csv")
    assert len(fixed) == COUNTS["repairs"]["headword_spellings"] == 1282
    for line in fixed:
        assert row(f"{line['page']}.{line['entry']}")["Form"] == line["roman"]
        assert (line["dsal_tamil"], line["dsal_roman"]) != (tamil.script(line["roman"]), line["roman"]) or line["how"] == "noun", line


def test_meanings_are_clean():
    assert [line["Entry_Key"] for line in ROWS if not line["Gloss"]] == [key("862.9"), key("2161.27")]       # the book has none
    for line in ROWS:
        gloss, where = line["Gloss"], line["Entry_Key"]
        assert not re.search(r"[{}<>^_‹›⟨⟩�]|\s{2}|\s[,;:.)]|\(\s|\(\)", gloss), (where, gloss)
        assert not re.search(r"\b(?:esp|usu|opp|dist|q|v|viz|prob|perh|lit|fig|pl|sing|adj|adv|suff|pref|expr|onom)\.", gloss) or \
            re.search(r"\bfig\.", gloss), (where, gloss)
        assert not re.match(r"[,;:.)]", gloss) and not re.search(r"[,;:(]$|\bthe$", gloss), (where, gloss)
        assert gloss.count("(") == gloss.count(")") and gloss.count("[") == gloss.count("]"), (where, gloss)
        numbers = re.findall(r"(?:^|^\([\w ]+\) |; )\((\d+)\) ", gloss)                  # "(nautical) (1) to hoist sail; (2) …"
        assert numbers == [str(i + 1) for i in range(len(numbers))] and len(numbers) != 1, (where, gloss)


def test_etymologies_and_notes_are_well_formed():
    for line in ROWS:
        said = line["Etymology"] + line["Notes"]
        assert re.fullmatch(r"(?:<p>[^\s<].*[.…]</p>)?", line["Etymology"]), (line["Entry_Key"], line["Etymology"])
        assert said.count("<i>") == said.count("</i>") and not re.search(r"<(?!/?[ip]>)|[‹›^_⟨⟩�]|\bid\.|\s{2}", said), (line["Entry_Key"], said)
    assert row("23.18")["Etymology"] == "<p>From Sanskrit <i>aṅkōla</i> + …</p>"
    assert row("668.5")["Etymology"] == "<p>Probably from Sanskrit <i>ghaṭā</i>.</p>"
    assert row("1943.3")["Etymology"] == "<p>Compare <i>tēm</i>.</p>"


def test_tags_and_dialects_are_registered():
    dialects = {line["Tag"] for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS | dialects or re.fullmatch(r"loan:[A-Z][a-z]+", tag), tag
    assert sum(tag.startswith("dialect:") for tag in used) == 23
    assert used["dialect:Tamil:tamil-jaffna:Jaffna"] == 2059 and used["dialect:Tamil:nancil:N%C4%81%C3%B1cil-n%C4%81%E1%B9%ADu"] == 760
    for line in ROWS:
        assert len(line["Tags"].split()) == len(set(line["Tags"].split())), line["Entry_Key"]
    # a code that stands twice in this column would move words of another language here
    codes = Counter(line["Source_Language_ID"] for line in read(ROOT / "cldf/dialects.csv"))
    assert all(codes[ident] == 1 for ident, _ in rows.DIALECTS.values())


def test_profile_covers_every_form():
    convert = match.converter(ROOT, "dedr")
    assert not [line["Form"] for line in ROWS if "�" in convert(line["Form"])]
    assert convert("aḵkam") == "aḵkam" and convert("vāḻai-k-kāy").count("-") == 2


def test_literal_meanings_belong_to_rows():
    assert len(TEXTS) == COUNTS["literal_meanings"] == 284
    for text in TEXTS:
        assert (text["Kind"], text["Format"], text["Position"], text["Form_ID"]) == ("literal-gloss", "text", "10", "")
        assert text["Source"] == BY_KEY[text["Entry_Key"]]["Source"] and text["Content"].strip() == text["Content"] != ""
    assert {t["Entry_Key"]: t["Content"] for t in TEXTS}[key("979.1")] == "fatness of buttocks"


def test_cited_texts_belong_to_rows():
    cited = read(PKG / "citations.csv.gz")
    assert len(cited) == len({(c["Entry_Key"], c["Siglum"]) for c in cited}) == COUNTS["citations"]["lines"] == 84836
    signs, works = Counter(c["Siglum"] for c in cited), set(citations.WORKS.values())
    commentaries = {sign.replace("{}", "") for _, _, sign in citations.COMMENTARIES}
    assert len(signs) == COUNTS["citations"]["texts"] == 825 and all(c["Entry_Key"] in BY_KEY for c in cited)
    for sign in signs:
        assert sign in works or any(sign.endswith(end) for end in commentaries if end) or sign in commentaries, sign


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_to_numbers_of_the_dictionaries():
    turner = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)}
    dedr = {line[1] for line in read(ROOT / "data/dedr/dedr_new.csv", header=False)}
    merged = {line[0] for line in read(ROOT / "cldf/merges.csv", header=False)}
    for line in ROWS:
        where, number, lender, variant, made_of = (
            line[name] for name in ("Entry_Key", "Parameter_ID", "Borrowed_From_Key", "Variant_Of_Key", "Derivation_Parent_Keys"))
        assert not number or number in dedr, where
        # "id:f_…" is dropped by the build, and a number that is merged into another entry leads to a page that only redirects
        assert not lender or re.fullmatch(r"id:(?:\d+[a-z]?|\d+-\d+)", lender) and lender[3:].split("-")[0] in turner - merged, where
        assert bool(number) + bool(lender) + bool(variant) + bool(made_of) < 2, where
        for other in filter(None, [variant, *made_of.split("|")]):
            assert other in BY_KEY and other != where, where
        assert len(made_of.split("|")) == len(set(made_of.split("|"))), where


def test_no_word_is_made_from_itself():
    done = set()
    for start in BY_KEY:
        path = []
        def visit(here):
            assert here not in path, (start, here)
            if here not in done:
                path.append(here)
                for up in filter(None, [BY_KEY[here]["Variant_Of_Key"], *BY_KEY[here]["Derivation_Parent_Keys"].split("|")]):
                    visit(up)
                done.add(path.pop())
        visit(start)


def test_links_follow_the_audit():
    kinds, names = Counter(), {"dedr": "Parameter_ID", "variant_of": "Variant_Of_Key", "cdial": "Borrowed_From_Key", "parents": "Derivation_Parent_Keys"}
    for a in AUDIT:
        if a["status"] != "installed":
            continue
        line, told = BY_KEY[a["key"]], a.get("link", {})
        for name, column in names.items():
            value = told.get(name, "")
            assert line[column] == ("|".join(value) if name == "parents" else f"id:{value}" if name == "cdial" and value else value), a["key"]
        kinds[next((name for name in names if told.get(name)), "loan" if "loanword" in line["Tags"].split() else "none")] += 1
        assert ("alternate" in line["Tags"].split()) == bool(told.get("variant_of")), a["key"]
        if told.get("rule") == "loan":
            assert {"loanword", f"loan:{told['donor']}"} <= set(line["Tags"].split()), a["key"]
    assert kinds == {"dedr": 10967, "cdial": 7692, "variant_of": 3975, "parents": 62254, "loan": 16192, "none": 16400}
    assert COUNTS["row_links"]["compound of other words"] + COUNTS["row_links"]["derived from another word"] == 62254


def test_words_with_only_a_probable_origin_stay_open():
    for a in AUDIT:
        if re.match(r"(?:prob|perh|cf)\b", a.get("origin", "")) and not a.get("link", {}).get("dedr") and a["status"] == "installed":
            assert not any(BY_KEY[a["key"]][name] for name in ("Borrowed_From_Key", "Variant_Of_Key")), a["key"]
            assert a.get("link", {}).get("rule") != "loan", a["key"]


def test_representative_links():
    # words of DEDR: cūḻcci 'deliberation', tiṉai 'millet', moṭṭi- 'to bud'
    assert [row(place)["Parameter_ID"] for place in ("1571.16", "1934.7", "3374.4")] == ["d2735", "d3265", "d5113"]
    # loans from Sanskrit: valūkam 'lotus root', paraṇam 'maintaining', taṭciṇai 'offering', kṣēmam 'health', aṅkōlam
    assert [row(place)["Borrowed_From_Key"] for place in ("3539.8", "2494.15", "1717.21", "4351.15", "23.17")] == [
        "id:11416", "id:9395", "id:6120", "id:3745", "id:113"]
    # of two words that Turner spells alike: akkiṉi 'fire', caṅkam 'conch', maṇi 'gem' (not 9732 'hump of camel'), vaṇṇam 'colour'
    assert [row(place)["Borrowed_From_Key"] for place in ("5.13", "1222.20", "3040.9", "3484.1")] == [
        "id:55", "id:12263", "id:9731", "id:11338"]
    # cuntari 'beautiful woman' is no tree (13475), and cōrakaṉ 'thief' no perfume (4932)
    assert [row(place)["Borrowed_From_Key"] for place in ("1516.6", "1674.15")] == ["id:13474", "id:4931"]
    # pīmacēṉaṉ is the hero Bhīma, and Turner has only the camphor of that name
    assert not row("2735.13")["Borrowed_From_Key"]
    # tulāpi 'spendthrift' comes from Telugu, which Turner does not list
    assert row("1988.9")["Tags"] == "noun loanword loan:Telugu" and not row("1988.9")["Borrowed_From_Key"]
    # cāratam 'sweet note' < sārasa is no word for the crane
    assert row("1386.10")["Etymology"] == "<p>From Sanskrit <i>sārasa</i>.</p>" and not row("1386.10")["Borrowed_From_Key"]
    # compounds hang on all their members: 'molasses' on tīm 'sweet' and cēṟu² 'juice', 'beginning and end' on āti¹ and antam¹
    assert parents("1937.9") == [key("1943.3"), key("1640.8")] and parents("225.5") == [key("227.28"), key("80.8")]
    # paṭippi- 'to teach' is the causative of paṭi-² 'to read'
    assert parents("2437.25") == [key("2435.17")] and "caus" in row("2437.25")["Tags"].split()
    # a corruption of cauḷam, and a word that only says "See vāruṇṭam"
    assert (row("3928.22")["Variant_Of_Key"], row("3614.22")["Variant_Of_Key"]) == (key("1683.13"), key("3615.1"))
    # a probable origin is no link, nor is a member of which two homonyms fit (kālika 'dark' or 'chronic')
    assert row("2627.16")["Etymology"] == "<p>Probably from <i>pāl</i>¹ + …</p>" and parents("2627.16") == [""]
    assert parents("4148.9") == [""]
    # homonyms: vāri⁴ 'to hinder' and vāri⁸ 'according to'
    assert "loan:Sanskrit" in row("3612.22")["Tags"].split() and "loan:Urdu" in row("3613.3")["Tags"].split()


def test_words_of_dedrs_appendix_are_loans_only_if_the_lexicon_says_so():
    lines = [line for line in ROWS if line["Parameter_ID"].startswith("da")]
    assert len(lines) == 75 and sum("loanword" in line["Tags"].split() for line in lines) == 30
    for line in lines:
        assert ("loanword" in line["Tags"].split()) <= line["Etymology"].startswith("<p>From "), line["Entry_Key"]


# ------------------------------------------------------------------ repairs and decisions


def test_every_repair_is_in_the_audit():
    repairs = {a["key"]: a.get("repairs", []) for a in AUDIT}
    fixes = read(PKG / "corrections.csv")
    assert len(fixes) == COUNTS["repairs"]["text"] == 1365
    for fix in fixes:
        assert fix["find"] != fix["replace"] and fix["kind"], fix
        assert f"{fix['find']} → {fix['replace']}" in repairs[f"tamil-lexicon:p{fix['page']}:e{fix['entry']}"], fix
    numbers = [text for texts in repairs.values() for text in texts if text.startswith("number ")]
    assert len(numbers) == COUNTS["repairs"]["homonym_numbers"] == 53
    assert sum(map(len, repairs.values())) == 1365 + 53


def test_the_last_sample_has_no_material_error():
    drawn = read(PKG / "sample.csv")
    assert len(drawn) == 20 and {line["Material_Error"] for line in drawn} == {"no"}
    assert [line["Unit_ID"] for line in drawn] == MANIFEST["seeded_sample"]["unit_ids"]
    for line in drawn:
        assert json.loads(line["Rows"]).items() <= row(line["Unit_ID"]).items(), line["Unit_ID"]


# ------------------------------------------------------------------ parsing: letters


@pytest.mark.parametrize("native, roman", [
    ("அஃகம்", "aḵkam"), ("ஆத்தியந்தம்", "āttiyantam"), ("ஐயோ", "aiyō"), ("கௌரி", "kauri"), ("ஸத்", "sat"), ("க்ஷௌளம்", "kṣauḷam"), ("வாழ்", "vāḻ"),
])
def test_tamil_script(native, roman):
    assert tamil.roman(native) == roman and tamil.script(roman) == native


def test_alphabetical_order():
    words = ["a", "aḵkam", "akku", "akam", "aṅkam", "ā", "ai", "ka", "kai", "kau", "kṣēmam"]
    assert sorted(reversed(words), key=tamil.order) == ["a", "aḵkam", "akku", "akam", "aṅkam", "ā", "ai", "ka", "kai", "kau", "kṣēmam"]


def test_dsals_html():
    assert parse.mark("<i>n</i>. &lt; <tam>அகம்¹</tam> +. [<smallcap>M</smallcap>. <i>akatti</i>.] A tree; <tam>மரம். (<i>திவா.</i>)</tam>") == (
        "_n_. < ‹அகம்¹› +. [^M^. _akatti_.] A tree; ‹மரம். (திவா.)›")


@pytest.mark.parametrize("html, tamil_, roman, number, ending, glide", [
    ("<tam>அக்கு</tam>³ <t>akku</t>", "அக்கு", "akku", 3, "", ""),
    ("<tam>படி</tam>²-<tam>த்தல்</tam> <t>paṭi-</t>", "படி", "paṭi", 2, "த்தல்", ""),
    ("<tam>அரள்</tam>(<tam>ளு</tam>)-<tam>தல்</tam> <t>araḷ-</t>", "அரள்", "araḷ", 0, "தல்", "ளு"),
    ("<tam>கைவா</tam>[<tam>வரு</tam>]-<tam>தல்</tam> <t>kai-vā-</t>", "கைவா", "kai-vā", 0, "தல்", "வரு"),
])
def test_headwords(html, tamil_, roman, number, ending, glide):
    head = parse.headword(html)
    assert (head.tamil, head.roman, head.number, head.ending, head.glide) == (tamil_, roman, number, ending, glide)


# ------------------------------------------------------------------ parsing: articles


def one(text):
    section, = parse.article(text)
    return section


def test_an_article_is_taken_apart():
    section = one("_n_. < ‹அகம்¹› + _astra_. [T. _agastramu_.] 1. (Mus.) Tune; ‹பண். (பிங்.)› 2. Tree. _Loc_. 3. See ‹அகத்தி›.")
    assert (section.head.origin, section.head.cognates, section.head.classes) == ("< ‹அகம்¹› + _astra_.", ["T. _agastramu_."], ["n"])
    assert [(m.number, m.text, m.tamil, m.usage) for m in section.meanings] == [
        (1, "(Mus.) Tune;", ["பண். (பிங்.)"], []), (2, "Tree", [], ["Loc"]), (3, "See ‹அகத்தி›.", [], [])]


def test_a_dash_and_a_word_class_open_a_section():
    first, second = parse.article("11 _v. tr_. Caus. of ‹படி²-›. To teach; ‹கற்பித்தல்›. — _n_. Book; ‹நூல்›.")
    assert (first.head.classes, first.head.origin) == (["11 v", "tr"], "Caus. of ‹படி²-›.")
    assert (second.label, second.meanings[0].text) == ("n", "Book;")


@pytest.mark.parametrize("text, origin_, english_", [
    ("_n_. < E. Orange; ‹பழம்›.", "< E.", "Orange;"),                                  # the English word is the meaning
    ("_n_. < id. _Aṅkōla_ bark; ‹பட்டை›.", "< id.", "_Aṅkōla_ bark;"),               # italics that open the meaning
    ("_n_. prob. id. +. Deliberation; ‹ஆலோசனை›.", "prob. id. +.", "Deliberation;"),
    ("_n_. < _hanta_ (= _hā_). Alas; ‹ஐயோ›.", "< _hanta_ (= _hā_).", "Alas;"),
    ("_n_. (Mus.) A tune; ‹பண்›.", "", "(Mus.) A tune;"),
])
def test_where_the_origin_ends(text, origin_, english_):
    section = one(text)
    assert (section.head.origin, section.meanings[0].text) == (origin_, english_)


def test_numbers_of_meanings():
    def found(text):
        return [number for number, _ in parse.numbered(text)[1]]

    assert found("1. Tree; ‹மரம்›. 2. Fruit; ‹பழம்›. 3. Leaf; ‹இலை›.") == [1, 2, 3]
    assert found("1. See ‹கை›, 2. 2. Fruit; ‹பழம்›.") == [1, 2]                       # the first 2 belongs to the reference
    assert found("Tree; ‹மரம்›. 2. Fruit; ‹பழம்›.") == [1, 2]                         # DSAL lost the first number
    assert found("1. Tree; ‹மரம்›. 3. Leaf; ‹இலை›.") == [1, 3]                        # or one in the middle
    assert found("The 5 elements; ‹பூதம் 1. மண், 2. நீர்›.") == [0]                      # numbers in the Tamil definition


def test_the_meaning_ends_at_the_tamil_definition():
    def told(text):
        m = parse.meaning(0, text)
        return m.text, m.tamil

    assert told("Weight of 40 _palam_; ‹நாற்பது பலம்›. (‹சிலப்›. 5, 32.)") == ("Weight of 40 _palam_;", ["நாற்பது பலம்"])
    assert told("Suffix, as in ‹கண்ணன்›; ‹ஒரு விகுதி›.") == ("Suffix, as in ‹கண்ணன்›;", ["ஒரு விகுதி"])           # a word named in the sentence
    assert told("Rupee weight; 40 ‹ரூபா எடை›.") == ("Rupee weight;", ["ரூபா எடை"])                                  # the figure belongs to the Tamil


def test_literal_meanings():
    m = parse.meaning(0, "Lit., kite's feast. [‹பருந்தின் விருந்து›.] Crab; ‹நண்டு›.")
    assert (m.literal, m.text) == ("kite's feast", "Crab;")


# ------------------------------------------------------------------ what an origin claims


@pytest.mark.parametrize("note, claims", [
    ("< id. +.", ["< id. +"]),
    ("< ‹அகம்¹› + _astra_.", ["< அகம்¹ + astra"]),
    ("prob. < _ghaṭā_.", ["< ?ghaṭā"]),
    ("prob. ‹படி-›.", ["prob ?படி-"]),
    ("cf. _kaṅkā_.", ["cf kaṅkā"]),
    ("< U. _amal_.", ["< Urdu amal"]),
    ("Caus. of ‹படி²-›.", ["caus படி²-"]),
    ("< Pkt. _ñāna_ < _jñāna_.", ["< Prakrit ñāna", "< jñāna"]),
    ("Corr. of ‹சௌளம்›.", ["corr சௌளம்"]),
])
def test_claims(note, claims):
    assert [str(claim) for claim in origin.read(note)] == claims


def test_wording_of_origins():
    def said(note):
        return wording.sentence(wording.origin(origin.read(note)))

    assert said("< ‹அகம்¹› + _astra_.") == "From <i>akam</i>¹ + Sanskrit <i>astra</i>."
    assert said("< _agni_ +.") == "From Sanskrit <i>agni</i> + …"
    assert said("prob. < _ghaṭā_.") == "Probably from Sanskrit <i>ghaṭā</i>."
    assert said("< Pkt. _ñāna_ < _jñāna_.") == "From Prakrit <i>ñāna</i>, from Sanskrit <i>jñāna</i>."
    assert said("Caus. of ‹படி²-›.") == "Causative of <i>paṭi-</i>²."
    assert wording.cognates(["T. K. _aga_, M. _akam_."]) == "Telugu, Kannada <i>aga</i>, Malayalam <i>akam</i>"


# ------------------------------------------------------------------ English


@pytest.mark.parametrize("printed, worded", [
    ("Sage-leaved alangium, m. tr., _Alangium lamarckii_;", "Sage-leaved alangium, medium-sized tree, Alangium lamarckii"),
    ("Country fig. ", "Country fig"),
    ("Metal cup, esp. of silver, opp. to _cempu_;", "Metal cup, especially of silver, opposed to cempu"),
    ("One of _pañca-tāḷam_, q.v.;", "One of pañca-tāḷam"),
    ("Particle, as in ‹கண்ணன்›;", "Particle, as in kaṇṇaṉ"),
    ("A measure = 8 _marakkāl_;", "A measure = 8 marakkāl"),
    ("To blossom. expand;", "To blossom, expand"),
])
def test_english(printed, worded):
    assert english.word(printed).text == worded


def test_subjects_authorities_and_references_are_taken_off():
    told = english.word("(Mus.) A tune (^W^.); see ‹பண்²›, 3.")
    assert (told.text, told.subjects, told.authorities) == ("A tune", ["music"], ["W"])
    assert [(r.how, r.word, r.sense) for r in told.references] == [("see", "பண்²", "3")]


def test_small_first_letters():
    assert [senses.lower(text) for text in ("Tree", "Viṣṇu", "South Indian coin", "South wind", "(with negative verb) Even a day")] == [
        "tree", "Viṣṇu", "South Indian coin", "south wind", "(with negative verb) even a day"]


# ------------------------------------------------------------------ cited texts


def test_citations():
    assert citations.cite("பெருங். உஞ்சைக். 53, 140.") == ("பெருங்.", "உஞ்சைக். 53, 140.")
    assert citations.cite("யாரோ. 5.")[0] is None
    # a commentary is younger than its text
    poem, notes = citations.cite("சிலப். 5, 32.")[0], citations.cite("சிலப். 5, 32, உரை.")[0]
    assert poem == "சிலப்." and notes not in (None, poem)
    assert citations.cited("Tree; ‹மரம். (திவா.) காடு (சிலப். 5, 32; குறள், 253)›") == [
        ("திவா.", ""), ("சிலப்.", "5, 32"), (citations.cite("குறள், 253")[0], "253")]


# ------------------------------------------------------------------ a small book


def small_book(*entries):
    raws = [extract.Raw(100, i, False, f"<hw>{word}</hw>, {text}") for i, (word, text) in enumerate(entries, 1)]
    lexicon = book.Book(book.read(raws, {}, {}))
    made = senses.Senses(lexicon)
    return lexicon, rows.Rows(lexicon, made, {a.place: link.Link() for a in lexicon.articles}).forms


def test_a_small_book():
    lexicon, lines = small_book(
        ("<tam>அக்கினி</tam> <t>akkiṉi</t>", "<i>n</i>. &lt; <i>agni</i>. 1. Fire; <tam>நெருப்பு.</tam> 2. Fire-god; <tam>அக்கினிதேவன்.</tam>"),
        ("<tam>அக்கினிக்கட்டு</tam> <t>akkiṉi-k-kaṭṭu</t>", "<i>n</i>. &lt; id. +. Art of preventing fire from burning; <tam>ஒரு வித்தை.</tam>"),
        ("<tam>அக்கினிகணம்</tam> <t>akkiṉi-kaṇam</t>", "<i>n</i>. &lt; <i>agni-kaṇa</i>. Spark of fire; <tam>தீப்பொறி.</tam>"),
        ("<tam>அக்கினிபாதை</tam> <t>akkiṉi-pātai</t>", "<i>n</i>. &lt; id. +. Affliction from fire. <i>Loc</i>."),
        ("<tam>அகம்</tam>¹ <t>akam</t>", "<i>n</i>. [T. K. <i>aga</i>.] 1. Inside; <tam>உள்.</tam> 2. House; <tam>வீடு.</tam>"),
        ("<tam>அகம்</tam> <t>akam</t>", "<i>n</i>. &lt; <i>agha</i>. Sin; <tam>பாவம்.</tam>"),
        ("<tam>அகத்தி</tam> <t>akatti</t>", "<i>n</i>. See <tam>அகம்¹</tam>, 2."),
        ("<tam>அகட்டு</tam>-<tam>தல்</tam> <t>akaṭṭu-</t>", "5 <i>v. tr</i>. Caus. of <tam>அகடு-</tam>. To widen; <tam>அகலவைத்தல்.</tam> (<smallcap>J</smallcap>.)"),
    )
    assert [line["Gloss"] for line in lines] == [
        "(1) fire; (2) fire-god", "art of preventing fire from burning", "spark of fire", "affliction from fire", "(1) inside; (2) house", "sin",
        "house", "to widen"]                                                            # akatti takes the second meaning of akam¹
    # "id." repeats the first member only, although the word before is derived from agni-kaṇa
    assert [line["Etymology"] for line in lines[1:4]] == [
        "<p>From Sanskrit <i>agni</i> + …</p>", "<p>From Sanskrit <i>agni-kaṇa</i>.</p>", "<p>From Sanskrit <i>agni</i> + …</p>"]
    assert lines[6]["Notes"] == "see <i>akam</i>¹"
    assert lines[5]["Source"] == "madras-tamil-lexicon[p. 100, s.v. akam²]" and lexicon.articles[5].repairs == ["number missing → 2"]
    assert lines[3]["Tags"] == "noun dialectal"
    assert lines[7]["Tags"] == "verb tr Tamil-class-3 weak dialect:Tamil:tamil-jaffna:Jaffna"


def test_a_repair_that_does_not_fit_stops_the_import():
    raws = [extract.Raw(1, 1, False, "<hw><tam>அகம்</tam> <t>akam</t></hw>, <i>n</i>. Horse, mare or house.")]
    fixed, = book.read(raws, {}, {(1, 1): [{"find": "mare", "replace": "stable"}]})
    assert fixed.text == ", _n_. Horse, stable or house." and fixed.repairs == ["mare → stable"]
    for find in ("cow", "or"):                                                          # absent, twice
        with pytest.raises(SystemExit):
            book.read(raws, {}, {(1, 1): [{"find": find, "replace": "x"}]})
    with pytest.raises(SystemExit):                                                     # an article that is not there
        book.read(raws, {}, {(9, 9): [{"find": "mare", "replace": "x"}]})


@pytest.mark.parametrize("head, noun", [
    (("aṭi-k-koḷ", "ளு", ""), "aṭi-k-koḷḷutal"), (("araḷ", "ளு", ""), "araḷutal"), (("kai-vā", "வரு", ""), "kai-varutal"), (("kaḷ", "", "கட்டல்"), "kaṭṭal"),
])
def test_verbal_nouns(head, noun):
    roman, glide, full = head
    article = book.Article(1, 1, False, "", "", parse.Headword(tamil.script(roman), roman, 0, "தல்", glide, full), [])
    assert rows.verbal_noun(article) == noun


# ------------------------------------------------------------------ comparing words


def test_members_of_compounds():
    assert book.parts("pal-l-iṭukki") == ["pal", "iṭukki"] and book.parts("akkiṉi-k-kaṭṭu") == ["akkiṉi", "kaṭṭu"]
    assert link.joined(["ēka", "anta"]) == "ēkānta"
    assert link.begins("kāla", "kālam") and link.begins("tulā", "tulai") and not link.begins("kāla", "kāvalam")


def test_spellings_that_are_alike():
    def article(roman):
        return book.Article(1, 1, False, "", "", parse.Headword(tamil.script(roman), roman), [])

    assert link.alike(article("vāruṇṭakam"), article("vāruṇṭam")) and not link.alike(article("kai-mārpu"), article("kai-viral"))
    assert link.loose("alaṃkāra") == link.loose("alaṅkāra") and link.loose("karman") == link.loose("karma")
    assert unicodedata.is_normalized("NFC", "".join(line["Form"] + line["Gloss"] for line in ROWS[:5000]))
