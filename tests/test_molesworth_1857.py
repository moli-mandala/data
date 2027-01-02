"""Molesworth, A Dictionary, Maráṭhí and English (2nd ed., 1857): source package tests."""

import csv
import gzip
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, by_word, turner_lists_it, with_later_links, without_persian_arabic_loans, without_version
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/molesworth_marathi_1857"
STEM = "20261231-molesworth-marathi"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
          "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
_PACKAGE, (importer, link, meaning, origin, parse, romanise) = _package_modules.load(
    PKG, "import_molesworth", "link", "meaning", "origin", "parse", "romanise")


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


def read_audit():
    with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as handle:
        return json.loads(next(handle)), [json.loads(line) for line in handle]


RAW = read(FORMS, header=False)
ROWS = [dict(zip(FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = without_version(without_persian_arabic_loans(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv")))
FORM_IDS = {key: mint_id(fingerprint({}, key), f"{STEM}-{i}", set()) for i, key in enumerate(BY_KEY)}
LINK_NOTES = {"", importer.ALSO, importer.FROM}
OWN = [link for link in SIDECAR if link["Notes"] in LINK_NOTES]
LATER = [link for link in SIDECAR if link["Notes"] not in LINK_NOTES]             # added afterwards
PARTS = r"molesworth1857:p(\d+):e(\d+)(?::word:(\d+))?(?::head:(\d+))?"


def key(place):
    """``61.34#2`` → the Entry_Key of the second headword of an article, ``533.65+1`` → of the first word explained inside one."""
    page, number, word, head = re.fullmatch(r"(\d+)\.(\d+)(?:\+(\d+))?(?:#(\d+))?", place).groups()
    return f"molesworth1857:p{page}:e{number}" + (f":word:{word}" if word else "") + (f":head:{head}" if head else "")


def row(place):
    return BY_KEY[key(place)]


# ------------------------------------------------------------------ the installed files


@pytest.fixture(scope="module")
def book():
    """What the importer reads out of the saved articles, before it looks for them in CDIAL."""
    entries, digest = importer.read_audit()
    return entries, digest, importer.readings(entries)


def test_the_importer_gives_the_installed_words_and_texts(book):
    entries, digest, (records, apart, _, _) = book
    assert len(entries) == 63788 and digest == read_audit()[0]["pages_sha256"]
    assert apart == {key("565.1"): "join: text of the article बनणें that DSAL files as a new headword"}
    made = [dict(zip(FIELDS, importer.as_csv(record, line))) for record in records for line in record.rows]
    assert len(made) == len(ROWS)
    for new, old in zip(made, ROWS):
        for name in ("Entry_Key", "Native", "Form", "Gloss", "Notes", "Source", "Etymology"):
            assert new[name] == old[name], (old["Entry_Key"], name)
    assert [(record.key, record.block) for record in records if importer.says_more(record)] == \
        [(text["Entry_Key"], text["Content"]) for text in TEXTS]


def test_counts():
    assert len(ROWS) == len(BY_KEY) == 83349 and {len(line) for line in RAW} == {15}
    kinds = Counter(" of ".join(re.findall("[a-z]+", name.split(":", 3)[-1])[::-1]) if name.count(":") > 2 else "first" for name in BY_KEY)
    assert kinds == {"first": 63787, "head": 18494, "word": 958, "head of word": 110}
    assert {name: sum(bool(line[name]) for line in ROWS) for name in FIELDS} == {
        "Language_ID": 83349, "Parameter_ID": 5728, "Form": 83349, "Gloss": 83349, "Native": 83349, "Phonemic": 0, "Notes": 222,
        "Source": 83349, "Cognateset": 0, "Etymology": 46682, "Entry_Key": 83349, "Variant_Of_Key": 17817, "Borrowed_From_Key": 3346,
        "Derivation_Parent_Keys": 10907, "Tags": 82161}


def test_every_article_is_accounted_for_once():
    header, audit = read_audit()
    assert header["source"] == "molesworth1857" and header["entries"] == len(audit) == 63788
    assert [line["key"] for line in audit if "rows" not in line] == [key("565.1")]
    assert sorted(line["key"] for item in audit for line in item.get("rows", [])) == sorted(BY_KEY)
    assert Counter(flag for item in audit for flag in item.get("flags", [])) == {"and compounds": 38}
    pages = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
    assert pages["page_count"] == len(pages["pages"]) == 920 and pages["permission"] == "permission via the SARVA project"
    assert {int(item["key"].split(":")[1][1:]) for item in audit} == set(range(1, 921))


def test_rows_cite_the_page_and_the_entry():
    for line in ROWS:
        page, number = re.fullmatch(PARTS, line["Entry_Key"]).groups()[:2]
        assert line["Source"] == f"molesworth1857[p. {page}, entry {number}]" and line["Language_ID"] == "M"


def test_the_bibliography_has_the_source():
    record = re.search(r"@book\{molesworth1857,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[1]
    assert "permission via the SARVA project" in record and "63,787 articles (83,349 rows" in record


def test_the_notes_give_the_present_numbers():
    notes = (PKG / "README.md").read_text(encoding="utf-8")
    tables = re.findall(r"^\| `(\w+\.csv)` \| ([\d,]+) \|", notes, re.M)
    assert len(tables) == 11
    for name, number in tables:
        assert int(number.replace(",", "")) == len(read(PKG / name)), name
    for text in ("**83,349**", "(43,884)", "10,907 words name", "8,209 one,\n2,698 several"):
        assert text in notes, text


# ------------------------------------------------------------------ columns


def test_meanings_are_clean():
    for line in ROWS:
        gloss = line["Gloss"]
        assert gloss and not re.search(r"[«»‹›⟦⟧{}<>|_\ufffd]|\s{2}|\s[,;:.)]|\(\s|[;,:(]$", gloss), (line["Entry_Key"], gloss)
        assert gloss.count("(") == gloss.count(")") and gloss.count('"') % 2 == 0, (line["Entry_Key"], gloss)
        assert not re.match(r"(?:an?|the) [a-z]+$|&c|(?:Ex|Pr)\.", gloss), (line["Entry_Key"], gloss)
        for text in (line["Notes"], line["Etymology"]):
            assert not re.search(r"[«»‹›⟦⟧{}<>|_]|\s{2}|\s[,;](?!\.)", text), (line["Entry_Key"], text)
        assert not re.search(r"(?:^|; )(?:\([a-z.]+\)|fig|lit|pop|etc\.?|cant|(?:weaver|potter)'s term|law-term|(?:jocos|contemptuous|reviling|ironical)ly)(?:$|;)",
                             gloss), (line["Entry_Key"], gloss)                                     # a label is no meaning
        if {"noun"} == set(line["Tags"].split()) & {"noun", "verb", "adj"} and not gloss.startswith(("to ", "with ", "(")):
            assert not re.search(r"; \(fig\.\) to ", gloss), (line["Entry_Key"], gloss)               # the meaning of a phrase
    # longer than the rule allows are only meanings that were written by hand
    assert max(len(line["Gloss"]) for line in ROWS) == 101 and sum(len(line["Gloss"]) > 80 for line in ROWS) == 50


def test_spellings():
    letters = Counter()
    for line in ROWS:
        assert re.fullmatch(r"[\u0900-\u0963\u0970-\u097f]+(?: [\u0900-\u0963\u0970-\u097f]+)*", line["Native"]), line["Entry_Key"]
        assert line["Form"] == unicodedata.normalize("NFC", line["Form"]) and line["Form"] == line["Form"].strip()
        letters.update(unicodedata.normalize("NFD", line["Form"]))
    assert set(letters) == set(" abcdeghijklmnoprstuvy" "\u0303\u0304\u0307\u0308\u0301\u0310\u0323\u0325\u1e25") - {"\u0310", "\u1e25"}


def test_tags_and_dialects_are_registered():
    dialects = {line["Tag"]: line for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS or tag in dialects or re.fullmatch(r"loan:[A-Z][a-z]+", tag), tag
    assert {tag.split(":")[2]: n for tag, n in used.items() if tag.startswith("dialect:")} == {
        "molesworth-konkan": 1706, "molesworth-rajapur": 978, "molesworth-wari": 249, "molesworth-north-desh": 19}
    assert {tag: n for tag, n in used.items() if tag.startswith("loan:")} == {
        "loan:Sanskrit": 18821, "loan:Persian": 2251, "loan:Arabic": 1556, "loan:Portuguese": 36, "loan:Kannada": 11,
        "loan:Turkish": 10, "loan:English": 1}


def test_the_build_reads_every_form():
    errors = io.StringIO()
    parsed, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert len(parsed) == len(ROWS) and not errors.getvalue()
    for node in parsed:
        line = BY_KEY[node.entry_key]
        assert set(node.tags.split()) == set(line["Tags"].split()) and node.native == line["Native"], node.entry_key
        assert not re.search("[cy]\u0307|j\u0308|\ufffd", unicodedata.normalize("NFD", node.form)), (node.entry_key, node.form)
    heard = {node.entry_key: unicodedata.normalize("NFC", node.form) for node in parsed}
    assert [heard[key(place)] for place in ("11.50#3", "651.2", "292.30", "187.30", "151.2", "329.7", "273.68#2")] == [
        "añjaḷī", "māher", "ʦõʦāviṇẽ", "kovsā", "kā̃ṭekaṇãg", "ʣʰapāṭā", "carit"]


@pytest.mark.parametrize("article, gloss, more", [
    ("A foot (of a bed, hill, field &c.)", "foot (of a bed, hill, field etc.)", False),
    ("A light or slighting term for the neck.", "neck (light or slighting term)", False),
    ("A house. Used also of a cage.", "house", True),
])
def test_a_text_is_kept_where_the_article_says_more(article, gloss, more):
    assert importer.says_more(SimpleNamespace(block=article, gloss=gloss)) is more


def test_texts_belong_to_first_headwords():
    assert len(TEXTS) == 43884 and list(TEXTS[0]) == ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
    for text in TEXTS:
        line = BY_KEY[text["Entry_Key"]]
        assert ":head:" not in text["Entry_Key"] and not text["Form_ID"] and (text["Kind"], text["Format"]) == ("definition", "text")
        page, number = map(int, re.match(PARTS, text["Entry_Key"]).groups()[:2])
        assert text["Source"] == line["Source"] and int(text["Position"]) == page * 1000 + number
        assert not re.search(r"[«»‹›⟦⟧_\ufffd]|</?\w|\s{2}", text["Content"]), text["Entry_Key"]
    assert sum("[sign]" in text["Content"] for text in TEXTS) == 16                       # signs of money and weight


# ------------------------------------------------------------------ relations and links


def test_relations_lead_to_other_rows_without_a_loop():
    for name, line in BY_KEY.items():
        main, parents = line["Variant_Of_Key"], [part for part in line["Derivation_Parent_Keys"].split("|") if part]
        assert not (main and (parents or line["Parameter_ID"] or line["Borrowed_From_Key"])), name
        assert not (parents and (line["Parameter_ID"] or line["Borrowed_From_Key"])), name
        assert len(parents) == len(set(parents)), name
        seen, front = set(), {*parents, *([main] if main else [])}
        while front:
            assert name not in front and all(part in BY_KEY for part in front), name
            seen |= front
            front = {part for one in front for part in [*BY_KEY[one]["Derivation_Parent_Keys"].split("|"), BY_KEY[one]["Variant_Of_Key"]]
                     if part} - seen


def test_a_loan_has_its_tag_and_an_inherited_word_has_none():
    """Molesworth's own mark on a word that Turner has as inherited stays in the etymology."""
    for name, line in BY_KEY.items():
        tags = line["Tags"].split()
        assert "loanword" in tags or not any(tag.startswith("loan:") for tag in tags), name
        if line["Borrowed_From_Key"]:
            assert re.fullmatch(r"id:\d+(?:[a-z]|-\d+)?", line["Borrowed_From_Key"]) and "loanword" in tags, name
        if line["Parameter_ID"]:
            assert re.fullmatch(r"\d+[a-z]?(?:-\d+)?", line["Parameter_ID"]) and "loanword" not in tags, name


def test_the_sidecar_names_the_rows_that_the_build_makes():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    of_id = {ident: name for name, ident in FORM_IDS.items()}
    ranks = {}
    for item in SIDECAR:
        line = BY_KEY[of_id[item["Form_ID"]]]
        assert turner_lists_it(item) or not (line["Variant_Of_Key"] or line["Parameter_ID"] or line["Borrowed_From_Key"]), item
    for item in OWN:
        line = BY_KEY[of_id[item["Form_ID"]]]
        assert not line["Derivation_Parent_Keys"], item
        assert item["Status"] == "accepted" and re.fullmatch(r"CDIAL(?:\[\d+[a-z]?\])?", item["Source"]), item
        assert (item["Kind"] == "borrowed") == ("loanword" in line["Tags"].split()), item
        ranks.setdefault(item["Form_ID"], []).append(int(item["Rank"]))
    assert Counter(map(tuple, ranks.values())) == {(1,): 62, (1, 2): 123, (1, 2, 3): 4}
    assert Counter(item["Kind"] for item in OWN) == {"reflex": 267, "borrowed": 53}
    assert sum(item["Etymon_ID"].startswith("f_") for item in OWN) == 49                    # loans on the word of the lender
    assert SIDECAR == OWN + LATER and not {item["Form_ID"] for item in OWN} & {item["Form_ID"] for item in LATER if not turner_lists_it(item)}


def test_links_added_later_stay(tmp_path, monkeypatch):
    """The importer writes its own links and keeps those that somebody adds for other words."""
    record = SimpleNamespace(rows=[SimpleNamespace(key=name, etyma=etyma, parameter="", donor="", variant_of=variant) for name, etyma, variant in (
        ("test:1", [("10021", "reflex")], ""), ("test:2", [], ""), ("test:3", [], "test:1"))])
    ids = importer.permanent_ids(record.rows, {row.key for row in record.rows})
    monkeypatch.setattr(importer, "LINKS_CSV", tmp_path / "sidecar.csv")
    added = [f"{ids['test:2']},55,reflex,1,accepted,CDIAL[55],the same word as Hindi āg,", f"{ids['test:3']},55,reflex,1,accepted,CDIAL[55],now a variant,",
             "f_old,55,reflex,1,accepted,CDIAL[55],,"]                               # the last one is an own link of an earlier run
    importer.LINKS_CSV.write_text("\n".join([",".join(SIDECAR[0]), *added]) + "\n", encoding="utf-8")
    assert importer.write_etymologies([record]) == 1
    assert [(link["Form_ID"], link["Etymon_ID"]) for link in read(importer.LINKS_CSV)] == [(ids["test:1"], "10021"), (ids["test:2"], "55")]


@pytest.mark.parametrize("place, expected", [
    # the learned word is a loan and its popular form the inherited word
    ("11.50", {"Native": "अंजलि", "Form": "añjali", "Borrowed_From_Key": "id:171", "Tags": "noun mf loanword loan:Sanskrit"}),
    ("11.50#3", {"Native": "अंजळी", "Form": "añjaḷī", "Parameter_ID": "171", "Variant_Of_Key": "", "Tags": "noun f colloquial"}),
    ("88.60", {"Form": "ucchvās", "Borrowed_From_Key": "id:1868", "Tags": "noun m loanword loan:Sanskrit"}),
    ("109.27", {"Form": "usās", "Parameter_ID": "1868", "Tags": "noun m poetic"}),
    ("61.34", {"Form": "ākul", "Borrowed_From_Key": "id:1012", "Tags": "adj loanword loan:Sanskrit formal"}),
    ("61.34#2", {"Form": "ākūḷ", "Variant_Of_Key": key("61.34"), "Tags": "adj loanword loan:Sanskrit colloquial"}),
    ("251.29", {"Native": "घंटाघोष", "Form": "ghaṇṭāghoṣ", "Tags": "noun m loanword loan:Sanskrit"}),
    ("23.64", {"Form": "adya", "Borrowed_From_Key": "id:242"}),
    ("97.72", {"Form": "up", "Borrowed_From_Key": "id:2136", "Tags": "loanword loan:Sanskrit formal prefix"}),
    # one word with च in both of its sounds
    ("273.65", {"Form": "ċarit", "Parameter_ID": "", "Borrowed_From_Key": "", "Tags": "noun n"}),
    ("273.68#2", {"Form": "carit", "Variant_Of_Key": key("273.68")}),
    # inherited, also where the book prints another vowel (माहर)
    ("62.23", {"Form": "āg", "Parameter_ID": "55"}),
    ("7.31", {"Native": "अगरूं", "Form": "agrū̃", "Parameter_ID": "62"}),
    ("184.30", {"Native": "कोतरीब", "Form": "kotrīb", "Parameter_ID": "3380-2"}),
    ("651.2", {"Native": "माहेर", "Form": "māher", "Parameter_ID": "10021", "Etymology": "मातृगृह (Sanskrit)"}),
    ("802.26#3", {"Native": "शेवळ", "Parameter_ID": "12493-2"}),
    ("584.62", {"Native": "बुजणें", "Parameter_ID": "9267-3"}),
    # Persian and Arabic; the derived word stands inside the article of its base
    ("533.65", {"Form": "polād", "Etymology": "پولاد or فولاد (Persian)", "Tags": "noun n loanword loan:Persian"}),
    ("533.65+1", {"Form": "polādī", "Gloss": "of steel", "Derivation_Parent_Keys": key("533.65"), "Tags": "adj"}),
    ("453.51", {"Form": "naśīb", "Variant_Of_Key": key("453.66")}),
    ("453.66", {"Form": "nasīb", "Etymology": "نصیب (Arabic)", "Tags": "noun n loanword loan:Arabic"}),
    ("213.37", {"Form": "khẽcar", "Borrowed_From_Key": "id:3765", "Tags": "noun n loanword loan:Persian"}),
    # a verb and the noun that is spelled like it
    ("441.30", {"Form": "dhuṇẽ", "Parameter_ID": "6833", "Tags": "verb tr"}),
    ("441.31", {"Form": "dhuṇẽ", "Parameter_ID": "", "Gloss": "article of clothing to be washed", "Tags": "noun n"}),
    # derived from one word, from two, and each headword from its own two
    ("292.30", {"Form": "ċõċāviṇẽ", "Etymology": "चोंच A beak.", "Derivation_Parent_Keys": key("292.23#2")}),
    ("504.44", {"Form": "pāṇutārā", "Derivation_Parent_Keys": f"{key('505.29')}|{key('92.65')}"}),
    ("339.34", {"Form": "ṭāḷkuṭyā", "Derivation_Parent_Keys": f"{key('339.32')}|{key('170.58')}"}),
    ("339.34#2", {"Form": "ṭāḷghāśā", "Derivation_Parent_Keys": f"{key('339.32')}|{key('260.19')}"}),
    ("25.1", {"Form": "adhā̃trī̃", "Derivation_Parent_Keys": f"{key('44.24')}|{key('19.43')}"}),
    # the first headword is in CDIAL, the second is named after another word
    ("696.22", {"Native": "रिकामटी", "Parameter_ID": "10728-2", "Derivation_Parent_Keys": ""}),
    ("696.22#2", {"Native": "रिकामणूक", "Derivation_Parent_Keys": key("696.29")}),
    # which of several articles is meant was decided by reading
    ("265.34", {"Native": "घोरंदर", "Derivation_Parent_Keys": key("265.30")}),
    ("570.53", {"Form": "bāī", "Native": "बाई"}),
    ("575.43", {"Form": "bāyā", "Variant_Of_Key": key("570.53"), "Tags": "noun f dialect:M:molesworth-rajapur:Rajapur"}),
    ("612.3", {"Derivation_Parent_Keys": key("607.21"), "Tags": "noun m dialect:M:molesworth-konkan:Konkan"}),
    ("663.28", {"Native": "मृगपति", "Gloss": "lion (poetical term)"}),
    # an article with several headwords that names several others: "मेजमान, मेजमानी See मेजबान & मेजबानी"
    ("664.43", {"Native": "मेजमान", "Variant_Of_Key": key("664.41")}),
    ("664.43#3", {"Native": "मेजमानी", "Variant_Of_Key": key("664.42#2"), "Tags": "noun f"}),
    ("792.6#3", {"Native": "शिलगाविणें", "Variant_Of_Key": key("792.1"), "Tags": "verb tr"}),
    ("65.28#10", {"Native": "आठवा", "Gloss": "see अठवा", "Variant_Of_Key": ""}),            # two articles have this headword
    ("370.2#3", {"Native": "तल्लाशी", "Gloss": "same as तलाशी", "Variant_Of_Key": ""}),
    # another spelling in an article of its own, and phrases that DSAL lists word by word
    ("535.18", {"Native": "पौबारा", "Variant_Of_Key": key("496.42")}),
    ("143.60", {"Form": "kavac ṭākṇẽ", "Gloss": "to cast off its skin", "Tags": "multiword-expression"}),
    ("519.79", {"Form": "adhī̃ piṭhobā mag viṭhobā"}),
    ("350.52#4", {"Native": "डबेंत आणणें", "Gloss": "to bring under obedience or subjection"}),
    ("246.27#3", {"Native": "गोंदवणें", "Variant_Of_Key": key("246.47#2"), "Tags": "verb intr"}),
    # words that the book misprints: the alphabet, the verb ending or the sense shows it
    ("381.28", {"Native": "तिल", "Borrowed_From_Key": "id:5827"}),
    ("677.20", {"Native": "युद्धांगण", "Form": "yuddhāṅgaṇ"}),
    ("450.35", {"Native": "नमणें", "Form": "namṇẽ"}),
    ("541.12", {"Native": "प्रशंसणें", "Gloss": "to praise, commend, extol", "Tags": "verb tr"}),
    # sound-imitating words, affixes
    ("179.79", {"Native": "केंकें", "Tags": "noun onomatopoeia"}),
    ("139.37", {"Native": "करी", "Tags": "noun m suffix"}),
])
def test_representative_rows(place, expected):
    line = row(place)
    assert {name: line[name] for name in expected} == expected


# ------------------------------------------------------------------ the text and its repairs


@pytest.mark.parametrize("place, wrong, right", [
    ("801.41", "3 (In courts of endorsing a letter", "3 (In courts of law &c.) An order or an answer written below or endorsing a letter"),     # skipped
    ("360.22", "exerton", "To make many efforts or great exertion; to try hard. ढीग घालणें-पाडणें-लावणें To make"),
    ("856.24", "addietus", "Præposteræ veneri addictus;"),
    ("688.1", "अस्ताई अंत्रा", "अस्ताई (राग): बहिरव, बिलावर,"),                                          # a table of the book
    ("73.69", "surprise.", "Interjections of pain, grief, great surprise &c. oh!"),                     # its end stood in the next article
])
def test_corrected_texts(place, wrong, right):
    text = next(text["Content"] for text in TEXTS if text["Entry_Key"] == key(place))
    assert right in text and (wrong is None or wrong not in text)


def test_a_correction_must_find_its_text():
    fixes = read(PKG / "corrections.csv")
    assert Counter(fix["Field"] for fix in fixes) == {"text": 803, "end": 37, "heads": 15, "join": 1}
    assert all(fix["Old"] != fix["New"] for fix in fixes if fix["Field"] != "join")
    with pytest.raises(SystemExit, match="is not once in"):
        importer.article_texts([(1, 1, ["क"], "One."), (1, 2, ["ख"], "Two.")],
                               {(1, 1): [{"Field": "end", "Old": "three", "New": "2"}]})


def test_the_end_of_an_article_is_put_back():
    texts = importer.article_texts([(1, 1, ["क"], "Loaded with sick"), (1, 2, ["ख"], "Two. ness")],
                                   {(1, 1): [{"Field": "end", "Old": "ness", "New": "2"}]})
    assert texts == {(1, 1): "Loaded with sick ness", (1, 2): "Two."}
    texts = importer.article_texts([(1, 1, ["क"], "Tied with a rope-"), (1, 2, ["ख"], "Pulling end. on both sides.")],
                                   {(1, 1): [{"Field": "end", "Old": "end.", "New": "2"}]})
    assert texts == {(1, 1): "Tied with a rope" + "end.", (1, 2): "Pulling on both sides."}


def test_decisions_name_articles_and_give_reasons():
    for name, reason in (("glosses.csv", "Reason"), ("references.csv", "Reason"), ("heads.csv", "Reason"), ("corrections.csv", "Evidence")):
        assert all(line[reason] for line in read(PKG / name)), name
    for name in ("glosses.csv", "references.csv", "heads.csv", "corrections.csv", "links.csv", "bases.csv", "sounds.csv", "inner.csv",
                 "spelling.csv"):
        for line in read(PKG / name):
            place = f"{line['Page']}.{line['Entry']}"
            assert key(place) in BY_KEY or place == "565.1", (name, place)
    convert = importer.converter()
    for line in read(PKG / "links.csv"):                                 # the word is the row's own form
        place = f"{line['Page']}.{line['Entry']}" + (f"#{line['Head']}" if line["Head"] not in ("", "1") else "")
        assert link.spelling(convert(row(place)["Form"])) == link.spelling(line["Word"]), line
        assert re.fullmatch(r"-|>?(?:\d+[a-z]?(?:-\d+[a-z]*)?|f_\w+)(?: >?(?:\d+[a-z]?(?:-\d+[a-z]*)?|f_\w+))*", line["Etymon"]), line


def test_the_samples_were_reviewed():
    review = read(PKG / "sample-review.csv")
    assert Counter(line["Seed"] for line in review) == dict.fromkeys(("1857", "4242", "31121857", "20261231", "1831", "10010"), 20)
    assert all(line["Entry_Key"] in BY_KEY for line in review)
    errors = [line for line in review if line["Material_Error"] != "no"]
    assert Counter(line["Seed"] for line in errors) == {"4242": 1, "31121857": 2, "20261231": 1} and all(line["Review_Note"] for line in errors)


# ------------------------------------------------------------------ parsing


def article(words, markup):
    return parse.read(1, 1, words.split(), parse.flat(markup))


@pytest.mark.parametrize("words, markup, heads", [
    # a popular form and another ending of it, with a gender of their own
    ("अंजलि", "<i>m f</i> (S) pop. <d>अंजल</d> or <d>ळी</d> <i>f</i> The cavity formed by the hands.",
     [("अंजलि", "", "noun mf"), ("अंजल", "popular", "noun f"), ("अंजळी", "or", "noun f")]),
    ("हणमंताचें शेपूट", "<i>n</i> A term.", [("हणमंताचें शेपूट", "", "noun n")]),         # a phrase
    ("कसाट", "or <d>ड</d> <i>n</i> A hide.", [("कसाट", "", ""), ("कसाड", "or", "noun n")]),          # the label serves both
])
def test_headwords(words, markup, heads):
    assert [(head.native, head.label, " ".join(head.tags)) for head in article(words, markup).heads] == heads


@pytest.mark.parametrize("words, markup, marks, brackets", [
    ("अंजलि", "<i>m f</i> (S) The cavity.", "(S)", []),
    ("सरवा", "<i>m</i> S C A piece of ground recently cleared.", "C", []),            # the southern Konkan
    ("उलथणें", "<i>m</i> P and Vulgar. (<d>उलथणें</d>) An answer.", "P", ["Vulgar.", "«उलथणें»"]),    # P before the meaning: provincial
    ("कमर", "<i>f</i> (<pa>کمر</pa> P) The loins.", "", ["‹کمر› P"]),                       # P after a word: Persian
])
def test_marks_before_the_meaning(words, markup, marks, brackets):
    found = article(words, markup)
    assert (" ".join(found.heads[0].marks), found.brackets) == (marks, brackets)


@pytest.mark.parametrize("label, tags", [
    ("v i", "verb intr"), ("v c & i", "verb tr intr"), ("m f", "noun mf"), ("n m", "noun mn"), ("a fem", "adj f"), ("ad", "adv"),
    ("pron int", "pron interr"), ("Poon", None),
])
def test_labels(label, tags):
    assert parse.grammar(label) == (tags and tags.split())


def test_words_that_the_book_shortens():
    assert parse.with_ending("उकलाउकल", "ली") == "उकलाउकली" and parse.with_ending("कसाट", "ड") == "कसाड"
    assert parse.split_heads(["सोय", "सोयकर"]) == ["सोय", "सोयकर"] and parse.split_heads(["अहाय", "अहाय"]) == ["अहाय अहाय"]
    assert parse.split_heads(["खांदकुहा", "दकुवा"]) == ["खांदकुहा", "खांदकुवा"]
    assert importer.expand_hyphens("डबेंत राहणें-येणें") == ["डबेंत राहणें", "डबेंत येणें"]
    assert importer.expand_hyphens("झट-दिशीं-दिन") == ["झटदिशीं", "झटदिन"]
    assert importer.expand_hyphens("अंग- वळण") == ["अंगवळण"]                      # a word divided at the end of a line


@pytest.mark.parametrize("one, other, same", [
    ("बाह्मण", "बामण", True), ("शिंप", "सिंप", True), ("पवबारा", "पौबारा", True), ("चणा", "चना", True), ("उडणें", "उडविणें", False)])
def test_spellings_of_one_word(one, other, same):
    assert parse.same_shape(one, other) is same


def test_senses_are_divided_at_the_numbers():
    assert parse.senses("A house. 2 fig. A family. 3 See 4 of them. 3 A box.") == ["A house.", "fig. A family.", "See 4 of them. 3 A box."]
    assert parse.senses("Of 2 sorts. 2 A plum, i. e. 3 of them.") == ["Of 2 sorts.", "A plum, i. e. 3 of them."]


# ------------------------------------------------------------------ origins


@pytest.mark.parametrize("bracket, text, tags, parents", [
    ("‹کمر› P", "کمر (Persian)", "loanword loan:Persian", ""),
    ("‹آخر› A End", "آخر (Arabic) End", "loanword loan:Arabic", ""),
    ("Port. Pão", None, "loanword loan:Portuguese", ""),
    ("Corr. of S «बाह्मण»", None, "", ""),                                          # a corruption is no loan of its own
    ("«अडणें» & «कित्ता»", "अडणें & कित्ता", "", "अडणें कित्ता"),
    ("From «खचणें»", "From खचणें", "", "खचणें"),
    ("Imit.", "Imitative", "onomatopoeia", ""),
    ("Vulgar.", "", "colloquial", ""), ("Poetry", "", "poetic", ""),
])
def test_remarks_on_the_origin(bracket, text, tags, parents):
    found = origin.read_bracket(bracket)
    assert (" ".join(found.tags), found.parents) == (tags, parents.split())
    assert text is None or found.text == text


def test_a_sanskrit_mark_is_on_the_headword_or_on_the_word_named():
    assert origin.read_bracket("S").learned and not origin.read_bracket("«उ» or «ऊ» S").learned
    assert origin.read_bracket("«उ» or «ऊ» S").sanskrit == ["ऊ"]
    assert origin.read_bracket("S «कम्» Water, & «अल» Adorning").learned and not origin.read_bracket("S «कम्» Water, & «अल» Adorning").parents


def test_the_words_of_a_bracket_are_shared_out():
    assert importer.share_out(["टाळकुट्या", "टाळघाशा"], ["टाळ", "कुटणें", "घासणें"]) == [["टाळ", "कुटणें"], ["टाळ", "घासणें"]]
    assert importer.grown("पोलादी", "पोलाद") and not importer.grown("खेळ", "खा")


# ------------------------------------------------------------------ meanings


@pytest.mark.parametrize("body, short", [
    ("A house. 2 fig. A family. 3 A box.", "house; (fig.) family; box"),
    # an abbreviated name is no end of a sentence, and one follows a bracket with "&c."
    ("Diabetes, D. mellitus. 2 A sweetmeat.", "diabetes, D. mellitus; sweetmeat"),
    # letters and examples go, and so does the field of use
    ("In grammar. The first person.", "first person"),
    ("To nod—as an elephant in walking. Ex. <d>हत्ती झुलतो</d>.", "to nod (as an elephant in walking)"),
    # one or two words keep what limits them, but not what the book says of a phrase
    ("Foot (of a bed, hill, field &c.) Ex. <d>पाईत</d>.", "foot (of a bed, hill, field etc.)"),
    ("To spit—a cat.", "to spit (of a cat)"),
    ("The tongue. <d>जि॰ चावणें</d> To bite the tongue (in rage).", "tongue"),
    ("A house or dwelling (of stone).", "house or dwelling"),
    # the thing comes before the tone of the word
    ("A light or slighting term for the neck.", "neck (light or slighting term)"),
    ("A contemptuous term for the throat: also for the nape of the neck. 2 A rope.", "throat; nape of the neck (contemptuous term); rope"),
    ("A name for the mango. 2 A general term of abuse.", "name for the mango; general term of abuse"),
    # a sense that only says where the word is used
    ("Chaff or husks. 2 It is used as the formation from it <d>भुसडा</d>. 3 Powder.", "chaff or husks; powder"),
    ("Dead, carrion. 2 Used by some interchangeably with <d>मळमळीत</d>.", "dead, carrion"),
    ("As if; as it were; seemingly.", "as if; as it were; seemingly"),
    ("It is not needed or wanted.", "it is not needed or wanted"),
])
def test_short_meanings(body, short):
    flat = parse.flat(body)
    assert meaning.gloss(flat, meaning.Names([flat])) == short


@pytest.mark.parametrize("place, gloss", [
    ("83.43", "diabetes, D. mellitus"),
    ("241.7", "centre of gravity"),                                       # "A new term. Centre of gravity."
    ("404.10", "in this (only in notes)"),                                # "In" names no field here
    ("83.23", "from (a certain date) to (a certain date)"),
    ("80.39#2", "to acknowledge defeat by or inferiority to"),            # each headword its own
    ("819.49#2", "huge, enormous (before names of objects); also in the senses of झपाटा"),
    ("533.65+1", "of steel"),
    ("664.43#3", "entertaining, feasting, receiving hospitably; hospitality, guest-rites"),
    ("599.30", "of a red-ochre color"),                                   # "Of a red-ochre color. Clothes of this color are …"
    ("906.31", "one who says no more than हूं however he be urged; jolthead, numskull, block"),
])
def test_meanings_that_the_book_words_otherwise(place, gloss):
    assert row(place)["Gloss"] == gloss


@pytest.mark.parametrize("body, kind, targets", [
    ("See <d>अडकिता</d>.", "see", ["अडकिता"]),
    ("Dim. of <d>घोडा</d>. A pony.", "derived", ["घोडा"]),
    ("A pony. See <d>घोडा</d>.", None, None),                             # an article with a meaning of its own
])
def test_references(body, kind, targets):
    found = meaning.reference(parse.flat(body))
    assert (found and found.kind, found and found.targets) == (kind, targets)


# ------------------------------------------------------------------ romanisation


@pytest.mark.parametrize("native, form", [
    ("करणें", "karṇẽ"), ("उकरडा", "ukarḍā"), ("पडखळण", "paḍkhaḷaṇ"), ("खडखडाट", "khaḍkhaḍāṭ"), ("बुडविणें", "buḍaviṇẽ"), ("चित्र", "citra"),
    ("चणा", "ċaṇā"), ("चिमणी", "cimṇī"), ("जाणें", "j̈āṇẽ"), ("जीभ", "jībh"),           # च and ज before a and before i
])
def test_romanisation(native, form):
    assert unicodedata.normalize("NFC", romanise.romanise(native)) == unicodedata.normalize("NFC", form)


def test_a_compound_is_read_in_its_parts():
    assert romanise.romanise("फुकटखोर") == "phukṭakhor" and romanise.romanise("फुकटखोर", seams={3}) == "phukaṭkhor"
    # a vowel letter inside a word begins a part, but not in अतएव
    assert romanise.romanise("आदळआपट", seams=romanise.hiatus("आदळआपट")) == "ādaḷāpaṭ" and not romanise.hiatus("अतएव")
    assert [row(place)["Form"] for place in ("68.67", "97.62", "143.60", "554.39#2", "198.74#2")] == [
        "ādaḷāpaṭ", "unhāḷūs", "kavac ṭākṇẽ", "phukaṭkhor", "kharokharī̃"]


def test_a_learned_word_keeps_its_vowels():
    assert romanise.romanise_learned("गणपति") == "gaṇapati" and romanise.romanise_learned("संगति") == "saṅgati"
    assert row("80.1")["Form"] == "iċchātatr̥pta"


# ------------------------------------------------------------------ finding a word in CDIAL


def test_words_are_compared_by_their_meaning():
    assert link.shares("to repent", "repentance") and not link.shares("to repent", "to cook")
    assert unicodedata.normalize("NFC", link.from_nagari("अंग")) == "aṅga"


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and the edges that start there."""
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the Git LFS files are not downloaded")
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["Source"].startswith("molesworth1857[") and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    with REGISTRY.open(encoding="utf-8", newline="") as handle:
        idents = {line["Source_Key"]: line["Form_ID"] for line in csv.DictReader(handle)
                  if line["Source_Key"].startswith("molesworth1857:") and line["Status"] == "active"}
    edges = {}
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in nodes:
                edges.setdefault(edge["Child_ID"], set()).add((edge["Kind"], edge["Parent_ID"]))
    return nodes, idents, edges


def test_every_row_survives_the_build(compiled):
    nodes, idents, _ = compiled
    assert set(idents) == set(BY_KEY) and set(idents.values()) == set(nodes)
    for name, line in BY_KEY.items():
        node = nodes[idents[name]]
        assert all(node[column] == line[column] for column in ("Language_ID", "Native", "Source")), name
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]), name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()) and "marked borrowing" not in node["Tags"], name


# Twelve words whose own link was corrected after the last build: the tables still have the old one.
AWAITING_REBUILD = {f"molesworth1857:{key}" for key in (
    "p105:e27", "p118:e33", "p193:e25", "p370:e25", "p453:e29", "p453:e45:head:3", "p475:e59", "p501:e18", "p593:e62", "p864:e19",
    "p867:e57", "p889:e58")}


def test_every_link_survives_the_build(compiled):
    _, idents, edges = compiled
    linked, later = {}, by_word(LATER)
    for item in OWN:
        linked.setdefault(item["Form_ID"], set()).add((item["Kind"], item["Etymon_ID"]))
    for name, line in BY_KEY.items():
        parents = [part for part in line["Derivation_Parent_Keys"].split("|") if part]
        expected = {("derived" if len(parents) == 1 else "component", idents[part]) for part in parents}
        if line["Variant_Of_Key"]:
            expected = {("variant", idents[line["Variant_Of_Key"]])}
        elif line["Parameter_ID"]:
            expected = {("reflex", line["Parameter_ID"])}
        elif line["Borrowed_From_Key"]:
            expected = {("borrowed", line["Borrowed_From_Key"].removeprefix("id:"))}
        expected = as_built(idents[name], expected | linked.get(idents[name], set()))
        assert edges.get(idents[name], set()) == with_later_links(expected, later[idents[name]]) or name in AWAITING_REBUILD, name
