"""Five vocabularies of Balochi (Dames 1881 and 1922, Barker and Mengal 1969, Mumtaz Ahmad 1985, Collett 1986): source package tests."""

import csv
import functools
import hashlib
import io
import itertools
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest

import _package_modules
import originals
from compiled import as_built
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/balochi_dsal"
STEM = "20270102-balochi-dsal"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
COPIES = Path(os.environ.get("DSAL_COPIES", ROOT.parent / "tmp/dsal"))
_PACKAGE, (barker, collett, dames, import_source, letters, mumtaz, tables) = _package_modules.load(
    PKG, "barker", "collett", "dames", "import_source", "letters", "mumtaz", "tables")
AI = "claude-opus-5-6"
BOOKS = {"barker": ("barker1969baluchi",), "mumtaz": ("mumtaz1985baluchi",), "collett": ("collett1986baluchi",), "dames": ("dames1922balochi", "dames1881balochi")}
DONORS = ["20261231-jukes-jatki", "20261231-mcgregor-hindi", "20261231-mewaram-sindhi", "20261231-raverty-pashto", "20261231-singh-panjabi",
          "20270101-steingass-persian"]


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


RAW = read(FORMS, header=False)
ROWS = [dict(zip(import_source.FORM_FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
AUDIT = [json.loads(line) for line in (PKG / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
COUNTS = MANIFEST["counts"]


def book(name):
    return name.split(":")[0]


def nfd(text):
    return unicodedata.normalize("NFD", text)


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


def kind(line):
    return ("variant" if line["Variant_Of_Key"] else "borrowed" if line["Borrowed_From_Key"] else
            "component" if len(parents(line)) > 1 else "derived" if parents(line) else "no link")


def main(name):
    """The word of which this is another form."""
    return BY_KEY[name]["Variant_Of_Key"] or name


@functools.cache
def same_words():
    """The groups of words of several books that are one word."""
    groups = defaultdict(list)
    for line in read(PKG / "same_words.csv"):
        groups[line["Group"]].append(line)
    return dict(groups)


# ------------------------------------------------------------------ the package


def test_the_importer_gives_the_installed_files():
    """Only where DSAL's pages are at hand; they are not redistributed."""
    if not originals.present(COPIES / "barker-baluchi/pages.tar.xz", "the import from DSAL's text"):
        return
    made = import_source.Import(COPIES)
    assert [made.line(row) for row in made.rows] == RAW
    assert json.loads(json.dumps(made.audit())) == AUDIT
    assert made.sample() == read(PKG / "sample.csv", header=False)[1:]
    assert json.loads(json.dumps(made.summary())) == COUNTS


def test_the_manifest_names_the_files_as_they_are():
    for part in ("made by hand", "made by the importer"):
        for name, digest in MANIFEST[part].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    assert {Path(name).name for name in MANIFEST["made by hand"]} == {path.name for path in PKG.glob("*.txt")} | {"same_words.csv"}


def test_the_manifest_names_the_originals():
    titles = MANIFEST["text"]["titles"]
    assert {title: copy["sha256 of pages.tar.xz"] for title, copy in titles.items()} == import_source.COPIES
    assert {copy["work"] for copy in titles.values()} == {work for works in BOOKS.values() for work in works}
    assert set(MANIFEST["scans"]) == set(BOOKS["dames"])


def test_counts():
    assert COUNTS["entries"] == {"barker": 2769, "mumtaz": 2085, "collett": 2452, "dames": 5952}
    assert COUNTS["rows"] == {"barker": 4046, "mumtaz": 2128, "collett": 2517, "dames": 3877} == dict(Counter(book(name) for name in BY_KEY))
    assert len(BY_KEY) == len(RAW) == 12568 and {len(line) for line in RAW} == {16}
    assert {name: dict(Counter(kind(line) for line in ROWS if book(line["Entry_Key"]) == name)) for name in BOOKS} == COUNTS["rows_by_link"]


def test_every_entry_has_its_rows():
    """What DSAL's text and the scans have is in the table, and nothing else is. One word is only a reference to a word that Dames does not list."""
    assert Counter(entry["book"] for entry in AUDIT) == {"barker1969baluchi": 2769, "mumtaz1985baluchi": 2085, "collett1986baluchi": 2452,
                                                        "dames1922balochi": 3406, "dames1881balochi": 2546}
    assert sum(entry.get("from") == "the scan" for entry in AUDIT) == COUNTS["entries_read_from_the_scans"] == 256
    assert [(entry["book"], entry["page"], entry["word"]) for entry in AUDIT if not entry["rows"]] == [("dames1881balochi", "60", "tak"), ("dames1922balochi", "23", "Tak")]
    assert {name for entry in AUDIT for name in entry["rows"]} == set(BY_KEY)
    for entry in AUDIT:
        for name in entry["rows"]:
            assert entry["book"] in BOOKS[book(name)] and entry["book"] in BY_KEY[name]["Source"] or "phrase" in entry or BY_KEY[name]["Source"], (entry, name)


def test_rows_are_complete():
    for line in ROWS:
        name = line["Entry_Key"]
        assert line["Language_ID"] == "Bal" and line["Form"] and line["Gloss"] and not line["Parameter_ID"], name
        assert re.fullmatch(r"(?:%s)\[p\. \d+\](?:;(?:%s)\[p\. \d+\])*" % (("|".join(BOOKS[book(name)]),) * 2), line["Source"]), (name, line["Source"])
        assert bool(line["Phonemic"]) == (book(name) in ("barker", "mumtaz")) and (not line["Native"] or book(name) == "mumtaz"), name
        assert re.fullmatch(r"(?:barker|mumtaz|collett|dames):[^\s\[\]()]+-\d+", name), name
        for text in (line["Gloss"], line["Notes"], line["Etymology"]):
            assert not re.search(r"[‹›⟨⟩<>�]|&\w+;|\s{2}|^[\s,;.]|\s$", text), (name, text)
            assert text.count("(") == text.count(")") and text.count("[") == text.count("]") and text.count('"') % 2 == 0, (name, text)


def test_the_sample_was_read_against_the_text():
    sample, review = read(PKG / "sample.csv"), read(PKG / "sample-review.csv")
    assert Counter(line["Book"] for line in sample) == dict.fromkeys(BOOKS, 20)
    assert [line["Entry_Key"] for line in sample] == [line["Entry_Key"] for line in review] and {line["Material_Error"] for line in review} == {"no"}
    for line in sample:
        found = BY_KEY[line["Entry_Key"]]
        assert all(found[column] == line[column] for column in ("Source", "Form", "Native", "Gloss", "Tags", "Etymology", "Notes", "Link_Source")), line


# ------------------------------------------------------------------ how an entry is read, on made-up ones

BARKER = [
    ("<t>bələd</t> N guide, leader. IX. 9.802", {"form": "bələd", "classes": ["n"], "gloss": "guide, leader"}),
    ("<t>kəššəg</t> V-I-/<t>kəšt</t>/ to pull, draw. IX. 9.802</p1> <p2>/<t>dəst kəššəg</t>/ to give up. X. 10.101",
     {"form": "kəššəg", "classes": ["verb"], "stems": ["kəšt"], "gloss": "to pull, draw", "phrases": [("dəst kəššəg", "to give up")]}),
    ("<t>mən</t> P I. I. 1.001", {"form": "mən", "classes": ["pron"], "gloss": "I"}),                    # the pronoun and the first lesson
    ("<t>lal</t> [also /<t>ləl</t>/] [Literary] A red. XV. 15.700 (3)", {"form": "lal", "also": ["ləl"], "classes": ["adj"], "gloss": "red", "remarks": ["Literary"]}),
    ("<t>gwdd</t> A last; end. [From Arabic.] II. 2.100", {"form": "gwdd", "classes": ["adj"], "gloss": "last; end", "remarks": ["From Arabic"]}),
    ("<t>tir</t>. See /<t>tyr</t>/.", {"form": "tir", "see": "tyr"}),
    ("<t>nazwr</t> In:</p1> <p2>/<t>nazwr buəg</t>/ to be pampered. III. 3.201", {"form": "nazwr", "only_in_phrase": True, "phrases": [("nazwr buəg", "to be pampered")]}),
    ("<t>brat</t> N bro- ther, brother-in- law. IV. 4.100", {"form": "brat", "classes": ["n"], "gloss": "brother, brother-in-law"}),      # broken at the ends of lines
    ("<t>myr</t> May you [sg.] die!", {"form": "myr", "gloss": "May you (sg.) die!"}),
]
MUMTAZ = [
    ("<hw><pa>دست</pa> <t>dəst</t></hw> <pos>n.</pos> <def>hand, arm </def></span>", {"form": "dəst", "native": "دست", "classes": ["n"], "gloss": "hand, arm"}),
    ("<hw><pa>کار</pa> <t>kar</t> <pa>کهار</pa> <t>khar</t></hw> <pos>n., adj.</pos> <def>work , task (also, karr and khər)</def></span>",
     {"form": "kar", "also": ["khar", "karr", "khər"], "native": "کار", "also_native": ["کهار"], "classes": ["n", "adj"], "gloss": "work, task"}),
    ("<hw><pa>سر</pa> <t>sər</t></hw> <pos>v.</pos> <def>to begin (<i>lit</i>. to put the head)</def></span>",
     {"form": "sər", "native": "سر", "classes": ["verb"], "gloss": "to begin", "remarks": ["literally to put the head"]}),
    ("<hw><pa>گٹر</pa> <t>gaRi</t></hw> <pos>n.</pos> <def>cart</def></span>", {"form": "gaRi", "native": "گڑ", "classes": ["n"], "gloss": "cart"}),      # typed as ṭ and r
]
COLLETT = [
    ("<hw>ārag, ārt (v)</hw> <i>to bring</i>", {"form": "ārag", "classes": ["verb"], "stems": ["ārt"], "gloss": "to bring"}),
    ("<hw>bām, bāmb (n)</hw> <i>roof</i>", {"form": "bām", "also": ["bāmb"], "classes": ["n"], "gloss": "roof"}),
    ("<hw>sāz, sāj kanag (v)</hw> <i>to make</i>", {"form": "sāz kanag", "also": ["sāj kanag"], "classes": ["verb"], "gloss": "to make"}),
    ("<hw>kas...na (pro)</hw> <i>nobody</i>", {"form": "kas na", "classes": ["pron"], "gloss": "nobody", "remarks": ["the rest of the clause stands between the two words"]}),
    ("<hw>dapā nayāyīt (net) (adv)</hw> <i>nearly said</i>", {"form": "dapā nayāyīt", "also": ["dapā net"], "classes": ["adv"], "gloss": "nearly said"}),
    ("<hw>gis (see ges)</hw>", {"form": "gis", "see": "ges"}),
]
DAMES = [
    ("1922", "<strong>Ramagh</strong> v. n., p. p. ramthā, to run, flee. P., ramīdan.",
     {"form": "Ramagh", "classes": ["verb", "intransitive"], "stems": ["ramthā"], "gloss": "to run, flee", "origin": [("", "P., ramīdan.")]}),
    ("1922", "<strong>Nokh</strong> s., new moon. P., nau. <p2>Nokh-rosh, the first day.</p2>",
     {"form": "Nokh", "classes": ["noun"], "gloss": "new moon", "origin": [("", "P., nau.")], "phrases": [("Nokh-rosh", "the first day")]}),
    ("1881", "<strong>ra<i>gh</i>úṭá</strong> or ragúṭá, a camel two years old. Si.",                    # the letters in italics are fricatives
     {"form": "raɣúṭá", "also": ["ragúṭá"], "gloss": "a camel two years old", "origin": [("", "Si.")]}),
    ("1922", "<strong>Chapoḵẖ</strong> adj., (P., chap) left; crooked. <curly><p2>Chapoḵẖ-dast,</p2> <p2>Chap-dast,</p2> <curlytext>left-handed.</curlytext></curly>",
     {"form": "Chapox", "classes": ["adjective"], "gloss": "left; crooked", "origin": [("", "P., chap")],
      "phrases": [("Chapox-dast", "left-handed"), ("Chap-dast", "left-handed")]}),                          # a brace: one explanation for two
    ("1922", "<strong>Gazī</strong> a shrub (T. articulata). S. gaja.", {"form": "Gazī", "gloss": "a shrub (T. articulata)", "origin": [("", "S. gaja.")]}),
    ("1922", "<strong>Ber</strong> a shrub, Z. nummularia.", {"form": "Ber", "gloss": "a shrub, Z. nummularia"}),                     # Ziziphus, not Zend
    ("1922", "<strong>Gwar</strong> breast, bosom. See Gwarā.", {"form": "Gwar", "gloss": "breast, bosom", "see": "Gwarā"}),
]


def found_in(entry):
    """The fields of an entry that hold something, a phrase as its form and meaning."""
    fields = {name: value for name, value in vars(entry).items() if value and name not in ("book", "page", "number", "text", "place")}
    return {**fields, "phrases": [(phrase.form, phrase.gloss) for phrase in entry.phrases]} if entry.phrases else fields


@pytest.mark.parametrize("text, expected", BARKER)
def test_an_entry_of_barker(text, expected):
    assert found_in(barker.parse("999", 1, f"<p1><pa></pa> {text}{'</p2>' if '<p2>' in text else '</p1>'}")) == expected


@pytest.mark.parametrize("text, expected", MUMTAZ)
def test_an_entry_of_mumtaz_ahmad(text, expected):
    assert found_in(mumtaz.parse("999", 1, text)) == expected


@pytest.mark.parametrize("text, expected", COLLETT)
def test_an_entry_of_collett(text, expected):
    assert found_in(collett.parse("999", 1, f'<span class="new_p"> {text}</span>')) == expected


@pytest.mark.parametrize("edition, text, expected", DAMES)
def test_an_entry_of_dames(edition, text, expected):
    assert found_in(dames.read(edition, "999", 1, text)) == expected


# ------------------------------------------------------------------ words of the books: key | form | meaning | tags | link | who stands behind it | origin | remarks

EXAMPLES = """
# the source word of a loan stands in the dictionary of its language
barker:kahr-1 | ka(h)r | violence, turbulence, vehemence; violent, turbulent, tyrannical, … | noun adj RAK | < steingass1892:p0996:e014 | claude-opus-5-6 |  | see also ka(h)ār
mumtaz:ʻyšq-1 | ʻyšq | love, romantic affection | noun RAK | < steingass1892:p0850:e019 | claude-opus-5-6
collett:mez-1 | mez | table | noun KEC | < steingass1892:p1361:e043 | claude-opus-5-6
dames:phīl-1 | phīl | elephant | EHB | < steingass1892:p0269:e016 | claude-opus-5-6
collett:gāṛī-1 | gāṛī | car, train, vehicle | noun KEC | < mcgregor:p263:e1 | claude-opus-5-6
dames:bānī-1 | bānī | a maid-servant | EHB | < mewaram1910:p62:e7:inflection:1 | claude-opus-5-6
collett:iskūl-1 | iskūl | school | noun KEC | < id:loan-munda-en-school | claude-opus-5-6
barker:moTəl-1 | moTəl | car, automobile | noun RAK | < id:n840 | claude-opus-5-6
# words that Persian gave although Balochi has inherited ones like them: their sounds tell
barker:sal-1 | sal | year | noun RAK | < steingass1892:p0642:e022 | dames1922balochi;claude-opus-5-6
barker:mahi-1 | ma(h)i | fish | noun RAK | < steingass1892:p1147:e002:homonym:2b | dames1922balochi;claude-opus-5-6
barker:mərd-1 | mərd | man | noun RAK | < steingass1892:p1212:e001 | dames1881balochi;claude-opus-5-6
mumtaz:pənj-1 | pənj | five | num RAK | < steingass1892:p0256:e034 | claude-opus-5-6
mumtaz:həft-1 | həft | seven | num RAK | < steingass1892:p1502:e003 | claude-opus-5-6
mumtaz:šax-1 | šax | branch, bough | noun RAK | < steingass1892:p0721:e001 | claude-opus-5-6
collett:khwār-1 | khwār | poor | adj KEC | < steingass1892:p0479:e039 | claude-opus-5-6
# inherited words are no loans, whatever Persian or Sindhi word resembles them
dames:phanch-1 | phanch | five | EHB |  |  | Persian panj
dames:burz-1 | burz | high, upper, lofty | adj EHB |  |  | Persian
dames:haθ-1 | haθ | the wild olive (Olea cuspidata) | EHB |  |  | Persian zaitūn
dames:āf-1 | āf | water | EHB |  |  | Persian āb; Avestan āfs
dames:phīr-1 | phīr | an old man; (adjective) old | noun EHB |  |  | Persian pīr
barker:kar-1 | kar | work, task, job | noun RAK
barker:var-2 | var | troubled, unfortunate, indigent, poor (person) | noun adj RAK
mumtaz:var-2 | var | troubled, unfortunate, indigent, poor (person) | noun adj RAK
collett:wār-1 | wār | poor man | noun KEC
barker:tənk-1 | tənk | narrow, tight, annoyed; (horse) girth | adj noun RAK
collett:barot-1 | barot | moustache | noun KEC
collett:meh-1 | meh | nail (builders') | noun KEC
collett:bakshag-1 | bakshag | to forgive, relieve of obligation | verb KEC |  |  |  | past stem bakśit
mumtaz:azman-1 | azman | sky, heavens | noun RAK
mumtaz:šah-1 | šah | branch, bough | noun RAK
mumtaz:həpt-1 | həpt | seven | num RAK
# an abbreviation before a word is a language; a word spelled like one is none
dames:sīnd-1 | sīnd | hissing | EHB | < mewaram1910:p354:e28 | dames1922balochi;claude-opus-5-6 | Sindhi sindh "whistling"
dames:shakhal-1 | shakhal | tamarisk sugar | EHB | < steingass1892:p0752:e002 | dames1922balochi;claude-opus-5-6 | Persian shakar | the manna produced in the hot weather on Tamarix articulata and Tamarix …
dames:gīθ-gaz-1 | gīθ-gaz | a kind of tamarisk (Tamarix articulata) | compound EHB | + dames:gaz-1 | dames1922balochi
dames:namak-harām-1 | namak-harām | traitor | compound EHB | < steingass1892:p1427:e002 | dames1922balochi;claude-opus-5-6 | Persian
dames:malkamīθ-1 | malkamīθ | the angel of death | EHB | + dames:malx-1 | dames1922balochi;claude-opus-5-6 | Arabic maliku'l-māut
# two words that look alike, one in each book, do not share an origin
barker:paRo-1 | paRo | subdivision of a sub-tribe (ṭakkar) | noun RAK | < mewaram1910:p125:e14 | claude-opus-5-6 |  | also pallī
dames:phallī-1 | phallī | section of a tribe | EHB
dames:ghal-1 | ghal | a band, a raiding party, raid | EHB | < mewaram1910:p492:e13 | dames1922balochi;claude-opus-5-6 | Sindhi ghali
dames:gal-2 | gal | a number, quantity | EHB |  |  |  | used in composition to form nouns of quantity
mumtaz:gəl-1 | gəl | (political) party, group | noun RAK
barker:əsil-1 | əsil | real, pure, pure-bred | adj RAK | < steingass1892:p0070:e003 | claude-opus-5-6
dames:asul-1 | asul | original | EHB | < steingass1892:p0069:e019 | dames1922balochi;claude-opus-5-6 | Arabic اصل
mumtaz:dyh-1 | dyh | village, countryside | noun RAK | < steingass1892:p0547:e048:word:5 | claude-opus-5-6
dames:deh-1 | deh | country, land, tract, territory | EHB | < mewaram1910:p271:e2 | dames1922balochi;claude-opus-5-6 | Sindhi ḍehu; Persian deh; Avestan daṅha; Sanskrit desa
# of two words that are spelled alike the one that the meaning names
barker:hərdw-1 | (h)ərdw | both | adj RAK | + barker:hər-2 barker:dw-1 | barker1969baluchi;claude-opus-5-6
barker:čap_buəg-1 | čap buəg | to be printed | verb RAK multiword-expression | + barker:čap-2 barker:buəg-1 | barker1969baluchi;claude-opus-5-6
barker:bar_kənəg-1 | bar kənəg | to load | verb RAK multiword-expression | + barker:bar-2 barker:kənəg-1 | barker1969baluchi;claude-opus-5-6
barker:bar_gyrəg-1 | bar gyrəg | to take part | verb RAK multiword-expression | + barker:bar-3 barker:gyrəg-1 | barker1969baluchi;claude-opus-5-6
barker:ser_kənəg-1 | ser kənəg | to eat one's fill | verb RAK multiword-expression | + barker:ser-2 barker:kənəg-1 | barker1969baluchi;claude-opus-5-6
collett:har_bar-1 | har bar | each time, on every occasion | adv KEC multiword-expression | + collett:har-2 collett:bar-2 | collett1986baluchi;claude-opus-5-6
collett:pur_būag-1 | pur būag | to be filled | verb KEC multiword-expression | + collett:pur-2 collett:būag-1 | collett1986baluchi;claude-opus-5-6
dames:goristān-1 | goristān | tomb | EHB | + dames:gor-2 | dames1922balochi;claude-opus-5-6
dames:syāh-gwar-1 | syāh-gwar | the black partridge or francolin | compound EHB | + dames:syāh-1 dames:gwar-3 | dames1922balochi;claude-opus-5-6 |  | literally "black breast"
mumtaz:maldar-1 | maldar | livestock-owning; livestock owner | noun adj RAK | + mumtaz:mal-2 barker:darəg-1 | mumtaz1985baluchi;claude-opus-5-6
mumtaz:šahdəg-1 | šahdəg | highway | noun RAK | + mumtaz:šah-2 mumtaz:dəg-1 | mumtaz1985baluchi;claude-opus-5-6
mumtaz:bekar-1 | bekar | useless, futile, invalid, meaningless, unemployed, unemployed person | noun adj adv RAK | + barker:kar-1 | mumtaz1985baluchi;claude-opus-5-6
dames:maṭ-1 | maṭ | equal | EHB | < mewaram1910:p533:e11b | dames1922balochi;claude-opus-5-6 | Sindhi maṭu
dames:maṭ-2 | maṭ | a water-pot, ghaṛā | EHB | < mewaram1910:p533:e11 | claude-opus-5-6
dames:gaz-1 | gaz | the tamarisk | noun EHB
dames:gaz-2 | gaz | a yard | EHB | < steingass1892:p1087:e036:homonym:1b | claude-opus-5-6
barker:mən-1 | mən | maund, a measure weighing approximately eighty pounds (= forty seers) | noun RAK | < steingass1892:p1316:e038:homonym:1b | claude-opus-5-6
# phrases and compounds lead to their members, also where a member has a form of its own there
barker:abad_kənəg-1 | abad kənəg | to populate, inhabit | verb RAK multiword-expression | + barker:abad-1 barker:kənəg-1 | barker1969baluchi;claude-opus-5-6
collett:hich_kas_na-1 | hich kas na | nobody, no one | pron KEC multiword-expression | + collett:hich-1 collett:kas-1 collett:na-1 | collett1986baluchi;claude-opus-5-6 |  | the rest of the clause stands before the last word
collett:dapā_nayāyīt-1 | dapā nayāyīt | on the tip of the tongue | adv KEC multiword-expression | + collett:dap-1 collett:āyag-1 | collett1986baluchi;claude-opus-5-6
mumtaz:kytab_ləkhox-1 | kytab ləkhox | calligrapher; writer | noun EHB multiword-expression | + mumtaz:kytab-1 mumtaz:lykkəg-1 | mumtaz1985baluchi;claude-opus-5-6 |  | an eastern form by its sounds; the book does not name the dialect
mumtaz:mas-w-pyss-1 | mas-w-pyss | mother-and-father, parents | noun RAK compound | + mumtaz:mas-1 barker:pyss-1 | mumtaz1985baluchi;claude-opus-5-6
dames:zhinga_khanaɣ-1 | zhinga khanaɣ | erect the tail (of a horse), to spread out | multiword-expression EHB | + dames:zhing-1 dames:khanaɣ-1 | dames1922balochi;claude-opus-5-6
barker:mã_gvačyni-1 | mã gvačyni | in reality, truly | adv RAK multiword-expression | + barker:mən-3 barker:gvačyni-1 | barker1969baluchi;claude-opus-5-6
dames:yak_āptiyā-1 | yak āptiyā | one another | multiword-expression EHB | + dames:yak-1 dames:āptiyā-1 | dames1922balochi |  | for yakā-pʰiθiyā
dames:ḍomb-khushtaɣ-1 | ḍomb-khushtaɣ | mirage | compound EHB | + dames:ḍomb-1 dames:khushaɣ-1 | dames1922balochi;claude-opus-5-6 |  | connected with a legend of a minstrel's death
# a loan whose noun has no row of its own
collett:āros_kanag-1 | āros kanag | to marry | verb KEC multiword-expression | < steingass1892:p0845:e026 | claude-opus-5-6
collett:āroz_kanag-1 | āroz kanag | to marry | verb KEC multiword-expression | = collett:āros_kanag-1 | collett1986baluchi
collett:tilifon_kanag-1 | tilifon kanag | to make a telephone call, telephone | verb KEC multiword-expression | < id:loan-munda-en-telephone | claude-opus-5-6
# formed words lead to the word of their own book, where it has the word
collett:chārda-1 | chārda | fourteen | num KEC | + collett:chār-1 collett:dā-1 | collett1986baluchi;claude-opus-5-6
mumtaz:həftad-w-nəw-1 | həftad-w-nəw | seventy-nine | num RAK compound | + mumtaz:həftad-1 mumtaz:nw-1 | mumtaz1985baluchi;claude-opus-5-6
dames:charpī-1 | charpī | fat, grease | noun EHB | + dames:charp-1 | dames1922balochi;claude-opus-5-6
barker:takdem-1 | takdem | page | noun RAK | + barker:tak-1 barker:dem-1 | barker1969baluchi;claude-opus-5-6
mumtaz:kytabjah-1 | kytabjah | library | noun RAK | + mumtaz:kytab-1 | mumtaz1985baluchi;claude-opus-5-6
barker:zəgəl-1 | zəgəl | herd of goat-kids | noun RAK | + dames:zah-1 barker:gəl-1 | barker1969baluchi;claude-opus-5-6
mumtaz:haDal-1 | haDal | skeleton | noun RAK | + mumtaz:həDD-1 | mumtaz1985baluchi;claude-opus-5-6
collett:chapokānī-1 | chapokānī | back to front | adv KEC | + collett:chap-1 | collett1986baluchi;claude-opus-5-6
dames:masarā-1 | masarā | in front | EHB | + dames:sar-2 | dames1922balochi;claude-opus-5-6
# second forms of a word
mumtaz:zamaθ-1 | zamaθ | son-in-law | noun EHB | = mumtaz:zamat-1 | mumtaz1985baluchi |  | printed "zamas̤"; an eastern form by its sounds; the book does not name …
mumtaz:ləGəθ-1 | ləGəθ | leg | noun EHB | = mumtaz:ləgət-1 | mumtaz1985baluchi |  | printed "ləGəs̤"; an eastern form by its sounds; the book does not name …
collett:dapā_net-1 | dapā net | on the tip of the tongue | adv KEC multiword-expression | = collett:dapā_nayāyīt-1 | collett1986baluchi
collett:aga-1 | aga | if | conj KEC | = collett:agar-1 | collett1986baluchi
barker:api-jəhaz-1 | api-jə(h)az | ship, boat | noun RAK compound | = barker:api-jaz-1 | barker1969baluchi
dames:ishtha-1 | ishtha | left, abandoned | EHB | = dames:ishta-1 | dames1881balochi
dames:tobī-1 | tobī | a dive | EHB | < mewaram1910:p108:e24:derived:3 | dames1922balochi;claude-opus-5-6
dames:ṭobī-1 | ṭobī | dive | EHB | = dames:tobī-1 | dames1922balochi | Sindhi ṭubī
# words that DSAL's text of Dames lacks
dames:bāzū-1 | bāzū | limb | EHB | < steingass1892:p0145:e055 | dames1922balochi;claude-opus-5-6 | Persian
dames:jhuṭū_deaɣ-1 | jhuṭū deaɣ | to rock (a cradle) | multiword-expression verb EHB | + dames:jhūtaɣ-1 | dames1922balochi;claude-opus-5-6
dames:zī-1 | zī | yesterday | EHB |  |  | Persian dī-rūz
dames:muchī-1 | muchī | assembly | EHB | + dames:muchh-1 | dames1922balochi;claude-opus-5-6
dames:āditwār-1 | āditwār | Sunday | EHB | < mewaram1910:p11:e7:variant:1 | dames1922balochi;claude-opus-5-6 | Sindhi; Panjabi
dames:kubbav-1 | kubbav | a domed building | EHB | = dames:kubba-1 | dames1922balochi
dames:tāk-khafaɣ-1 | tāk-khafaɣ | to flinch, shy (of a horse) | compound verb EHB
# slips of the typing, and commas that one of two editions has lost
dames:phīɣ-1 | phīɣ | fat, grease | EHB |  |  | Persian pīh
dames:khoprā-1 | khoprā | Withania coagulans, used for curdling milk | EHB | = dames:khofaren-1 | dames1922balochi
dames:thaf-1 | thaf | fever, heat | EHB |  |  | Persian tap
# dialects
barker:dir-panD-1 | dir-panD | far-stretched, extended, outstretched | adj MAK compound | + dames:dīr-1 | barker1969baluchi;claude-opus-5-6 |  | Rakhshani dūr-pānḍ
barker:gvərm-1 | gvərm | tide | noun MAK |  |  |  | in the Rakhshani area used for "pool (in a dry riverbed)"
mumtaz:afogoaθ-1 | afogoaθ | weather | noun EHB | + mumtaz:af-1 dames:gwāθ-1 | mumtaz1985baluchi;claude-opus-5-6 |  | printed "afogoas̤"; an eastern form by its sounds; the book does not …
mumtaz:chaθ-1 | chaθ | spring, fount | noun EHB |  |  |  | printed "chas̤"; an eastern form by its sounds; the book does not name …
"""


def relation(line):
    """The link of a row: < the source word, = the main form, + the words it is made of."""
    return (f"< {line['Borrowed_From_Key']}" if line["Borrowed_From_Key"] else f"= {line['Variant_Of_Key']}" if line["Variant_Of_Key"] else
            " ".join(["+", *parents(line)]) if parents(line) else "")


def begins(text, given):
    """Long texts are cut at a word, with … in place of the rest."""
    return text.startswith(given[:-1]) if given.endswith(" …") else text == given


def blocks(text):
    """The parts of a table in this file, by their titles."""
    lines = text.strip().splitlines()
    for title, group in itertools.groupby(lines, key=lambda line, seen=[""]: seen.__setitem__(0, line) or seen[0] if line.startswith("# ") else seen[0]):
        yield title[2:], [line for line in group if line and not line.startswith("# ")]


@pytest.mark.parametrize("title, lines", blocks(EXAMPLES), ids=lambda value: value if isinstance(value, str) else "")
def test_words_of_the_books(title, lines):
    for line in lines:
        name, form, meaning, tags, link, who, origin, remarks = [part.strip() for part in (line + " |" * 8).split("|")[:8]]
        found = BY_KEY[name]
        short = re.sub(r"dialect:Bal:(\w+):\S+", r"\1", found["Tags"])
        assert (found["Form"], short, relation(found), found["Link_Source"], found["Etymology"]) == (form, tags, link, who, origin), line
        assert begins(found["Gloss"], meaning) and begins(found["Notes"], remarks), (line, found["Gloss"], found["Notes"])


# ------------------------------------------------------------------ links


def test_a_row_has_one_kind_of_link_and_says_who_stands_behind_it():
    for line in ROWS:
        name, who = line["Entry_Key"], line["Link_Source"]
        assert sum(map(bool, (line["Variant_Of_Key"], line["Borrowed_From_Key"], parents(line)))) == bool(who), name
        works = [work for work in who.split(";") if work != AI]
        if line["Borrowed_From_Key"]:                       # no book names the entry of another dictionary: Claude found it, often from a language that a book names
            assert AI in who.split(";") and len(works) < 2 and set(works) <= {*BOOKS[book(name)], *BOOKS["dames"]}, name
        elif who:
            assert len(works) == 1 and works[0] in BOOKS[book(name)] and works[0] in line["Source"], name


def test_dames_stands_behind_a_loan_only_where_he_names_a_language():
    """He, or one of the words that are the same word; the other loans are Claude's alone."""
    group_of = {line["Entry_Key"]: group for group in same_words().values() for line in group}
    forms_of = defaultdict(list)
    for line in ROWS:
        forms_of[main(line["Entry_Key"])].append(line)
    for line in ROWS:
        if line["Borrowed_From_Key"] and line["Link_Source"].startswith("dames"):
            same = {line["Entry_Key"], *(other["Entry_Key"] for other in group_of.get(line["Entry_Key"], []))}
            assert any(form["Etymology"] for name in same if book(name) == "dames" for form in forms_of[main(name)]), line["Entry_Key"]
        if line["Borrowed_From_Key"] and line["Link_Source"].startswith("barker"):
            assert line["Etymology"], line["Entry_Key"]


def test_links_lead_to_words_of_the_file_and_not_in_a_circle():
    above = {name: [*parents(line), *filter(None, [line["Variant_Of_Key"]])] for name, line in BY_KEY.items()}
    assert {other for others in above.values() for other in others} <= set(BY_KEY)
    assert all(not BY_KEY[line["Variant_Of_Key"]]["Variant_Of_Key"] for line in ROWS if line["Variant_Of_Key"])
    done = set()

    def climb(name, below):
        assert name not in below, (*below, name)
        if name not in done:
            for other in above[name]:
                climb(other, (*below, name))
            done.add(name)
    for name in above:
        climb(name, ())


def test_another_form_belongs_to_the_same_book_and_dialect():
    """The other books have rows of their own, which same_words.csv puts beside each other."""
    eastern = "dialect:Bal:EHB:"
    for line in ROWS:
        if line["Variant_Of_Key"]:
            of = BY_KEY[line["Variant_Of_Key"]]
            assert book(line["Entry_Key"]) == book(of["Entry_Key"]), line["Entry_Key"]
            assert (eastern in line["Tags"]) == (eastern in of["Tags"]) or book(line["Entry_Key"]) in ("mumtaz", "barker"), line["Entry_Key"]


def donors():
    """Entry keys of the dictionaries, and names of the records, that the loans lead to."""
    words = {line[10] for name in DONORS for line in read(ROOT / f"data/other/forms/{name}.csv", header=False) if len(line) > 10 and line[10]}
    records = {f"id:{line[0]}" for path in (ROOT / "data/other/params").glob("*.csv") for line in read(path, header=False) if line}
    return words | records


def test_every_source_word_is_there():
    missing = {line["Borrowed_From_Key"] for line in ROWS if line["Borrowed_From_Key"]} - donors()
    assert not missing


def test_one_word_has_one_origin_in_all_books():
    """Where the books differ, one has the inherited word and another the Persian or Sindhi one, or two words of one origin came by different ways."""
    apart = {"barker:asman-1", "barker:gaRi-1", "barker:həpt-1", "barker:jvan-1", "barker:kar-1", "barker:luč-1", "barker:myan-1", "barker:pənč-1", "barker:pir-1",
             "barker:sələ-1", "barker:sərd-1", "barker:tam-1", "barker:təmbak-1", "barker:tənk-1", "barker:twrš-1", "barker:var-2", "mumtaz:ẓymməvar-1",
             "mumtaz:šax-1", "mumtaz:mazəg-1", "barker:əsil-1", "barker:Dyh-1"}
    found = set()
    for group in same_words().values():
        names = [main(line["Entry_Key"]) for line in group]
        if len({BY_KEY[name]["Borrowed_From_Key"] for name in names if not parents(BY_KEY[name])}) > 1:
            found.add(group[0]["Entry_Key"])
    assert found == apart


def test_same_words_stand_in_two_books():
    seen = Counter()
    for number, group in same_words().items():
        assert len({book(line["Entry_Key"]) for line in group}) > 1, number
        for line in group:
            row = BY_KEY[line["Entry_Key"]]
            assert nfd(row["Form"]) == nfd(line["Form"].replace("[", "(").replace("]", ")")), line
            seen[line["Entry_Key"]] += 1
    assert len(same_words()) == 1849 and len(seen) == sum(seen.values()) == 4895


# ------------------------------------------------------------------ dialects, tags and letters


def test_dialects_and_tags_are_registered():
    dialects_of_all = read(ROOT / "cldf/dialects.csv")
    codes = Counter(line["Source_Language_ID"] for line in dialects_of_all)
    known = {line["Tag"] for line in dialects_of_all if line["Language_ID"] == "Bal"}
    usual = {"barker": {"RAK", "MAK", "EHB"}, "mumtaz": {"RAK", "EHB"}, "collett": {"KEC", "PAN"}, "dames": {"EHB"}}
    for line in ROWS:
        tags = line["Tags"].split()
        dialects = [tag for tag in tags if tag.startswith("dialect:")]
        assert dialects and {tag.split(":")[2] for tag in dialects} <= usual[book(line["Entry_Key"])], line["Entry_Key"]
        assert set(dialects) <= known and len(tags) == len(set(tags)), line["Entry_Key"]
        assert all(tag in GRAMMATICAL_TAGS or tag in GENDER_TAGS for tag in tags if tag not in dialects), (line["Entry_Key"], tags)
    assert all(codes[code] == 1 for code in ("RAK", "MAK", "EHB", "KEC", "PAN"))            # a code that stands twice would move words to another language


def test_eastern_words_of_mumtaz_ahmad_say_why_they_are_called_so():
    note = "an eastern form by its sounds; the book does not name the dialect"
    eastern = [line for line in ROWS if book(line["Entry_Key"]) == "mumtaz" and ":EHB:" in line["Tags"]]
    assert len(eastern) == 227 == sum(note in line["Notes"] for line in ROWS)


@functools.cache
def converted():
    """Entry key → the form as the build writes it."""
    errors = io.StringIO()
    rows, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert not errors.getvalue()
    return {row.entry_key: row.form for row in rows}


@pytest.mark.parametrize("name, house", [
    ("barker:hərdw-1", "(h)ardu"), ("barker:gvačyni-1", "gvācinī"), ("barker:čyanəkk-1", "cyānakk"), ("barker:paRo-1", "pāṛō"), ("barker:bo-w-bwsan-1", "bō-u-busān"),
    ("mumtaz:ʻyšq-1", "iśq"), ("mumtaz:məGəz-1", "maɣaz"), ("mumtaz:zamaθ-1", "zāmāθ"), ("mumtaz:Dwkh-1", "ḍukʰ"),
    ("collett:gwahr-1", "gvahr"), ("collett:ṭamaṭar-1", "ṭamaṭar"), ("collett:mez-1", "mēz"),
    ("dames:phanch-1", "pʰanc"), ("dames:zhing-1", "źing"), ("dames:phāð-1", "pʰāð"), ("dames:xāṅ-1", "xā̃"), ("dames:shakhal-1", "śakʰal")])
def test_letters_become_those_of_the_house(name, house):
    assert converted()[name] == house


def test_the_build_reads_every_letter():
    """Also those of the forms that the notes, meanings and origins name, which the importer writes in the letters of the house itself."""
    assert set(converted()) == set(BY_KEY) and not [name for name, form in converted().items() if "�" in form]
    for name, line in BY_KEY.items():
        own = letters.house(line["Form"].replace("(", "[").replace(")", "]"), book(name)).replace("[", "(").replace("]", ")")
        assert nfd(converted()[name]) == nfd(own), name


# ------------------------------------------------------------------ the built tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/, the edges that start there, and the permanent ID of each word that a link names."""
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the large tables are not there")
    named = set(BY_KEY) | {line["Borrowed_From_Key"].removeprefix("id:") for line in ROWS if line["Borrowed_From_Key"]}
    with REGISTRY.open(encoding="utf-8", newline="") as handle:       # a record of data/other/params has no key and goes by its name
        active = {line["Source_Key"] or line["Legacy_ID"]: line["Form_ID"] for line in csv.DictReader(handle)
                  if line["Status"] == "active" and (line["Source_Key"] or line["Legacy_ID"]) in named}
    if not set(BY_KEY) & set(active):
        pytest.skip("cldf/ was built before this source was added")
    wanted = {active[name] for name in BY_KEY}
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["ID"] in wanted}
    edges = defaultdict(set)
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in nodes:
                edges[edge["Child_ID"]].add((edge["Kind"], edge["Parent_ID"]))
    return nodes, edges, active


def test_every_row_survives_the_build(compiled):
    nodes, _, active = compiled
    assert {active[name] for name in BY_KEY} == set(nodes) and len(nodes) == len(BY_KEY)
    for name, line in BY_KEY.items():
        node = nodes[active[name]]
        assert all(node[column] == line[column] for column in ("Language_ID", "Native", "Source")) and nfd(node["Form"]) == nfd(converted()[name]), name
        assert node["Gloss"] == public_gloss(line["Gloss"], line["Source"]), name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    _, edges, active = compiled
    for name, line in BY_KEY.items():
        expected = {("variant", active[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else set()
        expected |= {("borrowed", active[line["Borrowed_From_Key"].removeprefix("id:")])} if line["Borrowed_From_Key"] else set()
        expected |= {("derived" if len(parents(line)) == 1 else "component", active[part]) for part in parents(line)}
        assert edges.get(active[name], set()) == as_built(active[name], expected), name
