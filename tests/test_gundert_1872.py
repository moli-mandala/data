"""Gundert, *A Malayalam and English Dictionary* (1872): source package tests.

DSAL's pages are not in the repository, so reading them is tested on a small archive in their style, and the parser on short
articles in the book's. From the text of the articles on, which the audit holds as the importer repaired it, all rows are made
again here and compared with the installed files, with the tables of decisions made by hand, with a list of facts about known
words, and with the entries of the other works that they are linked to.
"""

import csv
import gzip
import io
import json
import re
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import pytest

import _package_modules
from compiled import article, own_set_links
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/gundert_malayalam_1872"
STEM = "20261231-gundert-malayalam"
_PACKAGE, (book, extract, import_source, links, outputs, parse, rows, words) = _package_modules.load(
    PKG, "book", "extract", "import_source", "links", "outputs", "parse", "rows", "words")
KEY = "gundert1872:"
CLAUDE = "claude-opus-5-6"


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, fields=None):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, fields))


def short(key):
    return key.removeprefix(KEY)


ROWS = read(ROOT / f"data/other/forms/{STEM}.csv", rows.FIELDS)
BY_KEY = {short(row["Entry_Key"]): row for row in ROWS}
SIDECAR = read(ROOT / f"data/other/forms/etymologies/{STEM}.csv")
OWN, LATER = SIDECAR[:12455], SIDECAR[12455:]                                         # the importer's links, and those that were added to other words afterwards
CITED = read(PKG / "citations.csv")
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _packed:
    AUDIT = [json.loads(line) for line in _packed]
TEXTS = {tuple(map(int, article["article"].split("."))): article["text"] for article in AUDIT}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
REGIONS = {line["ID"] for line in read(ROOT / "cldf/dialects.csv") if line["ID"].startswith("gundert-")}


# ------------------------------------------------------------------ DSAL's pages


def archive(folder, *pages):
    """Saved pages with DSAL's frame around the articles."""
    path = folder / "pages.tar.xz"
    with tarfile.open(path, "w:xz") as packed:
        for number, articles in enumerate(pages, 1):
            body = "".join(f"<div>\n {article}</span> \n</div>\n" for article in articles) or extract.EMPTY
            text = f"<html><div class='container mb-5 {extract.BOX[0]}'>{body}</div><div class='{extract.BOX[1]}'>1</div></html>".encode()
            member = tarfile.TarInfo(f"pages/{number:04d}.html")
            member.size = len(text)
            packed.addfile(member, io.BytesIO(text))
    return path


@pytest.fixture
def tables(tmp_path):
    """The three lists of repairs, each with the lines that a test gives it."""
    def write(corrections=(), letters=(), english=()):
        for name, lines in (("corrections", corrections), ("letters", letters), ("english", english)):
            with (PKG / f"{name}.csv").open(encoding="utf-8", newline="") as real, (tmp_path / f"{name}.csv").open("w", encoding="utf-8", newline="") as out:
                csv.writer(out).writerows([next(csv.reader(real)), *lines])
        return tmp_path
    return write


CHICKEN = ("<hw><b>കൊക്കു</b> <b>kokku</b></hw> <tran>kokkụ</tran> 5. Cackling, chucking. <m>കൊക്കുക, ക്കി</m> T. M. to cackle as a hen.</span>"
           ' <span class="new_p"><m>കൊക്കിക്ക</m> freq. = prec. <m>കോഴി കൊക്കിച്ചു </m>etc.')
PRAWN = ("<hw><b>കൊഞ്ചന്\u200d</b> <b>koñcan\u200d</b></hw> <tran>koṇǰaǹ</tran> Prawn, lobstar, (= <m>ചെമ്മീന്\u200d) കൊഞ്ചു</m> prov."
         " <m>വെററില</m> C.Te. small &amp; /?/ite")


def test_the_articles_of_a_page(tmp_path, tables):
    """DSAL's tags become ⟨Malayalam⟩, ⟦romanisation⟧ and ¶; its own romanisation of the headword is dropped."""
    texts = extract.read(archive(tmp_path, [CHICKEN, PRAWN], []), tables(
        corrections=[["1", "2", "C. Te. small", "C. Te. Tu. small", "typing"]], letters=[["/?/ite", "white"]], english=[["lobstar", "lobster"]]))
    assert texts == {
        (1, 1): "⟨കൊക്കു⟩ ⟦kokkụ⟧ 5. Cackling, chucking. ⟨കൊക്കുക, ക്കി⟩ T. M. to cackle as a hen. ¶⟨കൊക്കിക്ക⟩ freq. = prec. ⟨കോഴി കൊക്കിച്ചു⟩ etc.",
        # a final n of two signs becomes one, ററ stands for റ്റ, and a bracket closes outside the Malayalam words
        (1, 2): "⟨കൊഞ്ചൻ⟩ ⟦koṇǰaǹ⟧ Prawn, lobster, (= ⟨ചെമ്മീൻ⟩) ⟨കൊഞ്ചു⟩ prov. ⟨വെറ്റില⟩ C. Te. Tu. small & white",
    }


@pytest.mark.parametrize("lists", [
    {"corrections": [["1", "2", "Shrimp", "Prawn", "typing"]]},
    {"corrections": [["1", "2", "⟨", "⟨", "typing"]]},                                # more than one place
    {"english": [["shrimpp", "shrimp"]]},
    {"letters": [["/?/rimp", "shrimp"]]},
])
def test_a_repair_that_does_not_fit_stops_the_import(tmp_path, tables, lists):
    with pytest.raises(ValueError, match="stands|without effect"):
        extract.read(archive(tmp_path, [CHICKEN, PRAWN]), tables(**lists))


# ------------------------------------------------------------------ Malayalam script


@pytest.mark.parametrize("native, form", [
    ("കൃഷ്ണൻ", "kr̥ṣṇan"), ("വൃത്താന്തം", "vr̥ttāntam"), ("ഞങ്ങൾ", "ñaṅṅaḷ"), ("കർത്താവു", "karttāvu"), ("മൌനം", "maunam"), ("അവൻറെ", "avanṟe"),
    ("വാക്ക്", "vākku"),                                                              # the half u is written u
    ("ദുഃഖം", "duḥkham"), ("വെറ്റില", "veṟṟila"), ("മഴ", "maḻa"), ("ഋഷി", "r̥ṣi"),
])
def test_romanisation(native, form):
    assert words.written(native, False) == form


@pytest.mark.parametrize("make, full, part, whole", [
    # (& ച —), (— ശ്ര —) and — ൾ: another beginning, another middle and another end of the word before
    (words.begin, "ചിരട്ട", "ച", "caraṭṭa"), (words.begin, "ദായാദി", "ത", "tāyādi"), (words.begin, "പേരൂർ", "തൃശ്ശിവ", "tr̥śśivapērūr"),
    (words.middle, "വിസ്രംഭം", "ശ്ര", "viśrambham"), (words.middle, "മിനുക്കിച്ചി", "നി", "minikkicci"), (words.middle, "മഹാലോകർ", "ളോ", "mahāḷōkar"),
    (words.complete, "ഒരുവൻ", "ൾ", "oruvaḷ"), (words.complete, "വേലക്കാരൻ", "രത്തി", "vēlakkāratti"), (words.complete, "ചിത്രി", "ണി", "citriṇi"),
    (words.complete, "ജ്യോതിഷക്കാരൻ", "ഷാരി", "jyōtiṣāri"), (words.complete, "നഷ്ടപ്പെടുക്ക", "ത്തുക", "naṣṭappeṭuttuka"),
])
def test_abbreviated_words_are_written_out(make, full, part, whole):
    known = [set()] if make is words.complete else []                                # the words of the dictionary, for the ends of compounds
    assert words.written(make(full, part, *known), False) == whole


def test_a_syllable_that_fits_nowhere_is_not_written_into_a_word():
    assert not words.middle("തോളിൽ", "ണ")


# ------------------------------------------------------------------ short articles

LISTS = ("works.csv", "names.csv", "capitals.txt", "foreign.txt")                     # names and spellings; the other tables hold decisions


@pytest.fixture
def build(tmp_path):
    """The rows of short articles on a page 9990. ``tables`` are lines of the tables made by hand; the real ones are left out."""
    def made(*articles, **tables):
        for path in PKG.glob("*.csv"):
            fields = next(csv.reader(path.open(encoding="utf-8", newline="")))
            with (tmp_path / path.name).open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fields, restval="")
                writer.writeheader()
                writer.writerows({"page": 9990, "entry": 1, "paragraph": 0, **line} if "page" in fields else line for line in tables.get(path.stem, []))
        for name in LISTS:
            shutil.copy(PKG / name, tmp_path)
        out = rows.Rows(book.Book({(9990, number): article for number, article in enumerate(articles, 1)}, tmp_path), tmp_path)
        out.build()
        return out.forms
    return made


SIGNS = {"<": "Derivation_Parent_Keys", "=": "Variant_Of_Key", "<<": "Borrowed_From_Key", "O": "Etymology", "N": "Notes", "T": "Tags"}


def brief(row):
    """A row in one line: form ‘meaning’ < base word, = main spelling, << source word, O origin, N notes, T tags."""
    out = f"{row['Form']} ‘{row['Gloss']}’" + "".join(f" {sign} {row[field]}" for sign, field in SIGNS.items() if row[field])
    out = re.sub(r"dialect:Malayalam:[\w-]+:(\S+)", lambda m: unquote(m[1]), out.replace("gundert1872:p9990:", ""))
    return out.replace("<i>", "*").replace("</i>", "*")


ARTICLES = [
    # ---- languages and origin
    # "5." stands for Tamil, Kannada, Telugu and Tulu beside Malayalam; what stands behind a quotation and its text is no meaning
    (["⟨മഴ⟩ ⟦maḻa⟧ 5. Rain. ⟨മഴ പെയ്തു⟩ KU. it rained."], ["maḻa ‘rain’ O Also Tamil, Kannada, Telugu, Tulu."]),
    (["⟨അരി⟩ ⟦ari⟧ T. M. (C. Tu. ⟨അക്കി⟩) Rice, clean rice."], ["ari ‘rice, clean rice’ O Also Tamil; Kannada, Tulu *akki*."]),
    (["⟨ആഴി⟩ ⟦āḻi⟧ T. M. aC. (√ ⟨ആഴ്⟩) The sea."], ["āḻi ‘the sea’ O Also Tamil, Old Kannada; root *āḻ*."]),
    # a word of another language that the book only begins is not completed, and the meaning that it has there is none of this word
    (["⟨ചൂടുക⟩ ⟦čūḍuγa⟧ T. M. (C. ⟨സൂ⟩ —) To put on the head."], ["cūṭuka ‘to put on the head’ O Also Tamil; Kannada *sū-*. T verb"]),
    (["⟨വരണ്ടുക⟩ ⟦varaṇḍuγa⟧ (T. ⟨വരൻറുക⟩ to sweep over the ground). So. To rake grass."],
     ["varaṇṭuka ‘to rake grass’ O Tamil *varanṟuka* ‘to sweep over the ground’. T South Malabar verb"]),
    # the languages of one sense
    (["⟨കുരു⟩ ⟦kuru⟧ 1. T. M. (C. ⟨ഗുരു⟩) A pustule, boil. 2. T. M. C. Tu. kernel, nut. 3. the pudendum (mod.)."],
     ["kuru ‘(1) a pustule, boil; (2) kernel, nut; (3) the pudendum’ O (1) also Tamil; Kannada *guru*; (2) also Tamil, Kannada, Tulu. N (3) modern"]),
    # loans: Sanskrit, a tadbhava, and languages behind which the source word stands
    (["⟨കൈതവം⟩ ⟦kaiδavam⟧ S. (⟨കിതവൻ⟩) Cheating, fraud."], ["kaitavam ‘cheating, fraud’ O Sanskrit, from *kitavan*. T loanword loan:Sanskrit"]),
    (["⟨ചുങ്കം⟩ ⟦čuṇgam⟧ Tdbh. ⟨ശുല്ക്കം⟩ 1. Toll, custom ⟨ചു. വീട്ടേണ്ടാ⟩ prov. 2. a custom-house."],
     ["cuṅkam ‘(1) toll, custom; (2) a custom-house’ O From Sanskrit *śulkkam*. T loanword loan:Sanskrit"]),
    (["⟨കച്ചേരി⟩ ⟦H. kačahri⟧ A court of justice, office."], ["kaccēri ‘a court of justice, office’ O Hindustani *kacahri*. T loanword loan:Hindi"]),
    (["⟨കാദി⟩ Ar. qāḍi, A judge."], ["kādi ‘a judge’ O Arabic *qāḍi*. T loanword loan:Arabic"]),
    (["⟨കാസീസ്സു⟩ ⟦Port. caliz⟧ A chalice."], ["kāsīssu ‘a chalice’ O Portuguese *caliz*. T loanword loan:Portuguese"]),
    # a European word beside an Indian one is only compared
    (["⟨ദേവൻ⟩ ⟦dēvaǹ⟧ S. (L. Deus) A God ⟨ദേവകൾ⟩ KR."], ["dēvan ‘a God’ O Sanskrit; compare Latin *Deus*. T loanword loan:Sanskrit"]),
    # a word of the article is named as the base: "mete" is no foreign word
    (["⟨മാത്ര⟩ ⟦mātra⟧ S. (⟨മാ⟩ to mete). Measure."], ["mātra ‘measure’ O Sanskrit, from *mā* ‘to mete’. T loanword loan:Sanskrit"]),

    # ---- meanings
    # the signs of dictionaries and texts are left out, and so are quotations, also behind "esp." and "as"
    (["⟨പോണി⟩ 1. A wooden vessel V1. 2. a boat B."], ["pōṇi ‘(1) a wooden vessel; (2) a boat’"]),
    (["⟨പോതു⟩ T. M. Time, esp. evening ⟨പോ. പോയി⟩; as ⟨അപ്പോതു⟩ then."], ["pōtu ‘time, especially evening’ O Also Tamil."]),
    # what a word means literally stands before its meaning
    (["⟨അയോദ്ധ്യ⟩ ⟦ayōddhya⟧ S. (not to be overcome) Oude, Rāma's residence."],
     ["ayōddhya ‘Oude, Rāma's residence’ O Sanskrit, literally ‘not to be overcome’. T loanword loan:Sanskrit"]),
    # the book doubts a meaning; once the sign was lost
    (["⟨പട്ടച്ചാവൽ⟩ B. a pheasant (?)", "⟨ആവണം⟩ T. Market, street. (?) ⟨ആ. ത്തിൽ⟩ RC."],
     ["paṭṭaccāval ‘a pheasant (?)’", "āvaṇam ‘market, street (?)’ O Also Tamil."]),
    # a meaning that is a quotation as a whole stands without its marks, which a build would take away
    (["⟨തുമര⟩ \"Dholl-gram\".", "⟨സാമൂരി⟩ \"Lord of the sea\" or Samorin."], ["tumara ‘Dholl-gram’", "sāmūri ‘\"Lord of the sea\" or Samorin’"]),
    # ligatures of Latin names, proper names, colons
    (["⟨താമര⟩ ⟦tāmara⟧ S. Lotus, Nymphæa nelumbo."], ["tāmara ‘lotus, Nymphaea nelumbo’ O Sanskrit. T loanword loan:Sanskrit"]),
    (["⟨കേളു⟩ ⟦kēḷu⟧ M. N. pr. of men (fr. ⟨കേരളൻ⟩)."], ["kēḷu ‘name of men’ O From *kēraḷan*. T proper-noun"]),
    # two meanings with a label between them
    (["⟨ഇടപഴക്കം⟩ No. slight acquaintance. So. experience."],
     ["iṭapaḻakkam ‘slight acquaintance; experience’ N ‘experience’: South Malabar T North Malabar"]),

    # ---- references
    (["⟨കാണം⟩ ⟦kāṇam⟧ T. M. 1. Gold, money. 2. possession, goods.¶⟨കാണദ്രവ്യം⟩ = ⟨കാണം⟩ 2."],
     ["kāṇam ‘(1) gold, money; (2) possession, goods’ O Also Tamil.", "kāṇadravyam ‘possession, goods’ < e1 N = *kāṇam* (sense 2)"]),
    (["⟨വക⟩ ⟦vaγa⟧ T. M. C. Te. 1. Division, kind. 2. means, property. 3. = ⟨പോലെ⟩.", "⟨പോലെ⟩ T. M. Like, as."],
     ["vaka ‘(1) division, kind; (2) means, property; (3) like’ O Also Tamil, Kannada, Telugu. N (3) = *pōle*", "pōle ‘like’ O Also Tamil."]),
    # a word that is only referred to another one has its meaning, and is a spelling of it if it is the same word
    (["⟨വടുകൻ⟩ ⟦vaḍuγaǹ⟧ T. M. C. A bondsman, domestic slave.¶⟨വടുവൻ⟩, see ⟨വടുകൻ⟩."],
     ["vaṭukan ‘a bondsman, domestic slave’ O Also Tamil, Kannada.", "vaṭuvan ‘a bondsman, domestic slave’ = e1 T alternate"]),
    (["⟨തല⟩ ⟦tala⟧ T. M. Te. Tu. Head.¶⟨തലക്കെട്ടു⟩ a turban.¶⟨തലപ്പാവു⟩ id.¶⟨തലക്കുത്തു⟩ = foll.¶⟨തലനോവു⟩ head-ache."],
     ["tala ‘head’ O Also Tamil, Telugu, Tulu.", "talakkeṭṭu ‘a turban’ < e1", "talappāvu ‘a turban’ < e1",
      "talakkuttu ‘head-ache’ < e1 N = *talanōvu*", "talanōvu ‘head-ache’ < e1"]),

    # ---- several words at the head of a paragraph
    (["⟨കൊച്ച, കൊച്ചു⟩ ⟦koččǎ, koččụ⟧ M. Small; short."], ["kocca ‘small; short’", "koccu ‘small; short’ = e1 T alternate"]),

    # ---- labels
    (["⟨അയർക്ക⟩ aM. To forget."], ["ayarkka ‘to forget’ T archaic verb"]),
    (["⟨അക്കാൽ⟩ (po.) In that time. ⟨അ. വന്നു⟩ KR."], ["akkāl ‘in that time’ T poetic"]),
    (["⟨കൊതു⟩ ⟦koδu⟧ T. M. (vu. ⟨കൊതുകു⟩) Muskito."], ["kotu ‘muskito’ O Also Tamil. N colloquially *kotuku*"]),
    (["⟨ചാവണ⟩ So. Palg. A kind of cloth."], ["cāvaṇa ‘a kind of cloth’ T South Malabar Palghat"]),
    (["⟨ഉപ്പ⟩ Father (Mpl.)."], ["uppa ‘father’ T Mappila"]),
    # a label of one sense stands in the notes, and so does the word of another region
    (["⟨പയൻ⟩ ⟦payaǹ⟧ T. M. 1. Profit, fruit. 2. So. gum, resin. 3. No. a tree."],
     ["payan ‘(1) profit, fruit; (2) gum, resin; (3) a tree’ O Also Tamil. N (2) South Malabar; (3) North Malabar"]),
    (["⟨അടയ്ക്ക⟩ ⟦aḍakka⟧ No. Betelnut (So. ⟨പാക്കു⟩)."], ["aṭaykka ‘betelnut’ N in South Malabar *pākku* T North Malabar"]),
    # word classes name the base word, too: "VN." is the verbal noun of the verb above it
    (["⟨ആക⟩ ⟦āγa⟧ T. M. C. To be.¶Neg. ⟨ആകാ⟩ not to be.¶CV. ⟨ആക്കുക⟩ 1. to make. 2. to put.¶VN. ⟨ആക്കം⟩ strength."],
     ["āka ‘to be’ O Also Tamil, Kannada. T verb", "ākā ‘not to be’ < e1 T neg", "ākkuka ‘(1) to make; (2) to put’ < e1 T verb caus",
      "ākkam ‘strength’ < e1:sub:2 T noun"]),
    (["⟨രക്ഷ⟩ ⟦rakša⟧ S. Protection.¶denV. ⟨രക്ഷിക്ക⟩ to save, preserve.¶part. ⟨രക്ഷിതം⟩ preserved."],
     ["rakṣa ‘protection’ O Sanskrit. T loanword loan:Sanskrit", "rakṣikka ‘to save, preserve’ < e1 T verb denom",
      "rakṣitam ‘preserved’ < e1 T participle"]),
    # (& — ശ്ര —): another spelling, named in a remark
    (["⟨വിസ്രംഭം⟩ S. (& — ⟨ശ്ര⟩ —) Confidence."], ["visrambham ‘confidence’ O Sanskrit; also *viśrambham*. T loanword loan:Sanskrit"]),
]


@pytest.mark.parametrize("articles, expected", ARTICLES, ids=[expected[0].split(" ‘")[0] for _, expected in ARTICLES])
def test_articles(build, articles, expected):
    assert [brief(row) for row in build(*articles)] == expected


def test_a_sub_word_is_made_from_the_main_word_or_from_one_before_it_that_fits_better(build):
    made = build("⟨കൈ⟩ T. M. Hand.¶⟨കൈക്കൂലി⟩ a bribe.¶⟨കൈക്കൂലിക്കാരൻ⟩ a bribed person.¶⟨കൈവിരൽ⟩ finger.¶⟨മഴ⟩ T. M. rain.")
    assert [(row["Form"], row["Derivation_Parent_Keys"].removeprefix("gundert1872:p9990:")) for row in made] == [
        ("kai", ""), ("kaikkūli", "e1"), ("kaikkūlikkāran", "e1:sub:1"), ("kaiviral", "e1"), ("maḻa", "")]


@pytest.mark.parametrize("article, base", [
    # the noun "groin" fits as well as the verb "to break", and "jump" and "breakfast" fit better than their verbs
    ("⟨ഒടി⟩ T. M. Groin.¶⟨ഒടിയുക⟩ v. n. to break.¶VN. ⟨ഒടിവു⟩ breach.", "oṭiyuka"),
    ("⟨കുതി⟩ T. M. Jump.¶⟨കുതിക്ക⟩ to jump.¶⟨കുതിപ്പു⟩ jumping.¶CV. ⟨കുതിപ്പിക്ക⟩ to make jump.", "kutikka"),
    # the verb has another vowel: പിടെക്ക, കെടുക
    ("⟨പിട⟩ T. M. Hen.¶⟨പിടെക്ക⟩ to palpitate.¶VN. ⟨പിടച്ചൽ⟩ palpitation.", "piṭekka"),
    ("⟨തട്ടു⟩ T. M. Blow.¶⟨തട്ടുകെടുക⟩ to be upset.¶VN. ⟨തട്ടുകേടു⟩ loss.", "taṭṭukeṭuka"),
    # without the label it is made from the word with which it shares most
    ("⟨ഒടി⟩ T. M. Groin.¶⟨ഒടിയുക⟩ v. n. to break.¶⟨ഒടിവേദന⟩ pain in the groin.", "oṭi"),
])
def test_a_verbal_noun_and_a_causative_are_made_from_the_verb(build, article, base):
    made = build(article)
    assert {row["Entry_Key"]: row["Form"] for row in made}[made[-1]["Derivation_Parent_Keys"]] == base


# ------------------------------------------------------------------ decisions made by hand


BLOOD = "⟨ചോര⟩ ⟦čōra⟧ T. M. Blood. — ⟨ചോരക്കളി⟩ a bloody fight; ⟨ചോരക്കണ്ണു⟩ No. red eyes."
BETEL = ["⟨വെറ്റില⟩ ⟦veťťila⟧ T. M. Betel leaf.¶⟨വെറ്റിലക്കൊടി⟩, ⟨വെറ്റിലവള്ളി⟩ No. betel vine."]
CHURN = "⟨മത്തു⟩ ⟦mattụ⟧ T. M. 1. (S. ⟨മദം⟩) Intoxication. 2. a churn-staff."


@pytest.mark.parametrize("articles, tables, expected", [
    # runs.csv: words that a paragraph explains on the way, "@" before their labels
    ([BLOOD], {"runs": [{"words": "ചോരക്കളി", "gloss": "a bloody fight"}, {"words": "ചോരക്കണ്ണു@No", "gloss": "red eyes"}]},
     ["cōra ‘blood’ O Also Tamil.", "cōrakkaḷi ‘a bloody fight’ < e1", "cōrakkaṇṇu ‘red eyes’ < e1 T North Malabar"]),
    # beside.csv: another spelling, or a word of its own, such as the feminine
    (["⟨കണിയാൻ⟩ ⟦kaṇiyāǹ⟧ T. M. An astrologer; f. — ⟨യാത്തി⟩ (also ⟨കണിശൻ⟩)."],
     {"beside": [{"run": 0, "word": "കണിയാത്തി", "labels": "f", "relation": "beside"}, {"run": 0, "word": "കണിശൻ", "relation": "variant"}]},
     ["kaṇiyān ‘an astrologer’ O Also Tamil.", "kaṇiyātti ‘an astrologer’ < e1 N feminine of *kaṇiyān* T f", "kaṇiśan ‘an astrologer’ = e1 T alternate"]),
    # kinds.csv: a paragraph that only lists kinds of the main word
    (["⟨ആട്⟩ ⟦āḍụ⟧ 5. Goat, sheep.¶Kinds: ⟨കാട്ടാട്⟩ or ⟨മലയാട്⟩ (So.) ibex."],
     {"kinds": [{"paragraph": 1, "words": "കാട്ടാട്|മലയാട്@So", "gloss": "ibex"}]},
     ["āṭu ‘goat, sheep’ O Also Tamil, Kannada, Telugu, Tulu.", "kāṭṭāṭu ‘ibex’ < e1", "malayāṭu ‘ibex’ < e1 N = *kāṭṭāṭu* T South Malabar"]),
    # editorial.csv: a further meaning behind an example, and the base word where the nearest one is only spelled alike
    (["⟨പേൻ⟩ ⟦pēǹ⟧ T. M. A louse.¶⟨പേൻകൊല്ലി⟩ a plant ⟨ഈരും പേ. ലി. യും⟩ prov.; a comb."],
     {"editorial": [{"paragraph": 1, "field": "gloss", "value": "1. a plant 2. a comb"}]},
     ["pēn ‘a louse’ O Also Tamil.", "pēnkolli ‘(1) a plant; (2) a comb’ < e1"]),
    (["⟨വാരി⟩ ⟦vāri⟧ T. M. Rafter.¶⟨വാരി⟩ S. water.¶⟨വാരിപ്പുറം⟩ place along the rafters."],
     {"editorial": [{"paragraph": 2, "field": "parent", "value": "9990:1:0"}]},
     ["vāri ‘rafter’ O Also Tamil.", "vāri ‘water’ O Sanskrit. T loanword loan:Sanskrit", "vārippuṟam ‘place along the rafters’ < e1"]),
    # … and to which of several words the label behind them belongs
    (BETEL, {"editorial": [{"paragraph": 1, "field": "shared", "value": "all"}]},
     ["veṟṟila ‘betel leaf’ O Also Tamil.", "veṟṟilakkoṭi ‘betel vine’ < e1 T North Malabar",
      "veṟṟilavaḷḷi ‘betel vine’ < e1 N = *veṟṟilakkoṭi* T North Malabar"]),
    (BETEL, {"editorial": [{"paragraph": 1, "field": "shared", "value": "last"}]},
     ["veṟṟila ‘betel leaf’ O Also Tamil.", "veṟṟilakkoṭi ‘betel vine’ < e1", "veṟṟilavaḷḷi ‘betel vine’ < e1 N = *veṟṟilakkoṭi* T North Malabar"]),
    # origins.csv: a remark on origin in the editor's words
    (["⟨അണ്ടം⟩ ⟦aṇḍam⟧ S. 1. Egg. 2. the world."], {"origins": [{"remark": 0, "text": "2: from <i>aṇ</i>"}]},
     ["aṇṭam ‘(1) egg; (2) the world’ O (2) from *aṇ*. T loanword loan:Sanskrit"]),
    # links.csv: the tags follow the first origin; a word whose first meaning is Dravidian is no loan
    ([CHURN], {"links": [{"key": "p9990:e1", "form": "mattu", "origin": "9750"}, {"key": "p9990:e1", "form": "mattu", "origin": "d4729"}]},
     ["mattu ‘(1) intoxication; (2) a churn-staff’ O Also Tamil; (1) Sanskrit *madam*. T loanword loan:Sanskrit"]),
    ([CHURN], {"links": [{"key": "p9990:e1", "form": "mattu", "origin": "d4729"}, {"key": "p9990:e1", "form": "mattu", "origin": "9750"}]},
     ["mattu ‘(1) intoxication; (2) a churn-staff’ O Also Tamil; (1) Sanskrit *madam*."]),
    ([CHURN], {"links": [{"key": "p9990:e1", "form": "mattu", "origin": "9750:Hindi"}]},
     ["mattu ‘(1) intoxication; (2) a churn-staff’ O Also Tamil; (1) Sanskrit *madam*. T loanword loan:Hindi"]),
    (["⟨വികാരി⟩ 1. Undergoing a change. 2. (Port. vigario) a parson."], {"links": [{"key": "p9990:e1", "form": "vikāri", "origin": "loan:Sanskrit"}]},
     ["vikāri ‘(1) undergoing a change; (2) a parson’ O (2) Portuguese *vigario*. T loanword loan:Sanskrit"]),
    # … and the words of this dictionary that a word is made from, two for a compound
    (["⟨കാൽ⟩ 5. Foot.", "⟨വിരൽ⟩ T. M. Finger.", "⟨കാല്വിരൽ⟩ T. M. Toe."],
     {"links": [{"key": "p9990:e3", "form": "kālviral", "origin": "p9990:e1"}, {"key": "p9990:e3", "form": "kālviral", "origin": "p9990:e2"}]},
     ["kāl ‘foot’ O Also Tamil, Kannada, Telugu, Tulu.", "viral ‘finger’ O Also Tamil.", "kālviral ‘toe’ < e1|e2 O Also Tamil."]),
    # … and a set of Jambu's own, Indo-Aryan (j40) or Dravidian (j74)
    (["⟨കദാ⟩ ⟦kadā⟧ When?"], {"links": [{"key": "p9990:e1", "form": "kadā", "origin": "j40"}]}, ["kadā ‘when?’ T loanword loan:Indo-Aryan"]),
    (["⟨ജണ്ടി⟩ ⟦ǰaṇḍi⟧ H. A pair."], {"links": [{"key": "p9990:e1", "form": "jaṇṭi", "origin": "j74"}]}, ["jaṇṭi ‘a pair’ O Hindustani."]),
    # donors.csv: the source word of a loan that Turner lacks
    (["⟨കുലേർ⟩ Port. colher. A trowel."],
     {"donors": [{"key": "p9990:e1", "form": "kulēr", "source": "id:loan-malayalam-pt-colher", "named": "book", "cited": "dalgado1936[p. 117]"}]},
     ["kulēr ‘a trowel’ << id:loan-malayalam-pt-colher O Portuguese *colher*. T loanword loan:Portuguese"]),
    # … which takes the place of the base word where a compound was borrowed whole
    (["⟨ഫൌജ്⟩ P. fauj, An army.¶⟨ഫൌജദാർ⟩ a general."],
     {"donors": [{"key": "p9990:e1:sub:1", "form": "phaujadār", "source": "steingass1892:p0941:e015", "named": "Claude", "cited": "steingass1892[p. 941]"}],
      "links": [{"key": "p9990:e1:sub:1", "form": "phaujadār", "origin": "loan:Persian"}]},
     ["phauju ‘an army’ O Persian *fauj*. T loanword loan:Persian", "phaujadār ‘a general’ << steingass1892:p0941:e015 T loanword loan:Persian"]),
])
def test_decisions(build, articles, tables, expected):
    assert [brief(row) for row in build(*articles, **tables)] == expected


def test_the_printed_page_of_a_paragraph(build):
    """print.csv: DSAL files a word on another page than the book, and a main word inside the article before it."""
    made = build("⟨ചീഞ്ഞ⟩ T. M. Rotten.¶⟨ചാല⟩ T. M. A hall.¶⟨ചാലക്കുടി⟩ a house.", **{"print": [
        {"paragraph": 1, "printed_page": 9991, "step": 0}, {"paragraph": 2, "printed_page": 9991, "step": 1}]})
    assert [(row["Source"], row["Derivation_Parent_Keys"]) for row in made] == [
        ("gundert1872[p. 9990]", ""), ("gundert1872[p. 9991]", ""), ("gundert1872[p. 9991, s.v. cāla]", "gundert1872:p9990:e1:sub:1")]


@pytest.mark.parametrize("named, maker", [("book", ""), ("Claude", f"steingass1892[p. 995];{CLAUDE}")])
def test_who_found_the_source_word_of_a_loan(build, named, maker):
    row, = build("⟨കവുൽ⟩ ⟦P. qabūl⟧ Agreement, lease.", donors=[{
        "key": "p9990:e1", "form": "kavul", "source": "steingass1892:p0995:e010", "named": named, "cited": "steingass1892[p. 995]", "note": "Arabic <i>qaul</i>"}])
    assert (row["Link_Source"], row["Borrowed_From_Key"], row["Notes"]) == (maker, "steingass1892:p0995:e010", "Arabic <i>qaul</i>")


@pytest.mark.parametrize("lines", [
    {"links": [{"key": "p9990:e1", "form": "cōram", "origin": "d2871"}]},                                             # not the word of this key
    {"links": [{"key": "p9990:e1", "form": "cōra", "origin": "d2871"}, {"key": "p9990:e1", "form": "cōra", "origin": "p9990:e2"}]},
    {"donors": [{"key": "p9990:e7", "form": "cōra", "source": "platts1884:p0001:e001"}]},
    {"links": [{"key": "p9990:e1", "form": "cōra", "origin": "d2871"}], "donors": [{"key": "p9990:e1", "form": "cōra", "source": "platts1884:p0001:e001"}]},
])
def test_a_link_that_does_not_fit_stops_the_import(build, lines):
    with pytest.raises(ValueError, match=r"links\.csv|donors\.csv"):
        build("⟨ചോര⟩ T. M. Blood.", "⟨ചോരുക⟩ T. M. To leak.", **lines)


# ------------------------------------------------------------------ the whole book


@pytest.fixture(scope="module")
def made():
    """What the importer makes of the texts in the audit and of the tables beside it: rows, references and audit."""
    return import_source.build(dict(TEXTS))


def test_the_installed_files_are_what_the_importer_builds(made):
    built, cited, audit = made
    import_source.check(built, cited, audit)
    assert built.forms == ROWS
    assert cited == CITED
    assert audit == AUDIT
    verdicts = {line["Unit_ID"]: line for line in read(PKG / "sample-review.csv")}
    drawn = outputs.sample(built, verdicts, outputs.REVIEWS[-1]["seed"], outputs.REVIEWS[-1]["size"])
    assert [{name: str(value) for name, value in line.items()} for line in drawn] == read(PKG / "sample.csv")
    assert json.loads(json.dumps(outputs.manifest(ROOT, import_source.OUTPUTS, outputs.statistics(built, audit, cited), drawn))) == MANIFEST


def test_the_sidecar_has_the_origins_of_links_csv(made):
    """One line for every origin in another work, the one of the first meaning first."""
    ids = links.permanent_ids(ROWS, STEM, ROOT)
    assert OWN == made[0].links.sidecar(ids, ROOT)
    ranks = defaultdict(list)
    for line in OWN:
        ranks[line["Form_ID"]].append(int(line["Rank"]))
        assert line["Form_ID"].startswith("f_") and line["Status"] in ("accepted", "uncertain") and not line["Pos"]
        # one of Jambu's own sets has no book that could be cited
        assert re.fullmatch(rf"(?:dedr\[(?:appendix )?entry \d+[^\]]*\];|dbia\[p\. \d+, no\. \d+\w?\];|CDIAL\[\d+\w*\];){CLAUDE}", line["Source"]) or (
            line["Source"] == CLAUDE and re.fullmatch(r"j\d+", line["Etymon_ID"])), line
    assert len(ranks) == 11365 and all(found == list(range(1, len(found) + 1)) for found in ranks.values())
    # a build turns the links to DBIA's sets and to those of DEDR's appendix into loans; thirteen words lead to the lending word itself
    assert Counter((line["Kind"], line["Source"].partition("[")[0]) for line in OWN) == {
        ("reflex", "dedr"): 7054, ("borrowed", "CDIAL"): 5047, ("reflex", "dbia"): 340, ("borrowed", "dbia"): 10, ("borrowed", "dedr"): 3, ("borrowed", CLAUDE): 1}
    # a word has its links in one place: a build would replace those of its row by those of the sidecar
    inside = {ids[row["Entry_Key"]] for row in ROWS if row["Variant_Of_Key"] or row["Borrowed_From_Key"] or row["Derivation_Parent_Keys"]}
    assert not {line["Form_ID"] for line in SIDECAR} & inside and not {line["Form_ID"] for line in LATER} & set(ranks)
    assert not any(row["Parameter_ID"] for row in ROWS)


def test_counts():
    counts = MANIFEST["counts"]
    assert counts["articles"] == len(AUDIT) == 9291 and counts["rows"] == len(ROWS) == len(BY_KEY) == 40887
    assert counts["row_kinds"] == {
        "word under a main word": 20790, "main word": 9202, "word explained in passing": 6728, "another word printed beside one": 2465, "another spelling": 1702}
    assert counts["status"] == {"word": 36720, "no word": 648, "points": 164}
    assert sum(counts["status"].values()) == counts["paragraphs_and_words_in_passing"] and sum(counts["row_links"].values()) == len(ROWS)
    pages = set(range(1, outputs.PAGES + 1)) - {page for page, _ in TEXTS}
    assert len(pages) == 46 and 360 in pages                                                                         # no article ends there; 360 stands on page 354


def test_every_paragraph_is_accounted_for():
    """A paragraph has rows, or refers to a word that has one, or is no word; each row stands in one paragraph."""
    made = Counter()
    for article in AUDIT:
        for part in article["paragraphs"]:
            made.update(part.get("rows", []))
            kind, _, there = part["status"].partition("points to ")
            assert kind in ("word", "no word", "") and (kind == "" or bool(part.get("rows")) == (kind == "word")), (article["article"], part)
            assert kind or short(there) in BY_KEY, (article["article"], part)                                        # a word beside such a one may have a row
        assert [part["paragraph"] for part in article["paragraphs"] if "run:" not in part["paragraph"]] == [
            f"sub:{number}" if number else "0" for number in parse.paragraphs(article["text"])], article["article"]
    assert made == Counter(row["Entry_Key"] for row in ROWS)


def test_rows_name_the_printed_page():
    """DSAL has an article over a page break where it ends, so a word is printed on that page or before it: the longest article,
    samudram, begins seven pages earlier. Only the articles of pages 359 and 360 stand on a page before theirs, 354."""
    earlier = Counter()
    for name, row in BY_KEY.items():
        page, printed = int(re.match(r"p(\d+):", name)[1]), int(re.fullmatch(r"gundert1872\[p\. (\d+)(?:, s\.v\. [^\]]+)?\]", row["Source"])[1])
        earlier[page - printed if page != 354 else "354"] += 1
    assert earlier == {0: 33974, 1: 6307, 2: 320, 3: 81, 4: 27, 5: 27, 6: 36, 7: 14, "354": 101}
    assert [BY_KEY[name]["Source"] for name in ("p354:e2", "p354:e15", "p354:e16")] == ["gundert1872[p. 354]", "gundert1872[p. 359]", "gundert1872[p. 360]"]


def test_every_repair_is_in_the_text():
    """corrections.csv and the other two lists: what DSAL typed is gone, and what the book prints is there."""
    later = 0
    for line in read(PKG / "corrections.csv"):
        text = TEXTS[int(line["page"]), int(line["entry"])]
        assert line["find"] != line["replace"] and (line["find"] in line["replace"] or line["find"] not in text), line
        later += line["replace"] not in text                                                                        # another repair or a bracket followed
    assert later == 10
    english = Counter(word for text in TEXTS.values() for word in re.findall(r"[A-Za-z]+", re.sub(r"⟨[^⟩]*⟩|⟦[^⟧]*⟧", "", text)))
    assert not [line for line in read(PKG / "english.csv") if line["typed"] in english]
    assert MANIFEST["counts"]["repairs"] == sum(len(article.get("repairs", ())) for article in AUDIT) == len(read(PKG / "corrections.csv")) == 1028


def test_the_audit_is_packed_without_compression():
    """Git packs it anyway, and can store a later version as the difference; tests/test_github_limits.py asks for it from 1 MB on."""
    packed, size = (PKG / "audit.jsonl.gz").stat().st_size, sum(len(json.dumps(line, ensure_ascii=False).encode()) + 1 for line in AUDIT)
    assert packed > size > 10**7


# ------------------------------------------------------------------ known words


KNOWN = read(PKG / "known-words.csv")


def of_known_word(row, column, made):
    """What a line of known-words.csv looks at: a column of the row, or the words and entries to which its keys lead."""
    forms = {row["Entry_Key"]: row["Form"] for row in ROWS}
    return {
        "Entries": lambda: "|".join(line.origin for line in made.links.entries(row["Entry_Key"])),
        "Bases": lambda: " + ".join(sorted(forms[key] for key in row["Derivation_Parent_Keys"].split("|") if key)),
        "Spelling of": lambda: forms.get(row["Variant_Of_Key"], ""),
        "Regions": lambda: ", ".join(unquote(tag.rsplit(":", 1)[1]) for tag in row["Tags"].split() if tag.startswith("dialect:")),
        "Donor": lambda: row["Borrowed_From_Key"],
    }.get(column, lambda: row.get(column, ""))()


@pytest.mark.parametrize("column", sorted({line["column"] for line in KNOWN}))
def test_known_words(made, column):
    """A word, its article where several are spelled alike, and what its row has to say: a line for every mistake that was found.

    ``is`` wants the whole value, ``has`` and ``lacks`` a part of it, one of several origins or base words. ``Row`` only asks whether
    there is such a word.
    """
    by_form = defaultdict(list)
    for name, row in BY_KEY.items():
        by_form[row["Form"]].append((name, row))
    missed = []
    for line in KNOWN:
        if line["column"] != column:
            continue
        place = re.compile("p" + line["article"].replace(":", ":e") + r"(?::|$)") if line["article"] else re.compile("")
        found = [of_known_word(row, column, made[0]) for name, row in by_form[line["word"]] if place.match(name)]
        part = {"Entries": "|", "Bases": " + "}.get(column)
        met = {
            "is": lambda: line["value"] in found,
            "has": lambda: any(line["value"] in value for value in found) if line["value"] else bool(found),
            "lacks": lambda: bool(found) and not any(line["value"] in (value.split(part) if part else value) for value in found) if column != "Row" else not found,
        }[line["test"]]()
        if not met:
            missed.append((line, found))
    assert not missed


def test_every_mistake_of_the_samples_has_a_line_among_the_known_words():
    named = {(f"{page}:{entry}", word) for review in outputs.REVIEWS for kind in review["classes"]
             for page, entry, word in re.findall(r"(\d+)\.(\d+) ([^\s,()]+)", kind)}
    known = {line["word"] for line in KNOWN}
    assert len(named) == 43 and not {word for _, word in named} - known
    # the book has all of them where the sample found them, except for one that it does not print
    assert [word for place, word in named if not any(re.match(rf"p{place.replace(':', ':e')}(?::|$)", name) and row["Form"] == word for name, row in BY_KEY.items())] == ["nīrnāyi"]


def test_the_samples():
    rounds = MANIFEST["seeded_sample_history"]
    assert [40 - each["material_errors"] for each in rounds] == [36, 39, 34, 37, 35, 38, 38, 36, 38, 37, 39, 35, 38, 40, 39, 39, 40, 39, 40]
    drawn, verdicts = read(PKG / "sample.csv"), read(PKG / "sample-review.csv")
    assert [line["Unit_ID"] for line in drawn] == [line["Unit_ID"] for line in verdicts] and len(drawn) == 40
    assert {line["Material_Error"] for line in verdicts} == {"no"}
    for line in drawn:                                                                                               # the verdict is on the rows as installed
        for shown in json.loads(line["Rows"]):
            shown.pop("Entries", None)
            assert all(BY_KEY[short(shown["Entry_Key"])][field] == value for field, value in shown.items()), line["Unit_ID"]


# ------------------------------------------------------------------ fields


def test_meanings_are_clean():
    signs = {sign for line in read(PKG / "works.csv") for sign in [line["Siglum"], *line["Spellings"].split("|")] if sign}
    cited = re.compile(r"(?<!\w)(?<!A\.)(?<!A\. )(?:" + "|".join(map(re.escape, sorted(signs, key=len, reverse=True))) + r")(?!\w)")
    labels = re.compile(r"\b(?:No|So|Palg|Trav|Cal|Mpl|Nasr|V1|V2|vu|loc|prov|obsc|hon|med|astr|mod|fig|met|esp|opp|prh|N\. pr|T|M|C|Te|Tu|S|Tdbh)\.(?! ?[A-Z]\b)")
    names = {line["printed"] for line in read(PKG / "names.csv")} - {line["shown"] for line in read(PKG / "names.csv")}
    for name, row in BY_KEY.items():
        gloss = row["Gloss"]
        assert not cited.search(gloss) and not labels.search(gloss), (name, gloss)
        assert not re.search(r"[<>&æœÆŒ“”‘’{}\[\]=√]|[\u0d00-\u0d7f]", gloss), (name, gloss)
        assert not re.search(r"(?:^| )(?:the|an?|of the|and the|No|So)$|[,;:(]$|^[,;:.)?]", gloss) or gloss in (
            "the sound or letter a", "(1) one, the same; (2) some; (3) a, an; (4) the"), (name, gloss)
        assert not re.fullmatch(r"\([^()]*\)", gloss) and gloss.count("(") == gloss.count(")"), (name, gloss)
        assert not re.search(r"[a-z]{3}(?<!\betc)\. [a-z]", gloss), (name, gloss)                                     # two meanings stand apart by ";"
        assert not names & set(re.findall(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])+", gloss)), (name, gloss)             # one spelling for each name
        numbers = [int(number) for number in re.findall(r"(?:^|; |: )\((\d+)\) ", gloss)]
        assert numbers == list(range(1, len(numbers) + 1)) and len(numbers) != 1, (name, gloss)


def test_the_book_s_doubts_are_kept():
    """"(?)" behind an English word: once 16 of 27 were lost. The three left are behind the translation of an example."""
    places = []
    for article in AUDIT:
        for number, paragraph in enumerate(article["text"].split("¶")):
            if re.search(r"[A-Za-z] ?\(\?\)", paragraph):
                start = "p" + article["article"].replace(".", ":e") + (f":sub:{number}" if number else "")
                if not any("?" in row["Gloss"] + row["Etymology"] + row["Notes"] for name, row in BY_KEY.items() if name == start or name.startswith(start + ":")):
                    places.append(start)
    assert places == ["p279:e1:sub:5", "p950:e1:sub:9", "p1003:e2:sub:2"]


def test_no_word_stands_twice_in_an_article():
    seen = defaultdict(list)
    for name, row in BY_KEY.items():
        if row["Gloss"]:
            seen[re.match(r"p\d+:e\d+", name)[0], row["Form"], row["Gloss"]].append(name)
    assert not [names for names in seen.values() if len(names) > 1]


def test_remarks_on_origin_are_clean():
    for name, row in BY_KEY.items():
        text, gloss = row["Etymology"], row["Gloss"]
        if not text:
            continue
        assert re.match(r"[A-Z]|=|<i>|\(\d(?:, \d)*\) |‘", text) and text[-1] in ".?!", (name, text)
        assert text.count("<i>") == text.count("</i>") and not re.search(r"<(?!/?i>)|[&“”\"]|[\u0d00-\u0d7f]|,,|;;|  |⟨|⟩", text), (name, text)
        assert not re.search(r"‘(?:an?|to|b|etc|past|pl|the|or|and)\.?’", text), (name, text)                        # a meaning cut off behind its first word
        assert not re.search(r"</i>\? ‘|(?:^|; )\?", text), (name, text)                                            # the doubt stands behind word and meaning
        assert all(f"({number}) " in gloss for number in re.findall(r"(?:^|; )\((\d)\)", text)), (name, text, gloss)


def test_notes_are_clean():
    for name, row in BY_KEY.items():
        text, gloss = row["Notes"], row["Gloss"]
        parts = text.split("; ")
        assert len(parts) == len(set(parts)), (name, text)
        assert text.count("<i>") == text.count("</i>") and text.count("(") == text.count(")"), (name, text)
        assert not re.search(r"<(?!/?i>)|[&“”\"]|[\u0d00-\u0d7f]|  |⟨|⟩|\.$", text), (name, text)
        assert all(f"({number}) " in gloss for number in re.findall(r"(?:^|; )\((\d)\)", text)), (name, text, gloss)


def test_tags_and_dialects_are_registered():
    dialects = {line["Tag"] for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for row in ROWS for tag in row["Tags"].split())
    assert all(tag in GRAMMATICAL_TAGS | GENDER_TAGS | dialects or tag.startswith("loan:") for tag in used)
    assert {unquote(tag.rsplit(":", 1)[1]): count for tag, count in used.items() if tag.startswith("dialect:")} == {
        "South Malabar": 895, "North Malabar": 671, "Palghat": 276, "Travancore": 58, "Mappila": 58, "Nasrani": 35, "Calicut": 30,
        "Cochin": 15, "Eranad": 12, "Cannanore": 12, "Vettattunad": 11, "Kadattanad": 4, "Kolattunad": 3, "Tellicherry": 2, "Malappuram": 2, "Talipparamba": 1}
    assert {tag.split(":")[2] for tag in used if tag.startswith("dialect:")} == REGIONS and len(REGIONS) == 16
    for row in ROWS:                                                                                                 # a tag for the language makes it a loan
        assert ("loanword" in row["Tags"].split()) == ("loan:" in row["Tags"]), row["Entry_Key"]


# ------------------------------------------------------------------ sounds


def profile():
    with (ROOT / "conversion/gundert-malayalam.txt").open(encoding="utf-8", newline="") as handle:
        return {line["Grapheme"]: line["IPA"] for line in csv.DictReader(handle, delimiter="\t")}


def convert(form, rules):
    out, signs = [], sorted(rules, key=len, reverse=True)
    for word in form.split(" "):
        made = ""
        while word:
            sign = next((sign for sign in signs if word.startswith(sign)), None)
            made, word = (made + rules[sign], word[len(sign):]) if sign else (made + "�", word[1:])
        out.append(made)
    return " ".join(out)


def test_the_sound_profile_knows_every_sign():
    rules = profile()
    forms = {row["Form"]: convert(row["Form"], rules) for row in ROWS}
    assert not [form for form, house in forms.items() if "�" in house]
    assert {rule for rule in rules for form in forms if rule in form} == set(rules), "a rule that no word needs"
    assert {form: forms[form] for form in ("kr̥ṣṇan", "maḻa", "ñaṅṅaḷ", "veṟṟila", "duḥkham", "saṁsāram")} == {
        "kr̥ṣṇan": "kr̩ṣṇan", "maḻa": "maṛ̆a", "ñaṅṅaḷ": "ñaŋŋaḷ", "veṟṟila": "veṟṟila", "duḥkham": "duḣkʰam", "saṁsāram": "saṁsāram"}


# ------------------------------------------------------------------ texts that are cited


def test_references_to_texts():
    signs = {line["Siglum"]: line for line in read(PKG / "works.csv")}
    registered = {line["Siglum"] for line in read(ROOT / "data/texts/sigla.csv") if line["Source"] == "gundert1872"}
    assert len(CITED) == 33469 and {short(line["Entry_Key"]) for line in CITED} <= set(BY_KEY)
    assert {line["Siglum"] for line in CITED} <= set(signs) and len({line["Siglum"] for line in CITED}) == 112
    assert {line["Siglum"] for line in CITED} <= registered
    assert len({tuple(line.values()) for line in CITED}) == len(CITED) and all(re.fullmatch(r"(?:\d+(?:, \d+)*)?", line["Locator"]) for line in CITED)


# ------------------------------------------------------------------ links


def test_relations():
    """A spelling hangs on a main spelling and has no other link; no word is made from itself, also not by a detour."""
    for name, row in BY_KEY.items():
        assert bool(row["Variant_Of_Key"]) + bool(row["Borrowed_From_Key"]) + bool(row["Derivation_Parent_Keys"]) <= 1, name
        path = [name]
        while up := short(row["Variant_Of_Key"] or row["Derivation_Parent_Keys"].split("|")[0]):
            assert up in BY_KEY and up not in path, (path, up)
            assert not row["Variant_Of_Key"] or not BY_KEY[up]["Variant_Of_Key"], name
            path.append(up)
            row = BY_KEY[up]


def test_who_made_a_link():
    """Link_Source is empty where the book states the link. Elsewhere it ends in the version of Claude that made it, behind the
    work that has the source word of a loan."""
    made = Counter()
    for name, row in BY_KEY.items():
        if row["Borrowed_From_Key"]:
            assert row["Link_Source"] == "" or re.fullmatch(rf"(?:[a-z][\w-]*\[[^\]]+\];)*{CLAUDE}", row["Link_Source"]), name
            made["loan", bool(row["Link_Source"])] += 1
        elif row["Derivation_Parent_Keys"]:
            assert row["Link_Source"] in ("", CLAUDE), name
            made["base word", bool(row["Link_Source"])] += 1
        else:
            assert not row["Link_Source"], name                                                                      # the book states every second spelling
    assert made == {("loan", False): 606, ("loan", True): 131, ("base word", False): 21364, ("base word", True): 2868}
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    assert bibliography.count(f"{{{CLAUDE},") == bibliography.count("{gundert1872,") == bibliography.count("{dalgado1936,") == 1


def test_targets_exist():
    """Every entry of Turner, DEDR and DBIA, every set of Jambu's own, and every source word in another dictionary or in a list of records is there."""
    numbers = {line["ID"] for line in read(ROOT / "data/cdial/params.csv", ["ID"])}
    addenda = {line["Addendum_ID"] for line in read(ROOT / "cldf/merges.csv")}                                       # they only lead to the main entry
    sets = {line["ID"] for work in ("dedr", "dbia") for line in read(ROOT / f"data/{work}/params.csv", ["ID"])}
    records = {line["ID"] for path in (ROOT / "data/other/params").glob("*.csv") for line in read(path, ["ID"])}
    origins, lent = Counter(), read(PKG / "donors.csv")
    for line in read(PKG / "links.csv"):
        entry = line["origin"].partition(":")[0]
        if line["origin"].startswith("loan:"):
            origins["language"] += 1
        elif line["origin"].startswith("p"):
            assert line["origin"] in BY_KEY, line
            origins["word"] += 1
        elif entry[0].isdigit():
            assert re.match(r"\d+[a-z]?", entry)[0] in numbers and entry not in addenda, line
            origins["Turner"] += 1
        elif entry.startswith("loan-"):
            assert entry in records, line
            origins["record"] += 1
        elif entry.startswith("j"):
            assert entry in links.families(), line
            origins["own set"] += 1
        else:
            assert entry in sets, line
            origins["DEDR" if re.match(r"d\d", entry) else "set of loans"] += 1
    assert origins == {"DEDR": 7014, "Turner": 5047, "word": 2812, "set of loans": 380, "language": 325, "record": 13, "own set": 1}
    there = {key for path in (ROOT / "data/other/forms").glob("*.csv") for key in re.findall(
        rf"(?<![^,])(?:{'|'.join(sorted({re.escape(line['source'].split(':')[0]) for line in lent if not line['source'].startswith('id:')}))}):[^,]+(?=,)",
        path.read_text(encoding="utf-8"))} if lent else set()
    missing = [line for line in lent if (line["source"].removeprefix("id:") not in records if line["source"].startswith("id:") else line["source"] not in there)]
    assert len(lent) == 737 and not missing


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """What a build made of this source: the words by Entry_Key, the links that start there, and the addresses of all records."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        # not the source words of other languages that Gundert names, and no set of Jambu's own that one of his words heads
        forms = {line["ID"]: line for line in csv.DictReader(handle)
                 if line["Language_ID"] == "Malayalam" and "gundert1872[" in line["Source"] and line["Status"] != "entry"}
    if not forms:
        pytest.skip("cldf/ was built before this source was added")
    lenders, keys, elsewhere = {row["Borrowed_From_Key"] for row in ROWS}, {}, {}
    for line in read(ROOT / "data/form-identities.csv"):
        if line["Form_ID"] in forms:
            keys[line["Form_ID"]] = short(line["Source_Key"])
        elif line["Source_Key"] in lenders:
            elsewhere[line["Source_Key"]] = line["Form_ID"]
    found = defaultdict(set)
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in forms:
                found[keys[edge["Child_ID"]]].add((edge["Kind"], edge["Parent_ID"], edge["Source"]))
    ids = {line["Legacy_ID"]: line["Form_ID"] for line in read(ROOT / "cldf/form-id-aliases.csv")} | elsewhere
    return {keys[ident]: form for ident, form in forms.items()}, found, ids


def test_every_row_survives_the_build(compiled):
    forms, _, _ = compiled
    rules = profile()
    assert set(forms) == set(BY_KEY)
    for name, form in forms.items():
        row = BY_KEY[name]
        assert all(form[field] == row[field] for field in ("Native", "Etymology", "Source")) and form["Description"] == row["Notes"], name
        assert (form["Original"], form["Form"]) == (row["Form"], convert(row["Form"], rules)), name
        assert set(form["Tags"].split()) - set(row["Tags"].split()) <= {"uncertain"} and set(row["Tags"].split()) <= set(form["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    forms, found, ids = compiled
    donors = {ids.get(line["Set_ID"], line["Set_ID"]): line["Donor_ID"]
              for line in read(ROOT / "data/dravidian-loan-sets.csv") if line["Decision"] == "loan"}

    def stated(lines):
        out = defaultdict(set)
        for line in lines:
            # a build turns a word under a set of loans into a loan of the word behind the set
            kind, entry = ("borrowed", donors[line["Etymon_ID"]]) if line["Etymon_ID"] in donors else (line["Kind"], line["Etymon_ID"])
            out[line["Form_ID"]].add((kind, ids.get(entry, article(entry)), line["Source"]))
        return out

    own, later = stated(OWN), stated(LATER)
    for name, row in BY_KEY.items():
        ident, lender = forms[name]["ID"], row["Borrowed_From_Key"].removeprefix("id:")
        parents = [forms[short(parent)]["ID"] for parent in row["Derivation_Parent_Keys"].split("|") if parent]
        expected = own[ident] | {("component" if len(parents) > 1 else "derived", parent, row["Link_Source"]) for parent in parents}
        if row["Variant_Of_Key"]:
            expected.add(("variant", forms[short(row["Variant_Of_Key"])]["ID"], ""))
        if lender:
            expected.add(("borrowed", ids.get(lender, lender), row["Link_Source"]))
        # Jambu's own sets have their own sources and tests, and links that were added later wait for the next build
        links_there = {link for link in found[name] if link[:2] not in own_set_links(ident)}
        assert links_there in (expected, expected | later[ident]), name
