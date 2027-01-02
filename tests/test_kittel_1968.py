"""Kittel, Kannada-English Dictionary (revised edition, 1968-71): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short articles in the book's style. The installed files
are checked against what the importer builds from the records, against the tables of decisions made by hand, and against the
entries of the other works that they are linked to.
"""

import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pytest

import _package_modules
from compiled import as_built, own_set_links
from gloss_policy import public_gloss
from tags import GENDER_TAGS, GRAMMATICAL_TAGS
from unify_cldf import section_entry

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/kittel_kannada_1968"
STEM = "20261231-kittel-kannada"
_PACKAGE, (extract, formation, import_source, kannada, model, parse, rows) = _package_modules.load(
    PKG, "extract", "formation", "import_source", "kannada", "model", "parse", "rows")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, fields=None, delimiter=","):
    opened = gzip.open(path, "rt", encoding="utf-8", newline="") if str(path).endswith(".gz") else open(path, encoding="utf-8", newline="")
    with opened as handle:
        return list(csv.DictReader(handle, fields, delimiter=delimiter))


ROWS = read(ROOT / f"data/other/forms/{STEM}.csv", rows.COLUMNS)
BY_KEY = {row["Entry_Key"].removeprefix("kittel1968:"): row for row in ROWS}
AUDIT = read(PKG / "audit.csv.gz")
LINKS = {line["Entry"]: line for line in read(PKG / "links.tsv", delimiter="\t")}
PLACES = {line["Target"]: line["Source"] for line in read(PKG / "cited.tsv", delimiter="\t")}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
LINK_FIELDS = import_source.LINK_FIELDS
OWN_SET = re.compile(r"(id:)?j\d+")                       # the targets in links.tsv that are sets of Jambu's own: j75, id:j15
CLAUDE = "claude-opus-5-6"
# They name source words that Turner lacks, such as Persian chādar 'sheet'
OTHER_DICTIONARIES = ("20220913-kholosi", "20260725-bashir-khowar", "20260912-keed", "20260913-zoller-linguistic-data",
                      "20260914-sheth", "20261231-callewaert-bhakti", "20261231-sen-bengali",
                      "20261231-molesworth-marathi", "20261231-tamil-lexicon", "20261231-platts-urdu",
                      "20261231-platts-urdu-persoarabic", "20261231-mcgregor-hindi", "20261231-gwynn-telugu",
                      "20261231-sircar-ieg", "20270101-steingass-persian", "20270101-tulpule-old-marathi-rest",
                      "20270102-macdonell-sanskrit")


@pytest.fixture(scope="module")
def built():
    """What the importer makes of the records and the tables beside them."""
    return import_source.build()


# ------------------------------------------------------------------ short articles

_KANNADA = "[\u0c80-\u0cff]"


def as_on_dsal(text):
    """DSAL's tags: <b> for the roman headword, one <kn> for a run of Kannada words with the signs between them."""
    text = re.sub(r"\*([^*]+)\*", r"<b>\1</b>", text)
    return re.sub(rf"-?{_KANNADA}+-?(?:[ .,-]+{_KANNADA}+-?)*", r"<kn>\g<0></kn>", text) + "</span>"


def record(article, ident="p1000:e1"):
    head, _, body = article.partition(" | ")
    out = parse.parse(ident, f"<b>{head.strip('~*')}</b>", as_on_dsal(body))
    return {"id": ident} | extract._compact(out | {"added": head.startswith("*")})


def build(*articles, members=(), without=("Language_ID", "Source", "Link_Source"), **tables):
    """The rows of short articles, "headword | *roman.* text", without the empty fields and with the keys e1, e2 …

    "~" before the headword stands for small type and "*" for the star of the revised edition. ``tables`` are lines of the
    tables made by hand.
    """
    records = [record(article, f"p1000:e{number}") for number, article in enumerate(articles, 1)]
    layout = {each["id"]: (1000, 1, "loan" if article.startswith("~") else "native") for each, article in zip(records, articles)}
    named = ("headwords", "compounds", "same", "apart", "anchors", "links")
    words = model.Dictionary(records, layout, *(tables.get(name, []) for name in named))
    words.connect()
    made = formation.Formation(words, tables.get("formed", []), tables.get("parts", []))
    out = rows.Rows(words, list(members), made, tables.get("cited", []))
    out.build()
    keys = ("Entry_Key", "Variant_Of_Key", "Derivation_Parent_Keys")
    return [{
        field: value.replace("kittel1968:p1000:", "") if field in keys else value
        for field, value in row.items() if value and field not in without
    } for row in out.rows]


def by_key(*articles, **tables):
    return {row["Entry_Key"]: row for row in build(*articles, **tables)}


# ------------------------------------------------------------------ reading an entry


@pytest.mark.parametrize("article, gloss", [
    # the first meaning has no number, the others have one with a comma; citations and regions are left out
    ("ಅಡಿ | *aḍi. 2.* the foot (Śmd. 215). 2, a foot (measure; My.).", "(1) the foot; (2) a foot (measure)"),
    # the number of the homonym can stand outside the bold type
    ("ಕಿಱು | *kir̤u.* 1. small. (Śmd. 215).", "small"),
    # the object of a verb and an explanation in brackets belong to the meaning
    ("ಕಲಿಸು | *kalisu. 1.* to cause to be mixed; to mix (as rice with curds, etc.).", "to cause to be mixed; to mix (as rice with curds, etc.)"),
    ("ಅಡಿಸು | *aḍisu.* (v. i., as the skin of animals, My.; as Indian rubber, My.) to stretch.", "(as the skin of animals; as Indian rubber) to stretch"),
    # a Kannada word inside a meaning is written in roman letters
    ("ಒಗ್ಗು | *oggu.* emitting (or appearing with) ಛಮ.", "emitting (or appearing with) chama"),
    # quotations are left out, and the meaning goes on after them
    ("ಅಗಲ್ | *agal. 1.* to be spacious. 2, to separate from. ಮನೆಯಿನ್ದ ಅಗಲದೆ ಇರು! (Bp. 14, 2).", "(1) to be spacious; (2) to separate from"),
    ("~ಖಾನ | *khāna.* H. a place. 2, a chest. (Mhr. ಖಾನಾ; H.).", "(1) a place; (2) a chest"),
    # a botanist's initials are not the labels of a language or a region: "C." means common, "Br." Brown's Telugu dictionary
    ("ಎಕ್ಕೆ | *ekke.* the plant Calotropis gigantea R. Br. 2, the plant Mucuna pruriens D. C. (C.; My.).",
     "(1) the plant Calotropis gigantea R. Br.; (2) the plant Mucuna pruriens D. C."),
    # small words in brackets and Kittel's mark of doubt belong to the meaning, the place of a word in a text does not
    ("ಒಡರ್ | *oḍar.* to put to (or in). 2, hiding (?); calling (?). (ಅವುತೆ Ct. I, 48). 3, sideways (My. in compounds)."
     " 4, to lie (one Ch. MS. in its v. 27).",
     "(1) to put to (or in); (2) hiding (?); calling (?); (3) sideways (in compounds); (4) to lie"),
    # a sense that is repeated word for word is given once, and quotation marks around the whole of it go
    ("ಆರಮ್ಭಿಸು | *ārambhisu.* to begin (v. t., My.); to begin (v. i., My.).", "to begin"),
    ("ಸಿವಿಲ್ | *sivil.* \"civil\" (My.; Si. 55). [E.].", "civil"),
])
def test_meanings(article, gloss):
    assert build(article)[0]["Gloss"] == gloss


def test_a_blank_before_a_letter_of_its_own_is_an_error_of_the_digital_text():
    assert record("ಕಿ ಱು | *kir̤u. 1.* small.")["native"] == "ಕಿಱು"


def test_references_take_their_numbers():
    assert record("ಆಟ | *āṭa.* = ಆಡು 1 & 2.")["equals"] == [["ಆಡು", "1"], ["ಆಡು", "2"]]
    assert record("ಇಱುಕು | *ir̤uku.* = ಇಱು 1 No. 2.")["equals"] == [["ಇಱು", "1", False, [2]]]
    assert record("ಪುಲಿ | *puli.* = ಹುಲಿ, etc. a tiger.")["equals"] == [["ಹುಲಿ", "", True]]


@pytest.mark.parametrize("article, expected", [
    ("ಮನೆ | *mane.* a house. (T., M. ಮನೈ; Te. ಮನಿಕಿ dwelling).", "cf. Tamil, Malayalam manai; Telugu maniki, dwelling"),
    # the digital text has lost the semicolon before a language and the comma before an English word in some 350 places
    ("ಅಕ್ಕಿ | *akki.* rice. (T., M. ಅರಿ Te. ವರಿ; Mhr. ತಾಂದುಳ rice).", "cf. Tamil, Malayalam ari; Telugu vari; Marathi tānduḷa, rice"),
    # a stop between a word and its meaning, or at the end, is a slip of the digital text
    ("ಕಲಿ | *kali.* to turn sour. (Te. ಕಡಿ. to grow thick; T. ಕಾಣ್, to see; Tu. ನೊಲ್ಲು, a kind of water-snake.).",
     "cf. Telugu kaḍi, to grow thick; Tamil kāṇ, to see; Tulu nollu, a kind of water-snake"),
    # regions, texts and notes of the revised edition are no comparisons
    ("ಮಸೆ | *mase.* to rub. (Śmd. 358; My.; Mhr.; Tu.; [Cv. 1171]).", "cf. Marathi; Tulu"),
    # a word without a language is of the language before it, unless it is the Kannada explanation of a text
    ("ಚಪಟೆ | *capaṭe.* flatness. (Mhr. ಚಪಟಾ; ಚಾಪಟೀ, any thing beaten flat; Te. ಚಪ್ಪಟೆ).",
     "cf. Marathi capaṭā; cāpaṭī, any thing beaten flat; Telugu cappaṭe"),
    ("~ಜಾಜಮ | *jājama.* a carpet. (Mhr., H. ಜಾಜಮ; ಆಸನ Cb.).", "cf. Marathi, Hindustani jājama"),
    # Kannada words and those of other languages in one list
    ("ಸವಿ | *savi. 2.* to taste. (C.; cf. ಚಪ್ಪರಿಸು 1, T. ಚುವೈ, M. ಚುವೆ).", "cf. capparisu 1, Tamil cuvai, Malayalam cuve"),
])
def test_words_of_other_languages(article, expected):
    assert build(article)[0]["Etymology"] == expected


def test_words_of_other_languages_behind_a_compound():
    found = by_key("ಅಱಿ | *ar̤i. 2.* knowledge. — ಅಱಿಮರುಳ್. a person bewildered by knowledge. (Tu. ಅರಿಮರ್ಲೆ; cf. ಮರುಳ್).",
                   "ಕಳ | *kaḷa. 3.* confusion. — ಕಳವಳ. confusion of mind. (T. ಕಳವು).", "ಕಳವಳ | *kaḷavaḷa.* see s. ಕಳ 3.")
    assert found["e1:sub:1"]["Etymology"] == "cf. Tulu arimarle; cf. maruḷ"
    # a compound that is also an entry gives no row, and the entry has its comparison
    assert "e2:sub:1" not in found and found["e3"]["Etymology"] == "cf. Tamil kaḷavu"


def test_compounds():
    found = by_key(
        "ಮನೆ | *mane.* a house. see Prvs. s. ಕಟ್ಟು 1. — ಮನೆಗಳ್ಳ. -ಕಳ್ಳ. a house-thief (Bp. 3, 4). — ಮನೆಯಯ್ಯ. -ಅಯ್ಯ. N. (Bp. 61, 19)."
        " — ಮನೆಗೆ ಬಂದ ಅತಿಥಿಗೆ ಅನ್ನ ಇಕ್ಕು. to feed a guest. — ಮನೆಗೆಲಸ. ಆ ಮನೆಗೆಲಸ ಮಾಡು! (Prv.). — ಮನೆತನ. household (My.).",
        "ಕಳ್ಳ | *kaḷḷa.* a thief.", "-ತನ | *-tana.* an affix to form abstract nouns.")
    # the second member is another entry; a sentence and a compound without a meaning give no row
    assert list(found) == ["e1", "e1:sub:1", "e1:sub:2", "e1:sub:5", "e2", "e3"]
    assert found["e1:sub:1"] == {
        "Form": "manegaḷḷa", "Gloss": "a house-thief", "Native": "ಮನೆಗಳ್ಳ", "Etymology": "+ kaḷḷa", "Entry_Key": "e1:sub:1",
        "Derivation_Parent_Keys": "e1|e2", "Tags": "compound"}
    assert found["e1:sub:2"]["Gloss"] == "a proper name" and found["e1:sub:2"]["Tags"] == "compound proper-noun"
    # a word with an affix is a derivative
    assert found["e1:sub:5"]["Tags"] == "derived dialect:Kannada:keed_my:Mysore" and found["e1:sub:5"]["Derivation_Parent_Keys"] == "e1|e3"


@pytest.mark.parametrize("compound, forms", [
    # after a hyphen stands the second member, in brackets too, or only another ending
    ("ನಾಗದಾಳಿ. (-ತಾಳಿ). the prickly pear.", ["nāgadāḷi"]),
    ("ಮೀಮ್ಬುಲಿಗ. (-ಬ್-ಉಲಿಗ). a kingfisher.", ["mīmbuliga"]),
    ("ಕೆನ್ದೂಳ್. -ಳು. red dust.", ["kendūḷ", "kendūḷu"]),
    ("ಕೆನ್ದೂಳ್. - ಳು. red dust.", ["kendūḷ", "kendūḷu"]),
])
def test_what_a_hyphen_after_a_compound_means(compound, forms):
    head = compound.split(".")[0][:2]
    assert [row["Form"] for row in build(f"{head} | *x.* something. — {compound}")[1:]] == forms


def test_forms():
    found = by_key(
        "ಕರೆ | *kare. 1.* = ಕರಿ 4. P. ps. ಕರೆದು, ಕರದು. to call (Śmd. 215).", "ಕರೆದ | *kareda.* P. p. rel. of ಕರೆ 1.",
        "ಅವನು | *avanu.* he; that man. The plural is ಅವರು (My.). ಅವನಿಗೆ, to him.")
    assert (found["e1:inflection:1"]["Form"], found["e1:inflection:1"]["Notes"], found["e1:inflection:1"]["Tags"]) == ("karedu", "past participle of kare", "pp")
    assert found["e1:inflection:1"]["Variant_Of_Key"] == "e1" and found["e1:inflection:2"]["Form"] == "karadu"
    assert found["e3:inflection:1"]["Form"] == "avaru" and found["e3:inflection:1"]["Tags"].split() == ["pl"]


def test_regions_and_notes():
    found = by_key(
        "*ಅಂಕಣ | *aṅkaṇa.* the space between two beams (My.; S. Mhr.).", "ಅಚ್ಚು | *accu. 1.* a mould. 2, a type (My., C.). 3, an axle (Mg.).",
        "ಹಕ್ಕಿ | *hakki.* a bird.", "ಪಕ್ಕಿ | *pakki.* o. r. of ಹಕ್ಕಿ.")
    # a region is a tag only if the whole word is limited to it; "C." is all Kannada people
    assert found["e1"]["Tags"].split() == ["dialect:Kannada:keed_my:Mysore", "dialect:Kannada:keed_smhr:Southern%20Maratha%20country"]
    assert found["e1"]["Notes"] == "added in the revised edition"
    assert found["e2"]["Notes"] == "Mangalore in sense 3" and "Tags" not in found["e2"]
    assert (found["e4"]["Notes"], found["e4"]["Gloss"], found["e4"]["Variant_Of_Key"]) == ("other reading of hakki", "a bird", "e3")


# ------------------------------------------------------------------ the entries among each other


def test_a_meaning_is_taken_from_the_word_that_is_named():
    found = by_key(
        "~ಸಿಂಗಾರ | *siṃgāra.* Tbh. of ಶೃಂಗಾರ. 2, a flower of the areca palm.", "~ಶೃಂಗಾರ | *śṛṃgāra.* ornament.",
        "ಇಱುಕು | *ir̤uku.* = ಇಱು 1 No. 2.", "ಇಱು | *ir̤u. 1.* to throw. 2, to press.",
        "~ಅಂಶಕ | *aṃśaka.* a part. 2, = ಅಂಶ. 3, a coparcener.", "~ಅಂಶ | *aṃśa.* a share.",
        "~ಅಗ್ಗ | *agga. 1.* = ಅರ್ಘ, ದರ. 2, cheap.", "~ಅರ್ಘ | *argha.* price. 2, a respectful offering.")
    assert found["e1"]["Gloss"] == "(1) ornament; (2) a flower of the areca palm"
    assert found["e1"]["Etymology"] == "Tadbhava of śṛiṅgāra" and found["e1"]["Tags"] == "loanword loan:Sanskrit"
    assert found["e3"]["Gloss"] == "to press" and found["e5"]["Gloss"] == "(1) a part; (2) a share; (3) a coparcener"
    assert found["e7"]["Gloss"] == "(1) price; a respectful offering; (2) cheap"
    # a synonym in brackets explains a word only if it means one thing; the word that is named does so in any case
    found = by_key("~ಮನ | *mana.* Tbh. of ಮನಸ್ (ಮನಸ್ Hlā.).", "~ಮನಸ್ | *manas.* the mind. 2, the will.", "ಕಡ | *kaḍa.* (ಮನಸ್ Hlā.).")
    assert found["e1"]["Gloss"] == "(1) the mind; (2) the will" and "Gloss" not in found["e3"]


def test_a_spelling_without_a_meaning_takes_that_of_its_word():
    found = by_key("ಅದಿರಿಸು | *adirisu.* (My.).", "ಅದರಿಸು | *adarisu.* = ಅದಿರಿಸು. to make tremble.",
                   "ಕುದುರೆ | *kudure.* a horse.", "ಕುದುರೆಗಳು | *kuduregaḷu.* plural of ಕುದುರೆ.")
    assert (found["e1"]["Variant_Of_Key"], found["e1"]["Gloss"]) == ("e2", "to make tremble")
    # a plural is no spelling, and its note says what it is
    assert (found["e4"]["Variant_Of_Key"], found["e4"]["Notes"]) == ("e3", "plural of kudure") and "Gloss" not in found["e4"]


def test_an_entry_that_only_refers_takes_the_full_meaning():
    # "anxiety, etc. see s. ಕಳ 3" repeats a part of what stands among the compounds of ಕಳ
    explained = "ಕಳ | *kaḷa. 3.* confusion. — ಕಳವಳ. confusion of mind, anxiety, grief."
    found = by_key(explained, "ಕಳವಳ | *kaḷavaḷa.* anxiety, etc. see s. ಕಳ 3.")
    assert list(found) == ["e1", "e2"] and found["e2"]["Gloss"] == "confusion of mind, anxiety, grief"
    assert found["e2"]["Derivation_Parent_Keys"] == "e1"
    # what says something else is another word, and what refers to nothing stays as it is
    found = by_key(explained, "ಕಳವಳ | *kaḷavaḷa.* a kind of tree. see s. ಕಳ 3.")
    assert found["e2"]["Gloss"] == "a kind of tree" and found["e1:sub:1"]["Gloss"] == "confusion of mind, anxiety, grief"
    assert by_key(explained, "ಕಳವಳ | *kaḷavaḷa.* anxiety, etc.")["e2"]["Gloss"] == "anxiety, etc."


def test_the_spellings_of_one_word_hang_together():
    # "= X, etc." points to the entry that has the full list
    found = by_key("ಪುಲಿ | *puli.* = ಹುಲಿ, etc. a tiger.", "ಹುಲಿ | *huli.* = ಪುಲಿ, ಹುಲು. a tiger.", "~ವ್ಯಾಘ್ರ | *vyāghra.* = ಹುಲಿ. a tiger.")
    assert found["e1"]["Variant_Of_Key"] == "e2" and "Variant_Of_Key" not in found["e2"]
    # one without an entry gets a row, a synonym does not
    assert found["e2:variant:1"]["Form"] == "hulu" and found["e3"]["Etymology"] == "= huli" and "Variant_Of_Key" not in found["e3"]
    # among loans, the spelling with the sounds of Sanskrit is the main one
    found = by_key("~ಪುಱ್ಪವತಿ | *pur̤pavati.* = ಪುಷ್ಪವತಿ. a woman in her courses.", "~ಪುಷ್ಪವತಿ | *puṣpa-vati.* = ಪುಱ್ಪವತಿ. a woman in her courses.")
    assert found["e1"]["Variant_Of_Key"] == "e2" and found["e2"]["Etymology"] == "puṣpa + vati"
    # the word that has an origin is the main one
    link = {"Entry": "p1000:e1", "Word": "ಪುಲಿ", "Target": "d4307", "Evidence": "", "Rule": "DEDR"}
    found = by_key("ಪುಲಿ | *puli.* = ಹುಲಿ, etc. a tiger.", "ಹುಲಿ | *huli.* = ಪುಲಿ. a tiger.", links=[link])
    assert found["e1"]["Parameter_ID"] == "d4307" and found["e2"]["Variant_Of_Key"] == "e1"


def test_what_looks_alike_and_is_not_the_same_word():
    assert model.is_same_word("cavuka", "cauka", False) and model.is_same_word("piṇil", "hiṇilu", True)
    assert not model.is_same_word("dēvatva", "dēvate", False) and not model.is_same_word("gaja", "āne", False)
    # Sanskrit compounds with a synonym in one place
    found = by_key("~ಮಣ್ಡಪವನ | *maṇḍa-pavana.* = ಮಣ್ಡಾನಿಲ. a slow wind.", "~ಮಣ್ಡಾನಿಲ | *maṇḍa-anila.* a slow wind.")
    assert "Variant_Of_Key" not in found["e1"] and found["e1"]["Etymology"] == "maṇḍa + pavana; = maṇḍānila"
    articles = ("ಅಡಕ | *aḍaka.* = ಅಡಗು. the state of being contained.", "ಅಡಗು | *aḍagu.* to be contained.")
    assert by_key(*articles)["e1"]["Variant_Of_Key"] == "e2"
    pair = {"Entry": "p1000:e1", "Word": "ಅಡಕ", "Other": "p1000:e2", "Other_Word": "ಅಡಗು"}
    assert "Variant_Of_Key" not in by_key(*articles, apart=[pair])["e1"]                                       # decided by hand
    # a verb and a noun may be spelled alike, and both have a second spelling of one shape: two words, two rows
    found = build("ಅರಚು | *aracu. 1.* = ಅರಚ್ಚು. to cry aloud.", "ಅರಚು | *aracu. 2.* = ಅರಚ್ಚು. a cry.")
    assert [(row["Entry_Key"], row["Gloss"]) for row in found if ":" in row["Entry_Key"]] == [("e1:variant:1", "to cry aloud"), ("e2:variant:1", "a cry")]
    # a compound that has an entry of its own gets no row, unless apart.tsv says that the entry is another word
    articles = ("ಗೋಣು | *gōṇu.* the neck. — ಗೋಣ. -ಅ 3. a man with a neck.", "ಗೋಣ | *gōṇa.* a man, a male.")
    assert list(by_key(*articles)) == ["e1", "e2"]
    pair = {"Entry": "p1000:e1:sub:1", "Word": "ಗೋಣ", "Other": "p1000:e2", "Other_Word": "ಗೋಣ"}
    assert list(by_key(*articles, apart=[pair])) == ["e1", "e1:sub:1", "e2"]


def test_an_entry_can_be_a_spelling_of_a_compound():
    articles = ("ಕುಡು | *kuḍu.* bent. — ಕುಡುಗೋಲ್. a kind of sickle.", "ಕೋಲ್ | *kōl.* a stick.", "ಕುಡಲು | *kuḍalu.* (corruption of ಕುಡುಗೋಲ್). a kind of sickle.")
    assert "Variant_Of_Key" not in by_key(*articles)["e3"]
    sickle = {"Entry": "p1000:e3", "Word": "ಕುಡಲು", "Other": "p1000:e1:sub:1", "Other_Word": "ಕುಡುಗೋಲ್"}
    assert by_key(*articles, anchors=[sickle])["e3"]["Variant_Of_Key"] == "e1:sub:1"
    with pytest.raises(SystemExit, match="p1000:e1:sub:1 is not ಕೋಲ್"):
        by_key(*articles, anchors=[sickle | {"Other_Word": "ಕೋಲ್"}])


def test_a_spelling_with_an_entry_of_its_own_gets_no_second_row():
    # the entry says of itself that it is the same word, though it hangs elsewhere
    found = by_key("~ಗೋಧಿ | *gōdhi.* = ಗೋದಿ 1. wheat.", "~ಗೋಧೂಮ | *gōdhūma.* wheat.", "~ಗೋದಿ | *gōdi. 1.* Tbh. of ಗೋಧೂಮ. wheat.",
                   "~ಗೋದಿ | *gōdi. 2.* a loom.")
    assert list(found) == ["e1", "e2", "e3", "e4"]
    # neither does a participle
    found = by_key("ಉಡು | *uḍu. 1.* to put on. P. ps. ಉಟ್ಟು 1, ಉಡಿದು.", "ಉಟ್ಟು | *uṭṭu. 1.* P. p. of ಉಡು 1.")
    assert [row["Form"] for row in found.values()] == ["uḍu", "uḍidu", "uṭṭu"] and found["e2"]["Variant_Of_Key"] == "e1"
    # nor a plural whose entry says so, though that is no spelling of the singular and has an origin of its own
    we = {"Entry": "p1000:e2", "Word": "ನಾವು", "Target": "d3647", "Evidence": "", "Rule": "DEDR"}
    articles = ("ನಾನ್ | *nān. 1.* I. its plural is ನಾವು. see Bp. 3, 22.", "ನಾವು | *nāvu.* the plural of ನಾನ್ 1 (C.). we.")
    assert list(by_key(*articles, links=[we])) == ["e1", "e2"]
    assert list(by_key(articles[0], "ನಾವು | *nāvu.* a boat.")) == ["e1", "e1:inflection:1", "e2"]


def test_a_form_takes_no_meaning_from_the_equation_of_another_word():
    """ಕಾವ is a participle of ಕಾ "to guard". The book says "= ಕಾಬ" of another ಕಾವ, which is one of ಕಾಣ್ "to see"."""
    articles = ("ಕಾ | *kā. 1.* to guard.", "ಕಾಬ | *kāba.* seeing.", "ಕಾವ | *kāva.* = ಕಾಬ. relative participle present and future of ಕಾ 1, q. v.")
    assert by_key(*articles)["e3"]["Gloss"] == "seeing"
    pair = {"Entry": "p1000:e3", "Word": "ಕಾವ", "Other": "p1000:e2", "Other_Word": "ಕಾಬ"}
    guarding = by_key(*articles, apart=[pair])["e3"]
    assert "Gloss" not in guarding and guarding["Variant_Of_Key"] == "e1" and "participle" in guarding["Tags"]


@pytest.mark.parametrize("compound, member, others", [
    # the first letter of a second member is voiced after a vowel, or a glide comes in
    ("ಅಡಗಲ್ಲು. a stone lying in the way.", "ಕಲ್ಲು | *kallu.* a stone.", ()),
    ("ಅಗಸೆಯೆಣ್ಣೆ. linseed-oil.", "ಎಣ್ಣೆ | *eṇṇe.* oil.", ()),
    # of homonyms, the one that shares a meaning with the compound, and a verb if something is done
    ("ಕಿಱುಗುಣಿ. a small hole.", "ಕುಣಿ | *kuṇi. 2.* a hole.", ("ಕುಣಿ | *kuṇi. 1.* to dance.",)),
    ("ಅಚ್ಚರಿ ಪುಟ್ಟು. surprise to arise.", "ಪುಟ್ಟು | *puṭṭu. 1.* to be born.", ("ಪುಟ್ಟು | *puṭṭu. 2.* birth.",)),
    # a verb and its participle can be spelled alike and are one word
    ("ತಲೆಗೊಯ್. -ಕೊಯ್. to decapitate.", "ಕೊಯ್ | *koy. 1.* to cut.", ("ಕೊಯ್ | *koy. 2.* P. p. of ಕೊಯ್ 1.",)),
    # a word that only echoes the first has nothing to do with its homonym
    ("ಕೂಲಿನಾಲಿ. dupl. wages, etc.", None, ("ನಾಲಿ | *nāli.* a tube.",)),
    # and the nasal between two members is none
    ("ಮಂಗಲಂಬಾಡು. -ಂ-ಪಾಡು. to sing auspicious songs.", "ಪಾಡು | *pāḍu. 1.* to sing.", ("-ಂ | *-ṃ.* a sign of the accusative.",)),
])
def test_the_second_member_of_a_compound(compound, member, others):
    first = {"ಅಡಗ": "ಅಡ", "ಅಗಸ": "ಅಗಸೆ", "ಕಿಱು": "ಕಿಱು", "ಅಚ್": "ಅಚ್ಚರಿ", "ತಲ": "ತಲೆ", "ಕೂಲ": "ಕೂಲಿ", "ಮಂಗ": "ಮಂಗಲ"}
    head = next(word for start, word in first.items() if compound.startswith(start))
    found = by_key(f"{head} | *x.* something. — {compound}", *filter(None, [member]), *others)
    assert found["e1:sub:1"]["Derivation_Parent_Keys"] == ("e1|e2" if member else "e1")


def test_the_division_of_a_headword():
    found = by_key("ಅಂಗಾಲು | *aṅgālu (aṃ-kālu).* the sole of the foot.", "ಕಾಲು | *kālu.* the foot.", "ಳಳ | *ḷaḷa.* to move about.", "-ಳ | *-ḷa.* a termination.")
    assert "Derivation_Parent_Keys" not in found["e3"]                                                        # not made of two letters ಳ


# ------------------------------------------------------------------ what learned words are made of

VIRTUE = ("~ಧರ್ಮ | *dharma.* virtue.", "~ಆತ್ಮ | *ātma.* the soul.", "~-ತ್ವ | *-tva.* an affix to form abstract nouns.", "~ಅ- | *a-.* a negative prefix.")


@pytest.mark.parametrize("article, parents, kind", [
    ("~ಧರ್ಮಾತ್ಮ | *dharma-ātma.* a virtuous man.", "e2|e3", "compound"),
    ("~ಧರ್ಮತ್ವ | *dharma-tva.* virtuousness.", "e2|e4", "derived"),                   # the last part is a suffix
    ("~ಅಧರ್ಮ | *a-dharma.* vice.", "e5|e2", "compound"),
    ("~ಧರ್ಮಕ್ಷಯ | *dharma-kṣaya.* decay of virtue.", "e2", "compound"),              # the other part has no entry
    ("~ಅಪೂರ್ವ | *a-pūrva.* unprecedented.", None, ""),                               # a prefix alone says nothing
    ("~ಧರ್ಮಿಷ್ಠ | *dharmiṣṭha.* (fr. ಧರ್ಮ). very virtuous.", "e2", "derived"),        # the book names the base
    ("~ಧರ್ಮಾತ್ಮ | *dharma-ātma.* Tbh. of ಧರ್ಮ. a virtuous man.", "e2", ""),            # what the book calls the source goes first
])
def test_what_a_learned_word_is_made_of(article, parents, kind):
    made = by_key(article, *VIRTUE)["e1"]
    assert (made.get("Derivation_Parent_Keys") or made.get("Variant_Of_Key")) == parents
    assert made["Tags"].replace(" loan:Sanskrit", "") == f"{kind} loanword".strip()


def test_of_several_entries_the_table_names_the_one_that_is_meant():
    articles = ("~ಕಾಲಮಾನ | *kāla-māna.* a measure of time.", "~ಕಾಲಸರ್ಪ | *kāla-sarpa.* a black snake.", "~ಕಾಲ | *kāla. 1.* time.",
                "~ಕಾಲ | *kāla. 2.* black.", "~ಮಾನ | *māna.* a measure.", "~ಸರ್ಪ | *sarpa.* a snake.", "ಸರ್ಪ | *sarpa. 2.* a native word.")
    parents = lambda found: [found[name]["Derivation_Parent_Keys"] for name in ("e1", "e2")]
    assert parents(by_key(*articles)) == ["e5", "e6"]                                 # "time" or "black"? no link to either
    usual = {"Word": "", "Part": "kāla", "Place": "first", "Entry": "p1000:e3", "Native": "ಕಾಲ"}
    snake = usual | {"Word": "p1000:e2", "Entry": "p1000:e4"}
    assert parents(by_key(*articles, parts=[usual, snake])) == ["e3|e5", "e4|e6"]
    assert parents(by_key(*articles, parts=[usual, snake | {"Entry": "", "Native": ""}])) == ["e3|e5", "e6"]      # neither of them
    # the number that the book prints with a part needs no line
    assert parents(by_key(articles[0].replace("kāla-", "kāla 2-"), *articles[1:])) == ["e4|e5", "e6"]
    for line, message in (
        (usual | {"Entry": "p1000:e5"}, "is not ಕಾಲ"),                                # the table is out of step with the entries
        (usual | {"Part": "māna", "Place": "last", "Entry": "p1000:e5", "Native": "ಮಾನ"}, "change nothing"),      # the rule says so too
        (usual | {"Place": "last"}, "change nothing"),
    ):
        with pytest.raises(SystemExit, match=message):
            by_key(*articles, parts=[line])


def test_the_table_corrects_the_links_of_other_words_too():
    articles = ("~ಬಡಿಗೆಕಾಱ | *baḍige-kār̤a.* a staff bearer.", "ಬಡಿಗೆ | *baḍige.* a staff.", "~ಬಡಿಗೆ | *baḍige.* a carpenter.", "-ಕಾಱ | *-kār̤a.* an affix.")
    assert by_key(*articles)["e1"]["Derivation_Parent_Keys"] == "e3|e4"
    staff = {"Word": "p1000:e1", "Part": "baḍige", "Place": "first", "Entry": "p1000:e2", "Native": "ಬಡಿಗೆ"}
    made = by_key(*articles, parts=[staff])["e1"]
    assert (made["Derivation_Parent_Keys"], made["Tags"]) == ("e2|e4", "derived loanword")
    # a native word, whose part is no entry at all
    articles = ("ತಿತ್ತಿಣ | *tit-tiṇa.* the sound of a lute.", "~ತಿಣ | *tiṇa.* grass.")
    assert by_key(*articles)["e1"]["Derivation_Parent_Keys"] == "e2"
    lute = {"Word": "p1000:e1", "Part": "tiṇa", "Place": "last", "Entry": "", "Native": ""}
    made = by_key(*articles, parts=[lute])["e1"]
    assert not made.get("Derivation_Parent_Keys") and not made.get("Tags")


def test_words_formed_with_an_ending():
    articles = ("~ದುರ್ಜನತೆ | *durjanate.* wickedness.", "~ದುರ್ಜನ | *durjana.* a bad man.", "~ತೌರ್ಯತ್ರಿಕ | *tauryatrika.* song, dance and music.",
                "~ತೂರ್ಯ | *tūrya.* a musical instrument.", "~ತ್ರಿಕ | *trika.* a triad.")
    line = lambda entry, word, other, base: {"Entry": f"p1000:{entry}", "Word": word, "Other": f"p1000:{other}", "Other_Word": base}
    wicked, song = line("e1", "ದುರ್ಜನತೆ", "e2", "ದುರ್ಜನ"), line("e3", "ತೌರ್ಯತ್ರಿಕ", "e4", "ತೂರ್ಯ")
    found = by_key(*articles, formed=[wicked, song, song | {"Other": "p1000:e5", "Other_Word": "ತ್ರಿಕ"}])
    assert (found["e1"]["Derivation_Parent_Keys"], found["e1"]["Tags"]) == ("e2", "derived loanword")
    assert (found["e3"]["Derivation_Parent_Keys"], found["e3"]["Tags"]) == ("e4|e5", "compound loanword")
    # a word that hangs on something else needs no line, and two words cannot be formed from each other
    with pytest.raises(SystemExit, match="hang on something else"):
        by_key("~ದುರ್ಜನತೆ | *durjanate.* = ದುರ್ಜನತಾ. wickedness.", articles[1], "~ದುರ್ಜನತಾ | *durjanatā.* wickedness.", formed=[
            wicked, line("e3", "ದುರ್ಜನತಾ", "e2", "ದುರ್ಜನ")])
    with pytest.raises(SystemExit, match="cannot hang on"):
        by_key(*articles, formed=[wicked, line("e2", "ದುರ್ಜನ", "e1", "ದುರ್ಜನತೆ")])


# ------------------------------------------------------------------ who made a link


def test_only_links_that_the_book_does_not_state_name_who_made_them():
    articles = ("~ಗಣ್ಡೂಷ | *gaṇḍūṣa.* a mouthful.", "~ಗಣ್ಡೂಷೆ | *gaṇḍūṣe.* a mouthful.", "~ಗರ್ವ | *garva.* pride.",
                "~ಗರ್ವಿ | *garvi.* proud.", "~ಗರ್ವಿಷ್ಠ | *garviṣṭha.* (fr. ಗರ್ವ). very proud.", "~ಜಾಜಮ | *jājama.* a floor-cloth.",
                "ಜರಗು | *jaragu.* = ಜರ. gold.", "ಜರ | *jara.* gold.", "ಅಡಿ | *aḍi.* the foot. — ಅಡಿಗಲ್ಲು. a foot-stone.")
    line = lambda entry, word, other, base: {"Entry": f"p1000:{entry}", "Word": word, "Other": f"p1000:{other}", "Other_Word": base}
    link = lambda entry, word, target: {"Entry": f"p1000:{entry}", "Word": word, "Target": target, "Evidence": "x", "Rule": "by hand"}
    tables = {
        "links": [link("e3", "garva", "4053"), link("e6", "jājama", "molesworth1857:p313:e1"), link("e9", "aḍi", "d72")],
        "cited": [{"Target": "molesworth1857:p313:e1", "Source": "molesworth1857[p. 313, entry 1]"}],
        "anchors": [line("e2", "ಗಣ್ಡೂಷೆ", "e1", "ಗಣ್ಡೂಷ"), line("e7", "ಜರಗು", "e8", "ಜರ")],
        "formed": [line("e4", "ಗರ್ವಿ", "e3", "ಗರ್ವ"), line("e5", "ಗರ್ವಿಷ್ಠ", "e3", "ಗರ್ವ")],
    }
    found = by_key(*articles, without=(), **tables)
    assert {name: row["Link_Source"] for name, row in found.items() if row.get("Link_Source")} == {
        "e3": "CDIAL[4053];claude-opus-5-6",
        "e6": "molesworth1857[p. 313, entry 1];claude-opus-5-6",
        "e9": "dedr[entry 72];claude-opus-5-6",
        "e2": "claude-opus-5-6",                                                      # a spelling that the book does not name
        "e4": "claude-opus-5-6",
    }
    linked = {name for name, row in found.items() if any(row.get(field) for field in LINK_FIELDS)}
    assert linked - {"e2", "e3", "e4", "e6", "e9"} == {"e5", "e7", "e9:sub:1"}        # "fr. ಗರ್ವ", "= ಜರ", and a printed compound
    for cited in ([], [*tables["cited"], {"Target": "keed2018:p1:c1:e4:donor:1", "Source": "uchida-rajapurohit2018"}]):
        with pytest.raises(SystemExit, match="cited.tsv lacks words of links.tsv, or has others"):
            by_key(*articles, **tables | {"cited": cited})


def test_a_pair_is_the_same_or_apart_but_not_both():
    articles = ("~ವೃತ | *vṛita.* = ಋತ. true.", "~ಋತ | *ṛita.* true.")
    pair = {"Entry": "p1000:e1", "Word": "ವೃತ", "Other": "p1000:e2", "Other_Word": "ಋತ"}
    assert by_key(*articles, same=[pair])["e1"]["Variant_Of_Key"] == "e2"
    with pytest.raises(SystemExit, match="same.tsv and apart.tsv both have"):
        by_key(*articles, same=[pair], apart=[pair])


# ------------------------------------------------------------------ script and spelling


def test_roman_spelling():
    for native, form in {"ಕೃಷ್ಣ": "kṛiṣṇa", "ಸಿಂಹ": "siṁha", "ಅಂಗ": "aṅga", "ದುಃಖ": "duḥkha", "ಕಿಱು": "kir̤u", "ಬಾೞ್": "bāl̤", "ಬಳಿ": "baḷi",
                         "ಕಣ್ಣಂ": "kaṇṇaṁ", "ಐದು": "aidu", "ಔಷಧ": "auṣadha", "ಜ್ಞಾನ": "jñāna"}.items():
        assert kannada.roman(native) == form
    # the sign for r before a consonant stands for r and r̤ alike, and only the roman headword tells them apart
    assert model.printed_form("ಆಟಗಾರ್ತಿ", "āṭa-gār̤ti") == "āṭagār̤ti" and model.printed_form("ಕರ್ತ", "karta") == "karta"
    assert [row["Form"] for row in build("ಉರ್ಬಸ | *urbasa (ur̤basa).* a swelling.")] == ["urbasa", "ur̤basa"]


def profile():
    with (ROOT / "conversion/kittel-kannada.txt").open(encoding="utf-8", newline="") as handle:
        return {line["Grapheme"]: line["IPA"] for line in csv.DictReader(handle, delimiter="\t")}


def convert(form, rules=None):
    rules, out = rules or profile(), []
    signs = sorted(rules, key=len, reverse=True)
    for word in form.split(" "):
        made = ""
        while word:
            sign = next((sign for sign in signs if word.startswith(sign)), None)
            made, word = (made + rules[sign], word[len(sign):]) if sign else (made + "�", word[1:])
        out.append(made)
    return " ".join(out)


def test_the_sound_profile():
    for form, house in {"kṛiṣṇa": "kr̩ṣṇa", "aṅga": "aŋga", "duḥkha": "duḣkʰa", "kir̤u": "kiṟu", "bāl̤": "bāṛ̆", "dharma": "dʰarma", "chala": "cʰala",
                        "siṁha": "siṁha", "-tana": "-tana", "kaḍu keḍu": "kaḍu keḍu"}.items():
        assert convert(form) == house


def test_every_form_has_only_known_signs():
    rules = profile()
    assert not [row["Form"] for row in ROWS if "�" in convert(row["Form"], rules)]
    used = Counter(sign for row in ROWS for sign in rules if sign in row["Form"])
    assert set(used) == set(rules), "a rule that no word needs"


# ------------------------------------------------------------------ installed files


def test_the_installed_files_are_what_the_importer_builds(built):
    assert (ROOT / f"data/other/forms/{STEM}.csv").read_text(encoding="utf-8") == import_source.as_csv(rows.COLUMNS, built.rows, header=False)
    assert AUDIT == [dict(zip(rows.AUDIT_COLUMNS, line)) for line in built.audit]
    assert [tuple(line.values()) for line in read(PKG / "citations.csv.gz")] == built.citations()
    assert MANIFEST == json.loads(json.dumps(import_source.manifest(import_source.statistics(built))))


def test_counts():
    counts = MANIFEST["counts"]
    assert (counts["entries"], counts["rows"], len(ROWS), len(BY_KEY)) == (63439, 90225, 90225, 90225)
    assert counts["entries_by_type"] == {"loan": 44939, "native": 18500} and counts["entries_added_in_the_revised_edition"] == 1262
    assert counts["rows_by_kind"] == {
        "entry": 63419, "compound": 23751, "other spelling": 1853, "inflected form": 943, "form with a meaning of its own": 259}
    # no entry of the book is lost: the twenty without a row are letters, and remarks on how syllables are spelled
    entries = [line for line in AUDIT if line["Kind"] == "entry"]
    assert len({line["Entry"] for line in entries}) == 63439
    assert {line["Entry"] for line in entries if line["Entry"] not in BY_KEY} == rows.LETTERS | rows.SYLLABLES
    # they are numbered on each page of the digital edition without a gap
    numbers = Counter()
    for line in entries:
        page, number = map(int, re.fullmatch(r"p(\d+):e(\d+)", line["Entry"]).groups())
        numbers[page] += 1
        assert number == numbers[page]
    empty = set(range(1, extract.PAGES + 1)) - set(numbers)                           # pages inside one long entry, such as key "hand"
    assert set(numbers) | empty == set(range(1, extract.PAGES + 1)) and len(empty) == 7


def test_every_compound_is_a_row_or_has_a_reason():
    out = Counter()
    for line in AUDIT:
        if line["Kind"] == "compound":
            assert (line["Outcome"] == "row") == (line["Entry"] in BY_KEY), line
            out[line["Rule"] if line["Outcome"] == "no row" else "row"] += 1
    assert out.pop("row") == 23751 and dict(out) == MANIFEST["counts"]["compounds_without_a_row"]
    assert set(out) == {"no meaning", "a sentence", "an entry of its own", "corrected by hand"}


def test_place_and_language_of_every_row():
    places = {line["Entry"]: (int(line["Page"]), int(line["Column"])) for line in AUDIT if line["Kind"] == "entry"}
    for name, row in BY_KEY.items():
        assert row["Language_ID"] == "Kannada" and row["Entry_Key"] == f"kittel1968:{name}"
        page, column = places[re.match(r"p\d+:e\d+", name)[0]]
        assert row["Source"] == f"kittel1968[p. {page}, col. {column}]" and column in (1, 2)
    # DSAL files an entry on the page on which it ends, so its page is that of the print or a later one
    later = Counter(int(re.match(r"p(\d+)", name)[1]) - page for name, (page, _) in places.items())
    assert min(later) == 0 and sum(count for pages, count in later.items() if pages) == 646
    assert [page for page, _ in places.values()] == sorted(page for page, _ in places.values()) and places["p1781:e1"][0] == 1781


def test_fields_are_clean():
    for name, row in BY_KEY.items():
        assert row["Form"] and row["Native"] and row["Form"] == row["Form"].strip(), name
        assert not any(row[field] for field in ("Phonemic", "Cognateset")), name
        # the native spelling is in Kannada script only, the other fields have none of it
        assert re.fullmatch(r"-?[\u0c80-\u0cff\u200c\u200d]+(?:[ -][\u0c80-\u0cff\u200c\u200d]+)*-?", row["Native"]), (name, row["Native"])
        written = "\n".join(row[field] for field in ("Form", "Gloss", "Etymology", "Notes"))
        assert not re.search("[\u0c80-\u0cff�<>\x00-\x09\x0b-\x1f]|&(?:amp|lt|gt);|  |^ | $", written, re.M), (name, written)
        gloss = row["Gloss"]
        assert not re.match(r"[,;:.)=]", gloss) and not gloss.endswith((",", ";", ":", "=")), (name, gloss)
        for meaning in re.split(r"(?:^|; )\(\d+\) ", gloss):
            assert not re.match(r"'s\b|&", meaning) and not re.search(r"\b[Cc]f$", meaning), (name, gloss)
            parts = re.split(r"; (?![^(]*\))", meaning)
            assert len(parts) == len(set(parts)) and not re.fullmatch(r'"[^"]+"', meaning), (name, gloss)
        # the marks of the book's texts and regions, and its cross-references, are no part of a meaning
        assert not re.search(r"\((?:My|C|Śmd|Bp|Te|Tu|Mhr)\.|\bq\. v\.|\bTbh\. of\b|\bP\. p\. of\b|^of No\.", gloss), (name, gloss)
        assert not re.search(r"^(?:common|used)$|\b(?:with this initial|beginning thus)\b", gloss), (name, gloss)
        if gloss.startswith("(1)"):
            numbers = [int(number) for number in re.findall(r"(?:^|; )\((\d+)\) ", gloss)]
            assert numbers[0] == 1 and numbers == sorted(numbers), (name, gloss)


def test_tags_and_dialects_are_registered():
    registered = {line["Tag"] for line in read(ROOT / "cldf/tags.csv")} if (ROOT / "cldf/tags.csv").exists() else set()
    dialects = {f"dialect:{line['Language_ID']}:{line['ID']}:" for line in read(ROOT / "cldf/dialects.csv") if line["Language_ID"] == "Kannada"}
    used = Counter(tag for row in ROWS for tag in row["Tags"].split())
    for tag in used:
        assert (tag in GRAMMATICAL_TAGS | GENDER_TAGS | registered or tag == "loan:Sanskrit" or any(map(tag.startswith, dialects))), tag
    assert {tag.split(":")[2]: count for tag, count in used.items() if tag.startswith("dialect:")} == {
        "keed_my": 14146, "keed_smhr": 1235, "kittel_bd": 66, "kittel_mg": 33}


def test_the_new_dialects():
    found = {line["ID"]: line for line in read(ROOT / "cldf/dialects.csv")}
    for name, latitude, longitude in (("kittel_mg", 12.9, 74.9), ("kittel_bd", 15.5, 75.0)):
        assert found[name]["Language_ID"] == "Kannada"
        assert abs(float(found[name]["Latitude"]) - latitude) < 0.1 and abs(float(found[name]["Longitude"]) - longitude) < 0.1


def test_texts_that_are_cited():
    signs = {line["Siglum"] for line in read(ROOT / "data/texts/sigla.csv") if line["Source"] == "kittel1968"}
    cited = read(PKG / "citations.csv.gz")
    assert list(cited[0]) == ["Entry_Key", "Siglum", "Locator"] and len(cited) == MANIFEST["counts"]["citations"] == 89625
    assert {line["Siglum"] for line in cited} <= signs and len({line["Siglum"] for line in cited}) == 70
    assert {line["Entry_Key"].removeprefix("kittel1968:") for line in cited} <= set(BY_KEY)
    assert len({(line["Entry_Key"], line["Siglum"]) for line in cited}) == len(cited)


# ------------------------------------------------------------------ links


def test_every_row_has_at_most_one_link():
    for name, row in BY_KEY.items():
        assert sum(bool(row[field]) for field in LINK_FIELDS) <= 1, name
        for field in ("Variant_Of_Key", "Derivation_Parent_Keys"):
            for parent in filter(None, row[field].split("|")):
                assert parent.removeprefix("kittel1968:") in BY_KEY and parent != row["Entry_Key"], name
    # no circle: each word leads to one that has no parent in the book
    done = set()
    for name in BY_KEY:
        path = []
        while name and name not in done:
            assert name not in path, path
            path.append(name)
            row = BY_KEY[name]
            name = (row["Variant_Of_Key"] or row["Derivation_Parent_Keys"]).split("|")[0].removeprefix("kittel1968:")
        done.update(path)


def test_targets_exist():
    sets = {line["ID"] for work in ("dedr", "dbia") for line in read(ROOT / f"data/{work}/params.csv", ["ID"])}
    numbers = {line["ID"] for line in read(ROOT / "data/cdial/params.csv", ["ID"])}
    params = ("20260901-nihali-provisional", "20260910-shinaic-donors", "20260911-mewari-donors", "20261231-bhaduri-loan-donors",
              "20261231-dravidian-loan-donors", "20261231-munda-loan-donors", "20261231-odia-tribal-loan-donors",
              "20270101-adivasi-odia-loan-donors", "20270101-burushaski-loan-donors", "20270101-telugu-loan-donors", "extensions_ia")
    fields = ["ID", "Language_ID", "Form", "Gloss", "Source"]
    own = {line["ID"]: line["Source"] for line in read(ROOT / "data/other/params/20270101-kannada-loan-donors.csv", fields)}
    own_sets = {line["ID"] for path in (ROOT / "data/cognate-sets").glob("*.csv") if not path.name.endswith("-words.csv")
                for line in read(path)}
    donors = own | {line["ID"]: line["Source"] for name in params for line in read(ROOT / f"data/other/params/{name}.csv", fields)}
    under = {row["Parameter_ID"] for row in ROWS if row["Parameter_ID"]}
    assert under <= sets | own_sets, sorted(under - sets - own_sets)[:5]
    borrowed = {row["Borrowed_From_Key"] for row in ROWS if row["Borrowed_From_Key"]}
    elsewhere = {key for key in borrowed if not key.startswith("id:")}
    records = {key.removeprefix("id:") for key in borrowed - elsewhere} - own_sets
    # a number of Turner's addenda is good too: the build leads its words to the main entry
    unknown = {name for name in records if name[0].isdigit() and re.match(r"\d+[a-z]?", name)[0] not in numbers}
    lacking = {name for name in records if not name[0].isdigit()}                     # the records of words that CDIAL lacks
    assert not unknown and lacking <= set(donors) and len(own) == 28 and set(own) <= lacking
    # the source words of other dictionaries have rows of their own there, under another language
    there = {row["Entry_Key"]: row for name in OTHER_DICTIONARIES
             for row in read(ROOT / f"data/other/forms/{name}.csv", rows.COLUMNS) if row["Entry_Key"] in elsewhere}
    assert set(there) == elsewhere and "Kannada" not in {row["Language_ID"] for row in there.values()}
    # and cited.tsv says where they stand
    assert PLACES == {name: donors[name] for name in lacking} | {name: row["Source"] for name, row in there.items()}


def test_a_numbered_section_of_a_lettered_entry_can_be_linked():
    """The build once dropped "id:7799q-2", the second word of Turner's entry 7799q, without an error."""
    assert BY_KEY["p1001:e6"]["Borrowed_From_Key"] == "id:7799q-2" and BY_KEY["p1591:e17"]["Borrowed_From_Key"] == "id:12958a-2"
    assert [section_entry(name) for name in ("7799q-2", "13574-2", "13574", "d13-2", "7799q")] == ["7799q", "13574", "", "", ""]


def test_links_come_from_the_table():
    """links.tsv holds every link to another work, and no link that it refuses came in by another way."""
    made = {name: row["Parameter_ID"] or row["Borrowed_From_Key"].removeprefix("id:") for name, row in BY_KEY.items()
            if row["Parameter_ID"] or row["Borrowed_From_Key"]}
    assert made == {name: line["Target"].removeprefix("id:") if OWN_SET.fullmatch(line["Target"]) else line["Target"]
                    for name, line in LINKS.items() if line["Target"]}
    assert (len(made), sum(not line["Target"] for line in LINKS.values())) == (20511, 97)
    for name, line in LINKS.items():
        assert BY_KEY[name]["Form"] == line["Word"] and line["Rule"], name
    assert MANIFEST["counts"]["rows_by_link"] == {
        "formed from other rows": 49904, "other spelling or form of another row": 16716, "borrowed from a headword of CDIAL": 10339,
        "none": 3094, "under an entry of DEDR": 6887, "borrowed from a source word of another dictionary": 2769,
        "under an article of Emeneau and Burrow's list of loans, or of the appendix of DEDR": 316,
        "borrowed from a word that CDIAL lacks": 196, "under a set of Jambu's own, or borrowed from one": 4}


def test_every_link_that_the_book_does_not_state_names_who_made_it():
    """An entry or word of another work, and then the version of Claude that found it; Claude alone for a formation or a
    spelling that the book does not name. An empty Link_Source means that the book says it."""
    rule = {line["Entry"]: line["Rule"] for line in reversed(AUDIT) if line["Kind"] != "="}      # the first line is the row's own
    formed = {line["Entry"] for line in read(PKG / "formed.tsv", delimiter="\t")}
    anchored = {line["Entry"] for line in read(PKG / "anchors.tsv", delimiter="\t")}
    seen = Counter()
    for name, row in BY_KEY.items():
        work, _, version = row["Link_Source"].rpartition(";")
        if row["Parameter_ID"] or row["Borrowed_From_Key"]:
            target = LINKS[name]["Target"]
            if OWN_SET.fullmatch(target):                                             # the set is Claude's work, too
                assert row["Link_Source"] == CLAUDE, name
                seen["a set of Jambu's own"] += 1
                continue
            if target in PLACES:
                assert work == PLACES[target], name
            else:                                                                     # "d1234" → "dedr[entry 1234]"
                assert re.search(r"\d+", work)[0] == re.search(r"\d+", target)[0], name
            assert version == CLAUDE, name
            seen["another work"] += 1
        elif row["Link_Source"]:
            assert row["Link_Source"] == CLAUDE and (rule[name], name in formed, name in anchored) in {
                ("formed from", True, False), ("by hand", False, True)}, name
            seen[rule[name]] += 1
        else:
            assert rule[name] not in ("formed from", "by hand"), name
    assert seen == {"another work": 20507, "a set of Jambu's own": 4, "formed from": 4691, "by hand": 141}


@pytest.mark.parametrize("name, form, source", [
    ("p3:e2", "aṁśa", "CDIAL[2];claude-opus-5-6"),
    ("p1001:e6", "parājita", "CDIAL[7799q-2];claude-opus-5-6"),
    ("p4:e1", "aḥ", "dedr[entry 332];claude-opus-5-6"),
    ("p1330:e23", "mukkir̤i", "dedr[entry 4896(a)];claude-opus-5-6"),
    ("p5:e32", "akkaṭa", "dedr[appendix entry 1];claude-opus-5-6"),
    ("p7:e23", "akrama", "dbia[no. 3];claude-opus-5-6"),
    ("p7:e24", "akrāḷa", "molesworth1857[p. 2, entry 36];claude-opus-5-6"),           # 'frightful', Marathi akrāḷ
    ("p21:e47", "aṅgūra", "platts1884[p. 98, s.v. angūr];claude-opus-5-6"),           # 'grape', a record of data/other/params
    ("p565:e48", "garvi", "claude-opus-5-6"),                                         # the book does not say that it is from garva
    ("p1425:e10", "roḍḍa", "claude-opus-5-6"),                                        # a set of Jambu's own is Claude's work, too
    ("p3:e4", "aṁśacakra", ""),                                                       # it divides the word, aṁśa-cakra
    ("p1:e5", "-a", ""),
])
def test_who_made_the_links_of_known_words(name, form, source):
    assert (BY_KEY[name]["Form"], BY_KEY[name]["Link_Source"]) == (form, source)


def test_the_affixes_that_formation_names():
    """It knows them by the number of their entry; these are the words that stand there."""
    spelled = lambda keys: sorted(BY_KEY[key]["Form"].strip("-") for key in keys)
    assert spelled(formation.ENDINGS) == sorted("vanta tara maya mat tama manta tas dāra giri".split())
    assert spelled(formation.PREFIXES) == sorted(
        "a ati adhi an anu apa api abhi ava ā ud upa kad kā kiṁ ku duḥ dur duś duṣ dus ni niḥ nir niś niṣ nis nī parā pari pra prati vi vī sa"
        " saṁ sam su".split())


def test_what_the_words_are_made_of():
    """formed.tsv, the word that the book names as the source, and the parts of a divided word, in this order."""
    rules = Counter()
    formed = {}
    for line in read(PKG / "formed.tsv", delimiter="\t"):
        formed.setdefault(line["Entry"], []).append(f"kittel1968:{line['Other']}")
    divisions = {}
    with gzip.open(PKG / "records.jsonl.gz", "rt", encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            divisions[record["id"]] = [re.sub(r"\s", "", part) for part, _ in record.get("division", [])]
    for line in AUDIT:
        if line["Kind"] != "entry" or line["Entry"] not in BY_KEY:
            continue
        name, rule, parents = line["Entry"], line["Rule"], BY_KEY[line["Entry"]]["Derivation_Parent_Keys"].split("|")
        if name in formed:
            assert parents == formed.pop(name) and rule in ("formed from", "fr."), name
        elif rule == "division" and line["Type"] == "loan":
            assert line["Evidence"] == " + ".join(divisions[name]) and len(parents) <= len(divisions[name]), name
            rules[len(parents) == len(set(divisions[name]))] += 1
    assert not formed
    assert rules[True] > 19000 and rules[False] < 700                                  # one of its parts is no entry, or a letter


@pytest.mark.parametrize("name, form, gloss", [
    ("p23:e4", "accari", "(1) curious, marvellous, astonishing; (2) a wonder, a marvel; (3) wonder, surprise, astonishment"),
    ("p179:e1", "āse", "(1) wish, desire; lust; expectation, hope; (2) a region, a quarter of the compass"),
    ("p96:e26", "ayvattu", "fifty"),
    ("p1388:e28", "mōm", "bees' wax"),
    ("p1742:e9", "huṭṭa", "a comb (of wax in which bees store their honey)"),         # the book has "birth, etc.", the meaning of huṭṭa 2
    ("p28:e30", "aṭōpu", "control, power"),                                           # the article repeats its headword before the meaning
    ("p1226:e24", "bondi", "(1) the body; (2) a bundle of coir or other rope"),       # the digital text lacks the full stop before "2"
    ("p1628:e11", "siṅgāḍi", "a bow"),                                                # the book misprints "a blow"
    ("p1145:e24", "baramā", "a kind of auger, etc."),                                 # "a kind of anger", Persian barma 'an auger'
    ("p622:e32", "caccariga", "a zealously active man"),                              # "jealously"
    ("p1058:e8", "puligil", "the Indian beech"),                                      # "leech", the tree Pongamia glabra
    ("p440:e18", "kāva", ""),                                                         # of kā 'to guard', not as kāba of kāṇ 'to see'
])
def test_meanings_of_known_words(name, form, gloss):
    """Entries that once had no meaning, or a wrong part of one: most of them only name another word."""
    assert (BY_KEY[name]["Form"], BY_KEY[name]["Gloss"]) == (form, gloss)


@pytest.mark.parametrize("name, form, field, target", [
    ("p171:e16", "ār̤pu", "Parameter_ID", "d407"),                                     # DEDR writes r here, Kittel r̤
    ("p869:e12", "dharaṇi", "Borrowed_From_Key", "id:6744"),
    ("p1070:e2", "peṇal", "Variant_Of_Key", "kittel1968:p1040:e4"),
    ("p391:e25", "karaga", "Borrowed_From_Key", "id:2781"),                           # a water-jar: karaka 'water vessel', not 2782 'hail'
    ("p509:e6", "kēru", "Variant_Of_Key", "kittel1968:p508:e37"),                     # a wall: kēr 1, not kēr 2, the marking-nut tree
    ("p616:e43", "gharaṭṭa", "Borrowed_From_Key", "id:4451"),                         # Turner names it under *gharṣṭra
    ("p373:e31", "kaṇḍita", "Borrowed_From_Key", "id:3797"),                          # certainty: khaṇḍitá, not khaṇḍa
    ("p30:e9", "aṭhara", "Borrowed_From_Key", "id:946"),                              # from Marathi aṭharā 'eighteen'
    ("p1632:e45", "sipāyi", "Borrowed_From_Key", "id:loan-munda-sipahi"),             # a Persian word that Turner lacks
    ("p672:e28", "jattu", "Variant_Of_Key", "kittel1968:p672:e16"),                   # the rarer spelling hangs on jate
    ("p429:e3", "kātari", "Borrowed_From_Key", "keed2018:p287:c2:e12:donor:1"),       # 'assurance', Marathi kʰātărī as in KEED
    ("p843:e24", "durabiṇi", "Borrowed_From_Key", "sen1971bengali:donor:Pers:dūr-bīn"),
    ("p844:e46", "durjanate", "Derivation_Parent_Keys", "kittel1968:p844:e45"),        # formed from durjana 'a bad man'
    ("p403:e39", "karmakṣama", "Derivation_Parent_Keys", "kittel1968:p403:e34|kittel1968:p539:e48"),      # misprinted kamra-kṣama
    ("p303:e8", "ēkāha", "Derivation_Parent_Keys", "kittel1968:p301:e2|kittel1968:p135:e19"),            # ahan "day", not aha "becoming"
    ("p320:e11", "oṇṭegār̤a", "Derivation_Parent_Keys", "kittel1968:p320:e1|kittel1968:p573:e21"),         # "single", not "camel"
    ("p119:e26", "avagūde", "Derivation_Parent_Keys", ""),                                                # a plant; not ava "that man"
    ("p438:e35", "kālamēṣi", "Derivation_Parent_Keys", "kittel1968:p438:e1|kittel1968:p1376:e9"),         # kāla 'black', not 'time'
    ("p895:e34", "nalinākṣa", "Derivation_Parent_Keys", "kittel1968:p895:e19|kittel1968:p9:e11"),         # akṣi 'eye', not akṣa 'die'
    ("p565:e48", "garvi", "Derivation_Parent_Keys", "kittel1968:p565:e45"),            # 'proud', of garva 'pride'
    ("p490:e7", "kṛita", "Borrowed_From_Key", "id:2814"),                              # 'done', inside Turner's article karóti
    ("p1630:e6", "siḍubu", "Parameter_ID", "d2536"),                                  # small-pox, as Tulu śiḍubu, not 2758
    ("p683:e6", "jājama", "Borrowed_From_Key", "molesworth1857:p313:e1"),             # 'a floor-cloth', Marathi j̈āj̈am, as Kittel says
    ("p264:e21", "ūṭu", "Borrowed_From_Key", "id:1900"),                              # from Marathi uṭhṇẽ, which Turner has
    ("p1538:e32", "śumbha", "Borrowed_From_Key", "macdonell:śumbha-1"),               # a demon; Marathi has only the second meaning
    ("p408:e7", "kaliṅga", "Borrowed_From_Key", "id:2935"),                            # a country, and only then the shrike, 2936
    ("p1634:e24", "siluku", "Borrowed_From_Key", "molesworth1857:p791:e70"),          # 'balance in hand', not DEDR 2498 'fall into the hands of'
    ("p1416:e7", "rājisu", "Derivation_Parent_Keys", "kittel1968:p1416:e5"),          # 'to shine', of rājita, not of rāj 'king'
    ("p116:e14", "altu", "Parameter_ID", "d234"),                                     # the book prints no meaning; a form of al 'to be not so-and-so'
    ("p1425:e10", "roḍḍa", "Parameter_ID", "j75"),                                    # 'left', with a word of Telugu, and not eḍa
    ("p632:e42", "cari", "Borrowed_From_Key", "id:j15"),                              # 'small shot', Marathi charā
    ("p802:e4", "toḷeyuvike", "Derivation_Parent_Keys", "kittel1968:p802:e1"),         # 'washing', of toḷe 'to wash'
    ("p1733:e22", "hiḍalu", "Derivation_Parent_Keys", "kittel1968:p1734:e2"),          # 'a broom', of hiḍi 'a handle; a broom'
    ("p1734:e26", "hiḍlu", "Variant_Of_Key", "kittel1968:p1733:e22"),
    ("p461:e22", "kuḍalu", "Variant_Of_Key", "kittel1968:p463:e1:sub:3"),             # 'a kind of sickle', a spelling of the compound kuḍugōl
    ("p1712:e56", "harisu", "Variant_Of_Key", "kittel1968:p1006:e33"),                # 'to make run', parisu, and not arisu 'to have cut off'
    ("p1458:e18", "varṇasara", "Derivation_Parent_Keys", "kittel1968:p1458:e1|kittel1968:p1595:e14"),     # sara 'a string', not 'going'
    ("p1143:e25", "bayrige", "Borrowed_From_Key", "steingass1892:p0179:e015"),        # 'a drill', Persian barma, as baramā beside it
    ("p305:e11", "ēraṇiga", "Borrowed_From_Key", "sheth1923:p951:e11:s1:v1"),         # 'a goldsmith', Prakrit hēraṇṇia
    ("p391:e4", "kayās", "Borrowed_From_Key", "mcgregor:p170:e21"),                   # 'a guess', Hindi qayās, which Platts lacks
])
def test_links_of_known_words(name, form, field, target):
    assert BY_KEY[name]["Form"] == form and BY_KEY[name][field] == target


def test_words_that_came_through_a_living_language_are_no_loans_from_sanskrit():
    came_through = re.compile(
        r"((Old )?Marathi|Hindi|Hindustani|Panjabi|Assamese|Prakrit|Persian|Arabic|Syriac|Turkish|Portuguese|English|Latin|Tamil|Telugu)\b")
    checked = Counter()
    for name, line in LINKS.items():
        row, living = BY_KEY[name], bool(came_through.match(line["Evidence"]))
        if row["Borrowed_From_Key"] and "loanword" in row["Tags"] and "Tadbhava of" not in row["Etymology"]:
            assert ("loan:Sanskrit" in row["Tags"]) == (not living and not line["Evidence"].startswith("*")), name
            checked[living] += 1
        assert living or not line["Rule"].startswith("through the Marathi or Hindustani word"), name
    assert checked[True] > 1000 and checked[False] > 7000
    assert "loan:Sanskrit" not in BY_KEY["p423:e41"]["Tags"]                          # kāgada 'paper', Hindi kāgad
    assert "loan:Sanskrit" not in BY_KEY["p647:e34"]["Tags"]                          # cintāka 'a necklace', Telugu cintāku 'tamarind leaf'


def test_loans_are_marked_as_loans():
    size = {line["Entry"]: line["Type"] for line in AUDIT if line["Kind"] == "entry"}
    for name, row in BY_KEY.items():
        tags = row["Tags"].split()
        if row["Borrowed_From_Key"]:
            assert "loanword" in tags or size[name] == "native", name
        if re.match(r"d\d", row["Parameter_ID"]):
            assert "loanword" not in tags, name                                       # DEDR counts it as Dravidian
        if "loan:Sanskrit" in tags:
            assert "loanword" in tags, name


# ------------------------------------------------------------------ decisions made by hand


def test_every_line_of_the_tables_is_used(built):
    """A line that decides nothing any more is an error in the table; the importer stops for some kinds of them."""
    assert not built.words.idle_pairs() and set(built.usual) == built.used
    with gzip.open(PKG / "records.jsonl.gz", "rt", encoding="utf-8") as handle:
        by_entry = {json.loads(line)["id"]: line for line in handle}
    whole = "\n".join(by_entry.values())
    for line in read(PKG / "slips.tsv", delimiter="\t"):
        assert line["Typed"] in (by_entry[line["Entry"].split(":sub:")[0]] if line["Entry"] else whole) and line["Typed"] != line["Read"], line
    readings = json.loads((PKG / "readings.json").read_text(encoding="utf-8"))
    assert len(readings) == 1960 and {name.split("/")[0] for name in readings} <= set(by_entry)


def test_the_samples():
    rounds = MANIFEST["seeded_samples"]
    assert [each["size"] for each in rounds] == [20, 20, 20, 20, 20, 40, 20, 20]
    assert all(each["material_errors"] == len(each["errors"]) for each in rounds) and rounds[-1]["material_errors"] == 0
    drawn, verdicts = read(PKG / "sample.csv"), read(PKG / "sample-review.csv")
    assert [line["Entry_Key"] for line in drawn] == [line["Entry_Key"] for line in verdicts] and len(drawn) == rounds[-1]["size"]
    assert {line["Material_Error"] for line in verdicts} == {"no"} and all(line["Review_Note"] for line in verdicts)
    for line in drawn:                                                                # the verdict is on the rows as installed
        row = BY_KEY[line["Entry_Key"].removeprefix("kittel1968:")]
        assert all(row[field] == line[field] for field in ("Form", "Native", "Gloss", "Etymology", "Notes", "Tags"))


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """What a build made of this source: the forms by Entry_Key, the links that start there, and the IDs of all entries."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        forms = {line["ID"]: line for line in csv.DictReader(handle) if "kittel1968[" in line["Source"] and line["Status"] != "entry"}
    if not forms:
        pytest.skip("cldf/ was built before this source was added")
    lenders = {row["Borrowed_From_Key"] for row in ROWS} - {""}
    keys, elsewhere = {}, {}
    for line in read(ROOT / "data/form-identities.csv"):
        if line["Form_ID"] in forms:
            keys[line["Form_ID"]] = line["Source_Key"].removeprefix("kittel1968:")
        elif line["Source_Key"] in lenders:
            elsewhere[line["Source_Key"]] = line["Form_ID"]
    links = {}
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in forms:
                links.setdefault(keys[edge["Child_ID"]], set()).add((edge["Kind"], edge["Parent_ID"], edge["Source"]))
    ids = {line["Legacy_ID"]: line["Form_ID"] for line in read(ROOT / "cldf/form-id-aliases.csv")} | elsewhere
    forms = {keys[ident]: form for ident, form in forms.items()}
    if not any(CLAUDE in source for made in links.values() for _, _, source in made):
        pytest.skip("cldf/ was built from a version of this source that did not say who made its links")
    return forms, links, ids


def test_every_row_survives_the_build(compiled):
    forms, _, _ = compiled
    assert set(forms) == set(BY_KEY)
    rules = profile()
    for name, form in forms.items():
        row = BY_KEY[name]
        assert all(form[field] == row[field] for field in ("Language_ID", "Native", "Etymology", "Source")), name
        assert public_gloss(form["Gloss"], form["Source"]) == public_gloss(row["Gloss"], row["Source"]), name
        assert form["Description"] == row["Notes"] and (form["Original"], form["Form"]) == (row["Form"], convert(row["Form"], rules)), name
        assert set(form["Tags"].split()) - set(row["Tags"].split()) <= {"uncertain"} and set(row["Tags"].split()) <= set(form["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    forms, links, ids = compiled
    donors = {ids.get(line["Set_ID"], line["Set_ID"]): line["Donor_ID"]
              for line in read(ROOT / "data/dravidian-loan-sets.csv") if line["Decision"] == "loan"}
    for name, row in BY_KEY.items():
        if entry := row["Parameter_ID"]:
            entry = ids.get(entry, entry)
            # a build turns a word under a set of loans into a loan of the word behind the set
            expected = {("borrowed", ids.get(donors[entry], donors[entry])) if entry in donors else ("reflex", entry)}
        elif lender := row["Borrowed_From_Key"].removeprefix("id:"):
            expected = {("borrowed", lender if lender[0].isdigit() else ids.get(lender, lender))}
        elif parent := row["Variant_Of_Key"].removeprefix("kittel1968:"):
            expected = {("variant", forms[parent]["ID"])}
        else:
            parents = [parent.removeprefix("kittel1968:") for parent in row["Derivation_Parent_Keys"].split("|") if parent]
            expected = {("derived" if len(parents) == 1 else "component", forms[parent]["ID"]) for parent in parents}
        others = own_set_links(forms[name]["ID"])                                     # they have their own source and tests
        made = {link for link in links.get(name, set()) if link[:2] not in others}
        assert made == {(*link, row["Link_Source"]) for link in as_built(forms[name]["ID"], expected) - others}, name
