"""Grierson, A Dictionary of the Kashmiri Language (Calcutta 1916-32): source package tests."""

import csv
import gzip
import io
import json
import os
import re
import unicodedata as ud
from collections import Counter
from itertools import groupby
from pathlib import Path

import pytest
from segments.tokenizer import Tokenizer

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, awaiting_rebuild, by_word, with_later_links, without_persian_arabic_loans, without_version
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/grierson_kashmiri_1932"
STEM = "20261231-grierson-kashmiri"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
SIDECAR = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
_PACKAGE, (abbreviations, cdial, citations, definitions, grammar, import_source, joints, nagari, parse, source) = _package_modules.load(
    PKG, "abbreviations", "cdial", "citations", "definitions", "grammar", "import_source", "joints", "nagari", "parse", "source")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def opened(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return Path(path).open(encoding="utf-8", newline="")


def read(path, header=True):
    with opened(path) as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


def is_pointer(path):
    with Path(path).open("rb") as handle:
        return handle.read(20).startswith(b"version https://git")


RAW = read(FORMS, header=False)
ROWS = [dict(zip(import_source.FORM_FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
SIDECAR_ROWS = without_version(without_persian_arabic_loans(read(SIDECAR)))
# the links of Turner's own quotations from this dictionary, and those that were added to other words afterwards
LINKS = [link for link in SIDECAR_ROWS if link["Notes"].startswith("Turner quotes the word from this dictionary: ")]
LATER = [link for link in SIDECAR_ROWS if not link["Notes"].startswith("Turner quotes the word from this dictionary: ")]
QUOTED = read(PKG / "citations.csv.gz")
REPORT = json.loads((PKG / "report.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
with opened(PKG / "audit.jsonl.gz") as lines:
    AUDIT = [json.loads(line) for line in lines]


def key(place):
    """``p14:e10:b6`` → the Entry_Key."""
    return f"grierson-kashmiri:{place}"


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


# ------------------------------------------------------------------ the installed files


def test_the_importer_gives_the_installed_files():
    made = import_source.Import(import_source.load(), os.cpu_count() or 1)
    assert [row.values() for row in made.rows] == RAW
    assert json.loads(json.dumps(list(made.audit()))) == AUDIT
    assert [list(line) for line in made.link_lines()] == read(PKG / "cdial-links.csv", header=False)[1:]
    assert [list(line) for line in made.quoted] == [list(line.values()) for line in QUOTED]
    assert made.sample() == read(PKG / "sample.csv", header=False)[1:]
    assert json.loads(json.dumps(made.summary())) == REPORT


def test_the_manifest_names_the_files_as_they_are():
    files = MANIFEST["inputs"] | MANIFEST["outputs"]
    assert len(files) == 11 and all(import_source.sha256(ROOT / name) == digest for name, digest in files.items())
    assert MANIFEST["inputs"][str(import_source.SNAPSHOT.relative_to(ROOT))] == import_source.SNAPSHOT_SHA256


def test_counts():
    assert len(ROWS) == len(BY_KEY) == REPORT["form_rows"] == 56042 and {len(line) for line in RAW} == {15}
    assert Counter((bool(line["Variant_Of_Key"]), bool(line["Derivation_Parent_Keys"])) for line in ROWS) == {
        (False, False): 16737, (True, False): 17621, (False, True): 21684}
    # a word printed at the head of an article, and one printed inside it
    assert Counter(len(name.split(":")) for name in BY_KEY) == {3: 18703, 4: 37339}
    assert sum(not line["Gloss"] for line in ROWS) == 679 and sum(not line["Native"] for line in ROWS) == 2657


def test_every_article_and_every_word_is_accounted_for():
    assert len(AUDIT) == 21163 == len({(record["page"], record["entry"]) for record in AUDIT})
    again = [record for record in AUDIT if "status" in record]             # nine articles of p. 329 that DSAL has three times
    assert len(again) == 18 and {record["page"] for record in again} == {329}
    words = [word for record in AUDIT for word in record.get("lemmas", [])]
    assert Counter(word["status"] for word in words) == {"installed": 40668, "joined": 224, "audit-only": 2514}
    for word in words:
        assert bool(word.get("rows")) == (word["status"] != "audit-only") and (word.get("rows") or word["reason"]), word
    assert {name for word in words for name in word.get("rows", [])} == set(BY_KEY)


def test_rows_cite_the_page_and_the_entry():
    for line in ROWS:
        page, number = re.match(r"grierson-kashmiri:p(\d+):e(\d+)", line["Entry_Key"]).groups()
        assert line["Source"] == f"grierson1932kashmiri[p. {page}, entry {number}]" and line["Language_ID"] == "K"
        # every link is in the sidecar
        assert not (line["Parameter_ID"] or line["Cognateset"] or line["Borrowed_From_Key"] or line["Phonemic"])


def test_the_bibliography_has_the_source():
    record = re.search(r"@book\{grierson1932kashmiri,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[1]
    assert "permission via the SARVA project" in record and "56,042 rows" in record and "40,668 are installed" in record


# ------------------------------------------------------------------ columns


def test_meanings_and_remarks_are_clean():
    for line in ROWS:
        gloss = line["Gloss"]
        assert not re.search(r"[‹›{}⟨⟩_¶|<>�]|\s{2}|^\s|\s$|\(\s|\s[,;:)]|[;,:(]$|[,;:]\s*[,;:]|^\?", gloss), (line["Entry_Key"], gloss)
        assert not re.search(r"\b(?:q\.v|i\.q|s\.v|conj\. \d|p\.p|impve|c\.g|n\.ag|u\.w|subst|dat|abl|gen|fem|masc|sg|pl|Skt|Prs)\.", gloss), (line["Entry_Key"], gloss)
        assert not re.search(r"\b(?:El|K\.Pr|Gr\.Gr|Gr\.M|YZ|L\.V|RT\.Tr|Śiv|Rām)\.? ?\d", gloss), (line["Entry_Key"], gloss)
        assert gloss.count("(") == gloss.count(")"), (line["Entry_Key"], gloss)
        for text in (line["Notes"], line["Etymology"]):
            assert not re.search(r"[‹›{}⟨⟩_¶|<>?�]|\s{2}|\s[,;.:)]", text), (line["Entry_Key"], text)


def test_spellings():
    roman = set(" -'ʦᵃᵉⁱᵒᵘʸ\u0300\u0301\u0302\u0303\u0304\u0306\u0307\u0308\u0323")
    for line in ROWS:
        assert all("a" <= letter.lower() <= "z" or letter in roman for letter in ud.normalize("NFD", line["Form"])), line["Entry_Key"]
        assert not re.search("[^\u0901-\u0903\u0905-\u094d\u0951\u0952\u093d -]", ud.normalize("NFD", line["Native"])), line["Entry_Key"]
        assert not re.search(r"^[ -]|[ -]$|[ -]{2}", line["Native"]) and line["Form"] == line["Form"].strip(" "), line["Entry_Key"]
        # the dot stands only under च, छ and ज, right after the letter
        assert not re.search("(?<![चछज])\u093c", ud.normalize("NFD", line["Native"])), line["Entry_Key"]


    # these stand only before another consonant; ‹trᵃ› is "three" in compounds
    assert [line["Entry_Key"] for line in ROWS if re.search("ᵃ$|ᵒ$|ᵉ\u0306$", ud.normalize("NFD", line["Form"]))] == [key("p1017:e4")]


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    assert all(tag in GENDER_TAGS | GRAMMATICAL_TAGS or re.fullmatch(r"loan:[A-Z][a-z]+", tag) for tag in used)
    assert {tag: count for tag, count in used.items() if tag.startswith("loan:")} == {
        "loan:Persian": 3788, "loan:Sanskrit": 62, "loan:English": 9, "loan:Hindi": 6, "loan:Hindustani": 1}
    assert [used[f"Kashmiri-verb-class-{number}"] for number in (1, 2, 3)] == [1257, 119, 380]
    for line in ROWS:
        tags = line["Tags"].split()
        assert len(tags) == len(set(tags)) and ("alternate" in tags) == bool(line["Variant_Of_Key"]), line["Entry_Key"]
        assert ("loanword" in tags) == any(tag.startswith("loan:") for tag in tags), line["Entry_Key"]
        assert not ("participle" in tags and "müʦᵘ̈" in line["Form"]) or "perfect" in tags, line["Entry_Key"]


# ------------------------------------------------------------------ sounds


def converted(word):
    return ud.normalize("NFC", PROFILE(word.replace(" ", "#"), column="IPA").replace(" ", "").replace("#", " "))


PROFILE = Tokenizer(str(ROOT / f"conversion/{STEM.split('-', 1)[1]}.txt"))


@pytest.mark.parametrize("word, house", [
    ("ʦhunun", "ʦʰunun"), ("shĕkh", "śɛkʰ"), ("kŏnḍal", "kɔnḍal"), ("wôlᵘ", "vɔlᵘ"), ("gürᵘ̈", "gürᵘ̈"), ("kȧrⁱ", "kərⁱ"),
    ("zǖrᵘ̈", "zɨ̄rᵘ̈"), ("bö̃gⁱ", "bə̄̃gⁱ"), ("sọ̆ngᵒlᵘ", "song°lᵘ"), ("öshᵉ̆run", "ə̄śᵋrun"), ("ạbᵃr", "əbᵃr"), ("cyonᵘ", "cyonᵘ"),
    ("gaʦhun", "gaʦʰun"), ("ñāwun", "ñāvun"),
])
def test_sound_profile(word, house):
    assert converted(word) == ud.normalize("NFC", house)


def test_the_build_reads_every_form_as_the_importer_does():
    errors = io.StringIO()
    parsed, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert len(parsed) == len(ROWS) and not errors.getvalue()
    for node in parsed:
        line = BY_KEY[node.entry_key]
        assert set(node.tags.split()) == set(line["Tags"].split()), node.entry_key
        assert node.form and not re.search("[�ĕŏôöȧạọẹw]", ud.normalize("NFC", node.form)), (node.entry_key, node.form)


# ------------------------------------------------------------------ relations and links


def test_relations_lead_to_other_rows_without_a_loop():
    for name, line in BY_KEY.items():
        assert not (line["Variant_Of_Key"] and parents(line)), f"{name}: the build would make a rival origin of the second link"
        seen, front = set(), {part for part in (line["Variant_Of_Key"], *parents(line)) if part}
        while front:
            assert name not in front and front <= BY_KEY.keys(), name
            seen |= front
            front = {part for other in front for part in (BY_KEY[other]["Variant_Of_Key"], *parents(BY_KEY[other])) if part} - seen


def test_links_name_the_row_that_the_build_makes():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    of_id = {mint_id(fingerprint({}, name), f"{STEM}-{number}", set()): name for number, name in enumerate(BY_KEY)}
    quoted = [link for link in LINKS if link["Notes"].startswith("Turner quotes the word from this dictionary: ")]       # the others came later
    assert len(quoted) == 2489 == len({link["Form_ID"] for link in quoted}) and len(LINKS) == len({link["Form_ID"] for link in LINKS})
    assert Counter(link["Kind"] for link in quoted) == {"reflex": 2413, "borrowed": 76}
    found = {}
    for line in read(PKG / "cdial-links.csv"):
        if line["Status"] == "linked":
            found.setdefault(line["Entry_Key"], set()).add(line["CDIAL"])
    assert {of_id[link["Form_ID"]] for link in quoted} == set(found)
    for link in quoted:
        line, number = BY_KEY[of_id[link["Form_ID"]]], re.fullmatch(r"CDIAL\[(.+)\]", link["Source"])[1]
        assert (link["Status"], link["Rank"]) == ("accepted", "1")
        assert number in found[line["Entry_Key"]] or number.split("-")[0] in found[line["Entry_Key"]], link
        assert "loan:Persian" not in line["Tags"], line["Entry_Key"]                # Turner derives it from Old Indo-Aryan
    for link in LATER:
        assert link["Form_ID"] in of_id and link["Notes"] and link["Source"].startswith(("CDIAL[", "platts1884[")), link


def test_rulings_on_turners_words_name_rows_and_reasons():
    rulings = read(PKG / "cdial-review.csv")
    assert len(rulings) == 276 and all(ruling["Reason"] for ruling in rulings)
    assert {key(place) for ruling in rulings for place in ruling["Entries"].split()} <= BY_KEY.keys()
    assert len(read(PKG / "turner-words.csv")) == 3438


# ------------------------------------------------------------------ one row for each kind of difficulty

# Entry_Key | Form | Native | Gloss (… where it goes on) | Tags | < variant of, + derived from | Notes; Etymology
EXAMPLES = """
# the headword of a paragraph, its case forms, and a compound that the book prints as -x
p45:e12 | arth | अर्थ् | meaning, purport; aim, object, purpose; riches, worldly prosperity | noun m
p45:e12:b2 | arthas | अर्थस् | meaning, purport; aim, object, purpose; riches, worldly prosperity | noun sg dat m alternate | <p45:e12
p14:e10:b6 | aḍijᵘ̈-trangurᵘ | अडिजू॒-त्रंगुरु॒ | a string of connected bones (compared to a knotted string, or a rosary) | noun m compound | +p14:e10
p880:e11:b3 | shölⁱ-tārukh | शा॑लि॒-तारुख् | (showing) a star in bright (day) light, or in fierce … | noun m compound | +p880:e11
p461:e5:b13 | kañi-khrapi | कञि-ख्रपि | a long fissure-like space between two rocks | noun sg dat f compound alternate | <p461:e5:b12.2
# after a long dash the headword is a separate word; after a compound the dash stands for its first member, under a compound headword for all of it
p66:e1:b41 | atha chalun | अथ छलुन् | to wash the hands, either ceremonially (e.g. before eating) … | verb multiword-expression | +p66:e1
p50:e20:b10 | asana-hanā karüñᵘ̈ | असन-हना कर॑ञू॒ | to smile | verb multiword-expression | +p50:e20
p117:e17:b2 | bīra-bīr | बीर-बीर् | crowding, thronging, pressing | noun f compound | +p117:e17
p14:e21:b4 | adal-badal dyunᵘ | अदल्-बदल् द्युनु॒ | to exchange | verb multiword-expression | +p14:e21
p124:e1:b2 | bar-mandiñ | बर्-मन्दिञ् | midday | noun m alternate | <p124:e1
# the end of a compound or a phrase is written out
p6:e27:b2 | abạnzᵘ̈rᵘ̈ | अब॑न्ज़॒॑रू॒ | (of an inheritance) not divided, not sold for a division of the proceeds | adj f alternate | <p6:e27
p7:e15:b2 | abāsawüñᵘ̈ | अबासव॑ञू॒ | invisible | adj f alternate | <p7:e15
p319:e10:b2 | guzarôwᵘ | गुज़रोवु॒ | to pass time, etc.; hence, to submit to the changes of … | verb pp alternate | <p319:e10
p1062:e4:b2 | ʦharvürᵘ̈ | छ़र्व॑रू॒ | free from a load (literally or figuratively) | adj f alternate | <p1062:e4
p66:e1:b165 | atha-lamawüñᵘ̈ | अथ-लमव॑ञू॒ | held suspended from the hand (in carrying, etc.) | adj f compound alternate | <p66:e1:b164
p9:e1:b48 | ȧchⁱ-tȧlⁱ yiwawüñᵘ̈ | अ॑छि॒-त॑लि॒ यिवव॑ञू॒ | causing satisfaction | adj f multiword-expression alternate | <p9:e1:b47
p418:e7:b21 | khŏsh yiwüñᵘ̈ | ख्वश् यिव॑ञू॒ | one that pleases, pleasant | noun f multiword-expression alternate | <p418:e7:b19
p493:e3:b10 | kāʦa-gȧrⁱ-bāy | काच़-ग॑रि॒-बाय् | a man who makes bracelets, etc., of this pottery; a bottle-maker | noun f compound alternate | <p493:e3:b9
p354:e13:b16 | hȧstⁱ-dö̃tas | ह॑स्ति॒-दाँ॑तस् | an elephant's tusk, ivory | noun sg dat m compound alternate | <p354:e13:b15
p183:e20:b4 | dŏbal pö̃sa |  | the double pice, or the coin representing a quarter of an anna made current by the English | noun m multiword-expression alternate | <p183:e20:b3
p969:e1:b205 | tawa patan | तव पतन् | after that (not within sight), after then | adv multiword-expression alternate | <p969:e1:b204
p307:e1:b6 | gᵃsa-ḍȧngⁱjĕ | ग्स-डं॑गि॒ज्य | the receptacle for ordure, the rectum | noun pl f compound alternate | <p307:e1:b5
p299:e1:b36 | guris-pĕṭh | गुरिस्-प्यठ् | on horseback | adv compound alternate | <p299:e1:b35
p355:e5:b40 | hata-möjᵘ̈ | हत-मा॑जू॒ | used by a man when addressing an elder woman, möjᵘ̈ being suffixed to the noun | interj compound alternate | <p355:e5:b39
# but not a form that is whole as it stands
p1189:e1:b105 | yisondᵘ | इस॑न्दु॒ | of this | sg gen animate alternate | <p1189:e1:b103
p969:e1:b95 | tasondᵘ | तसं॑दु॒ | of him; of her | sg gen adj alternate | <p969:e1:b94
p496:e23:b2 | kŏwati | क्ववति | a bad path, a dirty foul pathway, or difficult road (e.g. … | noun sg dat f alternate | <p496:e23
p225:e1:b10 | ḍanṭakar | डंटकर् | chattering of the teeth (from cold, ague, or the like) | noun pl m alternate | <p225:e1:b7
p969:e1:b219 | tōti | तोति | nevertheless | conj alternate | <p969:e1:b218
# hyphens, dashes and blanks that DSAL's text has lost, and one blank too many
p225:e1:b58 | danda-wôvᵘ̈ | दन्द-वोवू॒ | general pain of all the teeth, dental neuralgia | noun f compound | +p225:e1
p7:e1:b5+1 | obura-hanā | अ॑बुर-हना | a small piece of mica or a pinch of powdered mica | noun f compound alternate | <p7:e1:b5
p7:e2:b9 | obura-hanā | अ॑बुर-हना | very thin or slight cloud | noun f compound alternate | <p7:e2:b8
p181:e4:b43 | dabas-pĕṭh dusᵘ pyonᵘ | दबस्-प्यठ् दुसु॒ प्य॑नु॒ | blow upon blow to fall; metaphorically a sudden, difficult … | verb multiword-expression | +p181:e4
p543:e2:b4 | lay hë̆ñᵘ̈ | लय् ह्य॑ञू॒ | to become ardently affectionate, especially (of one absent … | verb multiword-expression | +p543:e2
p1145:e14:b5 | wȧsⁱ pyonᵘ | व॑सि॒ प्य॑नु॒ | to fall down (from a height) (literally and metaphorically) | verb multiword-expression | +p1145:e14
p1016:e14:b3 | ṭĕpⁱ ṭĕpⁱ āsun | ट्य॑पि॒ ट्य॑पि॒ आसुन् | to be entirely filled (so that the least addition will cause running over) | verb multiword-expression | +p1016:e14
p220:e2 | dāmȧnⁱ | दाम॑नि॒ | a woman's veil or mantle; a certain ornament worn on the forehead | noun f loanword loan:Persian |  | Origin: Persian: دامنی
p1127:e1 | wanwār | वन्वार् | a jingle of anwār
# a mark typed twice, a raised vowel copied from the one before, a letter lost in one of the scripts
p104:e3:b3 | bȫlih |  | a girl, a maiden, approaching maturity, between sixteen and twenty years of age | noun dat f alternate | <p104:e3
p921:e9 | sọ̆ngᵒlᵘ | स्वं॑ग॒॑लु॒ | name of a certain tree, the yew, and its wood; the Himalayan spruce, and its wood | noun m
p597:e9 | mashᵉ̆kⁱ | मश॒॑कि॒ | acquired by practice; relating to a copy or exercise; practised on | adj mf loanword loan:Persian |  | Origin: Persian: مشقي
p1069:e21:b3 | ʦọ̆kᵒrᵘ | च़्व॑क॒॑रु॒ | to make sour, acidify, cause to turn sour; to make (the … | verb pp alternate | <p1069:e21
p840:e1 | rᵃ̣ñᵉ̆rāwun | र॒॑ञ्रावुन् | to cause to become worn out, to wear (a cloth, carpet, or the like) to thinness | verb Kashmiri-verb-class-1
p1217:e4 | zôdᵘ | ज़ोदु॒ | born, born of, a son, offspring (used at the end of compounds) | alternate | <p1216:e23
p137:e1:b76 | bȧtⁱ yunᵘ | ब॑ति॒ यिनु॒ | to become arrogant on obtaining, without working for it, a great supply of food or wealth | verb multiword-expression | +p137:e1
p888:e11:b4 | shĕpushⁱ-tolᵘ | शपुशि॒-त॑लु॒ | night-clothes; (in Kāshmīrī especially) a kind of warm wadded quilt | noun m compound alternate | <p888:e11:b3
p243:e1:b6 | drᵃka-gorᵘ | द्र्क-ग॑रु॒ | a leech-seller | noun m compound | +p243:e1
p562:e19:b2 | makur | मकुर् | a mirror | noun m alternate | <p562:e19
p1111:e1:b2 | wukᵘ̈rᵘ̈ | वुक॒॑रू॒ | unfortunate, unsuccessful in work, in distress … | adj f alternate | <p1111:e1
p1098:e9 | wuḍun | वुडुन् | to fly, to soar; (metaphorically) to fly away, disappear … | verb Kashmiri-verb-class-3
p315:e1 | gaʦhun | गछ़ुन् | to go, proceed; to go, go away, depart; to go, to … | verb Kashmiri-verb-class-3
p877:e1:b17 | shĕkan roṭᵘ-motᵘ | शकन् र॑टु॒-म॑तु॒ | attacked by doubt, anxiety, fear, or the like | perfect participle | +p877:e1
p477:e19:b2 | kurtañĕ-nürᵘ̈ | कुर्तञ-न॑रू॒ | the sleeve of such a coat | compound | +p477:e19
p518:e1:b6 | lāki lāki | लाकि लाकि | by gradual collection in heaps and piles | adv multiword-expression | +p518:e1
p1198:e1:b10 | yunukᵘ | यिनुकु॒ | to come, arrive; to go or come (home), return (home); to … | verb sg gen m alternate | <p1198:e1
p1207:e5:b37 | yūtuy | ईतुय् | exactly this much, exactly so much | pron sg emph m | +p1207:e5
p423:e17 | khaṭith | खटिथ् | concealed, obscured; private, secret; as an adverb, secretly | adj mf
# one Nāgarī after two spellings belongs to the one that it spells
p285:e2 | gŏlām | ग्वलाम् | a slave, bondsman; a servant | noun m loanword loan:Persian |  | Origin: Persian: غلام
p285:e2:b1+1 | gulām |  | a slave, bondsman; a servant | noun m loanword loan:Persian alternate | <p285:e2 | Origin: Persian: غلام
p392:e4 | khŏḍ | ख्वड् | a pit, a hole dug in the ground; a ditch; especially a hole … | noun m
p392:e4:b2 | khwŏḍ |  | a pit, a hole dug in the ground; a ditch; especially a hole … | noun m alternate | <p392:e4
p97:e2:b2 | bē-hōsh |  | unconscious, insensible, stupefied, delirious; senseless … | adj mf loanword loan:Persian alternate | <p97:e2 | Origin: Persian: بے ھوش
# second spellings, also in a remark after the meaning
p114:e3:b3 | bĕnnun | ब्यन्नुन् | to be apart, separate, separated; to be separated, pulled to pieces, cut to pieces, cut off | verb Kashmiri-verb-class-3 alternate | <p114:e3
p255:e20:b3 | ḍŏsun | ड्वसुन् | to be bent (of the body), to be hunchbacked; to be unable … | verb Kashmiri-verb-class-3 alternate | <p255:e20
p468:e1:b4 | kūḍᵘ̈ | कूडू॒ | a young girl, married or unmarried; a virgin; a daughter | noun f alternate | <p468:e1
p1063:e6:b4 | ʦŏhöṭh | च़्वहा॑ठ् | sixty-four | num alternate | <p1063:e6
p1063:e8:b4~ | ʦuhöṭhyumᵘ | च़ुहा॑ठिमु॒ | sixty-fourth | ord alternate | <p1063:e8
p535:e6:b5~ | liti chiti gaʦhun | लिति छिति गछ़ुन् | (of a collection of separate things) (e.g. a heap of grain) … | verb multiword-expression alternate | <p535:e6:b5
p1021:e21:b4~ | trĕgüñᵘ̈ | त्रग॑ञू॒ | (of a string, rope, or the like) having three strands; threefold, triple, three times repeated | f alternate | <p1021:e21
p568:e13 | mālum | मालुम् | known; clear, evident, certain, obvious, apparent | adj mf loanword loan:Persian |  | Origin: Persian: معلوم
p568:e13:b4 | môlūm | मोलूम् | known; clear, evident, certain, obvious, apparent | adj mf loanword loan:Persian alternate | <p568:e13 | Origin: Persian: معلوم
p711:e6:b16 | phrēsa-kulᵘ | फ्रेस-कुलु॒ | a producer of good fruit, (a son, daughter, servant, etc.) … | noun m compound | +p711:e6
p711:e6:b18 | phrēʦa-kulᵘ | फ्रेच़-कुलु॒ | a producer of good fruit, (a son, daughter, servant, etc.) … | noun m compound alternate | <p711:e6:b16
p1103:e8:b2 | vijñān | विज्ञान् | knowledge, wisdom, intelligence; discrimination … | noun m alternate | <p1103:e8
# a second spelling, a label or a remark on another word is not the meaning
p175:e17 | carāg |  | a lamp, a light | noun m loanword loan:Persian |  | Origin: Persian: چراغ
p309:e6 | goshabab |  | a kind of early pear | uncertain
p78:e21:b4 | babᵃri-byôlᵘ | बब्रि-ब्योलु॒ | the seed of babᵘ̈rᵘ̈, used as a cure for dysentery and other abdominal diseases | noun m compound | +p78:e21
p433:e3 | kaikayī | कैकयी | in Hindū legend, name of one of the wives of King … | alternate | <p430:e19:b2
p285:e7 | gālun | गालुन् | to cause to melt (as metals by fire; of wood melting before … | verb Kashmiri-verb-class-1
p376:e13 | jānawār | जानवार् | a bird; an animal | noun m
p1217:e8 | zūḍĕ | ज़ूड्य | (in zūḍĕ lagun) to acquire, or fall into, bad habits
# numbers of tales, pages and lines are no part of the meaning
p784:e20 | pata | पत | a sign, mark, token, clue, hint; address, direction (of a … | noun m
p1216:e23 | zāda |  | born, born of, a son, offspring (used at the end of compounds) | adj mf loanword loan:Persian |  | Origin: Persian: زاده
p483:e4 | kō̃sar | कोँसर् | name of a mountain lake in the Pīr Pantsāl Range, in … | noun m
# a word that led to the next entry is no part of the meaning
p317:e7 | gōvᵃrun | गोव्रुन् | to be in the condition of not being thoroughly awake when … | verb Kashmiri-verb-class-3
p423:e1:b7 | khaṭith | खटिथ् | secretly, in a hidden manner; also as an adjective, concealed, obscured | conjunctive-participle adv | +p423:e1
p1203:e3:b11 | yōra | योर | from this side, from the near side, from here, hence | adv | +p1203:e3
p1203:e4:b3 | yōra | योर | from the side which, from what place, whence | adv | +p1203:e4
# "id., but", "but" and "especially" after the meaning of another word
p1070:e11:b6 | ʦala biñ | च़ल बिञ् | a particle used to emphasize a prohibitive negative, but … | adv multiword-expression | +p1070:e11
p215:e6 | dĕlur | द्यलुर् | a piece of thick bark of a tree, rind, cork; but larger | noun m alternate | <p215:e5
p714:e12 | phösᵃrun | फा॑स्रुन् | to noose, entangle, catch, trap; to entangle (a person in … | verb Kashmiri-verb-class-1 alternate | <p714:e9
p500:e1:b194 | kathō | कथो | to what? for what? or (used as accusative) what?; as adverb … | alternate | <p500:e1:b186
# suffixes that look like a word of the same spelling
p56:e2 | ath | अथ् | pronominal suffix of the 2nd person singular, accusative | suffix
p31:e3 | onᵘ | अ॑नु॒ | a masculine primary suffix forming (1) the verbal noun or … | suffix
p31:e1 | onᵘ | अ॑नु॒ | blind | adj
p56:e6:b2 | aṭas | अटस् | an adjectival secondary suffix occurring in the words … | suffix sg dat m alternate | <p56:e6
p56:e3:b2 | aṭas | अटस् | a flood, a rush of any liquid, generally used at the end of compounds | noun sg dat m alternate | <p56:e3
p56:e5:b2 | aṭas | अटस् | a market | noun sg dat m alternate | <p56:e5
# gender and class: "m." for "m.inf.", feminines of words without a class, "as subst.", verbs without a conjugation
p587:e5:b9 | māra karun | मार करुन् | to knock down finally, to give a knock-out blow, to kill … | verb multiword-expression | +p587:e5
p17:e3:b2 | agünḍᵘ̈ | अग॑ण्डू॒ | not tied up (of bundles and the like) | f alternate | <p17:e3
p1230:e3:b2 | zāphaladiñ | ज़ाफलदिञ् | suffering from faintness, in a swoon | noun f alternate | <p1230:e3
p1165:e1:b2 | waṭaladiñ | वटलदिञ् | stained in repute, in disrepute | noun f alternate | <p1165:e1
p1131:e15:b2 | sarwa-wŏpakār |  | one who grants help or benefits to all | adj mf compound | +p1131:e15
p812:e2:b16 | payĕs wötith | पयस् वा॑तिथ् | one who has become thoroughly acquainted with (another's secret) | conjunctive-participle adj mf multiword-expression | +p812:e2
p597:e8 | mashᵉ̆kⁱ | मश॒॑कि॒ | a mussuck-carrier, a water-bearer, a 'bhīstī' | noun m
p25:e3 | alanāwun | अलनावुन् | to cause to oscillate, to set swinging (e.g. a cradle or a child's swing) | verb
p286:e17 | gilawun | गिलवुन् | to whirl something (e.g. a sling) in the air; to flourish … | verb
p286:e18 | gilawun | गिलवुन् | to steal by some act of deceit, to swindle | verb Kashmiri-verb-class-2
p17:e6 | agar | अगर् | if | conj loanword loan:Persian |  | Origin: Persian: گر، اگر
p961:e2 | ta | त | and; sometimes almost 'but' | conj
p961:e3 | ta | त | then, so, accordingly, therefore; then, and then, and next … | conj
p388:e5 | kĕ̃h | क्यँह् | anyone, someone; anything, something; as adjective any … | alternate | <p390:e1
p134:e1:b5 | bāsan | बासन् | to become visible, become apparent, come into view; to … | verb poetic pres participle alternate | <p134:e1
# participles
p1030:e1:b11 | trupurᵘ-motᵘ | त्रुपुरु॒-म॑तु॒ | covered, shut tightly | perfect participle alternate | <p1030:e1:b10
p1030:e1:b13 | trupurᵘ̈-müʦᵘ̈ | त्रुपुरू॒-म॑च़ू॒ | covered, shut tightly | perfect participle f alternate | <p1030:e1:b10
p49:e21:b6 | öshirᵘ̈-müʦᵘ̈ | आ॑शिरू॒-म॑च़ू॒ | one with whom refuge is taken; a country in which one settles; a patron | perfect participle f alternate | <p49:e21:b5
# the paradigm of an irregular verb, which the book prints in running text
p159:e1 | chuh | छुह् | to be, used only in the present tense and rarely in the imperative | verb copula
p159:e1:b2 | chus | छुस् | to be, used only in the present tense and rarely in the imperative | verb pres 1sg m alternate | <p159:e1
p159:e1:b3 | chukh | छुख् | to be, used only in the present tense and rarely in the imperative | verb pres 2sg m alternate | <p159:e1
p269:e1 | dyunᵘ | दिनु॒ | to give, grant; to impart, yield, produce, emit; to give (a … | verb Kashmiri-verb-class-1 |  | Also written द्युनु॒
p179:e13:b2 | cĕth | च्यथ् | to drink; to smoke (tobacco) | verb conjunctive-participle alternate | <p179:e13
# words in running text that the book explains, and the only form in use
p139:e12:b3 | katha-bāta | कथ-बात | conversation | noun pl f compound | +p139:e12
p486:e8:b5 | katha-bāta | कथ-बात | conversation, talking together | noun pl nom f compound alternate | <p486:e8:b4.2
p111:e12:b4 | bindu-nād | बिन्दु-नाद् | a term in the Yōga philosophy for the nasal sound … | compound | +p111:e12
p640:e6:b3 | nönⁱ-yār | ना॑नि॒-यार् | a bread-friend, a sham friend, a false friend, one … | noun m compound | +p640:e6
p781:e13:b4 | pĕshnan bögⁱ | प्यश्नन् बा॑गि॒ | in about the early mid afternoon | adv multiword-expression | +p781:e13
p848:e1:b8 | rāth ta dŏh | राथ् त द्वह् | night and day, always, continually | multiword-expression | +p848:e1
p848:e1:b9 | dŏh ta rāth |  | night and day, always, continually | multiword-expression alternate | <p848:e1:b8
p775:e20:b4 | parzan yunᵘ | पर्ज़न् यिनु॒ | to come to recognition, to recognize | verb multiword-expression | +p775:e20
p917:e1:b22 | sŏna-mahönyuwᵘ | स्वन-महा॑निवु॒ | a gold statue of some individual | noun m compound | +p917:e1
p165:e1:b2 | chiri-gorᵘ | छिरि-ग॑रु॒ | a seller of such milk; his wife is chiri-gȧrⁱ-bāy, while a … | noun m compound | +p165:e1
p715:e5:b4.2 | phĕci ʦᵘ̈̃ʦᵘ̈̃ | फ्यचि च़ूँ॒च़ूँ॒ | great wealth which should be employed liberally, but which is employed in beggarly pinches | noun m multiword-expression | +p715:e5
p455:e6:b2 | kŏnjĕ | क्वंज्य | delay deliberately made in making a gift or granting a … | noun pl f alternate | <p455:e6
# Persian letters mark a loan, but not beside a word that Turner derives from Old Indo-Aryan
p409:e10 | khŏr | ख्वर् | eating; an eater | adj noun m loanword loan:Persian |  | Origin: Persian: خور
p939:e7:b2 | sarwa | सर्व | a cypress; (in Kāshmīrī) a kind of jewelled gold ornament … | loanword loan:Persian alternate | <p939:e7 | Origin: Persian: سرو
p283:e11:b2 | gul-andām |  | having a body like a rose or a flower, delicate, slender, graceful | adj mf loanword loan:Persian compound | +p283:e11 | Origin: Persian: گل اندام
p225:e1 | dand | दन्द् | a tooth (of man or beast); the tusk of an elephant | noun m |  | Cf. Persian: دند
p618:e1 | na | न | particle of negation, equivalent to 'not', 'no', 'neither', 'nor' | adv |  | Cf. Persian: نه
p131:e1:b2 | būrza | बूर्ज़ | the inner bark of a species of birch, Betula tartarica or … | noun m alternate | <p131:e1 | Cf. Persian: برزه
p848:e1:b27 | rōt-arpha | रोत्-अर्फ | the vigil of a festival | noun m compound | +p848:e1 | The second part is Persian: عرفه
p372:e15 | jajā phijāh | जजा फिजाह् | lamentable entreaty, pitifully begging for something | noun m |  | Perhaps Persian: جزا فزا
p500:e1 | kyāh | क्याह् | Who? which? what? | pron interr
# loans that the dictionary names in words
p113:e17 | bankh | बंख् | a bank (the counting-house) | noun m loanword loan:English |  | Borrowed from English
p286:e5 | gilās | गिलास् | a glass, a tumbler (in Kashmīr usually made of metal) | noun m loanword loan:English |  | Corrupted from the English
p286:e6 | gilās | गिलास् | a cherry, Cerasus vulgaris; the sweet cherry, Prunus cerasus | noun m
p496:e33 | kiy | किय् | that | conj loanword loan:Persian |  | Corruption of the Persian که
p939:e8 | sarwa |  | all (the Kāshmīrī word is sôrᵘ 1) | adj mf loanword loan:Sanskrit |  | A word borrowed from Sanskrit
p36:e4 | antarbahiḥ | अन्तर्बहिः | within and without, through and through, entirely | adv loanword loan:Sanskrit |  | Borrowed from Sanskrit
p663:e13 | nityĕ |  | continually, constantly, regularly, perpetually | adv alternate | <p661:e1 | It occurs at the beginning of compounds borrowed from Sanskrit
p42:e26 | ardal | अर्दल् | the setting out of a forerunner, i.e. of the attendant who … | noun f |  | Derived from ardȧlⁱ
p1071:e8 | ʦĕlun | च़्यलुन् | to force (something) into (a receptacle), to stuff into … | verb Kashmiri-verb-class-1
# the same word: a variant, a word of its own, one of its senses, or a doubtful one
p23:e12 | ālū |  | the potato, Solanum tuberosum | noun m alternate | <p24:e11
p23:e13 | ālū
p293:e21 | gạnzᵃrāwun | ग॑न्ज़्रावुन् | to count; to cause to count; to consider as, look upon as (such and such) | verb Kashmiri-verb-class-1 alternate | <p293:e20
p93:e4 | bigarāwun | बिगरावुन् | to ruin, spoil, mar, vitiate, etc.; to bungle; to break a … | verb Kashmiri-verb-class-1 caus | +p92:e18 | Causative of bigarun. Same as bigārun
p92:e18 | bigarun | बिगरुन् | to be changed for the worse, to be impaired, deteriorated … | verb Kashmiri-verb-class-2
p181:e3 | duā |  | a prayer, a supplication (to God); an invocation of good, a … | noun m loanword loan:Persian |  | In one sense the same as bad duā; Origin: Persian: دعا
p232:e5 | dupa | दुप | incense, frankincense, a fragrant-burning gum; a certain wild plant | noun m |  | In one sense the same as dᵃpa
p191:e14 | dūdal | दूदल् | dandelion, Taraxacum officinale | noun m |  | Perhaps the same as dŏdijᵘ̈
p92:e7 | bagir |  | a share | noun f uncertain |  | Perhaps the same as bögᵘ̈rᵘ̈
p1217:e7 | zudā | ज़ुदा | separated, apart, etc. | adj mf loanword loan:Persian alternate | <p370:e17 | Origin: Persian: جدا
p403:e13 | khandij |  | a certain wild plant used as a potherb, Morina longifolia | alternate | <p455:e12
p1118:e10:b4 | wumādēvī | उमादेवी | name of the daughter of Daksh (Dakṣa) and wife of Shiv (Śiva) | noun f | +p1118:e10 | Same as wumā
p311:e5 | gath | गथ् | going, the act of going, especially at the end of compounds; a turning round, a revolution | noun m |  | In one sense the same as gath 3
p831:e21 | rakhᵃth | रख्थ् | fine clothes and ornaments, festal array (of the person) | noun m |  | Same as rakh 1; Cf. Persian: رخت
p412:e8:b10 | khōri-wôlᵘ | खोरि-वोलु॒ | (of a shoe, or the like) possessing a heel, made with a heel | adj compound | +p412:e8 | Same as khōridār 1. Same as khōrĕl
p1229:e18 | züñᵘ̈ | ज़॑ञू॒ | a woman | noun f |  | Feminine of zonᵘ 1
p110:e2 | bāna | बान | the womb | noun m |  | Connected with bāna 1
# words that Grierson joins to another one but Turner derives from a word of their own
p1061:e5 | ʦhapun | छ़पुन् | to be hidden, to hide; to take refuge (with) | verb Kashmiri-verb-class-3 |  | Same as chapun
p999:e6 | tōl | तोल् | weighing; weight; a machine for drawing water from a well … | noun m |  | Same as tul 3
p785:e1 | paṭa | पट | a slab, tablet, plate (of metal, for inscription or … | noun m |  | Same as paṭh
p109:e7 | bimasyunᵘ | बिमसिनु॒ | an earthworm | noun m |  | Same as buma-sin
p236:e16 | dīār |  | the Himalayan cedar, the deodar; the wood of this tree | noun m |  | Same as diva-dār
p415:e1 | khārun | खारुन् | to cause to rise, to raise, to elevate, lift up, carry up … | verb Kashmiri-verb-class-1 caus |  | Causative of khasun
p912:e7 | sọ̆mbᵃrun | स्वं॑ब्रुन् | to collect together, to gather (scattered articles) … | verb Kashmiri-verb-class-1 caus |  | Causative of samun
p1163:e7 | watharāwun | वथरावुन् | to spread out (a carpet, mat, or the like, on the ground) … | verb Kashmiri-verb-class-1 |  | Same as watharun
p618:e13 | nō | नो | particle of negation, equivalent to 'not', 'no', 'neither', 'nor' |  |  | Same as na
p835:e2 | ramun | रमुन् | to be pleased, delighted; to play, sport, amuse oneself; to remain, stay, abide | verb |  | Same as rambun
p952:e16 | swa | स्व | own; self | adj pron
# homonyms
p588:e19:b2 | mūrᵘ̈ | मूरू॒ | husked (of grain), used at the end of compounds | adj f alternate | <p588:e19
p589:e3 | mūrᵘ̈ | मूरू॒ | a small branch, a spray, a withe, a twig | noun f alternate | <p588:e13
p589:e4 | mūrᵘ̈ | मूरू॒ | a charge of an offence brought by the guilty person against an innocent person | noun f
p1236:e4:b2 | zuv | ज़ुव् | a louse | noun f alternate | <p1236:e4
p1237:e1 | zuv | ज़ुव् | the principle of life, life, existence (to be distinguished … | noun m alternate | <p1236:e2
p409:e10:b2 | khōr | खोर् | eating; an eater | adj noun m loanword loan:Persian alternate | <p409:e10 | Origin: Persian: خور
p410:e1 | khōr | खोर् | the foot of any living being | noun m alternate | <p409:e9
p435:e2:b2 | kal | कल् | a digit, or one-sixteenth part of the moon's diameter | noun f alternate | <p435:e2
# a phrase that another page explains, listed under both its words
p300:e18:b2 | girda-kŏnḍal | गिर्द-क्वंडल् | a circular mark, the boundary of any circular area | noun f compound | +p300:e18 +p456:e3
p131:e1:b27 | burza watun | बुर्ज़ वतुन् | a large, thin, split-off sheet or layer of birch-bark | noun m multiword-expression | +p131:e1 +p1165:e12
p799:e1:b9 | pathȧrⁱ wöñᵘ̈ | पथ॑रि॒ वा॑ञू॒ | on, or all over, the floor or bare ground | adv multiword-expression | +p799:e1 +p1128:e10
p113:e1:b25 | bangi-ṭiryuvᵘ | बंगि-टिर्युवु॒ | the female bhang blossom | noun m compound | +p113:e1 +p1036:e9 | Also written टिरिवु॒
p849:e11:b8 | rạtna-ʦö̃gijᵘ̈ | र॑त्न-च़ाँ॑गिजू॒ | lustration of a god, an honoured guest, or the like, by waving a lamp over his or her head | noun f compound | +p849:e11 +p1055:e2
p721:e1:b7 | phĕkⁱ-gav | फ्य॑कि॒-गव् | a garment of which the shoulder is tattered and torn | noun m compound | +p721:e1 +p316:e9
# two forms printed as one, and the ADDENDA
p958:e8:b3 | sŏyë̆ʦᵘ̈ karañĕ | स्वय॑च़ू॒ करञ | 'to make into wicks,' i.e. (in anger, or the like) to tear … | verb pl multiword-expression | +p958:e8
p383:e17:b4 | kŏchi hyonᵘ | क्वछि ह्य॑नु॒ | to take or carry in the bosom or lap | verb multiword-expression | +p383:e17
p383:e17:b5 | kŏchĕ hyonᵘ | क्वछ्य ह्य॑नु॒ | to take or carry in the bosom or lap | verb multiword-expression alternate | <p383:e17:b4
p52:e23:b10 | atiy | अतिय् | from that very place (within sight or pointed to) | adv | +p52:e23
p69:e20 | atiy | अतिय् | at that very time; for that very reason; used with verbs of going, etc. | adv
p52:e23:b12 | atiy-kinⁱ | अतिय्-किनि॒ | from that very place, even thence, used with verbs of motion | adv compound | +p52:e23
p1247:e35 | kāñᵉ̆r | काञ्र् |  | noun f diminutive | +p452:e5 | Diminutive of kônᵘ 1
p1247:e17 | döy | दा॑य् |  | interj
p1245:e32 | bē-dād | बे-दाद् | unjust; as a masculine noun, injustice, affliction | adj mf loanword loan:Persian |  | Origin: Persian: بے داد
p1245:e32:b2 | dād-i-bēdād |  | crying out for help or protection | noun m compound | +p1245:e32
# Latin names, and doubts of the dictionary itself
p33:e3 | andusurun | अन्दुसुरुन् | Wrightea antidysenterica | noun m
p92:e3:b2 | bāgar bang |  | Hyoscyamus niger | noun m multiword-expression | +p92:e3
p458:e29 | knīs |  | Dioscorea deltoidea | uncertain |  | Same as krís
p171:e11 | cailcalīra | चैल्चलीर | Parmelia chamchadalis | noun m uncertain
p1045:e24 | tattūr |  | Datura stramonium | noun m uncertain |  | Perhaps the same as tatūr
p482:e11 | kāshawah | काशवह् | a table- or dessert-spoon | noun m |  | Perhaps Turkish: قاشق
"""
KINDS = {title[2:]: list(lines) for (_, title), lines in groupby(
    ((title, line) for title, block in ((part.split("\n", 1)[0], part.split("\n")[1:]) for part in re.split(r"\n(?=# )", EXAMPLES.strip("\n")))
     for line in block if line), key=lambda pair: (0, pair[0]))}


@pytest.mark.parametrize("kind", KINDS)
def test_examples(kind):
    for _, example in KINDS[kind]:
        place, form, native, gloss, tags, links, remarks = (example.split(" | ") + [""] * 6)[:7]
        line = BY_KEY[key(place)]
        assert (line["Form"], line["Native"], line["Tags"]) == (form, native, tags), place
        assert line["Gloss"].startswith(gloss[:-2]) if gloss.endswith(" …") else line["Gloss"] == gloss, place
        assert "; ".join(filter(None, (line["Notes"], line["Etymology"]))) == remarks, place
        wanted = {"<": [line["Variant_Of_Key"]] * bool(line["Variant_Of_Key"]), "+": parents(line)}
        assert [link for mark in "<+" for link in (mark + name.split(":", 1)[1] for name in wanted[mark])] == links.split(), place


# ------------------------------------------------------------------ hand-made tables


def test_corrections_apply_exactly_once():
    fixes = read(PKG / "corrections.csv")
    assert len(fixes) == 522 and all(fix["Reason"] and fix["DSAL"] != fix["Read_As"] for fix in fixes)
    markup = {(page, entry): text for page, entry, text in source.snapshot_articles(import_source.SNAPSHOT)}
    for place in {(int(fix["Page"]), int(fix["Entry"])) for fix in fixes}:
        source.corrected(*place, markup[place])                               # fails if a text to replace is not there once
        with pytest.raises(AssertionError, match="is not there once"):
            source.corrected(*place, "")


def test_meanings_by_hand_stand_on_a_word():
    meanings = read(PKG / "meanings.csv")
    words = {(record["page"], record["entry"]): len(record.get("lemmas", [])) for record in AUDIT}
    assert len(meanings) == 456 == len({(line["Page"], line["Entry"], line["Lemma"]) for line in meanings})
    assert all(int(line["Lemma"]) < words[int(line["Page"]), int(line["Entry"])] for line in meanings)


def test_the_sample_was_reviewed_without_errors():
    sample, review = read(PKG / "sample.csv"), read(PKG / "sample-review.csv")
    assert Counter(line["Kind"] for line in sample) == {"headword": 20, "phrase": 20}
    assert [line["Entry_Key"] for line in sample] == [line["Entry_Key"] for line in review]
    assert {line["Material_Error"] for line in review} == {"no"}
    rounds = MANIFEST["seeded_sample_history"]
    assert rounds[-1] == {**rounds[-1], "seed": import_source.SAMPLE_SEED, "size": 40, "material_errors": 0}


# ------------------------------------------------------------------ works that a word is quoted from


def test_every_reference_belongs_to_a_row():
    assert len(QUOTED) == 26281 == len({(line["Entry_Key"], line["Siglum"]) for line in QUOTED})
    assert {line["Entry_Key"] for line in QUOTED} <= set(BY_KEY) and {line["Siglum"] for line in QUOTED} <= set(citations.WORKS)
    found = {(line["Entry_Key"].split(":", 1)[1], line["Siglum"]): line["Locator"] for line in QUOTED}
    assert (found["p370:e2:b4", "Śiv."], found["p370:e2:b4", "Rām."]) == ("203", "573")
    # what is said of the past participle ‹lūstᵘ› stands on it and on its verb ‹lōsun›
    assert (found["p534:e16:b3", "L.V."], found["p534:e16", "L.V."]) == ("3, 44, 98", "48, 60; 3, 44, 98")


@pytest.mark.parametrize("text, expected", [
    ("(L.V. 3, 44, 98; K.Pr. 18)", ["L.V. 3, 44, 98", "K.Pr. 18"]),
    ("(Śiv. 1108; H. xii, 19)", ["Śiv. 1108", "H. xii, 19"]),
    ("Śiv, 86", ["Śiv. 86"]), ("(K.Pr.12)", ["K.Pr. 12"]), ("W. (34)", ["W. 34"]),
    ("(Rām. 1108_c,_ 1130, 1143_f, g_)", ["Rām. 1108c, 1130, 1143fg"]),                 # the lines of a verse
    ("(Gr.Gr. lv, 175)", ["Gr.Gr. lv, 175"]), ("(Gr.Gr. 426ff.)", ["Gr.Gr. 426 ff."]),
    ("I.K. (iv, 119, 151)", ["I.K. iv, 119, 151"]), ("H. ii, 1, 5, etc.; v, 3", ["H. ii, 1, 5; v, 3"]),
    ("RT.Tr. I, 47_n,_ and II, 435", ["RT.Tr. I, 47 n.; II, 435"]), ("(El. p. 155)", ["El. p. 155"]),
    ("H. ‹khŏta›, iii, 8", ["H. iii, 8"]), ("K.Pr. 12 voc., 22, 142, 174 abl., 163", ["K.Pr. 12, 22, 142, 174, 163"]),
    # numbers that are something else
    ("(El., 2 1/4 inches)", ["El."]), ("Gr.Gr. 163 and p. 607_a_", ["Gr.Gr. 163"]),
    ("(Gr.Gr. 229, 236; 2 p.p. ‹x›)", ["Gr.Gr. 229, 236"]), ("(Gr.Gr. 227; 3 and 4 p.p.)", ["Gr.Gr. 227"]),
    # Rām in a name, H. for Hindī
    ("the bow of Rām Bạdᵃr", []), ("hallo Manasā Rām.", []), ("H. _khā jānā_", []),
])
def test_references(text, expected):
    assert [f"{found.siglum} {found.locator}".strip() for found in citations.citations(text)] == expected


# ------------------------------------------------------------------ reading


def article(html, ordinal=99):
    return parse.complete(parse.parse_article(1, ordinal, html), nagari.Witness())


def test_an_article_is_cut_into_words():
    found = article(
        "<hw><b>girda</b></hw> <d>गिर्द</d> <pa>گرده</pa> <d>। पूपविशेषः</d> m. anything round; esp. a kind of round flat cake. "
        "<b>-kŏnḍal</b> <d>क्वंडल् । परिधिः</d> f. (sg. dat. <b>-kŏnḍali</b> <d>-क्वंडलि</d> or <b>-kŏnḍüj<sup>ü</sup></b> <d>-क्वंड॑जू॒</d>, Gr.Gr. 69), "
        "a circular mark. --<b>karun</b> --<d>करुन्</d> m.inf. to make round.</span>")
    assert [node.kind for node in found.nodes] == ["main", "joined", "phrase"]
    assert [[form.roman for form in node.forms + node.inflections] for node in found.nodes] == [
        ["girda"], ["girda-kŏnḍal", "girda-kŏnḍali", "girda-kŏnḍüjᵘ̈"], ["girda karun"]]
    assert [node.forms[0].native for node in found.nodes] == ["गिर्द", "गिर्द-क्वंडल्", "गिर्द करुन्"]
    assert [node.meaning.gloss for node in found.nodes] == ["anything round; especially a kind of round flat cake", "a circular mark", "to make round"]
    assert (found.nodes[0].entry.persian, found.nodes[0].entry.sanskrit, found.nodes[1].entry.sanskrit) == ([(1, "گرده")], "पूपविशेषः", "परिधिः")
    assert found.nodes[1].inflections[0].labels == ["sg.", "dat."]


def test_a_dash_after_a_compound_stands_for_its_first_member():
    found = article("<hw><b>atha</b></hw> <d>अथ</d> m. the hand. <b>-dab</b> <d>-दब्</d> f. a blow. --<b>chalun</b> --<d>छलुन्</d> m.inf. to wash.</span>")
    assert [node.forms[0].roman for node in found.nodes] == ["atha", "atha-dab", "atha chalun"]
    found = article("<hw><b>adal-badal</b></hw> <d>अदल्-बदल्</d> m. exchange. --<b>dyun<sup>u</sup></b> --<d>द्युनु॒</d> m.inf. to exchange.</span>")
    assert [node.forms[0].roman for node in found.nodes] == ["adal-badal", "adal-badal dyunᵘ"]


@pytest.mark.parametrize("printed, gloss, relation, same", [
    ("m. a slave, bondsman; a servant (El.; YZ. 157; H. vi, 14).", "a slave, bondsman; a servant", None, []),
    ("to eat (El., K.Pr. 23). Cf. ‹y›.", "to eat", None, []),
    ("a tooth, tusk, i.q. ‹dand›; esp. of an elephant (Śiv. 23)", "a tooth, tusk; especially of an elephant", None, [("In one sense the same as", "dand", "")]),
    ("i.q. ‹x›, q.v.", "", None, [("The same as", "x", "")]),
    ("a lamp; caus. of ‹x›", "a lamp", ("caus. of", "x"), []),
    # a sign of doubt before a meaning, before a word, and alone
    ("a certain bird, ? a lark (? the bulbul, W. 114)", "a certain bird, perhaps a lark (perhaps the bulbul)", None, []),
    ("? ridicule (YZ. 121)", "perhaps ridicule", None, []), ("where? in what place?", "where? in what place?", None, []),
    ("a journey (El.) (? ‹pö̃than 3›, q.v.).", "a journey", None, [("Perhaps the same as", "pö̃than 3", "")]),
    ("(YZ. 90), ? meaning. Apparently translated as a noun", "", None, []),
    # quotation marks
    ("a greeting, \"how do you do?\" Cf. ‹ölⁱ-wākh›.", "a greeting, \"how do you do?\"", None, []),
    ("'at the last load (‹lākh›)'; hence, 'at last.'", "'at the last load'; hence, 'at last'", None, []),
])
def test_definitions(printed, gloss, relation, same):
    found = definitions.define(printed)
    assert (found.gloss, found.relation, found.same) == (gloss, relation, same)


@pytest.mark.parametrize("printed, meant", [
    ("to eat (with dat. of obj.)", "to eat (with the dative of the object)"),
    ("good; as subst. m., a good man", "good; as a masculine noun, a good man"),
    ("useless; adv. in vain", "useless; as an adverb, in vain"), ("a word of Skt. origin", "a word of Sanskrit origin"),
    ("f. a female; pl. the people", "(feminine) a female; (plural) the people"), ("the 2 p.p. of this verb", "the second past participle of this verb"),
    ("the letter m.", "the letter m."), ("to cause to sing", "to cause to sing"),
])
def test_abbreviations(printed, meant):
    assert abbreviations.in_full(printed) == meant


@pytest.mark.parametrize("labels, tags", [
    (["m."], "noun m"), (["f."], "noun f"), (["adj.", "c.g."], "adj mf"), (["conj. 1."], "verb Kashmiri-verb-class-1"), (["m.inf."], "verb"),
    (["conjnct."], "conj"), (["sg.", "dat."], "sg dat"), (["1 p.p."], "pp"), (["perf. part."], "perfect participle"),
    (["m.", "? dat."], "noun m"), (["? f."], "noun"), (["? conj. 3"], "verb"),                # the dictionary is not sure of it
])
def test_labels(labels, tags):
    assert grammar.grammar(labels) == (tags.split(), [])


# ------------------------------------------------------------------ the two spellings


@pytest.mark.parametrize("roman, native, read_as", [
    ("pạlᵃzawunᵃ", "प॑ल्ज़वुनु॒", "pạlᵃzawunᵘ"), ("sọ̆ngᵒlᵒ", "स्वं॑ग॒॑लु॒", "sọ̆ngᵒlᵘ"),
    ("mashᵉ̆kᵉ̆", "मश॒॑कि॒", "mashᵉ̆kⁱ"), ("wukᵘrᵘ", "वुक॒॑रू॒", "wukᵘ̈rᵘ̈"),
])
def test_raised_vowels_are_read_from_the_nagari(roman, native, read_as):
    word = ud.normalize("NFD", roman)
    for start, vowel in sorted(nagari.read_raised(word, ud.normalize("NFD", native)).items(), reverse=True):
        word = word[:start] + ud.normalize("NFD", vowel) + word[nagari.RAISED.match(word, start).end():]
    assert ud.normalize("NFC", word) == ud.normalize("NFC", read_as)


def test_spellings_are_compared_by_their_consonants():
    assert nagari.apart("kŏnḍal", "क्वंडल्") == nagari.apart("gulām", "ग्वलाम्") == 0 and nagari.apart("kŏnḍal", "करुन्") > 3


@pytest.mark.parametrize("word, end, whole", [
    ("yiwawunᵘ", "wüñᵘ̈", "yiwawüñᵘ̈"), ("lamawunᵘ", "-wüñᵘ̈", "lamawüñᵘ̈"), ("tasondᵘ", "sondᵘ", "tasondᵘ"),
    ("kāʦa-gor", "gȧrⁱ-bāy", "kāʦa-gȧrⁱ-bāy"),
])
def test_ends_are_joined_where_they_fit(word, end, whole):
    assert ud.normalize("NFC", joints.follow(word, end)) == ud.normalize("NFC", whole)


@pytest.mark.parametrize("typed, printed", [
    ("छ़़", "छ़"), ("क़", "क"), ("ब॑ॢञू॒", "ब॑िञू॒"), ("मकु?र्", "मकुर्"), ("वुक॒॑रू?below;", "वुक॒॑रू॒"),
])
def test_signs_of_the_digital_text(typed, printed):
    assert [(run.kind, run.text) for run in source.runs(f"<d>{typed}</d>")] == [("d", source.tidy_signs(printed))]


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and the edges that start there."""
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the Git LFS files are not downloaded")
    with opened(ROOT / "cldf/forms.csv") as handle:
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["Source"].startswith("grierson1932kashmiri[") and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    with opened(REGISTRY) as handle:
        idents = {line["Source_Key"]: line["Form_ID"] for line in csv.DictReader(handle)
                  if line["Source_Key"].startswith("grierson-kashmiri:") and line["Status"] == "active"}
    edges = {}
    with opened(ROOT / "cldf/edges.csv") as handle:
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
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]) or name in AWAITING_REBUILD, name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()), name


# linked to another word or group of CDIAL since the tables were built last; the next build brings them in
AWAITING_REBUILD = {"grierson-kashmiri:p81:e15", "grierson-kashmiri:p1045:e5", "grierson-kashmiri:p667:e3", "grierson-kashmiri:p733:e14"}


def test_every_link_survives_the_build(compiled):
    _, idents, edges = compiled
    linked, later = {link["Form_ID"]: (link["Kind"], link["Etymon_ID"]) for link in LINKS}, by_word(LATER)
    for name, line in BY_KEY.items():
        expected = {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else set()
        expected |= {("derived" if len(parents(line)) == 1 else "component", idents[part]) for part in parents(line)}
        expected |= {linked[idents[name]]} if idents[name] in linked else set()
        expected = with_later_links(as_built(idents[name], expected), later[idents[name]])
        there = edges.get(idents[name], set())
        assert there == expected or name in AWAITING_REBUILD or there <= expected and {
            (idents[name], parent, kind) for kind, parent in expected - there} <= awaiting_rebuild(), name
