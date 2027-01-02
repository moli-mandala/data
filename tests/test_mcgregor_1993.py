"""McGregor, The Oxford Hindi-English Dictionary (Oxford 1993): source package tests."""

import csv
import gzip
import io
import itertools
import json
import os
import re
import unicodedata as ud
from collections import Counter
from pathlib import Path

import pytest
from segments.tokenizer import Tokenizer

import _package_modules
from compiled import as_built, awaiting_rebuild, curated_links
import originals
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/mcgregor_hindi_1993"
STEM = "20261231-mcgregor-hindi"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
TEXTS = ROOT / f"data/other/entry_texts/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
PAGES = Path(os.environ.get("MCGREGOR_HINDI_PAGES", ROOT.parent / "tmp/mcgregor-hindi-pages.tar.xz"))
_PACKAGE, (agree, cdial, chosen, import_source, lexicon, parse, ring, rows, source) = _package_modules.load(
    PKG, "agree", "cdial", "chosen", "import_source", "lexicon", "parse", "ring", "rows", "source")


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
USAGE = read(TEXTS)
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
COUNTS = MANIFEST["counts"]
with opened(PKG / "audit.jsonl.gz") as lines:
    AUDIT = [json.loads(line) for line in lines]


def short(name):
    """``mcgregor:p14:e10:s6`` → ``p14:e10:s6``."""
    return name.removeprefix("mcgregor:")


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


def bare(text):
    """An etymology without its marks of paragraphs, italics, bold and raised letters."""
    return re.sub(r"</?(?:p|i|b|sup)>", "", text)


def blocks(text):
    """The parts of a table in this file, by their titles."""
    lines = text.strip().splitlines()
    for title, group in itertools.groupby(lines, key=lambda line, seen=[""]: seen.__setitem__(0, line) or seen[0] if line.startswith("# ") else seen[0]):
        yield title[2:], [line for line in group if line and not line.startswith("# ")]


def nowhere(found):
    """No row is wrong; otherwise the first ones are shown, with how many there are."""
    found = list(found)
    assert not found, (len(found), found[:12])


# ------------------------------------------------------------------ the installed files


def test_the_importer_gives_the_installed_files():
    """Only where DSAL's pages are at hand; they are not redistributed."""
    if not originals.present(PAGES, "the import from DSAL's text"):
        return
    made = import_source.Import(PAGES)
    assert [row.values() for row in made.rows] == RAW
    assert json.loads(json.dumps(made.audit())) == AUDIT
    assert made.texts() == read(TEXTS, header=False)[1:]
    assert made.sample() == read(PKG / "sample.csv", header=False)[1:]
    assert json.loads(json.dumps(made.summary())) == COUNTS


def test_the_manifest_names_the_files_as_they_are():
    files = MANIFEST["made by hand"] | MANIFEST["made by the importer"]
    assert len(files) == 10 and all(import_source.sha256(ROOT / name) == digest for name, digest in files.items())


def test_counts():
    assert len(ROWS) == len(BY_KEY) == COUNTS["rows"] and {len(line) for line in RAW} == {15}
    assert Counter(line["Language_ID"] for line in ROWS) == COUNTS["rows_by_language"]
    assert Counter("variant" if line["Variant_Of_Key"] else "borrowed" if line["Borrowed_From_Key"] else "reflex" if line["Parameter_ID"] else
                   "derived" if line["Derivation_Parent_Keys"] else "unlinked" for line in ROWS) == COUNTS["rows_by_link"]
    assert sum(not line["Gloss"] for line in ROWS) == COUNTS["rows_without_gloss"]
    assert len(USAGE) <= COUNTS["examples_of_use"] == sum(line["Content"].count("\n") + 1 for line in USAGE)


def test_every_article_and_every_word_is_accounted_for():
    assert len(AUDIT) == COUNTS["articles"] == 34975 == len({(record["page"], record["entry"]) for record in AUDIT})
    inside = [word for record in AUDIT for word in record.get("inside", [])]
    assert len(inside) == COUNTS["words_inside_articles"] and Counter(word["status"] for word in inside) == COUNTS["what_became_of_them"]
    assert {name for record in AUDIT for name in record.get("rows", [])} | {name for word in inside for name in word.get("rows", [])} == set(BY_KEY)
    without = {"an example of use", "no Hindi word", "joined to the headword"}
    nowhere((record["page"], record["entry"], word) for record in AUDIT for word in record.get("inside", []) 
            if word["status"] != "treated in another article" and bool(word.get("rows")) == (word["status"] in without))
    assert [word["printed"] for word in inside if word["status"] == "no Hindi word"] == ["?"]                      # p. 455, a word that DSAL's text has lost
    assert {record["status"] for record in AUDIT if "rows" not in record} == {"only names two other headwords"}


def test_rows_cite_the_page_and_the_headword():
    known = {(str(record["page"]), record["entry"]) for record in AUDIT}
    for line in ROWS:
        page, entry = re.match(r"mcgregor:p(\d+):e(\w+)", line["Entry_Key"]).groups()
        assert (page, entry) in known and line["Language_ID"] in ("H", "Brj", "OAw", "OH") and not line["Cognateset"], line["Entry_Key"]
        # two places are two citations: make_refs.py takes what stands after a semicolon for another source
        assert all(re.fullmatch(r"mcgregor\[p\. \d+, s\.v\. [^\[\];]+\]", cited) for cited in line["Source"].split(";")), line
        assert f"p. {page}, " in line["Source"], line


def test_the_bibliography_has_the_source():
    record = re.search(r"@\w+\{mcgregor,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[1]
    assert "permission via the SARVA project" in record and f"{COUNTS['rows']:,} rows" in record and f"{COUNTS['articles']:,} articles" in record


# ------------------------------------------------------------------ columns


def test_signs_of_the_printed_page_are_gone():
    """The book's abbreviations and DSAL's marks do not reach a column; ॐ is the one Devanagari sign in a meaning."""
    marks = r"[‹›{}⟨⟩_¶|<>�~#]|\s{2}|\s[,;)]"
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items()
            if re.search(marks + r"|[˚°]|^\s|\s$|\(\s|\s:|[;,:(]$|[,;:]\s*[,;:]|^\?|\(\)|\?\?", line["Gloss"]) or line["Gloss"].count("(") != line["Gloss"].count(")"))
    assert [short(name) for name, line in BY_KEY.items() if re.search("[\u0900-\u097f]", line["Gloss"])] == ["p147:e30"]
    nowhere((name, text) for name, line in BY_KEY.items() for text in (line["Notes"], bare(line["Etymology"])) if re.search(marks, text))
    nowhere((name, line["Etymology"]) for name, line in BY_KEY.items() if line["Etymology"].count("<i>") != line["Etymology"].count("</i>"))


def test_abbreviations_are_written_out():
    """Those of an example inside a bracket may stay, ‹(e.g. aparicit, adj. unacquainted)›, and so may "cf." and the variety of a plant."""
    printed = (r"(?<![\w.])(?:q\.v|s\.v|id|esp|usu|colloq|fig|Brbh|Av|Pl|HŚS|sthg|s\.o|sb|adj|adv|w|pl|sg|transf|specif|lit|reg|obs|arch|poet|pej|euph|iron|mod|mus|gram"
               r"|hind|musl|v\.t|v\.i|m|f|n|e\.g|i\.e|(?<!Citrullus )var|abbr|freq|partic|orig|prob|comp|ppn|conj|pron|voc|obl|dir|inv|ref|syn|opp|perh|corr)\.")
    free = r"\((?:[^()]|\([^()]*\))*\)|(?:e\.g|i\.e)\..*"
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items() if re.search(printed, re.sub(free, "", line["Gloss"])))
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items() if re.search(r"(?<![\w.])(?:sthg|q\.v|Brbh|Av|HŚS|esp|usu|colloq|specif)\b", line["Gloss"]))


def test_typing_slips_of_the_digital_text_are_gone():
    """What gave them away: ‹a obligation›, ‹be be›, ‹jugglers's›, ‹(=X)›, a word joined to the sign before it."""
    slips = r"\ba (?!one\b|once\b|o\b|eu|ew|use|user|\w+ (?:=|or)\b)[aeio][a-z]+|\ban (?!h)[bcdfgj-np-tv-z][a-z]+|(?<!witnes)s's\b|\(=[^\s)]|[,;:][A-Za-z(]|[a-z][A-Z]"
    nowhere((name, m[0], line["Gloss"]) for name, line in BY_KEY.items() if (m := re.search(slips, line["Gloss"])))
    assert {(short(name), m[0]) for name, line in BY_KEY.items() if (m := re.search(r"\b(\w+) \1\b", re.sub(r"'[^']+'", "", line["Gloss"])))} == {("p1076:e1", "hee hee"), ("p713:e35:s3", "yes yes")}


def test_numbers_of_meanings_run_from_one():
    """Only one meaning counts otherwise: ‹(5) perhaps (1)›, which refers to a meaning of its own word."""
    wrong = []
    for name, line in BY_KEY.items():
        numbers = [int(n) for n in re.findall(r"(?:^|(?<=; )|(?<=: )|(?<=\) ))\((\d+)(?=[,)])", line["Gloss"])]
        if numbers != list(range(1, len(numbers) + 1)) or len(numbers) == 1:
            wrong.append(short(name))
    assert wrong == ["p884:e19"]


def test_the_two_spellings_agree():
    letters = set(" -'·,ʾʿ\u0302\u0303\u0304\u0301\u0306\u0307\u0308\u030c\u0310\u0323\u0325\u0331")
    nowhere((name, line["Form"]) for name, line in BY_KEY.items() if any(not ("a" <= letter <= "z" or letter in letters) for letter in ud.normalize("NFD", line["Form"])))
    nowhere((name, line["Native"]) for name, line in BY_KEY.items() if re.search("[^\u0900-\u0903\u0905-\u094d\u0950\u093c\u093d, -]", ud.normalize("NFD", line["Native"])))
    nowhere((name, line["Native"], line["Form"]) for name, line in BY_KEY.items() if re.search(r"^ | $| {2}|- |[^ ] -| -|--", line["Native"] + "|" + line["Form"]))
    nowhere((name, line["Native"], line["Form"]) for name, line in BY_KEY.items() if not agree.agree(line["Native"], line["Form"]))


def test_a_pronunciation_is_the_one_that_the_book_gives():
    given = {short(name): line["Phonemic"] for name, line in BY_KEY.items() if line["Phonemic"]}
    assert len(given) == 76 and given["p1:e27"] == "əṅkəs" and given["p2:e27"] == "ə̃gara"
    assert all(re.fullmatch(r"[^/\[\]~\s]+(?:, [^/\[\]~\s]+)*", value) for value in given.values()), given


def test_tags_are_registered():
    registered = {line["Tag"] for line in read(ROOT / "cldf/tags.csv")} | {line["Tag"] for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    assert {tag: count for tag, count in used.items() if tag.startswith("loan:")} == COUNTS["loans"]
    assert not {tag for tag in used if not tag.startswith("loan:")} - registered - GENDER_TAGS - GRAMMATICAL_TAGS
    assert {tag for tag in used if tag.startswith("dialect:")} == {f"dialect:H:mcgregor-h-{name}" for name in (
        "western:Western", "eastern:Eastern", "northern:Northern", "southern:Southern", "rajasthan:Rajasthan", "bihar:Bihar", "dakhini:Dakhini")}
    for name, line in BY_KEY.items():
        tags = line["Tags"].split()
        assert len(tags) == len(set(tags)) and ("alternate" in tags) >= bool(line["Variant_Of_Key"]), (name, tags)
        assert ("loanword" in tags) == any(tag.startswith("loan:") for tag in tags), (name, tags)


def test_examples_of_use():
    seen = {(line["Entry_Key"], line["Source"]) for line in USAGE}
    assert len(seen) == len(USAGE) and {line["Entry_Key"] for line in USAGE} <= set(BY_KEY)
    assert {(line["Form_ID"], line["Kind"], line["Format"]) for line in USAGE} == {("", "usage", "markdown")}
    nowhere(line for text in USAGE for line in text["Content"].split("\n") if not re.fullmatch("- \\*[^*\u0900-\u097f]+\\* \\([\u0900-\u097f0-9 ,.?!()-]+\\)(?: ‘[^‘’]+’)?", line))


# ------------------------------------------------------------------ links


def test_a_row_has_one_kind_of_link():
    """The build takes a second one for a rival origin. It leads the words of Turner's Addenda to their main entry."""
    numbers = {line["Parameter_ID"] or line["Borrowed_From_Key"].removeprefix("id:") for line in ROWS} - {""}
    entries = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)}
    assert numbers <= entries
    known = set(BY_KEY)
    for name, line in BY_KEY.items():
        kinds = [bool(line[column]) for column in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")]
        assert sum(kinds) < 2 and len(parents(line)) < 3 and {line["Variant_Of_Key"], *parents(line)} - {""} <= known and name not in (line["Variant_Of_Key"], *parents(line)), name
        assert bool(line["Parameter_ID"]) <= ("loanword" not in line["Tags"].split()), name


def test_no_word_comes_from_itself():
    done = set()
    for name in BY_KEY:
        path, waiting = set(), [name]
        while waiting:
            at = waiting.pop()
            if at in done or at in path:
                assert at in done or at != name, (name, path)
                continue
            path.add(at)
            waiting += parents(BY_KEY[at]) + [BY_KEY[at]["Variant_Of_Key"]] * bool(BY_KEY[at]["Variant_Of_Key"])
        done |= path


def test_a_word_inside_an_article_belongs_to_it():
    """Its base is the headword or a word of the same article, or another headword that the phrase also contains."""
    for name, line in BY_KEY.items():
        if ":s" in name and (parents(line) or line["Variant_Of_Key"]):
            article, bases = name.split(":s")[0], parents(line) or [line["Variant_Of_Key"]]
            place = f"p. {re.search(r'p(?=[0-9])([0-9]+)', article)[1]}, "
            assert any(base.split(":s")[0] == article or ":s" not in base or place in BY_KEY[base]["Source"] for base in bases), (name, bases)


# ------------------------------------------------------------------ the tables made by hand


def test_repairs_say_why():
    corrections, slips = read(PKG / "corrections.csv"), read(PKG / "slips.csv")
    assert all(line["Reason"] and line["Find"] and line["Find"] != line["Replace"] for line in corrections)
    assert len({(line["Page"], line["Entry"], line["Find"]) for line in corrections}) == len(corrections)
    assert all(line["Word"] and line["Right"] and line["Word"] != line["Right"] for line in slips)
    assert len({(line["Page"], line["Entry"], line["Word"]) for line in slips}) == len(slips)
    headwords = read(PKG / "headwords.csv")
    assert all(line["Reason"] and (line["Native"], line["Roman"]) != (line["Right_Native"], line["Right_Roman"]) for line in headwords)
    known = {(str(record["page"]), record["entry"]) for record in AUDIT}
    for name in ("slips", "phrases", "bases", "etyma"):
        nowhere(line for line in read(PKG / f"{name}.csv") if (line["Page"], line["Entry"]) not in known)


def test_origins_chosen_by_hand_take_effect():
    rows_of = {(str(record["page"]), record["entry"]): [BY_KEY[name] for name in record.get("rows", [])] for record in AUDIT}
    for line in read(PKG / "bases.csv"):
        found, named = rows_of[line["Page"], line["Entry"]], line["Bases"]
        if not named:                                                 # the word in question is not the article's base
            assert found and not any(parents(row) for row in found) and line["Words"], line
            continue
        wanted = {f"mcgregor:{part}" for part in named.lstrip("=").split("+")}
        if named.startswith("="):
            assert any({row["Variant_Of_Key"]} & {name for want in wanted for name in BY_KEY if name == want or name.startswith(want + ":") and ":s" not in name} for row in found), line
        else:
            assert any(len(parents(row)) == len(wanted) for row in found), line
    for line in read(PKG / "etyma.csv"):
        numbers = {row["Parameter_ID"] or row["Borrowed_From_Key"].removeprefix("id:") for row in rows_of[line["Page"], line["Entry"]]}
        assert line["Turner"] in numbers and line["Reason"], line


def test_the_sample_was_read_against_the_text():
    sample, review = read(PKG / "sample.csv"), read(PKG / "sample-review.csv")
    assert len(sample) == 40 == len(review) and [line["Entry_Key"] for line in sample] == [line["Entry_Key"] for line in review]
    assert {line["Material_Error"] for line in review} == {"no"}
    for line in sample:
        row = BY_KEY[line["Entry_Key"]]
        assert all(row[column] == line[column] for column in ("Source", "Language_ID", "Form", "Native", "Gloss", "Tags", "Etymology", "Notes")), line


# ------------------------------------------------------------------ sounds


PROFILE = Tokenizer(str(ROOT / "conversion/mcgregor-hindi.txt"))


def converted(word):
    return ud.normalize("NFC", PROFILE(word, column="IPA").replace(" ", "").replace("#", " "))


@pytest.mark.parametrize("word, house", [
    ("aḵẖbār", "axbār"), ("ḡazal", "ɣazal"), ("aṁkaṛnā", "ãkaṛnā"), ("aṅgūr", "aŋgūr"), ("añchar", "añcʰar"), ("jhūṭh", "jʰūṭʰ"), ("kanhaiyā", "kanʰaiyā"),
    ("kulhāṛī", "kulʰāṛī"), ("agʾhan", "aghan"), ("a·cyut", "acyut"), ("kr̥ṣṇă", "kr̩ṣṇa"), ("duḥkh", "duḣkʰ"), ("nar-siṃh", "nar-siṁh"), ("prêt", "pret"),
    ("sâkṣī", "sākṣī"), ("zěhn", "zɛhn"), ("auṁdhā", "ãũdʰā"), ("kamaümr", "kamaumr"), ("taʿālā", "taʿālā"), ("aṅk denā", "aŋk denā"),
    ("ām ke ām, guṭhlī ke dām", "ām ke ām, guṭʰlī ke dām"),
])
def test_letters_become_those_of_the_house(word, house):
    assert converted(word) == ud.normalize("NFC", house)


def test_the_build_reads_every_row():
    errors = io.StringIO()
    parsed, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert not errors.getvalue() and [node.entry_key for node in parsed] == list(BY_KEY)
    nowhere((node.entry_key, node.form) for node in parsed if node.form != converted(BY_KEY[node.entry_key]["Form"]) or "�" in node.form)
    nowhere((node.entry_key, node.tags) for node in parsed if not set(BY_KEY[node.entry_key]["Tags"].split()) <= set(node.tags.split() if isinstance(node.tags, str) else node.tags))


# ------------------------------------------------------------------ rules, on made-up articles


@pytest.fixture(scope="module")
def turner():
    return cdial.Turner(ROOT)


def marked_up(article):
    """A made-up article in DSAL's mark-up: ‹word roman [_italic_], f. #1. meaning. — ‹phrase›, meaning.›, where ^1^ is a raised number."""
    word, roman, rest = re.match(r"((?:\^\d\^)?\S+) (\S+)(.*)", article, re.S).groups()
    homonym, word = re.match(r"(?:\^(\d)\^)?(.*)", word).groups()
    for sign, tag in ((r"_([^_]*)_", r"<i>\1</i>"), (r"\^([^^]*)\^", r"<sp>\1</sp>"), (r"‹(.*?)›", r"<shw>\1</shw>"), (r"#(?=\d)", "<def>"),
                      ("(-?[\u0900-\u097f](?:[\u0900-\u097f \\-]*[\u0900-\u097f\\-])?)", r"<deva>\1</deva>")):
        rest = re.sub(sign, tag, rest)
    return f"<div>\n <hw>{f'<sp>{homonym}</sp>' if homonym else ''}<deva>{word}</deva> <tran>{roman}</tran></hw> {rest.strip()}</span>\n</div>"


def imported(articles, turner):
    page = f"<div class='container {source.START}'>          \n" + "\n".join(map(marked_up, articles)) + f"\n<div class='{source.END}'>"
    found = [parse.read(raw.page, raw.entry, raw.html) for raw in source.articles({1: page}, {}, {})]
    builder = rows.Builder(found, lexicon.Lexicon(found, {}), turner, {}, chosen.Chosen({}, {}, {}))
    return builder.build(), builder.usage


def relation(number, donor, variant, bases):
    """``< 55`` inherited, ``← id:55`` borrowed, ``= e1`` another form of a word, ``+ e1 e2`` formed from words."""
    return f"< {number}" if number else f"← {donor}" if donor else f"= {variant}" if variant else "+ " + " ".join(bases) if bases else ""


MADE_UP = """
# an inherited word leads to Turner's headword
लोहार lohār [_lohakāra-_], m. a blacksmith.
> e1 | H | lohār | लोहार | a blacksmith | noun m | < 11159

# a raised number is Turner's number of the homonym, inside or outside the italics; without it no choice is made
काला kālā [_kāla-_^1^], adj. black.
काल kāl [_kāla-^2^_], m. time.
नैन nain [ad. _nayana-_], m. the eye.
> e1 | H | kālā | काला | black | adj | < 3083
> e2 | H | kāl | काल | time | noun m | < 3084
> e3 | H | nain | नैन | the eye | noun m loanword loan:Sanskrit

# a raised asterisk is an asterisk
अकेला akelā [^*^_ekkalla-_: Pkt. _ekkalla-_], adj. alone.
> e1 | H | akelā | अकेला | alone | adj | < 2506

# an entry of Turner's that has no row in his list of headwords
कोस kos [_krośa-_], m. a measure of distance.
> e1 | H | kos | कोस | a measure of distance | noun m | < 3611

# a loan from Sanskrit is borrowed from the same word in Turner, and ś is not s
कवि kavi [S.], m. a poet.
शूर śūr [S.], m. a hero.
सूर sūr [S.], m. the sun.
> e1 | H | kavi | कवि | a poet | noun m loanword loan:Sanskrit | ← id:2964
> e2 | H | śūr | शूर | a hero | noun m loanword loan:Sanskrit | ← id:12569
> e3 | H | sūr | सूर | the sun | noun m loanword loan:Sanskrit | ← id:13574

# the plural of an Arabic word is Arabic; a word that came through Persian is Persian
अख़बार aḵẖbār [A.: pl. of _ḵẖabar_], m. a newspaper.
अक़्ल aql [P. _ʿaql_: ← A.], f. sense.
> e1 | H | aḵẖbār | अख़बार | a newspaper | noun m loanword loan:Arabic
> e2 | H | aql | अक़्ल | sense | noun f loanword loan:Persian

# suffixes and prefixes are not linked to a word that is spelt like them
-कर -kar [S.], suffix (in compounds). doing, making.
> e1 | H | -kar | -कर | (in compounds) doing, making | suffix loanword loan:Sanskrit

# a word formed from a Hindi word leads to that word, one compared with it does not
चमकना camaknā [*_camakk-_], v.i. to shine.
चमकीला camkīlā [cf. H. _camaknā_], adj. glittering.
चमार camār [conn. _carman-_], m. a worker in leather.
> e1 | H | camaknā | चमकना | to shine | verb intr | < 4676
> e2 | H | camkīlā | चमकीला | glittering | adj | + e1
> e3 | H | camār | चमार | a worker in leather | noun m

# a meaning can have an origin of its own
चाँद cāṁd [_candra-_], m. #1. the moon. #2. the crown of the head. #3. [cf. H. _cāṁdī_] silver.
> e1 | H | cāṁd | चाँद | (1) the moon; (2) the crown of the head; (3) silver | noun m | < 4661

# "=" without a bracket names another form of the word, "=" in a bracket another word
आग āg [_agni-_], f. fire.
आगि āgi , f. Brbh. = आग.
पावक pāvak [S.], m. fire (= आग).
> e1 | H | āg | आग | fire | noun f | < 55
> e2 | Brj | āgi | आगि | fire | noun f alternate | = e1
> e3 | H | pāvak | पावक | fire (= āg) | noun m loanword loan:Sanskrit

# old literature: a word marked for two languages has a row in each
नैना nainā , m. Brbh. Av. the eye.
पोथा pothā , m. E.H. a book.
> e1 | Brj | nainā | नैना | the eye | noun m
> e1:oaw | OAw | nainā | नैना | the eye | noun m
> e2 | OH | pothā | पोथा | a book | noun m

# a region is a dialect tag; a bracket after "reg." is one only if it names a region
टीप ṭīp , f. reg. (W.) a note.
टाप ṭāp , f. reg. (a thing) that covers.
> e1 | H | ṭīp | टीप | a note | noun f dialectal dialect:H:mcgregor-h-western:Western
> e2 | H | ṭāp | टाप | (a thing) that covers | noun f dialectal

# "iron", "poet", "arch", "fig" and "prop" at the end of a meaning are words
आहन āhan [P. _āhan_], m. iron.
कवी kavī , m. a singer, poet.
टेक ṭek , f. #1. a support, prop. #2. iron. a whim. #3. fig. a refuge.
> e1 | H | āhan | आहन | iron | noun m loanword loan:Persian
> e2 | H | kavī | कवी | a singer, poet | noun m
> e3 | H | ṭek | टेक | (1) a support, prop; (2) (ironic) a whim; (3) (figurative) a refuge | noun f

# references: a number names one meaning, "id." is the word before, "~" the headword
जीव jīv [S.], m. #1. life, the soul. #2. a living creature. — ‹जीव-योनि›, f. born containing a soul: = ~, 2. ‹जीव-लोक›, m. the world of the living. ‹जीव-जगत›, m. id.
> e1 | H | jīv | जीव | (1) life, the soul; (2) a living creature | noun m loanword loan:Sanskrit
> e1:s1 | H | jīv-yoni | जीव-योनि | born containing a soul: a living creature | noun f | + e1
> e1:s2 | H | jīv-lok | जीव-लोक | the world of the living | noun m | + e1
> e1:s3 | H | jīv-jagat | जीव-जगत | the world of the living | noun m | + e1

# a reference takes over only the meanings of its own word class
झट jhaṭ [*_jhaṭṭ-_], m. & adj. #1. m. quickness. #2. adj. quick; adv. quickly, at once. — ‹~ से›, adv. = ~. ‹झटपट›, adv. this very moment, = ~.
अज्ञान ajñān [S.], m. & adj. #1. m. ignorance. #2. adj. ignorant.
अजान ajān , adj. = अज्ञान.
> e1 | H | jhaṭ | झट | (1) quickness; (2) quick; (adverb) quickly, at once | noun m adj | < 5327
> e2 | H | ajñān | अज्ञान | (1) ignorance; (2) ignorant | noun m adj loanword loan:Sanskrit
> e3 | H | ajān | अजान | ignorant | adj alternate | = e2
> e1:s1 | H | jhaṭ se | झट से | quickly, at once | adv multiword-expression | + e1
> e1:s2 | H | jhaṭpaṭ | झटपट | this very moment, quickly, at once | adv | + e1

# a homonym is meant by its number, or by the word class
^1^पर par [_uppari-_], ppn. on, upon.
^2^पर par [S.], m. an enemy.
^3^पर par [P. _par_], m. a wing.
पै pai , ppn. Brbh. = पर.
परा parā , m. reg. = ^3^पर.
> e1 | H | par | पर | on, upon | postp | < 2333
> e2 | H | par | पर | an enemy | noun m loanword loan:Sanskrit | ← id:7793
> e3 | H | par | पर | a wing | noun m loanword loan:Persian
> e4 | Brj | pai | पै | on, upon | postp alternate | = e1
> e5 | H | parā | परा | a wing | noun m dialectal alternate | = e3

# a reference to a word that the book does not have is a remark
चकोटना cakoṭnā , v.t. Brbh. = चिकोटना.
> e1 | Brj | cakoṭnā | चकोटना |  | verb tr |  | the same as cikoṭnā (चिकोटना)

# "see" leads to the meaning; "= next" is the next article, or the next word inside
करनी karnī , f. a deed.
करणी karṇī , f. see करनी.
भोला bholā , adj. = next.
भोंदू bhoṁdū , adj. simple, artless. — ‹भोंदू-पन›, m. = next. ‹भोंदू-पना›, m. simplicity.
> e1 | H | karnī | करनी | a deed | noun f
> e2 | H | karṇī | करणी | a deed | noun f alternate | = e1
> e3 | H | bholā | भोला | simple, artless | adj
> e4 | H | bhoṁdū | भोंदू | simple, artless | adj
> e4:s1 | H | bhoṁdū-pan | भोंदू-पन | simplicity | noun m | + e4
> e4:s2 | H | bhoṁdū-panā | भोंदू-पना | simplicity | noun m | + e4

# phrases: "~" and "˚" are written out, "or" makes two rows, a bracket after the phrase is a note
काम kām [_karman-_], m. #1. work. #2. an affair. — ‹~ करना (को)›, to work. ‹~ निकालना, or साधना (अपना)›, to gain one's end. ‹कामगार›, m. a workman. ‹˚ई›, adj. busy.
> e1 | H | kām | काम | (1) work; (2) an affair | noun m | < 2892
> e1:s1 | H | kām karnā | काम करना | to work | multiword-expression verb | + e1 | with ko (को)
> e1:s2 | H | kām nikālnā | काम निकालना | to gain one's end | multiword-expression verb | + e1 | with apnā (अपना)
> e1:s2+1 | H | kām sādhnā | काम साधना | to gain one's end | multiword-expression verb alternate | = e1:s2 | with apnā (अपना)
> e1:s3 | H | kāmgār | कामगार | a workman | noun m | + e1
> e1:s4 | H | kāmgārī | कामगारी | busy | adj | + e1:s3

# a dash that DSAL has twice is no hyphen
दया dayā [S.], f. compassion. – ‹-दयाकर›, adj. compassionate.
> e1 | H | dayā | दया | compassion | noun f loanword loan:Sanskrit | ← id:6185
> e1:s1 | H | dayākar | दयाकर | compassionate | adj | + e1

# a sentence is an example of use and no word
भूख bhūkh [_bubhukṣā-_], f. hunger. — ‹मुझे ~ लगी है›, I am hungry. ‹~ लगना›, to feel hungry.
> e1 | H | bhūkh | भूख | hunger | noun f | < 9286
> e1:s2 | H | bhūkh lagnā | भूख लगना | to feel hungry | multiword-expression verb | + e1
* *mujhe bhūkh lagī hai* (मुझे भूख लगी है) ‘I am hungry’

# a compound under both of its words is one row
घर ghar [*_ghara-_], m. a house. — ‹घर-द्वार›, m. house and home.
द्वार dvār [S.], m. a door. — ‹घर-द्वार›, m. house and home; household.
> e1 | H | ghar | घर | a house | noun m | < 4428
> e2 | H | dvār | द्वार | a door | noun m loanword loan:Sanskrit | ← id:6663
> e1:s1 | H | ghar-dvār | घर-द्वार | house and home; household | noun m | + e1 e2

# signs inside a meaning
पड़की paṛkī , f. a dove; ? the ring-dove.
चील cīl [_cilla-_], f. the white kite (?? white vulture).
कालिमा kālimā , f. #1. blackness, &c. = कालिख. #2. stain. —
चीख़ cīḵẖ , f. a cry, scream; &c.
उचापत ucāpat , f. credit (with a tradesman) (W.).
> e1 | H | paṛkī | पड़की | a dove; perhaps the ring-dove | noun f
> e2 | H | cīl | चील | the white kite (perhaps white vulture) | noun f | < 4829
> e3 | H | kālimā | कालिमा | (1) blackness, etc. (= kālikh); (2) stain | noun f
> e4 | H | cīḵẖ | चीख़ | a cry, scream, etc. | noun f
> e5 | H | ucāpat | उचापत | credit (with a tradesman) (western dialect) | noun f

# labels become tags, or stand in a bracket before the meaning
लुगाई lugāī , f. reg. pej. a woman.
बंदर bandar [_vānara-_], m. #1. a monkey. #2. fig. a fool. #3. colloq. a naughty child.
धन dhan [S.], m. #1. wealth. #2. _math._ the sign +.
> e1 | H | lugāī | लुगाई | a woman | noun f dialectal pejorative
> e2 | H | bandar | बंदर | (1) a monkey; (2) (figurative) a fool; (3) (colloquial) a naughty child | noun m | < 11515
> e3 | H | dhan | धन | (1) wealth; (2) (mathematics) the sign + | noun m loanword loan:Sanskrit | ← id:6717

# two compounds that are spelt alike have a number, which is no part of the word
चौ- cau- [_catur-_], adj. four: — ‹^1^चौबारा›, m. an assembly-room. ‹^2^चौबारा›, adv. four times.
> e1 | H | cau- | चौ- | four | adj
> e1:s1 | H | caubārā | चौबारा | an assembly-room | noun m | + e1
> e1:s2 | H | caubārā | चौबारा | four times | adv | + e1
"""


@pytest.mark.parametrize("title, lines", blocks(MADE_UP), ids=lambda value: value if isinstance(value, str) else "")
def test_rules(title, lines, turner):
    made, usage = imported([line for line in lines if line[0] not in ">*"], turner)
    found = ["> " + " | ".join([row.key.removeprefix("mcgregor:p1:"), row.language, row.form, row.native, row.gloss, " ".join(dict.fromkeys(row.tags)),
                                relation(row.parameter, row.borrowed_from, row.variant_of.removeprefix("mcgregor:p1:"), [part.removeprefix("mcgregor:p1:") for part in row.parents]),
                                "; ".join(map(rows.said, row.notes))]).rstrip(" |") for row in made]
    assert found + [f"* {text}" for _, text, _ in usage] == [line for line in lines if line[0] in ">*"]


@pytest.mark.parametrize("head, word, rest, whole", [
    ("चित्र", "चित्र-लेखक", "-लेखन", "चित्र-लेखन"), ("त्रिशूल", "त्रिशूल", "धारी", "त्रिशूलधारी"), ("चित्र", "चित्रांकन", "आंकित", "चित्रांकित"), ("शिल्प", "शिल्प", "ई", "शिल्पी"),
    ("दुष्-", "दुष्कृत", "इ", "दुष्कृति"), ("नाम", "नाम-निर्देश", "अन", "नाम-निर्देशन"), ("सम", "समकालीन", "ता", "समकालीनता"), ("महेश", "महेश", "श्वर", "महेश्वर"),
])
def test_shortened_words_are_written_out(head, word, rest, whole):
    assert ring.full(head, word, rest)[0] == ud.normalize("NFC", whole)


# ------------------------------------------------------------------ words of the book


EXAMPLES = """
# Turner's number of the homonym stands inside the italics in DSAL's text
p341:e3 | OH | chāṁd | छाँद | a hobble (for animals) | noun f | < 4984 | *chanda-³
p341:e11 | Brj | chāk | छाक | intoxication | noun f | < 4956 | *chakka-¹
p342:e20 | H | chār | छार | (1) ash, ashes; (2) alkali; (3) (by extension) dust; (4) … | noun m adj | < 3674 | kṣāra-¹
p392:e35 | H | jhāṁpā | झाँपा | a large basket lid | noun m | < 5337 | *jhamp-²
# the plural of an Arabic word
p9:e39 | H | aqvām | अक़वाम | peoples, nations; communities | noun m loanword loan:Arabic |  | Urdu rather than Hindi; A. aqvām, pl. of qaum
p12:e8 | H | aḵẖbār | अख़बार | a newspaper | noun m loanword loan:Arabic |  | A. aḵẖbār, pl. of ḵẖabar
# a meaning has an origin of its own, or each has one
p4:e31 | H | aṇṭī | अंटी | (1) a reel or frame on which thread, etc. is wound; (2) … | noun f | < 181 | *aṇṭa-; (3) ? × aṭṭ-¹
p106:e33 | H | -iyā | -इया | (1) forms chiefly agent nouns (e.g. ḍākiyā, m. postman; … | suffix |  | (1) chiefly -ika-; (2) -ikā-; (3) -ika-
# a general meaning before the first number
p9:e1 | H | akaṛ | अकड़ | twist, distortion: (1) stiffness, hardness; (2) … | noun f | + p9:e2 | cf. H. akaṛnā
p16:e19 | H | a·cyut | अच्युत | not fallen: (1) fixed; imperishable, permanent; immortal; … | adj noun m loanword loan:Sanskrit |  | S.
# a pronunciation in the column Phonemic
p1:e27 | H | aṅkuś | अंकुश | (1) a goad; (2) (by extension) spur, impetus; (3) inhibition | noun m loanword loan:Sanskrit | ← id:111 | S.
p2:e27 | H | aṅgārā | अंगारा | (1) a glowing coal; (2) a spark; cinder; burning matter; … | noun m adj | < 125 | aṅgāra-
# words that McGregor cites from Platts or the Hindī śabd-sāgar, and words of Urdu
p2:e24 | H | aṅgākṛī | अंगाकड़ी | a small bread-cake baked on hot coals | noun f |  | Cited from Platts and Hindī śabd-sāgar
p2:e23 | H | aṅgā | अंगा | nurse, nursemaid | noun f loanword loan:Sanskrit |  | Cited from Platts; S.
p17:e21 | H | ajal | अजल | death, the appointed hour of death | noun f loanword loan:Arabic |  | Urdu rather than Hindi; A. ajal
# a word of older literature in two languages
p7:e14 | Brj | aṁdhiyār | अँधियार | (1) dark; dim; (2) darkness, etc.; shadow; (3) haze, mist | adj noun m | < 386 | andhakāra-, *andhī̆kāra-
p7:e14:oaw | OAw | aṁdhiyār | अँधियार | (1) dark; dim; (2) darkness, etc.; shadow; (3) haze, mist | adj noun m | < 386 | andhakāra-, *andhī̆kāra-
p9:e12:oaw | OAw | akan- | अकन- | to hear; to listen for (a sound) | verb tr | < 1001 | ākarṇayati
# a word of older literature that a region of today has too
p354:e36 | Brj | jad | जद | (1) when, at the time when; while; (2) whereas | adv
p354:e36:h | H | jad | जद | (1) when, at the time when; while; (2) whereas | adv dialect:H:mcgregor-h-rajasthan:Rajasthan
p563:e7:h | H | nibal | निबल | weak | adj dialectal alternate | = p569:e28
# regions
p4:e10 | H | añjanī | अंजनी | a rice crop in the hills, cut in September | noun f diminutive dialectal dialect:H:mcgregor-h-western:Western | + p4:e4 | cf. H. ¹añjanā
p21:e16 | H | aṛhaunā | अढ़ौना | an assigned task | noun m dialectal dialect:H:mcgregor-h-eastern:Eastern |  | cf. ādhāpayati
p155:e6 | H | kakkā | कक्का | the sound /k/; the letter ka | noun m dialectal dialect:H:mcgregor-h-northern:Northern |  | cf. ka-kāra-
p10:e40 | H | aqqal-bār | अक़्क़ल-बार | (Platts) the Indian shot-plant, Canna indica | noun f dialectal dialect:H:mcgregor-h-southern:Southern
p20:e18 | H | aṛcal | अड़चल | obstacle, hindrance, difficulty (in the matter of, meṁ) | noun f dialectal dialect:H:mcgregor-h-rajasthan:Rajasthan alternate | = p20:e17
p10:e37 | H | akol | अकोल | a plant of the genus Alanguin (rubbing oil from its nuts on … | noun m archaic dialectal dialect:H:mcgregor-h-bihar:Bihar | < 113 | aṅkolla-
p161:e10 | H | kaṛāvā | कड़ावा | care, charge, trust (= zimmā) | noun m dialect:H:mcgregor-h-dakhini:Dakhini |  | Cited from Platts
# articles that DSAL's text cuts in two or runs together
p498:e27 | H | dīṭh | दीठ | (1) sight; (2) vision; (3) look, glance; (4) view (of … | noun f | < 6520 | synonym of dr̥ṣṭi, ¹nazar, and ¹āṁkh in many usages; dr̥ṣṭi-
p498:e27:s1 | H | dīṭh bāṁdhnā | दीठ बाँधना | to enchant | multiword-expression verb | + p498:e27
p304:e1b | H | camraudhā | चमरौधा | (1) made of leather: of heavy or country make (shoes); (2) … | adj noun f dialectal
p761:e6b | H | bharā | भरा | (1) filled, full, etc.; (2) fullness, filling: contents; … | adj noun m
p961:e18b | H | saṅkār | संकार | a sign; nod, wink; call (to) | noun f dialectal | + p961:e20 | cf. H. saṅkārnā
p272:e5:s16 | H | gul-dān | गुल-दान | a flower-vase | noun m | + p272:e5 | P. -dān
# headwords repaired from their other spelling
p5:e7 | H | aṁṛail | अँड़ैल | about to lay (a bird) | adj |  | cf. āṇḍa-
p33:e19 | H | an·ā·vr̥ṣṭi | अनावृष्टि | lack of rain, drought | noun f loanword loan:Sanskrit | ← id:298 | S.
p887:e14 | H | lalkārnā | ललकारना | (1) to challenge; (2) to shout, to whoop, etc. | verb tr | + p887:e13 | cf. H. lalkār
# words that only sound like Turner's
p16:e32 | H | a·j | अज | not born: a title of the self-existent deity Brahmā | adj noun m loanword loan:Sanskrit |  | S.
p774:e29 | H | bhog | भोग | a snake's hood | noun m loanword loan:Sanskrit |  | Cited from Platts and Hindī śabd-sāgar; S.
p774:e28 | H | bhog | भोग | (1) enjoyment; pleasure in food; eating; (2) use; benefit … | noun m loanword loan:Sanskrit | ← id:9625 | S.
# references that lead to each other: the man-lion
p544:e25:s1 | OAw | nar-kesrī | नर-केसरी | man-lion: the man-lion or fourth avatār of Viṣṇu (= nr̥siṃh) | noun m | + p544:e25
p544:e25:s19 | H | nar-siṃh | नर-सिंह | the man-lion or fourth avatār of Viṣṇu (= nr̥siṃh) | noun m | + p544:e25
# proverbs
p89:e29:s1 | H | ām ke ām, guṭhlī ke dām | आम के आम, गुठली के दाम | to have the mango at the price of the stone: to kill two … | multiword-expression | + p89:e29
p178:e34:s2 | H | pān, kalī, dalī | पान, कली, दली | pān, lime, supārī (ingredients of made-up betel leaf) | multiword-expression | + p178:e34
# doubt, and labels that are words
p119:e4 | H | uṛīk | उड़ीक | a support, prop; perhaps wedge | noun f alternate | = p119:e17
p99:e28 | H | āhan | आहन | iron | noun m loanword loan:Persian |  | Urdu rather than Hindi; P. āhan
p114:e15 | H | uckan | उचकन | a support, prop | noun m dialectal |  | conn. H. ucaknā, uckānā
# a word of two Hindi words
p50:e2 | H | abhī | अभी | at this particular time; now, just now, immediately; yet, still | adv | + p46:e1 p1075:e14 | H. ab + hī
p51:e24 | H | am·ras | अमरस | mango juice | noun m | + p89:e29 p856:e1 | H. ām + H. ras
p483:e19:oaw | OAw | dalmal- | दलमल- | to crush, to trample; to destroy | verb tr | + p483:e17 p794:e27 | H. dalnā + H. malnā
# two phrases in one, and the word that a phrase needs
p1:e2:s1 | H | aṅk denā | अंक देना | to embrace | multiword-expression verb | + p1:e2 | with ko (को)
p1:e2:s1+1 | H | aṅk bharnā | अंक भरना | to embrace | multiword-expression verb alternate | = p1:e2:s1 | with ko (को)
p432:e15 | H | taīṁ | तईं | (1) to, up to; (2) concerning, in the matter of; for | postp dialectal |  | with ke; conn. ta-: ? tāvat-, Ap. tāvaṁhiṁ
p75:e1:s59 | H | āṁkh bacānā | आँख बचाना | to avoid the eye (of); to slip away; to avert the eyes … | multiword-expression verb | + p75:e1 | with se (से)
# adapted from Sanskrit, and connected with a word of Turner's
p3:e41 | H | añchar | अंछर | a mystical or magical word or formula; spell, charm | noun m dialectal loanword loan:Sanskrit | ← id:38 | ad. akṣara-
p15:e26 | H | acăraj | अचरज | (1) a wonder, a miracle; (2) surprise, astonishment; (3) … | noun m adj loanword loan:Sanskrit | ← id:1464 | ad. āścarya-
p12:e12 | H | akhroṭ | अखरोट | walnut (tree and nut) | noun m | < 48 | conn. akṣoṭa-
p8:e11 | H | ambāṛā | अंबाड़ा | the hog-plum, Spondias mangifera | noun m | < 1275 | conn. āmravāṭaka-
p2:e5 | Brj | aṁkor | अँकोर | (1) the embrace, the bosom; lap; the breast; (Bihar) an … | noun m |  | conn. aṅkolikā-; (2) ? × *aṅkapuṭikā-
# a word explained by one that the book lacks
p18:e32 | H | aṭkalnā | अटकलना |  | verb tr |  | the same as aṭkal karnā (अटकल करना)
p160:e3 | H | kaṭhauvā | कठौवा |  | noun m | < 3128 | the same as kaṭhautā (कठौता); ? kāṣṭhamaya-
# "id." and references within the same word class
p694:e8:s4 | H | bak-bak | बक-बक | chatter; nonsense | noun f | + p694:e8
p742:e14:s10 | H | burī gat | बुरी गत | a bad, or sad state | noun f multiword-expression | + p742:e14
p459:e9:s6 | H | tū-tū karnā | तू-तू करना | to squabble; to hurl abuse | multiword-expression verb | + p459:e9
p158:e8:s8 | H | kaṭkar calā jānā | कटकर चला जाना | to avoid, to shun (another) | multiword-expression verb | + p158:e8
# the verb that the meaning asks for, where DSAL has another one
p75:e1:s3 | H | āṁkh uṭhnā | आँख उठना | one's eye(s) to be raised; to have an inflammation of the … | multiword-expression verb | + p75:e1
p497:e1:s73 | H | dil lagānā | दिल लगाना | to be intent (on, meṁ); to fall in love (with, se) | multiword-expression verb | + p497:e1
p603:e27:s1 | H | pardā uṭhnā | परदा उठना | to be unveiled; to be revealed | multiword-expression verb | + p603:e27
p621:e16:s1 | H | pātoṁ ā lagnā | पातों आ लगना | the leaves to fall, autumn to come; to have one's power or … | multiword-expression verb | + p621:e16
# what ‹˚X› leans on
p505:e34:s3 | H | duṣkarmī | दुष्कर्मी | an evil-doer, etc. | noun m | + p505:e34:s2
p505:e34:s5 | H | duṣkr̥ti | दुष्कृति | wrong or wicked act; sin; crime | noun f | + p505:e34:s4
p554:e1:s54 | H | nām-nirdeśan | नाम-निर्देशन | nomination | noun m | + p554:e1:s53
p654:e3:s12 | H | prajā-sattāvādī | प्रजा-सत्तावादी |  | adj noun m | + p654:e3:s11
# the stop after a language that DSAL lost
p433:e26 | H | taḵẖt | तख़्त | (1) throne; (2) seat; (3) raised place; stage, platform; … | noun m loanword loan:Persian |  | P. taḵẖt
p195:e30 | H | kiṃśuk | किंशुक | the tree Butea frondosa, and its red flowers | noun f loanword loan:Sanskrit | ← id:3149 | S.
p125:e23 | H | unnāsī | उन्नासी | seventy-nine | adj | < 2415 | ūnāśīti-
"""


@pytest.mark.parametrize("title, lines", blocks(EXAMPLES), ids=lambda value: value if isinstance(value, str) else "")
def test_words_of_the_book(title, lines):
    for line in lines:
        place, language, form, native, meaning, tags, link, remarks = [part.strip() for part in (line + " |" * 8).split("|")[:8]]
        row = BY_KEY[f"mcgregor:{place}"]
        assert (row["Language_ID"], row["Form"], row["Native"], row["Tags"]) == (language, form, native, tags), line
        assert row["Gloss"].startswith(meaning[:-2] + " ") if meaning.endswith(" …") else row["Gloss"] == meaning, (line, row["Gloss"])
        assert relation(row["Parameter_ID"], row["Borrowed_From_Key"], short(row["Variant_Of_Key"]), list(map(short, parents(row)))) == link, line
        assert "; ".join(filter(None, (row["Notes"], bare(row["Etymology"])))) == remarks, line


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and the edges that start there; the word list 20230403-arora cites McGregor too and is left out."""
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the Git LFS files are not downloaded")
    with opened(REGISTRY) as handle:
        idents = {line["Source_Key"]: line["Form_ID"] for line in csv.DictReader(handle)
                  if line["Source_Key"].startswith("mcgregor:p") and line["Status"] == "active"}
    if not idents:
        pytest.skip("cldf/ was built before this source was added")
    wanted = set(idents.values())
    with opened(ROOT / "cldf/forms.csv") as handle:
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["ID"] in wanted}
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
        assert node["Gloss"] == public_gloss(line["Gloss"], line["Source"]), name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    _, idents, edges = compiled
    for name, line in BY_KEY.items():
        expected = {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else set()
        expected |= {("derived" if len(parents(line)) == 1 else "component", idents[part]) for part in parents(line)}
        expected |= {("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else set()
        expected |= {("borrowed", line["Borrowed_From_Key"].removeprefix("id:"))} if line["Borrowed_From_Key"] else set()
        # and the links of words that the importer leaves open, which the etymology file has
        expected |= {(kind, parent) for parent, kind in curated_links(idents[name]) if (idents[name], parent, kind) not in awaiting_rebuild()}
        assert edges.get(idents[name], set()) == as_built(idents[name], expected), name
