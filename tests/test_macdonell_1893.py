"""Macdonell, A Sanskrit-English Dictionary (London 1893): source package tests."""

import csv
import gzip
import html
import io
import itertools
import json
import os
import re
import unicodedata as ud
import zipfile
from collections import Counter
from pathlib import Path

import pytest
from segments.tokenizer import Tokenizer

import _package_modules
from compiled import own_set_links
import originals
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/macdonell_sanskrit_1893"
STEM = "20270102-macdonell-sanskrit"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
TEXTS = ROOT / f"data/other/entry_texts/{STEM}.csv"
SIDECAR = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
ZIP = Path(os.environ.get("MACDONELL_ZIP", ROOT.parent / "tmp/mdtxt.zip"))
_PACKAGE, (idioms, import_source, lexicon, rows, source, spelling) = _package_modules.load(
    PKG, "idioms", "import_source", "lexicon", "rows", "source", "spelling")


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
ROOTS = read(SIDECAR)
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
COUNTS = MANIFEST["counts"]
with opened(PKG / "audit.jsonl.gz") as lines:
    AUDIT = [json.loads(line) for line in lines]


def short(name):
    """``macdonell:diś-1`` → ``diś-1``."""
    return name.removeprefix("macdonell:")


def row(name):
    return BY_KEY[f"macdonell:{name}"]


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


def bare(text):
    """An etymology without its marks of paragraphs and italics."""
    return html.unescape(re.sub(r"</?[pi]>", "", text))


def plain(word):
    """A word without its accents."""
    return spelling.bare(word)


def divided(line):
    """The word as the book divides it, which opens the etymology."""
    found = re.search(r"<i>([^<]*)</i>", line["Etymology"])
    return html.unescape(found[1]) if found else ""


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
    """Only where the zip of the Cologne dictionaries is at hand; it is not redistributed."""
    if not originals.present(ZIP, "the import from the digital text of Cologne"):
        return
    made = import_source.Import(ZIP)
    assert import_source.as_csv(row.line() for row in made.rows) == FORMS.read_text(encoding="utf-8")
    assert json.loads(json.dumps(made.audit())) == AUDIT
    assert made.texts() == read(TEXTS, header=False)[1:]
    assert made.citations() == read(PKG / "citations.csv", header=False)[1:]
    assert made.sample() == read(PKG / "sample.csv", header=False)[1:]
    assert json.loads(json.dumps(made.summary())) == COUNTS


def test_the_manifest_names_the_files_as_they_are():
    """The sidecar is left out: the rebuild writes its rows anew, and others may add to it."""
    hand, made = MANIFEST["made by hand"], MANIFEST["made by the importer"]
    assert len(hand) == 11 and len(made) == 6
    nowhere(name for name, digest in (hand | made).items() if "/etymologies/" not in name and import_source.sha256(ROOT / name) != digest)


def test_counts():
    assert len(ROWS) == len(BY_KEY) == COUNTS["rows"] == 60824 and {len(line) for line in RAW} == {16}
    assert Counter("same word as Turner's" if line["Parameter_ID"] else "variant" if line["Variant_Of_Key"] else ("derived", "component")[len(parents(line)) > 1] if parents(line) else
                   "no link" for line in ROWS) == COUNTS["rows_by_link"]
    assert COUNTS["articles"] == len(AUDIT) == import_source.ARTICLES
    nowhere(name for name, line in BY_KEY.items() if not line["Gloss"] and not line["Notes"])               # ‹abstract noun of atithi›, ‹see śabara›


def test_every_article_and_every_word_is_accounted_for():
    """A word that is no row is in the audit, with the reason."""
    assert len({record["article"] for record in AUDIT}) == len(AUDIT)
    named = [name for record in AUDIT for name in record.get("rows", [])]
    assert sorted(named) == sorted(BY_KEY)
    why = Counter(word["why"].split(":")[0] for record in AUDIT for word in record.get("without a row", []))
    assert why == COUNTS["left_out"] and set(why) == {"no meaning in the book", "only an inflected form of a verb",
                                                     "a root without a meaning, and without anything derived from it", "given in another place, or no word of its own"}
    nowhere(record["article"] for record in AUDIT if not record.get("rows") and not record.get("without a row"))


def test_rows_cite_the_page_and_the_headword():
    for record in AUDIT:
        for name in record.get("rows", []):
            line = BY_KEY[name]
            cited = re.fullmatch(r"macdonell1893\[p\. (\d+), s\.v\. ((?:\d\. )?[^\[\];]+)\]", line["Source"])
            assert cited and record["page"] <= int(cited[1]) <= record["page"] + 6 and cited[2] == record["word"], (name, line["Source"], record["page"], record["word"])
            assert line["Language_ID"] == "Sk" and not line["Cognateset"] and not line["Phonemic"] and not line["Borrowed_From_Key"], name


def test_keys_count_the_words_of_one_spelling():
    """``macdonell:diś-2`` is the second word diś without regard to accents; ‹a-› and ‹-añc› are counted among ‹a› and ‹añc›."""
    numbers = {}
    for name, line in BY_KEY.items():
        word, number = re.fullmatch(r"macdonell:([^\s:|;-]+)-(\d+)", name).groups()
        assert word == plain(line["Form"]).strip("-"), name
        numbers.setdefault(word, []).append(int(number))
    nowhere((word, found) for word, found in numbers.items() if sorted(found) != list(range(1, len(found) + 1)))


def test_the_bibliography_has_the_source():
    text = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    record = re.search(r"@\w+\{macdonell1893,\n(.*?)\n\}", text, re.S)[1]
    assert "CC BY-NC-SA 3.0" in record and "Cologne" in record and f"{COUNTS['rows']:,} words" in record and f"{len(read(PKG / 'corrections.csv')):,} corrections" in record
    keys = {key for line in ROWS + [{"Link_Source": root["Source"]} for root in ROOTS] for key in re.sub(r"\[[^\]]*\]", "", line["Link_Source"]).split(";")} - {""}
    assert keys == {"CDIAL", "claude-opus-5-6", "dbia", "dedr", "macdonell1893", "monier-williams1899", "patyal2", "patyal5", "strand"}
    nowhere(key for key in keys if not re.search(rf"@\w+\{{{re.escape(key)},", text, re.I))


# ------------------------------------------------------------------ columns


MARKS = r"[{}⟨⟩〈〉¶|<>�~#_∅¤&‿ʼ˚°^\u200b]|\s{2}|^\s|\s$|\s[,;:)\].?!]|[(\[]\s|\(\)|\[\]|[,;:]\s*[,;:]|[;,:(]$|:\)|\)\("
LETTERS = "a-zA-ZāīūṛṝḷḻṃḥṅñṭḍṇśṣĀĪŪṚṜḶṂṄÑṬḌṆŚṢ"


def test_signs_of_the_printed_page_are_gone():
    for column in ("Gloss", "Notes", "Etymology"):
        found = [(name, re.search(MARKS, text)[0], text) for name, line in BY_KEY.items() if re.search(MARKS, text := bare(line[column]) if column == "Etymology" else line[column])]
        nowhere(found)
        nowhere((name, line[column]) for name, line in BY_KEY.items() if line[column].count("(") != line[column].count(")") or line[column].count("[") != line[column].count("]"))
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items() if re.search("[‹›‘’ʻ“”\u0900-\u097f]", line["Gloss"]))
    nowhere((name, line["Etymology"]) for name, line in BY_KEY.items() if line["Etymology"] and not re.fullmatch(r"<p><i>[^<>]+</i>(?: \[[^<>]+\])?</p>", line["Etymology"]))


def test_words_do_not_run_together():
    """A letter stands beside a bracket only where a part of the word is optional: ‹shoulder(s)›, ‹sa-s(a)c›."""
    joined = rf"\)[{LETTERS}]|[{LETTERS}]\((?!(?:s|es|r|n|f)\))|[,;:][{LETTERS}(]|[a-z][A-Z]"
    nowhere((name, re.search(joined, line["Gloss"])[0], line["Gloss"]) for name, line in BY_KEY.items() if re.search(joined, line["Gloss"]))
    assert [short(name) for name, line in BY_KEY.items() if re.search(joined, line["Notes"])] == ["saśc-1"]


def test_abbreviations_are_written_out():
    printed = (r"(?<![\w.])(?:m|f|n|a|ad|adv|abl|ac|ab|lc|in|d|g|id|ep|pl|sg|du|pat|met|nm|cpv|spv|incorr|gnly|ord|esp|fig|metr|int|imps|abst|V|C|E|S|N|T|P|B|Ā|RV|AV|VS|TS|ŚB|Br|Up|W|w|v|sc|abs"
               r"|sp|sts|opp|gr|fr|act|tr|mg|cp|ij|impv|pp|fp|pt|ps|pr|pf|gd|cs|des|den|intv|inf|aor|prn|prp|nr|num|neg|pcl|cj|enc|dbl|lit|comm|lex|q\. v|s\. v|sx|cpd|cpds|vbl|sthg|athg)\.(?!\w)")
    for column in ("Gloss", "Notes", "Etymology"):
        found = {short(name) for name, line in BY_KEY.items() if re.search(printed, bare(line[column]))}
        assert found == {"Gloss": {"asau-1"}, "Notes": {"saptabhūmika-1"}, "Etymology": set()}[column], (column, sorted(found)[:12])       # ‹so and so, M. or N.›
        nowhere((name, line[column]) for name, line in BY_KEY.items() if "which see" in line[column])


def test_labels_side_by_side_stand_in_one_bracket():
    label = r"\((?:masculine|feminine|neuter|adjective|plural|dual|singular|adverb|participle|past participle|at the (?:end|beginning) of a compound)\)"
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items() if re.search(f"{label},? {label}", line["Gloss"]))


def test_no_meaning_is_a_remark_on_the_spelling():
    """‹often spelt śyāla› belongs in the notes. Five words do mean something of that kind: ā with its index, the ending -tum, ‹incorrectly written document›."""
    remark = r"\bspelt\b|\bspelling\b|\bincorrect|\bmisprint|^= |^(?:later|another|older|less correct|wrong) form\b"
    assert {short(name) for name, line in BY_KEY.items() if re.search(remark, line["Gloss"])} == {"āṅ-1", "tumun-1", "durlekhya-1", "apabhāṣ-1", "mithyā-1"}
    fragment = r"(?:-?\w{1,3}|-\w+|with|without|from|for|also|only|and|or)"
    nowhere((name, note) for name, line in BY_KEY.items() for note in line["Notes"].split("; ") if note and re.fullmatch(fragment, note))
    nowhere((name, line["Notes"]) for name, line in BY_KEY.items() if re.search(r"(?<![\w-])-?\w{1,3}-(?:kā|tā|tva|ya|vat|mat|ī|ā)(?![\w-])", line["Notes"]))


def test_a_hyphen_before_a_space_marks_a_member_left_out():
    """‹broad- or flat-headed›, ‹śabda- or śabdasya›; elsewhere it would be a word cut in two."""
    found = {short(name) for name, line in BY_KEY.items() if re.search(r"\w- (?!or |and |etc\.|i\.e\. |\()", re.sub(r"great- \(in", "great (in", line["Gloss"]))}
    assert found == {"sa-2", "sparśopala-1"}                            # ‹opposite of a- privative›, ‹(touch- =) philosopher's stone›


def test_verbs_have_infinitives():
    """An inflected English form would show a participle taken for its verb; ‹to wing› and ‹to unstring› are infinitives."""
    found = [(short(name), m[0]) for name, line in BY_KEY.items() for m in re.finditer(r"(?:^|; )to (?!(?:bring|sing|ring|cling|fling|swing|string|unstring|wring|spring|sting|sling|wing)\b)\w+ing\b", line["Gloss"])]
    nowhere(found)
    verbs = {short(name): line["Gloss"] for name, line in BY_KEY.items() if "verb" in line["Tags"].split() and line["Gloss"]}
    assert len(verbs) > 6000 and {name for name, meaning in verbs.items() if not re.search(r"(?:^|[;:)] ?)(?:not |generally )?to ", meaning)} == {"bahulīkṛ-1"}       # ‹(past participle) made close or dense›


def test_forms_are_single_words():
    """The accents stay as the book prints them; only members that never stand alone keep a hyphen."""
    letters = set("abcdeghijklmnoprstuvyśñḍṭṇṣṛṝḷḻṅṃḥāīū")
    nowhere((name, line["Form"]) for name, line in BY_KEY.items() if set(plain(line["Form"]).strip("-")) - letters)
    nowhere((name, line["Form"]) for name, line in BY_KEY.items() if set(ud.normalize("NFD", line["Form"])) - set(ud.normalize("NFD", "".join(letters))) - set("-\u0300\u0301\u0302"))
    assert [line["Form"] for line in ROWS if "-" in line["Form"]] == ["a-", "an-", "-añc", "ko-", "duṣ-", "dus-", "dvi-"]
    assert [short(name) for name, line in BY_KEY.items() if line["Form"].endswith("ṃ")] == ["pratitarāṃ-1"]                    # the book prints no other end in ṃ: the rest were endings of a phrase


def whole(parts):
    """The members of a word put together, vowels contracted: aṃśuka-anta → aṃśukānta."""
    word = ""
    for part in parts.replace("'", "").split("-"):
        met = word and part and spelling.vowel(spelling.sounds(word)[-1]) and spelling.vowel(spelling.sounds(part)[0])
        word = spelling.together(word, part) if met else word + part
    return plain(ud.normalize("NFC", ud.normalize("NFD", word).replace("\u0306", ""))).replace("'", "")


def test_the_divided_word_gives_the_form():
    """The etymology opens with the word as the book divides it. The rest are vowels that stay apart, and final dentals before ś, c and ch."""
    apart = {short(name) for name, line in BY_KEY.items() if divided(line) and whole(divided(line)) != plain(line["Form"]).strip("-")}
    dental = {name for name in apart if re.search("cch|cc", name)}
    assert apart - dental == {"goagra-1", "dūraādhī-1", "dūreanta-1", "devaṛṣi-1", "purauṣṇih-1", "prauga-1", "bhāṛjīka-1", "yathaṛṣi-1", "saṛṣika-1", "sarpaṛṣi-1", "supaptani-1"}
    assert len(dental) == 26


def test_nagari_agrees_with_the_transliteration():
    """The headwords have both. The rest: the avagraha of ‹अधोऽक्ष›, members with a hyphen, and ten slips or second spellings of the book."""
    both = {short(name): (line["Native"], spelling.nagari(line["Form"].strip("-"))) for name, line in BY_KEY.items() if line["Native"]}
    apart = {name for name, (printed, made) in both.items() if printed.replace("ऽ", "") != made}
    assert len(both) == 20789
    assert apart == {"adhipūruṣa-1", "ayuksaṅkhya-1", "huhū-1", "ilaya-1", "ūm-1", "kaiṅkirāta-1", "tatsaṅkhyāka-1", "dhanasañcaya-1", "viṣūvat-1", "sajjate-1", "sadaśanajyotsna-1"}, sorted(apart)


ITALIC = str.maketrans("sśnṇgjkctṭdḍ", "śsṇnjgckṭtḍd")


def test_names_in_the_meanings_are_spelled_like_the_headwords():
    """The book tells ś, ṇ, ṭ, ḍ, j and c from s, n, t, d, g and k by italics alone, which a typing easily loses: ‹Asoka›, ‹Parganya›.
    A word of a meaning that is no headword, but would be one with another of these letters, is such a slip."""
    forms, found = {plain(line["Form"]).strip("-") for line in ROWS}, {}
    for line in ROWS:
        for m in re.finditer(rf"(?<![\w'-])[{LETTERS}]{{4,}}(?![\w-])", plain(line["Gloss"])):
            word = m[0].lower()
            if word not in forms and (m[0][0].isupper() or re.search("[āīūṛṝḷḻṃḥṅñṭḍṇśṣ]", word)):
                places = [i for i, letter in enumerate(word) if letter in "sśnṇgjkctṭdḍ"]
                for chosen in itertools.chain(itertools.combinations(places, 1), itertools.combinations(places, 2)):
                    other = "".join(letter.translate(ITALIC) if i in chosen else letter for i, letter in enumerate(word))
                    if other in forms:
                        found[word] = other
    assert found == {"cadamba": "kadamba", "gaṇas": "janas", "maṇḍu": "mandu"}                           # ‹Nauclea Cadamba›, ‹list of gaṇas›, ‹patronymic (from maṇḍu)›


def test_slips_in_names_stay_repaired():
    """Names whose long vowels, diacritics or capitals one of the two typings had wrong, and Sanskrit words that had lost their only diacritic."""
    slips = ("Adityas|Amarāvati|Arundhati|Asoka|Asvin|Brāhmana|Carvāka|Dasaratha|Devi|Dirghatamas|Drona|Gandakī|Gāndhāri|Gṝhyasūtra|Jaṇesa|Kirātārgunīya|Kumudvati|Kunti|Laksmaṇa|Lankā"
             "|Mathura|Mṛgaṅkadatta|Padapātha|Parganya|Pārvati|Rohīta|Rāksasa|Rāgiṇis|Sakunī|Saman|Sarasvati|Saṅkarākārya|Sitā|Siva|Sobharī|Sramana|Srirāga|Sāvitri|Sāṃtanu|Sūrya|Sūdrā|Usira"
             "|Yāṣka|Ātri|Śisupāla|Śaṅkarākārya|generalṣip|sloka|slokas|sastra|sastras|suci|vesanta|suddhodana|sruti|Dhurjati|Skandas"
             "|bhojas|indra|kathāsaritsāgara|kṛṣṇa|kṣemendra|mālava|narmadā|nirṛti|pārvatī|pāṇḍavas|rākṣasa|rāvaṇa|varuṇa|vasus|vedas|vindhya|viṣṇu|yamunā").split("|")
    words = {m[0] for line in ROWS for column in ("Gloss", "Notes") for m in re.finditer(rf"(?<![\w'‘-])[{LETTERS}]+(?![\w-])", plain(line[column]))}
    assert not words & set(slips), sorted(words & set(slips))


PREPOSITIONS = "by|on|with|of|from|to|in|for|at|upon|into|against|towards|over|under|among|between|through|about|after|before"


def test_no_small_word_is_left_alone():
    """The book gives the case that a word governs by its letters, ‹turn from (ab.) to (ac.)›; cut out without a sign they left ‹to turn from to›."""
    pairs = {m[0] for line in ROWS for m in re.finditer(rf"(?<![\w-])(?:{PREPOSITIONS}) (?:{PREPOSITIONS})(?![\w-])", line["Gloss"])}
    assert pairs == set(("about among, about at, about by, about for, about in, about on, about to, against in, at by, at with, for in, from among, from before, from of, from over, in by, in to, in with, "
                         "of about, of at, of by, of from, of in, of to, of with, on at, on before, on by, on for, on from, on in, on of, on to, on with, over by, over for, over from, over in, over to, "
                         "over with, through between, through from, through in, through with, to about, to before, to by, to for, to in, upon by, upon of, upon to, with by, with in").split(", "))
    alone = rf"(?:^|; )(?:\([^)]*\) )?(?:{PREPOSITIONS}|regarding|concerning|without)(?:$|; )"
    senses = {short(name) for name, line in BY_KEY.items() if re.search(alone, line["Gloss"]) and not {"adv", "prep", "ger", "indecl"} & set(line["Tags"].split())}
    assert senses == {"anumārga-1", "apekṣin-1", "nirīkṣaṇa-1", "yathāyukta-1", "saṃnidhāna-1"}          # ‹in. after›, ‹regarding; waiting for›, ‹ab. from›
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items() if re.search(r"opposite of to\b|[\w)] -(?!\w)|\(with in apposition|in apposition accusative|\(: ", line["Gloss"]))


def test_infinitives_begin_with_a_verb():
    """‹to strong›, ‹to it is said›: remarks that had been read as senses of a verb."""
    wrong = r"(?:^|; |\) )to (?:strong|weak|it|she|he|the|an?|his|her|this|that|which|who|of|with|and|not|its|their|any|one|some|used|irregular|only|also|often|rarely|sometimes|generally)\b"
    nowhere((name, line["Gloss"]) for name, line in BY_KEY.items() if {"verb", "caus", "desid", "intens"} & set(line["Tags"].split()) and re.search(wrong, line["Gloss"]))


# ------------------------------------------------------------------ the order of the alphabet


ALPHABET = "a ā i ī u ū ṛ ṝ ḷ e ai o au ṃ ḥ k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h".split()
RANK = {letter: place for place, letter in enumerate(ALPHABET)}
LETTER = re.compile("|".join(sorted(ALPHABET, key=len, reverse=True)))
OF_A_VERB = {"verb", "pp", "participle", "ger", "inf", "caus"}


def place(word):
    """Where a word stands in the alphabet; the anusvāra before a stop counts as the nasal of its class."""
    word = plain(word).strip("-").replace("ḻ", "l")
    for nasal, before in (("ṅ", "[kg]"), ("ñ", "[cj]"), ("ṇ", "[ṭḍ]"), ("n", "[td]"), ("m", "[pb]")):
        word = re.sub(f"ṃ(?={before})", nasal, word)
    return [RANK[letter] for letter in LETTER.findall(word)]


def outside(run):
    """What the longest run in order leaves out."""
    best, before = [1] * len(run), [-1] * len(run)
    for i, word in enumerate(run):
        for j in range(i):
            if run[j] <= word and best[j] + 1 > best[i]:
                best[i], before[i] = best[j] + 1, j
    at, inside = max(range(len(run)), key=best.__getitem__) if run else -1, set()
    while at >= 0:
        inside.add(at)
        at = before[at]
    return [i for i in range(len(run)) if i not in inside]


def test_words_stand_in_the_order_of_the_alphabet():
    """A member joined to the wrong word falls out of the order: ‹vivadana› for vivarṇavadana, ‹somabhaṭṭa› for somadevabhaṭṭa. The
    213 words that are left were read: the book puts them so, as it puts asmadryac before asmadryak."""
    words, apart = 0, []
    for record in AUDIT:
        run = []
        for name in record.get("rows", []) if "√" not in record["word"] else []:
            line = BY_KEY[name]
            formed = run and re.search("(?:tā|tva|tvam|ikā|inī|ī|ā|vat|mat|tas|m)$", plain(line["Form"])) and place(line["Form"])[:4] == run[-1][0][:4]
            if not OF_A_VERB & set(line["Tags"].split()) and not formed:
                run.append((place(line["Form"]), short(name)))
        words += len(run)
        apart += [run[i][1] for i in outside([at for at, _ in run])]
    assert words > 41000 and len(apart) == 213, (words, len(apart), apart[:12])


def test_articles_stand_in_the_order_of_the_alphabet():
    """A wrong letter moves a headword. The 133 that are left stand so in both typings of the book."""
    heads = [place(re.sub(r"^\d\. |√ ?(?:\d\. ?)?", "", record["word"])) for record in AUDIT]
    wrong = [AUDIT[i]["word"] for i in range(1, len(heads) - 1) if heads[i] < heads[i - 1] <= heads[i + 1] or heads[i] > heads[i + 1] >= heads[i - 1]]
    assert len(heads) > 20000 and len(wrong) == 133, (len(wrong), wrong[:40])


# ------------------------------------------------------------------ links


def test_a_row_has_one_kind_of_link():
    """The build takes a second one for a rival origin. Every link says who stands behind it."""
    merged = {line["Addendum_ID"] for line in read(ROOT / "cldf/merges.csv")}
    numbers = {line["Parameter_ID"] for line in ROWS} - {""}
    entries = {line[0] for path in (ROOT / "data/cdial/params.csv", *(ROOT / "data/other/params").glob("*.csv")) for line in read(path, header=False)}
    nowhere(number for number in numbers if number not in entries and re.sub(r"(?<=\d|[a-z])-\d+$", "", number) not in entries)
    assert not numbers & merged
    for name, line in BY_KEY.items():
        kinds = [bool(line[column]) for column in ("Parameter_ID", "Variant_Of_Key", "Derivation_Parent_Keys")]
        assert sum(kinds) < 2 and sum(kinds) == bool(line["Link_Source"]), name
        for parent in (line["Variant_Of_Key"], *parents(line)):
            assert not parent or parent in BY_KEY and parent != name or parent.startswith("id:") and re.sub(r"-\d+$", "", parent[3:]) in entries, (name, parent)


def test_no_word_comes_from_itself():
    done = set()
    for name in BY_KEY:
        path, waiting = set(), [name]
        while waiting:
            at = waiting.pop()
            if at in done or at in path or at.startswith("id:"):
                assert at in done or at != name, (name, path)
                continue
            path.add(at)
            waiting += parents(BY_KEY[at]) + [BY_KEY[at]["Variant_Of_Key"]] * bool(BY_KEY[at]["Variant_Of_Key"])
        done |= path


def test_credit_goes_to_the_source_that_says_so():
    """What the book says itself has the book alone; what Claude worked out names the model last. Turner's words name his entry."""
    for name, line in BY_KEY.items():
        cited = line["Link_Source"].split(";") if line["Link_Source"] else []
        assert len(cited) < 3 and (not cited or cited in (["macdonell1893"], ["claude-opus-5-6"]) or cited[-1] == "claude-opus-5-6"), (name, cited)
        if line["Parameter_ID"][:1].isdigit():
            assert cited[0] in (f"CDIAL[{line['Parameter_ID']}]", f"CDIAL[{re.sub('-[0-9]+$', '', line['Parameter_ID'])}]") or not cited[0].startswith("CDIAL["), (name, line["Parameter_ID"], cited)


def leads_to(name):
    """The words that a word is made of, by their forms without accents."""
    return [plain(BY_KEY[parent]["Form"]).strip("-") for parent in parents(BY_KEY[name]) if parent in BY_KEY]


def test_abstract_nouns_lead_to_their_word():
    """‹abstract noun of X›: X is the word without -tā or -tva; -itā and -itva of a word in -in lead to that word, arthitā to arthin."""
    for name, line in BY_KEY.items():
        said = re.match(r"abstract noun of (?:\d\. )?([^\s;,]+)", line["Notes"])
        if said:
            base, word = plain(said[1]).replace("-", ""), plain(line["Form"])
            assert word.startswith(base[:-2]) and re.search("(?:tā|tva)$", word), (name, line["Notes"])
    hanging = {short(name): leads_to(name) for name, line in BY_KEY.items() if len(leads_to(name)) == 1 and re.search("[^aāoe]i(?:tā|tva)$", plain(line["Form"]))}
    ends = {ending: {name for name, (base,) in hanging.items() if base.endswith(ending)} for ending in ("in", "i", "ita")}
    assert {ending: len(names) for ending, names in ends.items()} == {"in": 177, "i": 78, "ita": 15} and hanging["arthitā-1"] == ["arthin"]
    assert {name: base for name, (base,) in hanging.items() if name not in set.union(*ends.values())} == {
        "anarthitva-1": "arthitva", "amānitva-1": "mānitva", "avalokitā-1": "avalok", "dharṣitā-1": "dharṣaya", "prativanitā-1": "vanitā",
        "vanitā-1": "van", "vāśitā-1": "vaś", "sthūlalakṣitā-1": "sthūlalakṣa"}


def test_numerals_are_the_first_member_of_their_compounds():
    """Stems in -an beside stems in -a: aṣṭa-pada is 'eight', not aṣṭa 'reached'; nava- is 'nine' or 'new' by the meaning."""
    first = {number: Counter(plain(BY_KEY[parents(line)[0]]["Form"]) for line in ROWS if len(parents(line)) > 1 and plain(divided(line)).startswith(number + "-")) for number in ("aṣṭa", "pañca", "sapta", "daśa", "nava")}
    assert first["pañca"] == {"pañcan": 61} and first["aṣṭa"]["aṣṭan"] == 14 and not first["aṣṭa"]["aṣṭa"] and not first["sapta"]["sapta"] and not first["daśa"]["daśa"]
    nine = {short(name) for name, line in BY_KEY.items() if parents(line) and plain(divided(line)).startswith("nava-") and "macdonell:navan-1" in parents(line)}
    assert len(nine) >= 8 and all(re.search("nine|ninety|19|three", BY_KEY[f"macdonell:{name}"]["Gloss"]) for name in nine), nine


def test_verbs_in_i_kr_lead_to_the_masculine_stem():
    """‹śithilī-kṛ› is made of śithila; only twelve words have a feminine before the verb, such as devī-kṛti."""
    found = [short(name) for name, line in BY_KEY.items() if re.search("ī-?(?:kṛ|bhū|karaṇa|kṛta|kāra|bhūta|bhāva|kṛti)$", plain(line["Form"])) and any(word.endswith("ī") for word in leads_to(name))]
    assert set(found) == {"bandīkṛta-1", "dāsībhāva-1", "devīkṛti-1", "mahiṣībhāva-1", "maitrībhāva-1", "rājīkṛta-1", "saptapadīkaraṇa-1", "strīkṛta-1", "svarnagarīkṛta-1",
                             "vāhyālībhū-1", "viśrīkṛ-1", "śreṇībhūta-1"}


def test_roots_of_turner_stand_in_the_sidecar():
    """His roots have an f_ ID only, so the links to them are not in the file of the words."""
    assert len(ROOTS) == COUNTS["roots_linked_in_the_sidecar"] == len(read(PKG / "roots.csv")) == 181 or len(ROOTS) >= 181
    mine = [line for line in ROOTS if line["Notes"].startswith("Turner's root √")]
    assert len(mine) == 181 == len({line["Form_ID"] for line in mine})
    assert {(line["Kind"], line["Rank"], line["Status"]) for line in mine} == {("variant", "1", "accepted")}
    assert all(re.fullmatch(r"CDIAL\[\w+\];claude-opus-5-6", line["Source"]) and re.fullmatch("f_[a-z2-7]{13}", line["Form_ID"]) and re.fullmatch("f_[a-z2-7]{13}", line["Etymon_ID"]) for line in mine)
    nowhere(line for line in read(PKG / "roots.csv") if BY_KEY[line["Entry_Key"] if line["Entry_Key"].startswith("macdonell:") else f"macdonell:{line['Entry_Key']}"]["Link_Source"])


# ------------------------------------------------------------------ texts, tags, idioms


def test_tags_are_registered():
    registered = {line["Tag"] for line in read(ROOT / "cldf/tags.csv")} | {line["Tag"] for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    assert not set(used) - registered - GENDER_TAGS - GRAMMATICAL_TAGS
    nowhere((name, line["Tags"]) for name, line in BY_KEY.items() if len(line["Tags"].split()) != len(set(line["Tags"].split())))
    assert sum(not line["Tags"] for line in ROWS) == COUNTS["rows_without_a_word_class"] or COUNTS["rows_without_a_word_class"] < 600


def test_dates_come_from_the_texts_that_the_book_names():
    cited = read(PKG / "citations.csv")
    known = {(line["Work"], line["Siglum"]) if "Work" in line else tuple(line.values())[:2] for line in read(ROOT / "data/texts/sigla.csv")}
    assert Counter(line["Siglum"] for line in cited) == COUNTS["words_cited_from_a_text"] and set(Counter(line["Siglum"] for line in cited)) == {"RV", "AV", "VS", "TS", "ŚB"}
    assert {("macdonell1893", line["Siglum"]) for line in cited} <= known
    tag = {"RV": "RV", "AV": "AV", "VS": "VS", "TS": "TS", "ŚB": "ŚBr"}
    nowhere(line for line in cited if tag[line["Siglum"]] not in BY_KEY[line["Entry_Key"]]["Tags"].split())


def test_idioms_hold_their_headword():
    """An idiom is an example of use of the word in whose article it stands."""
    seen = {(line["Entry_Key"], line["Source"]) for line in USAGE}
    assert len(seen) == len(USAGE) and {line["Entry_Key"] for line in USAGE} <= set(BY_KEY)
    assert {(line["Form_ID"], line["Kind"], line["Format"]) for line in USAGE} == {("", "usage", "markdown")}
    lines = [(text["Entry_Key"], line) for text in USAGE for line in text["Content"].split("\n")]
    assert len(lines) == COUNTS["idioms"] == 459
    nowhere(line for line in lines if not re.fullmatch(r"- \*[^*]+\* ‘[^‘’]+’(?: \([^()]+\))?", line[1]))


# ------------------------------------------------------------------ the tables made by hand


def test_repairs_say_why():
    corrections = read(PKG / "corrections.csv")
    assert list(corrections[0]) == ["Article", "Find", "Replace", "Why"]
    assert all(line["Why"] and line["Find"] and line["Find"] != line["Replace"] for line in corrections)
    assert len({(line["Article"], line["Find"]) for line in corrections}) == len(corrections)
    known = {record["article"] for record in AUDIT}
    struck = {line["Article"] for line in corrections if line["Find"] == "*"}                              # printed twice, struck out by the addenda, or itself a correction of another article
    assert len(struck) == 22 and not struck & known and {line["Article"] for line in corrections} - struck <= known
    added = {line["Number"] for line in read(PKG / "additions.csv")}
    assert len(added) == 25 and added <= known and all("." in number for number in added)                  # ‹2521.5› stands between 2521 and 2522
    for name in ("meanings", "gaps", "returns", "forms", "remarks"):
        lines = read(PKG / f"{name}.csv")
        nowhere((name, line) for line in lines if line["Article"] not in known)
        columns = [column for column in ("Article", "Form", "Find", "Said", "Idiom", "Preverbs", "Stem", "Kind") if column in lines[0]]
        assert len({tuple(line[column] for column in columns) for line in lines}) == len(lines), name


def test_the_links_by_hand_are_those_of_the_rows():
    table = {line["Entry_Key"]: line for line in read(PKG / "links.csv")}
    assert set(table) == {short(name) for name, line in BY_KEY.items() if line["Link_Source"]}
    for name, line in table.items():
        found, words = BY_KEY[f"macdonell:{name}"], line["Words"].split("|") if "|" in line["Words"] else line["Words"].split()
        given = [found["Parameter_ID"]] if line["Kind"] == "same" else [found["Variant_Of_Key"]] if line["Kind"] == "variant" else parents(found)
        assert [short(word).removeprefix("id:") for word in given] == [word.removeprefix("id:") for word in words] and found["Link_Source"] == line["Source"], line


def test_the_sample_was_read_against_the_text():
    sample, review = read(PKG / "sample.csv"), read(PKG / "sample-review.csv")
    assert len(sample) == 60 == len(review) and [line["Entry_Key"] for line in sample] == [line["Entry_Key"] for line in review]
    assert {line["Material_Error"] for line in review} == {"no"}
    for line in sample:
        found = BY_KEY[line["Entry_Key"]]
        assert all(found[column] == line[column] for column in ("Source", "Form", "Native", "Gloss", "Tags", "Notes", "Link_Source")), line


# ------------------------------------------------------------------ rules, on made-up articles


SLP1 = {roman: letter for letter, roman in spelling.SLP1.items()}
SOUND = re.compile("|".join(sorted(map(re.escape, SLP1), key=len, reverse=True)))
LEX, AB = r"(?:m|f|n|a|ad|P|Ā)\.", (r"(?:RV|pp|fp|pt|pr|ps|gd|cs|des|den|aor|ac|ab|lc|in|d|g|pl|sg|impl|inf|id|opp|app|V|C|E|N|w)\.|—˚|˚—")


def slp1(word):
    return SOUND.sub(lambda found: SLP1[found[0]], plain(spelling.solid(word.lower())))


def marked_up(number, article):
    """An article in the mark-up of the Cologne text: ‹word, m. meaning: *-ka*, _italics_, Ⅵ., †only in the lexicographers›."""
    homonym, word, rest = re.match(r"(?:(\d)\. )?([^ ,]+)(.*)", article).groups()
    text = ""
    for part in re.split(r"(<[a-z]+[^>]*>[^<]*</[a-z]+>|\{#[^#]*#\}|\*[^*]+\*|_[^_]+_|[Ⅰ-Ⅻ]\.)", rest):
        if part[:1] in "<{" and part:
            text += part
        elif part[:1] in "*_" and part:
            text += "{" + "@%"[part[0] == "_"] + part[1:-1] + "@%"[part[0] == "_"] + "}"
        elif re.fullmatch(r"[Ⅰ-Ⅻ]\.", part):
            text += f"<cl>{part}</cl>"
        else:
            text += re.sub(rf"(?<![\w.˚—])(?:({LEX})|({AB}))(?![\w˚])", lambda m: f"<lex>{m[1]}</lex>" if m[1] else f"<ab>{m[2]}</ab>", part)
    name, number_of = slp1(word), f"<hom>{homonym}.</hom> " if homonym else ""
    return f"<L>{number}<pc>001-1<k1>{name}<k2>{name}{f'<h>{homonym}' if homonym else ''}\n{{#{name}#}}¦ {number_of}{word}{text.replace('†', '*')}\n<LEND>\n"


@pytest.fixture(scope="module")
def without_tables(tmp_path_factory):
    """The package without its tables made by hand, which name the words of the book."""
    empty, patched = tmp_path_factory.mktemp("tables"), pytest.MonkeyPatch()
    for name in ("meanings", "returns", "gaps", "idioms"):
        with opened(PKG / f"{name}.csv") as handle:
            (empty / f"{name}.csv").write_text(handle.readline(), encoding="utf-8")
    patched.setattr(lexicon, "HERE", empty)
    patched.setattr(idioms, "HERE", empty)
    patched.setattr(source, "additions", lambda *path: [])
    yield
    patched.undo()


MADE_UP = """
# a colon adds a part to the word before it, a semicolon puts it in place of the last member, a comma does what the sign before it did
loṣṭá, m. lump of earth: *-ka*, m. id.; *-maya*, a. made of clay.
sat-kārya, n. effect existing in its cause: *-vāda*, m. doctrine of it, *-vādin*, a. _and_ m. adherent of it.
lola-karṇa, a. listening to all; *-cakṣus*, a. having a restless eye.
> loṣṭa-1 | loṣṭá | lump of earth | m
> loṣṭaka-1 | loṣṭaka | lump of earth | m | loṣṭa-ka
> loṣṭamaya-1 | loṣṭamaya | made of clay | adj | loṣṭa-maya
> satkārya-1 | satkārya | effect existing in its cause | n | sat-kārya
> satkāryavāda-1 | satkāryavāda | doctrine of it | m | sat-kārya-vāda
> satkāryavādin-1 | satkāryavādin | adherent of it | adj m | sat-kārya-vādin
> lolakarṇa-1 | lolakarṇa | listening to all | adj | lola-karṇa
> lolacakṣus-1 | lolacakṣus | having a restless eye | adj | lola-cakṣus

# letters without a hyphen replace as many at the end
paurāṇa, a. (*ī*) old: *i-ka*, a. id.; m. man versed in legends.
devá, a. heavenly; m. god: *ī́*, f. goddess; *-tā*, f. divinity.
> paurāṇa-1 | paurāṇa | old | adj |  | feminine in -ī
> paurāṇika-1 | paurāṇika | (adjective) old; (masculine) man versed in legends | adj m | paurāṇi-ka
> deva-1 | devá | (adjective) heavenly; (masculine) god | adj m
> devī-1 | devī́ | goddess | f
> devatā-1 | devatā | divinity | f | deva-tā

# letters in brackets come before the part that follows, and replace the end too
ubhaya-tas, ad. on both sides: (*-ḥ*) *-sasya,* a. producing grain on both sides.
go-mat, a. rich in cows: (*-n*) *-nātha,* m. lord of cow-owners.
adhikār-in, m. official, superintendent: (*i*) *-tā*, f., *-tva*, n. authority.
> ubhayatas-1 | ubhayatas | on both sides | adv | ubhaya-tas
> ubhayataḥsasya-1 | ubhayataḥsasya | producing grain on both sides | adj | ubhaya-taḥ-sasya
> gomat-1 | gomat | rich in cows | adj | go-mat
> gomannātha-1 | gomannātha | lord of cow-owners | m | go-man-nātha
> adhikārin-1 | adhikārin | official, superintendent | m | adhikār-in
> adhikāritā-1 | adhikāritā | authority | f | adhikār-i-tā
> adhikāritva-1 | adhikāritva | authority | n | adhikār-i-tva

# cases, prepositions and the signs for the members of a compound
kāṅkṣ-in, a. desirous of, longing for (ac., —˚).
vaira, n. enmity, towards (g., lc., —˚); feud.
deva-datta, m. N. of Arjunaʼs conch; N.; *ā*, f. N.
uttara, a. upper; ˚—, above, beyond.
rūpa, n. form: —˚ a. (*ā, ī*) having the form of, like.
> kāṅkṣin-1 | kāṅkṣin | desirous of, longing for | adj | kāṅkṣ-in
> vaira-1 | vaira | enmity (towards); feud | n
> devadatta-1 | devadatta | name of Arjuna's conch; name of a man | m | deva-datta
> devadattā-1 | devadattā | name of a woman | f | deva-dattā
> uttara-1 | uttara | upper; (at the beginning of a compound) above, beyond | adj
> rūpa-1 | rūpa | form; (at the end of an adjective compound) having the form of, like | n |  | feminine in -ā, -ī

# periods, and words that only the Indian lexicographers have
áśva, m. horse (RV.); *ā*, f. mare (V., E.); *-kinī*, f. N. _of a constellation_.
piṇḍa, m. lump; †handful; n. iron (C.); †*-ka*, m. ball.
> aśva-1 | áśva | horse | m RV Early-Vedic
> aśvā-1 | áśvā | mare | f Vedic Epic
> aśvakinī-1 | aśvakinī | name of a constellation | f | aśva-kinī
> piṇḍa-1 | piṇḍa | (masculine) lump; handful; (neuter) iron | m n
> piṇḍaka-1 | piṇḍaka | ball | m lex | piṇḍa-ka

# two forms of a headword have their derivation together
óṣa-dhi, {#ozaDI#} óṣa-dhī, f. herb, plant [containing nourishment].
> oṣadhi-1 | óṣadhi | herb, plant | f | óṣa-dhi [containing nourishment]
> oṣadhī-1 | óṣadhī | herb, plant | f | óṣa-dhī [containing nourishment]

# points of the compass are words, and so are the titles of texts
diś, f. quarter, direction; region; point of the compass (<ab n="North">N.</ab>, <ab n="East">E.</ab>, <ab n="South">S.</ab>, <ab n="West">W.</ab>).
dáśa, a. pl. ten (<ls>RV. X, 94</ls>).
> diś-1 | diś | quarter, direction; region; point of the compass (north, east, south, west) | f
> daśa-1 | dáśa | (plural) ten (Rigveda X, 94) | adj

# an accent in brackets belongs to the meaning beside it
a-marman, n. no vital spot; a. (án) invulnerable.
> amarman-1 | amarman | (neuter) no vital spot; (adjective) invulnerable | n adj | a-marman | accented án in the sense 'invulnerable'

# -ī-kṛ and -ī-bhū replace the last vowel
ākula, a. confused: *ī-kṛ*, confuse, dim; *ī-bhū*, become confused; *-tā*, f. confusion.
> ākula-1 | ākula | confused | adj
> ākulīkṛ-1 | ākulīkṛ | to confuse, dim | verb | ākulī-kṛ
> ākulībhū-1 | ākulībhū | to become confused | verb | ākulī-bhū
> ākulatā-1 | ākulatā | confusion | f | ākula-tā

# the meaning that stands with the feminine belongs to a noun without one too
cod-ana, a. impelling, inciting; n., *ā*, f. incitement, precept.
> codana-1 | codana | (adjective) impelling, inciting; (neuter) incitement, precept | adj n | cod-ana
> codanā-1 | codanā | incitement, precept | f | cod-anā

# ‹id.› is the last word of the same class, ‹=› the word that it names
ati-bala, a. very strong; *-bala-tā*, f. great strength; *-bal-in*, a. id.
kuraba, m. red amaranth.
kurabaka, m. = kuraba; n. its flower.
> atibala-1 | atibala | very strong | adj | ati-bala
> atibalatā-1 | atibalatā | great strength | f | ati-bala-tā
> atibalin-1 | atibalin | very strong | adj | ati-bal-in
> kuraba-1 | kuraba | red amaranth | m
> kurabaka-1 | kurabaka | (masculine) red amaranth; (neuter) its flower | m n |  | = kuraba

# what the book says of the spelling is no meaning
valabhi, f. top of a house (incorrectly for vaḍabhi).
> valabhi-1 | valabhi | top of a house | f |  | incorrectly for vaḍabhi

# words that are labels elsewhere
ā-kṛti, f. form, figure, shape; kind.
mūrchita, pp. swooned; strong, violent.
> ākṛti-1 | ākṛti | form, figure, shape; kind | f | ā-kṛti
> mūrchita-1 | mūrchita | swooned; strong, violent | pp

# a phrase with its own meaning is an example of use and no word
nir-bandha, m. insistence: *-ṃ kṛ,* urge any one.
> nirbandha-1 | nirbandha | insistence | m | nir-bandha
* *nirbandhaṃ kṛ* ‘urge any one’

# a root, its stems, and its combinations with prefixes
LUP, Ⅵ. P. *lumpá,* break; rob; ps. *lupyáte,* be broken; be elided: pp. *luptá,* broken, destroyed; elided; cs. *lopaya,* cause to break, violate; des. of cs. *lulopayiṣa,* wish to violate. *ava,* tear off; pp. torn off. *vi,* tear in pieces; gd. *-lupya,* excepting; cs. destroy.
> lup-1 | lup | to break; to rob; (passive) to be broken; to be elided | verb |  | class 6, active: lumpá; passive lupyáte
> lupta-1 | luptá | broken, destroyed; elided | pp
> lopaya-1 | lopaya | to cause to break, violate | caus verb
> lulopayiṣa-1 | lulopayiṣa | to wish to violate | desiderative caus verb
> avalup-1 | avalup | to tear off | verb | ava-lup
> avalupta-1 | avalupta | torn off | pp | ava-lupta
> vilup-1 | vilup | to tear in pieces | verb | vi-lup
> vilupya-1 | vilupya | excepting | ger | vi-lupya
> vilopaya-1 | vilopaya | to destroy | caus verb | vi-lopaya

# a participle that only names its verb takes the meaning from there, and is one word with that of the verb
JAN, Ⅳ. Ā. *jāya,* be born; pp. *jātá,* born. *anu,* be born after; pp. *anujāta,* born after, younger. *pra,* be born; bring forth.
anu-jāta, pp. √ jan.
pra-jāta, pp. √ jan.
> jan-1 | jan | to be born | verb |  | class 4, middle: jāya
> jāta-1 | jātá | born | pp
> anujan-1 | anujan | to be born after | verb | anu-jan
> prajan-1 | prajan | to be born; to bring forth | verb | pra-jan
> anujāta-1 | anujāta | born after, younger | pp | anu-jāta | past participle of √ jan
> prajāta-1 | prajāta | to be born; to bring forth | pp | pra-jāta | past participle of √ jan

# an inflected form has no row of its own
VAC, Ⅲ. P. *vívak-ti,* say, speak.
á-vocat, 3 sg. aor. √ vac.
> vac-1 | vac | to say, speak | verb |  | class 3, active: vívakti
- á-vocat | only an inflected form of a verb: 3rd person singular aorist of √ vac

# verbs made from nouns are printed in small letters
varṇa-ya, den. P. colour, paint; describe: pp. *varṇita,* described. *anu,* describe, relate.
> varṇaya-1 | varṇaya | to colour, paint; to describe | verb | varṇa-ya | active
> varṇita-1 | varṇita | described | pp
> anuvarṇaya-1 | anuvarṇaya | to describe, relate | verb | anu-varṇa-ya

# a root of which the book has only the present participle, and two spellings of a root
BHAND, only pr. pt. *bhándamāna,* rejoicing, shouting.
KUC, KUÑC, Ⅰ. P. *kuca,* shrink, contract. *sam,* draw together.
> bhand-1 | bhand |  | verb |  | the book gives meanings only for its derived forms
> bhandamāna-1 | bhándamāna | rejoicing, shouting | participle
> kuc-1 | kuc | to shrink, contract | verb |  | class 1, active: kuca
> kuñc-1 | kuñc | to shrink, contract | verb |  | another spelling of √ kuc
> saṃkuc-1 | saṃkuc | to draw together | verb | saṃ-kuc

# a second form of a verb has a row, what the verb governs has none
RUH, Ⅰ. P. *róha,* rise, grow; cs. *roháya, ropaya,* raise, plant; pp. *rūḍhá,* grown, risen. *ā,* ascend; pp. *ārūḍha,* mounted.
ŚAK, Ⅴ. P. *śaknóti,* be able (_w. inf._): pp. *śakita* (_w._ na) unable to.
> ruh-1 | ruh | to rise, grow | verb |  | class 1, active: róha
> rohaya-1 | roháya | to raise, plant | caus verb |  | also ropaya
> ropaya-1 | ropaya | to raise, plant | caus verb |  | another form of roháya
> rūḍha-1 | rūḍhá | grown, risen | pp
> āruh-1 | āruh | to ascend | verb | ā-ruh
> ārūḍha-1 | ārūḍha | mounted | pp
> śak-1 | śak | to be able | verb |  | class 5, active: śaknóti
> śakita-1 | śakita | unable to | pp

# the gerund in -ya after a prefix, and the participle without a subject
ŚĪ, Ⅱ. Ā. *śéte,* lie, rest: pp. *śayitá,* lying, asleep; gd. *śayitvā.* *adhi,* lie on, inhabit; gd. *adhi-śayya.*
dhyā-tavya, fp. to be thought of; n. impl. one should think.
> śī-1 | śī | to lie, rest | verb |  | class 2, middle: śéte; gerund śayitvā
> śayita-1 | śayitá | lying, asleep | pp
> adhiśī-1 | adhiśī | to lie on, inhabit | verb | adhi-śī | gerund adhiśayya
> dhyātavya-1 | dhyātavya | (participle) to be thought of; (neuter) one should think | participle fut pass n impersonal | dhyā-tavya

# an adverb before kṛ makes a verb
tirás, ad. aside: *-kṛ,* set aside, conceal.
> tiras-1 | tirás | aside | adv
> tiraskṛ-1 | tiraskṛ | to set aside, conceal | verb | tiras-kṛ

# the case between two prepositions, which the book gives by its letters, leaves a gap
KRĪ, Ⅸ. P. *krīṇā́ti,* buy from (ab.) for (in.). *vi,* sell, exchange; turn away from (ab.) to (ac.).
sam-utpanna, pp. begotten by (in.) on (lc.); born.
> krī-1 | krī | to buy from … for | verb |  | class 9, active: krīṇā́ti
> vikrī-1 | vikrī | to sell, exchange; to turn away from … to | verb | vi-krī
> samutpanna-1 | samutpanna | begotten by … on; born | pp | sam-utpanna

# prepositions before a case stand in a bracket, and none is left alone
ŚUC, Ⅰ. P. *śóca,* grieve, in, for (lc.); burn.
saṃ-dhi, m. agreement, treaty, with (in.); union of (g.).
> śuc-1 | śuc | to grieve (in, for); to burn | verb |  | class 1, active: śóca
> saṃdhi-1 | saṃdhi | agreement, treaty (with); union of | m | saṃ-dhi

# what is opposed to the word
upa-meya, fp. comparable; n. object compared (opp. to upamāna).
vi-bhu, a. mighty (opp. small).
> upameya-1 | upameya | (participle) comparable; (neuter) object compared (opposed to upamāna) | participle fut pass n | upa-meya
> vibhu-1 | vibhu | mighty (opposite of small) | adj | vi-bhu

# a noun in apposition, and an accusative that is one
saptati, f. seventy (w. app.).
LAKṢ, Ⅹ. P. *lakṣaya,* mark, observe (± app. ac.).
> saptati-1 | saptati | seventy (with a noun in apposition) | f
> lakṣ-1 | lakṣ | to mark, observe (with or without accusative in apposition) | verb |  | class 10, active: lakṣaya

# an English word in a remark on the accent keeps its hyphen
arbudá, m. serpent; N. of a snake-demon (ár-).
> arbuda-1 | arbudá | serpent; name of a snake-demon | m |  | accented ár- in the sense 'name of a snake-demon'

# two words of one spelling
1. kara, a. doing, making; m. hand.
2. kara, m. ray, tax.
> kara-1 | kara | (adjective) doing, making; (masculine) hand | adj m
> kara-2 | kara | ray, tax | m
"""


@pytest.mark.parametrize("title, lines", blocks(MADE_UP), ids=lambda value: value if isinstance(value, str) else "")
def test_rules(title, lines, without_tables):
    """Article lines, then ``> key | form | meaning | tags | word divided and its origin | notes``, ``- word | why it has no row`` and ``* example of use``."""
    articles = [line for line in lines if line[0] not in ">-*"]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("txt/md.txt", "".join(marked_up(90001 + place, article) for place, article in enumerate(articles)))
    words = lexicon.Lexicon(source.articles(source.text(archive), {}))
    table = rows.Rows(words)
    found = ["> " + " | ".join([short(line.key), line.form, line.gloss, " ".join(line.tags), bare(line.etymology), "; ".join(line.notes)]).rstrip(" |") for line in table.rows]
    found += [f"- {form} | {why}" for _, form, why in table.left_out] + [f"* {text}" for _, _, text in idioms.Idioms(words).lines]
    assert found == lines[len(articles):]


# ------------------------------------------------------------------ words of the book


EXAMPLES = """
# compounds hang on the members that their meaning names, also where a sound has changed between them
vivarṇavadana-1 | vivarṇavadana |  | pale-faced | adj | + vivarṇa-1 vadana-1 | macdonell1893;claude-opus-5-6 | vi-varṇa-vadana
yathābhimatadeśa-1 | yathābhimatadeśa |  | desired place, whatever place one likes | m | + yathābhimata-1 deśa-1 | macdonell1893;claude-opus-5-6 | yathā-abhimata-deśa
ubhayataḥsasya-1 | ubhayataḥsasya |  | bearing crops at both seasons | adj | + ubhayatas-1 sasya-1 | macdonell1893;claude-opus-5-6 | ubhaya-taḥ-sasya
somadevabhaṭṭa-1 | somadevabhaṭṭa |  | name of the author of the Kathāsaritsāgara | m | + somadeva-1 bhaṭṭa-1 | macdonell1893;claude-opus-5-6 | soma-deva-bhaṭṭa
chandaḥśāstra-1 | chandaḥśāstra |  | manual of prosody (especially Piṅgala's) | n | + chandas-1 śāstra-1 | macdonell1893;claude-opus-5-6 | chand-aḥ-śāstra
pratibhayaṃkara-1 | pratibhayaṃkara |  | causing fear | adj | + pratibhaya-1 kara-1 | macdonell1893;claude-opus-5-6 | prati-bhaya-ṃ-kara
sthaṇḍileśaya-1 | sthaṇḍileśaya |  | lying or sleeping on the bare ground | adj | + sthaṇḍila-1 śaya-1 | macdonell1893;claude-opus-5-6 | sthaṇḍile-śaya
bhikṣācaryacaraṇa-1 | bhikṣācaryacaraṇa |  | mendicancy | n | + bhikṣācaryā-1 caraṇa-1 | macdonell1893;claude-opus-5-6 | bhikṣā-carya-caraṇa
samutpanna-1 | samutpanna |  | produced, arisen; born, begotten by … on; come (time) | pp | + samutpad-1 | monier-williams1899;claude-opus-5-6 | sam-ut-panna
# first members in -an, -at, -in and -as stand in a shorter form
navakṛtvas-1 | navakṛtvas | नवकृत्वस् | nine times | adv | + navan-1 kṛtvas-1 | macdonell1893;claude-opus-5-6 | nava-kṛtvas
aṣṭapada-1 | aṣṭapada | अष्टपद | consisting of 8 words | adj | + aṣṭan-1 pada-1 | macdonell1893;claude-opus-5-6 | aṣṭa-pada
mahādiś-1 | mahādiś |  | chief cardinal point (north, south, east, west) | f | + mahat-1 diś-2 | macdonell1893;claude-opus-5-6 | mahā-diś
pathyodana-1 | pathyodana |  | victuals for the journey | m | + path-2 odana-1 | macdonell1893;claude-opus-5-6 | pathi-odana
kalpānta-1 | kalpānta |  | end of a Kalpa, destruction of the world; (at the beginning of a … | m | + kalpa-1 anta-1 | macdonell1893;claude-opus-5-6 | kalpa-anta
# words formed with an ending
nimaya-1 | nimaya |  | barter, exchange | m | + nimā-1 | macdonell1893;claude-opus-5-6 | ni-maya [√ mā]
arthitā-1 | arthitā |  | solicitation; desire of; request | f | + arthin-1 | macdonell1893;claude-opus-5-6 | arth-i-tā
yajurvedin-1 | yajurvedin |  | versed in the Yajur-veda | adj | + yajurveda-1 | macdonell1893;claude-opus-5-6 | yajur-ved-in
kolāhalin-1 | kolāhalin |  | filled with din | adj | + kolāhala-1 | macdonell1893;claude-opus-5-6 | kolā-hal-in
pātakin-1 | pātakin |  | (adjective) sinning; wicked; (masculine) criminal | adj m | + pātaka-1 | macdonell1893;claude-opus-5-6 | pāt-a-k-in
stabdham-1 | stabdham |  | immovably | adv | + stabdha-1 | macdonell1893;claude-opus-5-6 | stabdha-m
sukhin-1 | sukhin | सुखिन् | feeling pleasure, glad, happy; prosperous; comfortable, enjoyable | adj | + sukha-1 | macdonell1893;claude-opus-5-6 | sukh-in
mahimnā-1 | mahimnā́ |  | mightily, forcibly |  | + mahiman-1 | macdonell1893;claude-opus-5-6 | mah-i-mnā́
śālitva-1 | śālitva |  | possession of | n | + śālin-1 | macdonell1893;claude-opus-5-6 | śāl-i-tva
bhasmasāt-1 | bhasmasāt | भस्मसात् | (with as, bhū, gam, or yā) to be reduced to ashes; (with kṛ or nī) to … | adv | + bhasman-1 | monier-williams1899;claude-opus-5-6 | bhasma-sāt
reṇuśas-1 | reṇuśas |  | (with kṛ) to turn into dust | adv | + reṇu-1 | macdonell1893;claude-opus-5-6 | reṇu-śas
ākulīkṛ-1 | ākulīkṛ | आकुलीकृ | to confuse, dim; to fill; (past participle) bewildered, disturbed | verb | + ākula-1 kṛ-1 | macdonell1893;claude-opus-5-6 | ākulī-kṛ
sainānya-1 | sainānya | सैनान्य | generalship | n | + senānī-1 | macdonell1893 | sainānya [senānī]
śravasya-2 | śravasyâ | श्रवस्य | (neuter) praise, renown; glorious deed; (adjective) swift | n adj RV Early-Vedic | + śravas-1 | macdonell1893;claude-opus-5-6 | śravas-yà
# the points of the compass, which the book gives by their letters
diś-2 | díś | दिश् | direction, point of the compass, quarter (four, north, south, east, … | f | < 6339 | CDIAL[6339];claude-opus-5-6
dikka-1 | dikka | दिक्क | (at the end of a compound) direction, point of the compass, quarter … |  | + diś-2 | macdonell1893 | dik-ka | = diś
cullī-1 | cullī | चुल्ली | hearth, fire-place; threefold hall (looking towards north, east and … | f | < 4879 | CDIAL[4879];claude-opus-5-6
# pronouns
me-1 | me | मे | to me, of me | clitic | < 9691 | CDIAL[9691];claude-opus-5-6 |  | dative and genitive of ahám
me-2 | me | मे | imitation of a goat's bleating | onomatopoeia
te-1 | te | ते | to thee, of thee | clitic | + tvad-2 | claude-opus-5-6 |  | dative and genitive of tvam
nas-3 | nas | नस् | us, to us, of us |  | < 7030 | CDIAL[7030];claude-opus-5-6 |  | accusative, dative and genitive plural of aham
mām-1 | mā́m | माम् | me |  | < 9691 | CDIAL[9691];claude-opus-5-6 |  | accusative of ahám
vas-1 | vas | वस् | you, by you, to you, of you | clitic |  |  |  | accusative, instrumental, dative and genitive plural of the pronoun of the second person
# verbs of a root, with one prefix or several, or with an adverb
diś-1 | diś | दिश् | to point out, show; to produce (witness); to assign, grant; to pay … | verb | < 6340 | CDIAL[6340];claude-opus-5-6 |  | class 6: diśá; class 3, active: dideṣṭi (Vedic)
saṃpradhāraya-1 | saṃpradhāraya |  | to ponder, reflect; to decide, resolve | caus verb | + pradhṛ-1 | macdonell1893 | saṃ-pra-dhāraya
parituṣ-1 | parituṣ |  | to be much pleased with | verb | + tuṣ-1 | macdonell1893 | pari-tuṣ
apavad-1 | apavad |  | to speak ill of, abuse; to entertain with talk; to except; to … | verb | + vad-1 | macdonell1893 | apa-vad | active
uddhṛ-1 | uddhṛ |  | to draw out; to elevate, raise to honour | verb | + dhṛ-1 | macdonell1893 | ud-dhṛ
uddhṛ-2 | uddhṛ |  | to take, lift, pull, or draw out (of); to lift up, raise; to draw out … | verb Vedic Classical | < 2009 | CDIAL[2009];claude-opus-5-6 | ud-dhṛ
vijñā-1 | vijñā |  | to distinguish, discern; to understand; to know exactly; to gain … | verb | + jñā-1 | macdonell1893 | vi-jñā | passive vijñāyate
pariṣkṛ-1 | pariṣkṛ |  | to prepare; to adorn, deck, furnish with | verb | + kṛ-1 | macdonell1893 | pari-ṣkṛ
saṃskṛ-1 | saṃskṛ |  | to put together, unite; to accumulate; to prepare; to invest (with … | verb | + kṛ-1 | macdonell1893 | saṃ-skṛ | also saṃkṛ
iradh-1 | iradh | इरध् | to seek to gain | verb | + rādh-1 | macdonell1893 | i-radh [√ rādh] | irregular intensive of √ rādh
tiraskṛ-1 | tiraskṛ |  | to put aside, remove; to cover, conceal; to surpass; to overcome; to … | verb | + tiras-1 kṛ-1 | macdonell1893;claude-opus-5-6 | tiras-kṛ
purodhā-1 | purodhā |  | to place before or at the head; to esteem, honour; to consider; to … | verb | + puras-1 dhā-1 | macdonell1893;claude-opus-5-6 | puro-dhā
purodhā-2 | purodhā |  | office of Purohita or domestic priest | f | + purodhā-1 | macdonell1893;claude-opus-5-6 | puro-dhā
dhikkṛ-1 | dhikkṛ |  | to reproach; to ridicule, belittle | verb | + dhik-1 kṛ-1 | macdonell1893;claude-opus-5-6 | dhik-kṛ
vas-7 | vas | वस् |  | verb |  |  |  | causative vāsaya; the book gives meanings only for its derived forms
# second forms of a verb or participle are words of their own
śrāvaya-1 | śrāváya |  | to cause to be heard, proclaim, pronounce; to cause any one to hear, … | caus verb | = śravaya-1 | macdonell1893 |  | another form of śraváya
kṣapayati-1 | kṣapayati |  | to destroy, remove, dispel; to emaciate, weaken; to pass (time) | caus verb | = kṣayayati-1 | macdonell1893 |  | another form of kṣayayati
grasita-1 | grasitá |  | seized, possessed, attacked, tormented by | pp | < 4360 | CDIAL[4360];claude-opus-5-6 |  | also grasta
grasta-1 | grasta |  | seized, possessed, attacked, tormented by | pp | < 4361 | CDIAL[4361];claude-opus-5-6 |  | another form of grasitá
kṣubhita-1 | kṣubhita |  | shaken; agitated | pp | = kṣubdha-1 | macdonell1893 |  | another form of kṣubdha
dhiṣṭhita-1 | dhiṣṭhita |  | stood on; presided over; supervised, governed; established; occupied, … | pp | = adhiṣṭhita-1 | macdonell1893 |  | another form of adhiṣṭhita
śiñjāna-1 | śiñjāna |  | whirring, buzzing, tinkling | participle Classical | + śiñj-1 | macdonell1893 |  | also śiñjat
śiñjat-1 | śiñjat |  | whirring, buzzing, tinkling | participle Classical | = śiñjāna-1 | macdonell1893 |  | another form of śiñjāna
sāsahvas-1 | sāsahvás |  | conquering, victorious | participle | = sāhvas-1 | macdonell1893 |  | another form of sāhvás
# participles and gerunds
āropita-1 | āropita |  | to cause to ascend or mount, place upon; to mount | pp caus | + ārohaya-1 | macdonell1893 | ā-rop-ita | causative past participle of √ ruh
śakita-1 | śakita |  | (with na) unable to be | pp | < 12237 | CDIAL[12237];claude-opus-5-6
gṛhītvā-1 | gṛhītvā |  | with | ger | + grah-1 | macdonell1893
avagṛhya-1 | avagṛhya |  | by violence | ger | + avagrah-1 | macdonell1893 | ava-gṛhya
mūrchita-1 | mūrchita |  | insensible, swooning; fainted; thick; far-extending; strong, … | pp | + mūrch-1 | macdonell1893
mūrchita-2 | mūrchita | मूर्छित | kind of song | n | + mūrch-1 | monier-williams1899;claude-opus-5-6 | mūrch-ita
raṇat-1 | raṇat |  | sounding, jingling | participle | + ran-1 | macdonell1893
raṇita-1 | raṇita | रणित | (past participle) sounding; (neuter) ringing, jingling, rattling; … | pp n | + ran-1 | macdonell1893 | raṇ-ita | past participle of √ ran
pareyivas-1 | pareyivás |  | deceased | participle | + pare-1 | macdonell1893
rocamāna-1 | rocamāna | रोचमान | (participle) pleasant, agreeable, dear; (masculine) tuft of hair on a … | pres participle m | + ruc-1 | macdonell1893 | roca-māna | present participle of √ ruc
alaṃkṛta-1 | alaṃkṛta | अलंकृत | to prepare, produce; to adorn (adorn oneself); to do violence to | pp | < 595-3 | CDIAL[595-3];claude-opus-5-6 | alaṃ-kṛta | past participle of √ kṛ
parītta-1 | parītta |  | to deliver, commit, entrust (to) | pp | < 7906 | CDIAL[7906];claude-opus-5-6 | parī-tta | past participle of √ dā
# a second form of the gender in the middle of an article leaves the meaning to both
oṣadhi-1 | óṣadhi | ओषधि | plant, herb; medicinal herb | f | < 2562 | CDIAL[2562];claude-opus-5-6 | óṣadhi [avasa-dhi, containing nourishment]
oṣadhī-1 | oṣadhī |  | plant, herb; medicinal herb | f | = oṣadhi-1 | macdonell1893 | oṣadhī [avasa-dhi, containing nourishment]
# remarks on the spelling and the accent stand in the notes
syāla-1 | syālá | स्याल | wife's brother, brother-in-law | m | < 13871 | CDIAL[13871];claude-opus-5-6 |  | often spelt śyāla
sasya-1 | sasyá | सस्य | crop; corn, grain; fruit, produce | n | < 13295 | CDIAL[13295];claude-opus-5-6 | sas-yá | often incorrectly spelt śasya
śāla-1 | śālá | शाल | (adjective) being in the hut etc.; (masculine) name of a tall and … | adj m Late-Vedic | < 12412 | CDIAL[12412];claude-opus-5-6 |  | as the name of the tree often, in the other two meanings sometimes spelt sāla
śāri-1 | śā́ri | शारि | (feminine) a small sweet-voiced bird; arrow; elephant's howdah; name … | f m RV Early-Vedic | < 12405 | CDIAL[12405];claude-opus-5-6 |  | in the meanings 'bird' and 'piece' sometimes spelt sāri; with 'arrow' compare śaru
vāśī-1 | vā́śī | वाशी | sharp knife, axe | f Vedic Epic | < 11588 | CDIAL[11588];claude-opus-5-6 |  | in the Atharvaveda and in epic spelt vāsī
saṃmāna-1 | saṃmāna |  | respect, honour (also plural) | m | + māna-1 | macdonell1893;claude-opus-5-6 | saṃ-māna | often incorrectly spelt sanmāna
dhmāṅkṣa-1 | dhmāṅkṣa | ध्माङ्क्ष | crow | m | = dhvāṅkṣa-1 | macdonell1893 |  | probably incorrectly for dhvāṅkṣa
vyāḍi-1 | vyāḍi | व्याडि | patronymic (from vyāḍa) of various men | m | + vyāḍa-1 | macdonell1893;claude-opus-5-6 | vyāḍ-i | also vyāḻi
voḍhṛ-1 | vóḍhṛ | वोढृ | (adjective) drawing, bringing; wafting; (masculine) draught horse; … | adj m Vedic Classical | + vah-1 | macdonell1893 | vóḍhṛ [√ vah] | also accented voḍhṛ́
rājya-1 | rājyá | राज्य | (adjective) royal; (neuter) dominion, sovereignty (over); kingdom, … | adj n | < 10694 | CDIAL[10694];claude-opus-5-6 | rāj-yá | as a neuter noun accented rā́jya or rājyà
rohiṇī-1 | rohiṇī | रोहिणी | red cow; name of a lunar mansion (consisting of five stars and … | adj f | < 10864 | CDIAL[10864];claude-opus-5-6 | rohiṇ-ī | as an adjective the feminine of rohin and of róhita; as a noun accented róhiṇī in the …
valabhi-1 | valabhi | वलभि | ridge of a roof, top or pinnacle of a house |  | < 11220 | CDIAL[11220];claude-opus-5-6 |  | more commonly valabhī
bali-1 | balí | बलि | tax, impost, tribute; offering, gift, oblation; offering of food … | m | < 9171 | CDIAL[9171];claude-opus-5-6 |  | in the sense 'fold' incorrect for vali
bala-2 | bala | बल | crow; name of a demon, brother of Vṛtra and slain by Indra; name of … | m |  |  |  | in the Veda the demon is spelt Vala
vasiṣṭha-1 | vásiṣṭha | वसिष्ठ | (adjective) best, most excellent, wealthiest; (masculine) name of one … | adj m Vedic | < 11444 | CDIAL[11444];claude-opus-5-6 | vás-iṣṭha [brightest: √ 1. vas] | often incorrectly spelt Vaśiṣṭha
āvartaya-1 | āvartaya |  | to turn hither, bring; to draw to oneself; to turn, turn round, … | caus verb Vedic | < 1420 | CDIAL[1420];claude-opus-5-6 | ā-vartaya | in the sense 'attract, win' perhaps incorrectly for āvarjaya
samāvāya-1 | samāvāya |  | coming together, encounter (with); meeting, assembly, crowd; … | m | + samavāya-1 | macdonell1893;claude-opus-5-6 | sam-ā-vāya | for the metre for samavāya
sahadevi-1 | sahadevi |  | patronymic from Sahadeva | m | = sāhadevi-1 | macdonell1893 | saha-devi | incorrectly for sāhadevi
sāhadevi-1 | sāhadevi | साहदेवि | patronymic from Sahadeva | m | + sahadeva-1 | macdonell1893;claude-opus-5-6 | sāhadev-i
jātī-1 | jātī | जाती | nutmeg tree | f | < 5187 | CDIAL[5187];claude-opus-5-6 | jā-tī | rarer form of jāti
mas-1 | mas | मस् | moon |  | = mās-2 | macdonell1893 |  | = mās, only in candrámas
vaśī-1 | vaśī | वशी |  | f | + vaś-1 | macdonell1893 | vaś-ī [√ vaś] | only in urváśī
śiśvi-1 | śiśvi | शिश्वि |  | adj | + śiśu-1 | monier-williams1899;claude-opus-5-6 |  | only in suśiśvi
# weak bases have the meaning of the main word
akṣan-1 | akṣán | अक्षन् | eye | n | + akṣi-1 | monier-williams1899;claude-opus-5-6 |  | weak base of akṣi
dadhan-1 | dadhán | दधन् | sour milk, curds |  | = dadhi-1 | macdonell1893;claude-opus-5-6 | da-dh-án | weak base of dádhi
tiraśc-1 | tiraśc | तिरश्च् | (adjective) transverse, horizontal; crossing; (masculine and neuter) … |  | = tiryañc-1 | macdonell1893;claude-opus-5-6 | tiraś-c | weak base of tiryañc
puṃs-1 | puṃs | पुंस् | man, male; human being; servant; supreme (para or parama) soul; … |  |  |  |  | weak base of pumāṃs
# the right one of several entries of Turner, or none of them
kamaṭha-1 | kamaṭha | कमठ | tortoise | m
jhaṣa-1 | jhaṣá | झष | kind of large fish; fish | m
karaja-1 | karaja | करज | finger-nail | m | + kara-1 ja-1 | macdonell1893;claude-opus-5-6 | kara-ja
kulaka-1 | kulaka | कुलक | (adjective, at the end of a compound) multitude; (neuter) little … | adj n | + kula-1 | macdonell1893;claude-opus-5-6 | kula-ka
pramṛṣṭa-1 | pramṛṣṭa |  | cleansed, pure, polished, bright; rubbed up; smoothed; wiped away, … | pp | + pramṛj-1 | macdonell1893;claude-opus-5-6 | pra-mṛṣṭa [√ mṛj]
vibhedaka-1 | vibhedaka |  | distinguishing from | adj | + vibheda-1 | macdonell1893;claude-opus-5-6 | vi-bheda-ka
mucukunda-1 | mucukunda | मुचुकुन्द | name of an ancient king, who, for the assistance he rendered to the … | m
gālī-1 | gālī | गाली | (plural) execration | f | < 4145 | CDIAL[4145];claude-opus-5-6 |  | = gāli
meṭha-1 | meṭha | मेठ | elephant-keeper | m | < 9950 | CDIAL[9950];claude-opus-5-6
ad-1 | ad | अद् | to eat, consume, enjoy | verb | < 232 | CDIAL[232];claude-opus-5-6 |  | class 2, active: atti
vartikā-1 | vartikā | वर्तिका | wick, paint-brush; paint | f | < 11359 | CDIAL[11359];claude-opus-5-6 | vart-ikā [√ vṛt, roll] | in the meaning 'paint' incorrectly for varṇikā
vartikā-2 | vártikā | वर्तिका | quail | f | < 11361 | CDIAL[11361];claude-opus-5-6 | várt-ikā
kakṣa-1 | kákṣa | कक्ष | hiding-place, lair; thicket; arm-pit; girth, girdle, cincture; … | m | < 2589 | CDIAL[2589];claude-opus-5-6
karbūra-1 | karbūra |  | spotted, variegated | adj | = karbura-1 | macdonell1893;claude-opus-5-6 | karbū-ra
# the case between two prepositions, which the book gives by its letters
upe-2 | upe |  | to approach; to betake oneself to (bathe); to meet; to be apprenticed … | verb | < 2325 | CDIAL[2325];claude-opus-5-6 | upa-i
krī-1 | krī | क्री | to buy from … for | verb | < 3594 | CDIAL[3594];claude-opus-5-6 |  | class 9: krīṇā́, -ṇī
durmara-1 | durmára |  | (adjective) dying hard; (neuter) it is hard for … to die | adj n | + mara-1 | macdonell1893;claude-opus-5-6 | dur-mára
# cases and words that go with a verb stand in brackets, and no small word is left alone
vyāpāraya-1 | vyāpāraya |  | to occupy, keep busy, employ (with, on, or for); to direct (the … | caus verb | < 12206 | CDIAL[12206];claude-opus-5-6 |  | active
niravakāśa-1 | niravakāśa | निरवकाश | having no space; having no place or scope; inopportune | adj | + avakāśa-1 | monier-williams1899;claude-opus-5-6 | nir-avakāśa
navoḍhā-1 | navoḍhā | नवोढा | (adjective and feminine) newly-wedded; (feminine) newly-wedded woman | adj f | < 7024 | CDIAL[7024];claude-opus-5-6 | nava-ūḍhā
khecarī-1 | khecarī |  | fairy; (with siddhi) magical power of flying | f | + khecara-1 | macdonell1893 | khe-carī
agrataḥkṛ-1 | agrataḥkṛ |  | to place in front | verb | + agratas-1 kṛ-1 | macdonell1893;claude-opus-5-6 | agra-taḥ-kṛ
hasta-1 | hásta | हस्त | hand; elephant's trunk; (as a measure) fore-arm or cubit (about 18 … | m Vedic | < 14024 | CDIAL[14024];claude-opus-5-6
likhita-1 | likhita | लिखित | (past participle) written, etc.; (with iva) as if painted, that is, … | pp m n | < 11050 | CDIAL[11050];claude-opus-5-6 | likh-ita
sakhitva-1 | sakhitvá |  | association, friendship (for, with) | n | + sakhi-1 | macdonell1893;claude-opus-5-6 | sakhi-tvá
prātipakṣya-1 | prātipakṣya |  | hostility, enmity (towards) | n | + pratipakṣa-1 | macdonell1893;claude-opus-5-6 | prāti-pakṣya
sthāpya-1 | sthāpya |  | to be set up; to be placed in or on; to be shut up or confined in; to … | participle fut pass | < 13758a | CDIAL[13758a];claude-opus-5-6 | sthā-p-ya
# words of the meaning that the book divides at the end of a line, or that the typing had wrong
yāmadundubhi-1 | yāmadundubhi |  | watch-gong (on which night watches are struck) | m | + yāma-3 dundubhi-1 | macdonell1893;claude-opus-5-6 | yāma-dundubhi
mākara-1 | mākara | माकर | relating to the sea-monster Makara; (with ākara) mine of Makaras, … | adj | + makara-1 | claude-opus-5-6 |  | feminine in -ī
kuṇḍodhnī-1 | kuṇḍodhnī | कुण्डोध्नी | having a jar-shaped udder | adj f | + kuṇḍa-1 ūdhas-1 | macdonell1893;claude-opus-5-6 | kuṇḍa-ūdhnī
kusumabāṇa-1 | kusumabāṇa |  | flower-arrow | m | + kusuma-1 bāṇa-1 | macdonell1893;claude-opus-5-6 | kusuma-bāṇa
kṣetrapāla-1 | kṣetrapāla |  | field-watcher; tutelary deity of the fields | m | + kṣetra-1 pāla-1 | macdonell1893;claude-opus-5-6 | kṣetra-pāla
vināma-1 | vināma | विनाम | writhing of the body (from pain); change of a dental to a lingual (in … | m | + vinam-1 | monier-williams1899;claude-opus-5-6 | vi-nāma
valavṛtra-1 | valavṛtra |  | Vala and Vṛtra | m | + vala-1 vṛtra-1 | macdonell1893;claude-opus-5-6 | vala-vṛtra
# names in the meanings
ghaṇṭāpatha-1 | ghaṇṭāpatha |  | high-road; title of a commentary on the Kirātārjunīya | m | + ghaṇṭā-1 patha-1 | macdonell1893;claude-opus-5-6 | ghaṇṭā-patha
makaralāñchana-1 | makaralāñchana |  | (having a makara as his emblem), Kāma | m | + makara-1 lāñchana-1 | macdonell1893;claude-opus-5-6 | makara-lāñchana
varṣaya-1 | varṣaya | वर्षय | to cause to rain (rain, sky, Parjanya, Indra); to rain upon, with | caus verb | + vṛṣ-1 | macdonell1893 | varṣ-aya | active; causative of √ vṛṣ
arbuda-1 | arbuda | अर्बुद | (masculine) serpent; name of a snake-demon; snake-like mass; shape of … | m n | < 686 | CDIAL[686];claude-opus-5-6 |  | accented á in the sense 'serpent'; accented ár- in the sense 'name of a snake-demon'
# letters that take the place of the last ones
ālasyavacana-1 | ālasyavacana |  | argument of sloth | n | + ālasya-1 vacana-1 | macdonell1893;claude-opus-5-6 | ālas-ya-vacana
āpātamātra-1 | āpātamātra |  | at the first moment only |  | + āpāta-1 mātra-1 | macdonell1893;claude-opus-5-6 | ā-pāta-mātra-
paścādbāhubaddha-1 | paścādbāhubaddha |  | having one's hands tied behind one's back | pp | + paścāt-1 bāhu-1 baddha-1 | macdonell1893;claude-opus-5-6 | paścād-bāhu-baddha
"""


def relation(line):
    """The link of a row: < Turner's entry, = the main form, + the words it is made of."""
    return f"< {line['Parameter_ID']}" if line["Parameter_ID"] else f"= {short(line['Variant_Of_Key'])}" if line["Variant_Of_Key"] else " ".join(["+", *map(short, parents(line))]) if parents(line) else ""


def begins(text, given):
    """Long texts are cut at a word, with … in place of the rest."""
    return text.startswith(given[:-1]) if given.endswith(" …") else text == given


@pytest.mark.parametrize("title, lines", blocks(EXAMPLES), ids=lambda value: value if isinstance(value, str) else "")
def test_words_of_the_book(title, lines):
    for line in lines:
        name, form, native, meaning, tags, link, who, etymology, remarks = [part.strip() for part in (line + " |" * 9).split("|")[:9]]
        found = row(name)
        assert (found["Form"], found["Native"], found["Tags"], relation(found), found["Link_Source"], bare(found["Etymology"])) == (form, native, tags, link, who, etymology), line
        assert begins(found["Gloss"], meaning) and begins(found["Notes"], remarks), (line, found["Gloss"], found["Notes"])


def test_bare_verb_forms_are_no_words():
    """‹ábhār› and ‹varāte› are finite forms of a root; ‹pinaddha› stands only under its verb."""
    nowhere(name for name in BY_KEY if re.fullmatch("(?:ābhār|varāte|āvarīvar|atigarīyasākrī|mamruṣī|han)-[0-9]", short(name)) and short(name) not in ("han-1", "han-2"))


# ------------------------------------------------------------------ sounds


PROFILE = Tokenizer(str(ROOT / "conversion/macdonell-sanskrit.txt"))


def converted(word):
    return ud.normalize("NFC", PROFILE(word, column="IPA").replace(" ", "").replace("#", " "))


@pytest.mark.parametrize("word, house", [
    ("devá", "dēvá"), ("dóṣa", "dṓṣa"), ("ṛ́ṣi", "r̩\u0301ṣi"), ("pitṝn", "pitr̩\u0304n"), ("kḷpta", "kl̩pta"), ("khaḍga", "kʰaḍga"), ("áṅga", "áŋga"), ("duḥkhá", "duḣkʰá"), ("aṃśa", "aṁśa"),
    ("vīḻú", "vīḷú"), ("mīḻhvás", "mīḷʰvás"), ("vīryâ", "vīryà"), ("svàr", "svàr"), ("nadyā̂s", "nadyā̀s"), ("agnaú", "agnaú"), ("kaí", "kaí"), ("dvi-", "dvi-"), ("jhaṣá", "jʰaṣá"), ("chāyā́", "cʰāyā́"),
])
def test_letters_become_those_of_the_house(word, house):
    """ʰ, ŋ, r̩, ē and ō as in Turner's headwords; the book's circumflex is the falling accent."""
    assert converted(word) == ud.normalize("NFC", house)


def test_the_build_reads_every_row():
    errors = io.StringIO()
    parsed, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert not errors.getvalue() and [node.entry_key for node in parsed] == list(BY_KEY)
    nowhere((node.entry_key, node.form) for node in parsed if node.form != converted(BY_KEY[node.entry_key]["Form"]) or "�" in node.form)
    nowhere((node.entry_key, node.tags) for node in parsed if not set(BY_KEY[node.entry_key]["Tags"].split()) <= set(node.tags.split() if isinstance(node.tags, str) else node.tags))


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and the edges that start there."""
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the large tables are not there")
    # a record of data/other/params that a word leads to has a name there and a permanent ID in the tables
    records = {line["Parameter_ID"] for line in BY_KEY.values() if line["Parameter_ID"] and not line["Parameter_ID"][0].isdigit()}
    with opened(REGISTRY) as handle:
        active = {line["Source_Key"] or line["Legacy_ID"]: line["Form_ID"] for line in csv.DictReader(handle)
                  if line["Status"] == "active" and (line["Source_Key"].startswith("macdonell:") or not line["Source_Key"] and line["Legacy_ID"] in records)}
    idents = {key: form_id for key, form_id in active.items() if key not in records}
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
    return nodes, idents, edges, {name: active[name] for name in records}


def test_every_row_survives_the_build(compiled):
    nodes, idents, _, _ = compiled
    assert set(idents) == set(BY_KEY) and set(idents.values()) == set(nodes)
    for name, line in BY_KEY.items():
        node = nodes[idents[name]]
        assert all(node[column] == line[column] for column in ("Language_ID", "Native", "Source")) and node["Form"] == converted(line["Form"]), name
        assert node["Gloss"] == public_gloss(line["Gloss"], line["Source"]), name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    _, idents, edges, records = compiled
    roots = {line["Form_ID"]: line["Etymon_ID"] for line in ROOTS}
    for name, line in BY_KEY.items():
        main = line["Variant_Of_Key"]
        expected = {("variant", main.removeprefix("id:") if main.startswith("id:") else idents[main])} if main else set()
        expected |= {("derived" if len(parents(line)) == 1 else "component", part.removeprefix("id:") if part.startswith("id:") else idents[part]) for part in parents(line)}
        expected |= {("reflex", records.get(line["Parameter_ID"], line["Parameter_ID"]))} if line["Parameter_ID"] else set()
        expected |= {("variant", roots[idents[name]])} if idents[name] in roots else set()
        expected |= own_set_links(idents[name])
        assert edges.get(idents[name], set()) == expected, name
