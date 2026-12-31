#!/usr/bin/env python3
"""Import Sukumar Sen, *An Etymological Dictionary of Bengali: c. 1000–1800 A.D.* (1971).

Run from the git root (``data/``):

    python data/other/forms/raw_data/sen_bengali_1971/import_source.py            # dry run
    python data/other/forms/raw_data/sen_bengali_1971/import_source.py --install  # write outputs

``records.csv`` is the dictionary as a table, one line per printed entry: headword, short meaning,
etymology, cross-references and the sigla of the texts Sen cites, read from two scans of the book
and corrected against the page images. Sen's quotations and their translations are not in it.
``texts.csv`` explains the sigla, ``corrections.csv`` lists the misprints corrected. See README.md
for the policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # the git root (data/)
STEM = "20261231-sen-bengali"
KEY = "sen1971bengali"

#: scans the text was read from; neither is stored in this repository
SCANS = [
    {"url": "https://archive.org/details/etymological-dictionary-of-bengali-by-sukumar-sen",
     "sha1": "81bd7e7573ffdeb642e19ca6985b35c3ce64b972"},
    {"url": "https://archive.org/details/etymological-dictionary-of-bengali",
     "sha1": "3f685378a565e4af8f04f5ccfec688f8ca7ee006"},
]
FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes",
               "Source", "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key",
               "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
AUDIT_FIELDS = ["Record", "Page", "Status", "Headword", "Languages", "Entry_Keys", "Gloss_From",
                "Link", "Link_Basis", "Candidates", "Tags"]
SAMPLE_SEED = "sen-bengali-2026-12-31-i"
SAMPLE_SIZE = 20
#: earlier draws, each compared with the page images; every error class was fixed before the next
SAMPLE_HISTORY = [
    {"seed": "sen-bengali-2026-12-31", "size": 20, "material_errors": 1,
     "found": "etymologies given for each sense had lost their numbers (394.16: tāpa belongs to "
              "sense (i) only); 24 such entries were found in the whole book and corrected"},
    {"seed": "sen-bengali-2026-12-31-b", "size": 20, "material_errors": 1,
     "found": "the question mark of “Onom. ?” had been read as the beginning of the meaning "
              "(440.12); one other entry had the same fault (602.11); both corrected"},
    {"seed": "sen-bengali-2026-12-31-c", "size": 20, "material_errors": 2,
     "found": "a word that Sen only compares had been put before his “Cf.” (259.1), and the date "
              "“late 18c” had been read as two (701.1); a search of the whole book found some 80 "
              "more statements that had lost a word and 100 variant readings that had been left "
              "out; all were restored"},
    {"seed": "sen-bengali-2026-12-31-d", "size": 20, "material_errors": 1,
     "found": "the sign “<” had not been read in “(<kṛta)” (721.3); a search by shape through "
              "every printed line found about 190 lost “<” and “>” signs, some 110 of them in "
              "statements that are kept here; those were restored"},
    {"seed": "sen-bengali-2026-12-31-e", "size": 20, "material_errors": 1,
     "found": "a variant reading had been left out (840.15); the opening statement of every entry "
              "was then compared with this table, and 32 more variants, 57 statements and 29 "
              "citations of texts that had been left out were added"},
    {"seed": "sen-bengali-2026-12-31-f", "size": 20, "material_errors": 1,
     "found": "a reference of two words had lost the second one (945.7); all references, words "
              "formed with a suffix, fractions and citations were then compared with the print: "
              "about 120 references, 50 word formations, 5 fractions and 80 citations were "
              "completed"},
    {"seed": "sen-bengali-2026-12-31-g", "size": 20, "material_errors": 1,
     "found": "the second of two source words was lost because the “or” between them had been read "
              "as bold (466.15); a search of the whole book found two more (24.11, 920.1); all "
              "three were restored.  Some 700 links to Turner's dictionary were then added for "
              "etyma that stand inside one of its entries or differ from the headword in spelling "
              "only"},
    {"seed": "sen-bengali-2026-12-31-h", "size": 20, "material_errors": 2,
     "found": "the ʾ of a Persian word inside a compound had been read as l (459.10: dāʾi), and a "
              "closing remark had been left out (531.8); all 595 Persian and Arabic words that "
              "stand in compounds or comparisons were then looked up in Steingass and the 80 "
              "doubtful ones compared with the print (12 corrected), and the closing remarks of all "
              "entries were compared with this table (5 added)"},
]

VOWEL = "aāiīuūeoãẽĩõũ"
CONSONANT = "kgṅcjñṭḍṇtdnpbmyrlvwśṣshṛḥṃ"

#: the abbreviations of the book (p. vii) that occur in the etymologies, written out; words that are
#: always capitalised here are names of languages
ABBREVIATIONS = {
    "td": "tadbhava", "ts": "tatsama", "sts": "semi-tatsama", "fr": "from", "el": "element",
    "sec": "second", "lit": "literally", "skt": "Sanskrit", "ava": "Avahaṭṭha",
    "apa": "Apabhraṃśa", "buddh": "Buddhist Sanskrit", "nb": "New Bengali",
    "mb": "Middle Bengali", "ob": "Old Bengali", "perso-arab": "Perso-Arabic", "arab": "Arabic",
    "pers": "Persian", "portu": "Portuguese", "turk": "Turkish", "eng": "English",
    "guj": "Gujarati", "gyp": "Romani", "abbr": "abbreviation", "abl": "ablative",
    "acc": "accusative", "acc.-dat": "accusative-dative", "act": "active", "adj": "adjective",
    "adv": "adverb", "agen": "agentive", "anto": "antonym", "aor": "aorist", "bahu": "bahuvrīhi",
    "card": "cardinal", "caus": "causative", "cer": "cerebralization", "cere": "cerebralization",
    "comp": "compound", "cond": "conditional", "conj": "conjunctive", "contam": "contamination",
    "corr": "correlative", "dat": "dative", "demons": "demonstrative", "denom": "denominative",
    "dial": "dialectal", "dim": "diminutive", "dimin": "diminutive", "emph": "emphatic",
    "euph": "euphonic", "ext": "extension", "fm": "feminine", "fut": "future", "gem": "geminate",
    "gen": "genitive", "ger": "gerund", "haplo": "haplology", "hon": "honorific",
    "imp": "imperative", "imper": "imperative", "infl": "influence", "ins": "instrumental",
    "ins-agent": "instrumental-agentive", "ins-loc": "instrumental-locative", "loc": "locative",
    "msc": "masculine", "neg": "negative", "nom": "nominative", "nt": "neuter", "obl": "oblique",
    "onom": "onomatopoeic", "ord": "ordinal", "part": "participle", "pass": "passive",
    "periphr": "periphrastic", "pl": "plural", "pleon": "pleonastic", "postpo": "postposition",
    "pref": "prefix", "prepo": "preposition", "pres": "present", "pret": "preterite",
    "pron": "pronoun", "proth": "prothetic", "pt": "past", "ptc": "participle",
    "recipro": "reciprocal", "reflex": "reflexive", "sg": "singular", "spont": "spontaneous",
    "syll": "syllabic", "tech": "technical", "term": "termination", "upa": "upapada",
    "v": "see", "var": "variant", "vb": "verb", "abs": "abstract", "arch": "archaic",
    "assam": "Assamese", "avaha": "Avahaṭṭha", "cerebr": "cerebralization",
    "epen": "epenthesis", "hyper": "hypersanskritism", "iir": "Indo-Iranian",
    "inscr": "inscription", "intrans": "intransitive", "masc": "masculine",
    "nasal": "nasalization", "pejor": "pejorative", "perf": "perfect", "poss": "possessive",
    "sabda": "Śabda", "synon": "synonym", "tauto": "tautology", "trans": "transitive",
    "ved": "Vedic", "voc": "vocative", "vocal": "vocalization", "abbrev": "abbreviation",
    "acc-dat": "accusative-dative", "budh": "Buddhist", "cont": "continuous",
    "defin": "definitive", "dissyl": "dissyllabic", "gen-loc": "genitive-locative",
    "gk": "Greek", "insc": "inscription", "nonetym": "non-etymological",
    "onomato": "onomatopoeic", "port": "Portuguese", "pronom": "pronominal", "syn": "synonym",
}
#: the same words, which Sen sometimes leaves without the full stop
UNDOTTED = (r"[Ff]r|[Tt]d|[Ss]ts|[Tt]s|Skt|Ava|[Oo]nom|NB|MB|OB|Perso-Arab|Portu|[Dd]enom"
            r"|(?:el|pl|sg|fm|adj|dial)(?=[,;)]| td)")
STRATA = {"td", "ts", "sts"}
LANGUAGE_NAMES = r"(?:MIA|OIA|NIA|IE|RV|Pali|Skt|Ava|Apa|Buddh|Gyp|Oriya|NB)\b"
PERSON = {"1": "first", "2": "second", "3": "third"}
CONTINUED = {"el", "sec", "fr", "lit", "v"}  # never the end of a sentence
ENGLISH = {"or", "new", "late", "from", "for", "first", "second", "also", "with", "after", "and",
           "elliptic", "metrical", "but", "through", "as", "in", "influenced", "probably"}


def expand(text: str) -> str:
    """Sen's statement with his abbreviations written out; quoted meanings stay as they are."""
    text = re.sub(r"\b([Ff]m|[Vv]ar|[Dd]imin|[Cc]f)(?= (?:of|fr|from|[A-Z]))", r"\1.", text)
    text = text.replace("Buddh. (Tantric) Skt", "Buddhist (Tantric) Skt")
    text = text.replace("vb. n.", "verbal noun").replace("sg. m.", "sg. msc.")
    text = re.sub(r"\babstract n\.", "abstract noun", text)
    text = re.sub(r"\bW\. (?=\d)", "Wolf ", text)
    spans = [match.span() for match in re.finditer(r"‘[^‘’]*’", text)]

    def write_out(match: re.Match) -> str:
        if any(start < match.start() < end for start, end in spans):
            return match[0]
        word = match[1] or match[2]
        key, rest = word.lower(), text[match.end():]
        if key not in ABBREVIATIONS:
            return match[0]
        full = ABBREVIATIONS[key]
        if key == "pers" and (re.match(r" ?(?:[123]|sg\.|pl\.)", rest)
                              or re.search(r"(?:\b[123]|[Ss]ec\.) $", text[:match.start()])):
            return "person"
        if word[0].isupper():
            full = full[0].upper() + full[1:]
        token = re.match(r" (\S+)", rest)
        if key in STRATA and word[0].isupper() and token and is_etymon(token[1]):
            return full + ":"
        new_sentence = not rest or re.match(r" (?=[A-ZĀĪŪŚ\[])", rest)
        return full + "." * bool(match[1] and new_sentence and key not in CONTINUED)

    dotted = r"(Acc\.-dat|[A-Za-z]+(?:-[A-Za-z]+)?)\.(?!\w)"
    text = re.sub(rf"(?<![\w‘’*.-])(?:{dotted}|({UNDOTTED})(?![\w.-]))", write_out, text)
    text = re.sub(r"\b(?:([123]) person|person ([123]))\b",
                  lambda match: PERSON[match[1] or match[2]] + " person", text)
    text = re.sub(r"\b((?:preterite|present|future|imperative)"
                  r"(?: passive| imperative| continuous)?) ([123])"
                  r"(?=[ .,;)]|$)", lambda match: f"{match[1]} {PERSON[match[2]]} person", text,
                  flags=re.I)
    text = re.sub(r"\b([Nn]ew|[Bb]ack) form\b", r"\1 formation", text)
    text = re.sub(r"(formation|nasalization)\.(?= from|,)", r"\1", text)
    text = re.sub(r"formation\. (?=[a-z])", "formation, ", text)
    text = re.sub(r"(?<=[\w)])\. \((?=from|cf\.|plural|through|with|like)", " (", text)
    text = re.sub(r"(?<=[a-z’])\.\)", ")", text)
    return re.sub(r"(tatsama|tadbhava)\+(?=[st])", r"\1 + ", text, flags=re.I)


def is_etymon(token: str) -> bool:
    bare = token.strip(".,;:()").lower()
    if re.match(LANGUAGE_NAMES, token):
        return True
    return bool(re.match(r"[*a-zāīūṛśṣ-]", token)) and not (
        bare in ENGLISH or bare in ABBREVIATIONS and token[-1] in ".,;"
        or bare in {"fr", "td", "sts"})


# ---- spellings

def vocalic(form: str) -> str:
    """Sen's ṛ is the vowel of Sanskrit words (kṛttā) and the flap of Bengali ones (kaṛā).

    It is a vowel where no vowel stands beside it; that one is written r̥ here.
    """
    letters = [(index, char) for index, char in enumerate(form) if char not in "()"]
    out = list(form)
    for position, (index, char) in enumerate(letters):
        before = letters[position - 1][1] if position else " "
        after = letters[position + 1][1] if position + 1 < len(letters) else ""
        if char == "ṛ" and before in CONSONANT + " -+" and (not after or after not in VOWEL):
            out[index] = "r̥"
    return "".join(out)


def spellings(forms: str) -> list[str]:
    """The headword and its alternates, the first one in full.

    A medial sound in brackets marks another form of the word (ha(y)a: haya or haa), so the short
    form is added; a final one ((a) in akāl(a)) was lost only after the period of the dictionary.
    """
    out: dict[str, str] = {}
    for form in map(vocalic, forms.split("; ")):
        short = re.sub(r"\([^()]*\)(?=[^\W\d_])", "", form)
        if re.search(r"[kgcjṭḍtdpbṛ]\([aiu]\)h", form):  # ek(a)hārā: "ekhārā" would read as kh
            short = form
        for spelling in (form, short):
            out.setdefault(re.sub(r"[()]", "", spelling), spelling)
    return list(out.values())


# ---- meanings

#: how a statement begins that defines a word by its grammar ("Caus. of kara-")
GRAMMAR = re.compile(
    r"(?:\(i+\) )?(?:Causative|Feminine|Preterite|Locative|Genitive|Instrumental|Conjunctive|"
    r"Denominative|Imperative|Present|Future|Passive|Plural|Second person|Accusative|Variant of|"
    r"Verb echoing|Honorific form|Isolated form|Later form|Aphetic form|Used as|"
    r"From [^ ]+, locative)", re.I)


def statement(etymology: str) -> str:
    """The first statement of the etymology if it says what the word is: "causative of kara-"."""
    match = re.match(r"(.*?[^.])(?:(?<=’)\.|\.(?= [A-ZĀ(\[]|$)|$)",
                     expand(etymology).replace(".’", "’."))
    if not match or not GRAMMAR.match(match[1]) or not re.search(
            r"\b(?:of|for|from|as|echoing|and) |stem$|ending$", match[1], re.I):
        return ""
    text = re.sub(r"[\[\]]", "", match[1])
    return text if text.startswith("(") else text[0].lower() + text[1:]


def meaning(record: dict, records: dict) -> tuple[str, str]:
    """(gloss, record that it is taken from) — an entry "v. x" has the meaning of x."""
    seen, source = set(), record
    while not source["Gloss"] and source["Variant_Of"] and source["Record"] not in seen:
        seen.add(source["Record"])
        source = records[source["Variant_Of"]]
    gloss = source["Gloss"] or statement(record["Etymology"]) or statement(source["Etymology"])
    if "(i" not in record["Etymology"]:  # the numbers of the senses are only needed there
        gloss = re.sub(r"(?:^|(?<=[;:,] )|(?<= ))\((?:i{1,3}|iv|vi{0,3})\) ", "", gloss)
    return gloss, source["Record"] if gloss and source is not record else ""


# ---- word classes and other labels

LABEL_TAGS = {"Onom": "onomatopoeia", "Dial": "dialectal", "Bahu": "compound",
              "Recipro": "reciprocal", "Fm": "f", "Adj": "adj", "Archaic": "archaic",
              "Arch": "archaic", "Postpo": "postp", "Adv": "adv", "Dimin": "diminutive",
              "Pejor": "pejorative", "Abusive": "pejorative", "Prefix": "prefix"}
#: what Sen says of a word in its etymology or meaning
ETYMOLOGY_TAGS = [
    ("caus", r"(?:^|[.;,] )(?:\(i+\) )?Caus\b(?! in form)"),
    ("denom", r"\b[Dd]enom\b"),
    ("f", r"^(?:\(i+\) )?(?:Fm|Double fm|New form\. [Ff]m|Sts\. [Ff]m)\b"),
    ("onomatopoeia", r"(?:^|[.;] )(?:\(i+\) )?[Oo]nom\b(?!\. base)"),
    ("echo", r"\becho(?:ing|-word| word| or tag)?\b(?! of)"),
    ("reciprocal", r"\bRecipro"),
    ("compound", r"\b(?:[Ff]irst|[Ss]ec\.|[Ss]econd) el\b(?!\. emph)|\bBahu\b|(?<!not )\bcomp\."),
    ("diminutive", r"^Dimin"),
    ("adj", r"^(?:Td\. |Sts\. |Ts\. )?Adj\b(?! gen)"),
]
MEANING_TAGS = [
    ("pron", r"(?:demonstrative|interrogative|relative|indefinite|reflexive|person) pronoun\b"),
    ("postp", r"\bpostposition"),
    ("prefix", r"\bprefix\b(?! )|\b(?:[Nn]egative|[Pp]leonastic|[Pp]rothetic) prefix\b"),
    ("adj", r"\(adjective\)"),
    ("echo", r"^echo (?:word|verb)\b"),
    ("proper-noun", r"\b(?:[Pp]ersonal|[Pp]lace) name\b|"
                    r"\b[Nn]ame of (?:an?|the|one of the|some|another)? ?(?:\w+ ){0,3}"
                    r"(?:river|rivulet|village|town|place|country|deity|goddess|poet|poets|writer|"
                    r"author|fisherman|hero|heroine|guru|follower|Yogi|maid|woman|person)\b|"
                    r"\b[Nn]ame of (?:Manasā|Lakṣmī|Viṣṇu|Candī|Caṇḍī|Kṛṣṇa|Śiva|Rādhā)"),
    ("uncertain", r"(?<!where)\?"),
]
SUFFIX = r"[Ss]uffix|\baffix|[Tt]erminal|[Tt]ermination|\bending\b"
FOREIGN = (r"(?:Fr |From )?(?:Perso-Arab|Turko-Pers|Pers|Arab|Portu|Eng|English|Hindi|Turk|French|"
           r"Oriya|Assamese|Chinese|Malay|Dutch|Tibetan|Marathi|Maithili|Burmese|Malayalam)\b")
NOUNS_IN_HYPHEN = {"892.13"}  # sujja- 'the sun', the only stem in a hyphen that is not a verb


def tags(record: dict, forms: list[str], gloss: str, borrowed: bool) -> str:
    etymology = re.sub(r"\[Main entry:.*", "", record["Etymology"])
    plain = re.sub(r"‘[^‘’]*’", "", etymology)
    out = []
    if forms[0].startswith("-") or forms[0].startswith("+") and re.search(SUFFIX, gloss):
        out.append("suffix")
    elif forms[0].endswith("-") and record["Record"] not in NOUNS_IN_HYPHEN or re.match(
            r"(?:\(i\) )?to (?!the |anyone|me$|thee|and )[a-z]", gloss):
        out.append("verb")
    out += [tag for tag, pattern in ETYMOLOGY_TAGS if re.search(pattern, plain)
            and (tag not in {"caus", "denom"} or "verb" in out)]
    out += [tag for tag, pattern in MEANING_TAGS if re.search(pattern, gloss)
            and not (tag in {"pron", "postp", "prefix"} and "suffix" in out)]
    out += [LABEL_TAGS[label] for label in record["Labels"].split("; ") if label in LABEL_TAGS]
    if " " in forms[0].strip("+- "):
        out.append("multiword-expression")
    learned = re.match(r"(?:Lit\. [^.]*\. )?(?:\(i\) )?(?:Ts|Sts)\b(?!, td)", etymology)
    if borrowed or re.match(FOREIGN, etymology) or (
            learned and not re.search(r"\([iv]+\) [Tt]d\b", etymology)):
        out.append("loanword")
    return " ".join(dict.fromkeys(out))


# ---- links

def table(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class Dictionary:
    """The printed entries, the period of each text, and which rows an entry gives."""

    def __init__(self) -> None:
        self.records = {row["Record"]: row for row in table("records.csv")}
        self.stages = {row["Siglum"]: row["Stage"] for row in table("texts.csv")}
        self.sigla = sorted(self.stages, key=len, reverse=True)
        self.cited = {key: self.periods(row) for key, row in self.records.items()}

    def periods(self, record: dict) -> dict[str, list[str]]:
        """The references of an entry by the period of the text: Old Bengali or Middle Bengali."""
        out: dict[str, list[str]] = {}
        for source in filter(None, record["Sources"].split("; ")):
            siglum = next(name for name in self.sigla
                          if source == name or source.startswith(name + " "))
            out.setdefault(self.stages[siglum] or "MB", []).append(source)
        return {stage: out[stage] for stage in ("MB", "OB") if stage in out}

    def languages(self, key: str, seen: tuple = ()) -> list[str]:
        """The periods an entry is cited from; without a source, that of the entry it refers to."""
        if self.cited[key]:
            return list(self.cited[key])
        record = self.records[key]
        target = record["Variant_Of"] or record["Derived_From"]
        if target and target not in seen:
            return self.languages(target, seen + (key,))[:1]
        return ["MB"]

    def row_key(self, key: str, language: str) -> str:
        """The row of an entry in one language, or "" when it has none."""
        languages = self.languages(key)
        if language not in languages:
            return ""
        return f"{KEY}:{key}" + (f":{language}" if languages.index(language) else "")

    def variant_of(self, key: str) -> list[str]:
        """The entries that "v. x" leads to, one after the other."""
        chain = []
        while (key := self.records[key]["Variant_Of"]) and key not in chain:
            chain.append(key)
        return chain

    def etymon(self, key: str) -> tuple[str, str]:
        """CDIAL number and relation of an entry, or of the first entry it leads to that has one."""
        for record in (self.records[k] for k in [key, *self.variant_of(key)]):
            if record["CDIAL"]:
                return record["CDIAL"], record["CDIAL_Relation"]
        return "", ""


HOMOGRAPHS = {("Pers", "bār"), ("Pers", "mūrcha")}  # two words each, told apart by the meaning


def donor_key(record: dict) -> str:
    language, word = record["Donor_Language"], record["Donor_Form"]
    key = f"{KEY}:donor:{language}:{word.replace(' ', '_')}"
    if (language, word) in HOMOGRAPHS:
        key += ":" + re.match(r"(?:an? )?(\w+)", record["Donor_Gloss"])[1]
    return key


def links(book: Dictionary, record: dict, language: str) -> tuple[dict, list[str]]:
    """The link columns of an entry's row and a short account of them for the audit table.

    A row gets one origin, because the build reads a second one as a rival etymology. An entry with
    an etymon of its own that refers to another ("v. x") or derives from it ("Caus. of x") says so
    in the notes and the etymology.
    """
    out, account = {}, []
    chain = book.variant_of(record["Record"])
    linked = [key for key in chain if book.row_key(key, language)]
    origin = record
    if linked and record["CDIAL"] and book.etymon(record["Record"]) != book.etymon(linked[-1]):
        linked = []
    if linked:  # the last entry of the chain that has a row in this language
        out["Variant_Of_Key"] = book.row_key(linked[-1], language)
        account.append(f"variant of {linked[-1]}")
    elif chain and not record["CDIAL"] and not record["Donor_Form"]:
        origin = book.records[chain[-1]]
    if origin["CDIAL"] and origin["CDIAL_Relation"] == "reflex":
        out["Parameter_ID"] = origin["CDIAL"]
        account.append(f"reflex of CDIAL {origin['CDIAL']}")
    elif origin["CDIAL"]:
        out["Borrowed_From_Key"] = f"id:{origin['CDIAL']}"
        account.append(f"borrowed from CDIAL {origin['CDIAL']}")
    elif origin["Donor_Form"]:
        out["Borrowed_From_Key"] = donor_key(origin)
        account.append(f"borrowed from {origin['Donor_Language']} {origin['Donor_Form']}")
    if record["Derived_From"] and not out:
        base = record["Derived_From"]
        parent = book.row_key(base, language) or language == "MB" and book.row_key(base, "OB")
        if parent:
            out["Derivation_Parent_Keys"] = parent
            account.append(f"derived from {base}")
    if "Borrowed_From_Key" in out:  # the build keeps one of the two
        out.pop("Variant_Of_Key", None)
    return out, account


# ---- rows

def notes(record: dict, cited: list[str]) -> str:
    """Residual editorial information: the texts cited, cross-references, remarks on the print."""
    see = [ref for ref in record["See"].split("; ") if ref and not ref.startswith("= ")]
    same = [ref[2:] for ref in record["See"].split("; ") if ref.startswith("= ")]
    parts = [f"Cited from {'; '.join(cited)}." if cited else "",
             f"See {', '.join(see)}." if see else "",
             f"Same as {', '.join(same)}." if same else ""]
    if record["Note"]:
        note = record["Note"][0].upper() + record["Note"][1:].rstrip(".")
        parts.append(note + "." * (note[-1] not in "?!"))
    return re.sub(r"\.\.(?= |$)", ".", " ".join(filter(None, parts)))


def build(book: Dictionary) -> tuple[list[dict], list[dict]]:
    forms, audit, donors = [], [], {}
    for key, record in book.records.items():
        entry = dict.fromkeys(AUDIT_FIELDS, "") | {
            "Record": key, "Page": record["Page"], "Headword": record["Headword"]}
        audit.append(entry)
        if record["Merged_Into"]:
            entry["Status"] = ("dropped_repetition" if record["Merged_Into"] == "dropped"
                               else "merged_into_main_entry")
            entry["Link"] = record["Merged_Into"].replace("dropped", "")
            continue
        gloss, taken_from = meaning(record, book.records)
        words = spellings(record["Forms"])
        locator = ", ".join(filter(None, [record["Page"], record["Addenda_Page"]]))
        languages = book.languages(key)
        for language in languages:
            own_key = book.row_key(key, language)
            link, account = links(book, record, language)
            borrowed = "Borrowed_From_Key" in link
            row = dict.fromkeys(FORM_FIELDS, "") | {
                "Language_ID": language, "Form": words[0], "Gloss": gloss,
                "Notes": notes(record, book.cited[key].get(language, [])),
                "Source": f"{KEY}[p. {locator}]", "Etymology": expand(record["Etymology"]),
                "Entry_Key": own_key, "Tags": tags(record, words, gloss, borrowed)} | link
            forms.append(row)
            for number, word in enumerate(words[1:], 2):
                forms.append(row | {
                    "Parameter_ID": "", "Form": word, "Notes": "", "Etymology": "",
                    "Entry_Key": f"{own_key}:v{number}", "Variant_Of_Key": own_key,
                    "Borrowed_From_Key": "", "Derivation_Parent_Keys": ""})
            entry["Entry_Keys"] = " ".join(filter(None, [entry["Entry_Keys"], own_key]))
            entry["Link"] = "; ".join(dict.fromkeys(
                filter(None, entry["Link"].split("; ") + account)))
            entry["Tags"] = row["Tags"]
        if record["Donor_Form"]:
            donors.setdefault(donor_key(record), []).append(record)
        entry.update(Status="installed" if gloss else "installed_no_gloss", Gloss_From=taken_from,
                     Languages=" ".join(languages), Link_Basis=record["CDIAL_Basis"],
                     Candidates=record["CDIAL_Candidates"])
    for key, borrowers in donors.items():
        first = borrowers[0]
        glosses = dict.fromkeys(row["Donor_Gloss"] for row in borrowers if row["Donor_Gloss"])
        label = ", labelled Perso-Arabic" * all(
            "Perso-Arab" in row["Etymology"] for row in borrowers)
        forms.append(dict.fromkeys(FORM_FIELDS, "") | {
            "Language_ID": first["Donor_Language"], "Form": first["Donor_Form"],
            "Gloss": "; ".join(glosses), "Source": f"{KEY}[p. {first['Page']}]",
            "Etymology": f"Donor cited by Sen{label}.", "Entry_Key": key})
    return forms, audit


# ---- outputs

def seeded_sample(audit: list[dict]) -> list[dict]:
    pool = [row for row in audit if row["Status"].startswith("installed")]
    return sorted(pool, key=lambda row: hashlib.sha256(
        f"{SAMPLE_SEED}:{row['Record']}".encode()).hexdigest())[:SAMPLE_SIZE]


def summary(forms: list[dict], audit: list[dict]) -> dict:
    bengali = [form for form in forms if ":donor:" not in form["Entry_Key"]]
    return {
        "printed_entries": len(audit),
        "audit_statuses": dict(sorted(Counter(row["Status"] for row in audit).items())),
        "form_count": len(forms),
        "headword_rows": sum(1 for form in bengali if not re.search(r":v\d+$", form["Entry_Key"])),
        "spelling_rows": sum(1 for form in bengali if re.search(r":v\d+$", form["Entry_Key"])),
        "donor_rows": len(forms) - len(bengali),
        "rows_by_language": dict(Counter(form["Language_ID"] for form in forms).most_common()),
        "links": {
            "reflex_of_cdial": sum(1 for form in forms if form["Parameter_ID"]),
            "borrowed_from_cdial": sum(1 for form in forms
                                       if form["Borrowed_From_Key"].startswith("id:")),
            "borrowed_from_donor": sum(1 for form in forms
                                       if ":donor:" in form["Borrowed_From_Key"]),
            "variant_of_another_entry": sum(1 for form in bengali if form["Variant_Of_Key"]
                                            and not re.search(r":v\d+$", form["Entry_Key"])),
            "derived_from_another_entry": sum(1 for form in bengali
                                              if form["Derivation_Parent_Keys"]),
        },
        "link_bases": dict(Counter(row["Link_Basis"] for row in audit
                                   if row["Link_Basis"]).most_common()),
        "unlinked_with_candidates": sum(1 for row in audit if row["Candidates"]),
        "tags": dict(Counter(tag for form in forms for tag in form["Tags"].split()).most_common()),
    }


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n",
                                extrasaction="ignore")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def write_sample(sample: list[dict], forms: list[dict]) -> None:
    review = HERE / "sample-review.csv"
    verdicts = {row["Record"]: row for row in table(review.name)} if review.exists() else {}
    rows = []
    for row in sample:
        own = [form for form in forms
               if form["Entry_Key"].split(":v")[0] in row["Entry_Keys"].split()]
        rows.append({
            "Record": row["Record"], "Page": row["Page"], "Headword": row["Headword"],
            "Rows": " || ".join(f"{form['Language_ID']} {form['Form']} ‘{form['Gloss']}’"
                                for form in own),
            "Etymology": own[0]["Etymology"], "Notes": " || ".join(
                form["Notes"] for form in own if form["Notes"]),
            "Link": row["Link"], "Tags": own[0]["Tags"],
            "Material_Error": verdicts.get(row["Record"], {}).get("Material_Error", "unreviewed"),
            "Review_Note": verdicts.get(row["Record"], {}).get("Review_Note", "")})
    write_csv(HERE / "sample.csv", list(rows[0]), rows)


def write_manifest(stats: dict, sample: list[dict]) -> None:
    manifest = {
        "source_id": KEY,
        "bibliography": ("Sen, Sukumar. 1971. An Etymological Dictionary of Bengali: "
                         "c. 1000–1800 A.D. 2 vols. Calcutta: Eastern Publishers."),
        "edition": "first edition, read by OCR from two scans of different copies",
        "scans": SCANS,
        "licence": "in copyright, © 1971 Subhadra Kumar Sen",
        "redistributed": ("lexical facts only: headword, short meaning, etymon, cross-references "
                          "and sigla; no quotations, translations or page text"),
        "scope": {
            "included": "pp. 1–940 and the Addenda et Corrigenda, pp. 941–968",
            "excluded": ["the quotations from the texts and their English translations",
                         "compounds and inflected forms quoted inside an entry",
                         "two entries of the Addenda that repeat another"],
        },
        "counts": stats,
        "seeded_sample": {"seed": SAMPLE_SEED, "size": len(sample),
                          "material_errors": sum(row["Material_Error"] == "yes"
                                                 for row in table("sample-review.csv")
                                                 if row["Record"] in {r["Record"] for r in sample}),
                          "records": [row["Record"] for row in sample]},
        "seeded_sample_history": SAMPLE_HISTORY,
        "outputs": {"forms": str(FORM_OUTPUT.relative_to(ROOT)),
                    "audit": str((HERE / "audit.csv").relative_to(ROOT)),
                    "sample": str((HERE / "sample.csv").relative_to(ROOT))},
    }
    (HERE / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the outputs")
    args = parser.parse_args()
    forms, audit = build(Dictionary())
    stats = summary(forms, audit)
    if args.install:
        write_csv(FORM_OUTPUT, FORM_FIELDS, forms, header=False)
        write_csv(HERE / "audit.csv", AUDIT_FIELDS, audit)
        sample = seeded_sample(audit)
        write_sample(sample, forms)
        write_manifest(stats, sample)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
