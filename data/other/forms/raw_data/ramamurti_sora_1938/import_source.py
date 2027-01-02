#!/usr/bin/env python3
"""Install Ramamurti, *Sora-English Dictionary* (Madras: Government Press, 1938).

``records.csv`` is the dictionary as a table: one line to a printed entry, and one to each compound or derived word that
the book lists inside an entry ("003-10.1" stands inside "003-10").  Its words keep the letters of the book; the README
says how they were read and checked.  ``plants.csv`` has the Latin names of appendix III, and ``neighbours.csv`` the
words of Gutob, Gorum and Remo that the book compares, in its entries and in a table of its preface: G. V. Sitapati had
collected them.  ``readings.csv``, ``remarks.csv`` and ``links.csv`` have what a rule would read wrongly, and
``parts.csv`` says of what words a compound or a derived word is made where the book does not say it.

    python3 data/other/forms/raw_data/ramamurti_sora_1938/import_source.py --install
"""

from __future__ import annotations

import csv
import difflib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, nfc, row, sha256  # noqa: E402

STEM = "20270101-ramamurti-sora"
SOURCE = "RSED"  # the siglum under which Rau 2019 cites it
PREFIX = "ramamurti1938sora"
LANGUAGE = "so"
NEIGHBOURS = {"gu": "Gutob", "go": "Gorum", "re": "Remo"}  # Gorum is the book's Pareng
SEED = 1938
TREE = "184-18"  # 'ne:b-ən ‘tree’, the second part of most plant names
RING = "\u0325"
VOWEL = "aeiouəʊɪüö"
LETTER = rf"[a-zəŋɲʊɪɟüöãẽḷṭḍṇ{RING}ˀ':·\u0308\u0303()-]"
WORD = rf"(?:√ ?)?-?{LETTER}+"

LABELS = (  # what the book's grammatical labels say, as tags of Jambu
    (r"\bv\.? ?t\.", "verb tr"), (r"\bv\.? ?i\.", "verb intr"), (r"\bv\.(?! ?[tin]\.)|\bverb\b", "verb"),
    (r"\bv\. ?n\.", "noun"), (r"\bimpl\.|\bimpersonal", "impersonal"), (r"\brefl\.?|\breflexive", "refl"),
    (r"(?<![a-z] )(?<![.\w])n\.", "noun"), (r"\badj\.", "adj"), (r"\badv\.", "adv"), (r"\bonom\.", "onomatopoeia"),
    (r"\bint\.(?! ?(?:pr|or|and))|\bexcla?m?\.", "interj"), (r"\bint(?:er)?\.? (?=pr|or|and)|\binter\.", "interr"),
    (r"\brela?t?\.", "relative"), (r"\bdem(?:on)?\.", "demonstrative"), (r"\bindef\.", "indef"),
    (r"\bpr(?:on)?\.|\bpronom\.", "pron"), (r"\bconj\. part", "conjunctive-participle"), (r"\bconj\.(?! part)", "conj"),
    (r"\bparticle\b", "part"), (r"\bsuf(?:\.|fix)", "suffix"), (r"\bpref(?:\.|ix)", "prefix"), (r"\binfixed\b", "infix"),
    (r"\bnum(?:\.|eral)", "num"), (r"\bpl(?:u?\.)", "pl"), (r"\bsing\.", "sg"), (r"\baux\.", "auxiliary"),
    (r"\bcaus(?:\.|ative)", "caus"), (r"\bdenom", "denom"), (r"\bredup", "reduplicated"), (r"\bvoc\.", "voc"),
    (r"\bfem\.", "f"), (r"\bprop\.", "proper-noun"), (r"\b1 p\.", "1pl"), (r"\b2 p\.", "2pl"), (r"\b3 p\.", "3sg"),
    (r"post-position", "postp"),
)
TONGUES = {  # the languages that the remarks name, and the name that Jambu or a reader of today has for them
    **{name: name for name in (
        "Mundari", "Santali", "Birhor", "Ho", "Kharia", "Korwa", "Korku", "Juang", "Asuri", "Turi", "Gutob", "Remo", "Dhangar",
        "Telugu", "Tamil", "Malayalam", "Kui", "Malto", "Kolami", "Kurukh", "Dravidian", "Oriya", "Hindi", "Hindustani", "Urdu",
        "Marathi", "Bengali", "Assamese", "Bihari", "Maithili", "Malwi", "Marwari", "Gujarati", "Rajasthani", "Nimadi", "Bhil",
        "Bhili", "Rewakanta", "Sanskrit", "Pali", "Prakrit", "Aryan", "Persian", "Arabic", "English", "Portuguese", "French", "Latin",
        "Magyar", "Japanese", "Chinese", "Khasi", "Mon", "Khmer", "Bahnar", "Stieng", "Palaung", "Semang", "Sakei", "Besisi", "Pangan",
        "Jakun", "Orang", "Serting", "Seru", "Kaseng", "Anam", "Nicobarese", "Nancowry", "Malay", "Javanese", "Indonesian", "Sumatra",
        "Lampong", "Sanginese", "Mentaway", "Mesaretese", "Guang", "Burmese", "Shan", "Siamese", "Tibetan", "Garhwal", "Byangsi", "Kanawari", "Garo",
        "Kachari", "Mikir", "Lalung", "Kabui", "Singpho", "Manipuri", "Meithei", "Khami", "Tintekiya", "Kuki", "Kuki-Chin", "Central Chin",
        "Southern Chin", "Rangkhol", "Tangkhul", "North Assam", "Vedda", "Nahali", "Kharwar")},
    "Kurku": "Korku", "Kurki": "Korku", "Mahle": "Mahali", "Āsuri": "Asuri", "Asur": "Asuri", "Dhangari": "Dhangar", "Sant.": "Santali",
    "Gadaba": "Gutob", "Guto:b": "Gutob", "Pareng": "Gorum", "Pareŋ": "Gorum", "Naba:li": "Nahali", "Kharwa": "Kharwar", "Khond": "Kui",
    "Kuruk": "Kurukh", "Tel.": "Telugu", "Kanarese": "Kannada", "Canarese": "Kannada", "Cannarese": "Kannada", "Can.": "Kannada",
    "Dravid.": "Dravidian", "Or.": "Oriya", "Hind.": "Hindustani", "Hin.": "Hindi", "H.": "Hindi", "Marat.": "Marathi", "Mar.": "Marathi",
    "Gujarathi": "Gujarati", "Guj.": "Gujarati", "Skt.": "Sanskrit", "Skt": "Sanskrit", "Sans.": "Sanskrit", "Sansk.": "Sanskrit",
    "Prakr̥t": "Prakrit", "Prak.": "Prakrit", "Eng.": "English", "Khassi": "Khasi", "Bahna": "Bahnar", "Stien": "Stieng", "Monkhmer": "Mon-Khmer",
    "Palong": "Palaung", "Palung": "Palaung", "Beisi": "Besisi", "Nicobar": "Nicobarese", "Java": "Javanese", "Gurhwal": "Garhwal",
    "Kanāwri": "Kanawari", "Kukichin": "Kuki-Chin", "Rangkhōl": "Rangkhol",
}
TONGUE = rf"(?:{'|'.join(re.escape(name) for name in sorted(TONGUES, key=len, reverse=True))})(?![a-z])"
WORDS = (  # the abbreviations of the remarks
    (r"\bcontr\. (?:form )?(?:of|for)\b", "contracted form of"), (r"\bcontr\. forms?\b", "contracted form"),
    (r"\bcontr\.", "contracted form"), (r"\bwith (?:the )?(double )?inf\.", r"with the \1infix"), (r"\binf\.", "infix"),
    (r"\bredupl?\.", "reduplicated"), (r"\bcaus\.(?= |$)", "causative"), (r"\bpref\.", "prefix"), (r"\bsuf\.", "suffix"),
    (r"\bcompds?\. verb", "compound verb"), (r"\bcompds\.", "compounds"), (r"\bcomp?d\.", "compound"),
    (r"\bderiv\.(?= |$)", "derived"), (r"\bvar\.", "variant"), (r"\bcf\.", "compare"), (r"\bsyn\.", "synonym"),
    (r"\bopp\.", "opposite"), (r"\blit\.", "literally"), (r"\bonom\.", "onomatopoeic"), (r"\bfem\.", "feminine"),
    (r"\bmas\.", "masculine"), (r"\bexpr\.", "expresses"), (r"\bdemon\.", "demonstrative"), (r"\brefl\.", "reflexive"), (r"\bimpl\.", "impersonal"),
    (r"\bSkt\.?(?= |$|,)", "Sanskrit"), (r"\bTel\.", "Telugu"), (r"\bOr\.(?= |$)", "Oriya"), (r"\bHind?\.", "Hindustani"),
    (r"\bMarat\.", "Marathi"), (r"\bEng\.", "English"), (r"\bSans\.", "Sanskrit"), (r"\bfr\.", "from"),
    (r"\b3 ?(?:rd)? pers?\. sing\.", "third person singular"), (r"\b3rd pers?\.", "third person"), (r"\baux\.", "auxiliary"),
    (r"\bref\.", "reference"), (r"\besp\.", "especially"), (r"\bprob\.", "probably"), (r"\bperh\.", "perhaps"), (r"\bprop\.", "proper"),
    (r"\bthro'", "through"), (r"\btho'", "though"), (r" ?\(?\bq\.v\.\)?,?", ""), (r"\bpers\.", "person"), (r"\bsing\.", "singular"),
    (r"\(fig\.\)", "(figuratively)"), (r"\bfig\.", "figuratively"), (r"\(impl\.\)", "(impersonal)"),
    (r"\bv\.t\.", "transitive"), (r"\bv\.i\.", "intransitive"), (r"\badj\.", "adjective"), (r"\badv\.", "adverb"),
    (r"(?<![\w.])n\.(?= |$)", "noun"), (r"\bv\.(?= |$)", "verb"), (r"\bplu?\.", "plural"), (r"\bwt\.", "weight"),
)


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def split(text: str, mark: str = ";") -> list[str]:
    """Cut at a mark that stands outside brackets and quotation marks."""
    parts, depth, quoted, part = [], 0, 0, ""
    for char in text:
        depth += (char in "([") - (char in ")]" and depth > 0)
        quoted += (char in "‘“") - (char in "’”" and quoted > 0)
        if char == mark and not depth and not quoted:
            parts.append(part.strip())
            part = ""
        else:
            part += char
    return [part for part in (*parts, part.strip()) if part]


def ipa(form: str) -> str:
    """The book's signs for length, stress and the glottal check, in those of the IPA.

    The stroke before a syllable marks the stress; after a vowel at the end of a part (``ti'-``, ``mi'-gur-ən``) it
    stands for the check.
    """
    form = re.sub(rf"(?<=[{VOWEL}])(:?)['’](?=-|$)", r"\1ˀ", form)
    form = re.sub(r"['’](?=-|$)", "", form).replace("'", "ˈ").replace("’", "ˀ")
    form = re.sub(r"[!?,]", "", form)  # the marks of a call, a question and a pause
    return nfc(form.replace(":", "ː").replace("·", "ˑ"))


def exact(form: str) -> str:
    """A word without stress marks and without the hyphens at its ends, to find the entry that a reference means."""
    return re.sub(r"['’!?√ ]", "", form).strip("-")


def loose(form: str) -> str:
    """The same without length, checks, rings and inner hyphens; the letters that the book mixes up count as one."""
    form = unicodedata.normalize("NFD", exact(form))
    form = re.sub(r"[^a-zəŋɲʊɪɟ]", "", form.replace(RING, "").replace("\u0308", ""))
    return form.translate(str.maketrans({"ɟ": "j", "ʊ": "u", "ɪ": "i"}))


def bare(form: str) -> str:
    """The same without the noun suffix -ən or -n."""
    return re.sub(rf"(?:-ən|(?<=[:·])n|(?<=[{VOWEL}:·])-n)$", "", exact(form))


def headwords(cell: str) -> list[tuple[str, tuple[str, ...]]]:
    """The words of an entry with their tags.  ``əm(b)ra:-`` stands for two words, ``tiber-(ga:mle)`` too."""
    found: dict[str, tuple[str, ...]] = {}
    for part in cell.split(" | "):
        tags = ("dialectal",) if part.startswith("(dial.)") else ()
        for form in readings(part.removeprefix("(dial.)").strip()):
            found.setdefault(form, tags)
    return list(found.items())


def readings(form: str) -> list[str]:
    """An optional sound (``əŋ(g)a:l``) is there in the first reading; an optional part (``(ən)``, ``(dəm-)``) is not."""
    match = re.search(r"\(([^()]*)\)", form)
    if not match:
        return [re.sub(r" +-|-{2,}", "-", form).strip()]
    before, inner, after = form[: match.start()], match[1], form[match.end():]
    if not before + after:
        return readings(inner)
    part = "-" in inner or before[-1:] in ("-", "") or after[:1] in ("-", "") and len(inner) > 3
    full = before + inner + after
    short = before + after
    if before.endswith("-") and after.startswith("-"):
        short = before + after[1:]
    found = [*readings(short), *readings(full)] if part else [*readings(full), *readings(short)]
    return list(dict.fromkeys(found))


def words(text: str) -> set[str]:
    """The English words of a meaning that can show that two entries mean the same."""
    text = re.sub(r"\([^()]*\)", " ", text.lower()) + " " + text.lower()
    found = {re.sub(r"(?<=[a-z]{3})(?:ing|ed|es|s)$", "", word) for word in re.findall(r"[a-z]{3,}", text)}
    return found - {"the", "and", "for", "with", "from", "that", "which", "etc", "used", "one", "kind", "expr", "out", "see", "form",
                    "a", "verb", "noun", "not", "are", "his", "her", "its", "somet", "someth", "anyth", "any", "other"}


REFERENCE = re.compile(  # a meaning that only sends the reader to another word, or says nothing
    r"(?:\(\d\) )?(?:var\.|see |tag (?:of|with|in)|same as|contr\.|q\.v\.|\(?in compds?\.?\)?$|used in compds?\.?$|\(?\?\)?$|lit\. )")


class Book:
    """The entries, and the places where a word stands."""

    def __init__(self) -> None:
        readings = {item["Record"]: item["Meaning"] for item in read("readings.csv")}
        self.entries: dict[str, dict] = {}
        for item in read("records.csv"):
            record = item["Record"]
            senses, remarks = [], split(item["Remarks"])
            for sense in split(item["Meaning"]):
                (remarks.insert(0, sense) if REFERENCE.match(sense) else senses.append(sense))
            self.entries[record] = {
                "record": record, "page": int(item["Page"]), "forms": headwords(item["Headwords"]), "label": item["Label"],
                "meaning": "; ".join(senses) or readings.pop(record, ""), "remarks": remarks,
                "main": record.split(".")[0] if "." in record else "", "misprint": item["Misprint"],
                "heads": item["Headwords"],
                "raw": " | ".join(filter(None, (item["Headwords"], item["Label"], item["Meaning"], item["Remarks"]))),
            }
        if readings:
            raise ValueError(f"readings for entries with a meaning: {list(readings)}")
        self.plants = {item["Record"]: item for item in read("plants.csv")}
        self.latin: dict[str, list[str]] = defaultdict(list)  # an entry, or a name of appendix III, and the Latin names
        self.first: dict[str, str] = {}  # a compound, and the plant name of appendix III that is its first part
        for record, plant in self.plants.items():
            name = plant["Latin"] or plant["See"] and self.plants[plant["See"]]["Latin"]
            for place in filter(None, (record, plant["Entry"], *plant["Compounds"].split())):
                if name and name not in self.latin[place]:
                    self.latin[place].append(name)
            self.first.update({compound: record for compound in reversed(plant["Compounds"].split())})
        count = Counter(word for entry in self.entries.values() for word in set(re.findall(r"(?<![\w:·-])[a-z]{2,}(?![\w:·-])", entry["meaning"])))
        self.english = {word for word, number in count.items() if number > 1}  # the words that its meanings are written in
        self.order = {record: number for number, record in enumerate(self.entries)}
        self.places: dict[tuple, list[tuple[str, int]]] = defaultdict(list)
        for record, entry in self.entries.items():
            for number, (form, _) in enumerate(entry["forms"]):
                for level, key in enumerate(keys(form)):
                    if key and (record, number) not in self.places[level, key]:
                        self.places[level, key].append((record, number))

    def find(self, word: str, quoted: str = "", asks: str = "") -> tuple[str, int, str]:
        """The entry that a remark means by a word: its record, which of its words, and how sure the choice is.

        The spelling decides, from the exact one to the loosest; but an entry whose meaning agrees goes before one that
        only looks alike.
        """
        wanted = words(quoted) or words(self.entries[asks]["meaning"] if asks else "")
        fallback = ("", 0, "")
        for level, key in enumerate(keys(word)):
            places: dict[str, int] = {}
            for record, number in self.places.get((level, key), ()):
                if record != asks:
                    places.setdefault(record, number)
            if not places:
                continue
            common = {record: len(wanted & words(self.entries[record]["meaning"])) for record in places}
            best = max(common.values())
            good = [record for record in places if common[record] == best] if best else list(places)
            good.sort(key=lambda record: (not self.entries[record]["meaning"], "." in record, places[record]))
            full = [record for record in good if self.entries[record]["meaning"]]
            sure = "meaning" if best else "only" if len(places) == 1 or len(full) == 1 else "open"
            if best:
                return good[0], places[good[0]], f"{level}{sure}"
            if not fallback[0]:
                fallback = good[0], places[good[0]], f"{level}{sure}"
        return fallback


def keys(form: str) -> tuple[str, ...]:
    """What a word is looked up by, from its exact spelling to the loosest one."""
    return exact(form), bare(form), loose(form), loose(bare(form)), re.sub("^ə", "", loose(bare(form)))


# --- what a remark says -------------------------------------------------------------------------------------------
HEDGE = r"(?:(?P<hedge>(?:prob(?:ably)?|perh(?:aps)?)\.?|\(\?\)|\?) ?)?"
OF = rf"(?P<word>{WORD})(?:(?: or |, | and )(?P<second>{WORD}))?(?:,? ‘(?P<quoted>[^’]*)’)?"
SHAPES = tuple((kind, re.compile(pattern)) for kind, pattern in (
    ("short", rf"^{HEDGE}(?:a |the )?(?:cont(?:r|racted|raction)?\.?|short|abbreviat(?:ed|ion)|substituted?|mispronunciation) ?(?:forms? )?"
              rf"(?:used in compds?\.? )?(?:of|for|instead of) {OF}(?P<rest>.*)$"),
    ("variant", rf"^{HEDGE}(?:dial\. )?(?:var\.? (?:form )?of|same as|for|variant of) {OF}(?P<rest>.*)$"),
    ("cause", rf"^{HEDGE}(?:the )?caus(?:\.|ative)? (?:form )?(?:of|from) {OF}(?P<rest>.*)$"),
    ("negative", rf"^{HEDGE}neg(?:ative)?\.? (?:form )?of {OF}(?P<rest>.*)$"),
    ("reflexive", rf"^{HEDGE}refl(?:exive)?\.? (?:form )?of {OF}(?P<rest>.*)$"),
    ("plural", rf"^{HEDGE}pl(?:ural)?\.? (?:form )?of {OF}(?P<rest>.*)$"),
    ("little", rf"^{HEDGE}dim(?:inutive)?\.? (?:form )?of {OF}(?P<rest>.*)$"),
    ("call", rf"^{HEDGE}voc(?:ative)?\.? (?:case )?of {OF}(?P<rest>.*)$"),
    ("again", rf"^{HEDGE}redupl?(?:icated|ication)?\.? (?:form )?of (?!the ){OF}(?P<rest>.*)$"),
    ("echo", rf"^{HEDGE}(?:used as (?:a )?)?tag(?:-word)?s? (?:of|in|to) {OF}(?P<rest>.*)$"),
    ("base", rf"^{HEDGE}(?:(?:deriv(?:ed|\.)?|formed|participle) )?(?:from|fr\.|of) (?:the (?:root|verb) )?(?!{TONGUE}){OF}(?P<rest>.*)$"),
    ("part", rf"^(?P<part>(?!(?:verb|used|this|it|reduplication|or|rim|only|names|corruption|and|originally|instead|formed|j|ellen) ){WORD}),? "
             rf"(?:is |‘[^’]*’,? )?(?:the |an? )?(?:contr\.?|abbrev(?:\.|iation)|short|contracted)? ?(?:forms? )?"
             rf"(?:used (?:in (?:an? )?compds?\.? )?)?(?:of|for|instead of) {OF}(?P<rest>.*)$"),
))


def closed(text: str) -> str:
    """A text without the bracket that closes one before it."""
    return text.rstrip(")") if text.count(")") > text.count("(") else text


def unwrap(text: str) -> str:
    while re.fullmatch(r"\((?:[^()]|\([^()]*\))*\)", text):
        text = text[1:-1].strip()
    return text


# --- meanings -----------------------------------------------------------------------------------------------------
KIND = (r"(?:v\. ?[tin]\.|v\.(?! ?[tin]\.)|n\.|adj\.(?! (?:suf|form|phr|cl))|adv\.(?! (?:suf|form|phr|cl))|int\.|conj\.|pron?\.|prop\.|impl\.|refl\.|"
        r"caus\.|redup\.|onom\.|pl\.|sing\.|fem\.|mas\.|suf\.(?! of)|rel\.|dem\.|voc\.)")
MARK = re.compile(  # a grammatical label inside a meaning: at the head of a sense, or by itself in brackets
    rf"(?:(?:^|(?<=; )|(?<=\(\d\) ))(?:\(?{KIND}\)?(?: ?[,;&/]? ?(?:and |or )?)?)+(?=[ (‘a-zA-Z]|$))|\((?:{KIND}[ ,&]{{0,2}}(?:and |or )?)+\) ?")
SPEAKS = {"interj", "part", "suffix", "prefix", "infix", "conj"}  # words that "express" something and do not name it


SOME = re.compile(  # a meaning that only says that it is a plant
    r"^(?:the |a |an |one of the )?(?:(?:kind|species|variety|sort|name)s? of )?(?:the )?(?:ordinary |white |wild |common |forest |timber |thorny |flowering |medicinal |"
    r"creeping |five-leaved |chaste |edible |bulbous |exculent |garden |fig )*(?:tree|plant|creeper|shrub|weed|reed|tuber|root|herb|vegetable|grass|millet|pumpkin|gourd)s?\b")
LATIN = re.compile(r"\b[A-Z][a-zæœ]+(?:us|um|[^u]a|is|ia|on|ax|er|es|ix|os|x)\b")


def with_latin(text: str, names: list[str]) -> str:
    """``a kind of tree`` is given as ``a kind of tree (Careya arborea)``; a meaning that tells the plant stays as it is."""
    first, *rest = split(text) or [""]
    names = [name for name in names if name.casefold() not in text.casefold()]
    if not names or "cowhage" in text or LATIN.search(re.sub(r"\b(?:Sora|India)\w*", "", text)) or not SOME.match(first):
        return text
    return "; ".join((f"{first} ({' or '.join(names)})", *rest))


def labels(text: str) -> list[str]:
    return list(dict.fromkeys(tag for pattern, tags in LABELS if re.search(pattern, text) for tag in tags.split()))


def gloss(meaning: str, label: str = "") -> tuple[str, list[str]]:
    """The meaning as Jambu shows it, and the grammatical labels that stood inside it."""
    found = labels(" ".join(match[0] for match in MARK.finditer(meaning)))
    text = MARK.sub("", re.sub(r"^√\S+ |\+ ?-?ən? n\. ", "", meaning))
    text = re.sub(r"\((to|a|an|the)\) ?(?=\w)", r"\1 ", text)
    text = re.sub(r"\bexpr\.? ?(?=‘)", "", text)
    text = re.sub(r"(?:^|(?<=; )|(?<=\) ))expr\. ?", "expresses " if SPEAKS & {*labels(label), *found} else "", text)
    text = re.sub(r"(?<=[a-z,] )expr\.(?= )", "expressing", re.sub(r"^‘([^‘’]*)’$", r"\1", text)).replace("expresses (", "(")
    for pattern, full in WORDS:
        text = re.sub(pattern, full, text)
    text = re.sub(r"\s*;(?:\s*;)+", ";", re.sub(r"\(\s*\)", "", text))
    text = re.sub(r"^\? ", "perhaps ", re.sub(r"\s+", " ", re.sub(r"\s+([,;.)])", r"\1", text)).strip(" ;,."))
    return with_marks(text), found


# --- what the remarks tell about a word ---------------------------------------------------------------------------
AFFIX = {"ab", "an", "al", "ad", "am", "ap", "n", "ən", "ər", "ə", "er", "a", "da", "dəm", "le", "te", "ten", "ge", "loge", "na", "ne", "inf",
         "ba", "ɟi", "əndr", "əngrə", "jar", "jer", "aː", "ai", "i"}
LINK = re.compile(r"^\(?see (?:also )?(?:contr\. forms? |the contr\. |var\. )?")
TALK = re.compile(rf"^(?:cf\.,? |also (?:in )?|(?:prob(?:ably|\.)|perh(?:aps|\.)) |\(\?\) ?|\? ?)*{TONGUE}(?! (?:word|name|term|boɟ|dial|tribe|and the))")
ELSEWHERE = re.compile(rf"(?<![\w-]){TONGUE}|\b(?:cognate|kindred) |languages of (?:this family|the hill tribes)")  # a sentence about other languages
LOAN = re.compile(  # a statement about the origin, be it of the word or of a part of it
    rf"\bloan(?: word|$| from)|\bborrowed\b|\bhybrid\b|^(?:an? )?{TONGUE}(?:(?: and |, | or ){TONGUE})*(?: word\b.*| \?|)$|"
    rf"\b(?:from|fr\.|thro'|through) (?:the |an? |some )?(?:old |central |modern |vulgar )?{TONGUE}")
WHOLE = re.compile(  # the same about the word itself
    rf"^(?:\(?\?\)? ?|(?:perh(?:aps|\.)|prob(?:ably|\.)) )?(?:(?:an? )?(?:official term )?(?:loan|borrowed|from|fr\.|through|thro')\b|(?:an? |the )?{TONGUE})(?! and {TONGUE} use)")
SHOWS = re.compile(r"^(?:\(\d\)[ ,]*)*(?:Ex\.|as in\b|as,? |e\. ?g\.|for example|in (?:the )?(?:sentence|phrase|expression)s?\b|so also\b)")
SORA = re.compile(rf"[əŋɲʊɪɟüˀ·√ːˑ{RING}]|(?<=[a-z]):(?=[a-z-]|$)|^-?[a-z]+-$|^-[a-z]+")


def spoken(text: str) -> str:
    """A remark with its abbreviations written out."""
    for pattern, full in WORDS:
        text = re.sub(pattern, full, text)
    return re.sub(r"\s+", " ", re.sub(r"\s+([,;.)])", r"\1", text)).strip(" ;,")


def tongues(text: str) -> str:
    """A remark about the origin with the names that the languages have today, outside quotation marks."""
    named = "".join(part if part.startswith("‘") else re.sub(rf"(?<![\w-]){TONGUE}", lambda match: TONGUES[match[0]], part)
                    for part in re.split(r"(‘[^’]*’)", text))
    return re.sub(r" \(printed “[^”]*”\)", "", named.replace("Gutob (Gutob)", "Gutob"))


def sora(text: str) -> bool:
    return bool(SORA.search(text.strip("(),.!?‘’;\"")))


def within(part: str, whole: str) -> bool:
    """Whether a word can be a part of another: its sounds stand there in order, but for one that was assimilated."""
    sounds, place, missed = loose(bare(part)), 0, 0
    whole = loose(whole)
    for sound in sounds:
        found = whole.find(sound, place)
        if found < 0:
            missed += 1
        else:
            place = found + 1
    return len(sounds) > 1 and missed <= (len(sounds) > 2)


def alike(one: str, other: str) -> float:
    return max(difflib.SequenceMatcher(None, first, second, autojunk=False).ratio()
               for first in (loose(one), loose(bare(one))) for second in (loose(other), loose(bare(other))))


IDLE = re.compile(  # remarks that say nothing about the word, or only how the book treats it
    r"^(?:\(?\??\)?|adj\.?|adv\.?|n\.?|v\.? ?[ti]?\.?.{0,12}|expr\.?|q\.v\.?|see .*|etc\.?|a?\.? ?(?:compd\.? )?verb of motion|(?:a )?compd\.?(?: verb)?|mas\.|fem\.|"
    r"no meaning is given|a particle|imperative|participle form|this may also be .*|also used (?:as a verb|reflexively.*|figuratively)|used also reflexively|"
    r"used reflexively.*|used also reflexive|used as a .*verb|adj\. \w+|used (?:also )?impersonally.*|(?:also |sometimes |it is sometimes |frequently |generally |optionally |the verb is sometimes )?"
    r"redupl?(?:\.|icated)?|redup(?:lication|\.) ?(?:is )?optional.*|(?:also )?refl\.?.*|such verbal forms .*|it has several variants.*|\(?\d.*|myth\??|"
    r"the caus(?:\.|ative) pref\. .*|caus\. pref\. .*|hence .*|emphatically used|elliptical construction|two particles .*)$")
PLACES = r"(?:Ramagiri|Gumma|Jirang\w?|Udayagiri|Parlakimedi|Gunupur|Seru?[nŋ]g?|Gopalapur)"


def note(text: str, english: set[str]) -> str:
    """A remark in plain English about the use or the thing, without the examples; otherwise nothing.

    A remark without an English word outside its quotation marks is an example.
    """
    text = re.sub(r",? ?\(?\b(?:as|as in|e\. ?g\.|like|as e\.g\.|such as)(?: \([a-z.]+\))? (?=\S*[əŋɲʊɪɟüˀ·√:]|\S+-(?=[ ,;]|$)).*$", "", text)
    text = re.sub(r"\. Ex\. .*$", "", text)
    plain = re.findall(r"(?<![\w:·-])[A-Za-z]{2,}(?![\w:·-])", re.sub(r"‘[^’]*’", "", text))
    if IDLE.match(text) or len(re.findall(r"[a-z]{2,}", text)) < 2 or not any(word.lower() in english for word in plain):
        return ""
    tokens = text.split(" ")
    strange = sum(sora(token) for token in tokens)
    if strange > 2 or sora(tokens[0]) or strange * 4 > len(tokens) and not re.match(r"(?:also )?called|(?:used |substitute\w* )?(?:instead )?(?:of|for)\b", text):
        return ""
    return spoken(text)


class Facts:
    """What the remarks of an entry add up to."""

    def __init__(self) -> None:
        self.tags: list[str] = []
        self.notes: list[str] = []
        self.origin: list[str] = []
        self.loan = False
        self.main: tuple | None = None  # the word that this one is another form of: kind, word, quoted meaning, hedge
        self.bases: list[tuple[str, str]] = []  # the words that it is made of
        self.seen: list[str] = []  # "see X"
        self.echoes: list[tuple[str, str]] = []
        self.named: list[tuple[str, str, str]] = []  # other words that the entry names: kind, word, meaning


def pieces(text: str) -> list[tuple[str, str]]:
    """The words in an analysis such as ``√ɟab- ‘to touch’, with inf. -ən-, kur-, contr. of kuru:-n ‘hairs, down’``."""
    found = []
    text = re.sub(r",? ?\(?\bwith (?:the )?(?:double |caus\. )?(?:inf|suf|pref)(?:\.|ix)? ?-?[a-zəŋɲ()-]*-?(?: and -[\w()]+-)?|\bwith double infix|"
                  r"\b(?:caus\. )?(?:pref|suf|inf)\. ?-?[a-zəŋɲ]+-?", "", text)
    text = re.sub(r"^derivatives.*|^(?:loan word, |(?:perh|prob)\. )| and the transitional sound \w", "", text)
    for piece in re.split(rf" \+ |(?:, | and )(?={WORD},? contr|√)|(?<=’), (?={WORD},? ‘)", text):
        quoted = r"(?:,? ‘([^’]*)’)?"
        if not (match := re.search(rf"(?:contr\.? (?:form )?(?:of|for|used for) )({WORD}){quoted}", piece) or re.search(rf"(√ ?{LETTER}+){quoted}", piece)):
            match = re.match(rf"\W*(?:from |deriv\. from |of |compd\. (?:verb )?)?({WORD}){quoted}", piece)
            alone = match and re.sub(r"‘[^’]*’|^\W*compd\. (?:verb )?", "", piece).strip(" ,;()").split(", ")[0] == match[1].strip("()")
            if not (match and (sora(match[1]) or alone or " + " in text)):
                continue
        if loose(match[1]) and (match[1].startswith("√") or exact(match[1]) not in AFFIX):
            found.append((match[1], match[2] or ""))
    return found


def listed(text: str) -> list[tuple[str, str]]:
    """The words that a remark names, with their meanings: ``X, n. ‘meaning’``, ``X, Y ‘meaning’``, ``X and Y``."""
    for match in re.finditer(r",? ?\(?\b(?:as|in|used|with|see|here|which|causative|the)\b|,? ?\(?Ex\.", text):
        if text.rfind("‘", 0, match.start()) <= text.rfind("’", 0, match.start()):
            text = text[:match.start()]
            break
    found: list[list[str]] = []
    for piece in re.split(r"(?:,? and |,? or |, )(?![^‘]*’)", text):
        match, quoted = re.match(rf"({WORD})(?= |$)", piece), re.search(r"‘([^’]*)’", piece)
        if match and (sora(match[1]) or match[1] == piece and piece not in ("of", "form", "n", "q", "occurs")) and match[1].strip("-") not in AFFIX:
            found.append([closed(match[1]), ""])
        if quoted and found:  # the meaning holds for the words before it too
            for item in found:
                item[1] = item[1] or quoted[1]
    return [(word, quoted) for word, quoted in found]


def source_words(text: str) -> str:
    """``Telugu``, ``Oriya word``, ``loan from Oriya`` and ``Oriya ?`` in one way."""
    text = re.sub(r"^\(\?\) ?|^\? ?", "perhaps ", text)
    text = re.sub(rf"^(?:an? |the )?({TONGUE}) ?(?:\?|\(\?\)) ?(?:,? ?a loan word)?$", r"perhaps from \1", text)
    text = re.sub(rf"^(?:an? )?loan word,? ({TONGUE})$", r"from \1", re.sub(r"^(?:an? )?loan (?:word )?from ", "from ", text))
    text = re.sub(rf"^(?:an? |the )?({TONGUE}) (?:loan word|word|loan)\b(?: \?)?,? ?", r"from \1 ", text).replace(" from Telugu from Telugu", " from Telugu")
    text = re.sub(rf"^({TONGUE})((?:(?: and |, | or ){TONGUE})*)((?:,? through|,? loan from|,? from) {TONGUE})?$", r"from \1\2\3", text)
    text = re.sub(rf"^(from {TONGUE}),? from (?={TONGUE}$)", r"\1 through ", re.sub(r" word$", "", text))
    text = re.sub(rf"^(?:from )?((?:(?: or )?{TONGUE})+) ?\?$", r"perhaps from \1", re.sub(r"^loan(?: word)?$", "a loan word", text))
    return re.sub(r",? loan from ", " through ", text).strip()


def take(text: str, facts: Facts, english: set[str]) -> str:
    """Put one remark where it belongs, and say what kind it was."""
    text = re.sub(r"^\(\d\)(?:,? ?(?:and )?\(\d\))*,? ?|^N\.B\. |(?<=^contr\. of )\(1\) ", "", unwrap(text))
    if match := re.match(rf"^\(?(?:in )?(?:the )?(?:({PLACES}) )?dial(?:ect|\.)?\)?(?: (?:of|in) )?\(?({PLACES})?\)?[,;:]? ?(.*)$", text):
        facts.tags.append("dialectal")
        if place := match[1] or match[2]:
            facts.notes.append(f"dialect of {place}")
        if not match[3]:
            return "dialect"
        text = match[3]
    for kind, pattern in SHAPES:
        if match := pattern.match(text):
            word, quoted = match["word"], match["quoted"] or ""
            if kind in ("short", "variant", "call"):
                if not sora(word) and not quoted and kind == "variant" and " " in match["rest"].strip():
                    break
                facts.main = facts.main or (kind, word, quoted, match.groupdict().get("hedge") or "")
                if kind == "short":
                    end = match.end("second" if match["second"] and sora(match["second"]) else "quoted" if quoted else "word")
                    facts.notes.append(re.sub(r"^(?:\(\?\)|\?) ?", "perhaps a ", spoken(text[:end] + "’" * bool(quoted))))
                    facts.notes += ["children's word"] if "children" in match["rest"] else []
                facts.tags += ["voc"] if kind == "call" else []
            elif kind == "part":
                facts.bases.append((word, quoted))
            elif kind == "echo":
                facts.echoes.append((word, quoted))
            else:
                facts.bases.append((word, quoted))
                facts.tags += {"cause": ["caus"], "negative": ["neg"], "reflexive": ["refl"], "plural": ["pl"], "little": ["diminutive"], "again": ["reduplicated"]}.get(kind, [])
                facts.bases += pieces(match["rest"]) if " + " in match["rest"] else []
            return kind
    if re.match(r"^\(?(?:tag-? ?words?|tags)\b", text):
        facts.tags.append("echo")
        return "echo"
    if LINK.match(text):
        rest = re.sub(r"‘[^’]*’", "", LINK.sub("", text))
        facts.seen += [word for word in re.findall(rf"(?<![\w’]){WORD}", rest) if sora(word) or exact(word) == exact(rest.strip("() ."))]
        return "see"
    if SHOWS.match(text):
        return "example"
    if re.match(r"^\(?(?:contr|var|der|caus|syn|opp)\w*\.?,? ", text):
        found = []
        text = re.sub(r"(?<!^), var\. (?!of)", ", ", text)  # another form of the word just named
        for part in re.split(r",? ?\(?(?=\b(?:contr|var|deriv|der|caus|syn|opp)\. )", text):
            if match := re.match(r"(contr|var|der|caus|syn|opp)\w*\.?,? ?(?:forms?(?=[ ,]|$))?,? ?(.*)$", part):
                found += [(match[1], word, quoted) for word, quoted in listed(match[2])]
        if found:
            facts.named += found
            return "named"
        if re.match(r"caus\w*\.? form$", text):
            facts.tags.append("caus")
            return "label"
    if re.search(r"√| \+ |with (?:the )?(?:double )?inf", text) and not re.match(r"^‘|^\(as |.* as in ", text):
        facts.bases += pieces(text)
        facts.tags += ["reduplicated"] if re.search(r"\bredup", text) else []
        return "formed"
    if match := re.match(r"^\(?lit\. ?(.*)$", text):
        said = closed(match[1])
        facts.notes.append(f"literally {said}" if said.startswith("‘") else f"literally ‘{spoken(said)}’")
        return "literal"
    if LOAN.search(text) and not re.match(rf"^(?:the names|it is |is the |if it occurs|such words|to be )|^[^ ]+ is the {TONGUE}", text) and len(text) < 130:
        facts.origin.append(source_words(spoken(text)))
        facts.loan = facts.loan or bool(WHOLE.match(facts.origin[-1]))
        return "loan"
    if TALK.match(text):
        remark = re.sub(r"^(?:\? ?|\(\?\) ?)", "perhaps ", re.sub(r"^compare (?=.)", "", spoken(text)))
        said = re.match(r"(?:also|probably|perhaps) |[^‘(]* (?:has|have|use|expresses|is|are) ", remark)
        facts.origin.append(remark if said else f"compare {remark}")
        return "compared"
    if re.match(r"^(?:onom\.|\(onom\.\))", text):
        facts.tags.append("onomatopoeia")
        return "label"
    if re.match(r"^(?:used |mostly found |found |occurs |only used )?(?:only )?in (?:the )?(?:language of )?(?:children|songs|poe|incant)|^child|^poetic|^(?:a term of )?abus", text):
        facts.tags += ["poetic"] if "poetic" in text else ["pejorative"] if "abus" in text else []
        facts.notes.append("children's word" if "child" in text else spoken(text))
        return "register"
    if ELSEWHERE.search(re.sub(r"‘[^’]*’|\bEnglish\b", "", text)) and not re.match(r"called |as in ", text):
        facts.origin.append(spoken(text))
        return "elsewhere"
    if remark := note(text, english):
        facts.notes.append(remark)
        return "note"
    return "left out"


def settle(item: dict, facts: Facts) -> str:
    """A remark that the rules would misread, as remarks.csv has it."""
    kind, text = item["Kind"], item["Text"]
    if kind == "note":
        facts.notes.append(text)
    elif kind in ("origin", "loan"):
        facts.origin.append(text)
        facts.loan = facts.loan or kind == "loan"
    elif kind == "formed":
        facts.bases += pieces(text)
    elif kind == "mixed":  # the remark names the parts and says that one of them is a loan
        facts.bases += pieces(item["Remark"])
        facts.origin.append(text)
    elif kind == "variant":
        facts.main = ("variant", text, "", "")
    elif kind != "nothing":
        raise ValueError(f"unknown kind in remarks.csv: {item}")
    return kind


def study(book: Book) -> dict[str, Facts]:
    """Read all remarks; a remark that only glosses a part of its headword names that part."""
    studied = {}
    settled = {(item["Record"], item["Remark"]): item for item in read("remarks.csv")}
    for record, entry in book.entries.items():
        facts = studied[record] = Facts()
        facts.kinds = Counter()
        for remark in entry["remarks"]:
            if item := settled.pop((record, remark), None):
                kind = settle(item, facts)
            else:
                kind = take(remark, facts, book.english)
            if kind == "left out" and (match := re.match(rf"^\(?({WORD}),? ‘([^’]*)’(?: is incorporated)?\)?$", remark)):
                parts = {loose(part) for form, _ in entry["forms"] for part in re.split("-", exact(form)) if part}
                if len(parts) > 1 and loose(bare(match[1])) in parts:
                    facts.bases.append((match[1], match[2]))
                    kind = "formed"
            facts.kinds[kind] += 1
        for word, _ in facts.echoes if entry["meaning"] else ():
            facts.tags.append("echo")
            facts.notes.append(f"echo word used with {word}")
    if settled:
        raise ValueError(f"remarks.csv names remarks that the book does not have: {list(settled)}")
    return studied


# --- from entries to rows -----------------------------------------------------------------------------------------
def sentence(text: str, book: Book) -> str:
    """A remark as a sentence.  One that begins with a word of Sora begins with a small letter."""
    first = text.split(" ")[0].strip("(),;‘’")
    quoted = first.lower() not in book.english and (sora(first) or (0, exact(first)) in book.places)
    return (text if quoted else text[:1].upper() + text[1:]).rstrip(".") + ("" if text[-1:] in "?!" else ".")


def lengths(text: str) -> str:
    """The book's colon and point for length, in the words that a remark quotes."""
    return re.sub(rf"(?<=[{VOWEL}ãẽĩõũêôāīū\u0303]):(?=[\w'’-]|[,;.()]|$| [^A-Z])", "ː", re.sub(r"·", "ˑ", text))


def with_marks(text: str) -> str:
    """A note or a meaning in which words of Sora stand: with the signs of the IPA, and without the stress."""
    text = re.sub(r"\b[Ss]o:ra[:·]?(?=s?\b)", "Sora", text)
    return " ".join(re.sub(r"(?<![’s])'(?=\w)", "", token) if "'" in token and (sora(token) or "-" in token or re.search(r"(?:^|\()'\w", token)) else token
                    for token in lengths(text).split(" "))


class Relations:
    """Which word is another form of which, and which are made of which."""

    def __init__(self, book: Book, studied: dict[str, Facts]) -> None:
        self.book, self.studied = book, studied
        self.links = {(item["Record"], item["Word"]): item["Entry"] for item in read("links.csv")}
        self.made = {item["Record"]: item["Entries"].split() for item in read("parts.csv")}  # read by hand; no entry: a word of its own
        if lost := [record for record in self.made if record not in studied]:
            raise ValueError(f"parts.csv names words that the book does not have: {lost}")
        self.used: set[tuple[str, str]] = set()
        self.main: dict[str, str] = {}
        self.open: dict[str, list[str]] = defaultdict(list)  # references that lead nowhere
        for record, facts in studied.items():
            if (target := self.other_form(record, facts)) and record not in self.made:
                self.main[record] = target
        for record in list(self.main):  # two entries that name each other: the one that the book does not call a short form is the main word
            chain = self.chain(record)
            if (again := self.main.get(chain[-1])) in chain:
                ring = chain[chain.index(again):]
                ring.sort(key=lambda item: ((studied[item].main or [""])[0] == "short", not book.entries[item]["meaning"], book.order[item]))
                del self.main[ring[0]]
                self.main.update({item: ring[0] for item in ring[1:]})
        self.others: dict[str, list[str]] = defaultdict(list)
        for record in self.main:
            self.others[self.root(record)].append(record)
        self.parents = {record: self.parts(record, facts) for record, facts in studied.items() if record not in self.main}
        self.new: dict[str, list[tuple[str, str, str]]] = defaultdict(list)  # words that only a remark names
        for record, facts in studied.items():
            self.name(record, facts)
        for record in self.parents:
            self.ring(record)
        if idle := set(self.links) - self.used:
            raise ValueError(f"links.csv settles references that the book does not make: {sorted(idle)}")

    def name(self, record: str, facts: Facts) -> None:
        """The words that an entry names beside its own: each is another entry, or a word found only here."""
        own = {loose(bare(form)) for form, _ in self.book.entries[record]["forms"]}
        for kind, word, quoted in facts.named:
            if kind in ("syn", "opp"):
                facts.notes.append(f"{'synonym' if kind == 'syn' else 'opposite'} {word}")
                continue
            target, sure = self.lead(record, word, quoted)
            if target and kind in ("der", "caus") and sure != "4open" and target not in self.main | self.made and not self.parents.get(target):
                if within(self.book.entries[record]["forms"][0][0], word) and self.root(record) != target:
                    self.parents[target] = [self.root(record)]
            elif not target and loose(bare(word)) not in own:
                self.new[record].append((kind, readings(word)[0], quoted))

    def lead(self, record: str, word: str, quoted: str) -> tuple[str, str]:
        if (record, word) in self.links:
            self.used.add((record, word))
            return self.links[record, word], "table"
        target, _, sure = self.book.find(word, quoted, record)
        return target, sure

    def other_form(self, record: str, facts: Facts) -> str:
        """The entry that this one is another form of."""
        entry, entries = self.book.entries[record], self.book.entries
        own = entry["meaning"]
        if not facts.main and not own:
            facts.main = next(((kind, word, quoted, "") for kind, word, quoted in facts.named if kind in ("var", "contr")), None)
        if facts.main:
            target, sure = self.lead(record, facts.main[1], facts.main[2])
            if not target:
                self.open[record].append(facts.main[1])
            elif own and sure.endswith("open") and alike(facts.main[1], entry["forms"][0][0]) < 0.5:
                target = ""
        elif facts.seen:
            word = facts.seen[0]
            target, sure = self.lead(record, word, "")
            if not target:
                self.open[record].append(word)
            elif own:
                near = max(alike(word, form) for form, _ in entry["forms"])
                if near < 0.6 or self.holds(entry, word) or not words(own) & words(entries[target]["meaning"]) or entry["main"]:
                    target = ""
        elif not own and any(remark.strip("()., ").startswith("q.v") for remark in entry["remarks"]):
            found = [self.lead(record, form, "") for form, _ in entry["forms"]]
            target = next((target for target, _ in found if target and entries[target]["meaning"]), "")
        else:
            return ""
        return "" if target == record else target

    @staticmethod
    def holds(entry: dict, word: str) -> bool:
        """Whether a word is one of the parts of a compound."""
        root = loose(bare(word))
        return any(root == loose(part) for form, _ in entry["forms"] if root != loose(bare(form)) for part in re.split("-", exact(form)) if part)

    def chain(self, record: str) -> list[str]:
        found = [record]
        while (following := self.main.get(found[-1])) and following not in found:
            found.append(following)
        return found

    def root(self, record: str) -> str:
        return self.chain(record)[-1]

    def ring(self, record: str, *path: str) -> None:
        """No word may be made of itself, by whatever way."""
        if record in path:
            raise ValueError(f"words that are made of each other: {path[path.index(record):]}")
        for parent in self.parents.get(record, ()):
            self.ring(self.root(parent), *path, record)

    def parts(self, record: str, facts: Facts) -> list[str]:
        """The words that a word is made of: as parts.csv has it, or else as the book says."""
        found, group = self.named_parts(record, facts), self.root(record)
        return [target for target in dict.fromkeys(self.made.get(record, found)) if target != record and self.root(target) != group]

    def named_parts(self, record: str, facts: Facts) -> list[str]:
        """The entries that the book names as parts: those whose meaning shows it, and those settled by hand."""
        entry = self.book.entries[record]
        found = [entry["main"]] if entry["main"] else []
        if {"prefix", "suffix", "infix"} & {*labels(entry["label"])} or re.match(r"an? infix|a? ?suffix|a pref", entry["meaning"]):
            return found
        for word, quoted in facts.bases:
            target, sure = self.lead(record, word, quoted)
            if target and (sure == "table" or sure.endswith("meaning")):
                found.append(target)
            elif not target:
                self.open[record].append(word)
        for word in facts.seen:
            if self.holds(entry, word):
                target, sure = self.lead(record, word, "")
                if target and (sure == "table" or sure.endswith("meaning") or sure in ("0only", "1only")):
                    found.append(target)
        return found


def build(book: Book) -> tuple[list[list[str]], list[dict]]:
    """The rows and the audit."""
    studied = study(book)
    relations = Relations(book, studied)
    entries = book.entries
    spelling: dict[str, dict[str, str]] = {}  # record -> spelling -> key
    for record, entry in entries.items():
        spelling[record] = {}
        for form, _ in entry["forms"]:
            if (written := ipa(form)) not in spelling[record]:
                place = len(spelling[record])
                spelling[record][written] = f"{PREFIX}:{record}" + (f":v{place + 1}" if place else "")

    def key_of(record: str) -> str:
        return f"{PREFIX}:{record}"

    def short(record: str) -> str:
        """``kudu:-n`` ‘gruel’, to name a word in the meaning of another."""
        return ipa(entries[record]["forms"][0][0]).replace("ˈ", "").strip("-")

    def meaning(record: str) -> tuple[str, list[str], str]:
        """The meaning, the labels that stood inside it, and where it comes from when the entry has none."""
        entry, facts = entries[record], studied[record]
        if entry["meaning"]:
            text, tags = gloss(entry["meaning"], entry["label"])
            return with_latin(text, book.latin[record]), tags, "own"
        if record in relations.main:
            text, tags, _ = meaning(relations.root(record))
            return text, tags, "other form" if text else ""
        made = [(short(parent), text) for parent in relations.parents[record] if parent in entries and (text := meaning(parent)[0])]
        if made:
            return "formed from " + " and ".join(f"{name} ‘{text if len(made) == 1 else split(text)[0]}’" for name, text in made), [], "base"
        for word, quoted in facts.echoes:
            target, _ = relations.lead(record, word, quoted)
            text = target and target != record and entries[target]["meaning"] and meaning(target)[0]
            if text or quoted:
                name = short(target) if text else ipa(word).replace("ˈ", "").strip("-")
                return f"echo word used with {name} ‘{text or quoted}’", ["echo"], "echo"
        for other in relations.others[record]:  # the book explains only the other form of the word
            if entries[other]["meaning"]:
                return *gloss(entries[other]["meaning"], entries[other]["label"]), "other form"
        return " or ".join(book.latin[record]), [], "appendix"

    rows, audit = [], []
    inner_parts: dict[str, list[str]] = {}
    for record, entry in entries.items():
        facts = studied[record]
        text, inner, origin = meaning(record)
        item = {"record": record, "page": entry["page"], "status": "installed", "keys": [], "raw": entry["raw"]}
        if entry["misprint"]:
            item["corrected_from"] = entry["misprint"]
        audit.append(item)
        if not text or entry["heads"].startswith("["):
            item["status"] = "a sound of the language" if entry["heads"].startswith("[") else "no meaning"
            continue
        root = relations.root(record)
        label = labels(entry["label"]) or (labels(entries[root]["label"]) if origin == "other form" else [])
        tags = [*label, *inner, *facts.tags, *(["loanword"] if facts.loan else [])]
        said = loose(text)
        notes = [sentence(with_marks(remark), book) for remark in dict.fromkeys(facts.notes) if loose(remark) not in said]
        for name in book.latin[record]:
            if name.casefold() not in text.casefold():
                notes.append(f"Appendix III calls it {name.rstrip('.')}.")
            elif name.casefold() not in (entry["meaning"] or text).casefold():
                notes.append("The Latin name is that of appendix III.")
        notes = list(dict.fromkeys(notes))
        etymology = " ".join(sentence(lengths(tongues(remark)), book) for remark in dict.fromkeys(facts.origin))
        source = f"{SOURCE}[p. {entry['page']}]"
        others = {form: marks for form, marks in reversed(entry["forms"])}
        main_key = key_of(root) if root != record else ""
        parents = [key_of(parent) for parent in relations.parents.get(record, []) if parent not in entries or meaning(parent)[0]]
        if (plant := book.first.get(record)) and record not in relations.made:  # its other parts are those of the plant name
            inner_parts[plant] = parents
            parents = [key_of(plant), *([key_of(TREE)] if "neb" in loose(entry["forms"][0][0]) else [])]
        for form, marks in entry["forms"]:
            key = spelling[record][ipa(form)]
            if key in item["keys"]:
                continue
            first = key == key_of(record)
            rows.append(row(
                LANGUAGE, ipa(form), text, source, key, notes=" ".join(notes), etymology=etymology,
                variant_of=main_key or ("" if first else key_of(record)), parents=() if main_key or not first else parents,
                tags=[*tags, *marks]))
            item["keys"].append(key)
        for place, (kind, word, quoted) in enumerate(relations.new.get(record, ()), 1):
            key = f"{PREFIX}:{record}:w{place}"
            other = kind in ("var", "contr")
            noun = not re.match("to ", quoted) and re.search(r"n$", word)
            rows.append(row(
                LANGUAGE, ipa(word), text if other else quoted or f"formed from {short(record)} ‘{text}’", source, key,
                notes="Contracted form used in compounds." if kind == "contr" else "", variant_of=key_of(root) if other else "",
                parents=() if other else [key_of(root)],
                tags=tags if other else ["caus"] if kind == "caus" else ["noun"] if noun else ["verb"] if re.match("to ", quoted) else []))
            item["keys"].append(key)

    for record, plant in book.plants.items():  # appendix III, "Names of plants, etc."
        page, number = record.split("-")
        item = {"record": record, "page": int(page), "status": "installed", "keys": [], "raw": " | ".join(filter(None, (
            plant["Words"], plant["Print"] or plant["Latin"] or plant["See"] and f"see {book.plants[plant['See']]['Words']}")))}
        audit.append(item)
        if plant["Entry"]:
            item["status"], item["entry"] = "the word of another entry", plant["Entry"]
            continue
        compounds = [meaning(compound)[0] for compound in plant["Compounds"].split()]
        text = " or ".join(book.latin[record]) or next(filter(None, compounds), "") or "name of a plant"
        other, variant, notes = plant["See"], "", ["From appendix III, “Names of plants, etc.”."]
        if other:
            notes.append(f"The appendix refers it to {ipa(book.plants[other]['Words'].split(' | ')[0]).replace('ˈ', '').strip('-')}.")
            if alike(plant["Words"].split(" | ")[0], book.plants[other]["Words"].split(" | ")[0]) >= 0.6:
                variant = key_of(book.plants[other]["Entry"] or other)
        elif not book.latin[record]:
            notes.append("It is given there without a Latin name.")
        for form, _ in headwords(plant["Words"]):
            key = key_of(record) + (f":v{len(item['keys']) + 1}" if item["keys"] else "")
            rows.append(row(LANGUAGE, ipa(form), text, f"{SOURCE}[p. {page}]", key, notes=" ".join(notes), tags=["noun"],
                            variant_of=variant or (key_of(record) if item["keys"] else ""),
                            parents=() if variant or item["keys"] else [*map(key_of, plant["Parts"].split())] or inner_parts.get(record, ())))
            item["keys"].append(key)
    return rows, audit


def neighbours(book: Book) -> tuple[list[list[str]], list[dict]]:
    """The words of Gutob, Gorum and Remo.  A record with a Roman number is a line of the table in the preface."""
    rows, audit, count = [], [], Counter()
    for item in read("neighbours.csv"):
        record, language, remark = item["Record"], item["Language"], item["Remark"]
        beside = item["Table_Sora"]
        page = record.split("-")[0] if beside else book.entries[record]["page"]
        if beside:
            etymology = f"The table of the preface puts it beside Sora {lengths(beside)}."
        else:
            entry = book.entries[record]
            head, sense = ipa(entry["forms"][0][0]).replace("ˈ", ""), split(gloss(entry["meaning"], entry["label"])[0])
            etymology = (f"Compared with Sora {head.strip('-')}" + (f" ‘{sense[0]}’." if sense else ".") if not entry["heads"].startswith("[")
                         else "Named in the article on the letter d.")
        tags = ["dialectal"] if remark == "dialectal" else []
        tags += ["suffix"] if re.search(r"\(ending of the verb\)|^plural ending|^sign of", item["Meaning"]) else []
        tags += ["prefix"] if item["Meaning"].startswith("prefix") else []
        main, keys = item["Form_Of"] and f"{PREFIX}:{item['Form_Of']}", []
        for form in item["Forms"].split(" | "):
            count[record, language] += 1
            keys.append(f"{PREFIX}:{record}:{language}{count[record, language]}")
            rows.append(row(language, ipa(form), item["Meaning"], f"{SOURCE}[p. {page}]", keys[-1], etymology=etymology,
                            notes="" if tags[:1] == ["dialectal"] else remark, variant_of=main or (keys[0] if len(keys) > 1 else ""), tags=tags))
        audit.append({"record": keys[0].removeprefix(f"{PREFIX}:"), "page": page, "status": "installed", "keys": keys,
                      "raw": f"{NEIGHBOURS[language]} {item['Forms']}"})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    book = Book()
    rows, audit = build(book)
    more, items = neighbours(book)
    here = [HERE / name for name in ("records.csv", "readings.csv", "remarks.csv", "links.csv", "parts.csv", "plants.csv", "neighbours.csv")]
    finish(STEM, HERE, "ramamurti-sora", rows + more, audit + items, seed=SEED,
           inputs={path.name: sha256(path) for path in here}, install=options.install)


if __name__ == "__main__":
    main()
