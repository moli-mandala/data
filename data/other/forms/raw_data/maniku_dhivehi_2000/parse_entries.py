"""Read the entries of Maniku's dictionary into their parts.

An entry of the digital edition has a headword in Thaana and in the official Latin spelling, a
grammatical label, a definition, notes in square brackets, a list of related words introduced by
language labels, and sometimes a cross-reference::

    ދުން DHUN n. Smoke; steam; incense; vapour, mist. [In Huvadhoo Atoll this word is pronounced
    as dhume. In a sentence this word would be dhumun, dhumaai, dhumuge etc.]. Sin. dum, duma:
    smoke, steam. Sk. dhūmá: smoke, vapour, mist. P. dhūma: smoke, fumes.

This module only reads the text.  ``import_source.py`` decides what becomes a row.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------- Thaana and Latin

# Letter values: Maniku's "Guide to transliteration of Dhivehi", pp. XXI-XXIV.  The first value is
# his Latin spelling, the second the phoneme.
CONSONANTS = {
    "ހ": ("h", "h"), "ށ": ("sh", "ʂ"), "ނ": ("n", "n"), "ރ": ("r", "r"), "ބ": ("b", "b"),
    "ޅ": ("lh", "ɭ"), "ކ": ("k", "k"), "އ": ("", ""), "ވ": ("v", "ʋ"), "މ": ("m", "m"),
    "ފ": ("f", "f"), "ދ": ("dh", "d̪"), "ތ": ("th", "t̪"), "ލ": ("l", "l"), "ގ": ("g", "ɡ"),
    "ޏ": ("gn", "ɲ"), "ސ": ("s", "s"), "ޑ": ("d", "ɖ"), "ޒ": ("z", "z"), "ޓ": ("t", "ʈ"),
    "ޔ": ("y", "j"), "ޕ": ("p", "p"), "ޖ": ("j", "dʒ"), "ޗ": ("ch", "tʃ"), "ޝ": ("sh'", "ʃ"),
}
VOWELS = {
    "ަ": ("a", "a"), "ާ": ("aa", "aː"), "ި": ("i", "i"), "ީ": ("ee", "iː"), "ު": ("u", "u"),
    "ޫ": ("oo", "uː"), "ެ": ("e", "e"), "ޭ": ("ey", "eː"), "ޮ": ("o", "o"), "ޯ": ("oa", "oː"),
}
SUKUN = "ް"
_SIGNS = "".join(VOWELS) + SUKUN


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _thaana_letters(word: str) -> list[tuple[str, str]]:
    letters = []
    for match in re.finditer(rf"([{''.join(CONSONANTS)}])([{_SIGNS}]?)|(.)", word):
        letters.append((match[3], "literal") if match[3] else (match[1], match[2]))
    return letters


def thaana_to_phonemes(word: str) -> str:
    """Transliterate Thaana letter by letter into phonemes.

    A letter without a vowel takes its value from what follows: nūnu without a sign is the nasal
    half of a prenasalised stop, alifu and shaviyani with sukun double the next consonant, and at
    the end of a word every letter keeps its own value, because it "comes back when the word is
    joined with another word" (p. XXIV).  Final alifu, which has no value of its own, is ʔ.
    """
    letters = _thaana_letters(word)
    out = []
    for i, (letter, sign) in enumerate(letters):
        if sign == "literal":
            out.append(letter)
            continue
        following = letters[i + 1] if i + 1 < len(letters) else ("", "literal")
        sound = CONSONANTS[letter][1]
        if sign in VOWELS:
            out.append(sound + VOWELS[sign][1])
        elif sign == SUKUN and letter in "އށ" and following[1] != "literal" and following[0] != "އ":
            out.append(CONSONANTS[following[0]][1])
        elif sign == SUKUN and letter == "އ":
            out.append("ʔ")
        elif sign == SUKUN:
            out.append(sound)
        elif letter == "ނ" and following[0] in ("ބ", "ދ", "ގ", "ޑ"):
            out.append("ᵐ" if following[0] == "ބ" else "ⁿ")
        else:
            raise ValueError(f"{word}: letter {letter} has no vowel sign")
    return "".join(out)


def thaana_to_latin(word: str) -> str:
    """The official Latin spelling that Maniku's guide gives for a Thaana word."""
    letters = _thaana_letters(word)
    out = []
    for i, (letter, sign) in enumerate(letters):
        if sign == "literal":
            out.append(letter)
            continue
        following = letters[i + 1] if i + 1 < len(letters) else ("", "literal")
        final = following[1] == "literal"
        spelling = CONSONANTS[letter][0]
        if sign in VOWELS:
            out.append(spelling + VOWELS[sign][0])
        elif sign == SUKUN and letter in "އށ" and not final and following[0] != "އ":
            out.append(CONSONANTS[following[0]][0])
        elif sign == SUKUN and letter in "އށހކ" and final:
            out.append("h")
        elif sign == SUKUN and letter == "ތ":
            vowel = letters[i - 1][1] if i else ""
            out.append("y" if vowel == "ި" else "iy")
        elif letter == "ނ" and not sign:
            out.append("n'")
        else:
            out.append(spelling)
    return "".join(out)


# Two spellings of one and the same letter sequence in Maniku's Latin column.
_SAME_SPELLING = [
    (r"iythth", "iyth"), (r"athth", "aiyth"), (r"shsh", "sh"), (r"sh'", "sh"), (r"-", ""),
    (r"mp", "np"), (r"ath(?=p|$)", "aiy"), (r"k$", "h"),
]


def same_spelling(thaana: str, latin: str) -> bool:
    """Whether the two columns of an entry spell the same word."""
    def key(text: str) -> str:
        text = text.lower().replace("’", "'")
        for old, new in _SAME_SPELLING:
            text = re.sub(old, new, text)
        return text
    return key(thaana_to_latin(thaana)) == key(latin)


# Latin spelling -> phonemes, for forms that Maniku prints without Thaana.
_LATIN = [
    ("sh'", "ʃ"), ("ch", "tʃ"), ("dh", "d̪"), ("th", "t̪"), ("lh", "ɭ"), ("sh", "ʂ"), ("gn", "ɲ"),
    ("n'b", "ᵐb"), ("n'dh", "ⁿd̪"), ("n'd", "ⁿɖ"), ("n'g", "ⁿɡ"), ("n't", "ⁿʈ"),
    ("aa", "aː"), ("ee", "iː"), ("oo", "uː"), ("oa", "oː"),
    ("t", "ʈ"), ("d", "ɖ"), ("g", "ɡ"), ("v", "ʋ"), ("y", "j"), ("j", "dʒ"),
]
_LATIN.sort(key=lambda pair: -len(pair[0]))
_LATIN_PLAIN = set("abefhiklmnoprsuz- ")


def latin_to_phonemes(word: str) -> str:
    """Phonemes of a word that is printed only in the official Latin spelling."""
    out = []
    for part in re.split(r"([- ])", word.replace("’", "'")):
        # thaa with sukun, before a consonant or at the end of a word
        part = re.sub(r"(?<=[aeou])iy(?![aeiouy])|(?<=i)y(?![aeiouy])", "th", part)
        final_h = part.endswith("h") and not re.search(r"(?:[dtlsc])h$", part)
        if final_h:
            part = part[:-1]
        i = 0
        while i < len(part):
            if part.startswith("ey", i) and not re.match(r"[aeiou]", part[i + 2:i + 3]):
                out.append("eː")
                i += 2
                continue
            for spelling, sound in _LATIN:
                if part.startswith(spelling, i):
                    out.append(sound)
                    i += len(spelling)
                    break
            else:
                if part[i] not in _LATIN_PLAIN:
                    raise ValueError(f"cannot read {part[i]!r} in {word!r}")
                out.append(part[i])
                i += 1
        if final_h:
            out.append("ʔ")
    return "".join(out)


# ------------------------------------------------------------------------- grammatical labels

LABEL_TAGS = {
    "n.": "noun", "adj.": "adj", "v.": "verb", "adv.": "adv", "pron.": "pron", "part.": "part",
    "prefix.": "prefix", "affix.": "affix", "aff.": "affix", "conj.": "conj", "int.": "interj",
    "excl.": "interj", "prep.": "prep", "neg. part.": "neg part", "(arch)": "archaic",
    "(slang)": "colloquial",
}


def label_tags(label: str) -> list[str]:
    tags: list[str] = []
    rest = label
    for name in ["neg. part.", *[key for key in LABEL_TAGS if key != "neg. part."]]:
        pattern = rf"(?<![\w.]){re.escape(name)}"
        if re.search(pattern, rest):
            tags.extend(LABEL_TAGS[name].split())
            rest = re.sub(pattern, "", rest)
    if rest.strip(" &"):
        raise ValueError(f"unknown label {label!r}")
    order = ["noun", "adj", "verb", "adv"]
    return sorted(dict.fromkeys(tags), key=lambda tag: order.index(tag) if tag in order else 9)


# --------------------------------------------------------------------------- language labels

LANGUAGES = ("Sin", "Sk", "P", "Pers", "Per", "Urd", "Hind", "Ar", "Tam", "Port", "Mal",
             "Dutch", "Eng", "Dhivehi", "Dhiveh")
_ONE = rf"(?:{'|'.join(LANGUAGES)})(?![A-Za-z'’-])[.:,]?"
_GROUP = re.compile(rf"(?P<also>Also )?(?P<labels>{_ONE}(?:\s*(?:&|and|,)?\s*{_ONE})*)(?=\s)")
_SAME_LANGUAGE = {"Per": "Pers", "Dhiveh": "Dhivehi"}


@dataclass
class Comparison:
    """One labelled stretch of the list of related words, e.g. ``Urd. & Hind. bandar: ape``."""

    languages: tuple[str, ...]
    text: str
    joined: bool = False      # printed after "+", as a part of a compound

    @property
    def forms(self) -> list[tuple[str, str]]:
        """(form, meaning) pairs: ``a, b: x; c: y`` gives a/x, b/x and c/y."""
        text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", self.text)
        pairs = []
        for chunk in re.split(r"(?<=[a-z,])\s*[.;]\s+(?=[^:;.]{1,60}:\s)", text):
            head, colon, meaning = chunk.partition(":")
            if not colon:
                head, meaning = chunk, ""
            for form in re.split(r"\s*,\s*|\s+or\s+|\s+and\s+", head.strip(" .;,")):
                form = form.strip(" .;,")
                if form:
                    pairs.append((nfc(form), " ".join(meaning.split()).strip(" .;,")))
        return pairs


@dataclass
class Sense:
    """One meaning of an entry; ``number`` is 0 where the source does not number the meanings."""

    number: int
    label: str
    definition: str
    notes: list[str] = field(default_factory=list)


@dataclass
class Entry:
    key: str
    page: int
    number: int
    thaana: str
    latin: str
    label: str
    text: str
    senses: list[Sense] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    comparison_text: str = ""
    cross_references: list[str] = field(default_factory=list)

    @property
    def notes(self) -> list[str]:
        return [note for sense in self.senses for note in sense.notes]


# DSAL marks the author's cross-references, "(Cf. bodu & vadduvaru)", with "$$".
_CROSS_REFERENCE = re.compile(r"\$\$\s*\(([^()]*(?:\([^()]*\))?[^()]*)\)\.?")


def _hide_brackets(text: str) -> str:
    """Blank out bracketed notes so that a label inside one does not start the list."""
    out, depth = [], 0
    for char in text:
        depth += char == "["
        out.append("\0" if depth else char)
        if char == "]" and depth:
            depth -= 1
    if depth:
        raise ValueError(f"unclosed bracket in {text[:80]!r}")
    return "".join(out)


def _label_positions(text: str) -> list[re.Match]:
    hidden = _hide_brackets(text)
    found = []
    for match in _GROUP.finditer(hidden):
        before = hidden[:match.start()].rstrip(" \0")
        if before and before[-1] not in ".:;,?!+)'" and not before.endswith("..."):
            continue
        if match["labels"].rstrip(".:,") == "Sin" and match["labels"].endswith(",") and not before:
            continue                                        # the English word "Sin, transgression"
        if match["labels"].startswith("Dhiv") and (not before or before[-1] not in ".+"):
            continue
        found.append(match)
    return found


_SENSE_NUMBER = re.compile(r"(?:^|(?<=[.\]\0] )|(?<=[.\]\0]))\((\d)\)\s+")
_SENSE_LABEL = re.compile(r"^((?:(?:n|v|adj|adv|prep|pron)\.|\(arch\)|&|n &)\s*)+")


def _senses(head: str) -> list[Sense]:
    """Split the part of an entry before the list of related words into its meanings."""
    hidden = _hide_brackets(head)
    marks = list(_SENSE_NUMBER.finditer(hidden))
    starts = [mark.start() for mark in marks]
    if starts and head[:starts[0]].strip():
        raise ValueError(f"text before the first numbered sense: {head[:80]!r}")
    pieces = [(0, head)] if not marks else [
        (int(mark[1]), head[mark.end():end])
        for mark, end in zip(marks, [*starts[1:], len(head)])
    ]
    if marks and [number for number, _ in pieces] != list(range(1, len(pieces) + 1)):
        raise ValueError(f"senses out of order: {head[:80]!r}")
    senses = []
    for number, piece in pieces:
        notes = [note.strip() for note in re.findall(r"\[([^\[\]]*)\]", piece)]
        definition = " ".join(re.sub(r"\[[^\[\]]*\]", " ", piece).split())
        definition = re.sub(r"(?:\s*\.)+$|\s+\.(?=\s|$)", "", definition).strip()
        label = _SENSE_LABEL.match(definition) if number else None
        if label:
            definition = definition[label.end():]
        senses.append(Sense(number, label[0].strip() if label else "", definition, notes))
    return senses


def repair_nasal(text: str) -> str:
    """Write the nasal half of a prenasalised stop as ``n'``, which the edition also gives as
    ``'n``, ``n’`` and ``n’n`` (``ki'nbihi`` for ``kin'bihi``)."""
    return re.sub(r"(?<=[a-z])(?:n[’']n?|[’']n)(?=[bdgt])", "n'", text)


def split_entry(row: dict[str, str]) -> Entry:
    text = repair_nasal(nfc(" ".join(row["Text"].split())))
    entry = Entry(
        key=row["Key"], page=int(row["Page"]), number=int(row["Entry"]), thaana=nfc(row["Thaana"]),
        latin=row["Roman"].lower().replace("’", "'"), label=row["Label"], text=text,
    )
    entry.cross_references = [match[1].strip(" .") for match in _CROSS_REFERENCE.finditer(text)]
    text = " ".join(_CROSS_REFERENCE.sub(" ", text).split())
    if "$$" in text:
        raise ValueError(f"{row['Key']}: unread cross-reference")
    labels = _label_positions(text)
    start = labels[0].start() if labels else len(text)
    entry.senses = _senses(text[:start])
    entry.comparison_text = text[start:].strip()
    for this, following in zip(labels, [*labels[1:], None]):
        body = text[this.end():following.start() if following else len(text)]
        names = tuple(dict.fromkeys(
            _SAME_LANGUAGE.get(name, name) for name in re.findall(r"[A-Z][a-z]*", this["labels"])
        ))
        joined = text[:this.start()].rstrip().endswith("+")
        entry.comparisons.append(Comparison(names, body.strip().rstrip("+").strip(), joined))
    return entry


# -------------------------------------------------------------------------- bracketed notes

REGIONS = [
    (r"Huvadhoo(?: Atolls?)?", "huv"), (r"Addu(?: [Aa]tolls?)?", "add"),
    (r"Fua Mulaku", "fuv"), (r"Minicoy", "min"), (r"Hadhdhumm?athi", "had"),
    (r"Kolhumadulu", "kol"), (r"Thilad(?:hdh|h)ummathi(?: South)?", "thi"),
    (r"(?<!Fua )Mulaku Atoll", "mul"), (r"Lhaviyani Atoll", "lha"),
    (r"South Maalhosmadulu Atoll", "maa"), (r"Felidhe Atoll", "fel"),
]
_REGION_LIST = r"@\w+@(?:\s*(?:,\s*and|,|and)\s*(?:in\s+)?@\w+@)*"
_FORM = r"[A-Za-z][A-Za-z'’\-]*"
_FORM_LIST = (rf"{_FORM}(?:\s*(?:,\s*(?:and|or)|,|and|or)\s*"
              rf"(?!in\b|as\b|it\b|elsewhere\b|another\b|the\b|now\b|also\b){_FORM})*")
_SAID = (r"(?:pronounced and written|written and pronounced|pronounced?|used|written|said|"
         r"called)")
_REGION_FIRST = re.compile(
    rf"^In (?P<r>{_REGION_LIST}),?\s+(?:it|this word|this)(?: in this context)?"
    rf"(?: is)?\s+{_SAID} (?:as )?(?P<f>{_FORM_LIST})(?P<rest>.*)$")
_REGION_NEXT = re.compile(
    rf"^\s*(?:,\s*and|;\s*and|,|;|and)?\s*(?:in\s+)?(?P<r>{_REGION_LIST})\s*"
    rf"(?:it is pronounced )?(?:as )?(?P<f>{_FORM_LIST})(?P<rest>.*)$")
_FORM_FIRST = re.compile(
    rf"^This word(?: in this context)? is pronounced (?:in (?P<r1>{_REGION_LIST}) as "
    rf"(?P<f1>{_FORM_LIST})|as (?P<f>{_FORM_LIST}) in (?P<r>{_REGION_LIST}))(?P<rest>.*)$")
_FORM_NEXT = re.compile(
    rf"^\s*(?:,\s*and|,|and)?\s*(?:in (?P<r1>{_REGION_LIST}) as (?P<f1>{_FORM_LIST})|"
    rf"(?:as )?(?P<f>{_FORM_LIST}) in (?P<r>{_REGION_LIST}))(?P<rest>.*)$")
_ONLY = re.compile(rf"^This word(?: in this context)? is used (?:only )?in (?P<r>{_REGION_LIST})$")
_SPELLING = re.compile(
    rf"^(?:Sometimes |sometimes )?(?:This word|this word|This|It) (?:is|was) "
    rf"(?P<how>(?:(?:now|also|sometimes|often|commonly|mostly) )*)"
    rf"(?:pronounced and written|written and pronounced|written|pronounced|used|said) as "
    rf"(?P<f>{_FORM_LIST})$")

NOTE_BREAK = re.compile(
    r"(?<=[a-z)”\"’'])[.:;]\s+(?=(?:In|This|this|The|It|it|An|A|As|Dhivehi|Another|Sometimes|Also|"
    r"Old|Archaic|These|Elsewhere|Plural|Singular|Vr|Collective|There|When|Here|To|Such|Modern)\b)")


def note_sentences(note: str) -> list[str]:
    return [part.strip(" .") for part in NOTE_BREAK.split(note) if part.strip(" .")]


@dataclass
class NoteForm:
    """A form that a bracketed note gives beside the headword."""

    form: str
    regions: tuple[str, ...] = ()
    relation: str = "variant"      # variant | word (another word for the same thing) | old
    tags: tuple[str, ...] = ()
    gloss: str = ""
    evidence: str = ""
    cdial: str = ""                # only for an old form that differs from its headword here
    parts: str = ""                # keys of the entries of which a compound consists


def _region_codes(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"@(\w+)@", text))


def _forms(text: str) -> list[str]:
    return [part for part in re.split(r"\s*(?:,\s*(?:and|or)\b|,|\band\b|\bor\b)\s*", text) if part]


def mark_regions(sentence: str) -> str:
    for pattern, code in REGIONS:
        sentence = re.sub(rf"\b{pattern}\b" if not pattern.startswith("(?<") else rf"{pattern}\b",
                          f"@{code}@", sentence)
    return sentence


def read_note(sentence: str) -> tuple[str, list[NoteForm], tuple[str, ...]]:
    """Classify one sentence of a bracketed note.

    Returns its kind (``region``, ``spelling``, ``only-region`` or ``note``), the forms it gives and,
    for ``only-region``, the regions to which it restricts the headword.  A regional sentence that
    these patterns cannot read completely is reported as ``unread`` so that it has to be entered by
    hand in ``note_forms.csv``.
    """
    marked = mark_regions(sentence)
    only = _ONLY.match(marked)
    if only:
        return "only-region", [], _region_codes(only["r"])
    for first, following in ((_REGION_FIRST, _REGION_NEXT), (_FORM_FIRST, _FORM_NEXT)):
        match = first.match(marked)
        found = []
        while match:
            groups = match.groupdict()
            regions = _region_codes(groups.get("r1") or groups["r"])
            for form in _forms(groups.get("f1") or groups["f"]):
                found.append(NoteForm(form, regions, evidence=sentence))
            if not match["rest"].strip(" ."):
                return "region", found, ()
            match = following.match(match["rest"])
        if found:
            return "unread", found, ()
    if "@" in marked:
        return "unread", [], ()
    match = _SPELLING.match(sentence)
    if match:
        return "spelling", [NoteForm(form, evidence=sentence) for form in _forms(match["f"])], ()
    return "note", [], ()


# -------------------------------------------------------------------------- reading the files

def read_rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for number, row in enumerate(rows, 2):
        if None in row or None in row.values():
            raise ValueError(f"{name}, line {number}: wrong number of columns")
    return rows


def corrected_rows() -> list[dict[str, str]]:
    """The source entries with ``corrections.csv`` applied; every correction has to fit exactly."""
    rows = read_rows("source_entries.csv")
    by_key = {row["Key"]: row for row in rows}
    for fix in read_rows("corrections.csv"):
        row, name = by_key[fix["Key"]], fix["Field"]
        if row[name].count(fix["Printed"]) != 1:
            raise ValueError(f"{fix['Key']}: {fix['Printed']!r} does not occur once in {name}")
        row[name] = row[name].replace(fix["Printed"], fix["Corrected"])
    return rows


def load_entries() -> list[Entry]:
    return [split_entry(row) for row in corrected_rows()]
