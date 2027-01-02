"""Turn the printed labels into tags, and a printed meaning into the gloss and the notes of a row."""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import tulpule_citations as citing  # noqa: E402

PERSONS = {"I": "1", "II": "2", "III": "3"}
CASES = {"gen": "gen", "instr": "instr", "loc": "loc", "dat": "dat", "abl": "abl", "nom": "nom", "voc": "voc"}
TENSES = {"pr": "pres", "pres": "pres", "past": "pret", "imp": "impv"}
GENDERS = {"m", "f", "n"}

# The labels that the book prints, longer ones first.
LABELS: list[tuple[str, str]] = [
    (r"absolutive of \S+ used as an adv\.", "verb conjunctive-participle adv"),
    (r"base for pl\. forms of II pers\. pron\.", "pron personal 2pl stem"),
    (r"adv\. phrase\.?", "adv multiword-expression"),
    (r"conj\. phrase\.?", "conj multiword-expression"),
    (r"pr\. part\.(?: of \S+)?", "verb pres participle"),
    (r"gerund\.?", "verb ger"),
    (r"pp\.", "verb pp"),
    (r"v\. ?i\.|vi\b\.?", "verb intr"),
    (r"v\. ?t\.|vt\b\.?", "verb tr"),
    (r"caus\.", "caus"),
    (r"pass\.", "pass"),
    (r"adj\b\.?", "adj"),
    (r"adv\.", "adv"),
    (r"postpos[st]*\b\.?", "postp"),
    (r"prepos\.", "prep"),
    (r"pers\. pron\.", "pron personal"),
    (r"pron\.", "pron"),
    (r"num\b\.?", "num"),
    (r"ord\.", "ord"),
    (r"conj\.", "conj"),
    (r"interj\.|excl\.", "interj"),
    (r"interrog\.", "interr"),
    (r"rel\.", "relative"),
    (r"indef\.", "indef"),
    (r"demonstr\.", "demonstrative"),
    (r"reflx\.", "refl"),
    (r"part\.", "part"),
    (r"prefix\b", "prefix"),
    (r"suffix\b", "suffix"),
    (r"indecl\.|ind\.|expl\.", "indecl"),
    (r"noun\b", "noun"),
    (r"hon\.", "honorific"),
    (r"onomato\.", "onomatopoeia"),
    (r"id\.", "multiword-expression"),
    (r"(?:of )?(gen|instr|loc|dat|abl|nom|voc)\.", "{case}"),
    (r"sg\.", "sg"),
    (r"pl\.", "pl"),
    (r"\b([mfn])\.", "{gender}"),
]
PRONOUN = re.compile(r"(?:(?P<case>gen|instr|nom)\. )?(?:(?P<number>sg|pl)\. )?(?:(?P<gender>[mf])\. )?(?:of )?"
                     r"(?P<person>I{1,2}) pers\. pron\.(?: (?P<case2>nom)\.)?(?: (?P<number2>sg|pl)\.)?(?: (?P<gender2>[mf])\.)?")
FINITE = re.compile(r"(?P<tense>pr|pres|past|imp)\.? (?P<person>I{1,3}) pers\. (?P<number>sg|pl)\.")
FORM_OF = re.compile(r" of (?P<word>(?:Sk\. )?√?[^\s.,]+)(?:\. See \S+|, to [a-z]+)?\.?$")
NO_NOUN = {"adj", "pron", "num", "verb", "ord", "adv", "postp"}


@dataclass
class Label:
    tags: list[str] = field(default_factory=list)
    see: str = ""                                          # the word that the article refers to
    form_of: str = ""                                      # ghāya: this is a form of it
    sect: bool = False                                     # (M.), a technical term of the Mahānubhāvas
    figurative: bool = False
    notes: list[str] = field(default_factory=list)
    unread: str = ""


def label(text: str) -> Label:
    """``m. pl. See X.`` → tags, reference and remarks."""
    out = Label()
    text = re.sub(r"\(For the various forms[^)]*\)+", "", text)
    if found := re.search(r"\bSee (.+?)\.?$", text):
        out.see, text = found[1].strip(" ."), text[: found.start()].strip()
    for mark, note in (("(M.)", ""), ("(met.)", ""), ("(Ayur.)", "a term of Ayurveda"),
                       ("(in compounds with other numbers)", "in compounds with other numbers")):
        if mark in text:
            text = text.replace(mark, " ")
            out.sect |= mark == "(M.)"
            out.figurative |= mark == "(met.)"
            out.notes += [note] if note else []
    if "poten." in text:
        text = text.replace("poten.", "")
        out.notes.append("potential form")
    if "?" in text:
        out.notes.append("the dictionary marks the " + ("gender" if re.search(r"\b[mfn]\.\?", text) else "word class") + " as uncertain")
        text = text.replace("?", "")
    if found := FORM_OF.search(text):
        if "pers. pron" not in found[0] and found["word"] not in ("dat", "instr", "abl", "loc"):
            out.form_of, text = found["word"], text[: found.start()]
    tags: list[str] = []
    if found := PRONOUN.search(text):
        g = found.groupdict()
        number = g["number"] or g["number2"] or ""
        tags += ["pron", "personal", PERSONS[g["person"]] + number if number else {"I": "first-person", "II": "second-person"}[g["person"]]]
        tags += [CASES[c] for c in (g["case"] or g["case2"],) if c] + [x for x in (g["gender"] or g["gender2"],) if x]
        if not out.tags and "base for" not in text:
            text = text.replace(found[0], " ", 1)
        else:
            tags = []
    if found := FINITE.search(text):
        tags += ["verb", TENSES[found["tense"]], PERSONS[found["person"]] + found["number"]]
        text = text.replace(found[0], " ", 1)
    while True:
        for pattern, names in LABELS:
            if found := re.search(pattern, text):
                value = found[1] if found.groups() else ""
                tags += names.format(case=CASES.get(value, ""), gender=value).split()
                text = text[: found.start()] + " " + text[found.end():]
                break
        else:
            break
    out.unread = re.sub(r"\bor\b", "", text).strip(" .,()")
    if GENDERS & set(tags) and not NO_NOUN & set(tags):
        tags.append("noun")
    out.tags = list(dict.fromkeys(tags))
    return out


# Words that the old printers divided at the end of a line: "butter- milk" is "buttermilk", but these keep the hyphen.
HYPHENED = {"other", "higher", "self", "treasure", "fortune", "red", "tat", "ill", "high", "mouth", "hard"}
AUTHORITIES = {"Ko": "Kolte", "R": "Raeside", "Rāj": "Rajvade", "W": "Velingkar", "Moles": "Molesworth",
               "Ṭīkā": "an old commentary", "Ṭīpa": "an old commentary", "Ko., SV": "Kolte", "Dhoṇḍ 1991: 99": "Dhond",
               "MBTK": "a commentary", "in Ko., JP": "Kolte"}
WHOSE = re.compile(r"\((Ko|R|Rāj|W|Moles|Ṭīkā|Ṭīpa|Ko\., SV|Dhoṇḍ 1991: 99)(?:\.?, p\. \d+)?\.?\)")
REFERENCE = re.compile(r"\((?:See|see|cf|for the story, see)\b(?:[^()]|\([^()]*\))*\)|(?<=[a-zā-ỹ])\. (?:See|cf\.) [^()]*(?=\))")
OTHER = re.compile(r"\((?:[Bb]ut\.?|Ko\.:) ?[^()]*(?:\([^()]*\)[^()]*)*\)")
SENTENCE = re.compile(r"\s*\(([A-Z][a-zā-ỹ]+ [^()]{20,}?)\.?\)$")


class Citations:
    """Find where a citation begins in the text after a meaning."""

    inscription = re.compile(rf"{citing.WORD}(?: {citing.WORD})?\.?,? (?:SI|CPI|S\.I|C\.P\.I)\b|{citing.ARADHYA.pattern}|PV\. \(title\)")

    def __init__(self) -> None:
        self.signs = citing.Signs()

    def start(self, text: str) -> int:
        """The place where the first citation begins, or the length of the text."""
        best = len(text)
        if found := self.inscription.search(text):
            best = found.start()
        for found in citing.SIGN.finditer(text):
            if found.start() >= best:
                break
            if (self.signs.text(found[1]) and re.match(r"[\s,.]*(?:\d|l\. ?\d|[IVX]+\b)", text[found.end():])
                    and (found.start() == 0 or text[found.start() - 1] in " .(")):
                return found.start()
        return best


@dataclass
class Wording:
    meaning: str = ""
    whose: str = ""                                        # the meaning is somebody else's: Kolte
    other: bool = False                                    # "(But Ko.: …)" stands there
    note: str = ""                                         # a sentence in brackets that explains the meaning


def unbalanced(text: str) -> str:
    """Drop brackets and quotation marks that have no partner."""
    out, open_at = [], []
    for letter in text:
        if letter == "(":
            open_at.append(len(out))
        elif letter == ")":
            if not open_at:
                continue
            open_at.pop()
        out.append(letter)
    for at in reversed(open_at):
        del out[at]
    return "".join(out)


def english(text: str, cited: Citations) -> Wording:
    """The English of one sense without citations, references and remarks on other opinions."""
    out = Wording()
    text = unicodedata.normalize("NFC", text).replace("{", "").replace("}", "").replace("’", "'").replace("‘", "'")
    if OTHER.search(text):
        out.other, text = True, OTHER.sub(" ", text)
    text = REFERENCE.sub(" ", text)
    if found := WHOSE.search(text):
        out.whose, text = AUTHORITIES[found[1]], WHOSE.sub(" ", text)
    text = text[: cited.start(text)]
    text = re.sub(r"\(\s*(?:w\.r\. for\s*)?(?:«[^»]*»\s*;?\s*)+\)|«[^»]*»", " ", text)
    text = text.replace("[", "(").replace("]", ")")
    text = re.sub(r"\((?:met|fig)\.\)", "(figuratively)", text)
    text = re.sub(r"\bcaus\.\)", "causative)", text)
    text = re.sub(r"([A-Za-zĀ-ỹ]+)- ([a-zĀ-ỹ]+)", lambda m: m[1] + ("-" if m[1].casefold() in HYPHENED else "") + m[2], text)
    text = re.sub(r"\s+", " ", unbalanced(text)).strip()
    text = re.sub(r"\s+([;,.!?)])", r"\1", re.sub(r"\(\s+", "(", text))
    text = re.sub(r"^(?:[.,;:)!]\s*)+", "", text)
    text = re.sub(r"(?<=[a-z]{3})\. (?=\([a-z])", " ", re.sub(r"(?<=[a-z]{4})\. (?=[a-z]+ )", "; ", text.replace("postpos.", "postposition")))
    if text.count("'") % 2:
        text = re.sub(r"(?<=[\s.;])'$", "", text) if re.search(r"[\s.;]'$", text) else re.sub("^'", "", text)
    text = re.sub(r"(?:\s*[;,:.])+$", "", text.strip())
    if found := SENTENCE.search(text):
        out.note, text = found[1], text[: found.start()].strip(" .")
    if found := re.fullmatch(r"\(((?:[^()]|\([^()]*\))*)\)", text):   # (a vocative)
        text = found[1].strip(" .")
    out.meaning = text + ("." if re.search(r"\b(?:etc|i\.e|A\.D)$", text) else "")
    return out


def table(name: str) -> dict[tuple[str, str], dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return {(row["Article"], row["Sense"]): row for row in csv.DictReader(stream)}
