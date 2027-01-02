"""What the book says of a word besides its meaning: its other forms, how a verb is inflected, how the word is accented."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from spelling import bare, nfc, solid
from verbs import ALSO

HERE = Path(__file__).parent
ACCENTED = "\u0300\u0301\u0302\u0306"
VOWEL_END = rf"(?:[a-zṅñṭḍṇśṣṛ]{{0,5}}(?:ā|ī|ū|a|i|u)(?:n?k)?[āīū]?[{ACCENTED}]*)"
ENDING = re.compile(rf"-?{VOWEL_END}")
SPACED = re.compile(r"(?<=[a-zṇṛā]) ?- ?(?=[iīāa])")
SHORT = (("wk.", "weak"), ("fr.", "from"), ("der.", "derivative"), ("Pr.", "Prakrit"), ("prob.", "probably"), ("Lat.", "Latin"), ("cp.", "compare"), ("perh.", "perhaps"), ("sts.", "sometimes"),
         ("gnly.", "generally"), ("orig.", "originally"), ("v. r.", "various reading"), ("w.", "with"), ("gr.", "grammar"), ("Gk.", "Greek"), ("nm.", "nominative"), ("cs.", "causative"), ("ps.", "passive"),
         ("intv.", "intensive"), ("ac.", "accusative"), ("pp.", "past participle"), ("pr.", "present"), ("ft.", "future"), ("pf.", "perfect"), ("aor.", "aorist"), ("cpv.", "comparative"), ("spv.", "superlative"), ("pt.", "participle"), ("gd.", "gerund"), ("inf.", "infinitive"), ("des.", "desiderative"),
         ("impf.", "imperfect"), ("impv.", "imperative"), ("sbj.", "subjunctive"), ("prn.", "pronoun"), ("den.", "denominative"), ("lc.", "locative"), ("in.", "instrumental"), ("ab.", "ablative"), ("g.", "genitive"),
         ("d.", "dative"), ("pl.", "plural"), ("sg.", "singular"), ("du.", "dual"), ("fp.", "future passive participle"), ("n.", "neuter"), ("m.", "masculine"), ("f.", "feminine"),
         ("v.", "see"), ("abs.", "absolutive"), ("abst. ɴ.", "abstract noun"), ("prs.", "person"), ("act.", "active"), ("rel.", "relative"), ("a.", "adjective"), ("ad.", "adverb"), ("RV.¹", "once in the Rigveda"),
         ("RV.", "Rigveda"), ("AV.", "Atharvaveda"), ("V.", "Vedic"), ("C.", "Classical"), ("E.", "Epic"))
CLASS = re.compile(r"class \d+(?: \(.*\))?")
VOICE = re.compile(r"(?:active|middle|passive)\b(?: \(.*\))?")


def by_hand() -> dict[tuple[str, str, str], str]:
    with open(HERE / "remarks.csv", encoding="utf-8", newline="") as f:
        return {(r["Article"], r["Form"], r["Said"]): r["Note"] for r in csv.DictReader(f)}


def full(text: str) -> str:
    """Abbreviations written out."""
    for short, long in SHORT:
        text = re.sub(rf"(?<![\w.]){re.escape(short)}(?!\w)", long, text)
    return text


def in_words(text: str) -> str:
    """What the book says of a word's origin, without its marks: ‹dvi‿ap-a›, ‹strong form of √ vah —˚›."""
    text = text.replace("‿", "-").replace("ʼ", "'").replace("˚—", "at the beginning of a compound").replace("—˚", "at the end of a compound")
    return full(text).replace(", which see", "")


def whole(ending: str) -> str:
    return "-" + nfc(ending.strip(" -")).replace("-", "")


def within(text: str) -> str:
    """An ending without the hyphen that divides it: ‹i-kā›, ‹r-ī›, ‹-yá›."""
    return text[:1] + text[1:].replace("-", "")


def endings(text: str) -> list[str] | None:
    """‹ā, ī› and ‹-antī or ī́› as a list, or nothing if something else stands there."""
    parts = [within(p) for p in re.split(r",? (?:or|and|&) |, ", SPACED.sub("-", text.strip()).strip()) if p]
    return [whole(p) for p in parts] if parts and all(ENDING.fullmatch(nfc(p)) for p in parts) else None


def second(said: str, form: str, tags: list[str] = ()) -> str:
    """‹or á› and ‹feminine ā, ī›: the other forms that stand beside a word."""
    text = said.strip(" ,;.")
    if text.startswith("of "):
        ending = re.search("(iṣṭha|īyas)$", bare(form))
        return ({"iṣṭha": "superlative ", "īyas": "comparative "}[ending[1]] if ending else "feminine " if "f" in tags else "from ") + (text if ending or "f" in tags else joined(text[3:]))
    word, letters = solid(form), bare(solid(form))
    compound = re.fullmatch(r"(?:feminine |adjective )?at the end of a compound,? ?(?:adjective)?,? ?(feminine )?(.*?)(?:,? feminine)?|adjective at the end of a compound,? (feminine )?(.*)", text)
    if compound:
        got = endings(compound[2] or compound[4] or "")
        if got:
            return ("at the end of an adjective compound, feminine in " if any(re.search("[āīū]", bare(g)) for g in got) else "at the end of an adjective compound in ") + ", ".join(got)
    m = re.fullmatch(r"(?:feminine )?(.*?)(,? feminine)?", text)
    got = endings(m[1])
    if got is None and m[2] and text.startswith("also ") and endings(m[1][5:]):
        return "also feminine in " + ", ".join(endings(m[1][5:]))
    if got and (text.startswith("feminine ") or m[2] or all(re.search("[āī][" + ACCENTED + "]*$", nfc(g)) for g in got)):
        return "feminine in " + ", ".join(got)
    m = re.fullmatch(r"(or|also) ([^ ,;]+)", text)
    if m:
        said, plain = m[2], bare(m[2]).strip("-")
        if ENDING.fullmatch(nfc(within(said))) and not said.endswith("-"):
            said = within(said)
        if said.endswith("-") and letters.startswith(plain) or not said.endswith("-") and letters.endswith(plain):
            return ("also accented " if bare(said) != nfc(said) else "also unaccented " if bare(word) != word else "also ") + (said if said.endswith("-") else whole(said))
        if ENDING.fullmatch(nfc(said)):
            return f"also in {whole(said)}"
    m = re.fullmatch(r"nominative (-?[a-zāṭṅḥ]{1,2})", text)
    if m:
        return f"nominative in {whole(m[1])}"
    return joined(full(text))


def inflected(grammar: list[str]) -> str:
    """‹class 4, active, ṛdhya, class 5, active, ṛdh-nóti› as ‹present: class 4, active: ṛdhya; class 5, active: ṛdhnóti›."""
    out, head, forms = [], [], []

    def close() -> None:
        if head or forms:
            out.append(", ".join(head) + (": " if head and forms else "") + ", ".join(forms))
    for g in grammar:
        if g.startswith(ALSO):                         # ‹active (Vedic); also śrāváya, active (Vedic, classical)›
            close()
            head, forms = [ALSO + joined(g.removeprefix(ALSO))], []
        elif CLASS.fullmatch(g) or VOICE.fullmatch(g):
            if forms or CLASS.fullmatch(g) and any(CLASS.fullmatch(h) for h in head) and not out:
                close()
                head, forms = [], []
            head.append(g)
        else:
            forms.append(joined(g))
    close()
    return full("; ".join(out))


def joined(text: str) -> str:
    """The Sanskrit words of a remark without the hyphens that only divide them; an English word in ‹…› keeps its own."""
    def one(found: re.Match) -> str:
        word = found[0]
        if word[0] == "‹" or re.search("[A-ZĀŚṚ]", word):
            return word
        return word[0] + solid(word[1:]) if word[0] == "-" else solid(word)
    return re.sub(r"‹[^›]*›|(?:(?<=\s)|^|(?<=\())[^\s()‹]*[\w\u0300-\u0306][-‿]\w[^\s()]*", one, text)


ROMAN = {"Ⅰ": 1, "Ⅱ": 2, "Ⅲ": 3, "Ⅳ": 4, "Ⅴ": 5, "Ⅵ": 6, "Ⅶ": 7, "Ⅷ": 8, "Ⅸ": 9, "Ⅹ": 10}


def verbal(said: str, kind: str) -> str:
    """‹passive kriyáte›, ‹der. of √ mṛj›, and the present stem that a verb has after its prefix: ‹-ṣiñcati›."""
    text = re.sub("[" + "".join(ROMAN) + r"]\.", lambda m: f"class {ROMAN[m[0][0]]}", said.strip(" ,;."))
    if kind == "shapes" or re.fullmatch(r"-[^\s,]+(?:, -[^\s,]+)*", text):
        return "present " + ("in " if text.startswith("-") or kind == "shapes" and not re.match("pál|uc", text) else "") + ", ".join("-" * (kind == "shapes" and not re.match("pál|uc|-", p)) + joined(p) for p in text.split(", "))
    return joined(full(text))
