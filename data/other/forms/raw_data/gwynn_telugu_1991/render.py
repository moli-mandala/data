"""Turn marked text into what the tables hold: plain glosses, notes in HTML, usage lines in Markdown."""

from __future__ import annotations

import re

import labels
import parse
from parse import B0, B1, I0, I1, S0, S1
from spelling import house

ROUND = str.maketrans("[]", "()")
SUPERSCRIPT = str.maketrans("0123456789,", "⁰¹²³⁴⁵⁶⁷⁸⁹,")
# Gwynn's abbreviations in English sentences: someone, something, one's, oneself.
PERSON = re.compile(
    r"\bs\.\s?(?P<who>[og])(?:\.?\s?(?P<whose>['’]s)\b|\b\.?)|\bo\.?\s?(?P<ones>['’]\s?s)\b|\bo\.\s?(?P<self>s)\b(?!\.[og]\b)\.?|\bo\.(?=\s)"
)
WORDS = [
    (r"\besp\.", "especially"), (r"\bgen\.", "generally"), (r"\blit\.", "literally"), (r"\bref\.", "reference"), (r"\bopp\.", "opposite"),
    (r"\bcolloq\b\.?", "colloquial"), (r"\btr\.", "transitive"), (r"\bintr\.", "intransitive"), (r"\binterj\.", "interjection"), (r"\bfig\.", "figurative"), (r"\bfut\.", "future"), (r"\bvbl\.", "verbal"), (r"\badj\.(?= suffix)", "adjective"),
    (r"\bvbs\.", "verbs"), (r"\bvb\.", "verb"), (r"\bpron\.", "pronoun"), (r"\bsing\.(?= pron| or pl)", "singular"), (r"\bpl\.", "plural"), (r"\bn\.", "noun"),
    (r"\b(i\.e|e\.g|cf|viz)\b(?!\.)", r"\1."), (r"\s*\.{3,}\s*", " … "),
    # "to nip[off]": the bracket holds a word, not an ending
    (r"\b(woven|auxiliary|repeal|nip|amount|close|chop|share|by|clean|clench|too|very|even|talk|improve|listen|not)(?=[(\[]"
     r"(?:rug|verb|law|off|of|to|out|means|up|fist|much|more|about|on|being)\b)", r"\1 "),
]
ENDS_SENTENCE = re.compile(r"\.(?=\s+[A-Z])")


def english(text: str) -> str:
    """English text with Gwynn's abbreviations written out and his square brackets made round."""
    def person(match: re.Match) -> str:
        if match["who"]:
            full = ("someone" if match["who"] == "o" else "something") + ("'s" if match["whose"] else "")
        else:
            full = "one's" if match["ones"] else "oneself" if match["self"] else "one"
        return full + ("." if ENDS_SENTENCE.search(match.string, match.end() - 1, match.end() + 3) else "")

    text = PERSON.sub(person, text)
    for pattern, full in WORDS:
        text = re.sub(pattern, full, text)
    return text.translate(ROUND)


NAMES = {
    "n": "noun", "adj": "adjective", "adv": "adverb", "v.i": "intransitive verb", "v.t": "transitive verb", "v": "verb", "vb": "verb",
    "pron": "pronoun", "interj": "interjection", "conj": "conjunction", "p.p": "postposition", "onom": "onomatopoeic", "suffix": "suffix",
    "intr": "intransitive", "tr": "transitive", "masc": "masculine", "fem": "feminine", "neut": "neuter", "mod": "in modern usage",
    **{short: name for short, (_, name) in labels.REGISTER.items() if short != "lit"}, **labels.FIELDS,
}


def label(text: str, bracketed: bool = False) -> str:
    """The words of an italic label. One that only classes the word or its use goes into brackets."""
    atoms = re.sub(r"\.(?=[A-Za-z]{2})", ". ", text).replace(" and ", " ").strip(" .,:").split()
    names = [NAMES.get(atom.strip(".,")) for atom in atoms]
    if names and all(names):
        return ", ".join(names) if bracketed else f"({', '.join(names)})"
    return english(labels.expand(text))


def convert(text: str, before: str, after: str) -> str:
    """Marked text with Telugu words between ``before`` and ``after``."""
    text = re.sub(rf"([a-z]){I0}\.(?!\w)", rf"\1.{I0}", text)                       # the full stop of an abbreviation
    out, at = [], 0
    for match in re.finditer(rf"{B1}([^{B0}]*){B0}|{I1}([^{I0}]*){I0}|{S1}([^{S0}]*){S0}", text):
        out.append(english(text[at : match.start()]))
        if match.group(1) is not None:
            word = match.group(1)
            lead, trail = word[: len(word) - len(word.lstrip())], word[len(word.rstrip()) :]
            out.append(lead + (before + house(word.strip()).translate(ROUND) + after if word.strip() else "") + trail)
        elif match.group(2) is not None:
            before_it = text[: match.start()].rstrip()
            out.append(label(match.group(2), before_it.endswith("(") or before_it.count("(") > before_it.count(")")))
        else:
            out.append(match.group(3).translate(SUPERSCRIPT))
        at = match.end()
    out.append(english(text[at:]))
    joined = re.sub(r"\s+", " ", "".join(out))
    return re.sub(r"\s+([,;:])", r"\1", re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", joined))).strip()


def plain(text: str) -> str:
    """For a gloss: no marks at all."""
    text = convert(text, "", "")
    text = re.sub(r"(?<!\betc)(?<!\bsp)\.\)$", ")", text)
    if text.endswith(".") and not re.search(r"(?:\betc|\bsp|\bi\.e|\be\.g|\b[A-Z]|\b[ap]\.m)\.$", text):
        text = text.rstrip(".")
    return text.strip(" ,;:")


def html(text: str) -> str:
    """For a note: Telugu words in <i>."""
    return convert(text, "<i>", "</i>").strip(" .,;")


def markdown(text: str) -> str:
    """For a usage line: Telugu words between asterisks."""
    return convert(text, "*", "*").strip(" ;")


def named(words: list[tuple[str, str]]) -> str:
    return ", ".join(f"<i>{house(word).translate(ROUND)}</i>{homonym.translate(SUPERSCRIPT)}" for word, homonym in words)
