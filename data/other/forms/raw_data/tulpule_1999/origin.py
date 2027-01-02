"""Read the origin that stands in square brackets after a headword.

    [Sk. a-vyaṅga-/cf. avyaṅga; aveṅga]     Sanskrit word, its parts joined by hyphens; then other spellings of the headword
    [Sk.]                                   the headword itself is Sanskrit
    [K. aḍḍa-Sk. vastra]                    a compound of a Kannada and a Sanskrit word
    [-Sk. vega]                             the origin of the second part only
    [K. kaṭa/kaḍa]                          two forms of one word
    [Sk. vihvala?; K. bembalu]              two proposals, the first one doubtful
    [onomato.], [w.r. for añcala], [abbrv. of eka]

A hyphen at the end (``Sk. āryā-``) says that the headword has an ending of its own.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

LANGUAGES = {
    "Ved. Sk": "Sanskrit", "Sk": "Sanskrit", "Pā": "Pali", "Pk": "Prakrit", "Ap": "Apabhramsa", "Deś": "Deśī",
    "Guj": "Gujarati", "Koṅk": "Konkani", "Mar": "", "M": "", "K": "Kannada", "Tel": "Telugu", "Tam": "Tamil",
    "Pers": "Persian", "Ar": "Arabic", "Grk": "Greek",
}
LABEL = re.compile(r"(?<![\wĀ-ỹ])(" + "|".join(re.escape(k) for k in LANGUAGES) + r")\.\s*")


@dataclass
class Claim:
    """One word, or a compound, of one language."""

    language: str
    words: str = ""                                       # as printed: "ud √bhū-upaviṣṭa"; "" when it is the headword
    meaning: str = ""                                     # K. tāṭu = collision
    others: list[str] = field(default_factory=list)       # another form of the same word: kaṭa/kaḍa


@dataclass
class Origin:
    proposals: list[list[Claim]] = field(default_factory=list)   # [[K. aḍḍa, Sk. vastra]]; two when the book is not sure
    variants: list[str] = field(default_factory=list)     # the other spellings, "cf. …"
    second: bool = False                                  # only the last part of the headword is explained
    doubt: bool = False
    sound: bool = False                                   # onomato.
    doubled: bool = False                                 # redupl.
    wrong: str = ""                                       # the right reading, if this is a misreading of the manuscript
    short: str = ""                                       # the word of which this is an abbreviation


def tidy(text: str) -> str:
    """The bracket with the slips of DSAL's typing put right: ü for ū in Sanskrit words, a tilde set apart, a blank after a hyphen."""
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFD", text.replace("˜", "\u0303").replace("ṁ", "ṃ")))
    text = re.sub(r"(?<=[a-zāīūṛḷśṣṃḥṅñṇṭḍ\u0303])- (?=√?[a-zāīūṛśṣṇṭḍ])(?!redupl)", "-", text)
    text = re.sub(r"(?<![\wĀ-ỹ])S[Kk] ?\.? (?=√?[a-zāīūṛśṣ])", "Sk. ", text)
    text = re.sub(r"/ +cf", "/cf", text)
    return re.sub(r"(?<=Sk\. )[^;/]*?(?=K\.|Pk\.|Deś\.|[;/]|$)", lambda m: m[0].replace("ü", "ū").replace("ï", "ī"), text)


def split(text: str) -> tuple[str, str]:
    """The origin proper and the list after "cf."."""
    found = re.search(r"(?:/\s*|^)cf\.?\s*(.*)$", text)
    return (text[: found.start()].strip(), found[1].strip()) if found else (text.strip(" /"), "")


# what the book says about the form of the Sanskrit word: "imp. II pers. sg.", "pass.", "pp. of √dā", "redupl.", "caus."
REMARK = re.compile(r"(?:,|\.(?= ))\s*(?:(?:imp|pr|pp|pass|masc|fem|loc|instr|acc|abl|gen|dat|sg|pl|caus|redupl|pers|fut|abs|adj|p|f|n|m|I+)\b"
                    r"[. ]*)+(?:(?:from|of) [^;/-]*)?")
SOUND = re.compile(r"\bonomato\b\.?")


def claims(text: str) -> list[Claim]:
    """The words of one proposal: "K. aḍḍa-Sk. vastra" are two."""
    out, marks = [], list(LABEL.finditer(text))
    for mark, after in zip(marks, [*marks[1:], None]):
        words, _, meaning = text[mark.end(): after.start() if after else len(text)].partition("=")
        words = words.strip(" ,")
        ending = "-" if words.endswith("-") and not after else ""
        first, *others = [w.strip(" .-") for w in words.split("/")]
        out.append(Claim(LANGUAGES[mark[1]], first + (ending if first and not others else ""), meaning.strip(" ,"), others))
    return out


def read(text: str) -> Origin:
    head, others = split(tidy(text))
    out = Origin(variants=[w.strip(" .") for w in re.split(r"[;,]", others) if w.strip(" .")])
    out.doubt = "?" in head
    if found := re.match(r"w\. ?r\.\s*for\s*(?:Sk\.\s*)?(.*)$", head):
        out.wrong = re.split("[,;]", found[1])[0].strip(" ?")
        head = head[found.start(1) + len(out.wrong):].strip(" ,;?") if "Sk. " + out.wrong not in head else "Sk. " + out.wrong
    if found := re.match(r"(?:abbrv\. of|corr\. of)\s*(.*)$", head):
        out.short = re.split(", |; | or | and ", LABEL.sub("", found[1]))[0].strip(" ?")
        head = found[1] if LABEL.match(found[1]) else (re.split("[,;] ", found[1], maxsplit=1) + [""])[1]
    out.sound, out.doubled = bool(SOUND.search(head)), "redupl" in head
    head = re.sub(r",?\s*redupl\.?|\?", "", REMARK.sub("", SOUND.sub("", head)))
    head = re.sub(r"\.?\s*But Moles\.:\s*", "; ", head).strip(" ,;")
    out.second = head.startswith("-") and not out.sound
    out.proposals = [found for proposal in re.split(r";\s*|\s+or\s+", head) if (found := claims(proposal))]
    return out
