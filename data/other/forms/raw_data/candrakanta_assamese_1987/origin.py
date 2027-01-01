"""Read the square bracket in which the dictionary gives a word's origin.

    [সং. গুলিকা]                    Sanskrit gulikā
    [সং. অক্ষোট, হি. আখ্ৰোট]         Sanskrit akṣoṭa, Hindi ākhroṭ
    [অ. তেল + কূৰ (তেল)]             formed from Assamese tel and kūr
    [অ. আলম < সং. আলম্ব]            Assamese ālam, from Sanskrit ālamba
    [সং. আত্ম; তু. অষ্ট্ৰিক ator]       Sanskrit ātma; compare Austric ator

``read`` cuts a bracket into claims, one for each language named, and ``english`` writes it out with English names
and Latin letters.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

from script import SIGNS, VIRAMA, latin, single
from text import printed

LANGUAGES = {
    "Sanskrit": "সং সংস্কৃত সংয় সা স", "Vedic": "বৈদিক", "Prakrit": "প্ৰা প্ৰাকৃ প্ৰাক্ প্ৰাক প্ৰাকৃত প্ৰ", "Pali": "পালি",
    "Apabhramsa": "অপভ্ৰ অপভ্ৰংশ", "Assamese": "অ অস অং অসমীয়া", "Old Assamese": "পু.অ পূ.অ", "Hindi": "হি হিং হ হিন্দী",
    "Western Hindi": "পশ্চিমা.হি", "Bengali": "ব বং বঙ্গ বঙালী", "Nepali": "নেপা নেপালী", "Gujarati": "গুজৰাটী", "Marathi": "মাৰাঠী মৰাঠী",
    "Oriya": "উড়ীয়া উৰীয়া ওড়িয়া", "Arabic": "আ আৰ আৰ্ আৰবী আঁ", "Persian": "ফা পাৰ্চী ফাৰ্চী কা পাৰ্ছী", "Turkish": "তুৰ্কী",
    "Portuguese": "পৰ্টু পৰ্ত্তু পৰ্টুগীজ পটু পৰ্তুগীজ", "English": "ইং ই ইংৰাজী", "French": "ফ", "Dutch": "ওলন্দা", "Greek": "গ্ৰীক্ গ্ৰীক",
    "Hebrew": "ইব্ৰু হিব্ৰুঃ", "Latin": "লাট লাটিন", "Ahom": "আহ আহো আহ্ আহোম", "Tai": "টাই", "Bodo": "বড়ো বডো বৰো বড়ো-কছাৰী কছাৰী",
    "Garo": "গাৰো", "Mishmi": "মিচিমি", "Meitei": "মৈতৈ মণিপুৰী", "Bhutia": "ভুটীয়া ভুটীয়া?", "Tibetan": "তিব্বতী", "Chinese": "চীন চীনা",
    "Tamil": "তামিল", "Austric": "অষ্ট্ৰিক", "Kokborok": "কক", "local": "দেশী", "foreign": "বিদেশী", "Adi": "আদি",
}
NAMES = {single(label): name for name, labels in LANGUAGES.items() for label in labels.split()}
CERTAIN = {"সং", "হি", "ফা", "ইং", "আহ", "আহো", "পৰ্টু", "প্ৰা", "পৰ্ত্তু"}       # labels even before a comma
INDIC = {"Sanskrit", "Vedic", "Prakrit", "Pali", "Apabhramsa"}
OWN = {"Assamese", "Old Assamese"}
IMITATIVE = re.compile(r"^\s*(?:অনুক্?(?:য়)?|অনুকা|অনুকাৰ|অনু|ধ্বন্যাত্মক|ধন্যাত্মক)(?:\.|\s|,|$)|^[^,;]*,\s*অনুক\.")
ECHO = re.compile(r"অনুব্ধ|অনুৰূ")
OR = re.compile(r"\s*(নাইবা|বা)\s+(?=\S)")
COMPARE = re.compile(r"\s*তু(?:\.|\s)\s*")
OLD = re.compile(r"\((?:পু|পূ)\. ?অ\.\) ?|(?:পু|পূ)\. ?অ\.")
AS = "\u0980-\u09ff"
LABEL = re.compile(rf"\s*({'|'.join(sorted((re.escape(k) for k in NAMES), key=len, reverse=True))})(\.◦?|◦\.|:)?(?![{AS}])[\s,]*")
WORD = re.compile(rf"[√*]?\s?[{AS}][{AS}'’=-]*(?:<\?>[{AS}]+)?|-[{AS}]+-?")
FULL = "Arabic Persian Turkish Portuguese English French Dutch Greek Hebrew Latin Ahom Tai Garo Mishmi Meitei Bhutia Tibetan Chinese Tamil Austric".split()
NAMED_ONCE = re.compile(rf"\b({'|'.join(sorted(LANGUAGES, key=len, reverse=True))}) (<i>[^<]*</i>(?: '[^']*')?)((?: [+]|,| or) )\1 ")
REMARKS = {"imitative", "echo word"}                     # in brackets in the English, not as a meaning


@dataclass
class Claim:
    language: str                                        # "" when the bracket names none
    words: list[str] = field(default_factory=list)       # in Assamese script, or Latin letters where DSAL has them
    gloss: str = ""                                      # as printed, in Assamese
    sign: str = ""                                       # what stands before it: + < > , ; = or / for "or" and ~ for "compare"


def prepare(text: str) -> str:
    text = OLD.sub("পু.অ. ", text.replace("পশ্চিমা হি.", "পশ্চিমা.হি.")).replace("◦", "")
    text = re.sub(r"([\u0980-\u09ff])\.\.", r"\1.", text)
    return re.sub(r"\s+", " ", text).strip()


def read(text: str) -> list[Claim]:
    text, out, language, sign, place = prepare(text), [], "", "", 0
    while place < len(text):
        rest = text[place:]
        op = re.match(r"\s*([+<>;,=])\s*", rest)
        label = LABEL.match(rest)
        gloss = re.match(r"\s*\(([^()]*)\)?", rest)
        word = re.match(rf"\s*({WORD.pattern}|[A-Za-z][\w'’.-]*(?: [a-z][\w'’-]*)*)", rest)
        either, compare = out and OR.match(rest), COMPARE.match(rest)
        if op:
            sign, place = op.group(1), place + op.end()
        elif either or compare:
            sign, place = "/" if either else "~", place + (either or compare).end()
            language = "" if compare or either.group(1) == "নাইবা" else language
        elif label and (label.group(2) or NAMES[label.group(1)] in FULL and label.group(1)[1:] or label.group(1) in CERTAIN
                        or (not out and rest[label.end(1):][:1] in ("", ",", " "))):
            language = NAMES[label.group(1)]
            out.append(Claim(language, sign="~" if COMPARE.search(text[:place]) else sign))
            sign, place = "", place + label.end()
        elif gloss:
            if out:
                out[-1].gloss = "; ".join(filter(None, [out[-1].gloss, gloss.group(1).strip()]))
            place += gloss.end()
        elif word:
            value = re.sub(r"\s", "", word.group(1)) if word.group(1)[0] in "√*" else word.group(1).strip()
            if sign in ("<", ">"):
                language = ""                            # the language of the older or younger form is not named
            if sign or not out or (out[-1].words and not value.startswith("-")):
                if sign in ("", None) and out and out[-1].words:         # two words in a row are one name
                    out[-1].words[-1] += " " + value
                    place += word.end()
                    continue
                if not (out and not out[-1].words and sign in ("", ";") and out[-1].language == language):          # "পৰ্টু; cris"
                    out.append(Claim(language, sign=sign))
            out[-1].words.append(value)
            sign, place = "", place + word.end()
        else:
            place += 1
    return [claim for claim in out if (claim.language or claim.words) and claim.words not in (["অনুব্ধ"], ["অনুৰূ"])]


def prose(text: str) -> bool:
    """Whether the bracket holds a remark in Assamese and not an origin."""
    text = re.sub(r"\([^()]*\)", "", text)
    return len(re.findall(rf"[{AS}]+(?![{AS}.])", text)) > 5 and not re.search(r"[+<>]", text) or "।" in text or bool(re.search(r"\b(?:যেনে|(?<!সং\. )বিশেষ)", text))


class Sanskrit:
    """Sanskrit words in Latin letters. The text writes ব for both b and v; a word list tells them apart."""

    def __init__(self, known: set[str]):
        self.known = known

    @staticmethod
    def letters(word: str) -> str:
        """The transliteration with every inherent a, and without the doubling after r (ধৰ্ম্ম → dharma)."""
        word = re.sub(r"^[√*]", "", word).strip("-?")
        text = latin(word.replace("ৱ", "ব"), True) if word else ""
        if word and re.search(f"[{AS}]$", word) and word[-1] not in "".join(SIGNS) + VIRAMA + "ঁংঃৎঅআইঈউঊঋএঐওঔ" and not text.endswith("a"):
            text += "a"
        text = text.replace("ẏ", "y").replace("ṛh", "ḍh").replace("ṛ", "ḍ").replace("v", "b")
        text = re.sub(r"r([kgcjṭḍtdpbmyṇ])\1", r"r\1", text)
        return re.sub(r"r([kgcjṭḍtdpb])\1h", r"r\1h", text)

    def readings(self, word: str) -> list[str]:
        text = self.letters(word)
        places = [m.start() for m in re.finditer("b(?!h)", text)]
        out = []
        for choice in itertools.product("vb", repeat=min(5, len(places))):
            letters = list(text)
            for i, c in zip(places, choice):
                letters[i] = c
            out.append("".join(letters))
        return out

    def best(self, word: str) -> str:
        from match import sanskrit
        options = self.readings(word)
        for option in options:
            if any(sanskrit(option + end) in self.known for end in ("",)):
                return option
        text = options[0]                                # v, but b after m and before voiced stops
        return re.sub(r"(?<=m)v|v(?=[bdj])|^v(?=[aā]h|uddh|r̥h|andh|rahm|ī?j|āl|al)", "b", text)

    def write(self, word: str) -> str:
        mark = re.match(r"^[√*]?", word).group(0)
        return mark + self.best(word) + ("-" if word.endswith("-") else "") + ("?" if word.endswith("?") else "")


def modern(word: str) -> str:
    """A word of another language in Assamese letters: the final a is left out."""
    mark = re.match(r"^[√*]?", word).group(0)
    if not re.search(f"[{AS}]", word):
        return word
    return mark + "-".join(latin(part) if part else "" for part in re.sub(r"^[√*]", "", word).split("-"))


def english(text: str, sanskrit: Sanskrit, glosses: dict[str, str]) -> str:
    """The bracket in English: ``Sanskrit <i>gulikā</i>``. Longer remarks in Assamese are left to the article's text."""
    if IMITATIVE.search(text):
        return "imitative"
    if prose(text):
        return ""
    out = ""
    for claim in read(text):
        name = {"local": "local (deśī) word"}.get(claim.language, claim.language)
        words = [
            sanskrit.write(word) if claim.language in INDIC else
            " ".join(modern(printed(w) if claim.language in (*OWN, "") else w) for w in word.split(" ")) for word in claim.words
        ]
        shown = " ".join(filter(None, [name, ", ".join(f"<i>{word}</i>" for word in words)]))
        gloss = glosses.get(claim.gloss, "") if claim.gloss else ""
        if gloss:
            shown += f" ({gloss})" if gloss in REMARKS else f" '{gloss}'"
        shown = "compare " * (claim.sign == "~") + shown
        sign = {"+": " + ", "<": " < ", ">": " > ", "=": " = ", ",": ", ", "/": " or "}.get(claim.sign, "; ")
        if out and claim.language and claim.sign in (",", ";") and out.endswith(claim.language):
            sign = ", "
        out += (sign if out else "") + shown
    # a language named once holds for the words after it
    return NAMED_ONCE.sub(r"\1 \2\3", out)
