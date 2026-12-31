"""The line on the origin of each word: the languages that Gundert names before it, and then his remarks."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from book import Book, Word
from gloss import Glosses, Meaning
from labels import DRAVIDIAN, LANGUAGES
from malayalam import LETTER
from remarks import Foreign, spell_out
from words import translit

ALL = {"5": DRAVIDIAN, "4": DRAVIDIAN, "aM": ("Malayalam",), "Tdbh": ("Sanskrit",)}
DONORS = ("Sanskrit", "Arabic", "Persian", "Hindustani", "Dakhini", "Marathi", "Bengali", "Gujarati", "Portuguese", "English", "French", "Dutch",
          "Syriac", "Turkish", "Hebrew", "Malay", "Chinese", "Sinhala")
TAGS = {"Hindustani": "Hindi"}                                        # Jambu's name of the language where it is another one
SOUNDS = {"ϰ": "kh", "χ": "kh", "č": "ch", "ǰ": "j", "š": "sh", "ʽ": "ʿ", "ń": "n", "ǹ": "n", "'": "ʿ"}
LETTERS = {name: SOUNDS for name in ("Arabic", "Persian", "Turkish", "Syriac", "Hebrew")} | {
    name: {"č": "c", "ǰ": "j", "š": "ś", "ń": "ñ", "ǹ": "n"} for name in ("Hindustani", "Dakhini", "Marathi", "Bengali", "Gujarati")}
INDIAN = {"č": "c", "ǰ": "j", "ń": "ñ", "ǹ": "n", "γ": "g", "r\u0300": "ṟ", "ω": "ō", "\u0313": ""}                 # in Dravidian and Sanskrit words that he prints in Latin letters
FOREIGN = re.compile("|".join(INDIAN))
QUOTED = re.compile(rf"\b({'|'.join(LETTERS)})((?:, [A-Z][a-z]+)*) <i>([^<]*)</i>")
ANALYSIS = re.compile(r"⟨|^(?:trans|VN|Voc|caus|part|p\. ?p|pass\. part|desid|desider|superl|intens|Imp|Imper|Instr|adv|hon|v\. ?[acnt]|CV|radic|Tdbh)\b")      # no meaning but a remark on the form
UNSURE = re.compile(r"\b(?:perhaps|probably|or)\b|\?")


def foreign_word(language: str, word: str) -> str:
    """A donor word as Gundert prints it, with the letters of common use: ``ϰarǰ`` is kharj, ``ǰama'`` jamaʿ."""
    word = re.sub("([aeiou])\u0313", r"ʿ\1", word.strip(" ,.;:").lower())                      # a̓dālat
    for letter, plain in LETTERS.get(language, {}).items():
        word = re.sub(r"'(?!l)", plain, word) if letter == "'" else word.replace(letter, plain)
    return word


def names(word: Word) -> list[str]:
    """The languages printed before a word, without Malayalam."""
    out: list[str] = []
    for code in word.par.languages:
        for name in ALL.get(code) or (LANGUAGES[code],):
            if name != "Malayalam" and name not in out:
                out.append(name)
    return out


class Origins:
    def __init__(self, book: Book, glosses: Glosses, folder: Path):
        self.book, self.glosses, self.foreign = book, glosses, Foreign(folder)
        self.main = {(word.page, word.entry): word for word in reversed(book.words) if not word.run}
        self.fixed: dict[tuple[int, int, int, int], str] = {}
        self.used: set[tuple[int, int, int, int]] = set()
        with (folder / "origins.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                self.fixed[int(row["page"]), int(row["entry"]), int(row["paragraph"]), int(row["remark"])] = row["text"]

    def _fixed(self, word: Word, number: int) -> str | None:
        where = word.page, word.entry, word.paragraph, number
        if word.run or where not in self.fixed:
            return None
        self.used.add(where)
        return self.fixed[where]

    def spelled(self, word: Word, text: str) -> str:
        near = {name: translit(there[word].native) if word in there else "" for name, there in (("prec", self.glosses.before), ("foll", self.glosses.after))}
        languages = word.par.languages or self.main[word.page, word.entry].par.languages
        old = "S" in languages and "Tdbh" not in languages
        plain = spell_out(text, word.native, f"{word.page}:{word.entry}:{word.paragraph}", self.foreign, self.book.known, near, old)
        plain = QUOTED.sub(lambda m: f"{m.group(1)}{m.group(2)} <i>{foreign_word(m.group(1), m.group(3))}</i>", plain)
        plain = re.sub(r"<i>[^<]*</i>", lambda m: FOREIGN.sub(lambda letter: INDIAN[letter.group(0)], m.group(0)), plain)
        plain = re.sub(r"<i>√ ?", "root <i>", plain)
        return re.sub(r",?\?</i>\??", "</i>?", plain).replace(",?", "?")

    def remarks(self, word: Word) -> list[str]:
        """Gundert's remarks on the origin of a word, each written out."""
        out = []
        for number, text in enumerate(word.par.origin, 1):
            fixed = self._fixed(word, number)
            plain = self._read(word, text) if fixed is None else fixed
            if plain and plain not in out:
                out.append(plain)
        literal, fixed = self.glosses.literal(word), self._fixed(word, -1)                 # (part. of ⟨വഹ്⟩) before the meaning
        literal = re.sub(r"^(VN|part|Imper)\.?,?\s*(?=⟨)", r"\1. of ", literal)
        plain = fixed if fixed is not None else self._read(word, literal) if ANALYSIS.search(literal) else ""
        return out + [plain] * bool(plain and plain not in out)

    def literal(self, word: Word) -> str:
        """``literally ‘not falling’``, unless that stands beside the word of the donor language."""
        text = self.glosses.literal(word).strip(" .,;")
        if not text or ANALYSIS.search(text) or self._fixed(word, -1) is not None:
            return ""
        meant = " or ".join(f"‘{part}’" for part in re.findall('["“]([^"”]+)["”]', text)) or f"‘{text.rstrip('?')}’"
        return ("perhaps literally " if text.endswith("?") else "literally ") + meant

    def _read(self, word: Word, text: str) -> str:
        plain = self.spelled(word, text)
        if not plain:
            return ""
        if re.match(r"\s*[—–-]", text) or plain.startswith("and <i>"):                 # (— ⟨രീകം⟩): the word has another form
            return "also " + re.sub(r"^and ", "", plain)
        bare = re.match(r"<i>[^<]*</i>(\??)", plain)
        if not bare or text.lstrip().startswith("⟦"):
            return plain
        rest = plain[bare.end():]
        if word.group and not rest and word.native.startswith(re.sub("[ംൻ]$", "", re.sub(rf"[^{LETTER}]", "", text))):       # only the name of the group
            return ""
        if re.match(rf" \((?:{'|'.join(DRAVIDIAN)})\)(?! ‘)", rest):                     # the word of a sister language
            return plain
        european = re.fullmatch(r"(<i>[^<]*</i>) \((Latin|Greek|German)\)(.*)", plain)
        if european:
            return f"{european.group(2)} {european.group(1)}{european.group(3)}"
        if rest.startswith(" (= ") or rest.startswith(" q. v"):
            return "see " + plain
        return "from " + plain

    # ------------------------------------------------------------------ the line

    def line(self, word: Word) -> str:
        whole = self._fixed(word, 0)
        if whole is not None:
            return whole
        first, rest = self._languages(word), self.remarks(word)
        if first == "from Sanskrit":
            source = next((text for text in rest if text.startswith("from Sanskrit")), "")
            same = next((form for how, refer in word.par.refers if how == "=" for form in re.findall(rf"⟨([{LETTER}]+)⟩", refer)), "")
            if source:
                rest.remove(source)
                first = source
            elif same:                                                                     # Tdbh. = ⟨ദളം⟩
                first = f"from Sanskrit <i>{translit(same, '')}</i>"
        if first == "Sanskrit" and rest and rest[0].startswith("from ") and not rest[0].startswith("from Sanskrit"):
            first = f"Sanskrit, {rest.pop(0)}"
        if first and rest and rest[0].startswith("‘"):                                  # S. (to congeal, see ⟨മൂരി⟩)
            first = f"{first} {rest.pop(0)}"
        line = "; ".join(part for part in [first, *rest] if part)
        literal = self.literal(word)
        if not literal or literal.endswith(line[line.rfind("‘"):] if line.endswith("’") else "|"):
            return line
        return f"{line}, {literal}" if line in ("Sanskrit", "Vedic Sanskrit") else "; ".join(filter(None, (line, literal)))

    def _languages(self, word: Word) -> str:
        found = names(word)
        if not found:
            return ""
        sisters = [name for name in found if name.split()[-1] in DRAVIDIAN]
        if sisters:
            if "Tdbh" in word.par.languages:
                return "from Sanskrit"
            return "also " + ", ".join(found)
        if "Tdbh" in word.par.languages and "S" not in word.par.languages:
            return "from Sanskrit"
        if "Ved" in word.par.languages:
            return "Vedic Sanskrit"
        if found == ["Sanskrit"] or not word.par.donor:
            return ", ".join(found)
        sure, meant = word.par.donor.rstrip("?"), self.glosses.literal(word)
        line = f"{', '.join(found)} <i>{foreign_word(found[0], sure)}</i>" + "?" * word.par.donor.endswith("?")
        return f"{line} ‘{meant.strip()}’" if meant and re.fullmatch(r"[a-z][a-z', -]+", meant) else line

    def loans(self, word: Word) -> list[str]:
        """The languages from which Gundert says that Malayalam has the word."""
        decided = self.book.decision(word, "loan")
        if decided:
            return [TAGS.get(name, name) for name in (LANGUAGES[code] for code in decided.split() if code != "none")]
        found = names(word)
        if any(name.split()[-1] in (*DRAVIDIAN, "Dravidian") for name in found) and "Tdbh" not in word.par.languages:
            found = []
        out = [TAGS.get(name, name) for name in found if name in DONORS]
        if not out:
            for text in self.remarks(word)[:1]:
                if text.startswith("from Sanskrit") and not UNSURE.search(text):
                    out = ["Sanskrit"]
        return out
