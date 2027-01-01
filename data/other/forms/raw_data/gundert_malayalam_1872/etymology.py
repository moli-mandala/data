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
from words import distance, joined, skeleton, translit

ALL = {"5": DRAVIDIAN, "4": DRAVIDIAN, "aM": ("Malayalam",), "Tdbh": ("Sanskrit",)}
DONORS = ("Sanskrit", "Arabic", "Persian", "Hindustani", "Dakhini", "Marathi", "Bengali", "Gujarati", "Portuguese", "English", "French", "Dutch",
          "Syriac", "Turkish", "Hebrew", "Malay", "Chinese", "Sinhala")
TAGS = {"Hindustani": "Hindi"}                                        # Jambu's name of the language where it is another one
SOUNDS = {"ϰ": "kh", "χ": "kh", "č": "ch", "ǰ": "j", "š": "sh", "ʽ": "ʿ", "ń": "n", "ǹ": "n", "'": "ʿ"}
LETTERS = {name: SOUNDS for name in ("Arabic", "Persian", "Turkish", "Syriac", "Hebrew")} | {
    name: {"č": "c", "ǰ": "j", "š": "ś", "ń": "ñ", "ǹ": "n"} for name in ("Hindustani", "Dakhini", "Marathi", "Bengali", "Gujarati")}
INDIAN = {"č": "c", "ǰ": "j", "š": "ś", "ë": "ē", "ń": "ñ", "ǹ": "n", "γ": "g", "r\u0300": "ṟ", "ω": "ō", "\u0313": ""}                 # in Indian (and Greek) words that he prints in Latin letters
FOREIGN = re.compile("|".join(INDIAN))
QUOTED = re.compile(rf"\b({'|'.join(LETTERS)})((?:, [A-Z][a-z]+)*) <i>([^<]*)</i>")
ANALYSIS = re.compile(r"⟨|^(?:trans|VN|Voc|caus|part|p\. ?p|pass\. part|desid|desider|superl|intens|Imp|Imper|Instr|adv|hon|v\. ?[acnt]|CV|radic|Tdbh)\b")      # no meaning but a remark on the form
CODE = rf"(?:{'|'.join(sorted(LANGUAGES, key=len, reverse=True))}|[54])\b"
BARE = re.compile(rf"\(?(?:also |= ?)?((?:{CODE}[.,\s&]*)+)(?:(?:also|=|V[12]|So|SoM|Palg)\b[.\s]*|=\s*)*\)?")          # ``T. M.`` behind a meaning
CODED = re.compile(rf"(?:=\s*)?(?:prh\.|prob\.|perh\.|hence|whence|better|rather|as if|orig\.|also|so also|as|in(?= [A-Z])|cfr\.|comp\.)?\s*(?:{CODE}\.|{CODE}(?=\s*⟨)|fr\.|from|√|p\. ?p\.|part\.|pass\. part|obl\.|(?:I|II|III|IV)\. ⟨"
                   r"|VN\.|CV\.|caus\.|desid)")                             # ``(T. ⟨X⟩ to cut)``, ``fr. ⟨X⟩``
SANSKRIT_NAME = re.compile(rf"=?\s*⟨([{LETTER}]+(?: [{LETTER}]+)?)⟩ S\.")
UNSURE = re.compile(r"\b(?:perhaps|probably|or)\b|\?")
# Sanskrit roots that the book prints without the sign that they end in a consonant: (കൎഷ), (നമ)
ROOTS = set("""āp ardh ās bah bandh bādh bhar bharj bhāṣ bhuj chad darp darś dhāv har hlād hr̥ṣ īkṣ īś jakṣ juṣ kāṅkṣ karś karṣ kath labh lap lih liṅg lip mad mud
               mūrch nah nam pad pij prach prāch prath rabh rādh ram riś r̥j ruh sañj sar śās sidh śiṣ skand śliṣ śram sraj śvas śvit tar turv tvac ud uj vah vaj vas
               viś yam yas yudh""".split())
ROOT = re.compile(r"((?:^|\b(?:from|root) |[+=] )<i>)([^<]+)a(?=</i>)")
WORD = r"<i>[^<]*</i>(?: ‘[^’]*’)?"
EUROPEAN = "Latin|Greek|German|English|French|Portuguese|Dutch|Italian"
ANCIENT = re.compile(r"(^|; |, |\d: )(Latin|Greek|German|English) (?=<i>)")
SISTER = re.compile(rf"(\b(?:from|of) {WORD}|= {WORD}), (?=(?:{'|'.join(DRAVIDIAN)})\b)")


def parted(line: str) -> str:
    """The line with a stop before the words that are only compared: ``from div; compare Latin Deus``, ``= iruttu; Telugu lē``."""
    def compared(found: re.Match) -> str:
        before, name = line[:found.start()], found.group(2)
        inner = re.search(rf"(?:{WORD}|[’?])$", before)
        if found.group(1) == ", " and (not inner or re.search(rf"\b(?:{EUROPEAN}) {WORD}(?:, {WORD})*$", before)):
            return found.group(0)                                                          # one of several European words
        if not before or name == "English" and found.group(1) != ", ":                     # a loan from English
            return found.group(0)
        return f"{'; ' if found.group(1) == ', ' else found.group(1)}compare {name} "

    return SISTER.sub(r"\1; ", ANCIENT.sub(compared, line))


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
        heads = [word for word in book.words if not word.run and not word.step]
        self.before = glosses.before | dict(zip(heads[1:], heads))                          # ``prec.`` at a main word is the main word before it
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

    def spelled(self, word: Word, text: str, single: bool = False) -> str:
        near = {name: translit(there[word].native) if word in there else "" for name, there in (("prec", self.before), ("foll", self.glosses.after))}
        languages = word.par.languages or self.main[word.page, word.entry].par.languages
        old = "S" in languages and "Tdbh" not in languages and not single
        plain = spell_out(text, word.native, f"{word.page}:{word.entry}:{word.paragraph}", self.foreign, self.book.known, near, old)
        plain = QUOTED.sub(lambda m: f"{m.group(1)}{m.group(2)} <i>{foreign_word(m.group(1), m.group(3))}</i>", plain)
        plain = re.sub(r"<i>[^<]*</i>", lambda m: FOREIGN.sub(lambda letter: INDIAN[letter.group(0)], m.group(0)), plain)
        plain = re.sub(r"<i>√ ?", "root <i>", plain)
        if "S" in languages:                               # the first hundred pages print a Sanskrit root without the sign that it ends in a consonant
            plain = re.sub(r"(root <i>[^<]+[^<aeiouāēīōūk\s])a</i>", r"\1</i>", plain)
            plain = ROOT.sub(lambda m: m.group(1) + m.group(2) + "a" * (m.group(2) not in ROOTS), plain)
        return re.sub(r",?\?</i>\??", "</i>?", plain).replace(",?", "?")

    def remarks(self, word: Word) -> list[str]:
        """Gundert's remarks on the origin of a word, each written out."""
        out = []
        for number, text in enumerate(word.par.origin, 1):
            fixed = self._fixed(word, number)
            plain = self._read(word, text) if fixed is None else fixed
            if fixed is None and plain.startswith("Sanskrit <i>") and "Sanskrit" not in names(word) and not self._related(word, text):
                plain = "in " + plain                                                  # ⟨ആനയടിവേർ⟩ (S. ⟨ഹസ്തിപാദം⟩): the same meaning, another word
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

    def _read(self, word: Word, text: str, single: bool = False) -> str:
        known = "Sanskrit" in names(word) and "Tdbh" not in word.par.languages
        return re.sub(r"(?:Sanskrit )?(<i>[^<]*</i>) \(Sanskrit\)", r"\1" if known else r"Sanskrit \1", self._source(word, text, single))      # (⟨പക്ഷം⟩ S.)

    def _source(self, word: Word, text: str, single: bool) -> str:
        plain = self.spelled(word, text, single)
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
        """Everything that the book says on the origin of a word, and of its single senses."""
        return parted(self._whole(word))

    def _whole(self, word: Word) -> str:
        whole = self._fixed(word, 0) if not word.run else self.book.decision(word, f"origin {word.run}")
        if whole is not None:
            return whole
        line = self._line(word)
        senses: dict[str, list[str]] = {}
        for number, text in self.single(word):
            text = "; ".join(part for part in text.split("; ") if part not in line.split("; "))
            if text:
                senses.setdefault(text, []).append(number)
        single = [f"{', '.join(numbers)}: {text}" if numbers != [""] else text for text, numbers in senses.items()]
        return "; ".join(filter(None, [line, *single]))

    def _line(self, word: Word) -> str:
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

    def single(self, word: Word) -> list[tuple[str, str]]:
        """(number of the sense as it is shown, its origin) for the senses that have an origin of their own."""
        meaning, out = self.glosses.meaning(word), []
        whole = names(word)
        for sense in word.par.senses if not word.run else ():
            number = meaning.shown(sense.number)
            if number is None:
                continue
            codes, texts = [], []
            for remark, following in zip(sense.remarks, [*sense.remarks[1:], ""]):
                text = " ".join(remark.split())
                same = next((form for how, refer in sense.refers if how == "=" for form in re.findall(rf"⟨([{LETTER} ]+)⟩", refer)), "")
                if text == "Tdbh." and not same and re.fullmatch(rf"⟨[{LETTER} ]+⟩(?:, ?⟨[{LETTER} ]+⟩)*", following.strip()):       # ``Tdbh. (⟨വശം⟩)``
                    text += " " + following.strip()
                bare = BARE.fullmatch(text)
                if text.startswith("whence Tdbh."):                                        # ``ദിഷ്ടം appointed, Tdbh. ⟨തിട്ടം⟩``
                    texts.append("tadbhava " + self.spelled(word, text[12:].strip()))
                elif bare and same and text == "Tdbh.":                                    # ``Tdbh. = ⟨ആദി⟩``
                    texts.append(f"from Sanskrit <i>{translit(joined(same), '')}</i>")
                elif bare:
                    codes += [code for code in re.findall(CODE, bare.group(1)) if code not in codes]
                elif SANSKRIT_NAME.fullmatch(text):                                        # ``the lac palace (⟨ജതുഗേഹം⟩ S.)``
                    texts.append(f"in Sanskrit <i>{translit(SANSKRIT_NAME.fullmatch(text).group(1).replace(' ', ''), '')}</i>")
                elif CODED.match(text):
                    plain = self._read(word, text, number != "")
                    if text.startswith("S.") and "Sanskrit" not in whole and plain.startswith("Sanskrit <i>") and not self._related(word, text):
                        plain = "in " + plain                                          # the Sanskrit name of a plant or an animal
                    if plain and plain not in texts and plain != "root":
                        texts.append(plain)
            line = self._codes(codes, bool(whole))
            if "Sanskrit" in whole and line in (("Sanskrit",) if number else ("Sanskrit", "from Sanskrit")):
                line = ""
            line = "; ".join(filter(None, [line, *texts]))
            if line:
                out.append((number, line))
        return out

    @staticmethod
    def _related(word: Word, text: str) -> bool:
        """Whether the first word of a remark can be the same word as this one."""
        first = re.search(rf"⟨([{LETTER}]+)", text)
        one, two = skeleton(word.native), skeleton(first.group(1)) if first else ""
        return bool(two) and distance(one, two) <= max(len(one), len(two)) // 2

    @staticmethod
    def _codes(codes: list[str], known: bool) -> str:
        """The languages that stand alone behind a meaning; ``M.`` says something only beside another language."""
        found = []
        for code in codes:
            found += [name for name in ALL.get(code) or (LANGUAGES[code],) if name != "Malayalam" and name not in found]
        sisters = [name for name in found if name.split()[-1] in DRAVIDIAN]
        if "Tdbh" in codes:
            return "from Sanskrit"
        if sisters:
            return "also " + ", ".join(found)
        return ", ".join(name for name in found if name in DONORS or name == "Vedic") or ("only in Malayalam" if codes == ["M"] and known else "")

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
