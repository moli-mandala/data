"""Tags and notes: where and how a word is used, its grammar, and the words that the book compares with it."""

from __future__ import annotations

import re
from urllib.parse import quote

from book import Book, Form, Word
from etymology import BARE, CODE
from gloss import Glosses
from labels import GRAMMAR, REGIONS, SUBJECTS, USAGE
from malayalam import LETTER
from words import aksharas, joined, spelled, translit, written

PLACES = {                                                                 # Jambu's names of the regions, see cldf/dialects.csv
    "North Malabar": "gundert-north-malabar", "South Malabar": "gundert-south-malabar", "Palghat": "gundert-palghat",
    "Travancore": "gundert-travancore", "Calicut": "gundert-calicut", "Cochin": "gundert-cochin", "Cannanore": "gundert-cannanore",
    "Tellicherry": "gundert-tellicherry", "Talipparamba": "gundert-talipparamba", "Kadattanad": "gundert-kadattanad",
    "Eranad": "gundert-eranad", "Vettattunad": "gundert-vettattunad", "Cheranad": "gundert-cheranad", "Kolattunad": "gundert-kolattunad",
    "Malappuram": "gundert-malappuram", "Mappila": "gundert-mappila", "Nasrani": "gundert-nasrani",
}
USED = {                                                                   # said of one meaning or of a part of it
    "poetic": "poetic", "colloquial": "colloquial", "archaic": "obsolete", "modern": "modern", "honorific": "honorific", "dialectal": "local",
    "figurative": "figurative", "vulgar": "vulgar", "pejorative": "abusive",
}
SPEECH = {                                                                 # said of a word that is printed beside this one
    "poetic": "in poetry", "colloquial": "colloquially", "archaic": "formerly", "modern": "now", "honorific": "honorific", "dialectal": "locally",
}
CLASSES = [(re.compile(pattern), tags) for pattern, tags in (              # as he prints them before a word: ``I. a. v.``, ``part. pass.``
    (r"[Dd]en\.? ?V", "verb denom"), (r"[Ff]req(?:\.? ?V)?", "verb"), (r"auxV|aux\. ?v", "verb auxiliary"), (r"def\.? ?V", "verb"),
    (r"Neg\. ?part", "neg participle"), (r"(?:2n?d\.? |double )?(?:CV|cv|C\. ?V)\b|[Cc]aus\b", "verb caus"),
    (r"part\. ?[Pp]ass|pass\. ?part|p\. ?p\b", "ppp"), (r"a\. ?v\b|v\. ?a\b|act\. ?V|v\. ?t\b", "verb tr"), (r"n\. ?[vV]\b|v\. ?[ni]\b", "verb intr"),
    (r"n\. ?V\. ?P\b", "neg conjunctive-participle"), (r"[Pp]ast part|[Aa]dj\. ?part\. ?past|part\. ?past", "pp"), (r"[Aa]dj\. ?[Pp]art", "participle"), (r"[Aa]dv\. ?[Pp]art|V\. ?P\b", "conjunctive-participle"),
    (r"[Pp]art\b", "participle"), (r"[Aa]bstr\.? ?N|VN", "noun"), (r"Inf\b", "inf"), (r"[Nn]eg\b", "neg"), (r"Cond\b", "conditional"), (r"Opt\b", "opt"),
    (r"Imp(?:er)?\b", "impv"), (r"[Ff]ut\b", "fut"), (r"Dat\b", "dat"), (r"Loc\b", "loc"), (r"Acc\b", "acc"), (r"Gen\b", "gen"), (r"Instr\b", "instr"),
    (r"Voc\b", "voc"), (r"[Aa]dj\b", "adj"), (r"[Aa]dv\b", "adv"), (r"[Pp]l(?:ur)?\b", "pl"), (r"f(?:em)?\b", "f"), (r"m\b", "m"),
    (r"[Nn]eute?r\b|n\b", "n"), (r"[Dd]imin\b", "diminutive"), (r"intens\b", "intensive"), (r"desid\b", "desiderative"), (r"mod\b", "modern"),
    (r"Old\b", "archaic"),
)]
KINDS = {                                                                  # what a word is to the one beside which it is printed
    "feminine of": {"f", "fem"}, "plural of": {"pl", "plur", "Pl"}, "instrumental of": {"Instr"}, "masculine of": {"m", "masc"}, "neuter of": {"n", "neutr"},
}
REFERENCES = {
    "=": "=", "i. q.": "=", "i.q.": "=", "id. =": "=", "id =": "=", "the same as": "=", "same as": "=", "see": "see", "see also": "see", "see under": "see",
    "comp.": "compare", "cfr.": "compare", "compare": "compare", "opp.": "opposed to", "opp. to": "opposed to", "like": "like", "VN. of": "verbal noun of",
    "Inf. of": "infinitive of", "S. part. of": "Sanskrit participle of", "f. of": "feminine of", "fem. of": "feminine of", "pl. of": "plural of",
    "adj. part. of": "participle of", "part. of": "participle of", "adv. part. of": "adverbial participle of", "v. a. of": "transitive of", "V. act. of": "transitive of",
    "n. v. of": "intransitive of", "CV. of": "causative of", "p. t. of": "past tense of", "Obl. case of": "oblique of", "obl. case of": "oblique of",
    "T. obl. case of": "Tamil oblique of", "Loc. of": "locative of", "Superl. of": "superlative of", "vu. for": "colloquial for", "instead of": "instead of",
    "more correctly": "more correctly", "short for": "short for", "contr. fr.": "contracted from", "contr. of": "contracted from", "contr.": "contracted from",
    "corr. of": "corruption of", "corr. fr.": "corrupted from", "corrupt. of": "corruption of", "corruption of": "corruption of",
    "neg. fut. of": "negative future of", "Cond. of": "conditional of", "superl. of": "superlative of", "V. C. of": "causative of", "a. v. of": "transitive of",
    "partic. of": "participle of", "part. pass. of": "past participle of", "adv. p. of": "adverbial participle of", "S. fem. of": "feminine of", "S. f. of": "feminine of",
    "Imp. of": "imperative of", "imp. of": "imperative of", "inf. of": "infinitive of", "C. pl. of": "plural of", "pl. hon. of": "honorific plural of",
    "hon. pl. of": "honorific plural of", "hon. of": "honorific of", "Obl. c. of": "oblique of",
    "id.": "", "Tdbh": "", "C. Tdbh. of": "", "No. Tdbh. of": "", "S. Nom. of": "", "N. pr. of": "",
}
MALAYALAM = re.compile(r"⟨([^⟩]*)⟩")
NAME = re.compile(rf"[{LETTER}]+(?: [{LETTER}]+){{0,2}}")


def dialect(region: str) -> str:
    return f"dialect:Malayalam:{PLACES[region]}:{quote(region)}" if region in PLACES else ""


def class_tags(text: str) -> list[str]:
    """The tags of a class label, read from the left: ``part. pass.`` is a participle, but no passive."""
    out = []
    while text:
        for pattern, tags in CLASSES:
            match = pattern.match(text)
            if match:
                out += tags.split()
                text = text[match.end():]
                break
        else:
            text = re.sub(r"^(?:\w+|\W)", "", text)
    return out


def label_tags(name: str) -> list[str]:
    """The tags of one label, said of the whole word."""
    region = dialect(REGIONS.get(name, ""))
    return [region] if region else ["archaic"] if name == "aM" else (USAGE.get(name) or GRAMMAR.get(name) or "").split()


class Notes:
    def __init__(self, book: Book, glosses: Glosses):
        self.book, self.glosses = book, glosses
        self.unread: list[tuple[str, str, str, str]] = []                 # what was found but not said, for the check by hand

    # ------------------------------------------------------------------ the parts

    def _name(self, word: Word, native: str) -> str:
        """A word of the book in italics."""
        return f"<i>{written(joined(native), 'S' in word.par.languages or bool(word.up and 'S' in word.up.par.languages))}</i>"

    def _words(self, word: Word, text: str) -> list[str]:
        """The words in a reference; a quotation is none."""
        out = []
        for name in MALAYALAM.findall(text):
            name, end = re.split(r"\s*(?:;|(?<=[^\s.]{3}[^\s.])\.(?=\s))\s*", name + ";", maxsplit=1)
            for part in re.split(r"\s*[,&]\s*", name):
                native = joined(part).strip(" .:?—–")
                if not NAME.fullmatch(native):
                    continue
                if " " in native:                                          # ``ഏഷണിക്കാ രൻ`` at the end of a line, or two words
                    same = [form.native for other in self.book.find(native) for form in other.forms if spelled(form.native) == spelled(native)]
                    if not same:
                        continue
                    native = same[0]
                out.append(native)
            if end:                                                        # ``= ⟨ആധീനം; ആയത്തപ്പെടുക⟩ to be ready``: what follows is another word
                break
        return out

    def _refer(self, word: Word, how: str, refer: str) -> str:
        """``("=", "⟨തോണി⟩ 2")`` as a note: = <i>tōṇi</i> (sense 2)."""
        said = REFERENCES.get(how)
        if said is None:
            self.unread.append((word.key, "reference", how, refer))
            return ""
        other, numbers = self.glosses.follow(word, how, refer)
        if refer.startswith(("prec.", "foll.")):
            names = [other.native] if other else []
        else:
            names = self._words(word, refer)
        main = self.glosses.spelling(word)                                 # said by the link to the main word, also where it is printed short
        same = [form.native for one in (word, main) if one for form in one.forms]
        names = [name for name in names if name not in same and not (main and len(aksharas(name)) < 3 and any(form.startswith(name) for form in same))]
        if not said or not names:
            return ""
        senses = []
        if other and numbers and len(names) == 1:
            meaning = self.glosses.meaning(other)
            senses = [shown for number in numbers.split(",") for shown in [meaning.shown(number.strip())] if shown]
        text = f"{said} {', '.join(self._name(word, name) for name in names)}"
        return text + (f" (sense{'s' * (len(senses) > 1)} {', '.join(senses)})" if senses else "")

    @staticmethod
    def _beside(how: str) -> str:
        """How a further word is introduced: ``So.`` in South Malabar, ``vu.`` colloquially, else also."""
        names = [name.strip() for name in re.split(r"\.|\s", how) if name.strip()]
        out = []
        for name in names:
            if name in REGIONS:
                out.append(f"among the {REGIONS[name]}s" if REGIONS[name] in ("Mappila", "Nasrani") else f"in {REGIONS[name]}")
            elif USAGE.get(name) in SPEECH:
                out.append(SPEECH[USAGE[name]])
            elif name in ("better", "rather"):
                out.append(name)
        return " and ".join(out) or "also"

    # ------------------------------------------------------------------ labels

    def classes(self, word: Word) -> list[str]:
        """The tags of the label before a paragraph: CV., denV., VN."""
        if word.run:
            return []
        elsewhere = (self.book.decision(word, "without") or "").split("|")
        return [tag for text in sorted(self.book.classes(word)) if text.rstrip(".") not in elsewhere for tag in class_tags(text)]

    def grammar(self, word: Word) -> list[str]:
        """What the book calls a word, as tags: a causative verb, a verbal noun, a participle."""
        labels = [*(word.forms[0].labels if word.forms else ()), *(() if word.run else (*word.par.labels, *word.par.first))]
        return self.classes(word) + [tag for name in labels for tag in GRAMMAR.get(name, "").split()]

    def _labels(self, word: Word) -> tuple[list[str], list[tuple[str, str]]]:
        """Tags, and notes with the senses that they are about, from the labels of region, use and grammar."""
        tags, meaning = [], self.glosses.meaning(word)
        tags += self.classes(word)
        elsewhere = (self.book.decision(word, "without") or "").split("|")             # labels that belong to another word of the paragraph
        whole = [name for name in dict.fromkeys([*word.par.labels, *word.par.first, *(word.forms[0].labels if word.forms else []),
                                                *(name for name in word.par.languages if name == "aM")]) if name not in elsewhere]
        decided = self.book.decision(word, "where")
        numbers = [str(n) for n, _ in enumerate(meaning.senses, 1)] if len(meaning.senses) > 1 else [""]
        said: dict[str, list[str]] = {}                                   # label → the senses to which it belongs as a whole
        parts: dict[tuple[str, str], list[str]] = {}                      # (sense, part of its meaning) → labels
        beside: dict[str, list[str]] = {}                                 # what is said of another word → the senses
        for sense in word.par.senses if not word.run else ():
            number = meaning.shown(sense.number)
            if number is None:
                continue
            for name, kind, text in sense.places:
                if name in elsewhere:
                    continue
                example = re.search(rf"(?<![\w.]){re.escape(name)}\.[\s,;:(—=]*⟨", sense.text) or re.search(rf"⟩[\s,;:(]*{re.escape(name)}\.", sense.text)
                if name == "prov" or USAGE.get(name) == "figurative" and kind != "start" and example:
                    continue                                               # the word stands in a proverb; only the quotation is figurative
                meant = self.glosses.named(self.glosses.clean(re.sub(r"\s(?:V[12]|[A-Z]{1,4})$", "", text)).strip(" .,;:")) if kind == "part" else ""
                if kind in ("start", "end") or meant and meant == meaning.gloss:
                    said.setdefault(name, []).append(number)
                elif decided is None and kind == "part":
                    if meant and meant in meaning.gloss:
                        parts.setdefault((number, meant), []).append(REGIONS.get(name) or SUBJECTS.get(name) or USED[USAGE[name]])
                    else:
                        self.unread.append((word.key, "part", name, text))
                elif decided is None:
                    text = self._other(word, name, kind, text)
                    if text:
                        beside.setdefault(text, []).append(number)
            if "aM" not in elsewhere and any("aM" in re.findall(CODE, bare.group(1)) for remark in sense.remarks for bare in [BARE.fullmatch(" ".join(remark.split()))] if bare):
                said.setdefault("aM", []).append(number)                   # ``2. aM. an army``
            for name in sense.labels:
                if name in GRAMMAR and name not in elsewhere and self._describes(name, sense.text, word):
                    said.setdefault(name, []).append(number)
        notes = []
        for name, where in said.items():
            if set(where) >= set(numbers):
                whole.append(name)
            elif GRAMMAR.get(name, "").startswith("verb") and all(set(GRAMMAR.get(other, "").split()) & {"tr", "intr"} for other in said if other != "aM"):
                whole.append(name)                                          # 1. to drive in 2. v. n. to be fixed
                if not self.book.decision(word, "labels"):
                    whole.append("v. a" if "intr" in GRAMMAR[name].split() else "v. n")
            elif name == "aM":
                notes += [(number, "old Malayalam") for number in where if decided is None]
            elif name not in REGIONS and name not in USAGE:
                notes += [(number, self._grammar(name)) for number in where]
            elif decided is None and REGIONS.get(name) != "Malabar":
                notes += [(number, REGIONS.get(name) or SUBJECTS.get(name) or USED[USAGE[name]]) for number in where]
        for name in dict.fromkeys(whole):
            tags += label_tags(name)
            if name in SUBJECTS:
                notes.append(("", SUBJECTS[name]))
            elif name in ("Superl", "superl", "Compr", "Compar"):
                notes.append(("", "superlative" if name.lower() == "superl" else "comparative"))
        for part in re.split(r"; (?=\d+(?:, \d+)*: )", decided) if decided and decided != "none" else ():
            found = re.fullmatch(r"(\d+(?:, \d+)*): (.*)", part)
            notes.append((found[1], found[2]) if found else ("", part))
        for number in numbers:
            if {(number, "participle"), (number, "passive")} <= set(notes):                # ``1. (part. pass. of ⟨വിദ്⟩). Known``
                notes[notes.index((number, "participle"))] = (number, "past participle")
                notes.remove((number, "passive"))
        notes += [(number, f"‘{meant}’: {', '.join(dict.fromkeys(labels))}") for (number, meant), labels in parts.items()]
        notes += [(number, text) for text, where in beside.items() for number in where]
        return tags, notes

    @staticmethod
    def _describes(name: str, text: str, word: Word) -> bool:
        """Whether a label of grammar inside a meaning speaks of the word: ``(part. pass. of ⟨X⟩). Joined``, not ``VN. ⟨X⟩``, the next word."""
        if name in ("v. a", "v. n", "a. v", "n. v", "v. t", "v. i", "act", "auxV", "aux", "adv", "adj", "interj", "Interj", "Onomat", "desid", "intens", "f", "fem", "m", "n", "pl", "plur",
                    "pron", "N. pr"):
            return bool(re.match(rf"[\s(]*(?:[A-Z][a-z]?\.[\s,]*)*{re.escape(name)}\.(?![\s,]*⟨)", text))
        return bool(re.search(rf"\((?:[a-z]+\. ?)*{re.escape(name)}\.(?:[^⟨()]*\)|[^⟨()]* of [^()]*\))", text))

    @staticmethod
    def _grammar(name: str) -> str:
        return {"v. a": "transitive", "a. v": "transitive", "v. t": "transitive", "act": "transitive", "v. n": "intransitive", "n. v": "intransitive", "v. i": "intransitive",
                "adv": "adverb", "adj": "adjective", "auxV": "auxiliary verb", "aux": "auxiliary verb", "interj": "interjection", "Interj": "interjection", "pron": "pronoun",
                "f": "feminine", "fem": "feminine", "m": "masculine", "n": "neuter", "pl": "plural", "plur": "plural", "part": "participle", "pass": "passive",
                "N. pr": "proper name", "VN": "verbal noun", "caus": "causative", "CV": "causative", "denV": "denominative verb"}.get(name, name)

    def _other(self, word: Word, name: str, kind: str, text: str) -> str:
        """The note on a label that belongs to a Malayalam word inside the meaning: ``No. ⟨അതേ⟩``, ``= ⟨മന്തൽ⟩ No.``"""
        region, use = REGIONS.get(name), USAGE.get(name)
        names = ", ".join(self._name(word, native) for native in self._words(word, text))
        if not names or region == "Malabar" or not region and use not in SPEECH:
            return ""
        if kind == "word":
            return f"{self._beside(name)} {'= ' * text.startswith('=')}{names}"
        sign = {"=": "=", "opp.": "opposed to", "comp.": "compare", "see": "see"}.get(text.split(" ⟨")[0], "also")
        return f"{sign} {names} ({region or USED[use]})"

    # ------------------------------------------------------------------ a word

    def read(self, word: Word, line: str = "") -> tuple[list[str], list[str]]:
        """The tags and the notes of a word; ``line`` is its line on the origin, whose words are not said again."""
        tags, notes = self._labels(word)
        fixed = self.book.decision(word, f"note {word.run}" if word.run else "note")
        if fixed:
            return tags, [fixed] if fixed != "none" else []
        meaning = self.glosses.meaning(word)
        named = {name for _, note in notes for name in re.findall(r"<i>[^<]*</i>", note)} | set(re.findall(r"<i>[^<]*</i>", line))
        for number, refers in [("", word.par.refers)] + [(meaning.shown(sense.number), sense.refers) for sense in (word.par.senses if not word.run else ())]:
            for how, refer in refers if number is not None else ():
                text = self._refer(word, how, refer)
                if text and not set(re.findall(r"<i>[^<]*</i>", text)) <= named:
                    notes.append((number, text))
        named |= {name for _, note in notes for name in re.findall(r"<i>[^<]*</i>", note)}
        also: dict[tuple[str, str], list[str]] = {}
        for old, how, native in word.also:
            number, name = old[1:] if old.startswith("#") else meaning.shown(old) if old else "", self._name(word, native)
            if number is not None and name not in named:
                also.setdefault((number, self._beside(how)), []).append(name)
        notes += [(number, f"{how} {', '.join(names)}") for (number, how), names in also.items()]
        past = self.book.decision(word, "past")                            # a past tense that is printed in full
        if past or word.par.ending:
            notes.append(("", f"past tense <i>{translit(past)}</i>" if past else f"past tense in <i>-{translit(word.par.ending)}</i>"))
        return tags, self._joined(notes)

    @staticmethod
    def _joined(notes: list[tuple[str, str]]) -> list[str]:
        """``2: South Malabar, = <i>veḷuttēṭan</i>``: what is said of the same senses, together."""
        where: dict[str, list[str]] = {}
        for number, text in notes:
            if number not in where.setdefault(text, []):
                where[text].append(number)
        out: dict[str, list[str]] = {}
        for text, numbers in where.items():
            out.setdefault("" if "" in numbers else ", ".join(sorted(numbers, key=lambda number: int(number.split(",")[0]))), []).append(text)
        return out.pop("", []) + [f"{numbers}: {', '.join(texts)}" for numbers, texts in sorted(out.items(), key=lambda item: [int(n) for n in item[0].split(",")])]

    def further(self, word: Word, form: Form) -> tuple[list[str], list[str]]:
        """Tags and notes of a word that is printed beside the first one."""
        tags, notes = [], []
        for name in form.labels + form.shared:
            tags += label_tags(name)
            if name in SUBJECTS:
                notes.append(SUBJECTS[name])
        if form.relation == "beside":
            labels = set(form.labels) - set(word.forms[0].labels)          # two names of a goddess: neither is the feminine of the other
            what = next((text for text, names in KINDS.items() if names & labels), "=")
            notes.append(f"{what} {self._name(word, word.native)}")
        return tags, notes
