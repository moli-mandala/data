"""Put the parsed paragraphs in their places: the words that each explains, what they mean, what they hang on."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import parse
from labels import GRAMMAR, LANGUAGES, REGIONS, USAGE, alternatives
from malayalam import LETTER, SIGNS, VIRAMA
from words import UNLIKELY, aksharas, begin, complete, joined, middle, parted, spelled, variant

KEY = "gundert1872"
WORD = re.compile(rf"[{LETTER}]+")
SIGN = "".join(SIGNS)
PAST = re.compile(r"(?:ച്ചു|ന്നു|ന്തു|ഞ്ഞു|ട്ടു|യ്തു|ണ്ടു|ങ്ങി|ക്കി|റ്റി|ട്ടി|ണ്ടി|ത്തി|ഴുതു|ാൻ|ാൾ|ാർ|ും|േണം|ച്ചാറെ)$")
INFLECTED = {"f", "fem", "pl", "plur", "Pl", "Instr"}
GENDERS = {"f", "fem", "m", "masc", "n", "neutr"}
KNOWN = {*GRAMMAR, *LANGUAGES, *REGIONS, *USAGE, "=", "native"}
VERBS = {"CV", "cv", "C.V", "C. V", "denV", "Den. V", "den V", "v. a", "a. v", "v. n", "n. v", "Inf", "act. V", "freqV", "Freq", "def. V", "defV", "2nd. CV", "2nd CV", "2d CV"}


def listed(name: str, labels: str) -> list[str]:
    """The labels that a table gives to a word: ``So+huntg``."""
    found = labels.split("+") if labels else []
    if unknown := set(found) - KNOWN:
        raise ValueError(f"{name} has labels that labels.py does not list: {sorted(unknown)}")
    return found


@dataclass(eq=False)
class Form:
    native: str
    relation: str = ""                          # "" for the word itself, "variant" or "beside" for the next ones
    labels: list[str] = field(default_factory=list)
    sense: str = ""                             # from beside.csv: the number of the one meaning that it shares, "" for all
    base: str = ""                              # from beside.csv: the place of the word that it is made from, "none", or "" for that of the first word
    native_word: bool = False                   # from beside.csv, label "native": a Dravidian word beside a borrowed one
    shared: list[str] = field(default_factory=list)      # labels of the paragraph that belong to this word too

    def __post_init__(self) -> None:
        self.native = parted(self.native)

    @property
    def inflected(self) -> bool:
        """Whether it is another form of the first word: its feminine, its plural."""
        return bool(INFLECTED & set(self.labels))

    @property
    def gender(self) -> bool:
        """Whether it is the first word in another gender: ``(m. ⟨കനീയാൻ⟩)``."""
        return bool(GENDERS & set(self.labels))


@dataclass(eq=False)
class Word:
    """One paragraph of the book and the words that it explains."""

    page: int                                   # DSAL's page: the one on which the article ends
    entry: int
    paragraph: int                              # 0 for the first word of an article
    text: str
    par: parse.Paragraph
    printed: int
    step: int                                   # 0 main word, 1 word under it, 2 word under that one
    up: Word | None = None
    group: str = ""                             # ``(പരം): പരപക്ഷം``: the word that this and the next ones begin with
    forms: list[Form] = field(default_factory=list)
    status: str = ""
    gloss: str = ""
    remarks: list[str] = field(default_factory=list)
    also: list[tuple[str, str, str]] = field(default_factory=list)      # further words for the notes: (sense as printed or "#" and as shown, label, word)
    beside: list[Form] = field(default_factory=list)                    # further words with a row of their own, from beside.csv
    run: int = 0                                # a word explained in the middle of the paragraph, from runs.csv
    meaning: str = ""                           # its meaning, written out there

    @property
    def key(self) -> str:
        return f"{KEY}:p{self.page}:e{self.entry}" + (f":sub:{self.paragraph}" if self.paragraph else "") + (f":run:{self.run}" if self.run else "")

    @property
    def native(self) -> str:
        return self.forms[0].native if self.forms else ""

    @property
    def source(self) -> str:
        return f"{KEY}[p. {self.printed}]"


class Book:
    def __init__(self, texts: dict[tuple[int, int], str], folder: Path):
        self.words: list[Word] = []
        self.decisions: dict[tuple[int, int, int, str], str] = {}
        self.used: set[tuple[int, int, int, str]] = set()
        with (folder / "editorial.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                self.decisions[int(row["page"]), int(row["entry"]), int(row["paragraph"]), row["field"]] = row["value"]
        self.kinds = self._listed(folder / "kinds.csv")            # words of a list of kinds: ``Kinds: ⟨X, Y⟩ ibex, ⟨Z⟩ goat``
        self.runs = self._listed(folder / "runs.csv")              # words that are explained in the middle of a paragraph
        layout = {}
        with (folder / "print.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                layout[int(row["page"]), int(row["entry"]), int(row["paragraph"])] = row["printed_page"], row["step"]
        for (page, entry), article in texts.items():
            self._article(page, entry, article, layout)
        self.known = {f for word in self.words for f in word.par.forms[:1] if WORD.fullmatch(f)}
        for word in self.words:
            self._forms(word)
        self._passing()
        self._beside(folder / "beside.csv")
        self.index: dict[str, list[Word]] = defaultdict(list)
        for word in self.words:
            for form in word.forms:
                if word not in self.index[spelled(form.native)]:
                    self.index[spelled(form.native)].append(word)

    # ------------------------------------------------------------------ places

    def _article(self, page: int, entry: int, article: str, layout: dict) -> None:
        read = parse.paragraphs(article)
        printed, main, under = page, None, None
        for number in range(article.count("¶") + 1):
            new, step = layout.get((page, entry, number), ("", ""))
            printed = int(new or printed)
            if number not in read:
                continue
            word = Word(page, entry, number, read[number], parse.read(read[number], number == 0), printed,
                        int(step) if step else 1 if number else 0)
            named = re.match(r"\s*\((?:(?:I{1,3}|IV)\. ?)?⟨([^⟩]*)⟩[^()]*\)\s*[:.,]?\s*(?:Compounds:|—)?\s*[⟨&]", word.text)
            if number and named and not step.strip("0"):                     # the step 1 or 2 in print.csv: the bracket is no such reminder
                word.step, word.group = 0, named.group(1).split(",")[0].strip()
            if word.step == 0:
                main, under = word, None
            else:
                word.up = under if word.step == 2 and under else main
                word.group = "" if word.step == 2 else main.group
                if word.step == 1:
                    under = word
            self.words.append(word)

    @staticmethod
    def _listed(file: Path) -> dict[tuple[int, int, int], list[tuple[list[Form], str]]]:
        """The words written out by hand for a paragraph, with their meanings: ``മലയാട്@So|വരയാട്@Palg,ibex``."""
        out = defaultdict(list)
        with file.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                forms = []
                for name in row["words"].split("|"):
                    native, _, label = name.partition("@")
                    form = Form(native, "", listed(native, label))
                    if forms:
                        form.relation = "variant" if variant(forms[0].native, native) and not form.inflected and "=" not in form.labels else "beside"
                    forms.append(form)
                out[int(row["page"]), int(row["entry"]), int(row["paragraph"])].append((forms, row["gloss"]))
        return out

    def _passing(self) -> None:
        """Add the words that the book explains in passing, behind the word of the paragraph in which they stand."""
        words, self.words, missing = self.words, [], {*self.kinds, *self.runs}
        for word in words:
            self.words.append(word)
            where = word.page, word.entry, word.paragraph
            missing.discard(where)
            here = {form.native for form in word.forms}
            for number, (forms, meaning) in enumerate(self.kinds.get(where, []) + self.runs.get(where, []), 1):
                again = here.intersection(form.native for form in forms)
                if again:
                    raise ValueError(f"a word stands twice in {word.key}: {again}")
                here.update(form.native for form in forms)
                passing = Word(*where, "", parse.Paragraph(""), word.printed, word.step + 1, self._above(word, forms[0].native),
                               forms=forms, run=number, meaning=meaning)
                passing.par.languages = (self.decision(passing, f"languages {number}") or "").split() or [label for label in forms[0].labels if label in LANGUAGES]
                self._spellings(passing)
                self.words.append(passing)
        if missing:
            raise ValueError(f"kinds.csv or runs.csv names paragraphs that do not exist: {sorted(missing)}")

    def _beside(self, file: Path) -> None:
        """Add the other spellings and the local or rare words that the book names in the text of a paragraph: ``(So. ⟨ഓട⟩)``."""
        words = {(word.page, word.entry, word.paragraph, word.run): word for word in self.words if word.forms}
        with file.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                word = words.get(tuple(int(row[name]) for name in ("page", "entry", "paragraph", "run")))
                labels = listed(row["word"], row["labels"].replace("|", "+"))
                form = Form(row["word"], row["relation"], [name for name in labels if name != "native"], row["sense"], row["base"], "native" in labels)
                if not word or form.relation not in ("variant", "beside") or any(form.native == other.native for other in word.forms + word.beside):
                    raise ValueError(f"beside.csv: {row}")
                word.beside.append(form)
                short = [one for one in word.also if form.native.startswith(one[2])]           # the note names it once, and in full: ``(& ⟨ഉദു⟩...)``
                word.also = [one for one in word.also if one not in short]
                if form.relation == "beside" and not form.gender:                              # a spelling or a feminine needs no note: its row hangs on this one
                    word.also.append(("#" + form.sense if form.sense else short[0][0] if short else "", ". ".join(form.labels), form.native))

    @staticmethod
    def _above(word: Word, native: str) -> Word | None:
        """What a word that is explained in passing hangs on: the nearest word above it with which it begins, or else the main word."""
        while word:
            stem = re.sub(rf"(?:ക്ക?|[{SIGN}{VIRAMA}ംൻർൽൾൺ])+$", "", word.native)
            if stem and native.startswith(stem) or not word.up:
                return word
            word = word.up
        return None

    # ------------------------------------------------------------------ the words of a paragraph

    def decision(self, word: Word, name: str) -> str | None:
        if word.run and not name.endswith(f" {word.run}"):         # a decision is about the word of the paragraph, "parent 2" about the second one in it
            return None
        where = (word.page, word.entry, word.paragraph, name)
        if where in self.decisions:
            self.used.add(where)
        return self.decisions.get(where)

    def classes(self, word: Word) -> set[str]:
        return {c for c in re.split(r"\s+(?=I)|(?<=[.\w])\s*(?:&|\band\b|\bor\b)\s*|:\s*|(?<=V)\.\s*(?:I|1)|[.,:]\s*$", word.par.prefix) if c}

    def _forms(self, word: Word) -> None:
        if (word.page, word.entry, word.paragraph) in self.kinds:
            word.status = "left out: a list of kinds"
            return
        par, fixed = word.par, self.decision(word, "headword")
        printed = [form for form in par.forms if form.strip("—")]
        if fixed == "none":
            word.status = "left out: decided by hand"
            return
        if fixed and fixed != "=":
            printed = fixed.split("|")
        if not printed:
            word.status = "left out: no word is printed first"
            return
        printed[0] = re.sub(r"^\([^)]*\):?\s*(?=.)", "", printed[0])                     # (വി) വികചം
        if not fixed:
            printed = self._phrase(word, printed)
            if not printed:
                return
        labels = self.decision(word, "labels")
        if labels and labels.startswith("+"):              # ``fine-eyed, f.``: a label behind the meaning
            par.labels, par.first = ([*names, *labels[1:].split("|")] for names in (par.labels, par.first))
        elif labels:                                       # the labels of the paragraph, where they belong to a quotation
            par.labels = [name for name in labels.split("|") if name != "none"]
        languages = self.decision(word, "languages")
        if languages:                                      # misprints: L. for S., P. for T.; or labels that name no language: Pers. pronoun
            par.languages = [name for name in languages.split() if name != "none"]
        chosen = bool(fixed) and fixed != "="             # the words are written out in editorial.csv
        own = self.decision(word, "own")
        if own:                                            # the numbers of this word's senses; the others here belong to the main word or to a word in passing
            par.senses = [sense for sense in par.senses if not sense.number or sense.number in own.split(",")]
        apart = (self.decision(word, "apart") or "").split("|")                            # words that only look like spellings of the first
        if chosen:                                         # ``അടീ@f``: a word with its label
            out = [Form(name, "beside" if i else "", listed(name, labels)) for i, (name, _, labels) in enumerate(text.partition("@") for text in printed)]
            for form in out[1:]:
                form.relation = "variant" if variant(out[0].native, form.native) and form.native not in apart and not form.inflected else "beside"
            printed = []
        else:
            out = []
        full = out[0].native if out else printed[0]
        stem = word.group or (word.up.native if word.up else "")
        for how, text in [("", form) for form in printed] + ([] if chosen else par.more):
            dash = inside = text.startswith("—") or "—" in how
            starts = text.endswith("—") and out
            text = joined(text.strip("— "))
            if out and not text.startswith(full[0]):
                dash = dash or UNLIKELY.match(text) or len(aksharas(text)) == 1 and text not in self.known
            if out and text in parse.PAST and full.endswith("ക"):                         # the past in common speech
                continue
            if starts and ("—" in how or not UNLIKELY.match(text)):
                text = inside and middle(full, text) or begin(full, text)
            elif dash and out:
                text = complete(full, text, self.known - {full}, stem) if WORD.fullmatch(text) and WORD.fullmatch(full) else ""
            if out and " " in text and not (text.endswith("ക") and len(text.split()) < 4):
                word.remarks.append(f"not made a row: {how} {text}".replace("  ", " "))
                continue
            for form in self._optional(joined(text)):
                if not re.fullmatch(rf"[{LETTER}]+(?: [{LETTER}]+)*", form):
                    if out:
                        word.remarks.append(f"not made a row: {how} {text}".replace("  ", " "))
                    continue
                if any(form == f.native for f in out):
                    continue
                labels = [x.strip() for x in re.findall(rf"(?<![\w.])(?:{alternatives([*GRAMMAR, *REGIONS, *USAGE])})(?=\.)", how)] if out else par.first
                same = out and variant(out[0].native, form) and form not in apart and not INFLECTED & set(labels)
                relation = "" if not out else "variant" if same else "beside"
                out.append(Form(form, relation, labels))
                full = form
        word.forms = out
        self._spellings(word)
        self._share(word)
        if chosen:                                         # ``⟨അഹങ്കാരി⟩, f. — ⟨രിണി⟩``: the label belongs to the second word
            par.first = [name for name in par.first if not any(name in form.labels for form in out[1:])]
        if not out:
            word.status = "left out: the word is printed short or damaged"
            return
        senses = [("", par.also)] + [(sense.number if len(par.senses) > 1 else "", sense.also) for sense in par.senses]
        for number, forms in senses:
            for how, text in forms:
                form = text
                if text.endswith("—"):
                    form = "—" in how and middle(out[0].native, text[:-1]) or begin(out[0].native, text[:-1])
                if form in parse.PAST or not WORD.fullmatch(form) or any(form == f.native for f in out):
                    continue
                if not number and variant(out[0].native, form) and form not in apart:              # ``(vu. ⟨തമി⟩ —)``: another spelling of the word
                    out.append(Form(form, "variant", re.findall(r"[A-Za-z]+\d?(?=\.)", how)))
                elif len(aksharas(form)) > 1 or form in self.known:
                    word.also.append((number, how.strip("( "), form))
        for form, _, how in (name.partition("@") for name in (self.decision(word, "also") or "").split("|")):
            if form.startswith("-"):                       # a word that was read wrongly, or that the note is not to name
                if all(form[1:] != name for _, _, name in word.also):
                    raise ValueError(f"no such word beside {word.key}: {form}")
                word.also = [(number, label, name) for number, label, name in word.also if name != form[1:]]
            elif form:
                word.also.append(("", how or "also", form))

    def _share(self, word: Word) -> None:
        """Give a label of the paragraph to its further words: ``⟨X, Y⟩ So.`` names both (``all``), ``⟨X⟩ & ⟨Y⟩ No.`` the last one (``last``).

        The decision can also count the further words (``1,3``), and it names the labels that do not stand behind the words (``all Cann``, ``2 No``).
        """
        which, _, named = (self.decision(word, "shared") or "").partition(" ")
        if not which:
            return
        par, further = word.par, word.forms[1:]
        names = listed(word.key, named) if named else [
            name for name in par.labels if name in REGIONS or name in USAGE or name in ("f", "fem", "m", "part")] + ["aM"] * ("aM" in par.languages)
        chosen = further if which == "all" else further[-1:] if which == "last" else [further[int(number) - 1] for number in which.split(",")]
        if not names or not chosen:
            raise ValueError(f"{word.key} has no label to share")
        for form in chosen:
            form.shared = names
        if which == "last":
            par.labels = [name for name in par.labels if name not in names]

    def _spellings(self, word: Word) -> None:
        """Spellings of the word that look too different to be recognised: ``⟨മോറാഴി⟩, vu. ⟨മോറായി⟩``."""
        for native in filter(None, (self.decision(word, f"spelling {word.run}" if word.run else "spelling") or "").split("|")):
            form = next((form for form in word.forms[1:] if form.native == native), None)
            if not form:
                raise ValueError(f"no such word beside {word.key}: {native}")
            form.relation = "variant"

    @staticmethod
    def _optional(text: str) -> list[str]:
        """``കപ്പ(ൽ)ച്ചക്ക`` is കപ്പച്ചക്ക and കപ്പൽച്ചക്ക."""
        text = re.sub(r"\s*\((?!.*\)).*$", "", text)
        if re.search(rf"[{LETTER}]\([{LETTER}]+\)\s?[{LETTER}]", text):
            return [re.sub(r"\s*\([^)]*\)\s*", "", text), re.sub(r"[()]\s*", "", text)]
        return [re.sub(r"\s*\([^)]*\)", "", text).strip()]

    def _phrase(self, word: Word, printed: list[str]) -> list[str]:
        """Keep phrases of the dictionary, drop quotations: a phrase ends in the infinitive, a quotation in a finite verb."""
        first = joined(printed[0])
        parts = first.split()
        short = re.fullmatch(rf"([{LETTER}]{{1,4}})\. ?([{LETTER}]+)", first)
        if short:                                                                         # ച. പൊട്ടിക്ക
            head = word.up.native if word.up else ""
            if not head.startswith(short.group(1)) or not self.meaning(word):
                word.status = "left out: printed short"
                return []
            rest = short.group(2)
            if rest.endswith("ക"):
                return [f"{head} {rest}", *printed[1:]]
            stem = head[:-1] if head.endswith("ം") else head
            return [stem + rest if head.endswith("ം") or re.match(rf"(.){VIRAMA}\1", rest) else f"{head} {rest}", *printed[1:]]
        if len(parts) == 1:
            if re.search(r"['’.]", first):
                word.status = "left out: a quotation or a word printed short"
                return []
            return [first, *printed[1:]]
        classes = self.classes(word)
        if classes & VERBS and parts[-1].endswith("ക") and WORD.fullmatch(parts[-1]):
            word.remarks.append(f"printed with an object: {first}")
            return [parts[-1]]
        if self.meaning(word) and parts[-1].endswith("ക") and len(parts) < 4 and not re.search(r"['’.]", first):
            return [first, *printed[1:]]
        word.status = "left out: a quotation" if PAST.search(parts[-1]) or len(parts) > 3 else "left out: a phrase"
        return []

    @staticmethod
    def meaning(word: Word) -> bool:
        return any(sense.meaning for sense in word.par.senses)

    # ------------------------------------------------------------------ looking words up

    def at(self, place: str) -> Word:
        """The word that a table names as ``378:2:1`` (page, article, paragraph) or ``251:7:0:run:1`` (explained in passing)."""
        numbers = [int(part) for part in place.split(":") if part != "run"]
        page, entry, paragraph, run = (*numbers, 0, 0)[:4]
        return next(word for word in self.words if (word.page, word.entry, word.paragraph, word.run) == (page, entry, paragraph, run))

    def find(self, native: str, but: Word | None = None) -> list[Word]:
        """The words of that spelling, main words before the others."""
        found = [w for w in self.index.get(spelled(native), ()) if w is not but]
        found = [w for w in found if any(form.native == native for form in w.forms)] or found
        return [w for w in found if w.step == 0] or found
