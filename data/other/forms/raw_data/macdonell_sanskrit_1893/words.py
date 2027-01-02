"""Cut an article into words: the headword and everything that the book prints in thick type after it.

Macdonell explains his punctuation in the preface (p. viii):

- a colon before a part (``: -ka``) adds it to the word before it: *loṣṭá: -ka* is *loṣṭaka*;
- a semicolon puts the part in place of the last member of the headword: *lola-karṇa; -cakṣus* is *lolacakṣus*. It also stands
  "instead of the colon when it is perfectly obvious" that the whole word is meant: *loha; -kāra* is *lohakāra*;
- a comma does what the sign before the preceding part has done: *sat-kārya: -vāda, -vādin* are *satkāryavāda*, *satkāryavādin*;
- letters without a hyphen replace as many at the end of the word: *pauruṣa (ī)* is *pauruṣī*, *paurāṇa: i-ka* is *paurāṇika*.

Which member a semicolon replaces is not always plain. ``joins.csv`` has the places where it is not the first cut."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from source import Article
from spelling import bare, roman, solid, sounds, vowel, without_end

HYPHEN, RING = "-‿", "˚"
GRAMMAR = ("lex", "ab", "cl")
LISTED = re.compile(r"^-?[^\s,]+(?:(?:, ?| )-[^\s,]+)+$")               # ‹-śaśāṅka, -śaśin, -sudhākara›
VOWELS = re.compile("(?:[aāiīuū]\u0301?|[áíú]|[ií]nī|ikā|akā)")
PIECE = re.compile(rf"-[^\s,]+|(?:{VOWELS.pattern})|[aāiī]-k[aā]|īna|e-na|eṇa|a-yā|e")                  # ‹ā, ī, f.›, ‹-ka, i-ka, a.›, ‹-m, e-na, ad.›
BEFORE = frozenset("a. ad. m. f. n. pp. pr. pt. gd. inf. fp. cs. des. intv. cpv. spv.".split())
VERBAL = frozenset("pp. pt. gd. inf. cs. des. intv. cpv. spv.".split())
SHORT = 5


@dataclass
class Word:
    article: Article
    place: int                                         # which of the marks of the article it is; 0 for the headword
    page: int
    kind: str                                          # headword, part, ending, whole, phrase
    form: str                                          # with the book's accents, hyphens and hooks
    base: str = ""                                     # the word that the part is added to
    part: str = ""
    sign: str = ""                                     # the punctuation before it
    letters: str = ""                                  # letters that replace the end of the base
    marks: list[tuple[str, str]] = field(default_factory=list)
    choices: list[str] = field(default_factory=list)   # all bases that the punctuation allows
    key: int = 0                                       # the number of its place in joins.csv: ten times the mark, and which of its forms
    star: bool = False                                 # an asterisk: only Indian lexicographers and grammarians have it (preface, p. viii)
    aside: bool = False                                # explained in a bracket inside the article of another word


def joins(path: Path) -> dict[tuple[str, int], str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {(row["Article"], int(row["Place"])): row["Base"] for row in csv.DictReader(handle)}


HEAD = re.compile(r"[ *‘]*((?:[^\s(\[:;,=〈?*.¦)\]]|[(\[][^\s()\[\]]{1,2}[)\]])*)")


def heading(article: Article) -> tuple[str, int]:
    """The transliteration of the headword, and the number of marks that it takes. Sounds in brackets are not part of it:
    they are lost (‹niṣ-[s]panda›) or swallowed by sandhi (‹śreyo-(a)bhikāṅkṣin›)."""
    marks = article.marks
    at = next(i for i, (kind, text) in enumerate(marks) if kind == "text" and "¦" in text)
    said = marks[at][1].partition("¦")[2]
    if not said.strip(" *") and marks[at + 1:at + 2] and marks[at + 1][0] == "hom":
        at += 2
        said = marks[at][1] if marks[at:at + 1] and marks[at][0] == "text" else ""
    form = re.sub(r"[(\[].*?[)\]]|[‘’]", "", HEAD.match(said)[1])
    return form.strip(), at


def plain(form: str) -> str:
    """The letters of a word alone. The book writes a nasal before its stop in both ways, saṃkhyā and saṅkhyā."""
    word = bare(solid(form)).replace("'", "")
    for stops, nasal in (("kg", "ṅ"), ("cj", "ñ"), ("ṭḍ", "ṇ"), ("td", "n"), ("pb", "m")):
        word = re.sub(f"{nasal}(?=[{stops}])", "ṃ", word)
    return word


def alike(form: str, other: str) -> bool:
    """Whether two spellings are the same word."""
    return plain(form) == plain(other)


def cuts(form: str) -> list[str]:
    """What is left of a word when its last member, its last two members … are taken away, the shortest first."""
    return [form[:m.start()] for m in re.finditer(f"[{HYPHEN}]", form) if m.start()]


def inside(form: str, end: str) -> list[str]:
    """Where an ending that the book prints in Nāgarī with a ring (‹ap-sarás, ˚rā -rā́›) may begin inside the word: before each
    sound that is the first of the ending, the last place first. Such a base is written with the ring: ‹ap-sa˚›."""
    units = [u for part in re.split(r"([-‿ ])", form) if part for u in ([part] if part in "-‿ " else sounds(part))]
    first = bare(sounds(end)[0])
    return ["".join(units[:i]) + RING for i in range(len(units) - 1, 0, -1) if bare(units[i]) == first]


def added(base: str, part: str) -> str:
    """A base with a part after it. The accent of a compound is the accent of its part (preface, p. ix)."""
    if base.endswith(RING):                            # the accent of a feminine is that of its stem
        return (base[:-1] if VOWELS.fullmatch(part) and part == bare(part) else bare(base[:-1])) + part
    last, first = sounds(re.sub(r"[-‿ !]", "", base))[-1:], sounds(part)[:1]
    hook = "‿" if last and first and vowel(last[0]) and vowel(first[0]) else "-"
    if base.startswith("!"):                           # ‹(á)- rāṣṭra›: the accent is told
        return base[1:] + hook + bare(part)
    return bare(base) + hook + part


def ended(base: str, letters: str) -> list[str]:
    """The bases that letters without a hyphen may stand after. They replace as many at the end of the word, and what stands after
    their hyphen is added: paurāṇa with i-ka is paurāṇika. The ring marks the place: ‹paurāṇ˚›. With ‹-ka, f. i-kā› the whole
    suffix is replaced, -tṛ has the feminine -trī, and the stem of a word in -in ends in i. Last comes the base as it is, for
    places where the book only leaves out the hyphen."""
    first, _, rest = re.match("([^-‿]*)([-‿]?)(.*)", letters).groups()
    out = []
    if re.fullmatch("t?rī", bare(letters)):
        return [without_end(base, letters[1:]) + RING] if bare(base).endswith("ṛ") else []
    if first and vowel(sounds(first)[0]) and base and not vowel(sounds(base)[-1]) and not bare(base).endswith("in"):
        return [base]                                  # a vowel does not replace a consonant
    if bare(base).endswith("in") and bare(first) == "i":
        out.append(without_end(base, "in"))
    if rest and bare(base).endswith("a-k" + bare(rest)[-1:].replace("ā", "a")) or rest == "kā" and bare(base).endswith("ka"):
        out.append(without_end(base, letters))
    return [*(b + RING for b in [*out, without_end(base, first)]), base]


def exchanged(base: str, letters: str) -> str:
    """The base with other letters at its end, as the part needs them: ({@i@}) {@-tā,@} after viṣād-in is viṣād-i-tā, and
    ({@iś@}) {@-ya,@} after bāl-iśa is bāl-iś-ya. Letters with an accent tell where the accent of the whole word is, and
    ({@hí-@}) {@-keśa,@} after hiraṇya that it is on the first syllable: híraṇya-keśa."""
    if bare(letters) != letters:
        base = bare(base)
        if letters.endswith("-"):
            return letters[:-1] + base[len(letters) - 1:]
    lost = "n" if bare(base).endswith("n") else "a" if vowel(sounds(base)[-1]) and not vowel(sounds(letters)[-1]) else ""
    if lost and bare(without_end(base, lost)).endswith(bare(letters)):
        base = without_end(base, lost)
    return without_end(base, letters) + letters


PREFIXES = frozenset("a an ati adhi anu antar apa api abhi ava ā ud ut upa dus duḥ dur duś duṣ ni nis nir niḥ niṣ niś parā pari pra prati vi "
                     "sam saṃ sa su ku kad puras tiras".split())
PREVERBS = frozenset("ati adhi anu antar apa api abhi ava ā ud upa dus ni nis parā pari pra prati vi sam saṃ".split()) - {"ā"}
SUFFIXES = frozenset("tā tva ka kā vat mat maya tas vant mant".split())
AFTER_ROOTS = frozenset("ana anā anī anīya aka akā ikā aṇa aṇā aṇīya āka in iṇ itṛ ayitṛ ayitavya itavya ayitnu iṣṇu uka ukā".split())


def possible(base: str, part: str) -> bool:
    """Not every word that the punctuation allows can take the part: an- stands only before vowels and a- only before consonants,
    a suffix is not added to a prefix, and -ana, -aka or -in follow a root that ends in a consonant."""
    low, start = bare(base), sounds(bare(part))[:1]
    if low == "an" and start and not vowel(start[0]) or low == "a" and start and vowel(start[0]):
        return False
    if bare(part) in AFTER_ROOTS and vowel(sounds(re.sub(r"[-‿ ˚]", "", low))[-1:][0] if low.strip("-‿ ˚") else "k"):
        return False
    return not (low in PREFIXES and bare(part) in SUFFIXES)


def several(said: str) -> list[str]:
    """The words that one piece of thick type holds: ‹-śaśāṅka, -śaśin, -sudhākara›, ‹ā, ī›, ‹-ka, i-ka›."""
    if LISTED.match(said):
        return re.split(r", ?| (?=-)", said)
    pieces = said.split(", ")
    return pieces if len(pieces) > 1 and all(PIECE.fullmatch(p) for p in pieces) else [said]


def labelled(words: list[Word]) -> None:
    """A label that stands directly before a word belongs to it and not to the word before: ‹abandon: pp. {@-kṛta,@} taken out›."""
    for before, word in zip(words, words[1:]):
        marks, run = list(before.marks), []
        while marks and (marks[-1][0] in ("lex", "ab") and marks[-1][1] in BEFORE or marks[-1][0] == "text" and not marks[-1][1].strip()):
            run.insert(0, marks.pop())
        labels = {text for kind, text in run if kind != "text"}
        own = next((kind in ("lex", "ab") and text in BEFORE for kind, text in word.marks if text.strip(" ,")), False)
        if labels and word.kind in ("part", "ending", "also") and (not own or labels & VERBAL):
            before.marks, word.marks = marks, run + word.marks


def verbal(form: str) -> bool:
    """Verbs are printed in capitals."""
    letters = re.sub(r"[\W\d_]", "", bare(form))
    return bool(letters) and letters == letters.upper() != letters.lower()


class Cutter:
    REFERRED = re.compile(r"(?:incorr\.|reading) *(?:\{%)?for(?:%\})? *$")

    def __init__(self, chosen: dict[tuple[str, int], str]):
        self.chosen, self.unused = chosen, set(chosen)

    def pick(self, article: Article, place: int, bases: list[str], sign: str, make) -> dict:
        """The base of a part: the first that the punctuation allows, or the one that joins.csv names."""
        bases = [b for b in dict.fromkeys(bases) if b]
        base = self.chosen.get((article.number, place), bases[0])
        self.unused.discard((article.number, place))
        return dict(base=base, form=make(base), choices=bases)

    @staticmethod
    def another(so_far: list[tuple[str, str]], after: list[tuple[str, str]]) -> bool:
        """Whether a word in Nāgarī is one more headword: it comes before the meaning, and its transliteration follows."""
        said = "".join(text for kind, text in so_far if kind not in GRAMMAR)
        return bool(after and after[0][0] == "text" and re.match(r" *\*?-?[^ ,;:.()=]+", after[0][1]) and not re.search(r"[a-zA-Z=]", said)
                    and not any(kind in GRAMMAR and text in ("v.", "incorr.") for kind, text in so_far))

    @staticmethod
    def named(marks: list[tuple[str, str]], text: str, after: tuple[str, str]) -> str:
        """The gender that stands directly before an ending: ‹m. N.; f. {@ā,@} earth›."""
        if len(marks) < 2 or marks[-1][0] != "text" or marks[-1][1].strip(" *") or marks[-2][0] != "lex" or marks[-2][1] not in ("m.", "f.", "n."):
            return ""
        return marks[-2][1] if VOWELS.fullmatch(re.sub(r"[,;:. ]+$", "", text).strip()) and after[0] == "text" else ""

    @staticmethod
    def replaces(one: str, sign: str, after: list[tuple[str, str]]) -> bool:
        """Whether a form without a hyphen before it holds letters that replace the end of the word: ‹i-ka, m.›, ‹ā, f.›, ‹ī-kṛ›,
        ‹d-artham, ad.›"""
        if " " in one or one.startswith("-") or bare(one) in PREVERBS or sign == "—":    # the dash repeats the whole word
            return False
        if re.fullmatch("[īū]-(?:kṛ|bhū|as)", bare(one)):
            return True
        said = (len(after) > 1 and after[0][0] == "text" and not re.sub(r"〈\d\.〉", "", after[0][1]).strip(" ,")
                and after[1][0] in ("lex", "ab") and after[1][1] not in ("P.", "Ā."))
        first = sounds(re.match(r"[^-‿]*", one.replace("(", "").replace(")", ""))[0])
        return bool(said and (sign in ";:," and len(sounds(one.replace("-", ""))) <= SHORT or len(first) <= 2))

    def asides(self, article: Article, marks: list[tuple[str, str]], i: int, page: int, outer: Word) -> tuple[list[Word], int]:
        """Words that the book explains in a bracket after another word: ‹cruel, pitiless ({@-tva,@} n. pitilessness)›. Returns them
        and the mark at which the rest of the bracket goes on."""
        found, j = [], i
        while [kind for kind, _ in marks[j:j + 3]] == ["bold", "text", "lex"] and marks[j + 1][1].strip(" ,") == "" and marks[j + 2][1] in ("f.", "m.", "n.", "ad.", "a."):
            found.append((j, re.sub(r"[,;:. ]+$", "", marks[j][1]).strip()))
            j += 3
            if [kind for kind, _ in marks[j:j + 2]] != ["text", "bold"] or marks[j][1].strip(" ,"):
                break
            j += 1
        before = re.sub(r"\{%|%\}", "", "".join(text if kind == "text" else "\0" for kind, text in outer.marks[-1:]))
        if not found or any(" " in form or "," in form for _, form in found) or not re.search(r"([(;,:.]|also) *$", before):
            return [], i
        said, depth = [], 1
        while j < len(marks) and depth:
            kind, text = marks[j]
            if kind == "text":
                for n, c in enumerate(text):
                    depth += (c in "([") - (c in ")]")
                    if not depth:
                        said.append((kind, text[:n]))
                        marks[j] = (kind, text[n:])
                        break
                if not depth:
                    break
            said.append((kind, text))
            j += 1
        first = next((m for m in said if m[1].strip(" ,")), ("", ""))
        if depth or not (first in (("ab", "abst. ɴ."), ("ab", "id."), ("ab", "ep."), ("ab", "spv.")) or first[0] == "text" and re.match(r" *(?!in all|on account|is used|iyam)(?:[A-Za-zĀ-ỿ][a-zā-ỿ]{3,}|¤?\d)", first[1])):
            return [], i
        out = []
        for n, (place, form) in enumerate(found):
            part, key = form.lstrip("-"), place * 10
            if form.startswith("-"):
                stem = without_end(outer.form, "in") if re.match("i-", bare(part)) and bare(outer.form).endswith("in") else ""
                bases = [stem.rstrip("-") if stem else outer.form, outer.form]
                got = self.pick(article, key, bases, "(", lambda b: added(b, part))
            else:
                got = self.pick(article, key, ended(outer.form, part) or [outer.form], "(", lambda b: added(b, part))
            last = n == len(found) - 1
            out.append(Word(article, place, page, "part" if form.startswith("-") else "ending", got["form"], got["base"], part, "(", "",
                            [marks[place + 2], *(said if last else [("text", ", ")])], got["choices"], key, aside=True))
        return out, j

    def words(self, article: Article) -> list[Word]:
        form, start = heading(article)
        if not alike(solid(form), roman(article.key)):
            form = self.chosen.get((article.number, 0), roman(article.key))
            self.unused.discard((article.number, 0))
        marks, page = article.marks, article.page
        rest = marks[start][1]
        lead = rest.partition("¦")[2] if "¦" in rest else rest
        star = lead.strip().startswith("*")
        lead = lead[HEAD.match(lead).end():]
        words = [Word(article, 0, page, "headword", form, marks=[("text", lead)] if lead else [], star=star)]
        last, before, heads = form, None, cuts(form) + [form]    # the last word; the base of the last part
        usual = ""                                     # the base of the last part that stands after a semicolon
        depth, i = sum(lead.count(c) for c in "([") - sum(lead.count(c) for c in ")]"), start + 1    # open brackets
        others = 0                                     # further forms of the headword in Nāgarī
        aside: list[tuple[Word, list[Word]]] = []      # the words explained in brackets, each list with the word that it stands by

        def add(kind: str, form: str, n: int = 0, **more) -> None:
            words.append(Word(article, i, page, kind, form, key=i * 10 + n, **more))

        def part(one: str, sign: str, n: int = 0, letters: str = "") -> None:
            """A part with a hyphen before it."""
            nonlocal before, last, usual
            adverb = one in ("m", "ṃ") and not letters
            if sign == ":" or adverb:
                bases = [last] if adverb else [last, *heads[::-1]]
            elif sign in (",", "\0") or sign == "start" and before:
                bases = [before or last, *cuts(last)[:1:-1], usual, *heads, last]
                if re.fullmatch("[aiī]?[nty]?[aiīā]?[kny]?[aiīā]?", bare(one)) and "-" in words[-1].part:
                    bases.insert(0, cuts(last)[-1])    # ‹-mard-a, m., -ana, n., -in, a.›
            else:
                bases = [usual, *heads, last]
            if re.match("t[rṛ]", bare(one)) and bare(last).endswith("-tṛ"):
                bases = [cuts(last)[-1]]               # ‹-tṛ, m., -trī, f.›
            if re.match("i-", bare(one)):               # ‹kāma-cār-in, a.: -i-tva, n.›
                bases = [without_end(b, "in").rstrip("-") if b and bare(b).endswith("in") else b for b in bases]
            bases = [b for b in bases if b and possible(b, one)] or [b for b in cuts(last)[::-1] if possible(b, one)] or [last]
            found = self.pick(article, i * 10 + n, bases, sign, lambda b: added(("!" if bare(letters) != letters else "")
                              + exchanged(b, letters) if letters else b, one))
            if sign not in ":,\0":
                usual = found["base"]
            add("part", n=n, part=one, sign=sign, letters=letters, **found)
            if not adverb:                             # ‹-m, ad.: -bhāva›: what follows is added to the word without its -m
                before, last = exchanged(found["base"], letters) if letters else found["base"], found["form"]

        while i < len(marks):
            kind, text = marks[i]
            if kind == "nagari" and depth == 0 and len(words) == 1 + others and self.another(words[-1].marks, marks[i + 1:i + 2]):
                # ‹joṅga, ˚ka -ka, n.›: another form of the headword
                starred, form, late, said = re.match(r"([ *]*)([^ ,;:.*]+)(\*?)[,.]?(.*)", marks[i + 1][1]).groups()
                others += 1
                if form.startswith("-") or text.startswith(RING):
                    end = re.sub(r"^\((.)\)", "", form.lstrip("-"))   # ‹-(ṇ)ḍika›
                    near = inside(heads[-1], end)
                    bases = [*near, heads[-1], *heads] if near and len(near[0]) * 2 >= len(heads[-1]) else [heads[-1], *near, *heads]
                    found = self.pick(article, i * 10, bases, RING, lambda b: added(b, end))
                    add("also", part=end, sign=RING, **found)
                    before, last = found["base"].rstrip(HYPHEN + RING), found["form"]
                else:
                    add("also", form, sign=",")
                    last = form
                words[-1].marks.append(("text", said))
                depth += sum(said.count(c) for c in "([") - sum(said.count(c) for c in ")]")
                words[-1].star = "*" in starred + late
                i += 2
                continue
            if kind == "page":
                page = int(text)
                i += 1
                continue
            if kind != "bold":
                words[-1].marks.append((kind, text))
                if kind == "text":
                    depth += sum(text.count(c) for c in "([") - sum(text.count(c) for c in ")]")
                i += 1
                continue
            said = re.sub(r"[,;:. ]+$", "", text).strip()
            so_far = "".join(t if k == "text" else "\0" for k, t in words[-1].marks).rstrip()
            following = [j for j in range(i + 1, min(i + 6, len(marks))) if marks[j][0] != "page" and not (marks[j] == ("text", " ") and marks[j - 1][0] == "page")][:3]
            next_marks = [marks[j] for j in following]
            after = next_marks[0] if next_marks else ("", "")
            named = self.named(words[-1].marks, text, after)          # ‹f. {@ā@} earth›: the label stands before the form
            if depth == 0 and (so_far.endswith("=") or self.REFERRED.search("".join(t for _, t in words[-1].marks[-5:]))):
                words[-1].marks.append((kind, text))   # ‹a. = {@-ga@}›, ‹incorr. for {@-soḍha@}›: no word of its own
                i += 1
                continue
            letters, star = "", so_far.endswith("*")
            if star:                                   # the star belongs to this word
                words[-1].marks[-1] = ("text", words[-1].marks[-1][1].rstrip()[:-1])
                so_far = so_far[:-1].rstrip()
            if (depth > 0 and after[0] == "text" and re.fullmatch(r"\)[- ]*", after[1]) and next_marks[1:2]
                    and next_marks[1][0] == "bold" and " " not in said and re.search(r"(^|[;:,.\0)] ?)\($", so_far)):
                # ‹({@di@}) {@-tā,@}›: letters that replace the end of the base before the part is added
                letters, so_far = said.lstrip("-"), so_far[:-1].rstrip()
                words[-1].marks[-1] = ("text", words[-1].marks[-1][1].rstrip()[:-1])
                depth -= 1
                page = int(next((t for k, t in marks[i + 1:following[1]] if k == "page"), page))
                i = following[1]
                next_marks = [m for m in marks[i + 1:i + 5] if m[0] != "page"]
                said = "-" + re.sub(r"[,;:. ]+$", "", marks[i][1]).strip().lstrip("-")
            elif depth > 0:                            # a form in round brackets, such as the feminine
                inner, j = self.asides(article, marks, i, page, words[-1]) if depth == 1 else ([], i)
                if inner:
                    aside.append((words[-1], inner))
                    i = j
                    continue
                words[-1].marks.append((kind, text))
                i += 1
                continue
            sign = so_far[-1:] if so_far else "start"
            if named and not depth:
                words[-1].marks[-2:] = []
                so_far = "".join(t if k == "text" else "\0" for k, t in words[-1].marks).rstrip()
                sign = so_far[-1:] if so_far else "start"
            many = several(said)
            near = [t.strip() for k, t in words[-1].marks if t.strip()][-1:]
            with_it = bool(near and (near[0] == "w." or re.search(r"\bwith$", near[0])))      # ‹with {@bhāga,@} m.›: no word of its own
            for n, one in enumerate(many):
                if n:
                    sign = ","
                chosen = self.chosen.get((article.number, i * 10 + n)) == "!"                  # joins.csv: a word in full
                if one.startswith("-") and len(one) > 1 and " " not in one and "—" not in one:
                    part(one[1:], sign, n, letters)
                elif not with_it and not chosen and (named or self.replaces(one, sign, next_marks[:2])):
                    bases = [last, *heads] if sign == ":" else [form, last, *heads] if sign != "," and re.fullmatch("[īū]-(?:kṛ|bhū|as)", one) else ([before or last, last] if words[-1].kind == "ending" else [last, before or last]) if sign == "," else [last, *heads]
                    bases = [b for base in bases for b in ended(base, one)] or [last]
                    add("ending", n=n, part=one, sign=sign, **self.pick(article, i * 10 + n, bases, sign, lambda b: added(b, one)))
                    before, last = before if sign == "," and before else last, words[-1].form
                elif (article.number, i * 10 + n) in self.chosen:    # a part whose hyphen is missing, or a word in full
                    found = self.pick(article, i * 10 + n, ["!"], sign, lambda b: added(b, one) if b != "!" else one)
                    add("part", n=n, part=one, sign=sign, **found)
                    before, last = found["base"], found["form"]
                else:
                    add("phrase" if " " in one or one.startswith("-") or "," in one else "with" if with_it else "whole", one, n, part=one, sign=sign)
                words[-1].star = star
                if named and not depth:
                    words[-1].marks.append(("lex", named))
            i += 1
        labelled(words)
        for outer, inner in reversed(aside):
            at = next(n for n, w in enumerate(words) if w is outer) + 1
            words[at:at] = inner
        return words
