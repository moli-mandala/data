"""Choose the older entry that a word of Platts belongs to: a headword of CDIAL, or a Persian or Arabic word.

Three questions are asked in this order; ``links_by_hand.csv`` decides the cases that were read one by one.
"A fitting meaning" is looked for in the short meaning of the entry first, then in all the meanings of the article.

1. Does CDIAL print this Hindi word itself?  The row then takes the parent that Jambu gives CDIAL's word.
2. Is the Sanskrit word that Platts cites a headword of CDIAL, with a fitting meaning?  For a word that he marks
   S the headword is the Sanskrit word.  He gives a Sanskrit equivalent for inherited and for learned words
   alike, so ``regular.py`` decides which of the two a word marked H is: the sound changes of Hindi lead to it
   (reflex), or only the few changes that a loan from Sanskrit undergoes (borrowed).
3. For words marked P or A: does Jambu have this Persian or Arabic word, with a fitting meaning?

A word is a loan if either book calls it one: a word marked S always is, and CDIAL's remarks ("H. {pakkā} (← P.)"),
which its compiled tables mostly lose, are in ``links_by_hand.csv`` with the lender's name.  A line there with a
lender and no etymon marks a loan whose source word Jambu does not have.

Every link also says who stands behind it (``Link.by``): nobody but Platts where the word itself is the Sanskrit,
Persian or Arabic one; CDIAL where it prints the Hindi word; otherwise the work that supports the link, and the
version of Claude that worked it out, as where Platts names a Sanskrit word and ``regular.py`` takes the Hindi one
for a loan.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import match
from cited import Citation, cited, iast
from describe import senses
from entries import Entry, brackets, house
from lookup import alike
from regular import Regular, learned

HERE = Path(__file__).resolve().parent
FAR = 0.34                          # a word further than this from both models is not linked without reading it
CLAUDE = "claude-opus-5-6"          # who wrote these rules and read the words of links_by_hand.csv


A_LETTER = re.compile(r"the \S+ (?:letter|vowel|consonant) of the\b")
PLACE = {False: "is a CDIAL headword", True: "stands beside a CDIAL headword"}


@dataclass
class Link:
    parent: str = ""                                    # a number of CDIAL or of Jambu's own sets (j40), or the f_… ID of another word
    kind: str = ""                                      # "reflex" or "borrowed"
    rule: str = ""
    others: list[tuple[str, str]] = field(default_factory=list)      # further parents
    rejected: list[str] = field(default_factory=list)
    measures: tuple[float, float] | None = None         # distance as an inherited word, as a loan
    lender: str = ""                                    # the language it was borrowed from, "?" if not known exactly
    by: str = ""                                        # who made the link, if not Platts himself

    def __bool__(self) -> bool:
        return bool(self.parent)


def nasals(key: str) -> str:
    """A spelling in which a nasal vowel and a vowel with a nasal before a stop are the same."""
    import unicodedata
    text = unicodedata.normalize("NFD", key)
    text = re.sub("\u0303", "~", text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(\u0304)~", r"~\1", text)
    text = re.sub(r"[ŋñṇnmṅ](?=[kgcjṭḍtdpb])", "~", text)
    return re.sub(r"~+", "~", text)


def loose_head(form: str) -> str:
    """A Sanskrit form without the points in which books differ: nasal signs, v for b, doubling after r."""
    key = match.sanskrit(form).replace("ŋ", "ṅ").replace("v", "b")
    key = re.sub(r"[ṅñṇnmṃ](?=[kgcjṭḍtdpb])", "ṃ", key)
    return re.sub(r"r([kgcjṭḍtdpbmyṇ])\1", r"r\1", key)


def stem_readings(form: str) -> list[str]:
    """A headword marked S as CDIAL may cite it: ātmā → ātman, dharmī → dharmin, mātā → mātṛ, jagat."""
    out = [form]
    for ending, stems in (("ī", ["in"]), ("ā", ["an", "ṛ"]), ("a", ["an", "at", "as"]), ("ān", ["ant", "at"]), ("o", ["as"])):
        if form.endswith(ending) and len(form) > len(ending) + 1:
            out += [form[:-len(ending)] + s for s in stems]
    return out


def persian_key(form: str) -> str:
    form = match.spelling(form).replace("ē", "e").replace("ō", "o").replace("ĕ", "i").replace("ŏ", "u").replace("xv", "x").replace("ʿ", "")
    return re.sub("ah$", "a", form)


def decided(row: dict[str, str]) -> Link:
    """A line of ``links_by_hand.csv``; one without an origin says why there is none."""
    parents, kinds = row["Etymon_ID"].split(), row["Kind"].split()
    pairs = list(zip(parents, kinds if len(kinds) == len(parents) else kinds * len(parents)))      # best first
    parent, kind = pairs[0] if pairs else ("", "")
    return Link(parent, kind, "read by hand" + (f": {row['Reason']}" if row["Reason"] else ""), pairs[1:], lender=row["Lender"], by=row["Source"])


class Linker:
    def __init__(self, repository: Path, cdial: match.Cdial | None = None):
        self.cdial = cdial or match.Cdial(repository, "H")
        self.regular = Regular(repository)
        self.heads: dict[str, list[match.Head]] = defaultdict(list)
        for heads in self.cdial.heads.values():
            for head in heads:
                self.heads[loose_head(head.form)].append(head)
        self.by_nasals: dict[str, list[match.Word]] = defaultdict(list)
        for (language, key), words in self.cdial.words.items():
            if language == "H":
                self.by_nasals[nasals(key)] += words
        self.form: dict[str, str] = {}                  # CDIAL number → headword as the sound rules read it
        self.named: dict[str, list[match.Head]] = defaultdict(list)     # words that CDIAL gives beside a headword
        self.named_form: dict[tuple[str, str], str] = {}
        self.tongue: dict[str, str] = {}                # f_… ID → name of the language, for lenders in Indo-Aryan
        with (repository / "cldf/languages.csv").open(encoding="utf-8", newline="") as handle:
            names = {row["ID"]: row["Name"] for row in csv.DictReader(handle)}
        self.donors: dict[str, dict[str, list[dict]]] = {"Pers": defaultdict(list), "Ar": defaultdict(list)}
        donors, beside = [], {}
        for row in match.Cdial._read(repository / "cldf/forms.csv"):
            if row["ID"] in self.cdial.head:
                self.form[row["ID"]] = row["Form"]
            elif row["Language_ID"] == "Indo-Aryan" and row["Cognateset"].endswith("@variant"):
                beside[row["ID"]] = row
            elif row["Language_ID"] in {"P", "L", "S", "G", "M", "B", "N"} and row["Source"].startswith("CDIAL"):
                self.tongue[row["ID"]] = names[row["Language_ID"]]
            elif row["Language_ID"] in self.donors and row["Gloss"] and not row["Redirect"] and not re.search(r"dialect:|loan-source", row["Tags"]):
                donors.append(row)
        rooted = {e["Child_ID"]: e["Parent_ID"] for e in match.Cdial._read(repository / "cldf/edges.csv") if e["Rank"] == "1"}
        for ident, row in beside.items():
            if rooted.get(ident) in self.cdial.head:
                head = match.Head(rooted[ident], row["Original"] or row["Form"], row["Gloss"])
                self.named[loose_head(head.form)].append(head)
                self.named_form[head.ident, head.form] = row["Form"]
        for row in sorted(donors, key=lambda r: (r["Status"] == "unlinked", r["ID"] not in rooted, r["Source"].startswith("zoller"), r["ID"])):
            for part in re.sub(r"\([^()]*\)", "", row["Form"]).split("/"):
                if part.strip(" -"):
                    self.donors[row["Language_ID"]][persian_key(part)].append(row)
        self.hand: dict[str, dict[str, str]] = {}
        path = HERE / "links_by_hand.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                self.hand = {row["Entry_Key"]: row for row in csv.DictReader(handle)}
            odd = [key for key, row in self.hand.items() if not set(row["Kind"].split()) <= {"reflex", "borrowed"}
                   or len(row["Kind"].split()) not in {min(1, len(row["Etymon_ID"].split())), len(row["Etymon_ID"].split())}]
            if odd:
                raise ValueError(f"links_by_hand.csv: no such kind of link: {odd}")

    # --------------------------------------------------------------------------- rule 1

    def printed(self, form: str, meaning: str, named: str = "") -> Link:
        """CDIAL's own placing of a Hindi word."""
        found = self.cdial.same_word(form, meaning, named)
        if not found.parent:
            words = self.by_nasals.get(nasals(match.spelling(form)), [])
            spellings = {match.spelling(w.form) for w in words} - {match.spelling(form)}
            for other in sorted(spellings):
                second = self.cdial.same_word(next(w.form for w in words if match.spelling(w.form) == other), meaning, named)
                if second.parent and all(match.shares(meaning, w.gloss) for w in words if w.parent == second.parent and w.gloss):
                    second.rule += ", nasal written differently"
                    found = second
                    break
        return Link(found.parent, found.kind, found.rule, found.others, found.rejected, lender=self.tongue.get(found.parent, ""), by="CDIAL")

    # --------------------------------------------------------------------------- rule 2

    def headwords(self, forms: list[str], declined: bool = True, beside: bool = False) -> list[match.Head]:
        """The CDIAL headwords that a cited Sanskrit form can be; attested ones before reconstructions.

        ``beside``: the words that CDIAL gives beside a headword instead, as ``abhraka`` at 550 ``abhra``.
        """
        found = {}
        for form in forms:
            for stem in match.stems(form) if declined else [form]:
                for head in (self.named if beside else self.heads).get(loose_head(stem), ()):
                    found.setdefault(head.ident, head)
        for ident in [i for i in found if "-" in i and i.split("-")[0] in found]:
            del found[ident]
        attested = {i: h for i, h in found.items() if not h.form.lstrip().startswith("*")}
        return list((attested or found).values())

    def fitting(self, heads: list[match.Head], meaning: str) -> list[match.Head]:
        return ([h for h in heads if match.shares(meaning, h.gloss)]
                or [h for h in heads if self.cdial.supports(h.ident, meaning)])

    def show(self, heads: list[match.Head]) -> list[str]:
        return [f"{h.ident} {h.form} '{h.gloss}'" for h in heads]

    def from_citation(self, meaning: str, citation: Citation, beside: bool) -> tuple[list[match.Head], bool, str]:
        """(headwords, whether their meaning fits, which reading of the citation found them)."""
        for reading, forms in (("the cited word", citation.forms), ("the cited word without its suffix", citation.bases)):
            heads = self.headwords(forms, beside=beside)
            if heads:
                good = self.fitting(heads, meaning)
                return good or heads, bool(good), f"{reading} {PLACE[beside]}"
        return [], False, ""

    def descent(self, entry: Entry, head: match.Head, citation: Citation | None) -> tuple[str, tuple[float, float]]:
        """Whether a Hindi word is inherited from a headword or a learned loan; "" when neither is likely."""
        verb = "verb" in entry.tags
        best: tuple[float, float] = (1.0, 1.0)
        for word in entry.spellings:
            form = house(word.form, word.profile)
            if not alike(house(entry.form, entry.profile), form):
                continue
            stem = re.sub("nā$", "", form) if verb else form
            sources = [head.form] if not verb else [head.form, re.sub("(?:ay)?a?t[iē]$", "", head.form)]
            read = self.named_form.get((head.ident, head.form)) or self.form.get(head.ident, head.form)
            pair = (self.regular.distance(read, form, verb),
                    min(learned(match.sanskrit(s), stem) for s in sources))
            best = min(best, pair, key=min)
        inherited, loan = best
        if min(best) > FAR:
            return "", best
        if inherited < loan and not kept(head.form, house(entry.form, entry.profile)):
            return "reflex", best
        if inherited == loan and citation and citation.prakrit and not kept(head.form, house(entry.form, entry.profile)):
            return "reflex", best
        return "borrowed", best

    def sanskrit(self, entry: Entry, meaning: str) -> Link:
        """A word marked S: the headword itself is the Sanskrit word."""
        for word in entry.spellings:
            for deva in word.deva:
                forms = stem_readings(iast(re.sub(r"[-\s]", "", deva)))
                other = Link()
                for beside, place in PLACE.items():
                    heads = next(filter(None, (self.headwords([form], False, beside) for form in forms)), [])
                    good = self.fitting(heads, meaning)
                    if good:
                        order = sorted(good, key=lambda h: first_place(meaning, h.gloss))
                        return Link(order[0].ident, "borrowed", f"a Sanskrit word that {place}",
                                    [(h.ident, "borrowed") for h in order[1:]], self.show([h for h in heads if h not in good]))
                    if heads and not other.rule:
                        other = Link(rule=f"the Sanskrit word {place} with another meaning", rejected=self.show(heads))
                if other.rule:
                    return other
        return Link()

    def hindi(self, entry: Entry, meaning: str, citation: Citation | None) -> Link:
        """A word marked H: the Sanskrit word in Platts's bracket is a headword, or else stands beside one."""
        if not citation:
            return Link()
        first = self.from_sanskrit(entry, meaning, citation, beside=False)
        second = first or self.from_sanskrit(entry, meaning, citation, beside=True)
        return second if second or not first.rejected else first

    def from_sanskrit(self, entry: Entry, meaning: str, citation: Citation, beside: bool) -> Link:
        heads, fits, reading = self.from_citation(meaning, citation, beside)
        if not heads:
            return Link(rule="the cited Sanskrit word is no CDIAL headword")
        if not fits:
            return Link(rule=f"{reading} with another meaning", rejected=self.show(heads))
        tried = [(h, *self.descent(entry, h, citation)) for h in heads]
        tried.sort(key=lambda t: min(t[2]))
        head, kind, measures = tried[0]
        if citation.doubtful:
            return Link(rule=f"{reading}, but Platts is not sure", rejected=self.show(heads), measures=measures)
        if len(tried) > 1 and min(tried[1][2]) == min(measures):
            return Link(rule="several CDIAL headwords fit", rejected=self.show(heads), measures=measures)
        if not kind:
            return Link(rule=f"{reading}, but the sounds do not agree", rejected=self.show(heads), measures=measures)
        return Link(head.ident, kind, reading, rejected=self.show([h for h in heads if h is not head]), measures=measures,
                    by=f"platts1884;{CLAUDE}")

    # --------------------------------------------------------------------------- rule 3

    def foreign(self, entry: Entry, meaning: str, letters: list[str]) -> Link:
        """A Persian or Arabic word of Jambu that a word marked as such continues.

        One that has neither an origin nor a page of its own counts only for a word that hangs on no other word of this
        book: otherwise the link would take the place of a relation that says more (bāzārī from bāzār).
        """
        rejected = []
        hangs = bool(entry.derived_from or entry.variant_of)
        for letter in letters:
            language = {"P": "Pers", "A": "Ar"}.get(letter)
            if not language:
                continue
            found = self.donors[language].get(persian_key(house(entry.form, entry.profile)), [])
            good = [row for row in found if match.shares(meaning, row["Gloss"])]
            sure = [row for row in good if row["Status"] != "unlinked" or not hangs]
            if sure:
                return Link(sure[0]["ID"], "borrowed", f"{'a Persian' if letter == 'P' else 'an Arabic'} word that Jambu has")
            rejected += [f"{row['ID']} {row['Form']} '{row['Gloss']}'" for row in found if row not in good]
        return Link(rule="Jambu's word of this spelling has another meaning" if rejected else "", rejected=rejected)

    # ---------------------------------------------------------------------- everything

    def chosen(self, key: str) -> Link:
        """The link that somebody chose for a row.  Compounds and second forms get one only this way."""
        return decided(self.hand[key]) if key in self.hand else Link()

    def link(self, entry: Entry) -> Link:
        if A_LETTER.match(entry.gloss):
            return Link(rule="the name of a letter")
        if entry.key in self.hand:
            return self.chosen(entry.key)
        answer = self.find(entry, entry.gloss)
        if not answer and "another meaning" in answer.rule and not entry.sub:
            second = self.find(entry, "; ".join([entry.gloss, *senses(entry.record.article.text)]))
            if second:
                second.rule += ", by one of its later meanings"
                return second
        return answer

    def find(self, entry: Entry, meaning: str) -> Link:
        letters = [x for x in entry.record.letters.split() if x != "?"]
        foreign = bool(letters) and set(letters) <= {"P", "A", "T", "E", "PORT."}
        text = entry.etymology or ("" if not entry.lead or entry.lead is entry else entry.lead.etymology)
        citation = None if entry.derived_from else cited(text)
        sanskrit = "S" in letters and "H" not in letters
        loan = self.sanskrit(entry, meaning) if sanskrit else Link()
        if loan:
            return loan
        named = ""
        if citation and not foreign:
            heads = self.headwords(citation.forms) or self.headwords(citation.bases)
            named = heads[0].ident if len(heads) == 1 else ""
        first = Link()
        for word in entry.spellings:
            form = house(word.form, word.profile)
            if word is not entry.spellings[0] and not alike(house(entry.form, entry.profile), form):
                continue
            answer = self.printed(form, meaning, named)
            if answer and sanskrit and answer.kind == "reflex":     # a loan, whether or not CDIAL says so
                answer.kind, answer.rule = "borrowed", answer.rule + ", which Platts marks as Sanskrit"
            if answer and not (foreign and answer.kind != "borrowed"):
                return answer
            if answer:                                      # P. barg "leaf" beside CDIAL's Hindi word of the same shape
                answer = Link(rule="the same form in CDIAL is an inherited word", rejected=[f"{answer.parent}", *answer.rejected])
            first = first if first.rule else answer
        if foreign:
            answer = self.foreign(entry, meaning, letters)
            return answer if answer or answer.rule else first
        answer = loan if sanskrit else self.hindi(entry, meaning, citation)
        if not answer:
            answer.rejected += [r for r in first.rejected if r not in answer.rejected]
            answer.rule = "; ".join(dict.fromkeys(rule for rule in (first.rule, answer.rule) if rule))
        return answer


def kept(source: str, form: str) -> bool:
    """Whether a word keeps what inherited Hindi words lose: a stop beside r, ś or ṣ, or jñ (spoken gy)."""
    source, form = match.sanskrit(source), match.sanskrit(form)
    before = [set(re.findall(r"[kgcjṭḍtdpbśsv](?=h?r)", text)) for text in (source, form)]
    after = [bool(re.search(r"r[kgcjṭḍtdpb]", text)) for text in (source, form)]
    return bool(before[0] & before[1] or all(after) or set("śṣ") & set(source) & set(form) or "jñ" in source and "gy" in form)


def first_place(gloss: str, other: str) -> int:
    """How early in a meaning the first word stands that another meaning shares."""
    for i, part in enumerate(re.split(r"[;,]", gloss)):
        if match.shares(part, other):
            return i
    return 99
