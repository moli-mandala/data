"""The meaning of each word: McGregor's senses in full, with the meanings that his cross-references point to."""
from __future__ import annotations

import os
import re
from dataclasses import replace

import gloss as writing
import parse
import refer
from labels import Labels
from lexicon import key
from supply import bones

SIGN = dict(zip("आइईउऊऋएऐओऔ", "ािीुूृेैोौ"))
# ‹-वर्ती. dwelling›, ‹esp. हो जाना. to come to an end›: a meaning of the word in compounds, or in one phrase
SELF = r"[-˚]?\s*(?:~\s*)?\{[^}]*\}-?"
FORE = re.compile(rf"\s*(\()?(?:(?P<how>esp|usu|often|also)\.? )?(?P<ask>w\. |with )?(?P<one>{SELF})(?:(?P<sign>,? (?:and|or)|,) (?:w\. )?(?P<two>{SELF}))?(?(1)\.?\)[.:,]?|[.:,])(?!\.)\s*(?P<rest>.*)", re.S)
IDEM = re.compile(r"id\b\.?\s*:?")
LATER = re.compile(r"(?P<literal>[^()]*(?:\([^()]*\)[^()]*)*)(?P<sign>[:,]) (?P<idem>id\b.*)", re.S)          # ‹lord of men: id.›
NOT_SHORT = re.compile(r"(?<!\balso )(?<!\. or )(?<![\w.])(arch|fig|iron|poet|prop)\.(?=\s*(?:$|;))")                   # ‹a branding-iron.›, ‹a support, prop.› are words
IN_BRACKET = r"\((?:[^()]|\([^()]*\))*\)"
STOPPED_NOTE = re.compile(rf"(?:(?<=[^\W\d_]{{4}})|(?<=\w\w\)))\. (?={IN_BRACKET}(?:$|;))|(?<=\w\w\))\. (?=\()")          # ‹hem. (cf. अँचरा)›
STOPPED_FORE = re.compile(rf"^({IN_BRACKET})\.(?= \w)")                                                      # ‹(forms nouns). giving›
TWO_LABELS = re.compile(r"^\(([^()]*)\) \((?!\d+[,)])([^()]*)\)(?= )")                                          # ‹(mythology) (mythology) a class of demons›
ELSEWHERE = re.compile(r"\s*see (?:hw|s\.vv?)\b\.?\s*")
LITERALLY = re.compile(r"(?P<literal>[^(){}=;]*(?:\([^()]*\)[^(){}=;]*)*)(?P<sign>[:,]) (?P<reference>=.*)", re.S)               # ‹man-lion: = नरसिंह›
OWN_LITERAL = re.compile(r"[^():;]*(?:\([^()]*\)[^():;]*)*: (?P<sense>.+)", re.S)                                   # ‹nectar-store: the moon; moonlight›
AHEAD = re.compile(r"(?P<said>(?:[^={}()]|\([^()]*\))*?)[\s:]*(?P<reference>=\s*[¹²³⁴~˚{-].*)", re.S)           # ‹(in poetry) = अगर›, ‹pl. = चरण-चिह्न, 2›
CLASSES = {t: c for c, tags in {"noun": "noun m f", "verb": "verb intr tr", "adj": "adj", "adv": "adv postp prep", "pron": "pron", "num": "num", "conj": "conj", "interj": "interj", "affix": "prefix suffix"}.items() for t in tags.split()}
SORTS = {**CLASSES, "postp": "postposition", "prep": "postposition"}
PARTICLES = {"w. encl": "with a particle", "encl": "enclitic", "particle": "particle", "stem": "stem"}
ITALIC = re.compile(r"(?P<sign>(?:=|\bsee|s\.v\.)\s*)(?P<sup><sp>\s*\d\s*</sp>)?\s*<i>(?P<word>[^<]*)</i>")      # ‹= <i>dhūmil</i>›


def split_top(text: str, sign: str = ";") -> list[str]:
    """``text`` cut at ``sign`` outside brackets."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth = depth + 1 if c in "([{" else max(0, depth - 1) if c in ")]}" else depth
        if c == sign and not depth:
            out.append(text[start:i])
            start = i + 1
    return [x.strip() for x in [*out, text[start:]] if x.strip()]


def same(form: str) -> str:
    """A phrase or compound without hyphens, spaces and what varies in spelling."""
    return key(form.replace("~", ""))


class Meanings:
    def __init__(self, articles, lexicon, written):
        """``written``: {(page, entry, number of the phrase): its forms in full}."""
        self.lexicon, self.written = lexicon, written
        self.phrases: dict[str, list] = {}
        self.after = {id(a): b for a, b in zip(articles, articles[1:])}
        for a in articles:
            for i, _ in enumerate(a.subs):
                for form in written[a.page, a.entry, i][0]:
                    self.phrases.setdefault(same(form), []).append((a, i))
        self.unresolved: list = []

    # ------------------------------------------------------------------ what a reference names
    def under(self, a, i, name: str):
        """Where ‹see s.v. X› leads: the same word among the phrases and compounds of X, or X itself for a combining form."""
        word, hom = name.strip(refer.RAISED), "".join(refer.DIGIT.get(c, "") for c in name)
        named = self.lexicon.find(word, hom)
        forms = [a.deva] if i < 0 else self.written[a.page, a.entry, i][0]
        for articles in (named, self.lexicon.find(word) if hom else []):                  # the raised number is sometimes wrong
            inside = [(b, k, f) for b in articles for k, _ in enumerate(b.subs) if (b, k) != (a, i) for f in self.written[b.page, b.entry, k][0]]
            for alike in (same, bones):
                fit = [(b, k, f) for b, k, f in inside if alike(f) in {alike(x) for x in forms}]
                close = [(b, k, f) for b, k, f in fit if any(same(f)[-1:] == same(x)[-1:] for x in forms)]
                for hits in (fit, close):
                    if hits and (alike is same or len({(id(b), k) for b, k, _ in hits}) == 1):
                        return hits[0][:2]
        return (named[0], -1) if named and i < 0 and a.deva.endswith("-") else None

    def own(self, a, i, words: str):
        """The phrase of the article ``a`` that ends in ``words``, a single word only if the headword is all that precedes it."""
        flat = lambda s: re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", s).replace("~", " ").replace("-", " ")).strip()
        rest, head = flat(words), flat(a.deva)
        for k, _ in enumerate(a.subs):
            forms = [flat(f) for f in self.written[a.page, a.entry, k][0]] if k != i else []
            if rest and any(f in (f"{head} {rest}", f"{rest} {head}") if " " not in rest else f" {f}".endswith(" " + rest) for f in forms):
                return a, k
        return None

    @staticmethod
    def elsewhere(a, i) -> bool:
        """Whether phrase ``i`` only sends the reader to its own headword: ‹गोसाईं, m. see hw.›"""
        return bool(a.subs[i].senses) and all(ELSEWHERE.fullmatch(s.text) for s in a.subs[i].senses)

    def ring(self, a, i, last: str):
        """The compound that ‹˚last› means in phrase ``i``: the one that has most letters in common with it."""
        ends = {last, SIGN.get(last[:1], last[:1]) + last[1:]}
        best = (2, None)
        for k, _ in enumerate(a.subs):
            for f in self.written[a.page, a.entry, k][0] if k != i else []:
                if any(f.endswith(x) for x in ends):
                    for mine in self.written[a.page, a.entry, i][0]:
                        n = len(os.path.commonprefix([f, mine]))
                        best = max(best, (n, k), key=lambda x: x[0])
        return (a, best[1]) if best[1] is not None else None

    def verbal(self, a, i) -> bool | None:
        """Is a phrase a verb (‹बक-झक करना›), a noun, adjective or adverb (‹बक-बक, f.›), or is that not said?"""
        if i < 0 or self.sort(a.subs[i].labels) & {"noun", "adj", "adv"}:
            return False
        return True if all(f.endswith("ना") for f in self.written[a.page, a.entry, i][0] or [""]) else None

    def place(self, a, i, t: refer.Target, under: str = ""):
        """(article, number of the phrase or -1) for one target of a reference in phrase ``i`` of ``a``."""
        if "~" in t.deva and t.kind == "word":        # ‹= जान ~ पर रखना›
            t = refer.Target("phrase", t.deva, t.hom, t.numbers)
        if under and t.kind == "word":
            for b in self.lexicon.find(under.strip(refer.RAISED), "".join(refer.DIGIT.get(c, "") for c in under)):
                for k, _ in enumerate(b.subs):
                    if (b, k) != (a, i) and any(same(f) == same(t.deva) for f in self.written[b.page, b.entry, k][0]):
                        return b, k
        if t.kind == "head":
            return a, -1
        if t.kind in ("id", "prec"):                  # not a word that has no meaning of its own: ‹˚ई, f.›
            before = [k for k in range(i - 1, -1, -1) if any(s.text.strip(" .,;") for s in a.subs[k].senses)] if i >= 0 else []
            if before and {self.verbal(a, i), self.verbal(a, before[0])} == {True, False}:  # ‹बक-झक, f. = ~. बक-झक करना, to chatter. बक-बक, f. id.› is the noun again
                mine = self.sort(a.subs[i].labels)
                before = [k for k in before if (mine & self.sort(a.subs[k].labels) if mine else self.verbal(a, k) == self.verbal(a, i))][:1] or before
            return (a, before[0] if before else -1) if i >= 0 else None
        if t.kind == "next":
            return ((self.after[id(a)], -1) if id(a) in self.after else None) if i < 0 else (a, i + 1) if i + 1 < len(a.subs) else None
        head = a.deva.strip("-")
        if t.kind in ("phrase", "ring"):
            form = t.deva.replace("~", head) if t.kind == "phrase" else head + t.deva.lstrip("-")
            for b, k in self.phrases.get(same(form), []):
                if b is a and k != i:
                    return b, k
            return self.ring(a, i, t.deva.lstrip("-")) if t.kind == "ring" and i >= 0 else self.own(a, i, t.deva)
        form = same(t.deva)
        for b, k in self.phrases.get(form, []):
            if b is a and k != i and not self.elsewhere(b, k):
                return b, k
        if i >= 0 and not t.hom and (found := self.own(a, i, t.deva)):                       # under आवाज़ ‹निकालना, = करना› means आवाज़ करना
            return found
        found = [b for b in self.lexicon.find(t.deva, t.hom) if not (b is a and i < 0)]
        if found:
            return self.likely(a, i, t, found), -1
        for b, k in self.phrases.get(form, []):
            if (b, k) != (a, i):
                return b, k
        if found := self.own(a, i, t.deva) if " " in t.deva.strip() else None:
            return found
        other = t.deva + "ना" if t.deva.endswith("-") else t.deva[:-1] + "ा" if t.deva.endswith("े") else ""        # चिंत-, चिंतना; जितने, जितना
        found = self.lexicon.find(other, t.hom) if other else []
        return (found[0], -1) if found and found[0] is not a else None

    @staticmethod
    def likely(a, i: int, t: refer.Target, found: list):
        """The homonym that a reference without a raised number means: the first one of the same word class, or with a hyphen like the reference."""
        if len(found) == 1 or t.hom:
            return found[0]
        sort = lambda w: {CLASSES[x] for x in Labels(w.labels).tags if x in CLASSES}
        mine = sort(a.head if i < 0 else a.subs[i])
        suffix = t.deva.startswith("-") or i < 0 and a.deva.startswith("-")
        return max(found, key=lambda b: (b.deva.startswith("-") == suffix, max(t.numbers, default=0) <= len(b.head.senses), bool(mine & sort(b.head)), -found.index(b)))

    # ------------------------------------------------------------------ meanings
    def marked(self, markup: str) -> str:
        """``refer.marks`` of a meaning, with the words that he names in italics after "=" or "see" in Devanagari like the others."""
        def one(m: re.Match) -> str:
            found = self.lexicon.by_roman(m["word"].strip(" .,"), re.sub(r"\D", "", m["sup"] or ""))
            return f"{m['sign']}{m['sup'] or ''}<deva>{found[0].deva}</deva>" if len({x.deva for x in found}) == 1 else m[0]
        return refer.marks(ITALIC.sub(one, markup))

    def ahead(self, a, piece: str) -> tuple[str, str]:
        """(labels in a bracket, the reference) of ‹Av. = चकवा›, ‹(in poetry) = अगर›; ("", "") if anything else stands before the "="."""
        m = AHEAD.fullmatch(piece)
        if not m or not m["said"].strip():
            return "", ""
        printed, left = parse.take_labels(re.sub(r"\b(Pl|HŚS)\b\.?", r"<i>\1</i>.", m["said"].strip()) + " ")
        left = left.strip(" .,")
        aside = left[1:-1].strip() if re.fullmatch(r"\([^()]*\)", left) else None
        if left and aside is None and left not in PARTICLES:
            return "", ""
        return self.labelled(a, printed, frozenset(), self.english(a, f"({aside})")[1:-1] if aside else PARTICLES.get(left, "")), m["reference"]

    def english(self, a, text: str) -> str:
        """Text in ``refer.marks`` form as plain English, the Hindi words in McGregor's transliteration."""
        text = re.sub(r"\{([^}]*)\}", lambda m: self.lexicon.spell(m[1]), text)
        text = re.sub(r"(?<![\w])~", re.sub("[-·]", "", a.tran), text)
        text = re.sub(r"[˚°]", "-", text)
        text = re.sub(r",[\s,]*(?=[),])|(?<=,)(?=[^\s\d,)])", lambda m: " " if not m[0] else "", text)
        return re.sub(r"\s+", " ", writing.full(text)).strip(" .,;:")

    def rest(self, a, piece: str) -> str:
        """What follows an ‹id.› that is not the whole meaning: ‹id. (often of an outcry)›, ‹id.: to be sated›."""
        said = IDEM.sub("", piece).strip(" .,;:")
        if not said or re.fullmatch(refer.NUMBERS, said) or not parse.take_labels(said + ". ")[1].strip(" .,;:"):        # ‹id., 2›, ‹id. adv.›
            return ""
        return (": " if IDEM.match(piece)[0].endswith(":") else " " if said.startswith("(") else ", ") + self.english(a, said)

    def labelled(self, a, printed: list[str], known: set[str] = frozenset(), fore: str = "") -> str:
        """The labels of a meaning in words, in a bracket: ‹(Braj, music)›."""
        words = ", ".join(x for x in (self.english(a, refer.marks(Labels(printed).said(known))), fore) if x)
        return f"({words})" if words else ""

    def fore(self, a, text: str) -> tuple[str, str]:
        """(what a meaning is limited to, the meaning): ‹esp. हो जाना. to come to an end›, ‹-वर्ती. dwelling›."""
        m = FORE.match(text)
        if not m:
            return "", text
        how = {"esp": "especially ", "usu": "usually ", "often": "often ", "also": "also "}.get(m["how"], "")
        said = []
        for x in (m["one"], m["two"]):
            if x:
                word = re.sub(r"\s+", " ", re.sub(r"[{}˚]", "", x).replace("~", a.deva.strip("-"))).strip()
                said.append("" if same(word) == same(a.deva) else self.lexicon.spell(word.strip("- ") if m["one"] is x else word).strip())
        if m["ask"]:
            return f"{how}with {' or '.join(x for x in said if x)}", m["rest"]
        if not said[0]:
            return f"{how}in compounds" + (f", also {said[1]}" if len(said) > 1 and said[1] else ""), m["rest"]
        return how + " or ".join(x for x in said if x), m["rest"]

    @staticmethod
    def numbered(word, numbers) -> list:
        """The senses with these printed numbers; DSAL has some numbers twice and leaves out a first one."""
        marks, out = [s.number for s in word.senses], []
        for n in numbers:
            at = marks.index(n) if marks.count(n) == 1 else n - 1 if len(set(marks)) < len(marks) or n == 1 and not marks[0] else -1
            if not 0 <= at < len(marks):
                return []
            out.append(word.senses[at])
        return out

    @staticmethod
    def sort(labels: list[str]) -> set[str]:
        return {SORTS[x] for x in Labels(labels).tags if x in SORTS}

    def fitting(self, a, i: int, own: set[str]) -> list | None:
        """The senses that have the word class of the word that refers to them: ‹झट से, adv. = झट› means only ‹quickly, at once›."""
        if len(own) != 1 or not own <= {"adv", "adj", "noun"}:
            return None
        word, units = a.head if i < 0 else a.subs[i], []
        now = self.sort(word.labels)
        for s in word.senses:
            for n, part in enumerate(split_top(s.text)):
                labels, text = parse.take_labels(part) if n else (s.labels, part)
                now = self.sort(labels) or now
                units.append((s, own <= now or own == {"noun"} and now == {"pron"}, " ".join([*(x for x in labels if n and not self.sort([x])), text])))
        if all(fits for _, fits, _ in units) or not any(fits for _, fits, _ in units):
            return None
        return [replace(s, labels=[x for x in s.labels if not self.sort([x])] if mine[0][1] else [], text="; ".join(text for _, fits, text in mine if fits))
                for s in word.senses if (mine := [u for u in units if u[0] is s]) and any(fits for _, fits, _ in mine)]

    def senses(self, a, i: int, numbers=(), seen=(), nested=False, only=None) -> list[str]:
        """The meanings of a word, or those with the given numbers, or ``only`` some."""
        word = a.head if i < 0 else a.subs[i]
        wanted = only if only else word.senses and self.numbered(word, numbers) or word.senses
        out = [self.sense(a, i, s, numbers, seen, nested or len(wanted) > 1) for s in wanted if id(s) not in seen and len(seen) <= 6]
        return [x for x in out if x]

    def sense(self, a, i: int, s, numbers=(), seen=(), nested=False) -> str:
        """One meaning, with its labels in a bracket and the meanings of the words that it refers to."""
        word, pieces = a.head if i < 0 else a.subs[i], []
        known = set(Labels(word.labels).tags)
        at = next((n for n, x in enumerate(word.senses) if x is s), 0)
        text, labels, fore = NOT_SHORT.sub(r"\1", self.marked(s.text)), list(s.labels), ""
        if i < 0:
            fore, text = self.fore(a, text)
            more, text = parse.take_labels(text) if fore else ([], text)
            labels += [x for x in more if x != "formant."]
        own = self.sort(word.labels)
        for x in word.senses[:at + 1]:
            own = self.sort(x.labels) or own
        parts = split_top(text)
        if numbers and len(word.senses) == 1 and max(numbers) <= len(parts):                # ‹= ~ निकलना, 3.› is the third part of a phrase without numbers
            parts = [parts[n - 1] for n in numbers]
        for n, piece in enumerate(parts):
            got, said, r, whole = "", "", refer.read(piece), None
            if not r and (whole := LITERALLY.fullmatch(piece)):
                r = refer.read(whole["reference"])
                r, whole = (r, whole) if r and (r.targets or r.under) and not r.said else (None, None)
            if not r:
                said, reference = self.ahead(a, piece)
                r = refer.read(reference) if reference else None
                if r and any(t.kind == "head" for t in r.targets):
                    r = None
            if not r and (m := re.fullmatch(r"(?:=\s*(?:\{[^}]*\}):\s*|=\s*(?=[A-Za-z(])|see \{[^}]*\} (?=\"))(.*)", piece, re.S)):      # ‹= सुख-रास: a title of Rām›, ‹= haze›, ‹see यह "this"›
                piece = m[1].replace('"', "") if m[0].startswith("see") else m[1]
            if r and not r.targets and not r.under and n:           # ‹the letter न; see s.v.›: the word has an article of its own
                continue
            later = LATER.fullmatch(piece) if at or i >= 0 else None
            literal, piece = (self.english(a, later["literal"]) + later["sign"] + " ", later["idem"]) if later else ("", piece)
            if IDEM.match(piece) and (at or i >= 0):               # ‹id.› is the sense before it, or the word before it
                if at:
                    before = word.senses[at - 1]
                    got = self.of(a, i, (), (*seen, id(s)), True, [before]).removeprefix(self.labelled(a, before.labels, known)).strip()
                elif spot := self.place(a, i, refer.Target("id")):
                    n = r.targets[0].numbers if r and r.targets else ()
                    got = self.of(*spot, n, (*seen, id(s)), nested, None if n else self.fitting(*spot, own))
                if literal and got:                            # its own literal meaning, and the sense of the word before without that word's literal one
                    m = OWN_LITERAL.fullmatch(got)
                    got = (m["sense"] if m else got) if later["sign"] == ":" else ", ".join(x for x in got.split(", ") if x != literal[:-2])
                got = f"{literal}{got}{self.rest(a, piece)}" if got else ""
                if not got:
                    self.unresolved.append((a, i, piece))
            elif r and (r.targets or r.under) and r.sign != "cf.":
                if i < 0 and r.targets and r.targets[0].kind == "head":                     # ‹4. = ~, 2; …› in the word's own article
                    pieces.append(f"in {'sense' if len(r.targets[0].numbers) == 1 else 'senses'} {', '.join(map(str, r.targets[0].numbers))}" if r.targets[0].numbers else "the same")
                    continue
                spots = [(self.place(a, i, t, r.under), t.numbers) for t in r.targets] or [(self.under(a, i, r.under), ())]
                found = [self.of(*spot, n, (*seen, id(s)), nested, None if n else self.fitting(*spot, own)) for spot, n in spots if spot]
                got = next((g for g in found if g), "")
                if not got and seen and any(spot and any(id(x) in seen for x in (spot[0].head if spot[1] < 0 else spot[0].subs[spot[1]]).senses) for spot, _ in spots):
                    continue                                                                # ‹जागृत = जाग्रत्› under जाग्रत्
                if not got:
                    self.unresolved.append((a, i, piece))
                else:
                    got = f"{said} {'perhaps ' if r.doubt else ''}{got}{f' ({self.english(a, r.said)})' if r.said else ''}".strip()
                    if whole and own == {"noun"} and re.match(r"(?:\([^()]*\) )*to (?!the |a |an |one)", got):
                        got = f"{self.english(a, whole['literal'])}: ({self.english(a, whole['reference'])})"                    # ‹turning over in sleep: = करवट बदलना›
                    elif whole:                                # without the literal meaning of the word that it refers to
                        m = OWN_LITERAL.fullmatch(got)
                        got = m["sense"] if m else got
                        got = f"{self.english(a, whole['literal'])}{':' if got.startswith('(1') else whole['sign']} {got}"
            if not got and n:                     # ‹a goad; fig. a spur›
                printed, rest = parse.take_labels(piece)
                rest = re.sub(r"^=\s*(?=[A-Za-z(])", "", rest)
                got = " ".join(x for x in (self.labelled(a, printed), self.english(a, rest)) if x) if printed and rest.strip(" .,;:") else ""
            pieces.append(got or self.english(a, piece))
        text = "; ".join(x for x in pieces if x)
        text = " ".join(x for x in (self.labelled(a, labels, known, fore), ("perhaps " if s.doubt and len(word.senses) > 1 else "") + text if text else "") if x)
        text = STOPPED_FORE.sub(r"\1", STOPPED_NOTE.sub(" ", text))
        text = re.sub(r"\. (?=(?:e\.g\.|see) )", "; ", re.sub(r"[\s.]*[—–]\s*$", "", text))                                    # ‹devoid of. e.g. …›, ‹a nip, pinch. —›
        text = re.sub(r"(?<=[^\W\d_]{4})\. (?=\()", "; ", text)                              # ‹ups and downs. (mathematics) involution›
        text = re.sub(rf"^((?!=)(?:[^()=]|{IN_BRACKET})*?[^\s=(])\.? = ([^;()=]+)$", r"\1 (= \2)", text)                 # ‹blackness, &c. = कालिख›
        return TWO_LABELS.sub(lambda m: f"({', '.join(dict.fromkeys(f'{m[1]}, {m[2]}'.split(', ')))})", re.sub(r"; (?=etc\.$)", ", ", re.sub(r"\b(etc|A\.D|B\.C)(?![.\w])", r"\1.", text)))

    def lead(self, a, i: int, seen=()) -> str:
        """The general meaning that stands before the numbered ones: ‹the thigh and leg: 1. the body›."""
        s = (a.head if i < 0 else a.subs[i]).lead
        return self.sense(a, i, s, (), seen) if s and re.sub(r"[\s.]+$", "", s.text).endswith(":") else ""

    def remark(self, a, i: int) -> str:
        """What stands before the numbered meanings and is no meaning: ‹used w. neg.›, ‹esp. -सेवी›."""
        s = (a.head if i < 0 else a.subs[i]).lead
        if not s or self.lead(a, i):
            return ""
        fore, text = self.fore(a, refer.marks(s.text)) if i < 0 else ("", refer.marks(s.text))
        text = re.sub(r"^\(([^()]*(?:\([^()]*\)[^()]*)*)\)\.?$", r"\1", text.strip())
        return ", ".join(x for x in (fore, ("perhaps " if s.doubt else "") + self.english(a, text + ".")) if x)

    def of(self, a, i: int, numbers=(), seen=(), nested=False, only=None) -> str:
        """The meaning in one line, the senses numbered unless the line is itself one sense of a word."""
        word = a.head if i < 0 else a.subs[i]
        found = self.senses(a, i, numbers, seen, nested, only)
        subject = "" if seen else self.labelled(a, [x for x in word.labels if "<i>" in x and not re.search("Pl|HŚS|HSS", x)])
        text = "; ".join(f"({n}) {x}" for n, x in enumerate(found, 1)) if len(found) > 1 and not nested and not any(re.match(r"\(\d", x) for x in found) else "; ".join(found)
        lead = self.lead(a, i, seen) if text and not only and not self.numbered(word, numbers) else ""
        text = re.sub(r" +", " ", f"{subject} {lead}{':' if lead else ''} {text}").strip()
        return TWO_LABELS.sub(lambda m: f"({', '.join(dict.fromkeys(f'{m[1]}, {m[2]}'.split(', ')))})", text) if subject and not lead else text
