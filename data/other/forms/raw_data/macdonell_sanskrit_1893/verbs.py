"""Read the article of a verb.

Macdonell prints roots in capitals: the classes with their present stems come first, then the meanings, the past participle, the causative,
the desiderative and the intensive; then every combination with preverbs in the same order, each opened by the preverbs in thick type:

    JAS, Ⅰ. Ā. {jása,} be exhausted; cs. {jāsaya,} P. exhaust, quench. {ud,} cs. exterminate.

Each of these is a word of its own here: the root, the root with its preverbs, and every causative, desiderative, intensive or participle
for which the book gives a meaning. The other forms are kept as notes."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from meaning import LOOSE
from source import Article
from spelling import bare, nfc
from words import HEAD, heading

PREVERB = {**{p: p for p in "ati adhi anu antar apa api abhi ava ā ud upa dus ni nis parā pari pra prati vi sam accha acchā puras tiras āvis alam aram saha palā pali pi".split()},
           "saṃ": "sam", "ṇi": "ni", "ut": "ud", "uc": "ud", "nir": "nis", "niṣ": "nis", "niḥ": "nis", "acchā̆": "acchā", "sáṃ": "sam"}
STEM = {"cs.": "caus", "des.": "desiderative", "intv.": "intensive", "den.": "denom"}
NONFINITE = {"pp.": "pp", "gd.": "ger", "abs.": "ger", "fp.": "fp", "inf.": "inf"}
VOICE = {"P.": "active", "Ā.": "middle"}
MEANT = {"act.": "active", "ps.": "passive"}           # of a participle: ‹pp. āviṣṭa, 1. with act. mg. having entered; 2. with ps. mg. filled with›
TENSE = {"pf.": "perfect", "aor.": "aorist", "impf.": "imperfect", "ft.": "future", "fut.": "future", "impv.": "imperative", "subj.": "subjunctive", "opt.": "optative", "pot.": "optative",
         "ps.": "passive", "gd.": "gerund", "inf.": "infinitive", "fp.": "future participle", "pr.": "present", "pt.": "participle", "pp.": "past participle", "cs.": "causative",
         "des.": "desiderative", "intv.": "intensive", "act.": "active", "red.": "reduplicated", "redupl.": "reduplicated", "prec.": "precative", "irr.": "irregular", "irreg.": "irregular",
         "sg.": "singular", "pl.": "plural", "du.": "dual", "1": "1st person", "2": "2nd person", "3": "3rd person", "abs.": "gerund", **VOICE}
GRAMMAR = frozenset({*TENSE} - {*NONFINITE, *STEM}) | frozenset("cond. prs. pers. ind. mg. st. imps. periph. str. strg. wk. f. m. n. vbl.".split())
PERIOD = {"V.": "Vedic", "E.": "epic", "C.": "classical", "Br.": "Brāhmaṇas", "S.": "Sūtras", "U.": "Upaniṣads", "P.": "Purāṇas", "RV.": "Rigveda", "AV.": "Atharvaveda", "YV.": "Yajurveda",
          "VS.": "Vājasaneyi-Saṃhitā", "TS.": "Taittirīya-Saṃhitā", "SV.": "Sāmaveda", "ŚB.": "Śatapatha-Brāhmaṇa", "metr.": "for the metre", "gr.": "grammarians"}
ENDS = frozenset(("id.", "q. v.", "vb.", "s. v.", "etc.", "athg.", "sthg."))       # labels whose own full stop can end the sentence
LINK = re.compile(r"(?:(?:only|also|strong|weak|or|and|with|in|simple|verb|used|of|rarely|rare|generally|sometimes|often|less commonly|commonly|very|usually|mostly|both|from|except|the|form|forms|stem|base|later|as|if|i|ī|upa)\b|[\s,&+*±?–]|\d\.?)*")
MEANINGS = frozenset(("form", "strong", "weak", "simple", "rare", "used", "later", "base", "stem", "verb", "except"))         # words of LINK that can also be a meaning
ROOTS = re.compile(r"(?<![\w.])([A-ZĀĪŪṚṜḶḸṄÑṬḌṆŚṢṂḤ‿-]{2,})(?![\w.])")          # another spelling of the root, in capitals
SPLIT = re.compile(r"(〈\d*\.?〉|[;:.,!?])")
NEST = re.compile(r"<(lex|ab|cl|per|ls|lang)(?: [^>]*)?>(.*?)</\1>")
SECOND = re.compile(r"(?:[tnṇṭḍ]a|aya|[yj]ate|jate|[sṣ]a|māna|āna|[^ṛ]vat|[^v]at|iḻa|ugdha|gdha|ḍha|ddha|bdha)$")       # the ends of second forms with a meaning of their own
TARGET = r"\s*(?:√ ?)?((?:⟨\d⟩ ?)?[^\s,.;()\[\]⟨⟩]+)"
SEE = re.compile(rf"{TARGET}(?:(?: and|,(?= √)){TARGET})?")          # ‹v. ṚC›, ‹v. ŚĀ and ŚYĀ›
NUMBERED = re.compile(r"⟨(\d)⟩ ?")                     # the number of a homonym
ALSO = "also "                                         # before the other forms that stand beside the first one
ADDED = re.compile(r"-?(m|vat|tara|tā|tva|ā)")            # words made from a participle: ‹vyakta, clear: -m, ad. distinctly›
# the participles and gerunds that no causative, intensive or desiderative has
SIMPLE = {"pp": re.compile("(?<!p)(?<!i)t[āa]$|[ṣ]ṭ[āa]$|ḻh[āa]$|ḍh[āa]$|[nṇ]a$|^i-ta$"), "ger": re.compile("(?:hītvā|tuṣya|sṛtya)$")}
# further forms of a verb that the book sets in the middle of its article, each with a meaning of its own
OWN = {("6186", "upa-skṛ"): ("upa",), ("6186", "pari-ṣkṛ"): ("pari",), ("15623", "luṭat"): None, ("16088", "uśat"): None, ("19605", "prasūta-mātra"): None}
# The meaning after a row of forms is that of the verb, although the last form is a participle, or a causative or intensive that
# stands for the simple verb: ‹VṚT, pf. …, pt. …, turn›. True: of the last form too.
ROW = {"7370": False, "11658": True, "12989": True, "13066": True, "14401": True, "15266": False, "15273": False, "15274": False, "16780": True, "17389": False,
       "17474": False, "17681": False, "18209": False, "18386": False, "19899": False}
ROMAN = {"Ⅰ": "1", "Ⅱ": "2", "Ⅲ": "3", "Ⅳ": "4", "Ⅴ": "5", "Ⅵ": "6", "Ⅶ": "7", "Ⅷ": "8", "Ⅸ": "9", "Ⅹ": "10"}


def preverbs(text: str) -> list[str]:
    """The preverbs of a thick form that holds nothing else: ‹sam-anu-pra› is sam, anu, pra."""
    text = re.sub(r"[-‿ ]", "", bare(text))
    out, at = [], 0
    while at < len(text):
        m = next((p for p in sorted(PREVERB, key=len, reverse=True) if text.startswith(p, at)), None)
        if m is None:
            return []
        out.append(PREVERB[m])
        at += len(m)
    return out


def skeleton(text: str) -> str:
    """The consonants of a form, without the differences that sandhi makes."""
    text = re.sub(r"[^a-zāīūṛṝḷḹṅñṭḍṇśṣṃḥḻ]", "", bare(text).lower()).replace("cch", "ś").translate(str.maketrans("ṇñṅṃṣśṭḍḻṛṝḷḹ", "nnnnsstdlrrll"))
    return re.sub("[aāiīuūeo]", "", re.sub("(?<=[kgcjtdpb])h", "", text))


@dataclass
class Token:
    kind: str                                          # words, stop, label, form, round
    text: str
    place: int
    page: int
    tag: str = ""                                      # of a label: lex, ab, cl or per; of words: italic
    inside: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Unit:
    """One of the words of the article."""
    pre: tuple[str, ...]
    stem: str                                          # "", caus, desiderative, intensive
    kind: str                                          # verb, pp, ger, participle …
    page: int
    place: int                                         # the mark at which it begins
    forms: list[str] = field(default_factory=list)     # as printed after its label
    marks: list[tuple[str, str]] = field(default_factory=list)
    grammar: list[str] = field(default_factory=list)   # ‹class 2, active, é-ti›
    others: list[str] = field(default_factory=list)    # further forms: ‹passive dhīyáte›
    shapes: list[str] = field(default_factory=list)    # ‹-ṇī›: what the root looks like after the preverb
    remarks: list[str] = field(default_factory=list)   # ‹only with vi and sam›
    told: bool = False                                 # whether a meaning has come
    of: Unit | None = None                             # the participle that it is made from, ‹vyakta: -m›

    @property
    def key(self) -> tuple:
        return self.pre, self.stem, self.kind


class VerbArticle:
    """The units of one article, in the order of the book."""

    def __init__(self, article: Article):
        self.article, self.units = article, []
        self.root, start = self.head(article)
        self.also: list[str] = []                      # further spellings of the root in the heading
        self.idioms: list[str] = []
        self.see: list[str] = []                       # other roots that the article points to instead of a meaning: ‹2. das›
        self.tokens = self.cut(start)
        self.at = Token("words", "", start, article.page)
        self.scan()
        for u in self.units:                           # ‹cs. janáya … pp. jātá›: a participle of the simple verb that stands after the causative
            if u.stem and u.kind in SIMPLE and u.forms and all(SIMPLE[u.kind].search(bare(nfc(f)).strip(" ,;:.")) for f in u.forms):
                u.stem = ""
        if article.number in ROW:
            root = self.units[0]
            first = next(u for u in self.units if u.told)
            assert not root.told and not first.pre and first is not root, article.number
            root.marks, root.told = list(first.marks), True
            if not ROW[article.number]:
                first.marks, first.told = [], False

    def head(self, article: Article) -> tuple[str, int]:
        return heading(article)

    def cut(self, start: int) -> list[Token]:
        """The article as words, stops, labels, thick forms and whole brackets."""
        marks = self.article.marks
        first = marks[start][1]
        first = first.partition("¦")[2] if "¦" in first else first
        flat = [(start, "text", first[HEAD.match(first).end():]), *((i, *m) for i, m in enumerate(marks) if i > start)]
        merged: list[tuple[int, str, str]] = []        # without the Nāgarī; the number of a homonym stands in its text: ‹√ ⟨2⟩ das›
        for i, kind, text in flat:
            if kind == "hom":
                text = f"⟨{text.strip('.')}⟩"
            if kind == "nagari":
                continue
            if kind in ("text", "hom") and merged and merged[-1][1] == "text":
                merged[-1] = (merged[-1][0], "text", merged[-1][2] + (text if kind == "hom" or merged[-1][2][-1:] != "⟩" else text.lstrip()))
            else:
                merged.append((i, "text" if kind == "hom" else kind, text))
        flat = merged
        out, page, depth, inside = [], self.article.page, 0, None
        space = ""                                     # one that stands alone: ‹{%any one%} (<ab>g.</ab>) {%or anything%}›

        def put(i: int, kind: str, text: str, tag: str = "") -> None:
            nonlocal space
            if inside is not None:
                inside.inside.append((kind, text))
            elif kind == "text" or kind == "italic":
                for piece in SPLIT.split(text):
                    if piece.strip():
                        stop = SPLIT.fullmatch(piece)
                        out.append(Token("stop" if stop else "words", piece if stop else space + piece, i, page, tag))
                        space = ""
                    elif piece:
                        space = " "
            else:
                out.append(Token("form", text, i, page) if kind == "bold" else Token("label", text, i, page, kind))
                space = ""

        for i, kind, text in flat:
            if kind == "page":
                page = int(text)
            elif kind in ("text", "italic"):
                at, pieces = 0, []
                for m in NEST.finditer(text) if kind == "italic" else ():
                    pieces += [(kind, text[at:m.start()]), (m[1], m[2])]
                    at = m.end()
                for k, piece in [*pieces, (kind, text[at:])]:
                    if k != kind:
                        put(i, k, piece)
                        continue
                    for part in re.split(r"([(\[\])])", piece):
                        if part and part in "([":
                            depth += 1
                            if depth == 1:
                                inside = Token("round", part, i, page)
                        if part:
                            put(i, kind, part, "italic" if kind == "italic" else "")
                        if part and part in ")]" and depth:
                            depth -= 1
                            if depth == 0:
                                done, inside = inside, None
                                out.append(done)
            else:
                put(i, kind, text)
        if inside is not None:                         # a bracket that is not closed
            out.append(inside)
        joined: list[Token] = []                       # ‹{api}-{pāthaya,}›
        for token in out:
            if token.kind == "form" and len(joined) > 1 and joined[-1].kind == "words" and joined[-1].text.strip() in ("-", "‿") and joined[-2].kind == "form" and preverbs(joined[-2].text):
                hyphen = joined.pop().text.strip()
                first = joined[-1].text.strip()
                joined[-1] = Token("form", first + hyphen + token.text, joined[-1].place, joined[-1].page, "joined", [("bold", first)])
            else:
                joined.append(token)
        return joined

    def unit(self, pre: tuple, stem: str, kind: str, form: str = "", new: bool = False) -> Unit:
        for u in self.units:
            if not new and u.key == (pre, stem, kind) and (kind == "verb" or not form or form in u.forms or not u.forms):
                if u.marks:
                    u.marks.append(("text", "; "))
                return u
        self.units.append(Unit(pre, stem, kind, self.at.page, self.at.place))
        return self.units[-1]

    def belongs(self, form: str, pre: tuple = ()) -> bool:
        """Whether a form is one of the root, and not an idiom: ‹dhitsa› is one of dhā."""
        root, this = skeleton(self.root), skeleton(form)
        return bool(this) and (not root or this.startswith(root[0]) or this[1:].startswith(root) or bool(pre) and root[:2] in this) and bool(SECOND.search(bare(form)))

    def combined(self, form: str) -> tuple[list[str], str]:
        """‹pari-ṣvaja›: the preverbs and what the root looks like after them."""
        plain = bare(form)
        for cut in range(len(plain) - 1, 0, -1):
            pre = preverbs(plain[:cut].rstrip("-‿"))
            if pre and plain[:cut] not in ("a",) and skeleton(plain[cut:])[:2] == skeleton(self.root)[:2] and len(plain) - cut >= 3:
                return pre, form[len(form) - len(plain[cut:]):] if len(form) == len(plain) else plain[cut:]
        return [], ""

    def scan(self) -> None:
        now, others = self.unit((), "", "verb"), []    # others: further units that the same meaning is given to, ‹{vi, sam}›
        clause, sentence, head, idiom = True, True, True, False
        labels: list[str] = []                         # those since the last stop
        before = ""                                    # the little words that led here: ‹only with›
        previous = Token("stop", ".", 0, 0)
        skip = 0
        opener = False                                 # whether nothing has come since the preverbs of a section

        def put(kind: str, text: str) -> None:
            for u in (now, *others):
                u.marks.append((kind, text))

        def turn(unit: Unit, *more: Unit) -> None:
            nonlocal now, others, clause, head, idiom, before, sentence
            now, others = unit, list(more)
            clause, head, idiom, before, sentence = True, True, False, "", False

        def told() -> None:
            nonlocal clause, head, before, sentence, opener
            for u in (now, *others):
                u.told = True
            clause, head, before, sentence, opener = False, False, "", False, False

        for n, token in enumerate(self.tokens):
            if skip:
                skip -= 1
                continue
            self.at = token
            following = self.tokens[n + 1] if n + 1 < len(self.tokens) else Token("stop", ".", 0, 0)
            last, previous = previous, token
            text = token.text
            if token.kind == "words":
                if idiom:
                    continue
                if now is self.units[0] or not any(u.told for u in self.units) and re.match(r"\s*= *√", text):               # ‹v. ṚC›, ‹= DHYAI›, ‹weak form of √ śās›
                    lead = re.match(r"\s*(?:(?:weak|collateral) form of (?=√)|= *(?=√|⟨|[A-ZĀĪŪṚŚṢ]{2}))", text)
                    m = SEE.match(text, lead.end() if lead else 0) if lead or last.kind == "label" and last.text == "v." or before.strip().endswith("=") and ROOTS.match(text.strip()) else None
                    if m:
                        self.see += [NUMBERED.sub(r"\1. ", x) for x in m.groups() if x]
                        text, before = text[m.end():], ""
                        if not text.strip():
                            continue
                text = NUMBERED.sub("", text)
                if self.see and not now.told and last.text == "," and (m := re.fullmatch(r"\s*√ ?([^\s,.;()]+)\s*", text)):          # ‹= √ hū, √ hvā›
                    self.see.append(m[1])
                    continue
                if not now.told:
                    self.also += [m[1] for m in ROOTS.finditer(text) if m[1].strip("-‿") and not re.fullmatch("[XVI]+", m[1])]
                    text = ROOTS.sub("", text)
                small = LINK.fullmatch(text) is not None or text.strip() == "="
                if re.fullmatch(r"\s*=? ?finite (?:verb|vb\.)\s*", text):          # ‹dhṛtavat, act. pt. = finite verb, placed upon›
                    now.remarks.append("used as a finite verb")
                    continue
                if small and (not now.told or clause or last.kind == "stop"):
                    before += text
                    continue
                if not now.told and re.fullmatch(r"\s*(?:and |& |or )?simple\s*(?:&|and|or)?\s*", text) and following.kind == "label" and re.sub("[¹²³]$", "", following.text) in STEM:
                    before = "and"                     # ‹simple & cs. id.›
                    continue
                kept = before if now.told else ""
                put("italic" if token.tag else "text", kept + text)
                told()
                continue
            if token.kind == "stop":
                if idiom and text == ":" and not (following.kind == "label" and re.sub("[¹²³]$", "", following.text) in {*STEM, *NONFINITE, "ps.", "pr.", "pf.", "cs."}
                                                  or following.kind == "form" and self.belongs(following.text.strip(" ,;:."))):
                    continue
                if idiom and text == ",":
                    continue
                if before.strip() in MEANINGS and not idiom and (now.told or before.strip() == "form"):                  # ‹create, form, fashion›
                    put("text", before)
                    told()
                    before = ""
                if text == ",":
                    if now.told and re.fullmatch(rf"\s*(?:{LOOSE})\s*", before):          # ‹grieve, in, for›
                        put("text", before)
                        before = ""
                    if now.told:
                        put("text", ", ")
                    continue
                if now.told and not idiom:
                    put("text", f"{text} " if text in ".:!?" else "; ")
                clause, sentence, idiom, before, labels = True, text in ".!?", False, "", []
                head = not now.told and not sentence
                continue
            if token.kind == "round":
                if idiom:
                    continue
                names = [re.sub("[¹²³]$", "", t) for k, t in token.inside if k in ("lex", "ab", "cl", "per")]
                said = "".join(t for k, t in token.inside if k in ("text", "italic")).strip("()[] ")
                if now is self.units[0] and not now.told and (m := re.fullmatch(rf"= ?{TARGET}", said)) and not names:
                    self.see.append(NUMBERED.sub(r"\1. ", m[1]))
                    now.remarks.append(NUMBERED.sub(r"\1. ", said))
                    continue
                if now is self.units[0] and not now.told and last.text == "." and ROOTS.fullmatch(said) and not names:       # ‹ŚIS (ŚIṢ), = √ śās›
                    self.also.append(said)
                    continue
                if not now.told or head and last.kind == "form":
                    if any(k == "bold" for k, _ in token.inside) or "√" in said or re.match(r"(?:only|used|generally|sometimes) .*(?:with|in) |[a-zṛ]+ after |later form|derivative|secondary|as if|redupl|the |strong|form of", said):
                        now.remarks.append("".join(t if k not in ("ab", "lex") else f"{TENSE.get(t, PERIOD.get(t, t))}" for k, t in token.inside).strip("()[] "))
                        now.remarks[-1] = NUMBERED.sub(r"\1. ", now.remarks[-1])
                        continue
                    if set(names) <= {*PERIOD, "ord.", "P.", "Ā.", "sts.", "gnly.", "act.", "int.", "tr.", "incorr.", "prob."} and LINK.fullmatch(said.replace(";", "").replace("form", "")):
                        periods = ", ".join(PERIOD[x] for x, k in ((re.sub("[¹²³]$", "", t), k) for k, t in token.inside if k in ("ab", "lex")) if x in PERIOD and k == "ab")
                        where = now.others if now.others and last.kind == "form" and labels else now.grammar
                        if last.kind in ("form", "label") and where and periods:
                            where[-1] += f" ({periods})"
                        elif opener:
                            for mark in token.inside:
                                put(*mark)
                        continue
                if before and now.told:                # ‹form (out of)›
                    put("text", before)
                    before = ""
                for k, t in token.inside:
                    put(k, NUMBERED.sub("", t))
                continue
            if token.kind == "label":
                name = re.sub("[¹²³]$", "", text)
                if name == "v." and now is self.units[0] and following.kind == "words" and (m := SEE.match(following.text)) and (ROOTS.fullmatch(NUMBERED.sub("", m[1])) or "√" in m[0] or not now.told):
                    continue
                if name == "w." and following.kind == "label" and following.text in MEANT:
                    continue
                if name in ("gnly.", "sts.") and (not now.told or last.kind == "stop") and following.kind in ("label", "form"):
                    before += {"gnly.": "generally ", "sts.": "sometimes "}[name]
                    continue
                if now.kind == "pp active" and not now.told and name in ("pp.", "act.", "pt."):
                    continue                           # ‹{-vat,} pp. act. having warded off›
                if name == "pt." and last.kind == "label" and last.text == "pr.":
                    ahead = self.tokens[n + 1:n + 3] + [Token("stop", ".", 0, 0)] * 2
                    voice = ahead[0].kind == "label" and ahead[0].text in VOICE and not ahead[0].text == ahead[1].text
                    if (ahead[1] if voice else ahead[0]).kind == "words" or voice and ahead[1].kind == "label" and ahead[1].text in VOICE:
                        turn(self.unit(now.pre, now.stem, "participle", new=True))          # ‹pr. pt. shining forth›
                        labels, skip = [], 1 + (ahead[1].kind == "label") if voice else 0
                        continue
                if name in MEANT and now.kind in ("pp", "pp active") and not now.stem == "denom":
                    ahead = [(t.kind, t.text.strip()) for t in self.tokens[n + 1:n + 6]] + [("", "")] * 5
                    other = next((i for i, (k, t) in enumerate(ahead[:3]) if k == "label" and t in MEANT), None)
                    if other is not None:              # ‹pp. w. act. & ps. mg.›
                        now.remarks.append("with active and passive meaning")
                        skip = other + 1 + (ahead[other + 1] in (("label", "mg."), ("words", "meaning"))) + (2 if ahead[other + 1][1] == "," else 0)
                        before = ""
                        if ahead[skip][0] == "form":   # the full stop after ‹mg.› ends the sentence
                            sentence, clause, labels = True, True, []
                        continue
                    if ahead[0] == ("label", "mg.") or ahead[0][1] == "meaning" or name == "act." and ahead[0][0] == "words":
                        put("text", f" ({MEANT[name]}) ")
                        skip, before = int(ahead[0][1] in ("mg.", "meaning")), ""
                        continue
                if name in STEM and following.kind == "label" and following.text == "mg.":                # ‹GRAH … with cs. mg. cause to take›
                    now.remarks.append(f"also with {TENSE[name]} meaning")
                    skip, before = 1, ""
                    continue
                started = clause or head or not now.told or last.kind == "stop" or bool(before)
                if name in STEM and started and following.kind == "words" and following.text.strip() == "of" and self.tokens[n + 2].kind == "label" and self.tokens[n + 2].text in STEM:
                    turn(self.unit(now.pre, f"{STEM[name]} of {STEM[self.tokens[n + 2].text]}", "verb"))          # ‹des. of cs. wish to prepare›
                    labels, skip = [name], 2
                    continue
                if name in STEM and started and following.kind == "label" and following.text in STEM and self.tokens[n + 2].kind == "form":          # ‹des. cs. rirasayiṣa›
                    turn(self.unit(now.pre, f"{STEM[name]} of {STEM[following.text]}", "verb"))
                    labels, skip = [name], 1
                    continue
                if name in STEM and started and not re.search(r"(?:of|as|the|=) *$", before or self.said(now)):
                    share = [now] if re.search(r"(?:&|and|or) *$", before) and not now.told else []
                    turn(self.unit(now.pre, STEM[name], "verb"), *share)
                    labels = [name]
                    continue
                if name in NONFINITE and started and not re.search(r"(?:of|as|the|=|is used as) *$", before or self.said(now)):
                    form = re.sub(r"[,;:. ]+$", "", following.text).strip() if following.kind == "form" else ""
                    if name == "pp." and following.text == "act." and (self.tokens[n + 2:n + 3] or [following])[0].kind == "form":          # ‹pp. act. uttabdhavān›
                        turn(self.unit(now.pre, now.stem, "pp active", new=True))
                        labels, skip = [name], 1
                        continue
                    beside = now.kind == "participle" and last.kind == "form" and re.search("(?<!va)t,\\s*$|[^t],\\s*$", last.text)          # ‹pr. pt. {raṇat,} pp. {raṇita,} sounding›
                    share = [now] if (beside or re.search(r"(?:&|and|or) *$", before)) and not now.told and (now.forms or now.others) and now.kind != "verb" else []
                    turn(self.unit(now.pre, now.stem, NONFINITE[name], form), *share)
                    labels = [name]
                    continue
                if token.tag == "cl":
                    if now.kind != "verb" or now.stem:
                        turn(self.unit(now.pre, "", "verb"))
                    now.grammar.append(f"class {ROMAN.get(name.strip('.'), name)}")
                    labels.append(name)
                    head = True
                    continue
                if idiom:
                    if name in ENDS and following.kind == "form" and preverbs(re.sub(r"[,;:. ]+$", "", following.text)):
                        idiom, clause, sentence, labels, before = False, True, True, [], ""
                    continue
                if name == "ps." and (clause or head or last.kind == "stop"):
                    if now.kind != "verb":
                        turn(self.unit(now.pre, now.stem, "verb"))
                    put("text", " (passive) " if clause or not now.told else "; (passive) ")
                    labels.append(name)
                    head = True
                    continue
                if name == "pr." and now.told and last.text == "," and [t.text.strip() for t in self.tokens[n + 1:n + 2]] == ["pt."] and [t.kind for t in self.tokens[n + 2:n + 3]] == ["form"]:
                    clause, labels = True, [name]      # ‹hear, pr. pt. {śroṣamāṇa,} complaisant›
                    continue
                if name in VOICE and token.tag == "lex" and now.told:
                    comma = last.kind == "stop" and last.text == ","
                    for u in (now, *others) if comma else ():
                        if u.marks and u.marks[-1] == ("text", ", "):
                            u.marks.pop()
                    put("text", f"{'; ' if comma else ' '}({VOICE[name]}) ")
                    labels.append(name)
                    head = clause
                    continue
                if name in VOICE and token.tag == "lex":
                    now.grammar.append(VOICE[name])
                    labels.append(name)
                    head = True
                    continue
                if name in GRAMMAR and (clause or head):
                    labels.append(name)
                    head = True
                    continue
                if name in PERIOD and not now.told and last.kind == "form" and now.grammar and not opener:
                    now.grammar[-1] += f" ({PERIOD[name]})"
                    continue
                if before and now.told:
                    put("text", before)
                    before = ""
                put(token.tag, text)
                if name == "id.":
                    told()
                elif name in ("q. v.", "s. v.", "v.") or now.told:
                    clause = False
                if name in ENDS and following.kind == "form":
                    sentence = clause = True
                    labels, before = [], ""
                continue
            # a form in thick type
            form = re.sub(r"[,;:. ]+$", "", text).strip()
            shape = ""                                 # ‹{pra (-ṇī)}›, ‹{ud, uc-chalati}›: the form that the combination takes
            if (m := re.fullmatch(r"([^ ,()]+),? \(([^()]+)\)", form) or re.fullmatch(r"([^ ,()]+), ([^ ,()]{5,})", form)) and preverbs(m[1]) and not preverbs(m[2]):
                form, shape = m[1], m[2]
            form = re.sub(r",? ?\([^()]*\)$", "", form)
            pres = [preverbs(f) for f in re.split(r", ?| or ", form)]
            alone = all(pres) and not re.search(r"^-(?!saṃpra)|(?<=[a-z]) (?=[a-z])", form)
            if form == "ā" and following.kind == "label" and following.text == "f.":
                alone = False                          # ‹pp. begotten: {ā,} f. confined›
            if alone and last.kind == "label" and now is self.units[0] and not now.told and skeleton(form) == skeleton(self.root):
                alone = False                          # ‹AV, Ⅰ. P. {áva,}›: the stem, and not the preverb
            ends = text.rstrip()[-1:] in ".!"
            if alone and head and not now.told and not sentence and (now.stem or now.kind != "verb") and (now.forms or re.search("with *$", before)):
                old = now                              # ‹cs. {-śrāṇaya,} {vi,} give away›, ‹pp. {ghoṭita} with {ava,} cushioned›
                new = [self.unit(tuple(p), old.stem, old.kind) for p in pres]
                turn(new[0], *new[1:])
                for u in new:
                    u.forms = list(old.forms)
                now.shapes += [shape] if shape else []
                continue
            if alone and not (labels and labels[-1] in ("pp.", "cs.", "gd.", "des.", "intv.") and not sentence) and (
                    sentence or opener or not now.told and re.search(r"(?:with|in|and|or|with the|with only) *$", before) or re.search("only *with *$", before) or clause and not labels and now.told):
                new = [self.unit(tuple(p), "", "verb") for p in pres]
                if shape:
                    new[0].shapes.append(shape)
                share = [now, *others] if opener and not now.told else []
                if not now.pre and not now.told and not now.stem and now.kind == "verb" and re.search("(?:with|in) *$", before):       # ‹Ⅰ. P. {jráya,} with {upa,} go to›
                    new[0].grammar, new[0].others = list(now.grammar), list(now.others)
                turn(new[0], *share, *new[1:])
                opener, labels = True, []
                continue
            base = next((u for u in reversed(self.units) if u.pre == now.pre and u.kind in ("pp", "participle")), None)
            if (m := ADDED.fullmatch(form)) and base and now.pre == base.pre and now.kind != "verb" and not (following.text == "n." and m[1] == "m") and (form[0] == "-" or following.text == "f."):
                turn(self.unit(now.pre, base.stem, {"m": "adverb", "vat": "pp active", "tara": "comparative", "ā": "feminine"}.get(m[1], "abstract"), new=True))
                now.forms, now.of = [form], base
                labels = []
                continue
            if (self.article.number, form) in OWN:
                turn(self.unit(OWN[self.article.number, form] or now.pre, now.stem, "verb" if form.endswith("kṛ") else "participle" if form.endswith("at") else "pp", new=True))
                now.forms.append(form)
                labels = []
                continue
            pre, rest = self.combined(form) if sentence and now.told and "," not in form and " " not in form else ([], "")
            if token.tag == "joined" and (sentence or not now.pre):          # ‹cs. {api}-{pāthaya,}›, ‹only {ni}-{vāsate,}›, ‹{apa}-{skira,} scrape›
                old = now
                first = token.inside[0][1]             # the preverbs before the hyphen
                if sentence and old.told:
                    turn(self.unit(tuple(preverbs(first)), "", "verb"))
                    now.grammar.append(form)
                else:
                    turn(self.unit(tuple(preverbs(first)), old.stem, old.kind))
                    now.forms.append(form)
                    now.grammar = list(old.grammar) if not old.told else []
                now.shapes.append(form[len(first):].strip("-‿"))
                opener, labels = True, []
                continue
            if pre and not token.tag:                  # ‹{pari-ṣvaja,} id.›
                turn(self.unit(tuple(pre), "", "verb"))
                now.shapes.append(rest)
                opener, labels = True, []
                continue
            if head and (clause or not now.told):
                if "pt." in labels and labels[-1] == "f." and now.kind == "participle":
                    now.remarks.append(f"feminine {form}")
                    continue                           # ‹pf. pt. {mamṛvás,} f. {mamrúṣī,} moribund›
                if "pt." in labels and not (now.kind == "participle" and now.forms and not now.told and last.kind != "label"):
                    turn(self.unit(now.pre, now.stem, "participle", form))
                if now.kind != "verb" or now.stem and not set(labels) & {*TENSE} - {*VOICE, *STEM}:
                    if not now.told and not (now.forms and re.search("with *$", before)):           # not ‹pp. {āropita,} w. {malatvena}›
                        further = form if now.forms else ", ".join(re.split(" or |, ", form)[1:])
                        if further:                    # ‹cs. {rohaya} (V., C.), {ropaya} (C.)›
                            now.grammar.append(f"{ALSO}{further}")
                        now.forms.append(form)
                elif set(labels) & {*TENSE} - {*VOICE}:
                    now.others.append(f"{' '.join(dict.fromkeys(TENSE[x] for x in labels if x in TENSE and x not in STEM))} {form}")
                    if text.rstrip().endswith((",", ";")):
                        labels = []
                else:
                    now.grammar.append(form)
                before = ""
                if ends:
                    sentence = clause = True
                    labels = []
                continue
            if last.kind in ("stop", "round") and " " not in form and "," not in form and following.text.strip()[:1] not in ("—", "-") and self.belongs(form, now.pre):
                kind = "pp" if re.search("(?:[tṭnṇḍ]a|[dḍ]ha|ḻh?a)$", bare(form)) and form != "-ṣvaṇa" else "participle" if re.search("(?:at|āna)$", bare(form)) else "verb"
                stem = "caus" if form.endswith("aya") and kind == "verb" else now.stem
                old = now
                turn(self.unit(now.pre, stem, kind, form, new=True))
                now.forms.append(form)
                if old.kind != kind and kind == "pp" and not old.told:
                    now.told = False
                labels = []
                continue
            if any(g == form or g.startswith(f"{form} (") for u in self.units if u.pre == now.pre for g in u.grammar):
                continue                               # the present stem once more, ‹tr. {duno,} burn›
            self.idioms.append(form)
            for u in (now, *others):                   # ‹practise; w. {dūratas,} keep aloof›
                while u.marks and (u.marks[-1] == ("ab", "w.") or u.marks[-1][0] == "text" and u.marks[-2:-1] == [("ab", "w.")] and not u.marks[-1][1].strip()):
                    u.marks.pop()
            idiom = True

    @staticmethod
    def said(unit: Unit) -> str:
        return "".join(t for _, t in unit.marks[-2:]).rstrip(" ")


class Denominative(VerbArticle):
    """A verb that the book prints in small letters, as it is made from a noun: ``varṇa-ya, den. P. colour … pp. varṇita … {anu,} describe``.
    It has an article of its own or stands in that of the noun, and reads like the verbs in capitals."""

    def __init__(self, article: Article, form: str, place: int, end: int, page: int):
        marks = list(article.marks[:end])
        if marks[place][0] == "bold":
            marks[place] = ("text", "¦ ")
            self.start = place
        else:
            self.start = heading(article)[1]
        self.stem = nfc(form)
        super().__init__(Article(article.number, page, article.key, article.homonym, marks))

    def head(self, article: Article) -> tuple[str, int]:
        return re.sub(r"(?:[-‿]?a)?-?y[aá]$", "", self.stem) or self.stem, self.start

    def cut(self, start: int) -> list[Token]:
        tokens = super().cut(start)
        label = next((i for i, t in enumerate(tokens[:6]) if t.kind == "label" and t.text in STEM), None)
        if label is not None and not any(t.kind in ("words", "form") and "-" not in t.text for t in tokens[:label]):
            del tokens[label]                          # ‹den. P.›, ‹des. P. (of √ naś) ínakṣa›
        return tokens
