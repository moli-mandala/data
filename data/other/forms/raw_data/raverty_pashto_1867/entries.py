"""From the parsed paragraphs to rows, usage texts and one audit line for every paragraph.

A paragraph gives one row for the headword, one for every other spelling or synonym printed beside
it, one for every derived word that has a meaning, and one for every plural, feminine or verb form
that ``inflection.regular`` does not predict.  Phrases go to the usage text of the headword,
Raverty's remarks and references to its notes, his origin remarks to its etymology.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import inflection as I
import model as M
import parse as P
import transcribe as T

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- spellings


@dataclass
class Spelling:
    """One way to write and say a word."""

    native: str
    roman: str
    lects: list[str] = field(default_factory=list)          # W, E
    also: list[str] = field(default_factory=list)           # other Pashto spellings of it

    @property
    def said(self) -> str:
        return T.house(self.native, self.roman.removeprefix("*"))


def _groups(alts: list[P.Alt]) -> list[tuple[list[str], list[P.Alt]]]:
    """Pashto spellings that are printed together, each group with its romanisations."""
    out: list[tuple[list[str], list[P.Alt]]] = []
    group = None
    for alt in alts:
        if not alt.native:
            out.append(([], [alt]))
            group = None
        elif not alt.roman:
            if group is None or group[1]:
                group = ([], [])
                out.append(group)
            group[0].append(alt.native)
        elif group is not None and not group[1]:            # the last spelling and its reading
            group[0].append(alt.native)
            group[1].append(alt)
        elif group is not None and group[1][-1].native == alt.native:
            group[1].append(alt)
        else:
            group = ([alt.native], [alt])
            out.append(group)
    return out


def spellings(alts: list[P.Alt], lects: list[str] = ()) -> list[Spelling]:
    """The spellings of a word; those with one reading are one, with the others in ``also``."""
    out: list[Spelling] = []
    for natives, readers in _groups(alts):
        natives = [M.native(n) for n in natives]
        if not readers:
            out += [Spelling(n, "") for n in natives]
            continue
        tail = " ".join(a.roman for a in readers if a.tail)
        readers = [a for a in readers if not a.tail]
        if not natives:
            out += [Spelling("", a.roman, [a.lect] if a.lect else []) for a in readers]
            continue
        pairs = T.pair(natives, [a.roman for a in readers], tail)
        found = [Spelling(n, r, [a.lect] if a.lect else []) for (n, r, _), a in zip(pairs, readers)]
        left = [n for n in natives if not any(n == s.native or n in s.native.split() for s in found)
                and not any(n in s.native for s in found)]
        if left:
            near = min(found, key=lambda s: min(T.fit(n, s.roman) for n in left))
            near.also += left
        out += found
    if lects:
        for spelling in out:
            if not spelling.lects:
                spelling.lects = list(lects)
    merged: list[Spelling] = []
    for spelling in out:
        same = next((s for s in merged if spelling.roman and s.said == spelling.said), None)
        if same is None:
            merged.append(spelling)
            continue
        if spelling.native != same.native and spelling.native not in same.also:
            same.also.append(spelling.native)
        same.also += [n for n in spelling.also if n not in same.also]
        same.lects = list(dict.fromkeys(same.lects + spelling.lects)) if same.lects and spelling.lects else []
    for spelling in merged:
        if len(spelling.lects) > 1:                          # both: no dialect
            spelling.lects = []
    return merged


# "murād-mand, or man", "paḵẖulā-tob, or wālaey": the ending alone stands for the word with it
_ENDINGS = ("توب", "تیا", "واليَ", "والي", "ولي", "ګلوي", "مند", "من", "سازي", "ګري")
_BEFORE_NOUNS = ("دَ", "د", "په", "پر", "له", "تر")


def _consonants(said: str) -> str:
    return re.sub(r"ah\b|[aāiīuūeoəʿy -]", "", said)


def _begins_like(a: Spelling, b: Spelling) -> bool:
    """One of the two begins like the first word of the other (*dāsī*, *dā hase*)."""
    x, y = _consonants(a.said.split()[0]), _consonants(b.said.split()[0])
    return x.startswith(y) or y.startswith(x) or len(x) > 1 and x[:2] == y[:2]


def _end_filled(earlier: list[Spelling], short: Spelling) -> tuple[str, str] | None:
    """*pako s̱ẖwal, or kedal* is *pako kedal*: the alternant without the words that it leaves out."""
    given, said = short.native.split(), short.roman.split()
    for full in reversed(earlier):
        natives, romans = full.native.split(), full.roman.split()
        if short.native in _ENDINGS and (end := next((e for e in _ENDINGS if natives[-1].endswith(e)), "")):
            parts = re.split(r"(?<=[ -])", full.roman)
            if len(parts) > 1:
                return full.native[:-len(end)] + short.native, "".join(parts[:-1]) + short.roman
        lack = len(natives) - len(given)
        if lack < 1 or len(natives) != len(romans) or len(given) != len(said):
            continue
        if given[0] in natives[:-1] or any(_begins_like(x, short) for x in earlier):
            return None
        if len(given) == 1 or said[-1].endswith(("al", "ul")):
            return " ".join(natives[:lack] + given), " ".join(romans[:lack] + said)
    return None


def _start_filled(short: Spelling, later: list[Spelling], verb: bool) -> tuple[str, str] | None:
    """*stux, or stūḵẖ lagedal* is *stux lagedal*."""
    given, said = short.native.split(), short.roman.split()
    if len(given) != len(said) or short.native in _ENDINGS:
        return None
    for full in later:
        natives, romans = full.native.split(), full.roman.split()
        if len(natives) != len(romans) or len(natives) <= len(given) or natives[-1] in _ENDINGS:
            continue
        if _consonants(short.said) == _consonants(full.said):
            return None
        begins = short.said[:1] == full.said[:1] or given[0] in _BEFORE_NOUNS and natives[0] in _BEFORE_NOUNS
        if verb and begins and not said[-1].endswith(("al", "ul")):
            lack = 1 if len(given) > 1 else len(natives) - 1
        elif not verb and begins and (len(given), len(natives)) == (1, 2) and given[0] != natives[0]:
            lack = 1
        else:
            continue
        return " ".join(given + natives[-lack:]), " ".join(said + romans[-lack:])
    return None


def complete(found: list[Spelling], verb: bool = False) -> list[Spelling]:
    """Writes the alternants of a phrase in full where only the differing word is printed."""
    for i, short in enumerate(found):
        if not (short.native and short.roman):
            continue
        whole = _end_filled([s for s in found[:i] if s.native and s.roman], short) \
            or _start_filled(short, [s for s in found[i + 1:] if s.native and s.roman], verb)
        if whole:
            short.native, short.roman = whole
    return found


# ---------------------------------------------------------------- the text after a meaning


@dataclass
class Run:
    """The text between two printed forms, or between the meaning and the first of them."""

    after: str                                               # gloss, form, head
    form: int                                                # index in Unit.forms, or -1
    pieces: list[tuple[int, int, str]] = field(default_factory=list)


def runs(unit: P.Unit) -> list[Run]:
    out: list[Run] = []
    run, after, form = None, "head", -1
    for start, end, kind in sorted(unit.spans):
        if kind in ("text", "see", "written", "etym"):
            if run is None:
                run = Run(after, form)
                out.append(run)
            run.pieces.append((start, end, kind))
        else:
            run, after = None, kind
            form = next((i for i, f in enumerate(unit.forms) if f.start == start), -1) if kind == "form" else -1
    return out


# ---------------------------------------------------------------- origin remarks

CODES = {"A": "Arabic", "P": "Persian", "S": "Sanskrit", "T": "Turkish", "G": "Greek", "H": "Hebrew",
         "HI": "Urdu", "CH": "Chaldee", "SYR": "Syriac", "PLV": "Pehlavi", "PANJ": "Panjabi", "FR": "French"}
# DSAL typed only the last of several small capitals before a headword (seen on the page images)
MARGIN = {"I": "HI", "R": "SYR", "V": "PLV"}
URDU = "marked HI, found in Urdu as well as in Pashto"
_WRITTEN_OUT = [(re.compile(pattern), value) for pattern, value in (
    (r"\bact\.? ?part\.?|\bpart\. act\.", "active participle"),
    (r"\bpast\.? ?part\.?|\bp\. part\.", "past participle"),
    (r"\bpres\. ?part\.?", "present participle"), (r"\bpart\. (?=of|from)", "participle "),
    (r"\bverb\. ?ns?\.", "verbal noun"), (r"\binf\.?(?= )", "infinitive"),
    (r"\bdimin\.|\bdim\.", "diminutive"),
    (r"[Cc]orrup\.\?(?: of)?", "perhaps a corruption of"), (r"[Cc]orrupt?\. also of", "corruption of"),
    (r"[Cc]orrupt?\.", "corruption"),
    (r"\badj\. sup\.|\bsup(?:e?rl?)?\.", "superlative"), (r"\bcompar\.", "comparative"),
    (r"\bcomp\.(?= of)", "comparative"), (r"\bcom\.(?= of)", "compound"), (r"\bcomp\.|\bcompos\.?", "composition"),
    (r"\bcont(?:ract)?\. (?=of)", "contraction "),
    (r"\bimp\.", "imperative"), (r"\bcaus\.|\bcausal\b", "causative"), (r"\btrans\.?(?=[ )]|$)", "transitive"),
    (r"\bintrans\.?(?=[ )]|$)", "intransitive"), (r"\bs\. Pl\. (\{A\})", r"\1 plural"),
    (r"\b[Pp]l\.", "plural"), (r"\b[Ff]em\.", "feminine"), (r"\bMasc\.", "masculine"),
    (r"\bprob\.", "probably"), (r"\bvulg?\.", "vulgar"), (r"\badj\. v\.", "verbal adjective"),
    (r"\badj\. of", "adjective of"), (r"\bprep\.", "preposition"), (r"\bv\.(?= «)", "verb"),
    (r"\bverb\.", "verb"), (r"^\? ?", "perhaps "),
)]
_CODE = re.compile(r"\{((?:A|P|SYR|S|HI|H I|T|G|H|CH)(?:\.?,? (?:A|P|S|HI|T|G|H|CH))*)\.?\}\.?|\b(s)(?= [«⟦])")


# "«4» To seal", "«7», A collar, a yoke", "{S} odour, smell": what the word means that is named as the source
_SOURCE_MEANS = re.compile(
    r"(?P<word>«\d+»|⟦[^⟧]*⟧),? (?P<text>(?!(?:and|or|as|also|both|then|in|used|generally|probably|which|verb|etc|See|see"
    r"|Hebrew|Arabic|Persian|Sanskrit|Urdu)\b)[ʻ(]?[A-Za-z][^«»⟦⟧;]*?)(?P<end>$|;|,? (?:and|or) (?=«|⟦|the particle )"
    r"|,? (?:and )?(?=(?:Hebrew|Arabic|Persian|Sanskrit|Urdu)\b))")
_LANGUAGE_MEANS = re.compile(r"(?P<word>^(?:Persian|Sanskrit|Urdu)),? (?P<text>(?!in |and |plural |dual |verb |infinitive )[A-Za-z][^«»⟦⟧;]*)$")


def _with_meaning(m: re.Match) -> str:
    text = m["text"].strip(" ,ʻʼ")
    if not re.match(r"I\b|Af|God\b", text):
        text = text[0].lower() + text[1:]
    text = re.sub(r"\betc$", "etc.", text)
    return f"{m['word']} “{text}”{m.groupdict().get('end') or ''}"


def _coded(m: re.Match) -> list[str]:
    return re.findall(r"[A-Z]+", (m[1] or "S").replace("H I", "HI"))


def origin_text(remark: str, words, lexicon: M.Lexicon) -> str:
    """``(corrup. of {A} «افلاس»)`` → ``corruption of Arabic افلاس``."""
    text = remark.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    text = re.sub(r"(\{[IVX]+)\.?\}\.?", r"\1}", text)
    for pattern, value in _WRITTEN_OUT:
        text = pattern.sub(value, text)
    text = re.sub(r",? ?\bwhich see$", "", text.strip(" .,"))
    if re.fullmatch(r"\{HI\.?\}", text):
        return URDU
    # a word named as Arabic or Persian is not read as the Pashto word that is spelled like it
    named = _CODE.search(text) or any(re.search("[گٿڐڙ]", words[int(n)][0]) for n in M.WORD.findall(text))
    text = _CODE.sub(lambda m: " and ".join(CODES[c] for c in _coded(m)), text)
    text = _LANGUAGE_MEANS.sub(_with_meaning, _SOURCE_MEANS.sub(_with_meaning, text))
    out = M.quoted(text, words, None if named else lexicon, script=True, modern=not named)
    out = re.sub(r"\s+(?=[,;.?)])", "", re.sub(r"\s+", " ", out)).strip(" .,;")
    out = re.sub(r"\betc$", "etc.", out)
    return out[:1].lower() + out[1:] if re.match(r"(?:From|The|Corruption)\b", out) else out


def origin_codes(remark: str) -> list[str]:
    """The languages that a remark names as the source, without the ones that it doubts."""
    if "?" in re.sub(r"⟦[^⟧]*⟧", "", remark) or "probably" in remark:
        return []
    out = [code for m in _CODE.finditer(remark) for code in _coded(m)]
    out += [code for name, code in (("Panjābī", "PANJ"), ("French", "FR")) if name in remark]
    if "A" in out:                                            # Hebrew is named beside Arabic to compare
        out = [code for code in out if code not in ("H", "CH", "SYR")]
    return out


def loans(languages: list[str]) -> list[str]:
    return ["loanword", *(f"loan:{name}" for name in languages)] if languages else []


def loan_tags(codes: list[str]) -> list[str]:
    return loans([CODES[code] for code in dict.fromkeys(codes) if code != "HI"])


# "(from «X»)", "(dimin. of «X»)": the Pashto word from which this one is made
_MADE_FROM = re.compile(
    r"\((?:[Ff]rom(?: the prep\.)?|[Tt]he dim(?:in\.|inutive) of|dimin?\. of|verb\. ?n\. of|act\.? ?part\.? of"
    r"|past\.? ?part\.? (?:of|from)|pres\. ?part\. of|caus\. of|trans\. of|intrans\. of|contract\. of"
    r"|adj\. of|compar\. of|supe?rl?\. of|(?:Masc\. |the )?[Pp]l\. of|[Ff]em\. of|corrup\. (?:also )?of) «(\d+)»")
# remarks that only say what kind of word it is
_GRAMMAR = [(re.compile(pattern), tags.split()) for pattern, tags in (
    (r"\(?(?:[sS]\. ?)?[Pp]l\.\)?$", "pl"), (r"\(Fem\.?\)$", "f"), (r"\(Masc\.?\)$", "m"),
    (r"\(?(?:Masc\. and Fem|M\. and F)\.\)?$", "mf"), (r"\(?Sing\.\)?$", ""),
    (r"\(Sing\. and Pl\.\)$", ""), (r"\(past part\.\)$", "participle pp"),
    (r"\(act\. part\.\)$", "participle"), (r"\(pres\. part\.\)$", "participle pres"),
    (r"\(caus(?:\.|al)\)$", "caus"), (r"\(imp\.\)$", "impv"),
    (r"\(?(?:chiefly )?used (?:substantively|as (?:a )?subs[a-z.]*)\)?$", "noun"),
    (r"\(as s\.m\.(?: 1st)?\)$", "noun m"),
)]
_IN_COMPOUNDS = re.compile(r"\(?((?:chiefly )?(?:used )?in compos|always prefixed)", re.I)


@dataclass
class Origin:
    """What the remarks beside a word say about its form and its origin."""

    tags: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    etymology: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    parent: tuple[str, str] | None = None                    # Pashto spelling and romanisation


def read_origin(remarks: list[str], words, lexicon: M.Lexicon) -> Origin:
    out = Origin()
    joined: list[str] = []
    for remark in remarks:                                    # "Pl." + "of «jins»,"
        if joined and re.match(r"of «", remark) and re.match(r"\(?Pl\.", joined[-1]):
            joined[-1] = f"(Pl. {remark.strip(' ,')})"
        else:
            joined.append(remark)
    for remark in joined:
        remark = remark.strip()
        plain = next((tags for pattern, tags in _GRAMMAR if pattern.match(remark)), None)
        if plain is not None:
            out.tags += plain
            continue
        if _IN_COMPOUNDS.match(remark) and "«" not in remark:
            out.notes.append("used in compounds" if "chiefly" not in remark else "chiefly used in compounds")
            continue
        out.codes += origin_codes(remark)
        out.etymology.append(origin_text(remark, words, lexicon))
        if re.search(r"\bact\.? ?part|\bpart\. act", remark) and not re.match(r"\((?:from|corrup)", remark):
            out.tags.append("participle")
        elif re.match(r"\(past\.? ?part", remark):
            out.tags += ["participle", "pp"]
        if re.match(r"\((?:the |The )?dim", remark):
            out.tags.append("diminutive")
        if re.match(r"\([Ff]em\.? of", remark):
            out.tags.append("f")
        if not origin_codes(remark) and (m := _MADE_FROM.match(remark)):
            out.parent = tuple(words[int(m[1])])
    return out


# ---------------------------------------------------------------- one unit of a paragraph

# "«رت تور / rat-tor», Quite black": a phrase with its meaning
_PHRASE = re.compile(
    r"(?:(?<=^)|(?<=[.;:!?)] )|(?<=[.;:!?)])|(?<= ))(?P<group>" + P.GROUP + r"),? ?(?:(?P<label>" + P.LABEL
    + r") ?(?P<cls>" + P.CLASS + r")? ?)?(?=(?:\(?[A-Z“\"ʻ‘]|\((?:lit|a |used|the)|a |an |to |the ))")
# after these a new phrase can begin
_GENDER = re.compile(r"\W*(?:Masc|Fem)\.?\W*(?:or|and)\W*", re.I)
_OR_ALSO = re.compile(r"[;,.] ?(?:or|also|or also|and also) (?:" + P.LECT + r",? ?)?(?P<group>" + P.GROUP + r")[ .,;]*$")
_CLOSED = re.compile(r"^$|in the proverb,?$|[.;:!?)ʼ”\"]$|(?:^|[\s,.;])(?:[Aa]s|[Tt]hus|[Aa]lso|or|and|[Ss]uch as)[,.;:]*$|^[,.]$")
_TIE = r"(?:[\s.,;:()?!*\"'ʼ]|" + P.LECT + r"|" + P.MARK + r"|\b(?:vulg\.|[Aa]lso|or|and|as|[Ss]ee|Fem|Masc|Pl|Sing|S|Adj|etc)\b)*"
_NOTHING = re.compile(_TIE + "$")
# what is left of a remark that led to a word which is stored elsewhere
_EMPTY = re.compile(
    r"\W*(?:(?:of|also|written|and|or|thus|as|fut|which|see|the|sing|pl|fem|masc|f|m|s|ex|used|such|it is|thus)\b\W*)*",
    re.I)
# "; or (W.) s.m. (5th)": the word can have another class
_OTHER_CLASS = re.compile(
    r"[ .;,]*(?:(?:and|or|[Aa]lso|as|used as|[Ss]ometimes|adj\. and) |(?P<lect>" + P.LECT + r"),? ?)*"
    r"(?P<label>" + P.LABEL + r")? ?(?P<cls>" + P.CLASS + r")?(?: ?" + P.LECT + r")?[ .;,]*(?:Pl\.? ?)?$")
# ", Drugs given to children after birth" behind a plural or a feminine: its own meaning
_OWN = re.compile(
    r"(?:,|[.;,]? ?(?:\d\. ?|(?:and|or|as|[Aa]lso|, as) )*(?P<label>" + P.SF + r") ?(?P<cls>" + P.CLASS
    + r")?,?|[.;,] ?[Aa]lso,)\s*(?=\(?[A-Z(ʻ][a-zʻ ]|a )")


@dataclass
class Phrase:
    spellings: list[Spelling]
    tags: list[str]
    text: str
    note: str = ""


@dataclass
class Reading:
    """What a unit says besides its headword and its printed forms."""

    meaning: M.Meaning
    notes: list[str] = field(default_factory=list)           # finished text
    origin: list[str] = field(default_factory=list)          # marked text
    closing: list[str] = field(default_factory=list)         # the same, behind the forms that end the article
    phrases: list[Phrase] = field(default_factory=list)
    own: dict[int, M.Meaning] = field(default_factory=dict)  # meanings of printed forms
    also: list[P.Alt] = field(default_factory=list)          # "Also written …"
    classes: list[tuple[str, str]] = field(default_factory=list)   # other classes: tags, lect
    left: list[str] = field(default_factory=list)            # not used


class Reader:
    """Reads the text of the units; needs to know the whole book for names and references."""

    def __init__(self, names: M.Names, lexicon: M.Lexicon) -> None:
        self.names, self.lexicon = names, lexicon

    def meaning(self, text: str, words, of_word=()) -> M.Meaning:
        return M.meaning(text, words, self.names, self.lexicon, of_word)

    def note(self, text: str, words) -> str:
        """A remark of the book as a sentence of the notes; "" if it says nothing by itself."""
        text = M.quoted(M.LINK.sub("", text), words, self.lexicon, script=True)
        text = self.names.rejoin(re.sub(r"\s+(?=[,،;.:?!)])", "", re.sub(r"\s+", " ", text.replace("--", "—"))))
        text = re.sub(r"[,،] ?(?=[\u0600-\u06ff])", ", ", text)
        text = re.sub(r"^[\s.,;:)ʼ]+", "", text)
        text = re.sub(r"[,;:.]? (?:as|thus|such|and|or)[\s.,;:]*$", "", text).rstrip(" ,;:")
        if m := re.fullmatch(r"\(([^()]*)\)\.?", text):
            text = m[1].strip()
        if (m := re.fullmatch(r"([\u0600-\u06ff ]+(?: [^\s,A-Z]+)*),? which see", text.rstrip("."))) and " or " not in m[1]:
            text = "See " + m[1]
        for short, long in ((r"\b([Ss]ee|also|and|Introduction to) (?:my |under )?(?:Pushto )?(?:\"Grammar,\"|Grammar)(?=[ ,.]|$)",
                             r"\1 Raverty's Grammar"),
                            (r"\b([Ss]ee) my (?=[A-Z\"])", r"\1 Raverty's "),
                            (r"\b[Tt]he Sing\.(?= form)", "The singular"), (r"\bSing\.(?= (?:not|form))", "Singular"),
                            (r"\binflexion", "inflection"), (r"\bcompos\.", "composition"), (r"(?<=\d\.) \d\.$", ""),
                            (r"\bpart\.(?= )", "participle"), (r"\.{2,}$", ".")):
            text = re.sub(short, long, text)
        if _EMPTY.fullmatch(text):
            return ""
        # the book prints no full stop behind a Pashto word at the end of a sentence
        text = re.sub(r"(?<=[^\W\d_]) (?=(?:See|Also written) [\u0600-\u06ffA-Z])", ". ", text)
        text = re.sub(r"^[Oo]r (?=[\u0600-\u06ff])", "Also ", text)
        text = text[:1].upper() + text[1:]
        return text if text[-1] in ".?!" or re.search(r"[.?!][ʼ”\")]$", text) else text + "."

    def _add(self, out: "Reading", text: str, words) -> None:
        if note := self.note(text, words):
            out.notes.append(note)

    def phrase(self, m: re.Match, text: str, words, of_word) -> Phrase:
        alts = P.alternants(m["group"], words)
        if other := _OR_ALSO.search(text):                    # "«a», To-night; or «b»."
            alts += P.alternants(other["group"], words, alts[-1].native)
            text = text[:other.start()]
        found = self.meaning(text, words, of_word)
        tags = M.label_tags(m["label"]) if m["label"] else []
        extra = " ".join(filter(None, (self.note(x, words) for x in found.remarks)))
        return Phrase(spellings(alts), M.merge(tags, found.tags), "; ".join(found.senses), extra)

    def read(self, unit: P.Unit, text: str, words, of_word=(), ends: bool = False) -> Reading:
        """*ends*: the unit is a derived word that closes the article."""
        stretches = runs(unit)
        starts = {run.pieces[0][0]: i for i, run in enumerate(stretches)}
        # the meaning, with a mark where a stretch of other text follows it directly
        gloss, ordered = [], sorted(unit.spans)
        for i, (start, end, kind) in enumerate(ordered):
            if kind == "gloss":
                here = text[start:end].strip()
                following = ordered[i + 1][0] if i + 1 < len(ordered) else -1
                gloss.append(here + (f"⁅{starts[following]}⁆" if following in starts else ""))
        out = Reading(self.meaning(" ".join(x for x in gloss if x), words, of_word))
        opened: dict[int, str] = {}
        for remark in out.meaning.remarks:
            link = M.LINK.search(remark)
            bare = M.LINK.sub("", remark).strip()
            if link and bare[-1:] not in ".;?!)":
                opened[int(link[1])] = bare                   # the sentence goes on
            else:
                self._add(out, bare, words)
        for i, run in enumerate(stretches):
            self._run(out, unit, run, opened.get(i, ""), text, words, of_word, ends)
        return out

    def _run(self, out: Reading, unit: P.Unit, run: Run, opened: str, text: str, words, of_word, ends) -> None:
        body, pieces, written = "", [], []
        for start, end, kind in run.pieces:
            if kind == "etym":
                remark = text[start:end]
                verb = any(x.startswith("verb") for h in unit.heads for x in h.labels)
                if run.after != "gloss" and "{" in remark and (verb or ends):
                    out.closing.append(remark)                # "verb. n. «ṯṯagana’h». ({HI} «ٿهگ»)" ends the article
                elif run.after == "gloss" or not verb:
                    out.origin.append(remark)
                else:                                         # "past «ker» (from «kṟṟal»)": of that form
                    self._add(out, f"The {I.NAMES[I.kind_of(unit.forms[run.form].label)]} is {remark.strip('() ')}", words)
                body += " "
                continue
            if kind == "written" and (group := P.WRITTEN.search(text, start, end)):
                written.append((len(body), P.alternants(group["group"], words)))
            pieces.append((len(body), kind))
            body = body.rstrip() + " " + text[start:end].lstrip() if body[-1:] == " " else body + text[start:end]
        if run.after == "form" and run.form >= 0 and (m := _OWN.match(body)):
            stop = min([at for at, kind in pieces if kind == "see" and at >= m.end()]
                       + [x.start("group") for x in _PHRASE.finditer(body, m.end())] + [len(body)])
            found = self.meaning(body[m.end():stop], words)
            if found.senses:
                found.tags = M.merge(M.label_tags(m["label"]) if m["label"] else [],
                                     [M.CLASS_TAG.format(x) for x in re.findall(r"\d", m["cls"] or "")], found.tags)
                if unit.forms[run.form].alts:
                    out.own[run.form] = found
                else:                                        # after "Sing. and Pl."
                    out.meaning.senses += found.senses
                    out.meaning.tags += found.tags
                for remark in found.remarks:
                    self._add(out, remark, words)
                body = body[stop:]
                written = [(place - stop, alts) for place, alts in written]
        if not opened and (m := _OTHER_CLASS.match(body)) and (m["label"] or m["cls"]):
            # "(Fem.) «amīna’h», s.f. (3rd)" is the class of the feminine
            if run.form < 0 or I.kind_of(unit.forms[run.form].label) not in ("fem", "masc"):
                tags = (M.label_tags(m["label"]) if m["label"] else []) \
                    + [M.CLASS_TAG.format(x) for x in re.findall(r"\d", m["cls"] or "")]
                out.classes.append((" ".join(tags), (m["lect"] or "").strip("().").upper()))
            return
        found, at = [], 0
        for m in _PHRASE.finditer(body):
            before = ((opened + " " if not found and opened else "") + body[at:m.start()]).rstrip()
            # "«a», Double, «b», Treble": the comma also stands between two phrases
            listed = found and before[-1:] == "," and re.match(r"\W*[A-Z]", body[m.end():])
            if not listed and not _CLOSED.search(before):
                continue                                     # "The other side is termed «x», which …"
            found.append(m)
            at = m.end()
        lead = body[:found[0].start()] if found else body
        # behind a phrase, "or «b»" is another way to say the phrase and not the headword
        out.also += [alt for place, alts in written if place <= len(lead) for alt in alts]
        waiting: list[Spelling] = []                          # "«x» (Masc.) or «y» (Fem.), Whitish"
        for m, following in zip(found, found[1:] + [None]):
            meant = body[m.end():following.start() if following else len(body)]
            if following and _GENDER.fullmatch(meant):
                waiting += spellings(P.alternants(m["group"], words))
                continue
            phrase = self.phrase(m, meant, words, of_word)
            phrase.spellings = waiting + phrase.spellings
            waiting = []
            out.phrases.append(phrase)
        if opened:
            lead = opened + " " + lead.lstrip()
        for sentence in M.sentences(lead):
            sentence = sentence.strip()
            if found and sentence is not None:
                sentence = re.sub(r"[,;:]? as[,.;: ]*$", ".", sentence)
            if _NOTHING.match(sentence):
                continue
            rest = _NOTHING.sub("", re.sub(r"«\d+»", "", sentence))
            if not rest and not re.search(r"[Ss]ee|[Aa]lso|\bor\b", sentence):
                out.left.append(sentence)                     # a word without a label or meaning
                continue
            self._add(out, sentence, words)
