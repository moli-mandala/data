"""Put the book's notes on origins and cognates into words.

"< ‹அகம்¹› + _astra_. [T. _agastramu_.]" becomes "From <i>akam</i>¹ + Sanskrit <i>astra</i>. Cognates: Telugu
<i>agastramu</i>." Words in Tamil script are romanised, and ``id.`` stands for the word it repeats.
"""

from __future__ import annotations

import re
from dataclasses import replace

import tamil
from origin import Claim, Term
from parse import LANG, LANGUAGES

RELATIONS = {
    "caus": "causative of", "redupl": "reduplication of", "fem": "feminine of", "corr": "corruption of", "sing": "singular of",
    "dial. var": "dialect form of", "pl": "plural of", "vul": "vulgar form of", "var": "variant of", "abbr": "abbreviation of",
    "voc": "vocative of", "masc": "masculine of", "imp": "imperative of", "neg": "negative of",
}
_ABBREVIATIONS = {
    "nom": "nominative", "acc": "accusative", "instr": "instrumental", "inst": "instrumental", "dat": "dative", "abl": "ablative",
    "gen": "genitive", "loc": "locative", "voc": "vocative", "obl": "oblique", "sing": "singular", "pl": "plural", "masc": "masculine",
    "mas": "masculine", "fem": "feminine", "neut": "neuter", "neg": "negative", "suff": "suffix", "pref": "prefix", "part": "particle",
    "term": "ending", "imp": "imperative", "pple": "participle", "vbl": "verbal", "pers": "person", "sec": "second", "int": "interjection",
    "onom": "onomatopoeic", "usu": "usually", "metath": "metathesis", "misl": "mistake", "fr": "from", "cf": "compare", "n": "noun",
    "v": "verb", "adj": "adjective", "adv": "adverb",
}
_ABBREVIATION = re.compile(rf"\b({'|'.join(sorted(_ABBREVIATIONS, key=len, reverse=True))})\.")
_MARKED = re.compile(r"(‹[^›]*›|_[^_]*_|\^[^^]*\^)")
_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_FORM = "nominative|genitive|locative|instrumental|accusative|vocative|masculine|neuter|feminine|singular|plural|second person"
_CASE = re.compile(rf"[ ,(]+((?:{_FORM})(?:,? (?:{_FORM}))*)\)?$")


def native(text: str) -> str:
    """Tamil words with homonym numbers, romanised: ‹உறு¹-› is <i>uṟu-</i>¹."""
    def word(found: re.Match) -> str:
        after = f"<i>{tamil.roman(found[4])}</i>" if found[4] else ""  # ‹இல்²-மை›
        return f"<i>{tamil.roman(found[1])}{'-' if found[2] or found[5] else ''}</i>{found[3]}{after}"

    piece = r"[\u0b80-\u0bff]+(?:[\[(][\u0b80-\u0bff]+[\])])?"
    return re.sub(rf"({piece}(?:[ -]{piece})*)(-?)([{_DIGITS}]*)(-[\u0b80-\u0bff]+)?(-?)", word, text)


def marked(text: str, plain=lambda text: text) -> str:
    """Marked text as HTML; ``plain`` words what stands between the marks."""
    out = []
    for piece in _MARKED.split(text):
        if piece.startswith("‹"):
            out.append(native(piece[1:-1]))
        elif piece.startswith("_"):
            inner = piece[1:-1].strip()
            out.append(f"<i>{inner}</i>" if inner else "")
        else:
            out.append(plain(piece.strip("^") if piece.startswith("^") else piece))
    return "".join(out)


def _spelled(text: str) -> str:
    return re.sub(r"\bof\.", "of", _ABBREVIATION.sub(lambda m: _ABBREVIATIONS[m[1]], text)).replace("&", "and")


# ---------------------------------------------------------------- origins

_RIVAL = re.compile(r"(or\b|=) ?")
_SAME = ("sing", "pl", "fem", "masc", "neg", "imp", "caus")  # these name a form of the word before


def _word(term: Term, before: str) -> str:
    """One word of an origin. ``before`` is the language of the word before it."""
    if term.kind == "tamil":
        return ("Tamil " if before not in ("", "Tamil") else "") + native(term.text)
    language = term.language or "Sanskrit"
    if term.kind == "english":  # "< E. Orange": the meaning is the word; "< Pers. A coin": only the language is known
        return f"English <i>{term.text[:1].lower() + term.text[1:]}</i>" if language == "English" and term.text else language
    return ("" if language == before else language.replace(", ", " or ") + " ") + f"<i>{term.text}</i>"


def _note(term: Term) -> tuple[str, str]:
    """(or, what is said about the word)"""
    note = re.sub(r"^id\.(?: = [a-z ]+)?(?: |$)", "", term.note)
    rival = _RIVAL.match(note)
    note = re.sub(r"[.\s]+(?=\)|$)", "", marked(note[rival.end():] if rival else note, _spelled)).strip()
    if note and note[0] not in "('":
        note = f", {note}" if " " in note and not note.startswith("of ") else f"({note})" if " " not in note else note
    return rival[1] if rival else "", note if not note or note[0] == "," else f" {note}"


def claim(c: Claim, before: str = "") -> str:
    """``before`` is the language of the word that this one is a form of."""
    out, language = "", before
    for i, term in enumerate(c.terms):
        rival, note = _note(term)
        if i:
            out += (", " if c.sign == "cf" else " or ") if rival == "or" else " = " if rival else " + "
            out += f"{term.doubtful} " if term.doubtful and c.sign != "prob" else ""
        elif before and term.kind == "foreign" and not term.language:
            term = replace(term, language=before)
        out += _word(term, language) + note
        language = "Tamil" if term.kind == "tamil" else term.language or "Sanskrit"
    if c.more and c.terms:
        out += " + …"
    if c.sign == "onom":
        return "onomatopoeic" + (f", from {out}" if c.terms else "")
    if c.sign == "cf":
        return f"compare {out}"
    hedge = c.hedge or c.terms[0].doubtful
    return f"{hedge} ".lstrip() + (RELATIONS.get(c.sign) or "from") + f" {out}"


def origin(claims: list[Claim]) -> str:
    out: list[str] = []
    last: Claim | None = None
    for c in claims:
        if not c.terms and c.sign != "onom":
            continue
        source = last.terms[-1] if last and last.terms and c.terms and c.sign in _SAME else None
        form = bool(source and source.kind == c.terms[0].kind == "foreign")
        said = claim(c, source.language or "Sanskrit" if form else "")
        case = _CASE.search(out[-1]) if out and c.sign in _SAME else None
        if case:  # "< _himavān_ nom. sing. of _himavat_"
            out[-1] = f"{out[-1][:case.start()]}, {case[1].replace(',', '')} {said}"
        elif form or c.sign == "<" and last and last.sign in ("<", "prob", "cf") and not last.more:  # "< Pkt. _ayya_ < _ārya_"
            out[-1] += f", {said}"
        elif said not in out:
            out.append(said)
        last = c
    return "; ".join(out)


# ---------------------------------------------------------------- cognates

_NAMES = re.compile(rf"(?<![\w.])(?:{LANG}(?![\w-])\.?[\s,]*)+")


def _languages(text: str) -> str:
    """"T. K." → Telugu, Kannada"""
    def names(found: re.Match) -> str:
        said = [LANGUAGES[name] for name in re.findall(LANG, found[0])]
        return ", ".join(dict.fromkeys(said)) + " "

    return _spelled(_NAMES.sub(names, text))


def cognates(printed: list[str]) -> str:
    text = marked("; ".join(printed), _languages)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;.)])", r"\1", text)
    return re.sub(r"[.,]+(?=;|$)", "", text.strip(" .,;"))


def sentence(text: str) -> str:
    """With a capital letter and a full stop."""
    text = re.sub(r"^\W*(?=[a-z])", "", text)
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "…")) else ".")
