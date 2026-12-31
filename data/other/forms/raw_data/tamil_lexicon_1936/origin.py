"""Read an origin note ("< id. + _astra_.") as a list of claims.

A claim is ``<`` (certain), ``prob`` (prob., perh. or a question mark), ``cf`` (mere correspondence) or
a relation such as ``caus`` in "Caus. of ‹X›". Its terms are words in Tamil script, foreign words in
italics (Sanskrit unless a language is named), or ``id.``, which repeats the origin of the word before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from parse import LANG, LANGUAGES

_RELATION = "Caus|Fem|Redupl|Corr|Dial\\.\\s*var|Var|Neg|Pl|Sing|Imp|Dim|Hon|Contr|Abbr|Metath|Pple|Masc|Voc|Obl|Intens|Vulg?|Colloq"
_TOKEN = re.compile(
    rf"""
 (?P<etymon>‹[^›]*›|_[^_]*_)
|(?P<id>\bid\b\.?)
|(?P<from><)
|(?P<plus>\+)
|(?P<hedge>(?:prob|perh|Prob|Perh)\b\.?|\?)
|(?P<cf>\bcf\b\.?)
|(?P<relation>(?i:{_RELATION})\.?\s*(?:form\s*)?(?:of|fr\.|from|for)\b)
|(?P<onom>[Oo]nom\b\.?(?:\s*expr\.?)?)
|(?P<grammar>\b(?:nom|sing|pl|suff|part|term|neg|imp|loc|masc|fem|neut|caus|abl|dat|gen|instr|voc|obl|inst|pple|vbl|n|v|adj|adv|int|
    ending|pref|expr|pers|sec|corr|redupl|aug|dual|past|pres|fut|inf|indecl|acc|comp|superl|imperf|perf|poss|priv|opt)\b\.?)
|(?P<language>{LANG}\b\.?)
|(?P<word>\b(?:and|or|of|from|fr|with|the|root|both|being|by|analogy|an|a|in|on|as|to|for|its|ending|prefix|prothetic|word|form|not|also|
    through|influence|see)\b\.?)
|(?P<bracket>\((?:[^()]|\([^()]*\))*\))
|(?P<quote>'[^']*'|"[^"]*")
|(?P<separator>[,;=])
|(?P<stop>\.)
|(?P<space>\s+)
|(?P<other>[^\s]+)
""",
    re.X,
)
_CLASS = re.compile(r"_(?:\d+ v(?:\. .*)?|tr\. & intr\.?)_")


@dataclass
class Term:
    kind: str  # "tamil", "foreign", "id" or "english" (the meaning is the English word)
    text: str
    language: str = ""  # "" = not named, that is Sanskrit for a foreign word
    doubtful: str = ""  # "probably" or "perhaps", as the book says
    note: str = ""

    def __str__(self) -> str:
        return ("?" if self.doubtful else "") + (f"{self.language} " if self.language else "") + self.text + (f" [{self.note}]" if self.note else "")


@dataclass
class Claim:
    sign: str
    terms: list[Term] = field(default_factory=list)
    more: bool = False  # "+." at the end: the other members are found elsewhere in the book
    rivals: bool = False  # further terms are other possibilities, not other members
    hedge: str = ""  # "probably" or "perhaps", as the book says

    def __str__(self) -> str:
        return f"{self.sign} " + (" | " if self.rivals else " + ").join(map(str, self.terms)) + (" +" if self.more else "")


def read(note: str) -> list[Claim]:
    tokens = [(m.lastgroup, m.group()) for m in _TOKEN.finditer(note) if m.lastgroup != "space"]
    claims: list[Claim] = []
    claim: Claim | None = None
    plus = separated = False
    language = doubtful = hedge = ahead = ""  # ahead: a note before its word, "+ suff. ‹ஆன்›"

    def open_claim(sign: str, hedge: str = "") -> Claim:
        nonlocal claim, plus, language, separated, ahead
        claim = Claim(sign, hedge=hedge)
        claims.append(claim)
        plus = separated = False
        language = ahead = ""
        return claim

    for i, (kind, text) in enumerate(tokens):
        hedge = ""
        if kind in ("from", "relation") and claim and claim.sign == "prob" and not claim.terms:
            hedge = claims.pop().hedge  # "prob. < id. +", "prob. fem. of X": the doubt stays
            claim = None
        if kind == "from":
            open_claim("<", hedge)
        elif kind == "cf":
            open_claim("cf")
            doubtful = ""
        elif kind == "relation":
            relation = re.sub(r"\s+", " ", text).lower()
            relation = re.sub(r"\.? ?(?:form )?(?:of|fr\.|from|for)$", "", relation).strip(". ").replace("vulg", "vul")
            if claim and claim.sign == "<" and not claim.terms:
                claim.sign = relation
            else:
                open_claim(relation, hedge)
        elif kind == "onom" and text[0] == "o" and claim and claim.terms and claim.sign != "cf":
            claim.terms[-1].note = f"{claim.terms[-1].note} onom.".strip()  # "< ‹கிண்› onom. + ‹இடு-›."
        elif kind == "onom":
            open_claim("onom")
        elif kind == "hedge":
            doubtful = "probably" if text[:2].lower() == "pr" else "perhaps"
            if not claim or (claim.terms and not plus and not separated):
                open_claim("prob", doubtful)
        elif kind == "language":
            name = LANGUAGES[text.rstrip(".,").strip()]
            language = f"{language}, {name}" if language and tokens[i - 1][0] in ("language", "word", "separator") else name
            after = [k for k, _ in tokens[i + 1:]]
            if after[:1] not in (["etymon"], ["language"]) and not (after[:1] in (["word"], ["separator"]) and "etymon" in after):
                named = language.split(", ")[-1]
                (claim or open_claim("<")).terms.append(Term("english", "", named, doubtful))
                language, plus = "", False
        elif kind == "etymon" and _CLASS.fullmatch(text):
            pass  # "perh. _4 v. tr_."
        elif kind == "etymon" and re.fullmatch(r"‹\([^()]*\)\.?›", text):
            pass  # a source: "< id. +. ‹(யாழ். அக.)›"
        elif kind in ("etymon", "id"):
            named, unsure = language, doubtful
            target = claim or open_claim("<")
            word = "id." if kind == "id" else text[1:-1].strip()
            if text[0] == "‹":  # "Corr. of ‹துழாவு-. பனிவாடை துழாகின்றதே›": a quotation follows
                word = re.sub(r"\([^)]*$", "", re.split(r"\.\s|;", word)[0]).strip(" .,")
            term = Term("id" if kind == "id" else "tamil" if text[0] == "‹" else "foreign", word, named, unsure, ahead)
            ahead = ""
            if target.terms and not plus and kind == "etymon" and re.search(r"\b(?:of|for|fr|by|with)\.?$", target.terms[-1].note):
                target.terms[-1].note += f" {named} {text}".replace("  ", " ")  # "_kartā_ nom. of _kartṛ_"
                doubtful = language = ""
                separated = False
                continue
            if target.terms and not plus:
                term.note, target.rivals = "=" if separated == "=" else "or", True
            target.terms.append(term)
            plus = separated = False
            language = doubtful = ""
        elif kind == "plus":
            target = claim or open_claim("<")
            plus = target.more = True
            for later, _ in tokens[i + 1:]:
                if later in ("etymon", "id", "language"):
                    target.more = False
                    break
                if later in ("stop", "cf", "from", "relation", "onom"):
                    break
        elif kind == "separator":
            separated = text
        elif text == "or" or kind == "other" and not re.search(r"\w", text):
            pass  # the next word is another possibility; "+ -."
        elif kind == "grammar" and plus:
            ahead = text
        elif kind == "stop":
            separated = False
        elif claim and claim.terms:
            claim.terms[-1].note = f"{claim.terms[-1].note} {text}".strip()
    return [c for c in claims if c.terms or c.sign != "prob"]
