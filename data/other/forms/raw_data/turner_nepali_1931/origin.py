"""Read what Turner's square brackets claim about a word's origin.

A bracket is a run of statements set off by dashes. How a statement opens says what it claims:

    Sk. X m.: Pa. …        the word continues Sanskrit X                    inherited
    < *X                   the word continues a reconstructed X             inherited
    lw. Sk. X              the word is borrowed from Sanskrit X             loan
    lw. H. X fr. Pers.     borrowed from Hindi, which has it from Persian   loan
    lw., cf. Tib. X        a loan, and Tibetan X is only compared           loan
    der. X, caus. of X     formed from the Nepali word X                    formed
    metath. for X, fr. X   an altered form of the Nepali word X             formed
    cmpd. X and Y          compounded of the Nepali words X and Y           formed
    X contam. Y            a blend of the two                               formed
    der. Sk. X             a derivative of Sanskrit X                       formed (Sanskrit)
    cf., v., v.s.v., see   a comparison or a cross-reference                nothing is claimed
    caus. X q.v.           X is the causative of the word                   nothing is claimed

Only claims that Turner makes without "perhaps", "possibly", "probably" or a question mark are
returned as plain; the others are marked ``hedged`` and are never turned into links.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LANGUAGES = {
    "A.": "Assamese", "Ar.": "Arabic", "B.": "Bengali", "Bi.": "Bihari", "EH.": "Hindi", "Eng": "English",
    "Eng.": "English", "Anglo-Indian": "English", "Fr.": "French", "G.": "Gujarati", "H.": "Hindi", "K.": "Kashmiri",
    "Ku.": "Kumaoni", "L.": "Lahnda", "Lep.": "Lepcha", "M.": "Marathi", "New.": "Newari", "O.": "Odia",
    "P.": "Punjabi", "Pa.": "Pali", "Pers.": "Persian", "Pk.": "Prakrit", "Port": "Portuguese",
    "Port.": "Portuguese", "S.": "Sindhi", "Sk.": "Sanskrit", "Tib.": "Tibetan", "Turk.": "Turkish",
    "Turki": "Turkic", "Chin.": "Chinese", "Chinese": "Chinese", "Mund.": "Munda",
}
ABBREVIATION = "|".join(re.escape(name) for name in sorted(LANGUAGES, key=len, reverse=True))
CITED = r"\*?\s?-?'?ʻ?\{[^{}]*\}(?:-(?!\s?\{))?[¹²³⁴⁵]?"
HEDGE = re.compile(r"\b(?:perh|poss|prob|possibly|probably|apparently|seems?|doubtful|mistake)\b|\?")
GENDER = r"(?:\s?(?:m|f|n|adj|adv|pl|sg|du|tr|intr|pp|abs|ind)\.(?:\s?(?:and|or)?\s?(?:m|f|n|pl|du)\.)*)?"

SANSKRIT = r"(?:late |Ved\. |ep\. )?Sk\.(?: ?(?:lex|dhātup|gramm|gr|Pa|Pk|inscr)\.)*,?"
INHERITED = re.compile(rf"(?:{SANSKRIT}|<\s?(?:{SANSKRIT})?|\*(?=\s?\{{))\s*(?=\*?\s?\{{)")
OLD_WORD = re.compile(
    rf"(?:der\.?(?: lw\.)?|derivative of|extension of|extension with -\{{[^{{}}]*\}}-? of|caus\. of|pass\. of|redup\. of|"
    rf"l\. (?:formation|creation) (?:fr\.|from|after)|formed fr\.)"
    rf"\s(?:fr\. )?(?:{SANSKRIT})\s*(?=\{{)"
)
FORMED = re.compile(
    r"(?P<how>(?:der\.? )?(?:lw\. )?cmpd\.?(?: der\.| of)?(?: lw\. (?:Sk|H|New)\.)?|der\.?(?: fr\.)?|"
    r"(?:jingle |emph\. )?redup\.(?: of)?|jingle fr\.|caus\.?(?: of)?|pass\.?(?: of)?|"
    r"absol(?:utive|\.) of|(?:emph\. )?(?:obl\. (?:of )?)?(?:pres|past)\.? part\.(?: pass\.)? of|participle in -\{ne\} of|pp\. of|"
    r"obl\.(?: and pl\.)? of|(?:Pers\. |abl\. )?pl\. of|imperat\. of|f\. of|fem\. of|emph\. of|"
    r"diminutive of|contraction of|contr\.|contracted (?:from|fr\.)|shortened from|metath\.(?: of| for| fr\.)?|"
    r"extension of|extension (?:with|in) -\{[^{}]*\}-?(?: or -\{[^{}]*\}-?)? of|(?:formed|l\. formation) (?:fr\.|from)|"
    r"pron(?:om)?\. stem (?:\{[^{}]*\}-? \()?v\.s\.v\.|(?:for|fr\.)(?=\s\{)|"
    r"(?=-?\{[^{}]*\}-?[¹²³⁴⁵]? and -?\{))"
    r"\s*(?=-?\{)"
)
BLEND = re.compile(r"contam(?:\.|ination)(?: of)?\s(?=\{)|(?=\{[^{}]*\}[¹²³⁴⁵]? contam\. \{)")
LOAN = re.compile(
    rf"(?:eventually |\(as in H\.\) |redup\. )?(?:lw\.?,?|borrowed fr\.)\s?(?P<compared>cf\.|contam\.)?\s?(?:der\.\s?)?(?:cmpd\.\s?)?"
    rf"(?P<donors>(?:(?:{ABBREVIATION})(?:,?\s?(?:or|and)?\s?))+)(?P<rest>.*)", re.S)
# {agra}- and {aśana}-, {varṣa}- year, {aśana}- food: the parts of a compound, not two spellings of one word
MEMBERS = re.compile(
    rf"\s*{CITED}{GENDER}[^{{}}:;<]*?(?:(?<!contam\.)\s(?:and|with|\+)\s+(?:(?:{ABBREVIATION})\s?)?-?|(?<=[a-z]),\s*-?)\{{")
SOUND = re.compile(r"(?:onom|jingle[- ]word)\b\.?")


@dataclass
class Claim:
    kind: str                                    # inherited, loan, formed, formed from Sanskrit, sound word
    how: str = ""                                # for formed: der., cmpd., caus. of …
    hedged: bool = False
    languages: list[str] = field(default_factory=list)      # loans: the donor first, then its own source
    forms: list[str] = field(default_factory=list)          # cited words, "añjalíḥ m."; "" stands for "id."
    gloss: str = ""                              # Turner's meaning of the cited word
    older: list[str] = field(default_factory=list)          # loans: the Sanskrit word behind the donor's word
    compound: bool = False                       # the cited words are the parts of the word
    compared: bool = False                       # loans: "lw., cf. H. X" says that it is a loan, not that it comes from X
    text: str = ""


def statements(bracket: str) -> list[str]:
    """The bracket cut at the dashes that stand outside parentheses."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(bracket):
        depth = depth + 1 if c == "(" else max(0, depth - 1) if c == ")" else depth
        if c == "—" and not depth:
            out.append(bracket[start:i])
            start = i + 1
    out.append(bracket[start:])
    return [s.strip(" ;,") for s in out if s.strip(" ;.,")]


def cited(text: str) -> tuple[list[str], str]:
    """The words that open ``text`` and what follows them: ``{a} m., {b}: Pa.`` → [a m., b], ": Pa."."""
    forms, rest = [], text
    while found := re.match(rf"\s*({CITED})({GENDER})(?P<join>\s*(?:,|,? or|,? and|(?=\())?\s*(?=\*?\s?-?\{{))?", rest):
        word = re.sub(r"[{}'\s]", lambda m: "" if m.group(0) != " " else " ", found.group(1)).strip()
        for part in re.split(r",\s*", word):
            forms.append(f"{part} {found.group(2).strip()}".strip())
        rest = rest[found.end():]
        if found.group("join") is None:
            break
    return forms, rest


def meaning(rest: str) -> str:
    """Turner's gloss of the cited word, up to the list of its cognates."""
    rest = re.split(r"[:;{<]|\b(?:cf|der|fr|v|lw|l)\.|\b(?:with|like|rather|See|But|from)\b", rest, maxsplit=1)[0]
    return re.sub(r"\([^()]*\)?", "", rest).strip(" ,.?-'")


def claims(bracket: str) -> list[Claim]:
    """Every statement of the bracket that claims an origin, in Turner's order."""
    out = []
    for number, statement in enumerate(statements(bracket)):
        opening = re.match(r"[^{]*", statement).group(0)
        hedged = bool(HEDGE.search(opening))
        plain = re.sub(r"^(?:and |but |or |lit\. '[^']*'[ ,;:]*|orig\. |(?:prob|perh|poss)\. |\(\d\) ?)+", "", statement)
        alternative = plain != statement and re.match(r"or |\(\d\)", statement) is not None
        if found := LOAN.match(plain):
            claim = _loan(found)
        elif found := OLD_WORD.match(plain):
            forms, rest = cited(plain[found.end():])
            how = re.split(r" lw\.| Sk\.", found.group(0))[0].strip()
            claim = Claim("formed from Sanskrit", how, forms=forms, gloss=meaning(rest))
            hedged |= _doubted(rest)
        elif found := INHERITED.match(plain):
            if number and not plain.startswith("<"):
                continue                         # further on, "Sk. X" is a side remark more often than not
            forms, rest = cited(plain[found.end():])
            claim = Claim("inherited", forms=forms, gloss=meaning(rest))
            hedged |= _doubted(rest) or bool(re.match(r"\s*(?:-?\s*\+|\()\s*\*?\{", rest))
        elif found := BLEND.match(plain):
            clause = re.split(r"[;:]| lw\.", plain)[0]
            forms = [form for word in re.findall(CITED, clause) for form in cited(word)[0]]
            claim = Claim("formed", "contam.", hedged="?" in clause, forms=forms, compound=True)
        elif found := FORMED.match(plain):
            how = found.group("how").split(" {")[0]              # "pronom. stem {u}- (v.s.v. {u}": built on the headword {u}
            forms, rest = cited(plain[found.end():])
            if how in ("caus.", "pass.") and re.match(r"\s*q\.\s?v\.", rest):
                continue                         # "caus. {pasārnu} q.v." names the word's own causative
            if how in ("for", "fr.") and number:
                continue                         # further on, "for {dār} cf. {dārnu}" explains a part of the word
            claim = Claim("formed", how.strip() or "cmpd.", forms=forms, gloss=meaning(rest),
                          compound="cmpd" in (how or "cmpd.") or bool(MEMBERS.match(plain[found.end():])))
            hedged |= _doubted(rest) or bool(re.match(r"[^()]*\)\s*\?", rest))
        elif SOUND.match(plain):
            claim = Claim("sound word", SOUND.match(plain).group(0))
            hedged |= "?" in plain[:20]
        else:
            continue
        claim.hedged |= hedged or alternative
        claim.text = statement
        out.append(claim)
    return out


def _doubted(rest: str) -> bool:
    """A question mark that belongs to the cited word itself, not to one of its cognates."""
    return "?" in re.split(r"[:;]", re.sub(r"\([^()]*\)", "", rest), maxsplit=1)[0]


def _loan(found: re.Match) -> Claim:
    names = re.findall(ABBREVIATION, found.group("donors"))
    rest = re.split(r"\bwhose\b", found.group("rest"))[0]    # a remark on the lender's word follows
    same = re.match(r"id\.?", rest)
    if same:
        forms, tail = [""], rest[same.end():]
    else:
        forms, tail = cited(rest)
    claim = Claim("loan", languages=[LANGUAGES[n] for n in names], forms=forms, gloss=meaning(tail), compared=bool(found.group("compared")))
    claim.compound = "cmpd" in found.group(0)[:found.start("donors")] or bool(MEMBERS.match(rest))
    first = re.split(r"[;:]", re.sub(r"\([^()]*\)", "", tail), maxsplit=1)[0]
    # "fr. Pers." and "lw. Sk." name where the donor had it from; "< Sk." says the donor inherited it
    for source in re.finditer(rf"(?:\bfr\.|\blw\.)\s?((?:(?:{ABBREVIATION})(?![^\W\d_])\s?(?:,|and|or)?\s?)+)", first):
        claim.languages += [LANGUAGES[n] for n in re.findall(ABBREVIATION, source.group(1))]
    if claim.compared and re.search(rf"(?<!fr\. )\b(?:{ABBREVIATION}) \{{", first):
        claim.languages = claim.languages[1:]                      # "lw. cf. A. X, H. Y, P. Z, fr. Port. W": the lender stays open
    claim.languages = list(dict.fromkeys(claim.languages))
    behind = re.search(rf"(?:<|\blw\.)\s?(?:{SANSKRIT})\s*(?=\*?\s?\{{)|<\s?(?=\*\s?\{{)", tail)
    if behind and not re.search(rf";|\bcmpd\.|{HEDGE.pattern}", tail[:behind.start()]) and not MEMBERS.match(tail[behind.end():]):
        claim.older = cited(tail[behind.end():])[0]
    claim.hedged = _doubted(tail)
    return claim
