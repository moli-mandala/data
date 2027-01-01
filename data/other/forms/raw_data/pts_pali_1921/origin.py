"""Read the square brackets of an article: which older word, or which other Pali words, the book names as the origin.

    [Vedic pralāpa, pa+{lap}; taken by …]      older: Vedic pralāpa
    [cp. Sk. lavaṇa, for which see also …]     compared: Sk. lavaṇa
    [abhi + jīvana + ika]                      parts: abhi, jīvana (and the ending ika)
    [pp. of abhisapati, cp. Sk. abhiśapta]     formed: abhisapati, how = "pp. of"
    [fr. last]                                 formed: the article before

Bold type marks a root ({lap}), which is no word of the dictionary. A claim with a question mark, "perhaps",
"probably" or an alternative ("either … or") is ``doubtful`` and makes no link.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from markup import LETTER, REF, closing_any

WORD = rf"[*˚-]*[{LETTER}'’]+(?:-[{LETTER}'’]+)*[˚-]?(?:\^\d\^)?"
SANSKRIT = r"\(?B\.?\)?\s?Sk\.|BSk\.|\*?\s?Sk\.?|Ved(?:ic)?\b\.?"
OLDER = re.compile(rf"""(?P<sign>(?:=|cp\.|Cp\.|for|orig\.|late|later|also)\s*)?
    (?P<language>(?:(?:Ep\.|Epic\.?|Class\.|late|later|older|lexic\.|&|and)\s*)*(?:{SANSKRIT})(?:\s*(?:&|and|or)\s*(?:Epic
    |Class\.)?\s*(?:{SANSKRIT}))?)
    (?:\s*(?:\(lex\.?\)|\(lexic\.?\)|form|equivalent|also))?\s*
    (?P<words>[{{*]?\*?{WORD}(?:\s*(?:&|or|,)\s*\*?{WORD}(?=\s*(?:$|[;,.)(&]|to\b|fr\.)))*)?""", re.X)
PART = (rf"(?:\([aā]n?\)|(?:the\s)?(?:neg\.|pref\.|prefix|suffix|suff\.|ending|Caus\.\s(?:of|to)|pp\.\sof|grd\.\sof|ger\.\sof|"
        rf"denom\.\sof|base)\s*)*\*?(?:\{{[^{{}}]+\}}|{WORD})(?:\s*\([^()+]*\))?")
COMPOUND = re.compile(rf"(?:(?:fr\.|from|der\.\sfr\.|=|orig\.|for|cpd\.\sof|a\scpd\.\sof|"
                      rf"formed\sfr\.)\s*)?(?P<parts>{PART}(?:\s*\+\s*{PART})+)(?P<rest>.*)$", re.S)
KINDS = (r"(?:(?:abstr|der|Der|cpd|adj|n|n\. agent|n\. ag|n\. abstr|nt|f|m|pp|ppr|grd|ger|inf|aor|fut|pot|imper|Caus|caus|Pass|"
         r"pass|Denom|denom|Desid|desid|Intens|intens|Dimin|dimin|demin|Demin|compar|superl|loc|abl|instr|acc|gen|dat|voc|nom|"
         r"pl|sg|pret|pres|poss|possess"
         r"|adv|neg|contr|fem|den|double|second|⟨ii\.⟩|II|I|med|orig|act)\b\.?[\s-]*|(?:formation|derivation|derived|abstract|"
         r"causative|secondary|direct|an?|the|formed|form|short|shortened|lit\.?|quasi|new|another|specialised|irreg\.|2nd|"
         r"Pali|Pāli)\s+)*")
FORMED = re.compile(rf"(?P<how>{KINDS}(?:fr\.|from|of|to))\s*(?P<word>(?:(?:the|prec\.|a|an|above|P\.|pp\.|ppr\.|grd\.|adj\.|"
                    rf"adv\.|noun|verb|same|contr\.|Caus\.|caus\.|Pass\.|loc\.|instr\.|abl\.)\s)*(?:\{{[^{{}}]+\}}|"
                    rf"{WORD}))(?P<rest>.*)$", re.S)
NEIGHBOUR = {"last": -1, "prec": -1, "preceding": -1, "next": 1, "foll": 1, "following": 1}
DOUBT = re.compile(r"\?|\b(?:perhaps|probably|prob\.|possibly|either|doubtful|uncertain|unknown|may be|might be|seems|"
                   r"apparently|not (?:fr|from|to)\b)")
ENDINGS = set("ka ika iya iyā in inī tā tta tvā tva ya yā vant mant tar eyya eyyaka ta ti ana aka aṇa ita ina la ra ttana tana "
              "ima āya a ā i ī aṇ na ṇa ti-ka nī ikā kā ma ī˚ ṭa u ya-ka mat vat ana-ka āna ma-ya tama tara so to dhā sas iṭṭha"
              " iṇa ila illa lla ira mi mī vin vī ssa ālu uka ūka ānaka ava ta-ka taka sa-ka l".split())


@dataclass
class Claim:
    kind: str                                            # older, parts, formed
    how: str                                             # as printed: "Vedic", "cp. Sk.", "pp. of"
    words: list[str] = field(default_factory=list)       # "" stands for the headword's own form
    doubtful: bool = False
    text: str = ""

    @property
    def compared(self) -> bool:
        return self.how.lower().startswith("cp")


def statements(text: str) -> list[str]:
    """A bracket cut at ";", "." and ",", outside of inner brackets; an abbreviation keeps its full stop."""
    out, start, index = [], 0, 0
    while index < len(text):
        if text[index] in "([":
            end = closing_any(text, index)
            index = end if end > 0 else index + 1
            continue
        if text[index] in ";,—" or text[index] == "." and re.match(r"\.\s+[A-Z(]", text[index:]) and not re.search(
                r"\b(?:Sk|Ved|Ep|Class|BSk|fr|pp|cp|Cp|abstr|of|der|n|ag|Lat|Gr|Goth|Ohg|Ags|Av|E|Ger|Idg|orig|ppr|grd|v|q|loc|"
                r"instr|abl|Caus|caus|for|late)$", text[start:index]):
            out.append(text[start:index].strip())
            start = index + 1
        index += 1
    out.append(text[start:].strip())
    return [piece for piece in out if piece]


def _words(text: str) -> list[str]:
    return [word for word in re.split(r"\s*(?:&|,|\bor\b)\s*", text.strip(" {}")) if word]


def claims(bracket: str) -> list[Claim]:
    """What the first statements of a bracket say, in their order; later ones are remarks and comparisons."""
    out: list[Claim] = []
    text = re.sub(REF, "", re.sub(r"[‹›]", "", bracket)).strip()
    text = re.sub(r"^\((?:nt|f|m|adj)\.\)\s*(?=fr\.)", "", re.sub(r"\bprec\.(?=\s*\+)", "prec", text))
    pieces = statements(text)
    for count, piece in enumerate(pieces[:4]):
        claim = _claim(piece, count)
        if claim is None:
            continue
        # "either to niddhamati or to …", "Sk. x?" and a doubt that follows at once
        claim.doubtful = bool(DOUBT.search(piece)) or count == 0 and bool(re.match(r"(?:either|perhaps|probably|prob\.|\?)", text))
        if claim.kind == "older" and any(one.kind == "older" for one in out):
            continue
        out.append(claim)
    return out


def _claim(piece: str, count: int) -> Claim | None:
    piece = re.sub(r"^(?:either|perhaps|probably|prob\.|possibly)\s+", "", piece)
    piece = re.sub(rf"(?<=[{LETTER}]) \d(?=\s*\+)", "", piece)                            # "fr. vi 3+naya": sense 3
    if found := OLDER.match(piece):
        how = f"{found['sign'] or ''}{found['language']}".strip()
        rest = piece[found.end():]
        if not found["words"]:
            return Claim("older", how, [""], text=piece) if not rest.strip(" .") else None
        if count and found["sign"] and found["sign"].strip().lower() == "cp.":
            pass                                         # "pp. of x, cp. Sk. y": still the Sanskrit form of the word
        words = found["words"]
        if words.startswith("{"):                        # Vedic {math, manth} to twirl: a root
            return None
        if words.split()[0].strip("*").lower() in ("in", "id", "idea", "meaning", "has", "only", "from", "to", "as", "also", "is", "equivalent", "form", "with", "and", "distinguishes", "root"):
            return None
        return Claim("older", how, _words(words), text=piece)
    if found := COMPOUND.match(piece):
        return Claim("parts", "+", _parts(found), text=piece)
    if found := FORMED.match(piece):
        if re.match(r"\s*\+", found["rest"]):             # "ppr. of an + uṭṭhahati"
            whole = COMPOUND.match(re.sub(r"^(?:Caus\.|caus\.|adj\.|pp\.)\s", "", piece[found.start("word"):]))
            return Claim("parts", " ".join(found["how"].split()), _parts(whole), text=piece) if whole else None
        if re.match(r"-\s?\{", found["rest"]) or found["word"].endswith("-") and found["rest"].startswith("{"):        # "fr. apa-{ci}": a root
            return None
        word = re.sub(r"^(?:the|prec\.|a|an|above|P\.|pp\.|ppr\.|grd\.|adj\.|adv\.|noun|verb|same|contr\.|Caus\.|caus\.|Pass\.|"
                      r"loc\.|instr\.|abl\.)\s", "", found["word"]).strip()
        return Claim("formed", " ".join(found["how"].split()), [word.rstrip(".")], text=piece)
    return None


def _parts(found: re.Match) -> list[str]:
    parts = [_part(part) for part in re.split(r"\s*\+\s*", found["parts"])]
    if (more := re.match(rf"\s*of\s+({WORD})", found["rest"])) and parts and parts[-1].startswith("{"):
        parts[-1] = more.group(1)                        # ud + {jot} of jotati
    return parts


def _part(text: str) -> str:
    text = re.sub(r"\s*\([^()]*\)$", "", text).strip()
    text = re.sub(r"^\(([aā]n?)\)$", r"\1", text)
    if found := re.search(r"\{[^{}]+\}$", text):
        return found.group(0)
    return text.split(" ")[-1]
