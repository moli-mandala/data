"""Articles that say nothing but where to look: "see X", "= X", "aor. of X", "v. l. for X", "at REF is to be read X"."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from markup import LETTER, REF

WORD = rf"[*˚-]*[{LETTER}'’]+(?:[-(][{LETTER}]+\)?)*[˚-]?(?:\^\d\^)?"
TARGET = rf"(?:\{{[^{{}}]+\}}|(?!the\b|a\b|to\b|in\b|prec|foll|next|last\b|REF){WORD})"
MORE = re.compile(rf"\s*(?:&|,|;|\band\b|\bor\b)\s*(?:under\s|see\s|also\s)*({TARGET})")
CASE = (r"(?:(?:[123](?:st|nd|rd)?|sg|pl|nom|voc|acc|gen|dat|instr|abl|loc|aor|ger|grd|inf|fut|pres|praes|praet|pret|ppr|pp|"
        r"pot|imper|impers|med|act|caus|pass|passive|desiderative|"
        r"causative|causatives|causatives|pass|n|f|m|nt|compar|superl|II|I|⟨ii\.?⟩|Vedic|contracted|form|\(ger\.?\)|&|and)\b\.?\s*)+")
SEE = re.compile(rf"[\s:;,.]*\(?(?:see|See)\s+(?:(?:also|under|sub|s\.\s?v\.|the\susual|above|below|for\sdetail)\s+)*(?P<to>{TARGET})", re.S)
NEIGHBOUR = re.compile(r"[\s:;,.]*(?P<sign>=|see|see\sunder|as)\s*(?P<which>prec|next|foll)\b\.?")
EQUAL = re.compile(rf"[\s:;,.]*(?:=|same\sas|identical\swith|the\ssame\sas)\s*(?P<to>{TARGET})", re.S)
INFLECTED = re.compile(rf"[\s:;,.]*\(?(?:(?:is|are)\s+(?:the\s+)?)?(?P<label>{CASE})(?:of|fr\.|"
                       rf"(?=\{{))\s*(?:\*?veti\b)?(?P<to>{TARGET})", re.S | re.I)
KINDS = (r"(?:(?:is|the|a|an|another|freq\.|frequent|frequently|occasional|occasionally|sometimes|often|rare|usual|only|metric|"
         r"metrical|poetical|‹poetical›|contracted|\(poetical\)|shortened|Vedic|dial\.|"
         r"diaeretic|enclitic|composition|adj\.|by-|probable|T\.|\(metrically\)|BB\.?|SS\.?|of|C\.?|prob\.)\s*)*")
SPELLING = re.compile(rf"[\s:;,.]*(?:at\s{REF}\s*|T\.\s)?(?:{KINDS}(?:spelling|spelt|spelled|v\.\s?l\.|vv\.\s?ll\.|variant|"
                      rf"variants|forms?|by-forms?|writing|abbreviation|metric)|stands|is\smetric(?:\sreading)?)\s*"
                      rf"(?:(?:at|in|with|BB|SS|together)\s*(?:at\s)?{REF}\s*)*(?:\(-˚\)\s)?(?:for|of|see)\s+(?:(?:T\.|the|"
                      rf"common|Pāli|form|Sk\.|above|usual)\s+)*(?P<to>{TARGET})", re.S)
WRONG = re.compile(rf"""(?:to\sbe\s(?:read|corr)|(?:should|must|may)\s[^.;]{{0,60}}?(?:be\sread|be\scorr|read\b|be\sreplaced)
    |(?:better|preferably|perhaps|probably|prob\.)\s(?:to\sbe\s)?read\b|\bfaulty\b|\bmisprint|\bmisreading|\bmisspelling
    |\bspurious|\bmistake|\berror\sfor|\bwrong\s(?:reading|spelling|by)|\bis\scorrupt|\bcorrupted|(?:^|{REF}
    |{REF}\s\(\w+\))\s*(?:read
    |v\.l\.)\s(?:as\s)?(?:\{{|[a-zāīū])|^\s*read\s|\bwrongly\b|\bdoubtful\sreading|\buncertain\sreading|\bto\sbe\staken\sas)""", re.X)


@dataclass
class Pointer:
    kind: str                                            # see, equal, inflected, spelling, misreading
    words: list[str] = field(default_factory=list)
    rest: str = ""
    label: str = ""


def words(text: str) -> list[str]:
    """The words of "{uju & ujuka}" or "āvuṇāti & āvuta^1^", with raised numbers as they stand."""
    text = re.sub(r"[{}]", " ", text)
    return [word.strip(" .,") for word in re.split(r"\s*(?:&|,|\band\b|\bor\b)\s*|\s+", text) if re.search(f"[{LETTER}]", word) and word not in ("under", "see")]


def targets(text: str, found: re.Match, known: Callable[[str], bool]) -> tuple[list[str], str]:
    """The words pointed to and the text behind them: "ukkaṇṭhi, i. e. longing" points to one word, "nigha^1^ and īgha" to two."""
    out, end = words(found["to"]), found.end("to")
    while (more := MORE.match(text, end)) and (more.group(1).startswith("{") or known(more.group(1)) and
                                               (re.search("[āīūŋñṇṭḍḷ]", more.group(1)) or len(more.group(1)) > 4) and more.group(1)[0] not in "-˚"
                                               or more.group(1).endswith("˚") and found["to"].endswith("˚")):
        out, end = out + words(more.group(1)), more.end()
    return out, text[end:]


def pointer(text: str, known: Callable[[str], bool]) -> Pointer | None:
    """What the beginning of an article points to; ``text`` is everything behind the heading, ``known`` tells headwords."""
    first = text[:600]
    if found := NEIGHBOUR.match(first):
        return Pointer("see" if found["sign"].startswith("see") else "equal", ["prec" if found["which"] == "prec" else "next"], text[found.end():])
    if found := SEE.match(first):
        return Pointer("see", *targets(text, found, known))
    if found := EQUAL.match(first):
        return Pointer("equal", *targets(text, found, known))
    if re.match(rf"[\s:;,.]*(?:(?:only|T\.\sreading|reading|v\.\s?l\.(?:\sB\.?B?)?|wrong|misprint|spurious)\s)*(?:at|in|"
                rf"for)\s{REF}|[\s:;,.]*(?:is|are|read|misprint|misreading|wrong\s(?:reading|spelling|by)|spurious|faulty)\b", first):
        opening = re.split(r"(?<!\bl)(?<!\bT)(?<!\bC)(?<!\bB)(?<!\bs)(?<!\bv)\.\s(?=[A-Z])", first)[0]
        if found := WRONG.search(opening):
            bold = re.findall(r"\{([^{}]+)\}", opening)
            after = re.search(rf"(?:read(?:\sas)?|corrected\s(?:in)?to|for|corr\.\sto)\s+({WORD})", opening[found.start():])
            return Pointer("misreading", words(bold[-1]) if bold else [after.group(1)] if after else [], text)
    if found := SPELLING.match(first):
        return Pointer("spelling", *targets(text, found, known))
    if found := INFLECTED.match(first):
        label = found["label"].strip()
        if not re.fullmatch(r"(?:[123]|f|m|n|N|nt|form|and|&|I|II|act|med)\.?", label):
            return Pointer("inflected", *targets(text, found, known), label)
    return None
