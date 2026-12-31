"""Gundert's English: his abbreviations written out, before and after the labels are read."""

from __future__ import annotations

import re

PLANTS = r"plants?|roots?|lea(?:f|ves)|herbs?|trees?|shrubs?|creepers?|moon-plant|drugs?|barks?|seeds?|fruits?|powders?|oil|grass|wood|stuff|substance|earth|gum|resin|flower|bulb|salt|stone|nut|bean|parasite|parts?|ingredient|spice"
ADJECTIVES = [(re.compile(pattern), right) for pattern, right in (
    (rf"\b[Mm]ed\. (?=(?:{PLANTS})\b)", "medicinal "),
    (r"\b[Mm]ed\. (?=(?:treatment|treatises?|science|works?|books?|preparation|term|practice|man|use|advice|name)\b)", "medical "),
    (r"\bused in med\.", "used in medicine"), (r"\bused med\.", "used medicinally"),
    (r"\bgramm?\. (?=(?:gender|number|rule|term|treatise|case|work|rules|analysis)\b)", "grammatical "),
    (r"\bmath\. (?=[a-z])", "mathematical "),
    (r"\bastrol\. (?=(?:term|treatise|works?|computation|terms|books?|sign)\b)", "astrological "),
    (r"\bastr\. (?=(?:term|treatise|works?|computation|terms|books?|tables?)\b)", "astronomical "),
    (r"\bhuntg\. (?=(?:name|expression|term)\b)", "hunting "),
    (r"\bhon\. (?=(?:address|pronoun|title|assent|expressions?|name|term|plur|Nominative|form|appellation)\b)", "honorific "),
    (r"\bjud\. (?=(?:term|expression)\b)", "legal "), (r"\bphil\. (?=(?:term|treatise)\b)", "philosophical "),
    (r"\bmyth\. (?=[a-z])", "mythical "), (r"\bKinds\b", "kinds"),
)]
SPELT = [(re.compile(pattern), right) for pattern, right in (
    (r"\bf\. ?i\.?(?=\W|$)", "for instance"), (r"\bi\. ?e\.?(?=\W|$)", "that is"), (r"\bviz\.?(?=\W|$)", "namely"), (r"\besp\.?(?=\W|$)", "especially"),
    (r"\b[Pp]rh\.?(?=\W|$)|\b[Pp]erh\.?(?=\W|$)", "perhaps"), (r"\b[Pp]rob\.?(?=\W|$)", "probably"), (r"\borig\.?(?=\W|$)", "originally"),
    (r"&c\.?", "etc."), (r"\betc\b\.?", "etc."), (r"\bchfly\b", "chiefly"), (r"\bopp\.? to\b", "opposed to"), (r"\bal\. ", "or "), (r"\bthro'?(?=\W|$)", "through"),
    (r"\bN\. Malabar", "North Malabar"), (r"\bS\. Malabar", "South Malabar"), (r"\bS\. ?E\. (?=of|wind|corner|monsoon)", "southeast "), (r"\bN\. ?E\. (?=of|wind|corner|monsoon)", "northeast "),
    (r"\bS\. ?W\. (?=of|wind|corner|monsoon)", "southwest "), (r"\bN\. ?W\. (?=of|wind|corner|monsoon)", "northwest "), (r"\bN\. (?=of|wind|side|end)", "north "), (r"\bS\. (?=of|wind|side|end)", "south "),
    (r"\bE\. (?=of|wind|side)", "east "), (r"\bW\. (?=of|wind|side)", "west "),
    (r"\bRom\. Cath(?:olics?)?\.?(?=\W|$)", "Roman Catholic"), (r"\bGovt\.?(?=\W|$)", "Government"), (r"\bmembr\.", "membrum"), (r"\bRs\. ?(\d+)", r"\1 rupees"),
    (r"\bin [Cc]pds?\.?(?=\W|$)|\bin [Cc]omp(?:ds?|os)?\.?(?=\W|$)", "in compounds"), (r"\bin [Cc]omp\.", "in compounds"), (r"\bauxV\.?", "auxiliary verb"),
    (r"\bin T\.(?=\W|$)", "in Tamil"), (r"\bin C\.(?=\W|$)", "in Kannada"), (r"\bin S\.(?=\W|$)", "in Sanskrit"), (r"\bin Te\.(?=\W|$)", "in Telugu"),
    (r"\b[Ii]nterj\. (?=of\b)", "interjection "), (r"\b[Ii]mit\. (?=of\b|sounds?\b)", "imitative "), (r"\bmedic\. (?=[a-z])", "medicinal "),
    (r"\bthe No\.(?=\W|$)", "the north"), (r"\bthe So\.(?=\W|$)", "the south"), (r"\bbef\. ", "before "), (r"\balph(?:ab)?\. ", "alphabetical "),
    (r"\bdict\.(?=\W|$)", "dictionary"), (r"\bobl\. (?=c)", "oblique "), (r"\bcases? ?alike\b", "case alike"), (r"\bindef\. ", "indefinite "), (r"\bdef\. (?=art)", "definite "),
    (r"\bart\.(?=\W|$)", "article"), (r"\bnum\.(?=\W|$)", "numeral"), (r"\bpron\.(?=\W|$)", "pronoun"), (r"\binterr\. ", "interrogative "), (r"\brel\. ", "relative "),
    (r"\bneg\. (?=of|[a-z])", "negative "), (r"\bdisj\. ", "disjunctive "), (r"\bsing\.(?=\W|$)", "singular"), (r"\bplur?\.(?=\W|$)", "plural"),
    (r"\b(?:Jan)\.(?=\W|$)", "January"), (r"\bFebr?\.(?=\W|$)", "February"), (r"\bApr\.(?=\W|$)", "April"), (r"\bAug\.(?=\W|$)", "August"), (r"\bSept\.(?=\W|$)", "September"),
    (r"\bOct\b\.?(?=\W|$)", "October"), (r"\bNov\.(?=\W|$)", "November"), (r"\bDec\.(?=\W|$)", "December"),
    (r"\bChrist\.(?=[\s)])", "Christian"), (r"\bMuh(?:am?m?)?\.(?=\W|$)", "Muhammadan"), (r"\bMuhammedan", "Muhammadan"), (r"\bRup\.(?=\W|$)", "rupee"),
    (r"\bpct\.(?=\W|$)", "per cent"), (r"\bA\.? ?(?=1[0-8]\d\d\b)", "A.D. "), (r"\bN\. ?pr\.? of\b", "name of"),
    (r"\s*&\s*", " and "), (r"\s+[—–]\s+(?=[A-Za-z(])", "; "), (r"[.,;]\s*;", ";"),
)]


def adjectives(text: str) -> str:
    """Write out the subject labels that belong to the next word: ``a med. plant``, ``gram. number``."""
    for pattern, right in ADJECTIVES:
        text = pattern.sub(right, text)
    return text


def expand(text: str) -> str:
    """Write out the abbreviations of a meaning."""
    for pattern, right in SPELT:
        text = pattern.sub(right, text)
    return re.sub(r"\s+", " ", text)
