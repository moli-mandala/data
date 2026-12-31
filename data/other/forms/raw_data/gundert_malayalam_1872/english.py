"""Gundert's English: his abbreviations written out, before and after the labels are read."""

from __future__ import annotations

import re

PLANTS = r"plants?|roots?|lea(?:f|ves)|herbs?|trees?|shrubs?|creepers?|moon-plant|drugs?|barks?|seeds?|fruits?|powders?|oil|grass|wood|stuff|substance|earth|gum|resin|flower|bulb|salt|stone|nut|bean|parasite|parts?|ingredient|spice|kind|mineral"
ADJECTIVES = [(re.compile(pattern), right) for pattern, right in (
    (rf"\b[Mm]ed\. (?=(?:{PLANTS})\b)", "medicinal "),
    (r"\b[Mm]ed\. (?=(?:treatment|treatises?|science|works?|books?|preparation|term|practice|man|use|advice|name)\b)", "medical "),
    (r"\bused in med\.", "used in medicine"), (r"\bused med\.", "used medicinally"),
    (r"\b(a|as) med\. (?=(?:in|against|for)\b)", r"\1 medicine "), (r"\b[Mm]ed\. (?=(?:in|against|for|to)\b)", "medicinal "),
    (r"\bgramm?\. (?=(?:gender|number|rule|term|treatise|case|work|rules|analysis)\b)", "grammatical "),
    (r"\bmath\. (?=[a-z])", "mathematical "),
    (r"\bastrol\. (?=(?:term|treatise|works?|computation|terms|books?|sign)\b)", "astrological "),
    (r"\bastr\. (?=(?:term|treatise|works?|computation|terms|books?|tables?)\b)", "astronomical "),
    (r"\bhuntg\. (?=(?:name|expression|term)\b)", "hunting "),
    (r"\bhon\. (?=(?:address|pronoun|title|assent|expressions?|name|term|plur|Nominative|form|appellation)\b)", "honorific "),
    (r"\bjud\. (?=(?:term|expression)\b)", "legal "), (r"\bphil\. (?=(?:term|treatise)\b)", "philosophical "),
    (r"\bmyth\. (?=[a-z])", "mythical "), (r"\bKinds\b", "kinds"),
    (r"\bNo\. (?=of\b)", "north "), (r"\bSo\. (?=of\b)", "south "), (r"\bNo\. Mal\.", "North Malabar"), (r"\bSo\. Mal\.", "South Malabar"), (r"\bSo\. Canara\b", "South Canara"),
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
    (r"\bpct\b\.?(?=\W|$)", "per cent"), (r"\bA\.? ?(?=1[0-8]\d\d\b)", "A.D. "), (r"\bN\. ?pr\.? of\b", "name of"),
    (r"\b(?:in the |of the )?S\. ?E\.(?=\W|$)|\bSE\.(?=\W|$)", "southeast"), (r"\bSW\.(?=\W|$)", "southwest"), (r"\bNE\.(?=\W|$)", "northeast"), (r"\bNW\.(?=\W|$)", "northwest"),
    (r"\blit\. ", "literally "), (r"\bopp\. (?=[A-Za-z])", "opposed to "), (r"\bgen\. (?=[a-z(])", "generally "), (r"\bsimpl\. ", ""), (r"\bhonorif\.(?=\W|$)", "honorifically"),
    (r"\b[Ii]nterj\.(?=\W|$)", "interjection:"), (r"\bfem\.(?=\W|$)", "feminine"), (r"\bneutr?\.(?=\W|$)", "neuter"), (r"\bmasc\.(?=\W|$)", "masculine"), (r"\bpers\. (?=[a-z])", "personal "),
    (r"\((?:[Aa]rch)\.\)", "(architecture)"), (r"\(carp\.\)", "(carpentry)"), (r"\(script\.\)", "(Scripture)"), (r"\(eccl\.\)", "(ecclesiastical)"), (r"\(myth\.\)", "(mythical)"), (r"\((?:hunt|huntg)\.\)", "(hunting)"),
    (r"\(arith\.\)", "(arithmetic)"), (r"\(math\.\)", "(mathematics)"), (r"\(omin\.\)", "(ominous)"), (r"\((?:gram|gramm)\.\)", "(grammar)"), (r"\(temp\.\)", "(in time)"), (r"\((?:loc|local)\.?\)", "(in place)"), (r"\(obj\.\)", "(objective)"), (r"\(subj\.\)", "(subjective)"),
    (r"\b[Ss]uperl\. of\b", "superlative of"), (r"\bcompr?\. of\b", "comparative of"), (r"\bpurgat\.", "purgative"), (r"\b(?:Rh|Buch|Jerd|Ainsl|Plin|B|D|Rottl|Fra Paol|fra\. paol|Roxb|Linn|L)\.(?=\s*\))", ""),
    (r"\bacc\. to\b", "according to"), (r"\badj\. (?=noun)", "adjectival "), (r"\bemph\.(?=\W|$)", "emphatic"), (r"\bTrav\.(?=\W|$)", "Travancore"), (r"\bCann\.(?=\W|$)", "Cannanore"), (r"\bCochi\b", "Cochin"), (r"\bKaḍatt\b\.?(?=\W|$)", "Kaḍattuvanāḍu"),
    (r"(?<=[\w)]) for instance\b", ", for instance"),
    (r"\s*&\s*", " and "), (r"\s+[—–]\s+(?=[A-Za-z(])", "; "), (r"[.,;]\s*;", ";"),
    (r"\bin [Aa]rithm\b\.?", "in arithmetic"), (r"(?<=[a-z])-(or|and) (?=[a-z]+-)", r"- \1 "),
    (r"\(\s+", "("), (r"[\s,;]+\)", ")"), (r"(?<=\d)((?:st|nd|rd|th)?)\s?[—–]\s?(?=\d)", r"\1–"),
)]


def adjectives(text: str) -> str:
    """Write out the subject labels that belong to the next word: ``a med. plant``, ``gram. number``."""
    for pattern, right in ADJECTIVES:
        text = pattern.sub(right, text)
    return text


def expand(text: str) -> str:
    """Write out the abbreviations of a meaning."""
    if re.match(r"[Aa]\. ", text):                         # ``a. creeper`` typed for ``a creeper``, or the first of a. … b. …
        text = text[3:] if re.search(r"\bb\.\)? ", text) or re.match(r"[Aa]\. (?:adj\.|adv\.|to |an? |the |in |with)", text) else "a " + text[3:]
        text = re.sub(r"[\s,;.]*\b[bcde]\.\)? ", "; ", text)
    text = re.sub(r"(?:^|(?<=\s))a\.\) ?(?=.*\bb\.\) )", "", text)
    text = re.sub(r"[\s,;.]*(?<=[\s,;.])[bcde]\.\) ", "; ", text)
    for pattern, right in SPELT:
        text = pattern.sub(right, text)
    return re.sub(r"\s+", " ", text)
