"""Printed grammatical labels as canonical Jambu tags."""
from __future__ import annotations

import re

# a printed label, but not one that says what another word is to this one (``sg. dat. of ‹x›``)
LABEL = re.compile(
    r"(?:\?\s*)?(?![mfn]\.\s?c\.)(?:"
    r"(?:[123]\s)?(?:perf|freq|conj|pres|fut|past|indef|verbal|poss|impve|adverbial|adv)(?:\.\s*|\s+)part\b\.?(?:\s+(?:pass|act|intr|tr|caus)\b\.?)?"
    r"|(?:perf|fut)\.\s+(?:pass\.(?:\s+part\b\.?)?|p\.\s?p\b\.?)|ben\.\s+(?:sg|pl)\.(?:\s[123]\b)?"
    r"|n\.\s?ag\b\.?|c\.\s?g\.|com\. gen\.|conjnct\.|conj [123]\b|conj[.,:]\s?(?:[1234](?:\s*(?:or|and|,)\s*[123])*\b\.?)?"
    r"|(?:s\.\s?)?(?:m|f|n)\.(?:\s?pl\.)?(?:\s?inf\b\.?)?|pl\.(?:\s?inf\.)?|s(?:in)?g\.|adjj?\b\.?|advv?\.|card\.|ord\.|inf\.|(?:collective )?(?:numeral\b|num\.)|dem\.|inter\.|impve\.(?:\s(?:sg|pl)\.)?(?:\s[123]\b)?"
    r"|(?:indef|rel|dem|interrog)\. ad[jv]\.|(?:(?:(?:rel|dem|indef|interrog|pers|poss|refl)\.|possessive|demonstrative|relative|interrogative) )?pron\.(?:\s?(?:adj|adv|suff|pers|poss|rel|dem|interrog|indef|refl)\.)*|interj\.|postp?os\.|prep\.|subst\.|onomat\."
    r"|(?:[123]\.?\s?)?p\.\s?p\.|(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\.(?:-(?:dat|acc|abl)\.)?(?! of\b(?! wh(?:om|ich)\b))|irr(?:eg)?\.|(?:in)?an\.(?=[\s,;)])"
    r"|\?\s?(?:spelling|gend(?:er\b|\.))(?: and (?:spelling|gend(?:er\b|\.)))?"
    r"|suff\.|pref\.|suffix\b|prefix\b|emph\.|impers\.|enclitic\b|dim\.|dimin\.|pass\.|caus\.|neg\.|verb\b|vb\. subst\.|vb\.|v\.\s?(?:tr|intr)\.|id\.)"
    r"(?!,? (?:and (?:[a-z]+\. )+)?(?:of|for) (?:(?:-{0,2}\s*)?‹|the (?:preceding|foregoing|following|next)\b(?! world)))"
)
LABEL_TAGS = {
    "adj": "adj", "adv": "adv", "subst": "noun", "s": "noun", "pron": "pron", "card": "num", "numeral": "num", "num": "num", "collective": "collective", "ord": "ord",
    "interj": "interj", "conjnct": "conj", "prep": "prep", "postpos": "postp", "postop": "postp", "suff": "suffix",
    "suffix": "suffix", "pref": "prefix", "prefix": "prefix", "enclitic": "clitic", "onomat": "onomatopoeia",
    "emph": "emph", "dim": "diminutive", "dimin": "diminutive", "impers": "impersonal", "pass": "pass", "caus": "caus",
    "neg": "neg", "inan": "inanimate", "an": "animate", "indef": "indef", "dem": "demonstrative", "rel": "relative",
    "poss": "poss", "refl": "refl", "interrog": "interr", "inter": "interr", "pers": "personal", "verb": "verb", "vb": "verb",
    "nom": "nom", "acc": "acc", "dat": "dat", "ag": "erg", "abl": "abl", "gen": "gen", "voc": "voc", "loc": "loc",
    "instr": "instr", "obl": "obl", "possessive": "poss", "demonstrative": "demonstrative", "relative": "relative", "interrogative": "interr", "sg": "sg", "sing": "sg", "pl": "pl", "plur": "pl", "impve": "impv", "fut": "fut",
    "pres": "pres", "aor": "aor", "ben": "opt", "past": "pret", "cond": "conditional", "pol": "polite",
}
NUMBER_AND_CASE = frozenset("sg sing pl plur nom acc dat ag abl gen voc loc instr obl".split())
REGISTER = {"poet": "poetic", "vill": "dialectal", "village": "dialectal", "obs": "archaic", "vulg": "vulgar", "obsc": "vulgar"}


def person(label: str) -> str:
    """The digit in ``impve. sg. 2`` and ``3 sg. fut.``, or an empty string."""
    found = re.search(r"\b(?:sing|sg|plur|pl)\.\s?([123])\b(?!\s?p\.)|\b([123])(?:st|nd|rd)?\s(?:sing|sg|plur|pl)\.", label)
    return (found[1] or found[2]) if found else ""


def grammar(labels: list[str]) -> tuple[list[str], list[str]]:
    """Canonical tags for the printed labels, and the labels that have none."""
    tags: list[str] = []
    left: list[str] = []
    gender: set[str] = set()
    other = any(re.search(r"\b(?:adjj?|pron|ord|card|num|numeral|past)\b|p\.\s?p\b|\bpart\b", x) for x in labels)      # its gender makes no noun of it
    for label in labels:
        value = re.sub(r"\s+", " ", label).strip(" .,")
        doubted = value.startswith("?")
        value = value.lstrip("? ")
        if doubted and re.match(r"(?:spelling|gend)", value):
            left.append(label)
            continue
        if value == "id" or re.fullmatch(r"m\.\s?c", value):       # m.c.: for the sake of the metre
            continue
        if value == "vb. subst":                              # to be
            tags += ["verb", "copula"]
            continue
        verb = re.fullmatch(r"conj\b\W*(.*)", value)
        if verb and not verb[1].startswith("part"):
            tags += ["verb"] + [f"Kashmiri-verb-class-{n}" for n in re.findall(r"[123]", verb[1]) if not doubted]
            left += [label] if "4" in verb[1] else []              # there are three conjugations; p. 886 prints 4
            continue
        part = re.fullmatch(r"(?:([123])\s?)?(perf|freq|conj|pres|fut|past|indef|verbal|poss|impve|adverbial|adv)\.?\s*part\.?(?:\s(pass|act|intr|tr|caus)\.?)?"
                            r"|(fut|perf)\.\s+(?:(pass)\.?(?:\s+part)?|p\.\s?p)", value)
        if part:
            kind = part[2] or part[4]
            tags += {"perf": ["perfect", "participle"], "conj": ["conjunctive-participle"], "freq": ["participle", "reduplicated"],
                     "pres": ["pres", "participle"], "fut": ["fut", "participle"], "past": ["pp"]}.get(kind, ["participle"])
            tags += ["pass"] if "pass" in (part[3], part[5]) or re.search(r"p\.\s?p", value) else []      # fut. p.p.: fit to be done
            continue
        if re.fullmatch(r"(?:[123]\.?\s?)?p\.\s?p", value):
            tags.append("pp")
            continue
        if re.fullmatch(r"n\.\s?ag", value):
            tags.append("noun")
            left.append(label)
            continue
        if re.search(r"\binf\b", value):
            tags += ["verb"] + (["pl"] if re.search(r"\bpl\b", value) else [])
            continue
        if re.search(r"\bc\.\s?g$|^com\. gen$", value):       # of common gender; also ``adj. c.g.``
            gender |= {"m", "f"}
            value = re.sub(r"\s*\bc\.\s?g$|^com\. gen$", "", value)
        for word in re.findall(r"[^\W\d_]+", value):
            if word in ("m", "f", "masc", "fem", "n"):
                if not doubted:
                    gender.add(word[0])
                if "noun" not in tags and not other:
                    tags.append("noun")
            elif word in REGISTER:
                tags.append(REGISTER[word])
            elif doubted and word in NUMBER_AND_CASE:         # m. (? dat.)
                continue
            elif word in LABEL_TAGS:
                tags.append(LABEL_TAGS[word] if word not in ("sg", "sing", "pl", "plur") else person(value) + LABEL_TAGS[word])
            else:
                left.append(label)
    if gender:
        tags.append("mf" if gender >= {"m", "f"} else "".join(sorted(gender))[:1])
    return list(dict.fromkeys(tags)), left


def relation_tags(what: str) -> tuple[list[str], str]:
    """Tags for "sg. dat. of", "poet. for", "caus. of" …, and whether it names a derived word or a form."""
    agent = re.search(r"\bn\.\s?ag\b\.?", what)                 # n.ag., contr. of: a noun, not the agent case
    what = what.replace(agent[0], "") if agent else what
    tags, _ = grammar([m[0] for m in LABEL.finditer(re.sub(r"\b(?:of|for|form|by-form)\b", "", what))] if re.search(r"p\. ?p\.|part\.", what) else
                      [x + "." for x in re.findall(r"\b(?:sg|pl|nom|acc|dat|ag|abl|gen|voc|loc|instr|obl|m|f|fem|masc|emph|caus|dim|impve|fut|pres|an|inan)\b", what)])
    tags = [person(what) + t if t in ("sg", "pl") else t for t in tags if t != "noun"]
    if re.search(r"\bpoet", what):
        tags.append("poetic")
    if re.search(r"\bvill", what):
        tags.append("dialectal")
    if re.search(r"\bvulg", what):
        tags.append("vulgar")
    if re.search(r"\b(?:old|older|obs)\b", what):
        tags.append("archaic")
    if "causal" in what and "caus" not in tags:
        tags.append("caus")
    return tags, "derived" if re.search(r"\b(?:caus|causal|dim|abs\. n)\b", what) else "form"
