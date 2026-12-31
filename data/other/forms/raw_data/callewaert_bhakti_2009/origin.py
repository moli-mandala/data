"""Read the brackets after a headword: ``[बिसारना; S. वि-स्मृ]``, ``[P. kam-baxt]``, ``[see पातार]``.

An unlabelled Hindi word is the Khari Boli equivalent; letters name other languages. Nothing here is
inferred: a donor is reported only where the bracket plainly states one.
"""

from __future__ import annotations

import re
from unicodedata import normalize

from layout import BOLD, BOLD_END, ITAL, ITAL_END, SUB, SUB_END, SUP, SUP_END
from parse import DEVA

LANGUAGES = {"H": "Hindi", "Hin": "Hindi", "S": "Sanskrit", "P": "Persian", "A": "Arabic",
             "A.-P": "Arabo-Persian", "A./P": "Arabo-Persian", "T": "Turkish", "T.-P": "Turko-Persian",
             "U": "Urdu", "Raj. K": "Rajasthani", "Raj": "Rajasthani", "Pun": "Panjabi", "Br": "Braj",
             "Aw": "Awadhi", "Bhojp": "Bhojpuri", "Prā": "Prakrit", "Mar": "Marathi", "Guj": "Gujarati",
             "Bih": "Bihari", "Beng": "Bengali", "HSS": "Hindi"}
_LABEL = re.compile(r"(?<![\w.])(" + "|".join(sorted(map(re.escape, LANGUAGES), key=len, reverse=True))
                    + r")(?:\. ?|(?<=HSS) )(?=\S|$)")
WORD = rf"-?[{DEVA}]+(?:(?:-|\+| \+ ?)[{DEVA}]+)*"
# "[P. ḫudā, ḫudāy God]": language, first form, rest
DONOR = re.compile(rf"(?:(?:H\. )?{WORD}(?: {WORD})*,? )?(A\.-P|A\./P|T\.-P|P|A|T)\. ?{ITAL}([^{ITAL_END}]+)"
                   rf"((?:{ITAL_END}{SUP}w{SUP_END}{ITAL}[^{ITAL_END}]+)*){ITAL_END}(.*)$", re.S)
DONOR_LANGUAGE = {"A": "Ar", "P": "Pers", "A.-P": "Pers", "A./P": "Pers", "T": "Tr", "T.-P": "Pers"}
ABBREVIATIONS = [(re.compile(a), b) for a, b in (
    (r"\bMs\. var\.", "manuscript variant"), (r"(?<!manuscript )\bvar\.", "variant"), (r"\bMs\.", "manuscript"),
    (r"\bMss\.", "manuscripts"), (r"\bvt\.", "transitive"), (r"\bvi\.", "intransitive"), (r"\bf\.", "feminine"),
    (r"\bfem\.", "feminine"), (r"\bm\.", "masculine"), (r"\bpl\.", "plural"), (r"\badj\.", "adjective"),
    (r"\bpron\.", "pronoun"), (r"\bpr(?:es)?\. ?stem", "present stem"), (r"\bpres\. ?part\.", "present participle"),
    (r"\bpart\.", "participle"), (r"\binfin\.", "infinitive"), (r"\bobl\.", "oblique"), (r"\bloc\.", "locative"),
    (r"\bVoc\.", "vocative of"), (r"\bN\. of\b", "name of"), (r"\bsyn\.", "synonym"), (r"\bopp\.", "opposite"),
    (r"\babbrev\.", "abbreviation"), (r"\betym\.", "etymologically"), (r"\bacc\. to\b", "according to"),
    (r"\b(?:CFR|cfr?)\.", "cf."), (r"\besp\.", "especially"), (r"\blit\.", "literally"), (r"\bcont\.", "contextually "),
    (r"\bposs\.", "possibly"), (r"\bAr\.", "Arabic"), (r"\bRāj\.|\bRaj$", "Rajasthani"), (r"\bPunj\.", "Panjabi"),
    (r"\bPkt\.-Ap\.", "Prakrit-Apabhramsha"), (r"\bPkt\b", "Prakrit"), (r"\bDrav\.", "Dravidian"),
    (r"\bE\. ?H\.", "Eastern Hindi"), (r"\bE\.", "English"))]
REFERENCE = re.compile(r"[A-ZŚ][\w\-]+ ?:? ?1[89]\d\d|\bp\. ?\d|Padmāvata|Grantha|\bn\. ?\d|\bin AG \d|\bHSS\s*$")
SEE = re.compile(rf"(?<!\bto )\b(see(?: also| above| below| further)?|also)\b[, ]*(.*)$", re.S)
# Brackets also hold words that the author puts into a verse or a definition: "[the elephant]", "[sic]".
# One that speaks of the origin has a Hindi word or names a language.
ORIGIN = re.compile(rf"[{DEVA}<]|\b(?:Pkt|Drav|Turner|E\.|Sindhī?|Bhojpurī|R[aā]j|Punj|Ar)\b")
TARGET = re.compile(rf"(?:{SUP}(\d+){SUP_END} ?)?{SUB}?({WORD}-?){SUB_END}?(?: ?>+ ?{SUB}?({WORD}){SUB_END}?)?")


def visible(bracket: str) -> str:
    """The bracket as plain text."""
    return _clean(bracket)


def _parts(bracket: str) -> list[str]:
    out, depth, quoted, part = [], 0, False, ""
    for char in bracket:
        depth += (char == "(") - (char == ")")
        quoted = (quoted or char == "“") and char != "”"
        if char == ";" and depth <= 0 and not quoted:
            out.append(part)
            part = ""
        else:
            part += char
    return [p.strip() for p in (*out, part) if p.strip()]


def _clean(text: str) -> str:
    text = text.replace(f"{SUP}w{SUP_END}", "ʷ")
    # Arabic script is stored as shaped letters from left to right
    text = re.sub("[\ufb50-\ufdff\ufe70-\ufeff]+", lambda m: normalize("NFKC", m.group()[::-1]), text)
    text = re.sub(f"[{ITAL}{ITAL_END}{BOLD}{BOLD_END}{SUB}{SUB_END}{SUP}{SUP_END}]", "", text)
    text = re.sub(r"\bposs\.(?=\S)", "poss. ", text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def _expand(text: str) -> str:
    if text.endswith(")") and text.count(")") > text.count("("):          # "P. safedī)]"
        text = text[:-1]
    text = _LABEL.sub(lambda m: LANGUAGES[m.group(1)] + " ", text)
    for short, full in ABBREVIATIONS:
        text = short.sub(full, text)
    if re.match(rf"\(?{WORD}", text):
        text = "Khari Boli " + text
    text = re.sub(r"^< ?", "from ", text)
    return re.sub(r"\s+", " ", text).strip(" ,")


def read(brackets: list[str]) -> dict:
    """{"text": …, "words": Hindi equivalents, "sanskrit": …, "donors": [...], "see": [...], "also": [...]}"""
    texts: list[str] = []
    words: list[str] = []
    sanskrit: list[str] = []
    donors: list[dict] = []
    links: dict[str, list] = {"see": [], "also": []}
    brackets = [b for b in brackets if ORIGIN.search(_clean(b)) or _LABEL.search(_clean(b))]
    for part in (p for b in brackets for p in _parts(b)):
        if REFERENCE.search(_clean(part)):                    # a scholar's note; keep the word it proposes
            tail = re.search(rf": ({WORD}[^:]*)$", part)
            if not tail or "see" in part[:4] and "HSS" not in part:
                part = tail.group(1) if tail else ""
            else:
                part = tail.group(1)
        if not part or part in ("?", "my translation") or re.fullmatch(r"q\. ?v\.", part):
            continue
        part = re.sub(rf"^\d+: (?={WORD})", "", part)          # the end of "Ādi-Grantha, p. 1162;1: प्रीति"
        looked_up = re.sub(r"^see HSS ", "HSS ", part)
        match = SEE.search(looked_up)
        if match and not re.match(r"also (?:[A-Z]|son)", match.group()):
            kind = "see" if match.group(1) == "see" else "also"
            if match.group(1) != "also" or not re.search(f"[{ITAL}]", match.group(2)):
                for number, word, inner in TARGET.findall(match.group(2)):
                    links[kind].append([word, number, inner])
            if kind == "also" and links["see"]:               # "[see समधी; also लमधी]": "see also"
                looked_up = looked_up[:match.start()].strip(" ,")
            elif match.group(1) == "also":                    # "also रहट" is a further equivalent
                looked_up = looked_up.replace("also ", "", 1) if match.start() == 0 else looked_up
            else:
                looked_up = looked_up[:match.start()].strip(" ,")
        elif re.search(r"q\.,? ?v\.", looked_up):
            looked_up = re.sub(r",? ?q\.,? ?v\.", "", looked_up)
            for number, word, inner in TARGET.findall(looked_up):
                links["see"].append([word, number, inner])
        if not looked_up:
            continue
        joined = re.sub(rf"{ITAL_END}([-–]){ITAL}", r"\1", looked_up)      # italics that stop inside the word
        joined = re.sub(rf"{ITAL_END}(ʾ|[a-z]+)", rf"\1{ITAL_END}", joined).replace("–", "-")
        donor = DONOR.fullmatch(joined)
        if donor and "+" not in looked_up and not re.search(r"^\s*(?:[-+?]|and\b|or\b|\()", donor.group(4).replace("(pl", "")) \
                and "?" not in donor.group(4):
            form = _clean(re.split(r"[,;:]", donor.group(2) + donor.group(3).replace(f"{SUP}w{SUP_END}", "ʷ"))[0])
            form = form.split("/")[0].strip() + (")" if form.count("(") > form.count(")") else "")
            meaning = _clean(re.sub(rf"^[,/]?\s*(?:esp\. )?{ITAL}[^{ITAL_END}]*{ITAL_END}", "", donor.group(4)))
            meaning = re.sub(r"^(?:adj\.|(?:pres\. ?)?part\.) ?", "", re.sub(r" ?\([^()]*\)", "", meaning)).strip(" ,:/)")
            meaning = re.sub(r"^“([^“”]*?) ?”$", r"\1", meaning).replace("lit.", "literally").replace("esp.", "especially")
            if re.search(rf"[<>:{DEVA}]|\b[A-Z]\.|\bpl\b|\bpr\b", meaning) or len(meaning.split()) > 8:
                meaning = ""
            if form.strip("-") == form and re.search(r"\w", form):          # else only a prefix or suffix
                donors.append({"language": DONOR_LANGUAGE[donor.group(1)], "form": form, "gloss": meaning})
        for match in re.finditer(rf"(?:([A-Z][\w.\-]*)\. )?(?:<\s*)?({WORD})", _clean(looked_up)):
            (sanskrit if match.group(1) == "S" else words).append(match.group(2))
        text = _expand(_clean(looked_up))
        commentary = "“…”" in text or len(text.split()) >= 10 and not re.search(f"[{DEVA}]", text) \
            and not _LABEL.search(_clean(looked_up))
        if text and text != "from ?" and not commentary and re.search(rf"[{DEVA}]|[^\W\d]{{2}}", text) \
                and not re.match(r"\d+: ", text):
            texts.append(text)
    text = re.sub(r"(?<=Khari Boli )([^;]*)((?:; Khari Boli [^;]*)+)",
                  lambda m: m.group(1) + m.group(2).replace("; Khari Boli ", ", "), "; ".join(dict.fromkeys(texts)))
    out = {"text": text, "words": words, "sanskrit": sanskrit, "donors": donors}
    return {k: v for k, v in (out | links).items() if v}
