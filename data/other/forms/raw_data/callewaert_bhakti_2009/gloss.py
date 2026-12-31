"""Turn the text of a sense into grammatical labels and a short definition.

The dictionary often continues a definition with commentary (mythology, editors' notes, references).
Only the definition is kept: remarks in parentheses that refer to other places or run long are left
out, and so is everything after the first complete sentence.
"""

from __future__ import annotations

import re

from layout import BOLD, BOLD_END, ITAL, ITAL_END, SUP, SUP_END
from parse import DEVA, WORKS
from roman import romanise

# label as printed (without its final full stop) -> canonical tags
LABELS = {
    "adj": "adj", "ad": "adj", "adv": "adv", "neg. adv": "adv neg", "rel. adv": "adv relative",
    "vt": "verb tr", "v.t": "verb tr", "vi": "verb intr", "v.i": "verb intr", "f": "noun f",
    "m": "noun m", "n": "noun", "(f": "f", "(m": "m", "(f., m": "m f", "(m., f": "m f", "(pl": "pl",
    "pl": "pl", "f. pl": "noun f pl", "m. pl": "noun m pl", "pron": "pron", "interj": "interj",
    "excl": "interj", "conj": "conj", "ppn": "postp", "postp": "postp", "prep": "prep",
    "pref": "prefix", "suff": "suffix", "suffix": "suffix", "encl": "clitic", "enc": "clitic",
    "onom": "onomatopoeia", "inter. pron": "interr pron", "intr. pron": "interr pron",
    "rel. pron": "relative pron", "indef. pron": "indef pron", "indef": "indef pron",
    "poss. pron": "poss pron", "obl": "obl", "obl. base": "obl", "sg. obl. base": "obl",
    "hon. part": "part", "voc. part": "part", "part": "part", "myth": "", "mythol": "",
    "formant": "prefix", "(vt)": "verb tr", "(f)": "f", "poses. pron": "poss pron", "posses. pron": "poss pron",
    "rel. adj": "adj relative", "pers. pron": "pron",
}
_LABEL = re.compile(r"(" + "|".join(sorted((re.escape(k) for k in LABELS), key=len, reverse=True))
                    + r")(?:\.\)|\.,|\.;|\.:|\.(?=[ a-z(]|$)|,(?= )|(?= to\b)|(?<=\))(?= ))\s*[;,:]?\s*"
                    r"(?:(?:and|or) (?=[a-z]+\. |(?:adj|adv|v[ti]|[fmn])\.?$))?")
_INLINE = r"(?:m|f|n|adj|adv|ppn|pron|conj|interj|vt|vi)\."
EXPANSIONS = [(re.compile(a), b) for a, b in (
    (r"\bN\. (?:of|for)\b", "name of"), (r"\bN\. given\b", "name given"), (r"\bN\.-W\.", "north-west"),
    (r"\bN (?=Indian?\b)", "North "), (r"\bN\. (?=\w)", "name of "), (r"\bpartic\.", "particular"),
    (r"\bspecif\.|\bspec\.", "specifically"), (r"\bsthg\b\.?", "something"), (r"\busu\.", "usually"),
    (r"\besp\.", "especially"), (r"\bdimin\. (?:for|of)\b", "diminutive of"),
    (r"\bfig\.", "(figuratively)"), (r"\blit\.", "(literally)"), (r"\bmetaph\.", "(metaphorically)"),
    (r"\bpej\.", "(pejoratively)"), (r"\btransf\.", "(by extension)"), (r"\bphilos\.", "(in philosophy)"),
    (r"\bsymb\.", "symbolically"), (r"\bposs\.", "possibly"), (r"\bviz\.", "namely"),
    (r"\bdef\.", "definite"), (r"\borig\.", "originally"), (r"\bmyth(?:ol)?\.", "mythical"),
    (r"\bhon\.", "honorific"), (r"\bcomp\.", "compounds"), (r"\bref\.", "reference"),
    (r"\bonomat\.", "onomatopoeic"), (r"\bironic\.", "(ironically)"), (r"\bastron\.", "(in astronomy)"),
    (r"\bprob\.", "probably"), (r"\bpoet\.", "(poetic)"), (r"\bayur\.", "(in ayurveda)"),
    (r"\bincl\.", "including"), (r"\bDt\.", "District"), (r"\bcont\.", "(contextually)"), (r"\bsyn\. (?:for|of) ", ""))]
CONTEXT = re.compile(r"\(?\bcont\.\s*|\bCont\.\s*")
VERSE = re.compile(r"\(?u\. ?v\.\)?:?\s*")          # ulaṭabāṃsī, Kabīr's deliberately inverted language
# a remark that belongs to the commentary and not to the definition
REFERENCE = re.compile(
    rf"[{DEVA}~“”]|\b[Ss]ee\b|\b[Aa]lso\b|q\. ?v\.|\bcf[r.]?\b|\bpp?\. ?\d|\b1[5-9]\d\d\b|\b20\d\d\b|\bgloss"
    rf"|\bcomment|\bn\. ?\d|\b[HSPAT]\. |\bRaj\. |\bvar\b|\^\d|\?|\bstands for\b|\bliterally\b"
    rf"|\b(?:{'|'.join(WORKS)}) ?\d|\d;\d")
REMARK = re.compile(r"\s*(?:as|seen as|like|because|being|compared|according|consider|allud|i\. ?e\b|it is|may|refer"
                    r"|the \w+ (?:is|are)|this|these|who|which|where|when|while|[A-Z]\w+ (?:is|are|was|has)\b)")
# "(1121 in T)", "3 in P", "31 inT": how often the word occurs in one text
COUNTS = re.compile(r"\(?(?:\+ |\band |\bof which )?\d[\d.,]* in ?(?:the )?[A-ZĀ][^;()]*\)?")
TRAILING_COUNT = re.compile(r"(?<!\bor)(?<!\bto)(?<!\d) \d[\d,.]*$")
# a clause of commentary that lost its beginning to a bracket or a citation
CLAUSE = re.compile(r"(?:is|are|was|were|has|had|it|she|he|they|we|I|which|that|where|when|while|but|because|after"
                    r"|during|if|thus|hence|refers?|contained|alludes|whose|who|whom|also|so that|translated"
                    r"|(?:from|in|by|to|of|on|with|for) (?:which|whom|whose))\b(?:\s+\S+){4,}", re.I)
_WORD = rf"[{DEVA}]+(?:-[{DEVA}]+)*"
SENTENCE_END = re.compile(r"\.\s+(?=[A-Z“‘])")
ABBREVIATED = re.compile(r"(?:^|[\s.(\-;])(?:[A-Za-z]|etc|cont|myth(?:ol)?|esp|usu|fig|lit|metaph|viz|specif|spec|poss|prob|orig|hon|"
                         + "|".join(sorted({re.escape(w) for k in LABELS for w in re.split(r"[ .(),]+", k) if w})) + r")$")
NAME = re.compile(r"[A-Z]|(?:yojana|kalpa-taru|brahmarandhra|maya)$")
LONGEST_REMARK = 9                                  # words
# abbreviations inside a remark; a remark that consists of nothing else says nothing
SHORT = [(re.compile(a), b) for a, b in (
    (r"\busu\.", "usually"), (r"\besp\.", "especially"), (r"\bcont\.", "contextually"), (r"\bfig\.", "figuratively"),
    (r"\bspecif\.", "specifically"), (r"\bN\.", "name"), (r"\bposs\.", "possibly"), (r"\borig\.", "originally"),
    (r"\bpartic\.", "particular"), (r"\bincl\.", "including"), (r"\bsymb\.", "symbolically"),
    (r"\bvt\.,? ?", "transitive: "), (r"\bvi\.,? ?", "intransitive: "))]
EMPTY = re.compile(r"(?:(?:^|[,;]? )(?:usually|especially|contextually|figuratively|specifically|possibly|originally"
                   r"|symbolically|cont|usu|espec|esp|myth(?:ol)?|or|and|also|adj|adv|f|m|pl|v[ti]|(?:in)?transitive|name))+$")
# "ppn. (marker of an oblique case)", "(one who speaks)": here the remark is the definition
ONLY_REMARK = re.compile(r"\s*((?:ppn|postp|part|interj|conj|pron|pref|suff)\. ?)?\(((?(1)|one who )[^()]+)\)[\s.]*")
COMPOUND_REMARK = re.compile(r"\s*\(((?!as (?:a symbol|a metaphor|part|of)\b)(?!(?:\S+ ){12})(?:as (?:a|an|the)?|the|with|[A-Z]\w+|\w+ and) ?[^();,]+)(?:[;,] see [^()]*)?\)[\s.]*")


def _first_sentence(text: str) -> str:
    """Definitions are phrases; what follows a full stop and a capital letter is commentary."""
    for end in SENTENCE_END.finditer(text):
        if not ABBREVIATED.search(text[:end.start()]):
            return text[:end.start()]
    return text


def plain(text: str) -> str:
    """Without style markers and without the places where a bracket interrupted the text."""
    text = re.sub(f"[{ITAL}{ITAL_END}{BOLD}{BOLD_END}{SUP}{SUP_END}]", "", text)
    return re.sub(r"\s+", " ", re.sub(r"\uffff\d+\uffff", " ", text)).strip()


def _keep(remark: str) -> str:
    """What is kept of a remark in parentheses, or ''."""
    if re.fullmatch(r"(?:f|m|pl|f\., m|m\., f)\.[;,]?", remark.strip()):
        return remark
    if remark.rstrip(" .)").endswith("!"):                    # on the verse: "a horse (in love with the camel!)"
        return ""
    remark = re.split(r",? ?\b(?:e\. ?g|i\. ?e|u\. ?v)\b", remark)[0]
    for pattern, full in SHORT:
        remark = pattern.sub(full, remark)
    remark = EMPTY.sub("", re.split(r";|(?<!transitive):|(?<!etc)\. ", remark)[0].strip(" .,:")).strip(" ,")
    if not remark or re.search(r"\d$", remark) or REFERENCE.search(remark) or REMARK.match(remark) or len(remark.split()) > LONGEST_REMARK:
        return ""
    return remark


def _explained(word: str, text: str) -> str:
    """A definition that is a mere name ("Atikāya", for अतिकाय) with the start of the remark that explains it."""
    match = re.search(rf"(?<!\w){re.escape(word)} ?\(([^()]*)(.?)", text)
    if not match or word.endswith("day") or not (NAME.match(word) or re.search(r"[^\x00-\x7f]", word)):
        return word
    remark = re.sub(r" ?[\u2014–] [^\u2014–]* [\u2014–](?= )", "", match.group(1))
    remark = next((x for x in re.split(r";|(?<=[a-z])\. ", remark) if re.search("[a-z]{3}", x)), "").strip()
    if REMARK.match(remark) or re.match(r"(?:see|and|with|whose|here|for|on|at|[A-Z]\w* (?:the|notes|glosses))\b|[“‘]",
                                        remark, re.I):
        return word
    for pattern, full in [(re.compile(r"\bN\. of\b"), "name of"), *SHORT]:
        remark = pattern.sub(full, remark)
    ends = [m.start() for m in re.finditer(r",(?! as\b)| (?:who|which|that|where|when|whose|till|as)\b|, is\b|:| [\u2014–]", remark)]
    ends = [end for end in [*ends, *([len(remark)] if match.group(2) != "(" else [])]
            if end and len(remark[:end].split()) <= 15]
    remark = EMPTY.sub("", remark[:ends[-1]]) if ends else ""
    remark = re.sub(r"(?: (?:and|or|but|in|on|of|from|through|the|a|to|by|with|for|esp|cont|especially))+$", "", remark.strip(" ,")).strip(" ,").replace(" ,", ",")
    return word if not remark or REFERENCE.search(remark) or re.search(r"\d$", remark) else f"{word} ({remark})"


def without_remarks(text: str) -> str:
    """Drop the remarks in parentheses; keep short ones that narrow the definition."""
    out, depth, inner = "", 0, ""
    for char in text:
        if char == "(":
            depth += 1
            if depth == 1:
                inner = ""
                continue
        elif char == ")" and depth:
            depth -= 1
            if not depth:
                kept = _keep(inner)
                out += f"({kept})" if kept else ""
                continue
        if depth:
            inner += char
        else:
            out += char
    if depth:                                        # never closed: the remark runs to the end
        kept = _keep(inner)
        out += f"({kept})" if kept else ""
    return re.sub(r"\s+", " ", out).strip()


def _hindi(piece: str) -> str:
    """Drop Hindi equivalents given beside the English ("मंगल, Mars"; "rice, or हल्दी") and romanise the
    Hindi words that the English needs ("the माधवी creeper")."""
    pair = rf"{_WORD}(?:,? (?:or|and) {_WORD}|, {_WORD})*"
    piece = re.sub(rf"^\(?{pair}\)?(?:,? or |, |: | (?=\())", "", piece)
    piece = re.sub(rf"^{pair} \((.*)\)$", r"\1", piece)
    piece = re.sub(rf", or {_WORD}, (?!an? |the |to )", " ", piece)          # "the ethereal, or सूक्ष्म, body"
    piece = re.sub(rf",? \(?(?:or|and|like) {_WORD}\)?(?:(?=[,:.])|$|, ?)", " ", piece)
    piece = re.sub(rf"^(?:or|and) {_WORD}$", "", piece.strip())
    return re.sub(rf"{_WORD}", lambda m: romanise(m.group()), piece.replace("ॐ", "oṁ"))


def read(text: str, continued: bool = False, compound: bool = False) -> list[dict]:
    """[{"tags": …, "gloss": …, "cont": bool}] for a sense; ``cont`` marks a contextual meaning.

    ``continued``: the text follows a quotation, so it may be the tail of a remark in parentheses.
    ``compound``: the headword is one ("काया-कटोरा (as a bowl)"), and a remark alone defines it.
    """
    text = re.sub(r"’ s\b", "’s", plain(text).replace("।", " "))
    text = text.replace("obl. case", "oblique case").replace("sg. obl. base ", "obl. ")
    text = re.sub(r"\(u\. ?v\.?\)", "(in paradoxical verse)", text)
    text = re.sub(r"\bv\.?([ti])\. ?\((?:and|or|also) v\.?([ti])\.?\)", r"v\1. and v\2.", text)
    text = re.sub(r"^\(((?:(?:v[ti]|adj|adv|pron|conj)\.(?:,? (?:and|or) |, )?)+)\) ", r"\1 ", text.strip())
    text = re.sub(r"^ppn (?=\(?[a-z])", "ppn. ", text)
    text = re.sub(r"\ba part\. (?=[a-z])", "a particular ", re.sub(r"\^(st|nd|rd|th)\^", r"\1", text))
    depth, start = 0, 0
    for at, char in enumerate(text):                          # a remark whose beginning is cut off
        depth += (char == "(") - (char == ")")
        if depth < 0:
            depth, start = 0, at + 1
            if not continued:                                 # a stray closing parenthesis
                text, start = text[:at] + " " + text[at + 1:], 0
    whole = text = COUNTS.sub("", text[start:])
    if continued and re.match(rf"\s*(?:and|or) (?!(?:\^\d\^ *)?{_INLINE})", text):     # the rest of an interrupted remark
        whole = text = ""
    if (match := ONLY_REMARK.fullmatch(text)) and _keep(match.group(2)) == match.group(2):
        text = (match.group(1) or "") + match.group(2)
    elif compound and (match := COMPOUND_REMARK.fullmatch(text)):
        text = match.group(1)
    text = re.sub(r"\s*\^\d\^\s*", " ", without_remarks(text))
    text = _first_sentence(text.strip())
    text = re.sub(r"(?<=[a-zā-ž])\.\s+(?=(?:cont|fig|lit|metaph|[a-z]+ing)\b)", "; ", text)
    text = re.sub(r"\s*(?<![;(])\s\(?(?=cont\. )", "; ", text)
    text = re.sub(rf"(?<=[a-z])(?<!\band)(?<!\bor)(?<!\balso),?(?: and| also)? (?={_INLINE} )|: (?:used as )?(?={_INLINE} )", "; ", text)
    pieces, contextual = [], False
    for piece in text.split(";"):
        tags: list[str] = []
        piece = re.sub(rf"^(?:and|or) (?={_INLINE}|cont\.)|^\.\s*|^\(?\d[.)] ?", "", piece.strip(" ,:").lstrip(" ,.:"))
        while True:
            piece = re.sub(r"^(?:also |\(?\d[.)] ?)(?=\S)", "", piece)
            if match := CONTEXT.match(piece + (" " if piece.endswith(".") else ". ")):
                contextual, piece = True, piece[match.end():]
            elif match := VERSE.match(piece):
                piece = "(in paradoxical verse) " + piece[match.end():]
                break
            elif match := _LABEL.match(piece + ("." if piece != "part" and _LABEL.fullmatch(piece + ".") else "")):
                tags += [t for t in LABELS[match.group(1)].split() if t not in tags]
                piece = piece[match.end():]
            else:
                break
        if match := re.search(r"\s*\((f|m|pl)\.\)\.?$", piece):
            tags += [t for t in [match.group(1)] if t not in tags]
            piece = piece[:match.start()]
        if not re.search(r"\b(?:etc|e|sthg)\.$", piece):
            piece = piece.rstrip(". ")
        piece = re.sub(r"(?:^|(?<=[,:(\u2013]) ?)[Ss]ee\b(?!\)| \w+\)).*$|,? ?\bq\. ?v\.?", "", piece)
        for pattern, full in EXPANSIONS:
            piece = pattern.sub(full, piece)
        piece = _hindi(re.sub(r" +(?=[,:])", "", piece))
        piece = re.sub(r"\s+([,;:?!)])", r"\1", re.sub(r"\s+", " ", re.sub(r"\(\s*\)", "", piece))).strip(" ,:")
        if not re.search(r"\b(?:etc|e)\.?$", piece):
            piece = piece.rstrip(". ")
        piece = TRAILING_COUNT.sub("", re.sub(r"\betc$", "etc.", piece)).strip(" ,:")
        piece = re.sub(r"\b(the|and|has|left) \1\b", r"\1", re.sub(r"^”(?=\w)", "“", piece))      # misprints
        piece = re.sub(r"^(?:e\. ?g|i\. ?e)\.? ?| – v\. ?t$|,? i\. ?e\.?$", "", piece)
        if piece.startswith("“") and len(piece.split()) > 12:  # a scholar's words
            piece = ""
        if CLAUSE.match(piece) and (continued or pieces) and not piece.startswith("that which") or re.fullmatch(r"\([^()]*\)", piece) or not re.search(r"[A-Za-zā-ž]", piece):
            piece = ""
        if piece in ("and", "or", "also") and not tags and (pieces or continued):
            continue
        if piece or tags:
            pieces.append({"tags": tags, "gloss": piece, "cont": contextual})
    named = [p for p in pieces if p["gloss"]]
    if len(named) == 1 and re.fullmatch(r"[^\W\d]+(?:-[^\W\d]+)*", named[0]["gloss"]):
        named[0]["gloss"] = _explained(named[0]["gloss"], whole)
    return pieces
