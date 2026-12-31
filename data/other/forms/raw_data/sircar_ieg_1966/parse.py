"""Parse the Cologne digital edition of Sircar's *Indian Epigraphical Glossary* (``ieg.txt``)."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

RECORD = re.compile(
    r"<L>(?P<L>[\d.]+)<pc>(?P<pc>[^<]*)<k1>(?P<k1>[^<]*)<k2>(?P<k2>[^<\n]*)[^\n]*\n"
    r"(?P<body>.*?)\n<LEND>", re.S)

#: printed language label -> Jambu Language_ID
LANGUAGES = {
    "Sanskrit": "Sk", "Prakrit": "Pk", "Pali": "Pa", "Pāli": "Pa", "Tamil": "Tamil",
    "Telugu": "Telugu", "Kannaḍa": "Kannada", "Malayālam": "Malayalam", "Malayalam": "Malayalam",
    "Bengali": "B", "Gujarātī": "G", "Gujaratī": "G", "Marāṭhī": "M", "Hindī": "H",
    "Oriya": "Or", "Oḍiyā": "Or", "Persian": "Pers", "Arabic": "Ar", "Greek": "Gk",
    "Rājasthānī": "Rj", "Old Persian": "OPers", "Maithilī": "Mth", "Pañjābī": "P",
    "Assamese": "A", "Turkish": "Tr", "Hindusthānī": "H", "Ceylonese": "Si", "English": "",
    "Dravidian": "",
}
_NAME = "(?:" + "|".join(sorted(map(re.escape, LANGUAGES), key=len, reverse=True)) + ")"
_NAMES = _NAME + r"(?:\s*(?:-|and|or)\s*" + _NAME + ")*"
#: a label is a language name directly after the headword and its citations
LABEL = re.compile(r"^(" + _NAMES + r")(?=[\s;,.:]|$)\s*(.*)$", re.S)
#: ... or after an alternate spelling: ``also spelt X (SITI), Tamil; ...``
LATE_LABEL = re.compile(
    r"^((?:(?!" + _NAME + r")(?:\((?:[^()]|\([^()]*\))*\)|[^.]|etc\.)){0,140}?(?:[;,]|\)[;,]?)\s*)("
    + _NAMES
    + r")\s*;\s*(.*)$", re.S)
CITATION = re.compile(r"^\s*\(((?:[^()]|\([^()]*\))*)\)\s*[;,.:]?\s*")
SIGLUM = re.compile(r"<ls>|^(?:E|IE|EI|IA|SITI|SII|LP|CII|AI|599)\b")
TAG = re.compile(r"<[^>]+>")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def load(text: str) -> list[dict]:
    """Records of the entry sections (main glossary and the three appendices)."""
    start = text.index("; ENTRIES")
    return [match.groupdict() for match in RECORD.finditer(text[start:])]


def clean(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Resolve Cologne's editorial markup; returns text and the corrections applied."""
    corrections: list[tuple[str, str]] = []

    def correct(match: re.Match) -> str:
        corrections.append((match.group(1), match.group(2)))
        return match.group(2)

    body = nfc(body).replace("ṃ", "ṁ").replace("Ṃ", "Ṁ")  # the book prints anusvāra as ṁ
    # two language names are printed with the author's own special letters
    for printed, name in (("Malaya\u0304l\u0324am", "Malayālam"), ("Od\u0324iya\u0304", "Oḍiyā")):
        body = body.replace(nfc(printed), name)
    body = re.sub(r"^;.*$", "", body, flags=re.M)
    body = re.sub(r"\{\{(.*?)->(.*?)\|.*?\}\}", correct, body, flags=re.S)
    body = re.sub(r"\s*\[Page-?[^\]]*\]\s*", " ", body)
    body = re.sub(r"[ \t]*\n[ \t]*(?!<P>)", " ", body)
    return body.strip(), corrections


def split_record(body: str) -> tuple[str, list[str]]:
    """(headword part, [sense, ...]); further senses open with ``<P>¦`` in the edition."""
    first, *rest = [part.strip() for part in re.split(r"\s*<P>\s*", body)]
    if "¦" in first:
        head, sense = first.split("¦", 1)
    else:  # two records (5488.1, 6743.1) lack the broken bar
        head, sense = re.match(r"(\{%.*?%\})(.*)$", first, re.S).groups()
    return head.strip(), [sense.strip()] + [re.sub(r"^¦\s*", "", part).strip() for part in rest]


def split_citation(sense: str) -> tuple[str, str]:
    """(source citations, definition) of a sense: ``(EI 5; ASLV), definition``."""
    match = CITATION.match(sense)
    if match and SIGLUM.search(match.group(1)):
        return plain(match.group(1)), sense[match.end():].strip(" ,;")
    return "", sense.strip(" ,;")


def split_label(definition: str) -> tuple[str, str, str]:
    """(language names, kind, remaining definition).

    ``label``: *Tamil; name of a tax*. ``phrase``: *Bengali form of X*. ``equivalent``: *Sanskrit
    X; a hall* or *Prakrit X; ...*, which names the language of X, not of the headword.
    """
    match = LABEL.match(definition)
    if match:
        names, rest = match.groups()
        if rest[:1] in {";", ",", ".", ":"}:
            return names, "label", rest[1:].strip()
        return names, "equivalent" if rest.startswith("{%") else "phrase", definition
    match = LATE_LABEL.match(definition)
    if match:
        return match.group(2), "label", (match.group(1) + match.group(3)).strip()
    return "", "", definition


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", TAG.sub("", text).replace("{%", "").replace("%}", "")).strip()


# ------------------------------------------------------------------------------- definitions
#
# While a definition is cut into sentences and clauses, titles of works (<ls>), italic words and
# the periods of abbreviations are protected with private-use characters.
_DOT, _SEMI = "\ue000", "\ue001"
_LS, _LS_END, _IT, _IT_END = "\ue002", "\ue003", "\ue004", "\ue005"
_NEW_SENSE = "\ue006"  # "... X. (EI 20), a gift": what follows a citation of its own is a meaning
MAX_GLOSS = 240  # characters per sense; clauses beyond it are encyclopaedic and stay in the audit
_ABBREVIATION = re.compile(
    r"\b(e\. ?g|i\. ?e|viz|etc|q\. ?v|[Cc]f|[Vv]ols?|pp?|Nos?|eds?|ff?|A\. ?D|B\. ?C|V\. ?S|St|Dr|"
    r"Mr|lit|vv?|c|fol|Bk|Pt|ch|chap|Pl|n|s\. ?v|[A-Z]|[IVXLC]+)\.(?=[\s,;:)’\]]|$)")
_PARENTHESIS = re.compile(r"\s*\((?:[^()]|\([^()]*\))*\)")
_CITING = re.compile(_LS + r"|\bpp?" + _DOT + r" ?\d|\b(?:EI|SII|SITI|CII|IA|IE|LP|LL|BL|HD|HRS|ASLV|CITD"
                     r"|Vol|ibid|lines?|q" + _DOT + r" ?v)\b")
_REFERENCE = re.compile(r"^(?:but |and |also )?(?:see|cf|vide)\b" + _DOT + "?", re.I)
#: "cf. X, definition": the definition follows the compared word
_COMPARED = re.compile(r"^(.*?" + _IT_END + r"(?:,? (?:and|or|etc" + _DOT + r"|in \w+)[^," + _IT
                       + r"]*)?)(?:,| in the sense of| meaning) (?!" + _IT + r"|etc|and\b|or\b|as noticed)(.+)$")
_EQUIVALENT = re.compile(
    r"^((?:= )?" + _NAMES + r"\s+" + _IT + r"[^" + _IT_END + r"]*" + _IT_END
    + r"(?:(?:\s*(?:=|,|or|and)\s*)(?:" + _NAME + r"\s+)?" + _IT + r"[^" + _IT_END + r"]*"
    + _IT_END + r")*)\s*(?:[;,.]\s*(.*))?$")
#: "cf. X; also Y"
_ALSO = re.compile(r"(?:also|and|or) " + _IT + "[^" + _IT_END + "]*" + _IT_END)
#: a clause that only continues the citation before it: "Vol. VIII, p. 146"
_CITATION_CLAUSE = re.compile(
    r"^(?:(?:also )?" + _LS + r"|(?:Vol|Nos?|pp?)" + _DOT + r"|[IVXLC]+, (?:pp?" + _DOT + r"|\d)"
    r"|(?!.*[‘’])\w+, [^;]{0,60}\bpp?" + _DOT + r" ?\d)")
_SEE = re.compile(r"\s*\((?:also )?(?:see|cf" + _DOT + r")[^()]*\)", re.I)
#: later sentences are commentary, unless they add a meaning
_FURTHER_MEANING = re.compile(r"^(?:" + _NEW_SENSE + r"|Same as|It may also mean|May also mean|Also,? (?:a|an|the|‘)\b)")


#: a clause on the origin of the word: "derived from Sanskrit X", "probably, a corruption of X"
_ORIGIN = re.compile(
    r"^(?:(?:probably|possibly|perhaps|apparently|originally|correctly|regarded by some as"
    r"|supposed to be|may be|title)\b,? )*(?:an? |the )?(?:" + _NAME + r"(?:-" + _NAME + r")? )?"
    r"(?:derived from|corruption of|modification of|(?:wrong )?Sanskriti[sz]ation of|translated from"
    r"|mistake for|(?:corrupt|modified|Indian|Indiani[sz]ed|Sanskriti[sz]ed|" + _NAME
    + r") (?:form|from) of|variant spelling of|from " + _NAME + r"\b)")
#: "corruption of X, an elephant": the meaning follows the statement on the origin
#: remarks that do not explain the word when its origin is taken away
_REMARK = re.compile(r"^(?:also (?:called|written)|sometimes (?:also called|written|spelt)"
                     r"|often found|found in|spelt )")
_ORIGIN_MEANING = re.compile(r"^(.*?" + _IT_END + r"(?: \([^()]*\))?), ((?:an?|the|one) .+)$")
_MEANING_ORIGIN = re.compile(r"^(.+?), ((?:the name being |probably )?derived from (?:" + _NAME
                             + " |the Roman |.{0,20}" + _IT + ").*)$")


#: "also spelt X": installed as a variant, so not repeated in the gloss
_PROTECTED_SPELLING = re.compile(
    r"(?:(?<=^)|(?<=; ))(?:(?:also|sometimes|often|generally|usually|variously) )+(?:spelt|written|read)"
    r"(?: as)? " + _IT + "[^" + _IT_END + "]*" + _IT_END + r"(?:(?:,| and| or)? " + _IT + "[^" + _IT_END
    + "]*" + _IT_END + r")*(?:, etc" + _DOT + r")?(?:[;,] |\.? ?$|(?=\. ))")


def _protect(text: str) -> str:
    text = re.sub(r"<ls>(.*?)</ls>", lambda m: _LS + TAG.sub("", m[1]).replace(".", _DOT) + _LS_END,
                  text, flags=re.S)
    text = re.sub(r"<ab>(.*?)</ab>", lambda m: m[1].replace(".", _DOT), text, flags=re.S)
    text = re.sub(r"\{%(.*?)%\}", lambda m: _IT + m[1].replace(".", _DOT).replace(";", _SEMI)
                  + _IT_END, TAG.sub("", text), flags=re.S)
    for _ in range(3):
        text = _ABBREVIATION.sub(lambda m: m[1].replace(".", _DOT) + _DOT, text)
    # "Cf." and "See" open a new sentence even after "etc.", a comma or a closing quotation mark
    text = re.sub("((?:etc" + _DOT + r"|[,.’])[)’]?) (?=(?:Cf" + _DOT + "|See ))", r"\1. ", text)
    return re.sub(r"\s+", " ", text).strip()


def _restore(text: str) -> str:
    text = re.sub(f"[{_LS}{_LS_END}{_IT}{_IT_END}]", "", text)
    text = text.replace(_DOT, ".").replace(_SEMI, ";")
    return re.sub(r"\s+", " ", re.sub(r"\s+([,;.:)])", r"\1", text)).strip()


def _split(text: str, mark: str) -> list[str]:
    """Split at ``mark`` outside brackets and quotation marks."""
    parts, current, depth, quoted = [], "", 0, False
    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif char == "‘":
            quoted = "’" in text[index:]
        elif char == "’":
            quoted = False
        current += char
        if char == mark and not depth and not quoted and text[index + 1:index + 2] in {"", " "}:
            parts.append(current[:-1].strip())
            current = ""
    return [part for part in [*parts, current.strip()] if part]


def _letters(word: str) -> str:
    """ASCII skeleton of a word, for comparing spellings."""
    plain_word = unicodedata.normalize("NFD", word.lower())
    return "".join(char for char in plain_word if "a" <= char <= "z")


def _other_word(compared: str, head: str) -> str:
    """The words X of "cf. X, definition" when the last of them is not the headword itself but a
    longer word: a compound or a prefixed form of it."""
    words = re.findall(_IT + "(.*?)" + _IT_END, compared.replace(_IT_END + _IT, ""))
    if not words:
        return ""
    word = words[-1].split(",")[-1].strip()
    longer = len(_letters(word)) - len(_letters(head))
    more_parts = word.count("-") > head.count("-")
    if re.search(_NAME, compared):  # "cf. Prakrit X" is mostly the headword in another language
        other = longer >= 6 or longer >= 3 and more_parts
    else:
        other = longer >= 3 or longer >= 1 and (
            more_parts or _letters(word) == "an" + _letters(head))
    if not other:
        return ""
    compared = re.sub(r"^\w+" + _DOT + "? ", "", compared)
    return _restore(compared if re.match(_NAME, compared) else compared[compared.index(_IT):])


def define(definition: str, head: str = "") -> dict:
    """Separate the meaning in a definition from the source's citations and cross-references.

    "cf. X, definition" at the start of an article defines the compound X, so the gloss names it
    ("in X: definition"); after a definition it is a comparison and goes to the references.
    """
    text = _protect(definition)
    citations: list[str] = []

    def take(match: re.Match) -> str:
        if not _CITING.search(match[0]):
            return match[0]
        if "q" + _DOT not in match[0]:
            citations.append(_restore(match[0].strip()[1:-1]))
        return ""

    text = re.sub(r"\., (?=\S)(?!(?:pp?|Vol|Nos?)" + _DOT + ")", ". " + _NEW_SENSE,
                  _PARENTHESIS.sub(take, text))
    references = [_restore(note.strip()[1:-1]) for note in _SEE.findall(text)]
    text = _PROTECTED_SPELLING.sub("", _SEE.sub("", text)).strip(" ,;")
    equivalent = ""
    match = _EQUIVALENT.match(text)
    if match:
        equivalent, text = _restore(match[1]), match[2] or ""
    meanings, commentary = [], []
    for number, sentence in enumerate(_split(text, ".")):
        clauses = _split(sentence.lstrip(_NEW_SENSE), ";")
        if meanings and number and not _REFERENCE.match(clauses[0]) \
                and not _FURTHER_MEANING.match(sentence):
            commentary.append(_restore(sentence))
            continue
        comparing = after_reference = False
        for clause in clauses:
            compared = _COMPARED.match(clause) if _REFERENCE.match(clause) else None
            if _CITATION_CLAUSE.match(clause):
                citations.append(_restore(clause))
            elif compared and not meanings and not _REFERENCE.match(compared[2]):
                if re.fullmatch(_NAMES, compared[2]):  # "cf. X, Kannaḍa; definition"
                    references.append(_restore(clause))
                    continue
                other = _other_word(compared[1], head)
                references += [] if other else [_restore(compared[1])]
                meanings.append(f"in {other}: {compared[2]}" if other else compared[2])
            elif _REFERENCE.match(clause):
                references.append(_restore(clause))
                comparing = bool(compared)
            elif comparing or after_reference and _ALSO.fullmatch(clause):  # continues it
                references[-1] += "; " + _restore(clause)
            else:
                meanings.append(clause)
            after_reference = bool(_REFERENCE.match(clause))
    meanings, origin = _split_origin(meanings)
    equivalent = "; ".join(filter(None, [equivalent, *origin]))
    glosses = [gloss for gloss in (_tidy(_restore(meaning)) for meaning in meanings) if gloss]
    if len(glosses) > 1 and re.fullmatch("(?:Buddhist|Jain)(?: and (?:Buddhist|Jain))?", glosses[0]):
        glosses[:2] = [f"({glosses[0]}) {glosses[1]}"]
    # a further sentence joins the gloss as a clause: "a kind of tax. Same as X" → "...; same as X"
    glosses = [re.sub("^(Same as|It may|May|Also)", lambda first: first[1].lower(), gloss)
               for gloss in glosses]
    while len(glosses) > 1 and len("; ".join(glosses)) > MAX_GLOSS:
        commentary.insert(0, glosses.pop())
    return {"gloss": "; ".join(glosses), "equivalent": equivalent, "references": references,
            "citations": citations, "commentary": commentary}


def _split_origin(clauses: list[str]) -> tuple[list[str], list[str]]:
    """(meanings, statements on the origin). A word explained only by its origin keeps that text."""
    meanings, origin = [], []
    for clause in clauses:
        if _ORIGIN.match(clause):
            parts = None if meanings else _ORIGIN_MEANING.match(clause)
            origin.append(parts[1] if parts else clause)
            meanings += [parts[2]] if parts else []
        elif parts := _MEANING_ORIGIN.match(clause):
            meanings.append(parts[1])
            origin.append(parts[2])
        else:
            meanings.append(clause)
    if all(_REMARK.match(meaning) for meaning in meanings):
        return clauses, []
    return meanings, [_restore(part).rstrip(" .") for part in origin]


def _tidy(meaning: str) -> str:
    meaning = meaning.strip(" ,;.")
    if meaning.endswith("etc"):
        meaning += "."
    meaning = re.sub(r"(?<!etc)[.,;]’$", "’", meaning)
    if re.fullmatch(r"‘[^‘]*’", meaning):  # a wholly quoted translation needs no quotation marks
        meaning = meaning[1:-1].strip(" ,;.")
    return meaning


#: "also spelt X", "often written as X" about the headword itself
_SPELT = re.compile(
    r"(?:^|; |, )(?:(?:also|sometimes|often|generally|usually|variously)\s+)+(?:spelt|written|read)"
    r"(?: as)?\s+(\{%.*?%\}(?:(?:\s*,| and| or)\s*\{%.*?%\})*)(?!\s+in\s+(?:" + _NAME + r"))", re.S)


def spellings(definition: str, head: str) -> list[str]:
    """Alternate spellings of the headword printed at the start of or inside a definition."""
    text = _PARENTHESIS.sub(lambda m: "" if SIGLUM.search(m[0]) or "<ls>" in m[0] else m[0],
                            definition)
    found = []
    for match in _SPELT.finditer(TAG.sub("", text)):
        for group in re.findall(r"\{%(.*?)%\}", match[1], re.S):
            found += [word.strip() for word in group.split(",")]
    return [word for word in dict.fromkeys(found) if word and "˚" not in word and SequenceMatcher(
        None, _letters(word), _letters(head)).ratio() >= 0.5]
