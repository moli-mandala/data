"""One line of plain text for each article, with a sign for every kind of type, and its references marked.

    {word}  bold            ‹text›  italics        ⟨iv.⟩  small capitals (volume numbers)
    ^2^     raised          «λόγος» Greek          ¶      a new paragraph

Raised endings of abbreviations are written out ("expl^d^" → explained), " -- " is a hyphen, and a
word that DSAL keyed with the hyphen of a line end ("over- spread") is joined again.
"""

from __future__ import annotations

import re

LETTER = "A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ"
REF = "\ue000"                                            # stands for a run of references to texts

RAISED = {                                                # abbreviation → (ending → word)
    "expl": {"d": "explained", "n": "explanation", "s": "explains", "ns": "explanations", "a": "explanation"},
    "comb": {"d": "combined", "n": "combination", "ns": "combinations", "b": "combined"},
    "comp": {"d": "compounded", "n": "composition", "ns": "compositions"},
    "compd": {"s": "compounds"}, "cp": {"d": "compounded"}, "com": {"d": "compounded", "s": "commentaries"},
    "trsl": {"d": "translated", "n": "translation", "s": "translates", "ns": "translations", "u": "translation"},
    "enum": {"d": "enumerated", "n": "enumeration", "ns": "enumerations"},
    "def": {"d": "defined", "n": "definition", "ns": "definitions"},
    "form": {"n": "formation", "ns": "formations", "s": "forms"}, "der": {"n": "derivation", "ns": "derivations"},
    "appl": {"d": "applied", "n": "application", "ns": "applications"}, "opp": {"d": "opposed"},
    "unexpl": {"d": "unexplained"}, "redupl": {"n": "reduplication"}, "excl": {"n": "exclamation"},
    "exclam": {"n": "exclamation"}, "conn": {"n": "connection", "s": "connections"}, "accomp": {"d": "accompanied"},
    "discrim": {"n": "discrimination"}, "interpret": {"n": "interpretation"}, "depend": {"t": "dependent"},
    "independ": {"t": "independent"}, "add": {"ns": "Additions"}, "ref": {"s": "references"}, "ed": {"s": "editions"},
    "m": {"rs": "Mrs."}, "fig": {"y": "figuratively"}, "cy": {"s": "commentaries"}, "s": {"tce": "sentence"},
    "att": {"t": "attainment"},
}
SPELLED = {"trsln": "trsl", "tsrl": "trsl", "trl": "trsl", "trstl": "trsl", "trsḷ": "trsl", "transl": "trsl", "trs": "trsl",
           "eomb": "comb", "comḅ": "comb", "combn": "comb", "expln": "expl", "expi": "expl", "exlp": "expl", "exp": "expl"}
ENDINGS = {"ls": "s", "ld": "d", "sd": "rd", "d -- ": "d", "n5": "n"}

# halves of a word that DSAL keyed apart at the end of a line and that are one word in English
JOINED = set("""overloaded outshine attribute alongside underrate superhuman topmost riverside eavesdropper whetstone sunshade
kinsman moonlight forerunner overspread sweetmeat auspicious backbiting handcart multifarious playmate storeroom topknot
metathesis suppiter""".split())


def _raised(found: re.Match) -> str:
    word, end = found.group(1), found.group(2)
    if end == "ɔ":                                        # app^ɔ^ eva: an elided vowel
        return f"{word}'"
    if end in ("st", "nd", "rd", "th", "st.", "nd.", "rd.", "th.", "sd."):
        return word + ENDINGS.get(end.rstrip("."), end.rstrip("."))
    key = SPELLED.get(word.lower(), word.lower())
    end = end.rstrip(".")
    full = RAISED.get(key, {}).get(ENDINGS.get(end, end))
    if full:
        return full[0].upper() + full[1:] if word[0].isupper() and full[0].islower() else full
    return found.group(0)


def _bold(found: re.Match) -> str:
    """Bold type that crosses a bracket: ``(& {˚ika)}`` → ``(& {˚ika})``, ``{vac]}`` → ``{vac}]``."""
    text, before, after = found.group(1), "", ""
    while True:
        text = text.strip()
        for one, two in ("()", "[]"):
            if text.startswith(one) and (text.count(one) > text.count(two) or text.endswith(two) and _wraps(text, one, two)):
                before, text = before + one, text[1:]
                break
            if text.endswith(two) and text.count(two) > text.count(one):
                after, text = two + after, text[:-1]
                break
        else:
            if text and text[-1] in ".,;:=":
                after, text = text[-1] + after, text[:-1]
                continue
            if text and text[0] in ",;:=":
                before, text = before + text[0] + " ", text[1:]
                continue
            break
    space = " " if found.group(0)[1:2] == " " else "", " " if found.group(0)[-2:-1] == " " else ""
    return f"{space[0]}{before}{{{text}}}{after}{space[1]}" if text else before + after


def _wraps(text: str, one: str, two: str) -> bool:
    return closing(text, 0, one, two) == len(text)


def closing(text: str, start: int, one: str = "(", two: str = ")") -> int:
    """The index after the bracket that closes the one at ``start``, or -1."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == one:
            depth += 1
        elif text[index] == two:
            depth -= 1
            if not depth:
                return index + 1
    return -1


def closing_any(text: str, start: int = 0) -> int:
    """The same, where DSAL has "(" for "[" or the other way round: ``(ā + bandhati, Sk. ābadhnāti] to bind``."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] in "([":
            depth += 1
        elif text[index] in ")]":
            depth -= 1
            if not depth:
                return index + 1
    return -1


def _hyphen(found: re.Match) -> str:
    """The two halves of a word divided at a line end, or a hyphen that waits for its second word ("loin- or hip-")."""
    one, two = found.groups()
    if two in ("or", "and", "are", "is", "in", "for", "before", "may", "of", "der", "a"):
        return found.group(0)
    if re.search("[^A-Za-z]", one + two) or (one + two).lower() in JOINED:
        return one + two
    return f"{one}-{two}"


def line(html: str) -> str:
    """The article in the signs explained above."""
    text = re.sub(r"</?f>|<\?>|<11>|</?span[^>]*>", "", html)
    text = re.sub(r"</?subscript>", "_", text)
    text = re.sub(r"<smallcaps>(.*?)</smallcaps>", r"⟨\1⟩", text)
    text = re.sub(r"</?superscript>", "^", text)
    text = re.sub(r"</?at>", lambda m: "»" if "/" in m.group(0) else "«", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = re.sub(r"\s*<br>\s*", " ¶ ", text)
    text = re.sub(r"<(/?)(b|i)>", lambda m: {"b": "{", "/b": "}", "i": "‹", "/i": "›"}[m.group(1) + m.group(2)], text)
    text = re.sub(rf"([{LETTER}]*)\^([^^]*)\^", _raised, text)
    text = re.sub(r"\{([^{}]*)\}", _bold, text)
    text = re.sub(r"(?<=[\w}›)'\"\]˚]) -- (?=[\w{(‹'\"âîûêô*])", "-", text)
    text = re.sub(r"(?<=\w) -- (?=[,;.:)\]&])", "-", text)
    text = re.sub(r" -- (?=[\w{(˚])", " -", text)
    text = re.sub(r"\b([\wâîû]+)- ([\wâîû]+)\b", _hyphen, text)
    text = re.sub(r"\} \{(?=[-˚])", "} {", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- references

BOOKS = """J A S D M Vin PvA Sn DhA Miln Vism VvA DA Dh SnA Pv Th It Nd\\^[12a]\\^ Nd Pug DhsA Sdhp Vv Dhs Mhvs ThA VbhA Vbh
KhA Nett Ps Divy Dāvs Davs Dhtp Ud Kvu Dpvs Dhtm MVastu M\\.?\\sVastu AvŚ AvS Av\\.?\\s?[ŚS] Bdhd Kh Bu Tikp Tikap Mhbv Mbhv PugA
Pug\\sA Abhp Jtm Cp Pgdp Ap Halāyudha Sn\\sA MA Lal\\.?\\sV Lal\\.?\\sVist Asl Dukp Dhs\\sA Sāsv KvuA Kvu\\sA AA SA Kacc Cpd Dhp Anvs
Attanugaluvaŋsa Khus Saddh Milo Mil Milm Th\\sA Pv\\sA Vibh Sum Shhp Sdhf DhS Mbvs VbA Netti\\sA Nett\\sA Netti KS Dial Vin\\sTexts
Vin\\sT Mvyutp Mvyut JA Pj Suśruta Manu Snp Sv Vtn Dp Mbh MBh Sp\\.\\sAv\\.?\\s?[ŚS] Sp\\.\\sAvŚ Śikṣ Smp Saddhammop Vva Pva Dha
Kv Md Nidd\\sI Mbh RV Matt Exod Josh Vīsm Visin Vism\\. Dhā Ja Np\\.\\sJ""".split()
BOOK = "(?:" + "|".join(sorted(set(BOOKS), key=lambda name: (-len(name), name))) + ")"
VOLUME = r"(?:⟨\.?[ivxlcjy]+\.?⟩|(?<!\w)[ivx]{1,5}\.(?=\s?\d))"
RAISED_NUMBER = r"(?:\s?\^[^^]{1,16}\^)?"
NUMBER = rf"\d+{RAISED_NUMBER}(?:\s?[-–]\s?\d+{RAISED_NUMBER})?"
FOLLOWING = r"(?:\s*(?:≈(?=\s*[;,.)])|sqq?\.|sq\b\.?|ff?\.|foll\.|(?:nn?\.|note|v\.)(?:\s*\d+)?|\(passim\)))*"
PLACE = rf"(?:(?:{VOLUME}\s*)?(?:pp?\.\s*)?{NUMBER}{FOLLOWING}|{VOLUME})"
MODERN = (r"‹(?![^‹›]*:)[A-Z][^‹›]{0,44}›,?\s*(?:trsl\.?(?:\^\d\^)?|translation|Introd\.|note)?\s*(?:(?:vol\.|on|"
          r"§)\s*)?(?!\s*\d+(?:st|nd|rd|th)\b)")             # not "‹Opt.› 3rd sg."
CITED = rf"(?:(?<![\w.˚-]){BOOK}\.?\s*|{MODERN}){PLACE}"
FIRST = re.compile(CITED)
NEXT = re.compile(rf"""\s*(?:
      (?:[,;:=≈~&]|and|or|\.)?\s*(?:[=≈&]\s*|cp\.\s*)?{CITED}
    | (?:[,;=≈~&]|and|or)\s*(?:[=≈&]\s*)?(?:{VOLUME}\s*)?(?:pp?\.\s*)?{NUMBER}(?!\)|\w|\s?°){FOLLOWING}
    | (?:[.;,:]\s*)?(?:(?:&|and|cp\.|also|ibid\.|ib\.)\s*)*{VOLUME}\s*(?:pp?\.\s*)?{NUMBER}(?!\w){FOLLOWING}
    | (?:[,;=&]\s*)?{VOLUME}(?=\s*[;,.)=—(]|\s*$)
)""".replace(" ", " "), re.X)
TRAIL = re.compile(r"\s*,?\s*(?:&|and)?\s*(?:passim\b\.?|etc\.(?=\s*(?:[.;)—¶]|$))|\(passim\)|and elsewhere)")


def references(text: str) -> tuple[str, list[str]]:
    """The text with REF for every run of references, and the references themselves as they stand in the text."""
    out, found_references, position = [], [], 0
    while found := FIRST.search(text, position):
        end = found.end()
        while True:
            blank = re.compile(r"\s*,?\s*(?=[(\[])").match(text, end)
            if blank:
                one = text[blank.end()]
                close = closing(text, blank.end(), one, ")" if one == "(" else "]")
                if close > 0:
                    end = close
                    continue
            more = NEXT.match(text, end) or TRAIL.match(text, end)
            if not more:
                break
            end = more.end()
        out += [text[position:found.start()], REF]
        found_references.append(text[found.start():end])
        position = end
    return "".join(out) + text[position:], found_references


def restore(piece: str, text: str, found_references: list[str]) -> str:
    """``piece``, a part of ``text``, with its references put back."""
    text = re.sub("[{}]", "", text)
    start = text.find(re.sub("[{}]", "", piece))
    if REF not in piece or start < 0:
        return piece.replace(REF, "…")
    count = text[:start].count(REF)
    for reference in found_references[count:count + piece.count(REF)]:
        piece = piece.replace(REF, reference, 1)
    return piece


def plain(text: str) -> str:
    """A remark without the signs for bold, italic and raised type, "§" for a run of references."""
    text = re.sub(r"[{}‹›«»⟨⟩]", "", re.sub(r"\^([^^]*)\^", r"\1", text)).replace(REF, "§")
    return re.sub(r"\s+", " ", text).strip()
