"""The English of the senses: cross-references and names of sources taken out, the senses joined to one meaning."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from headwords import distance, letters
from odia import fold_printed, printed
from parse import SPACES, Reference

# ---------------------------------------------------------------- "Sahasrakshaṇa. (See)"

SEE = re.compile(r"\(\s*[Ss][eo]?[eo]?e?\s*[.,:;]?\s*(?:also)?\s*\)|\(\s*[Ss]ee\b(?=\s*$)|(?<=\s)(?<![Tt]o )See\.?$|(?<=[\w\u0300-\u036f)])(?<![Tt]o)\s?[Ss]ee\s*\)|\([Ss]ee(?=\s*[;—])")
WORDS = re.compile(r"\S+")
NUMBERS = r"(?:Nos?\.? ?)?\(?\d{1,2}\)?(?:\s*(?:,|and|&|to|-|\+)\s*\d{1,2})*"
ETC = r"(?:\(?(?:etc|&c|and so on|or|word|root|suffix|plant|tree|fish|bird|verb|noun|adj|adjective|in all its senses)\b[^();:—]{0,24}\)?)"
TAIL = re.compile(rf"(?:[\s.,;:—–-]|{ETC}|{NUMBERS})+$")
MARKS = r"\u0300-\u036fāīūñḍṭṇḷḻṡṅṛṟḥṁĀĪŪṠṬḌÑ"                       # letters of the book's romanisation that English lacks
MARKED = re.compile(f"[{MARKS}]")
PLAIN = re.compile(r"(?<![\w\u0300-\u036f-])(?:an?|the|of|to|and|with|in|for|by|on|kind|name|see)(?![\w\u0300-\u036f-])", re.I)
NEEDS = re.compile(r"\b(?:of|to|an?|the|king|from|by|with|in|and|or|word|called|is)\s*$", re.I)


def names(text: str) -> str:
    return letters(fold_printed(text))


def start_of(before: str, refs: list[Reference]) -> tuple[int, str]:
    """Where the name that stands before ``(See)`` begins, and its sense number."""
    core = TAIL.sub("", before)
    number = re.search(r"\d{1,2}(?:\+\d{1,2})*", before[len(core):])
    core = core or before
    words = list(WORDS.finditer(core))
    best = (0.45, len(before))
    for ref in refs:
        wanted = letters(printed(ref.form))
        if not wanted:
            continue
        for k in range(1, min(len(words), 9) + 1):
            text = core[words[-k].start():]
            got = names(text)
            if len(got) > 2 * len(wanted) + 4 or PLAIN.search(text):
                break
            off = distance(got, wanted) / max(len(got), len(wanted), 1)
            if off < best[0]:
                best = (off, words[-k].start())
    sense = number.group(0) if number else ""
    if best[0] < 0.45:
        start = best[1]
    else:
        cut = max((m.end() for m in re.finditer(r"[.;:]\s+|—\s*(?=\w)|\)\s+(?=[A-ZṠĀĪŪ])", core)), default=0)
        rest = core[cut:]
        few = len(rest.split()) <= 5
        comma = max((m.end() for m in re.finditer(r",\s+(?![^()]*\))", rest)), default=0)
        if few and not PLAIN.search(rest):
            start = cut
        elif comma and len(rest[comma:].split()) <= 3:
            start = cut + comma
        else:
            return len(before), sense
    opened = core.rfind("(", 0, start)                             # never cut inside a bracket
    if opened >= 0 and core.find(")", opened, start) < 0:
        start = opened
    if NEEDS.search(core[:start]):                                 # "Causative of kashibā (See)"
        return len(before), sense
    return start, sense


def without_references(text: str, refs: list[Reference]) -> tuple[str, list[tuple[str, str]]]:
    """Take ``Sahasrakshaṇa. (See)`` out; give the names in the book's romanisation with their sense numbers."""
    found: list[tuple[str, str]] = []
    while match := SEE.search(text):
        before = text[:match.start()].rstrip()
        start, number = start_of(before, refs)
        name = TAIL.sub("", before[start:]) or before[start:]
        found.append((name.strip(" .,;—–-"), number))
        text = f"{before[:start].rstrip(' ,;—–-')} {text[match.end():].lstrip(' .,;')}".strip()
    return SPACES.sub(" ", text).strip(" ,;—–-"), found


# ---------------------------------------------------------------- typing slips, names of sources

HERE = Path(__file__).parent
SLIPS = {row["typed"]: row["meant"] for row in csv.DictReader((HERE / "english-slips.csv").open(encoding="utf-8"))}
NAMES = set((HERE / "names.txt").read_text(encoding="utf-8").split("\n"))
LETTER = r"A-Za-z\u00c0-\u024f\u1e00-\u1eff\u0300-\u036f"
LATIN = {row["typed"]: row["meant"] for row in csv.DictReader((HERE / "latin-names.csv").open(encoding="utf-8"))}
PLAIN_WORD = re.compile(rf"(?<![{LETTER}])[A-Za-z]+(?:['’][a-z]+)?(?:- [a-z]+)?(?![{LETTER}])")
PAIR = re.compile(rf"(?<![{LETTER}])(?=([A-Za-z][a-z]+)\s+([A-Za-z][a-z]+)(?![{LETTER}]))")
AUTHORS = (r"(?:Apt[es]|Spte|Apṭa|M\.? ?[WV]\.?|M, W|W\. ?[MW]\.?|W\.|Hain(?:e|es|s|ess)|H[oa]well(?:e?s)?|K[ir]+[tr]+ik+ar|Kritikar|Wils?[lo]+s?n|"
           r"Beams|Gangul[yi]|(?:Revd?\. )?Grundy|Roxb(?:urgh)?|Raia Sankar|Tennyson|Carlyel|Gazetteer|Monier[- ]Williams|Nahar, Epitome of Jainism|"
           r"Mayurbhanj Chronicle[^()]*)\.?")
SOURCES = re.compile(rf"\s*[—–-]?\s*\(\s*{AUTHORS}(?:(?:\s|[,;&.]|and)+{AUTHORS})*\s*\)|(?:^|(?<=[.;—]))\s*[—–-]?\s*{AUTHORS}\s*(?=$|‖)", re.I)
ASIDE = re.compile(r"\s*[—–-]*\s*\(?\b(?:For [^.;()]{0,40}?,? ?)?[Ss]ee\b,?(?: also)? (?:the |under|notes?|pictures?|figures?|map|above|below|next|word|['‘\"]|[A-ZṠĀĪŪṬḌ])[^;()]*?(?:\)|$|\.(?=\s|$)|(?=;))"
                   r"|\s*\(\s*[Nn]otes? under[^()]*\)|\s*\(?\b[Nn]otes under [^;().]*[).]?")


NAME_SLIPS = {row["typed"]: row["meant"] for row in csv.DictReader((HERE / "name-slips.csv").open(encoding="utf-8"))}
NAME = re.compile(rf"(?<![{LETTER}])(?:{'|'.join(sorted(map(re.escape, NAME_SLIPS), key=len, reverse=True))})(?![{LETTER}])")


def spelled_alike(text: str) -> str:
    """Names of gods, persons, places and months that are misspelled in a few places (name-slips.csv)."""
    return NAME.sub(lambda match: NAME_SLIPS[match[0]], text)


LETTERS = r"A-Za-z\u00c0-\u024f\u1e00-\u1eff\u0300-\u036f"
OPENING = re.compile(rf"(?<![{LETTERS}\d.])['‘]+(?=[{LETTERS}])(?!s\b)")
CLOSING = re.compile(rf"(?<=[{LETTERS}.,!?)…])['’](?![{LETTERS}])")


ALONE = re.compile(rf"(?<=[{LETTERS}.!?)])(?<!s)['’](?=$|[;,)])")


def unquoted(text: str) -> str:
    """Drop a quotation mark that is opened and never closed (``a son of 'Baibaswata``) or only closed (``an enemy'``)."""
    def paired(match: re.Match) -> str:
        sense = text[text.rfind("; ", 0, match.start()) + 1:match.start()]
        return match.group(0) if OPENING.search(sense) else ""

    text = re.sub(r"(?<=[\s(])' ([^';]+)'(?!\w)", r"'\1'", text)   # "to a ' Bābu'"
    text = re.sub(r"(?<!\w)'([^'\s]+)'(?=[a-z]{2})(?!nt\b)", r"'\1' ", text)    # "a 'Dhenki'going"
    text = OPENING.sub(lambda m: m.group(0) if CLOSING.search(text, m.end()) else "", text)
    return ALONE.sub(paired, text)


def balanced(text: str) -> str:
    """Close a bracket that the book leaves open at the end of its sense; drop one that nothing opens."""
    opened, drop, close = [], set(), {}
    for place, sign in enumerate(text):
        if sign in "([":
            opened.append(place)
        elif sign in ")]":
            fitting = [i for i, other in enumerate(opened) if text[other] == {")": "(", "]": "["}[sign]]
            if fitting:
                drop.update(opened[fitting[-1] + 1:])              # "(a [b)": the inner one is never closed
                del opened[fitting[-1]:]
            else:
                drop.add(place)
                if re.search(r"(?<!etc)(?<=[a-z])\.$", text[:place]):   # "spacious.]": the end of a sentence that is none here
                    drop.add(place - 1)
    for place in opened:
        end = text.find("; ", place)
        close.setdefault(len(text) if end < 0 else end, []).append({"(": ")", "[": "]"}[text[place]])
    out = "".join("".join(reversed(close.get(i, []))) + ("" if i in drop else sign) for i, sign in enumerate(text))
    return re.sub(r"\s+([);])", r"\1", out + "".join(reversed(close.get(len(text), [])))).strip()


DASHES = [(re.compile(pattern), meant) for pattern, meant in (
    (r"(?<=\)) ?[-—–]+ ?(?=[A-Za-z(])", " "), (r"(?<=[;,]) ?[-—–]+ ?(?=[A-Za-z])", " "), (r"(?<=e\.g\.) ?[-—–]+ ?", " "), (r"(?<=\w['’]) ?[-—–]+ ?To\b", "; to"),    # "(figurative)-the founder"
    (r"(?<=[a-z]) -(?=[a-z])", "-"),                                                                                    # "rain -cloud"
    (r"(?<!etc)\.(?=['’\"](?:$|[;,)]))", ""))]                                                                           # "the causative form of 'Uṛhibā.'"


def finished(gloss: str) -> str:
    """The last touches to a whole meaning: names spelled alike, stray dashes, quotation marks and brackets."""
    gloss = re.sub(r"\b(?:([ei])(?:\. ?| )([ge])\b\.?|(e)(g)\b\.?|(i)(e)\b\.?)", lambda m: "{}.{}.".format(*filter(None, m.groups())), spelled_alike(gloss))    # "e. g", "eg."
    gloss = re.sub(r",\.(?= )", ",", re.sub(r"[.:]*:;", ";", gloss))  # "lonely:;", "leprosy,."
    gloss = re.sub(r"(?<![\w\u0300-\u036f])(\((?:I|[^()]{3,})\))(?=[A-Za-z]{2})", r"\1 ", gloss)     # "(slang)to submit"
    gloss = re.sub(r"; or (?!else\b|perhaps\b|rather\b)(?=[a-z])", " or ", gloss)                   # "deep part of a river. or tank"
    gloss = re.sub(r"(?:^|(?<=[;,] ))I\.(?=[;,]|$)", "I", gloss)                                    # the pronoun
    for expression, meant in DASHES:
        gloss = expression.sub(meant, gloss)
    return balanced(unquoted(gloss))


TWICE = re.compile(r"\b(of|the|to|an?|on|with|by|and|or|for|out|each|any|two|near|time|person|man|sacred|meaning|striking|silver|view|parts|etc|\w+ [a-z]{4,}) \1\b")


def latin_names(text: str) -> str:
    """Spell the names of plants and animals right (latin-names.csv): ``Memordica Charantica``."""
    out, at = [], 0
    for match in PAIR.finditer(text):
        meant = LATIN.get(f"{match.group(1)} {match.group(2)}".lower())
        if meant is None or match.start() < at:
            continue
        words = [new[0].upper() + new[1:] if old[0].isupper() else new for old, new in zip(match.groups(), (*meant.split(" ", 1), ""))]
        out += [text[at:match.start()], " ".join(w for w in words if w)]
        at = match.end(2)
    return "".join(out) + text[at:]


def mend(text: str) -> str:
    """Repair the words that DSAL or the book mistyped (english-slips.csv, latin-names.csv) or typed twice."""
    def one(match: re.Match) -> str:
        word = match.group(0)
        meant = SLIPS.get(word.lower())
        if meant is None and "- " in word:                         # the pair is no slip, but its first half may be
            first, second = word.split("- ")
            return f"{PLAIN_WORD.sub(one, first)}- {PLAIN_WORD.sub(one, second)}"
        if meant is None:
            return word
        capital = word[0].isupper() and not (word[0] == "I" and meant[0] == "l")                                     # "Ianguid"
        return meant[0].upper() + meant[1:] if capital else meant

    text = latin_names(PLAIN_WORD.sub(one, text.replace("<?>", "")))
    text = TWICE.sub(r"\1", text)
    text = re.sub(r"\bfrom of\b(?! old)", "form of", text)
    text = re.sub(r"(?<=\d)\\(?=\d)", "/", text)                   # "1\\4 of a seer"
    text = re.sub(r"\(e\s*[;.,]\s*g\s*[;.,]\s*", "(e.g. ", text)
    text = re.sub(rf"(?<=[{LETTER}])- (?!(?:and|or|to)\b)(?=[{LETTER}])", "-", text)
    text = re.sub(r"\s+([,;:.!?)\]])", r"\1", re.sub(r"([(\[])\s+", r"\1", text))
    text = re.sub(r"\b([Nn]umber)\s*[.—–=:-]+\s*(?=\d)", r"\1 ", text)
    return re.sub(r"(?<=[a-z])\.\)", ")", text).strip()


# ---------------------------------------------------------------- one meaning out of the senses

SHORT = re.compile(r"\b(?:[A-Za-z]|Ph|etc|viz|Dr|Mr|Mrs|St|Nos?|Rs|lit|[Cc]f|fig|pl|sing|Skt|Vol|Sec|Art|Co|Govt|Revd?|Capt|Lat|ft|lbs?|oz|in|yds?|Roxb|Linn|"
                   r"Willd|Wall|Var|var|sp|Dist|Regn?|geom|astr|gram|Jr|Esq|Ltd|Prof|Hon|approx|esp|gen)\.$")
BREAK = re.compile(r"(?<=[^\W\d_][.!?)])\s+(?=[(\"'‘“]?[A-ZĀĪŪṠṬḌ])|(?<=[a-z]{3}\.)\s+(?=[a-z(])|\s*;\s*|\s*[—–]+\s*|(?<=\w)\s*:\s*-+\s*")
FIRST_WORD = re.compile(rf"([^{LETTER}]*)([{LETTER}]+(?:['’-][A-Za-z]+)*)")
EPITHET = re.compile(r"\s+[A-Z][a-z]{2,}(?:um|us|is|ia|ii|ae|ea|ens|ica|ata|osa|ora|ina|ana|ifera|folia|oides|ensis|alis|escens)\b")
GRAMMAR = {"A", "An", "The", "God", "Goddess", "King", "Lord", "Name", "Of", "In", "And", "Or", "For", "To", "By"}
REMARK = re.compile(r"\([^()]*\)")
LONG = 220                                                         # letters of one sense


def clauses(text: str) -> list[str]:
    """Cut at semicolons, dashes and full stops, but not in brackets or after an abbreviation."""
    out, start, depth, at = [], 0, 0, 0
    for match in BREAK.finditer(text):
        for char in text[at:match.start()]:
            depth = max(0, depth + (char in "([") - (char in ")]"))
        at = match.start()
        piece = text[start:match.start()]
        blank = match.group(0).isspace()
        if depth or (blank and SHORT.search(piece) and not (piece.endswith("etc.") and re.match(r"To |A |The |An ", text[match.end():]))):
            continue
        if blank and REMARK.fullmatch(piece.strip()):              # "(astrology) The …" stays together
            continue
        out.append(piece)
        start = match.end()
    out.append(text[start:])
    kept, held = [], ""
    for piece in out:
        piece = piece.strip(" ,;—–-") if re.search(r"\b(?:[A-Z]|etc)\.\s*$", piece) else piece.strip(" .,;—–-")
        if not re.search(rf"[{LETTER}]", piece):
            continue
        if REMARK.fullmatch(piece) and not held:                   # a remark goes with the gloss after it
            held = piece
            continue
        kept.append(f"{held} {piece}".strip())
        held = ""
    if held:                                                       # "The Champaka tree. (tree)"
        kept[-1:] = [f"{kept[-1]} {small(held)}"] if kept else [held]
    return kept


def small(text: str) -> str:
    """Lower the first letter, unless the word is a name: ``(Astrology) The 24th mansion`` → ``(astrology) the 24th mansion``."""
    match = FIRST_WORD.match(text)
    if not match:
        return text
    before, word = match.groups()
    rest = text[match.end():]
    following = re.match(r"\s+[A-Z][a-z]+", rest)
    name = (word in NAMES or (following and f"{word} {following.group(0).strip()}" in NAMES) or MARKED.search(word) or (len(word) > 1 and word.isupper()) or (len(word) == 1 and rest.startswith("."))
            or (word not in GRAMMAR and EPITHET.match(rest)))
    if not name:
        word = word[0].lower() + word[1:]
        if word == "to":                                           # "To See"
            rest = re.sub(r"^ ([A-Z])(?=[a-z]+\b)", lambda m: " " + m.group(1).lower(), rest)
    if "(" in before and ")" in rest:                              # the word after a remark in brackets
        end = rest.index(")") + 1
        rest = rest[:end] + small(rest[end:])
    return before + word + rest


LABEL = re.compile(r"(?:onomatopoetic|interrogative|for emphasis|geography|grammar|ironical|euphemism|astrology|astronomy|algebra|mathematics|figurative|rhetoric)", re.I)


def sense(text: str, number: str = "") -> list[str]:
    """The glosses of one sense, without references, sources and stray numbers."""
    text = SOURCES.sub("", ASIDE.sub("", text))
    text = re.sub(r"^(?:/p\b|[\s/+\]`=।])+(?=[^\s/+\]`=।])|^\)\s*(?=\()|^[A-Z]\s*(?:—\s*)+(?=[A-Z])", "", text)                      # "/ Want of method", "M— — A scented herb"
    if number:                                                     # the number once more: "1 Servant", "3, Vital sap", "(grammar) 8 The letter"
        text = re.sub(rf"^((?:\([^()]*\))?)\W*{re.escape(number)}(?:\s*[.),]\s*|\s+(?=[(A-Z]))", r"\1 ", text).strip()
    text = re.sub(r"^\W*\d{1,2}\s*[.)]\s+(?!\d)|^\W*[1-9](?:\s*[.,]+)?\s+(?=[A-Z][a-z])", "", text)
    text = re.sub(r"^(\d+)\s*;\s*(?=(?:[A-Z][a-z]+dred|[A-Z][a-z]+(?:teen|ty)|Twelve|Eleven|Ten)\b)", "", text)   # "94; Ninety-four"
    text = re.sub("\\s*=?\\s*[\u0b01-\u0b7f][\u0b00-\u0b7f\\s]*", " ", text)
    text = re.sub(r"\(\s*\)|\[\s*\]|‖", " ", text)
    if text.count("(") != text.count(")"):
        text = re.sub(r"^([^()]*)\)", r"\1", text)
        if text.count("(") > text.count(")"):
            text = re.sub(r"\(([^()]*)$", r"(\1)", text) if re.search(r"\([^()]{1,60}$", text) else re.sub(r"\((?=[^()]*$)", "", text)
    if whole := re.fullmatch(r"\W*\(([^()]*)\)\W*", text):         # "(measure of distance)"
        text = "" if LABEL.fullmatch(whole[1].strip(" .")) else whole[1]
    return [small(c) for c in clauses(SPACES.sub(" ", text).strip())]


def shorten(glosses: list[str]) -> list[str]:
    """An article is cut to its first glosses, and a long sentence at a comma or a word."""
    out, size = [], 0
    for gloss in glosses:
        if out and size + len(gloss) > LONG:
            break
        if len(gloss) > LONG + 60:
            stop = max(gloss.rfind(", ", 90, LONG), gloss.rfind(" (", 90, LONG))
            stop = stop if stop > 0 else gloss.rfind(" ", 0, LONG)
            gloss = gloss[:stop].rstrip(" ,;") + " …"
        out.append(gloss)
        size += len(gloss)
    return out


def meaning(senses: list[tuple[str, str]], most: int = 0) -> str:
    """Join ``(number, English)`` of an entry; ``;`` divides senses, and glosses of one sense where there is only one.

    ``most`` cuts the list of senses, for a meaning that is printed under another word.
    """
    parts, seen, size = [], set(), 0
    several = sum(1 for _, text in senses if text.strip()) > 1
    for number, text in senses:
        glosses = []
        for gloss in shorten(sense(text, number)):
            if gloss.lower() not in seen:
                seen.add(gloss.lower())
                glosses.append(gloss)
        if glosses:
            part = (", " if several and all(len(g) < 60 for g in glosses) else "; ").join(glosses)
            if most and parts and size + len(part) > most:
                parts.append("…")
                break
            parts.append(part)
            size += len(part) + 2
    return "; ".join(parts)
