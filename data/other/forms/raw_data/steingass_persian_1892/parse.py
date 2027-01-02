"""Read one article of Steingass's dictionary into its parts.

Layout of an article::

    LETTER  Persian spelling, roman spelling(s) [, a further pair …] (remark on the word), Meanings; — word of the
    same letters with other vowels, Meanings; [phrase with that word, Meaning; — phrase, Meaning;] — next word …

``mark`` turns DSAL's HTML into one line of text in which ``{i:…}`` is italic (words in roman letters), ``{p:…}``
Arabic script, ``{g:…}`` Greek and ``{h:…}`` Hebrew; ``⟧`` stands where DSAL ends the headword.  Nothing here
changes a word of the text.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from extract import HERE, read_table
from script import fits, misfit

TAG = {"i": "i", "pa": "p", "at": "g", "iw": "h"}
ITEM = re.compile(r"\{([ipgh]):([^{}]*)\}")
ENGLISH = re.compile(r"(?:i\. ?e|e\. ?g|viz|q\. ?v|m\. ?c|v\. ?n|&c|met|lit|N\. ?B)\.?")


def _small(match: re.Match) -> str:
    return match.group(1).upper() if re.fullmatch(r"(?:\w\.)+|[a-z]{1,3}\.?", match.group(1)) else match.group(1)


def _italics(match: re.Match) -> str:
    """Brackets, dashes and stops stand outside the italics, and so do "i.e." and the like."""
    out = []
    for piece in re.split(r"([()\[\]]|[;:]|\s*—\s*|(?<=\w)\.$|^\s*=\s*)", match.group(1)):
        words = piece.strip()
        if not words:
            out.append(piece)
        elif re.fullmatch(r"[()\[\];:—.]|\s*—\s*", piece) or ENGLISH.fullmatch(words) or not re.search(r"\w", words):
            out.append(piece)
        else:
            lead, trail = re.match(r"[\s,]*", piece).group(), re.search(r"[\s,]*$", piece).group()
            out.append(f"{lead}{{i:{words.strip(' ,')}}}{trail}")
    return "".join(out)


def mark(html: str) -> tuple[str, str]:
    """(letter before the article, the article as marked text)."""
    text = unicodedata.normalize("NFC", html)
    text = re.sub(r"^<c>.*?</c>\s*|<img[^>]*>|<\?>", "", text)
    letter = ""
    if found := re.match(r"\s*<lang>(.*?)</lang>\s*(\(\?\)\s*)?", text):
        letter, text = re.sub(r"<[^>]*>|[\s.]", "", found.group(1)) + ("?" if found.group(2) else ""), text[found.end():]
    text = re.sub(r"<smallcaps>(.*?)</smallcaps>", _small, text)
    text = text.replace("<hw>", "").replace("</hw>", "⟧")
    for _ in range(3):
        text = re.sub(r"<(i|pa|at|iw)>([^<>]*)</\1>", lambda m: "{%s:%s}" % (TAG[m.group(1)], m.group(2).strip()), text)
    text = re.sub(r"\{i:([^{}]*)\}", _italics, text)
    text = re.sub(r"\{\w:\}", "", text)
    text = re.sub(r"\s+", " ", text)
    for _ in range(2):
        text = re.sub(r"\{i:([^{}]*)\} \{i:([^{}]*)\}", r"{i:\1 \2}", text)
    text = re.sub(r"\s+([,;:.⟧)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    return letter, english_apostrophes(text).strip()


def english_apostrophes(marked: str) -> str:
    """DSAL types one sign for the hamza of Arabic words and for the English apostrophe: "Jewʼs", "donʼt", "lambsʼ flesh"."""
    pieces = re.split(r"(\{[ipgh]:[^{}]*\})", marked)
    return "".join(piece if n % 2 else re.sub(r"(?<![^\W_a-zA-Z])\b([A-Za-z]+)ʼ(?=(?:s|t|d|ll|re|ve)\b(?!ʼ)|-nine)|(?<![^\W_a-zA-Z])\b([A-Za-z]+s)ʼ(?![^\W_])",
                                              lambda m: (m.group(1) or m.group(2)) + "'", piece) for n, piece in enumerate(pieces))


def plain(marked: str) -> str:
    """The marked text without its markup."""
    return re.sub(r"\s+", " ", ITEM.sub(r"\2", marked).replace("⟧", "")).strip()


CLOSE = {"(": ")", "[": "]"}


def closing(text: str, start: int) -> int | None:
    """Index just after the bracket that closes ``text[start]``; None if it is never closed."""
    stack = []
    for i in range(start, len(text)):
        ch = text[i]
        if ch in CLOSE:
            stack.append(CLOSE[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
    return None


# ------------------------------------------------------------------------------------------- spellings

@dataclass
class Form:
    """One printed spelling of a word."""

    persian: str                                            # as DSAL has it; that of the form before it if none is printed
    roman: str
    label: str = ""                                         # printed before it: "fem.", "pl.", "in P.", "for", "or" …
    remarks: list[str] = field(default_factory=list)        # brackets and the like after it: "v.n. 4 of {p:فوق}"
    own_persian: bool = True


LABEL = re.compile(
    r"(?P<label>(?:(?:and|or|also|in|mostly|commonly|more commonly|usually|vulg|vulgarly|properly|more properly|corrupted to|corruptly"
    r"|pronounced|written|sometimes|generally|for|fem|pl|f|dual|du|imp|imper|caus|pass|sing|[PATHGSMZ])\.?,?\s+)+)(?=\{[ip]:)"
)
OF = re.compile(                                            # a remark without brackets: ", pl. of {p:…} q.v.,"
    r"(?:P\.\s)?(?:v\.\s?n\.|pl\.|fem\.|f\.|dim\.|imp\.|imper\.|caus\.|du\.|dual|comp\.|superl\.|pass\.)(?:\s\d+)?(?: of,? and =| of,?|,)"
    r"(?:\s(?:and|or|P\.|A\.|the (?:preceding|following|next|last)))*(?:\s?\{[pi]:[^{}]*\})*(?:,? q\.\s?v\.)?"
)
REMARK = re.compile(                                        # brackets that speak of the word and not of its meaning
    r"\((?:[PASZGTMHL]\.(?:\s|$)|in (?:[PASZGTMHL]\.|Z)|v\.\s?n|pl\b|fem\b|f\.|dim\b|du\b|dual|imp|caus|pass|prohib|for\b|from\b|fr\.|by\b|also\b|or\b|cf\b|see\b|="
    r"|corr|vulg|more\b|prop|comp|superl|as if|a? ?contraction|contracted|pronounced|written|called|q\.|sing|ut supra|\{|\?|probably|perhaps|part|agent|noun|infin|abbrev|another|an? (?:old|corrupt|form))"
)


def _alternatives(pieces: list[tuple[bool, str]], split) -> list[str]:
    """Readings of a row of words of which some stand in round brackets: "wā-juda (judah) kardan" → with each of them."""
    whole = [" ".join(text for aside, text in pieces if not aside)]
    for i, (aside, text) in enumerate(pieces):
        if not aside:
            continue
        before = " ".join(t for a, t in pieces[:i] if not a)
        after = " ".join(t for a, t in pieces[i + 1:] if not a)
        for other in re.split(r",\s*|\s+or\s+", text):
            other = re.sub(r"^or\s+", "", other).strip()
            if not other:
                continue
            count = len(split(other))
            places = split(before)
            if count >= len(places):
                kept = ""
            else:
                kept = before[:places[-count][0]]
            whole.append(" ".join(f"{kept}{other.lstrip('-') if kept.endswith('-') else other} {after}".split()))
    return list(dict.fromkeys(whole))


def _words(roman: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"[^\s\-]+", roman)]


def _persian_words(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\S+", text)]


PERSIAN_RUN = re.compile(r"(?:\{p:[^{}]*\}|\(\{p:[^{}]*\}\))(?:\s*(?:\{p:[^{}]*\}|\(\{p:[^{}]*\}\)))*")
ROMAN_RUN = re.compile(r"\{i:[^{}]*\}(?:,?\s*(?:\((?:or )?\{i:[^{}+]*\}(?:,? (?:or )?\{i:[^{}]*\})*\)|(?<=\))\s*\{i:[^{}]*\}))*")


def _run(text: str) -> list[tuple[bool, str]]:
    out = []
    for m in re.finditer(r"(\()?((?:or )?\{[ip]:[^{}]*\}(?:,? (?:or )?\{[ip]:[^{}]*\})*)\)?", text):
        out.append((bool(m.group(1)), plain(m.group(2))))
    return out


def read_forms(text: str, persian: str = "") -> tuple[list[Form], int]:
    """The spellings at the beginning of ``text``, and the place where the meanings begin.

    ``persian`` is the Persian spelling of the headword, for words of other vowels inside its article."""
    found: list[Form] = []
    native, own, label, i, end = [persian], False, "", 0, 0
    while i < len(text):
        gap = re.compile(r"[\s,⟧]*").match(text, i)
        j = gap.end()
        in_head = "⟧" in text[j:]
        if name := LABEL.match(text, j):
            label, i = name["label"].strip(" ,"), name.end()
            continue
        if run := PERSIAN_RUN.match(text, j):
            follows = re.compile(r"\s*,?\s*(?:\{i:|\((?!\{i:))").match(text, run.end())
            if found and not in_head and not (follows and "{i:" in text[run.end():run.end() + 40]):
                break
            pieces = _run(run.group())
            if any(aside for aside, _ in pieces):           # such a run stands in the order of the screen, from left to right
                pieces = pieces[::-1]
            native, own, i = _alternatives(pieces, _persian_words), True, run.end()
            if in_head and not re.compile(r"[\s,]*(?:\{i:|\()").match(text, i):
                found.append(Form(native[0], "", label))
                label, end = "", i
            continue
        if run := ROMAN_RUN.match(text, j):
            if found and not in_head and not label and not own \
                    and not (text[i:j].strip() == "," and re.match(r"\{i:[^{}\s]*\}(?: ?\([^()]*\))?,? *(?=[A-Z(\"])", text[j:])):
                break
            readings = []
            for k, reading in enumerate(_alternatives(_run(run.group()), _words)):
                for single in re.split(r",\s*|\s+or\s+", reading):
                    if single.strip():
                        readings.append((k, single.strip()))
            for k, single in readings:
                found.append(Form(native[min(k, len(native) - 1)] if own or found else native[0], single, label, own_persian=own))
            label, own, i = "", False, run.end()
            end = i
            continue
        if text.startswith("(", j) and found:
            stop = closing(text, j)
            if stop is None:
                break
            before_comma = text[i:j].strip(" ⟧") == "" and not re.match(r"\s*[a-z]", text[stop:])
            if in_head or before_comma or REMARK.match(text, j):
                found[-1].remarks.append(text[j + 1:stop - 1].replace("⟧", ""))
                i = end = stop
                continue
            break
        if found and (remark := OF.match(text, j)) and remark.group().strip():
            found[-1].remarks.append(remark.group().strip(" ,"))
            i = end = remark.end()
            continue
        break
    if label and found:
        found[-1].remarks.append(label)
    return found, max(end, text.find("⟧") + 1 if "⟧" in text else 0)


# --------------------------------------------------------------------------------------------- meanings

@dataclass
class Word:
    """A word with its meanings: the headword, or another word inside its article.

    ``kind``: "head"; "letters", a word written with the headword's letters or with Persian letters of its own;
    "formed", a word formed from the headword; "homonym", a meaning that the book derives from another word:
    "(pl. of {i:kumm}) sleeves".  ``part`` is the number of its part of the article, "3", or "3b" for a homonym in it.
    """

    forms: list[Form]
    meanings: list[str] = field(default_factory=list)       # marked text, one item for each part between dashes
    phrases: list[str] = field(default_factory=list)        # marked text: "{i:qadam zadan}, To walk"
    kind: str = "head"
    part: str = ""


@dataclass
class Article:
    page: int
    number: int
    letter: str
    words: list[Word]


def segments(text: str) -> list[tuple[bool, str]]:
    """The parts of an article between its dashes: (inside square brackets?, text)."""
    out, start, i, inside = [], 0, 0, False

    def flush(stop: int) -> None:
        nonlocal start
        if (part := text[start:stop].strip(" ;,")) not in ("", ".", "also"):
            out.append((inside, part))

    while i < len(text):
        ch = text[i]
        if ch == "(" and (stop := closing(text, i)):
            i = stop
            continue
        if ch in "[]" or ch == "—" and re.match(r"—[\s.\d-]*(?:[\[(]|also\s|for\s|[A-Z\"]|\{[ip]:)", text[i:]):
            flush(i)
            inside = ch == "[" and closing(text, i) is not None if ch in "[]" else inside
            start = i + 1
        i += 1
    flush(len(text))
    return out


# what makes a phrase and not a word: ba-zūdī "with speed", al-amān, ṣāḥibuʼl-maʻūnat, subḥāna-hu, birinji shamāla
PHRASE = re.compile(
    r"^(?:ba|bā|bi|be|az|al|fa|fī|li|lā|wa|na|la|ka|īn|ān|ai|ki|ṣāḥibi|arbābi|ahli)-|^a([^aeiouāīū\W]|s̤|t̤|z̤|sh)-\1"
    r"|^ʼ|ʼa?(?:[^aeiouāīūʼ\W]|s̤|t̤|z̤|sh)-|(?:hu|hi|hā|hum|mā)$|(?<![ḵg̠ẖ])[^ā]i-(?!wār)|ʼi-|[^ā]u-"
)


def formed(roman: str, heads: list[str]) -> bool:
    """Whether ``roman`` is a word formed from one of the headword's forms: bī-adabī from bī-adab, barbat̤-zan."""
    if re.search(r"\s", roman) or PHRASE.search(roman):
        return False
    for head in heads:
        stem = "-?".join(map(re.escape, re.sub("ah?$", "", head).replace("-", "")))
        if len(head) > 2 and re.search(rf"(?:^|-){stem}(?:ah?-|a?-|a?[gj]?ʼ?[īāa]\w*$|w[aā]r|n[aā]k|ist[aā]n|$)", roman):
            return True
    return False


# the headword with a pronoun or ending, no word of its own: az-ash "from that time"
ENDINGS = {"azash", "rūsh", "zānūm", "nādāniyam", "guẕāsht", "ish", "um", "an", "-ash"}


def word_kind(forms: list[Form], spelled: list[str], heads: list[str], inside: bool) -> str:
    """"letters", "formed", or "" for a phrase.  Square brackets hold phrases and words formed from the headword.

    One letter may differ: {i:ḵẖowedan} stands under خوییدن {i:ḵẖwayīdan}."""
    first = forms[0]
    if first.roman in heads and any(re.search("[dt]an$", f.roman) for f in forms[1:]):           # "mag̠ẖlat̤a (bastan, dādan), To deceive"
        return ""
    if not inside and first.own_persian:
        return "letters" if first.roman and not re.search(r"\s", first.roman) else ""
    if not inside and any(fits(persian, first.roman) for persian in spelled):
        return "letters"
    if formed(first.roman, heads):
        return "formed"
    near = not inside and len(forms) == 1 and re.fullmatch(r"\w+", first.roman) and first.roman not in ENDINGS
    return "letters" if near and min(misfit(persian, first.roman) for persian in spelled) <= 1 else ""


LANGUAGE = r"(?:S|Z|G|Gr|H|T|A|Ar|P|M|Heb|Syr|Pehl|E|Engl|Fr|It|L|R)"
ORIGIN = re.compile(                                        # "(pl. of {i:kumm}) sleeves", "(S. {i:ābhā}) lustre", "(H.) a gardener"
    rf"\((?:(?:probably |perhaps |poet\. |vulg\. |m\.c\. )?(?:for|from)|(?:{LANGUAGE}\. )?(?:(?:[Ii]mp(?:erative)?|pl|fem|f|dim|du|dual|part|pret|ag|comp|superl|caus|prohib|abbreviat\w*"
    rf"|contract\w*|shortened|corr\w*|v\. ?n|imper|infin|inf|noun)\b\.?[^(){{}}]*)(?:of|from|for)|{LANGUAGE}\.(?:,? (?:and )?{LANGUAGE}\.)*)"
    rf"(?: (?:{LANGUAGE}\. |the )?(?:\{{[pigh]:|(?:preceding|following|next)\b)[^()]*(?:\([^()]*\)[^()]*)*)?\)"
)

ANOTHER = re.compile(                                       # at the beginning of a part: "— for {i:bīm ār} (imp. of {i:āwardan}), Fear thou"
    r"(?:((?:for|contraction of) (?:[A-Z]\. )?\{[ip]:[^{}]*\}(?: \{i:[^{}]*\})?(?: \([^()]*\))?),"
    r"|\((prob\. for \{[ip]:[^()]*)\),) "
)


def homonyms(text: str, rows: list[dict[str, str]] = (), whole: bool = True) -> list[tuple[str, str]]:
    """Split a meaning where another word begins: [(remark or "", meaning), …].

    The book tells such a word by a remark on its origin, or it gives no sign; splits.csv has the latter.  ``whole``: the
    meaning is the first of its word, so that a remark at its beginning belongs to the word itself."""
    out, start, remark, i = [], 0, "", 0
    if not whole and (own := ANOTHER.match(text)):
        out, start, remark, i = [["", ""]], own.end(), own.group(1) or own.group(2), own.end()
    while i < len(text):
        if text[i] == "(" and (stop := closing(text, i)):
            if re.search(r"(?:^|;)\s*$", text[:i]) and (i or not whole) and ORIGIN.fullmatch(text[i:stop]) \
                    and re.match(r",?\s*[^\s;,.)\]]", text[stop:]):
                out.append([remark, text[start:i].strip(" ;,")])
                remark, start = text[i + 1:stop - 1], stop
            i = stop
            continue
        i += 1
    out.append([remark, text[start:].strip(" ;,")])
    for row in rows:
        for piece in list(out):
            if (start := piece[1].find(row["From"])) < 0:
                continue
            stop = piece[1].index(row["Until"], start) if row["Until"] else len(piece[1])
            passage, before, after = piece[1][start:stop].strip(" ;,"), re.sub(r"(?:[\s;,—]|, or)*$", "", piece[1][:start]), piece[1][stop:]
            own = re.match(r"\(((?:[^()]|\([^()]*\))*)\),?\s*", passage) or ANOTHER.match(passage)
            piece[1] = "; ".join(filter(None, [before, after]))
            out.append([row["Remark"] or own.group(1) if own or row["Remark"] else "", passage[own.end():] if own else passage])
            break
    return [(remark, meaning) for n, (remark, meaning) in enumerate(out) if meaning or not n]


def readings() -> dict[tuple[int, int], list[dict]]:
    """Headwords that the book prints in Persian letters alone, with a roman spelling."""
    return read_table(HERE / "unprinted.csv")


READINGS = readings()
SPLITS = read_table(HERE / "splits.csv")


def prepared(page: int, number: int, text: str) -> str:
    """The marked article with the spellings that the book leaves out, and with its bracketed first words in their place."""
    for reading in READINGS.get((page, number), ()):
        text = text.replace("{p:%s}" % reading["DSAL"], "{p:%s} {i:%s}" % (reading["Persian"], reading["Roman"]), 1)
    # "{p:طبور} ({p:قریۀ} {i:qaryaʼi}) {i:t̤abūr}": the words before the headword stand in brackets
    text = re.sub(r"^\{p:([^{}]*)\} \(\{p:([^{}]*)\} \{i:([^{}]*?)(-?)\}\) \{i:",
                  lambda m: "{p:%s %s} {i:%s%s" % (m.group(2), m.group(1), m.group(3), m.group(4) or " "), text)
    text = re.sub(r"^(\{p:[^{}]*\}) (\(for \{p:[^{}]*\}\)) (\{i:[^{}]*\})", r"\1 \3 \2", text)
    text = re.sub(r"— \(\{i:([^{}]*)\}\) \{i:", r"— {i:\1 ", text)                     # "— (abū) nuʻaim, White bread"
    text = re.sub(r"— \(in P\.\) \{i:", "— P. {i:", text)
    text = re.sub(r"\{i:([^{}]*), = ([^{}]*)\} \+ ([^,]*)", r"{i:\1} (= {i:\2} + \3)", text)       # "kim, = ki + the pronominal affix"
    text = re.sub(r"— \((du|pl)\.\) (\{i:[^{}]*\})", r"— \2 (\1.)", text)
    persian = re.match(r"\{p:([^{}]*)\}", text)
    double = "ʻʻ" if persian and "ع" in persian.group(1) else "ʼʼ"
    return re.sub(r"\{i:[^{}]*\w\"[^{}]*\}", lambda m: re.sub(r'(?<=\w)"(?=\w|[^"]*$)', double, m.group()), text)


def owner(words: list[Word], roman: str) -> Word:
    """The word that a phrase belongs to: the last one before it that it contains.  A phrase with a word that can have
    several origins goes to the first of them; entries.py shares such phrases out by their meanings."""
    for word in reversed(words):
        if word.kind != "homonym" and any(f.roman and re.search(rf"(?<!\w){re.escape(f.roman)}(?![\w])", roman) for f in word.forms):
            return word
    return next(word for word in reversed(words) if word.kind not in ("formed", "homonym"))


def read_article(page: int, number: int, html: str) -> Article:
    letter, text = mark(html)
    text = prepared(page, number, text)
    forms, at = read_forms(text)
    words, last, within = [Word(forms)], None, False
    spelled = list(dict.fromkeys(f.persian for f in forms if f.persian))
    heads = list(dict.fromkeys(f.roman for f in forms if f.roman))
    for n, (inside, part) in enumerate(segments(text[at:].strip(" ,;:")), 1):
        start = re.sub(r"^[-.\d\s]+(?=\{i:)", "", part)
        new, stop = read_forms(start, spelled[0] if spelled else "") if re.match(r"(?:also |\(|P\. )?\{[ip]:|(?:also|or)\s", start) else ([], 0)
        kind = word_kind(new, spelled, heads, inside) if n > 1 and new and stop and not re.match(r"\s*\{i:", start[stop:]) else ""
        if not inside and last and last.kind == "formed" and (within or ORIGIN.match(start)):    # "[ṣad-wai, A hundred fold;] — (for {i:o}) He"
            last = None
        within = inside
        if kind:
            last = Word(new, [start[stop:].strip(" ,;")], kind=kind, part=str(n))
            words.append(last)
            heads += [f.roman for f in new if kind == "letters" and f.roman]
        elif n > 1 and new or inside:
            owner(words, new[0].roman if new else "").phrases.append(start)
            last = None
            continue
        else:
            last = last or next(word for word in reversed(words) if word.kind != "formed")
            if n == 1 and (own := ORIGIN.match(start)) and forms:       # "aḥādīs̤, (pl. of {i:ḥadīs̤}) News"
                forms[-1].remarks.append(own.group()[1:-1])
                start = start[own.end():].strip(" ,;")
            last.meanings.append(start)
        first, *rest = homonyms(last.meanings.pop(), SPLITS.get((page, number), ()), not last.meanings)
        last.meanings += [first[1]] if first[1] else []
        for k, (remark, meaning) in enumerate(rest):
            model = last.forms[0]
            words.append(Word([Form(model.persian, model.roman, remarks=[remark] if remark else [], own_persian=False)], [meaning], kind="homonym", part=f"{n}{'bcdefghij'[k]}"))
    return Article(page, number, letter, words)
