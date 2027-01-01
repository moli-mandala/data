"""Read the HTML of an entry: repair typing errors, split it into runs of one style, find the run-on compounds."""

from __future__ import annotations

import re
import unicodedata

from kannada import roman, syllables

KN = "\u0c80-\u0cff\u200c\u200d"
KANNADA = f"[{KN}]"

# broken tags, and letters that the typists took for others wherever they stand together
REPAIRS = (
    ("<ದಿಮಿ</kn>", "<kn>ದಿಮಿ</kn>"),
    ("<ಕಲ್ಯ, ನಿನ್ನೆ</kn>", "<kn>ಕಲ್ಯ, ನಿನ್ನೆ</kn>"),
    ("<knಪೊಸಯಿಸು</kn>", "<kn>ಪೊಸಯಿಸು</kn>"),
    ("<ಮಸಮಸಕನೆ.</kn>", "<kn>ಮಸಮಸಕನೆ.</kn>"),
    ("ಕಡುಪ್ಪು,/kn>", "ಕಡುಪ್ಪು,</kn>"),
    ("<kn >", "<kn>"),
    ("</n>", "</kn>"),
    ("<Kn>", "<kn>"),
    ("</Kn>", "</kn>"),
    ("</kn</b>", "</kn></b>"),
    ("</i >", "</i>"),
    ("<kw>", "<kn>"),
    ("</kw>", "</kn>"),
    ("Pp. <kn>ಒಡರ್ದು", "P. p. <kn>ಒಡರ್ದು"),
    ("P. p: <kn>ಊಳಿ.", "P. p. <kn>ಊಳಿ."),
    ("P ps. <kn>ಸೀನ್ತು", "P. ps. <kn>ಸೀನ್ತು"),
    ("ಚ್ಫ", "ಚ್ಛ"),
    ("ಸ್ರ್ತ", "ಸ್ತ್ರ"),
    ("ಸ್ಧ", "ಸ್ಥ"),
    ("ಧ್ಭ", "ದ್ಭ"),
    ("ಾಾ", "ಾ"),
    ("(M ḍb.", "(Mḍb."),
    ("Śmḍ.", "Śmd."),
    ("My.</i>", "My</i>."),
)
# an abbreviation without its full stop, or with another sign: "Tu <kn>ತೂಂಟು</kn>", "(My: cf. …)", "Bp, 2, 46", "Mhr., H)"
NO_STOP = re.compile(
    r"(?:(?<=[(\[;,.])|(?<=[;,.] ))(?:(?P<language>T|M|Te|Tu|Mhr|H)(?:[:;,]?(?= *<kn>)|(?= also <kn>)|(?=[);,]))"
    r"|(?P<work>My|Śmd|Hlā|Nr|Si|Ct|Bp|Śm|Śs)(?:[:;,-]?(?= ?\d)|:?(?= also| I\b| *<i>cf| *<kn>)|:?(?=[);,])))"
    r"|(?<=</kn> )(?P<after>Śmd|Hlā)(?=[,)] |\)| (?:I|Dh)\b)"
)


def clean(html: str) -> str:
    for typed, right in REPAIRS:
        html = html.replace(typed, right)
    html = re.sub(r"(</span>|/span>)\.?\s*$", "", html.rstrip())
    html = unicodedata.normalize("NFC", html.replace("&lt;", "<").replace("&gt;", ">"))
    html = NO_STOP.sub(lambda found: (found["language"] or found["work"] or found["after"]) + ".", html)
    html = re.sub(rf"\bfem\.(?=\s*(?:<[^>]+>\s*)*{KANNADA})", "feminine", html)
    # A stray blank before the two old letters, as in ಅಮ್ಬೇ ಱು. No word begins with ೞ, and few begin with ಱ (ಱೆಕ್ಕೆ, ಱಾಟಾಳ).
    html = re.sub(rf"(?<={KANNADA}) +(?=ೞ|ಱ(?!ೞ|ಾ|ಂಚ|ೆಕ್ಕ|ೆಪ್ಪ|ೆಟ್ಟ|ೊಜ್ಜ|ೋಡ))", "", html)
    # The sign for r before a consonant was typed before the syllable that it follows: ರ್ಕ for ಕರ್.
    html = re.sub(rf"(?<!{KANNADA})ರ್([ಕ-ಹೞ][ಾ-ೌ]?)(?![ಾ-ೌ್])", r"\1ರ್", html)
    return re.sub("ರ್(?!ಋ)([ಅ-ಔ])", r"\1ರ್", html)


def plain(html: str) -> str:
    return re.sub("<[^>]+>", "", clean(html)).strip()


def runs(html: str) -> list[tuple[str, str]]:
    """[(style, text)]: k Kannada script (whatever else it is), b bold, i italic, s small number, t plain text."""
    out: list[tuple[str, str]] = []
    opened: list[str] = []
    for tag in re.finditer(r"<(/?)(kn|i|b|sub|sc)>|([^<]+|<)", clean(html)):
        closing, name, text = tag.groups()
        if text is None:
            if not closing:
                opened.append(name)
            elif name in opened:
                del opened[len(opened) - 1 - opened[::-1].index(name)]
            continue
        style = next((s for tag_name, s in (("kn", "k"), ("sub", "s"), ("b", "b"), ("i", "i")) if tag_name in opened), "t")
        not_closed = style == "k" and re.search("[a-z]{3}", text)              # English in a Kannada tag
        if not_closed:
            parts = re.split(rf"([A-Za-z(][^{KN}]*)", text)
        else:
            parts = [text] if style == "k" else re.split(f"({KANNADA}+)", text)
        for part in parts:
            if part:
                if not_closed:
                    own = "t" if re.search("[A-Za-z]", part) else "k"
                else:
                    own = "k" if "\u0c80" <= part[0] <= "\u0cff" else style
                if out and out[-1][0] == own:
                    out[-1] = (own, out[-1][1] + part)
                else:
                    out.append((own, part))
    return out


def flat(html: str) -> tuple[str, str]:
    """The text, and a string of the same length with the style of each character."""
    pieces = runs(html)
    return "".join(text for _, text in pieces), "".join(style * len(text) for style, text in pieces)


def headword(html: str) -> tuple[str, str]:
    """(what stands in bold at the start of an entry, the rest), both as HTML."""
    html = clean(html).strip()
    bold = re.match(r"<b>(.*?)</b>(\s*or\s*<sub>\d</sub>)?", html, re.S)
    return (bold[1] + (bold[2] or ""), html[bold.end() :]) if bold else ("", html)


def depths(text: str) -> list[int]:
    """How many parentheses enclose each character. One without its partner does not count."""
    waiting, pair = [], {}
    for at, char in enumerate(text):
        if char == "(":
            waiting.append(at)
        elif char == ")" and waiting:
            pair[waiting.pop()] = at
    closing, depth, out = set(pair.values()), 0, []
    for at in range(len(text)):
        if at in closing:
            depth -= 1
        out.append(depth)
        if at in pair:
            depth += 1
    return out


def _letters(kannada: str) -> str:
    return roman(re.sub(f"[^{KN} ]", "", kannada).strip())


def _akin(word: str, head: str) -> bool:
    """Do two words begin alike? A compound begins with the headword or a sandhi form of it."""
    one, other, same = _letters(word), _letters(head), 0
    while same < min(len(one), len(other)) and one[same] == other[same]:
        same += 1
    return same >= max(2, min(4, len(other) - 1))


def _inflected(word: str, head: str) -> bool:
    """Is a word only a case or verb form of the headword?"""
    one, other, same = _letters(word), _letters(head), 0
    while same < min(len(one), len(other)) and one[same] == other[same]:
        same += 1
    return same >= len(other) - 1 and bool(ENDING.fullmatch(one[same:]))


REFERENCE_BEFORE = re.compile(
    r"(?:\bs\.|\be\.|\bcf\.|\bg\.|\bP\. ?ps?\.|\b(?:T|M|Te|Tu|Mhr|H|Sk|E|N|r)\.)\s*$"
)
NOT_A_MEANING = set("see cf etc or and o as in of i e rep also viz".split())
# what an inflected form of the headword adds to it; such a form is no compound
ENDING = re.compile(
    r"(?!kaḷa$)[yv]?[aeiouāēīōū]{0,2}n?(?:(?:gaḷ|kaḷ|dir)(?:u|iṁ|ige|annu)?)?"
    r"(?:[aiu]?(?:ṁ|m|d?alli|al|āgi|inda|[nḷr]u?|k?ke|g?ge|n?a|va|d[aeiu]|si|sida|tu|t[aei]))?"
)


def compound_starts(text: str, style: str, head: str) -> list[int]:
    """Where the compounds and phrases begin that run on inside an entry.

    A dash introduces them ("—ಅಕ್ಕತಂಗಿ. -ತಂಗಿ. elder and younger sister"), but it was not always printed.
    """
    inside, out, size = depths(text), [], len(text)
    for dash in re.finditer("—|-", text):
        at = dash.start()
        if inside[at]:
            continue
        before = text[:at].rstrip(" [")[-1:]
        after = at + 1
        while after < size and text[after] in " -\u2009":
            after += 1
        if after >= size or not re.match(KANNADA, text[after]):
            continue
        if dash[0] == "—":
            out.append(at)
            continue
        word = re.match(f"[{KN} ]*", text[after:])[0]
        if style[at] != "k" and (not before or before in ".)]?!"):
            out.append(at)
        elif style[at] == "k" and (not before or before in ".?!") and _akin(re.match(f"[{KN} .-]*", text[after:])[0], head):
            out.append(at)
        elif text[at - 1] in " -,;[" and not head.startswith("-") and len(syllables(word)) > len(syllables(head.strip(" -"))):
            # after a comma, or where the full stop is missing: "ಈಜಾಡು, …), -ಈಜ ಬೀೞು. to begin to swim"
            told = re.match(r"\.|,? ?[-—=]" + ("|[a-z]" if word.endswith(" ") else ""), text[after + len(word) :])
            if told and _akin(word, head) and len(word.split()) <= 4:
                out.append(at)
    # "=" was typed for a dash before a compound with its analysis: "a grey head (My.). = ನರೆದೋಱು. -ತೋಱು. grey hair to appear"
    for sign in re.finditer(rf"(?<=[.)\]] )(?==\s*({KANNADA}[{KN} ]*)\.\s*-\s?({KANNADA}[{KN} ]*)\.)", text):
        at, word = sign.start(), sign[1]
        if not inside[at] and at not in out and _akin(word, head) and _ends_in(word, sign[2]):
            out.append(at)
    marked = sorted(out)
    unmarked = rf"(?<=[.)\]])\s*(?=([{KN} ]+)\.(?:\s*-[{KN} ]+\.)*\s+[a-z]{{2,}})"
    for found in re.finditer(unmarked, text):
        at, word = found.end(), found[1].strip()
        if at >= size or inside[at] or style[at] != "k":
            continue
        since = text[max((m for m in marked if m < at), default=0) : at]
        if "=" not in since and not re.search(r"(?<![^\W\d_])[a-z]{2,}", since):
            continue                                             # another spelling of the word before it
        if REFERENCE_BEFORE.search(text[:at]):
            continue
        if len(word.split()) > 4 or not _akin(word, head) or _letters(word) == _letters(head):
            continue
        meaning = re.match(rf"(?:-[{KN} ]+\.\s*)*([a-z]+)", text[at + len(found[1]) + 1 :].lstrip())
        if not (meaning and meaning[1] in NOT_A_MEANING):
            out.append(at)
    out = sorted({*out, *_without_stops(text, style, head, inside, sorted(out))})
    more, analyses = _told_by_what_follows(text, style, head, inside, out)
    out = sorted({*out, *more} - analyses)
    return [at for at, following in zip(out, [*out[1:], size]) if text[at:following].strip(" -—[")]     # "— -ಹಿಂಗಚ್ಚೆ"


def _without_stops(text: str, style: str, head: str, inside: list[int], starts: list[int]) -> list[int]:
    """Compounds that neither a dash nor full stops mark: "ಅಕ್ಕಿನುಚ್ಚು broken rice", "ಅಚ್ಚುಗೋಲು. -ಕೋಲು a pin …"."""
    out = []
    word_and_part = rf"(?<=[.)\]])\s*(?=([{KN}]+(?: [{KN}]+)*)((?:\.?\s*-\s?[{KN} ]+)*)\.?\s+([a-z]{{2,}}|a\b))"
    for found in re.finditer(word_and_part, text):
        at, word, part = found.end(), found[1], found[2]
        if at >= len(text) or inside[at] or style[at] != "k" or at in starts or re.search(r"-\s*$", text[:at]):
            continue
        if REFERENCE_BEFORE.search(text[:at]) or found[3] in NOT_A_MEANING or not _akin(word, head) or _letters(word) == _letters(head):
            continue
        last = max((start for start in starts if start < at), default=0)
        since = "".join(char if not inside[last + n] else " " for n, char in enumerate(text[last:at]))
        if not ("=" in since or re.search(r"(?<![^\W\d_])[a-z]{2,}", since)):
            continue
        longer = len(syllables(word)) > len(syllables(head.strip(" -")))
        if len(word.split()) <= (4 if part else 2) and longer and (part or found[3] not in ("when", "for") and not _inflected(word, head)):
            out.append(at)
    return out


def _told_by_what_follows(
    text: str, style: str, head: str, inside: list[int], starts: list[int]
) -> tuple[list[int], set[int]]:
    """Compounds without a dash that their analysis, "=" or an article shows to be such: "ಅಱುದಿಂಗಳ್. -ತಿಂಗಳ್. = ಅಱುನ್ದಿಂಗಳ್. six
    months", "ಅಡ್ಡತಲೆ. = ಅಡ್ಡದಲೆ. an ill-formed head", "ತಱಗುದೊನ್ನೆ. a cup". Also gives the dashes that turn out to introduce
    such an analysis and not a compound."""
    out: list[int] = []
    analyses: set[int] = set()
    for found in re.finditer(f"{KANNADA}[{KN} ]*", text):
        at, word = found.start(), found[0].strip()
        if inside[at] or style[at] != "k" or at in starts or text[:at].rstrip()[-1:] not in (".", ")", "]", "!", "?"):
            continue
        if len(word.split()) > 4 or not _akin(word, head) or len(syllables(word)) <= len(syllables(head.strip(" -"))):
            continue
        end, parts = found.end(), 0
        if not re.compile(r"[.!]|, ?-").match(text, end) or REFERENCE_BEFORE.search(text[max(0, at - 12) : at]):
            continue
        end += 1
        dashes: set[int] = set()
        while part := ANALYSIS.match(text, end):
            here = {start for start in starts if end <= start < part.end()}
            if here and not _ends_in(word, part[0]):
                break
            end, parts, dashes = part.end(), parts + 1, dashes | here
        if parts and (aside := re.compile(r"\s*\([^()]*\)\.?").match(text, end)):
            end = aside.end()
        follows = re.compile(r"\s*(?:(=)|([a-z]+))").match(text, end)
        if not follows or follows[2] in NOT_A_MEANING or not parts and _inflected(word, head):
            continue
        last = max((start for start in [*starts, *out] if start < at), default=0)
        since = "".join(char if not inside[last + n] else " " for n, char in enumerate(text[last:at]))
        before = re.compile(f"[-— ]*({KANNADA}[{KN} ]*)").match(text, last)
        explained = text[:at].rstrip(" .").endswith(")") and not (before and _consonants(before[1]) == _consonants(word))
        if "=" in since or explained or re.search(r"(?<![^\W\d_])[a-z]{2,}", since):
            out.append(at)                                       # and not another spelling of the word before it
            analyses |= dashes
    return out, analyses


def _consonants(word: str) -> str:
    """ಮುಂಗಾಲ್ and ಮುಂಗಾಲು, ಕಟ್ಟಳೆ and ಕಟ್ಟಲೆ are spellings of one word."""
    bare = re.sub("[aeiouāēīōūṁ ]", "", _letters(word)).replace("ḷ", "l").replace("l̤", "l").replace("r̤", "r").replace("ṇ", "n")
    return re.sub(r"(.)\1+", r"\1", bare)


def _ends_in(word: str, part: str) -> bool:
    """Is `part` the last member of a compound? Sandhi can change its first sound: ಕಾರ್ಗಾಲ್ from ಕಾಲ್, ಅಕಲಾ from ಅಲಾ."""
    whole, last = _letters(word), _letters(part)
    return len(last) < len(whole) and whole.endswith(last[1:])


# "-ಕಾಲ್.", "-ಉ9-ಒರ್ವಳ್.", or the two words side by side: "ಅಯ್ಯನಯ್ಯ. ಅಯ್ಯನ ಅಯ್ಯ. a grandfather"
ANALYSIS = re.compile(rf"\s*(?:[-—]\s?|(?={KANNADA}+ {KANNADA}+[.!]\s)){KANNADA}[{KN} ]*\s?\d{{0,2}}[.,!]?")
