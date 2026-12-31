"""Read the body of an article of Gwynn's dictionary into headwords, parts, meanings and examples.

An article looks like this, with bold for Telugu and for the numbers of the meanings and italics for labels:

    {laagu}^1^, {laakkonu} I. _v.i_. to ache; {example} translation. II. _v.t. colloq_. {1} to pull, draw;
    {example} translation. {2} to seize; _cf_. {word}.

``mark`` replaces the tags by single private characters, so that every later step can work on plain strings;
``show`` gives the notation above, in which corrections.csv is written, and ``unshow`` reads it back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

B1, B0, I1, I0, S1, S0 = (chr(0xE000 + n) for n in range(6))
MARKS = B1 + B0 + I1 + I0 + S1 + S0
TAGS = {"<b>": B1, "</b>": B0, "<i>": I1, "</i>": I0, "<sup>": S1, "</sup>": S0, "<te>": "", "</te>": ""}
BOLD = f"{B1}([^{B0}]*){B0}"
SUP = f"{S1}([^{S0}]*){S0}"
ITALIC = f"{I1}([^{I0}]*){I0}"
WORD = re.compile(rf"{BOLD}(?:\s*{SUP})?(?:,\s*{SUP})*")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
PART = re.compile(r"(?:^|(?<=[ .)]))(I{1,3}|IV|VI{0,3}|V)(?:\.\s*|\s+)(?=#|\(|=)")
OPEN, CLOSE = "([", ")]"
# A full stop after one of these does not end a statement.
ABBREVIATION = re.compile(
    r"(?:^|[\s(])(?:e\.g|i\.e|etc|s\.o|s\.g|o\.s|o|cf|esp|viz|Rs|Mr|Mrs|Dr|St|approx|ref|no|vol|lit|sc|incl|ft|lb|oz|ins?|B\.C|A\.D|[A-Z])$"
)


def mark(body: str) -> str:
    return re.sub(r"</?(?:b|i|sup|te)>", lambda m: TAGS[m.group(0)], body)


def show(text: str) -> str:
    """The marked text with visible signs, for messages, corrections and the audit."""
    return text.translate(str.maketrans({B1: "{", B0: "}", I1: "_", I0: "_", S1: "^", S0: "^"}))


def unshow(text: str) -> str:
    text = text.replace("{", B1).replace("}", B0)
    text = re.sub(r"_([^_]*)_", rf"{I1}\1{I0}", text)
    return re.sub(r"\^([^^]*)\^", rf"{S1}\1{S0}", text)


def tidy(text: str) -> str:
    """Even out the visible notation: signs that belong to the bold or italic words beside them.

    ``{jaatiiya} ~`` → ``{jaatiiya ~}``, ``_sense_ I. {3}`` → ``_sense I. 3_``. A dash was typed as "--".
    """
    text = re.sub(r"\s*--\s*", "—", text)
    number = r"\s*(?:[IV]+\b\.?|\{\d+\}|\d+\b)"
    text = re.sub(rf"_([^_]*(?<![a-z])senses?)_({number}(?:{number})?)", lambda m: f"_{m.group(1)}{re.sub('[{}]', '', m.group(2))}_", text)
    text = re.sub(r"(?<=\w);\s+(?=[^{}]*\})", "}; {", text)            # two phrases in one stretch of bold type
    text = re.sub(r"\{(\d+) ~\}", r"{\1} {~}", text)
    text = re.sub(r"_ \{e-\} _(?=question)", " e- ", text)
    text = re.sub(r"(?<=;)\s*-\s*(?=\{)", " ", text)
    text = re.sub(r"(?<=[;.]) ~ (?=\(_or_ \{)", " {~} ", text)
    text = re.sub(r"(?:(_[^_{}]*)_ )?\{~\}\s*_(?=(?:is|may|can|following)\b)", lambda m: f"{m.group(1) + ' ' if m.group(1) else '_'}~ ", text)
    text = re.sub(r"(?<=\w)\}\s*~(?=\s+[a-z(]|\s*[.,;])", " ~}", text)
    return re.sub(r"(^|[;.]\s+|\{\d\}\s+)~\s*\{(?=\w)", r"\1{~ ", text)


def mask(text: str, fill: str = "#") -> str:
    """Hide everything between marks, keeping every position."""
    return re.sub(f"[{B1}{I1}{S1}][^{MARKS}]*[{B0}{I0}{S0}]", lambda m: fill * len(m.group(0)), text)


def depth_mask(text: str) -> str:
    """Hide marked text and everything in brackets, keeping every position."""
    out, depth = [], 0
    for char in mask(text):
        if char in OPEN:
            depth += 1
            out.append("#")
        elif char in CLOSE and depth:
            depth -= 1
            out.append("#")
        else:
            out.append("#" if depth else char)
    return "".join(out)


@dataclass
class Head:
    roman: str                      # as printed, optional parts in square brackets
    homonym: str = ""


HEAD = re.compile(rf"\s*{BOLD}(?:[!?]?\s*{SUP}(?:\s*,\s*{SUP})*)?\s*")
# The optional second half of a headword can stand on its own behind the homonym number: {magata}^1^ {[nidra]}.
TAIL = re.compile(rf"\[?{B1}\[?([^{B0}\[\]]*)\]?{B0}\]?\s*")
COMMA = re.compile(rf"\s*[!?]?\s*(?:\({I1}[^{I0}]*{I0}\.?\))?\s*,\s*(?:{SUP}\s*)?")


def heads(text: str) -> tuple[list[Head], str]:
    """The printed headwords, and the rest of the article."""
    text = re.sub(rf"^[\s?!.]+(?={B1})", "", text)
    found, at = [], 0
    while match := HEAD.match(text, at):
        for word in re.split(r"\s*,\s+", match.group(1).strip(" ,")):
            found.append(Head(word))
        found[-1].homonym = ",".join(re.findall(SUP, match.group(0)))
        at = match.end()
        if (tail := TAIL.match(text, at)) and "[" in tail.group(0):
            found[-1].roman += f"[{tail.group(1)}]"
            at = tail.end()
        comma = COMMA.match(text, at)
        if not (comma and HEAD.match(text, comma.end())):
            break
        found[-1].homonym = found[-1].homonym or comma.group(1) or ""
        at = comma.end()
    # DSAL closes some headwords with a full stop, and exclamations stand outside the bold.
    return found, re.sub(r"^[\s.,:;!?)]+(?=[^\s.,:;!?)])", "", text[at:])


def parts(text: str) -> list[tuple[str, str]]:
    """Split at the Roman numerals I., II., III. … that number the word classes."""
    cuts, wanted = [], 0
    for match in PART.finditer(mask(text)):
        if match.group(1) == "II" and not cuts and text[: match.start()].strip(" ,.;)"):
            wanted = 1                                              # the first numeral is missing
        if wanted < len(ROMAN) and match.group(1) == ROMAN[wanted]:
            cuts.append(match)
            wanted += 1
    if not cuts:
        return [("", text.strip())]
    before = text[: cuts[0].start()].strip(" ,.;)")
    out = [("I" if cuts[0].group(1) == "II" else "", before)] if before else []
    for match, following in zip(cuts, [*cuts[1:], None]):
        out.append((match.group(1), text[match.end() : following.start() if following else None].strip()))
    return out


def senses(text: str) -> list[tuple[str, str]]:
    """Split at the bold numbers 1, 2, 3 …; a number that is not the next one belongs to the text.

    Now and then the first number is missing: then 2 and 3, or a 2 after a full stop, still count.
    """
    found = _senses(text, 1)
    if not any(number == "1" for number, _ in found):
        two = _number(2).search(text)
        before = text[: two.start()].rstrip(" " + MARKS) if two else ""
        if two and (_number(3).search(text, two.end()) or before.endswith(".")) and before:
            return [("1", text[: two.start() - 1].strip()), *_senses(text[two.start() - 1 :], 2)]
    return found


def _number(number: int) -> re.Pattern:
    return re.compile(rf"(?<={B1}){number}(?={B0})")


def _senses(text: str, wanted: int) -> list[tuple[str, str]]:
    out, number, start = [], "", 0
    at = 0
    while match := re.compile(BOLD).search(text, at):
        inner = match.group(1)
        hit = re.search(rf"(?<![\w.,/\-]){wanted}(?![\w/\-]|[.,]\d)[.,]?", inner)
        if not hit:
            at = match.end()
            continue
        before, after = inner[: hit.start()].strip(), inner[hit.end() :].strip()
        head = text[start : match.start()] + (f"{B1}{before}{B0}" if before else "")
        out.append((number, head))
        text = (f"{B1}{after}{B0}" if after else "") + text[match.end() :]
        number, start, at = str(wanted), 0, 0
        wanted += 1
    out.append((number, text[start:]))
    return [(n, t.strip()) for n, t in out if n or t.strip()]


# A label that ends in one of these words needs the Telugu word after it.
POINTS = re.compile(r"(?:^|[\s.])(?:of|same as|see|see also|cf|for|from|to|with|also|or|and|in|as)\.?$")
JOIN = re.compile(rf"\s*(?:,|\+|/|{I1}\s*(?:or|and)\s*{I0}|\bor\b|\band\b)\s*(?={B1})")
SUBLIST = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]


# "sense I. 3", "senses 1 to 7", "sense 6 (i)"
SENSE = re.compile(rf"\s*,?\s*{I1}([^{I0}]*?\bsenses?\s*(?:[IV]+\b|\d|\()[^{I0}]*){I0}\s*[.,;:]*\s*")


def words(text: str, at: int = 0) -> int:
    """The end of a list of Telugu words that begins at ``at``; ``at`` itself when there is none."""
    match = WORD.match(text, at)
    while match:
        at = match.end()
        join = JOIN.match(text, at)
        match = WORD.match(text, join.end()) if join else None
    return at


def opening(text: str) -> tuple[str, str]:
    """The italic statement at the start of a meaning, with the words that it points to, and the rest."""
    at = 0
    while match := re.compile(rf"\s*([(\[])?\s*{ITALIC}([)\]])?\s*[.,;:]*\s*([)\]])?[.,;:]*\s*").match(text, at):
        bracket, label, closed = match.group(1), match.group(2).strip(), match.group(3) or match.group(4)
        if (bracket and not closed) or (label in {"or", "and"} and not at):
            break
        at = match.end()
        if POINTS.search(label) and (end := words(text, at)) > at:
            sense = SENSE.match(text, end)
            at = sense.end() if sense else end
            at = re.compile(r"\s*[.,;:]*\s*").match(text, at).end()
    return text[:at].strip(), text[at:].strip()


def sublist(text: str) -> list[tuple[str, str]]:
    """Split at (i), (ii), (iii) … outside brackets, unless an example comes first."""
    hidden = mask(text)
    cuts, wanted = [], 0
    for match in re.finditer(r"\(([ivx]+)\)\s*", hidden):
        if match.group(1) == SUBLIST[wanted] and wanted < len(SUBLIST) - 1:
            cuts.append(match)
            wanted += 1
    if len(cuts) < 2 or B1 in text[: cuts[0].start()].split("e.g.")[0]:
        return [("", text)]
    out = [("", text[: cuts[0].start()].strip())] if text[: cuts[0].start()].strip() else []
    for match, following in zip(cuts, [*cuts[1:], None]):
        out.append((match.group(1), text[match.end() : following.start() if following else None].strip()))
    return out


def segments(text: str) -> list[tuple[str, str]]:
    """Cut a meaning at semicolons, and at full stops before Telugu or italics, outside brackets."""
    hidden, plain = depth_mask(text), mask(text)
    out, start = [], 0
    for match in re.finditer(r";\s*|(?<=[^\s.])\.\s+(?=#)|(?<=[!?])\s+(?=#)|(?<=\.)\s+(?=#)", hidden):
        if hidden[match.start()] != ";":
            before = text[start : match.start()].rstrip(".")
            if text[match.end()] == B1 and before[-1:] in "!?" and before.rstrip("!?").endswith(B0):
                continue                                            # one Telugu sentence after the other: a single example
            if plain[match.end()] != "#" and (text[match.end()] not in OPEN or before[-1:] in "!?"):
                continue
            if before.endswith(I0) or (ABBREVIATION.search(before) and not before.endswith(B0)):
                continue
        out.append((text[start : match.end()].strip(), hidden[match.start()]))
        start = match.end()
    out.append((text[start:].strip(), ""))
    return [(s, mark) for s, mark in out if s.strip(" ;.,")]
