"""An article of the dictionary as headwords and meanings, read from its marked text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import labels
import parse
from labels import Relation
from parse import B0, B1, I0, I1, ITALIC, S0, S1


@dataclass
class Meaning:
    part: str = ""                  # I, II … for another word class
    number: str = ""                # 1, 2 …
    item: str = ""                  # i, ii …
    statement: labels.Statement = field(default_factory=labels.Statement)
    definition: str = ""            # marked text
    usage: list[str] = field(default_factory=list)          # marked text, one line for each example
    references: list[Relation] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)        # marked text
    origins: list[str] = field(default_factory=list)        # marked text: what the word is made of or borrowed from
    cases: list[tuple[str, str]] = field(default_factory=list)      # ("-ki", "against")


@dataclass
class Article:
    page: int
    number: int
    script: list[str]
    heads: list[parse.Head]
    meanings: list[Meaning]


IT = rf"(?:{I1}|{I0})?"
REFERENCE = re.compile(rf"{I1}\s*(see also|see|cf|same as|opposite of)\s*\.?\s*{I0}\s*[.,:]*\s*(?={B1})")
BRACKET = re.compile(rf"([(\[])\s*{IT}\s*([^{B1}{B0}{I1}{I0}()\[\]]*?)\s*{IT}[\s.,:]*(?={B1})")
BRACKET_KINDS = [
    (re.compile(r"=$"), "="), (re.compile(r"(?:also|or)(?: dial| colloq| class)?\.?$"), "also"),
    (re.compile(r"(?:also )?(?:(?:gen|often|usually)\. ?|often )?pl\.?$"), "pl"), (re.compile(r"fem\.?$"), "fem"),
    (re.compile(r"(?:opposite of|as opposed to|opp)\.?$"), "opposite of"),
]
EXAMPLE = re.compile(rf"\s*[,;:.]?\s*(?:{I1}\s*)?\b(?:e\.\s?g|for example)\.?,?(?:\s*{I0})?[.,:]*\s*(?={B1})")
CASE = re.compile(
    rf"\(\s*(-?{B1}\s*(?:-|~ (?:ki|ku|miida|gaa|too))[^{B0}]*{B0}(?:\s*(?:,|/|{I1}or{I0}|or)\s*-?{B1}\s*-[^{B0}]*{B0})*)"
    rf"\s*(?:,\s*([^()]*))?\)(?:\s*(for)$)?"
)
TRAILING = re.compile(rf"[,;]?\s*{I1}((?:gen\.\s*|often\s*)?pl|cf|same as)\.?{I0}[.\s]*(?={B1})")
INLINE = re.compile(r"(?:\b(?:of|the|a|an|by|called|known as|and|or|with|words|his|for|like|ending in|to|contrasted with)|')\s*$")


def between(text: str, at: int) -> int:
    """The end of the bracket that is open at ``at``."""
    depth = 1
    for index in range(at, len(text)):
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(text[index], 0)
        if not depth:
            return index
    return len(text)


def remarks(text: str, out: Meaning) -> str:
    """Take a bracket with a remark about Telugu words out of a definition: (_passive of_ {ceppu}), (_contrasted with_ {param})."""
    def note(match: re.Match) -> str:
        labels_of = [label.strip(" .,") for label in re.findall(ITALIC, match.group(1))]
        if B1 not in match.group(1) or all(label in ("or", "and") for label in labels_of) or labels_of[0] == "lit":
            return match.group(0)
        out.remarks.append(match.group(1).strip(" ."))
        return ""

    text = re.sub(r"\(([^()]*)\)", note, text)
    return re.sub(r"\s+([,;.:])", r"\1", text).strip(" ;")


def brackets(text: str, out: Meaning) -> str:
    """Take bracketed words out of a definition: ( = {word}), (_also_ {word}), (_pl_. {word}) …"""
    at = 0
    while match := BRACKET.search(text, at):
        close = between(text, match.end())
        inside = text[match.end() : close]
        kind = next((name for pattern, name in BRACKET_KINDS if pattern.match(match.group(2).strip(" ."))), None)
        end = parse.words(inside)
        rest = inside[end:].strip(" .,;")
        sense = parse.SENSE.match(inside, end)
        if sense:
            rest = inside[sense.end() :].strip(" .,;")
        if kind is None or rest and not re.match(rf"^{I1}(?:and pl|n\.pl|n|adj)\.?{I0}", rest) and kind != "pl":
            at = match.end()
            continue
        out.references.append(Relation(kind, labels.target_words(inside[:end]), sense=labels.cited(sense)))
        if plural := re.match(rf"^{I1}and pl\.?{I0}[\s.]*", rest):
            out.references.append(Relation("pl", labels.target_words(rest[plural.end() :])))
        text = re.sub(r"\s+([,;.:])", r"\1", (text[: match.start()].rstrip() + " " + text[close + 1 :].lstrip()).strip())
        at = max(0, match.start() - 1)
    return text


def etymology(text: str, out: Meaning) -> str:
    """Take "(< {word} …)", which says what a word is made of or borrowed from, out of a definition."""
    at = 0
    while match := re.compile(rf"\(\s*(?:<|(?={B1}\s*[<>]))\s*").search(text, at):
        close = between(text, match.end())
        out.origins.append(text[match.end() : close].replace(B1 + "<", B1).replace(B1 + ">", B1).strip(" ."))
        text = re.sub(r"\s+([,;.:])", r"\1", (text[: match.start()].rstrip() + " " + text[close + 1 :].lstrip()).strip())
        at = match.start()
    return text


def cases(text: str, out: Meaning) -> str:
    """ "to revolt ({-ki}, against)" says which case "against" stands for: it goes to the remarks."""
    def note(match: re.Match) -> str:
        meaning = (match.group(2) or "").strip(" ,.")
        endings = match.group(1).replace("~ ", "-").replace("~", "-")
        out.cases.append((endings, meaning))
        return f"({meaning})" if meaning else ""

    return re.sub(r"\s+([,;.:])", r"\1", CASE.sub(note, text)).strip()


def reference(text: str, out: Meaning) -> str:
    """Take a cross-reference off the front of a statement: _see_ {word}, _cf_. {word} _sense 2_."""
    match = REFERENCE.match(text)
    if not match:
        return text
    end = parse.words(text, match.end())
    sense = parse.SENSE.match(text, end)
    rest = text[sense.end() if sense else end :].strip(" .,;")
    if rest and (rest[0].isalpha() or rest[0] in "'\""):
        return text
    out.references.append(Relation(match.group(1), labels.target_words(text[match.end() : end]), sense=labels.cited(sense)))
    return reference(rest, out) if rest else ""


def trailing(text: str, out: Meaning) -> str:
    """Take "…, _gen. pl_. {word} translation" and "…, _cf_. {word}" off the end of a definition."""
    match = TRAILING.search(text)
    if not match or parse.depth_mask(text)[match.end()] == "(" or text[: match.start()].count("(") > text[: match.start()].count(")"):
        return text
    end = parse.words(text, match.end())
    rest = text[end:].strip(" .,;")
    kind = "pl" if match.group(1).endswith("pl") else match.group(1)
    if kind != "pl" and rest:
        return text
    out.references.append(Relation(kind, labels.target_words(text[match.end() : end])))
    if rest:
        out.usage.append(text[match.end() :].strip())
    return text[: match.start()].strip()


def separate_examples(text: str) -> str:
    """Put a semicolon where a definition runs on into its first example without one."""
    if text.startswith(B1):
        return text
    if match := EXAMPLE.search(text):
        hidden = parse.depth_mask(text)
        if B1 not in text[: match.start()] and hidden[match.end() - 1 : match.end()] != "#":
            return text[: match.start()] + "; " + text[match.end() :]
    hidden = parse.depth_mask(text)
    for match in re.finditer(parse.BOLD, text):
        before = text[: match.start()]
        if ";" in hidden[: match.start()]:
            break
        if before.count("(") > before.count(")"):
            continue
        example = "~" in match.group(1) or " " in match.group(1).strip()
        if example and re.search(r"\w", re.sub(parse.BOLD, "", before)) and not INLINE.search(re.sub(f"[{parse.MARKS}]", "", before)):
            if italic := re.search(rf"{I1}[^{I0}]*{I0}[\s,.:]*$", before):
                return before[: italic.start()].rstrip(" ,.:") + "; " + text[italic.start() :]
            return before.rstrip(" ,.:") + "; " + text[match.start() :]
    return text


def translated(example: str) -> bool:
    """Whether there is English beside the Telugu; a translation can be in italics (names of plants, remarks)."""
    english = re.sub(rf"[{parse.MARKS}]", "", re.sub(parse.BOLD, "", example))
    return bool(re.search(r"\b(?!(?:or|and|lit|cf|pl|adj|noun)\b)[A-Za-z]{2}", english))


def meaning(text: str, part: str, number: str, item: str, following: bool) -> Meaning:
    """Read one numbered meaning; ``following`` says that a list (i), (ii) … comes after this text."""
    out = Meaning(part, number, item)
    text = re.sub(r"^[\s.,;:]+", "", text)
    text = re.sub(rf"^(same as|see|cf)\b\.?\s*(?={B1})", rf"{I1}\1{I0} ", text)
    text = re.sub(rf"{B1}(\d+){B0}(?=\s+(?:\w|\())", r"\1", text)     # bold figures inside a definition
    while text.startswith("("):                                     # brackets before the first label
        close = between(text, 1) + 1
        kept = etymology(brackets(text[:close], out), out)
        text = (kept + text[close:]).strip(" .,;") if not kept else text
        if kept:
            break
    opening, rest = parse.opening(text)
    first = rest.lstrip(" (")[:1]
    defined = bool(rest and first not in (B1, I1)) or (following and not rest)
    out.statement = labels.read(opening, defined)
    rest = separate_examples(rest)
    stop = ""
    for position, (segment, mark) in enumerate(parse.segments(rest)):
        body = segment.rstrip(" ;").strip()
        spoken = re.match(rf"[\"'“‘]\s*{B1}", body)                 # a dialogue between quotation marks
        examples = bool(out.usage)
        if not examples and body[0] != B1 and not spoken:
            body = trailing(cases(etymology(remarks(brackets(body, out), out), out), out), out)
            if not body:
                continue
        body = reference(body, out)
        body = re.sub(rf"^\s*(?:{I1}\s*)?e\.\s?g\.?,?(?:\s*{I0})?[.,:]*\s*(?={B1})", "", body).strip()
        if not body.strip(" .;,"):
            continue
        label = re.match(ITALIC, body)
        name = label.group(1).strip(" .,:") if label else ""
        labelled = bool(label) and name not in {"or", "and", "lit"} and re.match(rf"{ITALIC}[\s.,:]*(?:e\.g\.,?\s*)?{B1}", body)
        joined = (stop or ";").removeprefix("." if examples and out.usage[-1].endswith(".") else " ") + " " + body
        if examples and body[0] == B1 and not translated(out.usage[-1]):    # one translation for several sentences
            out.usage[-1] += joined
        elif body[0] == B1 or labelled or spoken and not examples:
            out.usage.append(body)
        elif label and name in labels.REGISTER and name != "lit" and not B1 in body:
            out.definition += ("; " if out.definition else "") + f"({labels.REGISTER[name][1]}) " + body[label.end() :].strip(" .,")
        elif examples:
            out.usage[-1] += joined
        elif label and name not in {"or", "and", "hence", "lit"}:
            out.remarks.append(body)
        else:
            out.definition += ("; " if out.definition else "") + body
        stop = mark or "."
    out.definition = out.definition.strip(" ,;").removeprefix("= ")
    return out


def read(page: int, number: int, script: list[str], text: str) -> Article:
    """Read an article from its headwords in Telugu script and its marked text."""
    heads, rest = parse.heads(text)
    out = Article(page, number, script, heads, [])
    for part, passage in parse.parts(rest):
        for sense, words in parse.senses(passage):
            items = parse.sublist(words)
            for position, (item, passage_of_item) in enumerate(items):
                out.meanings.append(meaning(passage_of_item, part, sense, item, len(items) > 1 and position == 0 and not item))
    return out
