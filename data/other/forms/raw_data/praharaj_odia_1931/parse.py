"""Read an entry: headwords, other forms, origin marks, etymologies, and the numbered senses with their English."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import labels
from extract import Piece, Raw
from odia import CONSONANTS, settled, tidy

ODIA = "\u0b01-\u0b6f\u0b71"
WORD = re.compile(f"[{ODIA}]+")
SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Tidy letters and spaces."""
    return SPACES.sub(" ", settled(text)).strip()


@dataclass(slots=True)
class Relation:
    form: str
    what: str                                                      # form, f, m, noun, adj, verb, caus, opposite …
    marks: list[str] = field(default_factory=list)                 # f and m of an adjective


@dataclass(slots=True)
class Reference:
    form: str
    sense: str = ""                                                # "3", or "3+4" for several senses


@dataclass(slots=True)
class Sense:
    number: str = ""
    odia: str = ""
    english: str = ""
    see: list[Reference] = field(default_factory=list)
    brackets: list[str] = field(default_factory=list)              # an etymology printed with this sense alone


@dataclass(slots=True)
class Block:
    head: str = ""
    origins: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    brackets: list[str] = field(default_factory=list)
    senses: list[Sense] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)                 # [ଦ୍ର—…], [ଯଥା—…]
    quotes: list[str] = field(default_factory=list)                # verses and [ଉ—…]
    unread: str = ""


@dataclass(slots=True)
class Entry:
    raw: Raw
    printed: str = ""                                              # the headword as DSAL has it
    roman: str = ""
    relations: list[Relation] = field(default_factory=list)
    see: list[Reference] = field(default_factory=list)             # "(X—ଦେଖ)" before the senses
    synonyms: dict[str, str] = field(default_factory=dict)         # bn, hi, other
    blocks: list[Block] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- brackets

OPEN, CLOSE = "([", ")]"


def bracket(text: str, start: int) -> int:
    """End of the bracket that opens at ``start``; an unclosed one ends at a dash before a digit, or with the text."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] in OPEN:
            depth += 1
        elif text[i] in CLOSE:
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def split_top(text: str, marks: str) -> list[str]:
    """Split at marks that stand outside brackets."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char in OPEN:
            depth += 1
        elif char in CLOSE:
            depth = max(0, depth - 1)
        elif char in marks and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------- other forms, feminines, opposites

RELATIONS = [                                                      # the word after the dash → what the forms are
    (r"(?:ଅନ୍ୟ|ଅନୟ|ଆନ୍ୟ|ଅନ୍ଯ|ଅପର|ଅନ)[ .]*(?:ରୂ?ପ?ା?ନ?ତ?ର?|ରୁପ|ରପ|ପ୍ରକାର|ଆକାର|ପାଠ|ଉଚ୍ଚାରଣ)(?:େ|ଗୁଡ଼ିକ)?|ଅନ୍ୟ|ରୂପାନ୍ତର|ଅନୁ ?ରୂପ|ଅନରୂପ|ରୂପ|ଆକାର", "form"),
    (r"(?:ଅନ୍ୟ ?)?(?:ସଂ|ସଂସ୍କୃତ)?\.? ?(?:ନାମ|ପର୍ଯ୍ୟାୟ|ଅର୍ଥ)|ଅନ୍ୟ ସଂ|ନାମାନ୍ତର", "synonym"),
    (r"(?:ବିପରୀତ|ବିପରିତ|ବୀପରୀତ|ବୀପରିତ|ବୈପରୀତ୍ୟ)(?:ାର୍ଥକ?)?(?: ?(?:ଶବ୍ଦ|ଅର୍ଥ|ବି|ବିଣ))?", "opposite"),
    (r"(?:ଗ୍ରାମ୍ୟ|ଗ୍ରାମ|ଗ୍ରା)[ .]*(?:ରୂପ|ଶବ୍ଦ|ଆକାର|ପ୍ରୟୋଗ)?", "rustic"),
    (r"(?:ଦେଶଜ|ଦେଶୀୟ|ଦେ)[ .]*(?:ରୂପ|ଶବ୍ଦ|ଆକାର)|ଦେଶଜ", "native"), (r"(?:ସଂସ୍କୃତ|ସଂ)[ .]*(?:ରୂପ|ଶବ୍ଦ|ଆକାର)?", "sanskrit"),
    (r"(?:ବୈଦେଶିକ|ବୈଦେ)[ .]*(?:ରୂପ|ଶବ୍ଦ)", "foreign"), (r"(?:ପ୍ରାଦେଶିକ|ପ୍ରାଦେ)[ .]*(?:ରୂପ|ଶବ୍ଦ)?", "regional"),
    (r"(?:ପ୍ରାକୃତ|ପ୍ରା\.)[ .]*(?:ରୂପ|ଶବ୍ଦ)", "prakrit"), (r"(?:ପ୍ରାଚୀନ|ପଦ୍ୟ|ପଦ୍ୟରେ ବ୍ୟବହୃତ)[ .]*(?:ରୂପ|ଆକାର|ପ୍ରୟୋଗ)|ପଦ୍ୟରେ|ପଦ୍ୟ", "poetic"),
    (r"(?:ସଂକ୍ଷି?ପ୍ତ|ସଂକ୍ଷେପ)[ .]*(?:ରୂପ|ଆକାର)?", "short"), (r"ଅପଭ୍ରଂଶ(?: ?ରୂପ)?", "corrupt"),
    (r"(?:ଅନ୍ୟ ?)?(?:ସ୍ତ୍ରୀ|ସ୍ତ୍ରି|ସ୍ତୀ|ସ୍ରୀ|ସ୍ତ୍ର|ସ୍ତି)(?:ଲିଙ୍ଗ)?(?: ?ରୂପ)?ଂ?", "f"), (r"ପୁଂ?(?:ଲିଙ୍ଗ)?(?: ?ରୂପ)?|ଫୁଂ?", "m"), (r"କ୍ଳୀବ?|କ୍ଲୀବ?|ନପୁଂ|ନ ପୁଂ", "n"),
    (r"(?:କର୍ମ|ଭାବ) ?ବାଚ୍ୟ(?: ?ରୂପ)?", "passive"),
    (r"କ୍ରି[ .]*(?:ବିଣ|ବଣ)\.?(?: ?ରୂପ)?|କ୍ରିୟା ?ବିଶେଷଣ", "adv"), (r"(?:ବିଣ୍?|ବିଶେଷଣ|ବଣ|ଵିଣ)\.?(?: ?ରୂପ)?", "adj"),
    (r"(?:ବି|ବିଶେଷ୍ୟ|ବିଂ|ବିଶେଷ|ଭାବବାଚକ(?: ବି(?:ଶେଷ୍ୟ)?)?)\.?(?: ?ରୂପ)?", "noun"), (r"କ୍ରି(?:ୟା)?\.?(?: ?ରୂପ)?", "verb"),
    (r"(?:ଣିଜନ୍ତକ?|ଣିଚ୍?|ପ୍ରୟୋଜକ|ପ୍ରେରଣାର୍ଥକ|ପ୍ରୟୋଜ୍ୟ)[ .]*(?:ରୂପ|କ୍ରିୟା|କ୍ରି)?", "caus"),
    (r"(?:ଆପେକ୍ଷିକ|ସାପେକ୍ଷ|ଆପେକ୍ଷିତ)[ .]*(?:ଶବ୍ଦ|ଅବ୍ୟୟ|ପଦ)?", "correlative"), (r"(?:ବହୁବଚନ|ବହୁବ|ବହୁ ବ)\.?(?: ?ରୂପ)?", "pl"), (r"ଏକବଚନ|1ବ", "sg"),
    (r"ଦେଖ|See|see", "see"), (r"(?:ତୁଳ|ତୁଳନୀୟ)(?:ନା)?(?: ?କର)?", "compare"), (r"(?:ସହଚର|ନିତ୍ୟ ସହଚର)(?: ?ଶବ୍ଦ)?", "echo"),
    (r"(?:ଅନାଦରାର୍ଥ|ତୁଚ୍ଛାର୍ଥ|ନିନ୍ଦାର୍ଥ)(?:କ|େ)?(?: ?ରୂପ)?|ବ୍ୟଙ୍ଗ ?ରୂପ", "pejorative"),
    (r"(?:ଆଦରାର୍ଥ|ସମ୍ମାନାର୍ଥ|ସମ୍ଭ୍ରମାର୍ଥ)(?:କ|େ)?(?: ?ରୂପ)?", "honorific"),
    (r"ଅଶୁଦ୍ଧ(?: ?ଲିଖିତ)?(?: ?(?:ରୂପ|ଆକାର|ପ୍ରୟୋଗ|ପାଠ))?", "incorrect"), (r"ଶୁଦ୍ଧ(?: ?(?:ରୂପ|ଆକାର))?", "correct"),
    (r"ଅବ୍ୟୟ|ଅ\.", "indecl"), (r"ସକର୍ମକ(?: ?ରୂପ)?", "tr"), (r"ଅକର୍ମକ(?: ?ରୂପ)?", "intr"), (r"(?:ଏକାର୍ଥକ|ସମାର୍ଥକ|ପ୍ରତିଶବ୍ଦ)(?: ?ଶବ୍ଦ)?", "synonym"),
    (r"ଯଥା|ବ୍ୟବହାର|ପ୍ରୟୋଗ|ଉ|ଉଦା", "example"),
]
RELATIONS = [(re.compile(rf"(?:{tidy(p)})\.?"), what) for p, what in RELATIONS]
JOINED = "|".join(expression.pattern for expression, _ in RELATIONS)
LABELS = rf"(?:{JOINED})(?:(?:[ .,—–-]|ଓ|ବା)*(?:{JOINED}))*"         # ସ୍ତ୍ରୀ—ବିଣ, ବିଣ. ପୁଂ
AFTER = re.compile(rf"\s*[—–=-]+\s*({LABELS})\s*[.]?\s*(?=$|[,;।)\]([]|\s)")    # forms—label
FIRST = re.compile(rf"\s*({LABELS})\s*[.]?\s*[—–:=-]+\s*")                       # label—forms
GLUED = re.compile(rf"(?<=[{ODIA}) ])({tidy('ଅନ୍ୟ ?ରୂପ|ଅନ୍ୟରୁପ|(?:ଦେଶଜ|ଗ୍ରାମ୍ୟ|ସଂସ୍କୃତ|କର୍ମବାଚ୍ୟ|ପ୍ରୟୋଜକ) ?ରୂପ|ବିଶେଷ୍ୟ|ବିପରୀତ|ବିଣ|ସ୍ତ୍ରୀ(?:ଲିଙ୍ଗ|ବିଣ)?')})\s*[.]?\s*(?=$|[,;।)\](])")


def relation(word: str) -> tuple[str, list[str]]:
    """``ସ୍ତ୍ରୀ—ବିଣ`` → adj, [f]: what the forms are, and other marks."""
    word, found = word.strip(" .।,;—-"), []
    while word:
        size, what = max((m.end(), what) for expression, what in RELATIONS if (m := expression.match(word))) if any(
            expression.match(word) for expression, _ in RELATIONS) else (0, "")
        if not size:
            break
        found.append(what)
        word = re.sub(r"^(?:[ .,—–-]|ଓ |ବା )+", "", word[size:])
    genders = [f for f in found if f in ("f", "m", "n", "pl", "sg")]
    others = [f for f in found if f not in genders]
    return (others[0], genders + others[1:]) if others else (genders[0], genders[1:]) if genders else ("", [])


KIND_OF_THING = r"(?:ଧାତୁ|ଗଛ|ବୃକ୍ଷ|ଲତା|ଘାସ|ତୃଣ|ଶାଗ|ଶାକ|ଫଳ|ଫୁଲ|ପୁଷ୍ପ|ମାଛ|ମତ୍ସ୍ୟ|ପୋକ|କୀଟ|ପକ୍ଷୀ|ଚଢ଼େଇ|ସାପ|ନଦୀ)"
KIND_BEHIND = labels.pattern(rf"\s*\(\s*(?:{KIND_OF_THING}\s*[,ଓ]\s*)*({KIND_OF_THING})\s*\)")
REMARK_BEHIND = labels.pattern(
    r"(?<!ଷ୍ଟ୍ରି)(?<!ଷ୍ଟ୍ରୀ)(?<!ଷ୍ଟରୀ)\s*[(\[]\s*(?:ସ୍ତ୍ରୀ|କର୍ମ|ଦେଶଜ|[ଇଉ]ତ୍ୟାଦି|ଗୁଳ୍ମ|କାଠ|କଥା|ଖେଳ|ଜାତି|ବ୍ରତ|ସମୟ|ରାଜା|ନାୟିକା|ଘୋଡ଼ା|ବଳଦ|ଶର|ପୁରୁଷପ୍ରତି|ଗାଳିରେ ବ୍ୟବହୃତ|ଗଞ୍ଜାମୀ ଉଚ୍ଚାରଣ|ମେଦିନୀପୁର|"
    r"ରାଜ ?ନିର୍ଘଣ୍ଟ|(?:ହରେକୃ?ଷ୍ଣ,? )?ଦ୍ରବ୍ୟଗୁଣ|ଅମର(?:କୋଷ| ଟୀକା)?|ବିଶ୍ୱକୋଷ|ଜ୍ଞାନେନ୍ଦ୍ର|ଗୋପୀନାଥ ନନ୍ଦ|ନନ୍ଦେ|ମେଦିନୀ|ହେମଚନ୍ଦ୍ର|ଭରତି?|ପ୍ରକୃତିବାଦ|ଜଟାଧା?ର|(?:ଶବ୍ଦ ?)?ରତ୍ନମାଳା|"
    r"ଶବ୍ଦ ?(?:ଚନ୍ଦ୍ରିକା|ମାଳା|ରତ୍ନାବଳୀ|କଳ୍ପଦ୍ର[ୁୂ]ମ)|ତ୍ରିକାଣ୍ଡ ?ଶେଷ|ମୁଗ୍ଧବୋଧ|ରାୟ ?ମୁକୁଟ|ରମାନାଥ|ନୀଳକଣ୍ଠ|ଉଣାଦି ?କୋଷ)\s*[)\]]")


LABELLED = re.compile(rf"{LABELS}[\s.]*")
MALE = re.compile(r"(?<![\u0b00-\u0b7f])ପୁଂ(?![\u0b00-\u0b7f])")
MALE_ENDING = re.compile(rf"\s*\(ପୁଂ\)([{ODIA}]+)")                 # "ପ୍ରତ୍ୟୁପଦେଷ୍ଟା (ପୁଂ)ଷ୍ଟ୍ରୀ"
GENDER = re.compile(r"(?<!ଷ୍ଟ୍ରି)(?<!ଷ୍ଟ୍ରୀ)\s*(?:[(\[]\s*(?:ପୁଂ|ସ୍ତ୍ରୀ)[\s.]*(?:ଓ\s*(?:ସ୍ତ୍ରୀ)?[\s.]*)?(?:[)\]]|$|(?=,)|(?<=[.]\s))|\s\(ଫୁ\.?\)(?=\s*(?:,|$))|[—–.]\s*(?:ପୁଂ|ସ୍ତ୍ରୀ)(?![\u0b00-\u0b7f])[\s.]*)")
GENDERS = re.compile(rf"{GENDER.pattern}|(?<=[\u0b00-\u0b7f])\s+(?:ପୁଂ|ସ୍ତ୍ରୀ)(?![\u0b00-\u0b7f])(?:[\s.]*ଓ\s*(?:ସ୍ତ୍ରୀ)?(?![\u0b00-\u0b7f]))?[\s.]*")
NO_FORM = re.compile(r"(?:ପୁଂ|ବିଣ?|ଓ|[\s.])+")


def forms_in(text: str) -> list[str]:
    """The words of a list, with ``ଯୋଟା(ଟେ)ଇବା`` written out as two. ``ଶାଳ (ଗଛ)`` and ``ଅଣ୍ଟ୍ (ଧାତୁ)`` say what the word is; they give no other ending."""
    text = re.sub(r"ଇତ୍ୟାଦି", "", REMARK_BEHIND.sub("", text.strip(" .।;,—-")))
    text = KIND_BEHIND.sub(r" \1", text)
    out = []
    for part in split_top(re.sub(r"(?<=\s)(?:ଓ|ବା|କିମ୍ବା|ଏବଂ)(?=\s)", ",", text), ",;/"):
        out += spelled_out(part.strip(" .।—-"))
    return list(dict.fromkeys(f for f in out if WORD.search(f)))


def syllable_start(text: str) -> int:
    """Where the last written syllable begins: ତଲବ → ବ, ନମ୍ବା → ମ୍ବା, ନାହିଁ → ହିଁ."""
    i = len(text)
    while i > 0:
        i -= 1
        if text[i] in CONSONANTS or "\u0b05" <= text[i] <= "\u0b14":
            if i > 1 and text[i - 1] == "\u0b4d" and text[i] in CONSONANTS:
                i -= 1
                continue
            return i
    return 0


def spelled_out(word: str) -> list[str]:
    """``ନଥ୍କିନା(ନି)`` → ନଥ୍କିନା, ନଥ୍କିନି; ``ଢୋଲା(ଲେ)ଇ`` → ଢୋଲାଇ, ଢୋଲେଇ. A bracket that is no ending stays."""
    found = re.search(rf"(?<=[{ODIA}])\s?[(\[]([{ODIA}, ]+)[)\]]", word)
    if not found:
        return [SPACES.sub(" ", word).strip()] if word.strip() else []
    before, after = word[:found.start()], word[found.end():]
    out = spelled_out(before + after)
    for ending in split_top(found.group(1), ","):
        if len(WORD.findall(ending)) != 1:
            continue
        stem = before
        if ending[0] in CONSONANTS:                                # replaces the last syllable, or more if it is longer
            size = len(re.findall(f"[{''.join(CONSONANTS)}\u0b05-\u0b14](?![^{ODIA}]*\u0b4d)", ending)) or 1
            for _ in range(max(1, size)):
                cut = syllable_start(stem)
                if stem[cut:cut + 1] == ending[0] or _ == 0:
                    stem = stem[:cut]
                if before[cut:cut + 1] == ending[0]:
                    break
        elif re.match("[\u0b05-\u0b14]", ending) and re.match("[\u0b05-\u0b14]", before[syllable_start(before):]):
            stem = before[:syllable_start(before)]
        out += spelled_out(stem + ending + after)
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- the labels at the head of a block

TOKEN = re.compile(rf"(?P<word>[{ODIA}]+)|(?P<number>\d+)|(?P<space>\s+)|(?P<mark>.)")
SENSE_BRACKET = re.compile(rf"\s*[।.]?\s*[(\[](?:{labels.LANGUAGE})(?:\s*[.;—,]|\s+(?=[\u0b00-\u0b7f]))(?!\s*ଶ(?:ବ୍ଦ|ଦ୍ଦ|(?![{ODIA}])))")
SOURCE_OPEN = re.compile(rf"[(\[](?:{labels.LANGUAGE})(?![{ODIA}])[^()]*$")
SENSE_LABEL = re.compile(rf"(?:(?:{'|'.join(sorted(map(re.escape, labels.CLASSES), key=len, reverse=True))})(?![{ODIA}])[\s.,]*)+(?=[(\[])")


def source_words(text: str) -> tuple[list[str], str]:
    """Take the brackets with source words off the beginning of a definition, also behind a label: ``ସ୍ତ୍ରୀ. (ସଂ. ଗୋପୀ)—ଗଉଡ଼ୁଣୀ``."""
    label = SENSE_LABEL.match(text)
    before, rest, found = label.group(0) if label else "", text[label.end():] if label else text, []
    while SENSE_BRACKET.match(rest) and rest[0] in OPEN:
        end = bracket(rest, 0)
        if end < 0:                                                # never closed: up to the dash before the definition
            stop = re.search("[—–]", rest)
            if not stop:
                break
            found.append(rest[1:stop.start()].strip())
            rest = rest[stop.start():]
        else:
            found.append(rest[1:end - 1].strip())
            rest = rest[end:].strip()
    return found, before + rest if found else text



ORIGIN = "|".join(sorted(map(re.escape, labels.ORIGINS), key=len, reverse=True))


UNOPENED = re.compile(r"[^()।A-Za-z]{2,250}\)")
MADE_OF = labels.pattern(rf"[+]|ଧାତୁ|(?:^|[\s;])(?:{labels.LANGUAGE})\s*[.;]\s*[\u0b00-\u0b7f]|ତତ୍|ବହୁବ୍ରୀ?ହି|କର୍ମଧା|ମ\.\s*ପ")


def unopened(text: str, start: int) -> int:
    """Where a source note ends whose opening bracket is missing (``ସଂ. ବିଣ. ଅଣ ଧାତୁ=ଶବ୍ଦ କରିବା+କର୍ତ୍ତୃ. ଅକ)—``); 0 if there is none."""
    found = UNOPENED.match(text, start)
    return found.end() if found and MADE_OF.search(found.group(0)) and "ଦ୍ର" not in found.group(0).partition("[")[2][:4] else 0


def read_head(text: str) -> tuple[Block, int]:
    """Labels, places and brackets up to the first word of the definition; also where the definition begins."""
    block, i, last = Block(), 0, 0
    while i < len(text):
        char = text[i]
        if char in OPEN:
            end = bracket(text, i)
            if end < 0:                                            # never closed: up to the dash before the definition
                stop = text.find("—", i)
                end = stop if stop > i else len(text)
            inside = text[i + 1:end].rstrip(")] ").strip()
            block.brackets.append(inside)
            i = last = end
            continue
        found = TOKEN.match(text, i)
        word = found.group("word")
        label = word in labels.CLASSES and text[found.end():found.end() + 1] not in tuple("+=") or word in labels.JOINERS
        if block.classes and not block.brackets and (word and not label or found.group("number")) and (end := unopened(text, i)):
            block.brackets.append(text[i:end - 1].replace("[", "").strip())
            i = last = end
            continue
        if word:
            follows = re.match(r"\s*[.,]?\s*", text[found.end():]).end() + found.end()
            nxt = WORD.match(text, follows)
            nxt = nxt.group(0) if nxt else ""
            if word == "ପ୍ରା" and nxt == "ଦେ":
                block.origins.append("regional")
                i = last = follows + 2
                continue
            if word in ("ବୈ", "ବୈଦ") and nxt == "ଦେ":
                block.origins.append("foreign")
                i = last = follows + 2
                continue
            if word in labels.CLASSES and word.startswith("କ୍ର") and nxt in ("ବିଣ", "ବଣ", "ବିଣ୍", "ଵିଣ"):
                block.classes.append("adv")
                i = last = follows + len(nxt)
                continue
            if word == "ବିଣର" and nxt == "ବିଣ":
                block.classes.append("adv")
                i = last = follows + len(nxt)
                continue
            if word == "ଦେବି" and not block.origins:
                block.origins.append("native")
                block.classes.append("noun")
            elif word in labels.ORIGINS and (word not in ("ସ", "ବ") or not block.origins):
                block.origins.append(labels.ORIGINS[word])
            elif word in labels.CLASSES:
                block.classes += labels.CLASSES[word]
            elif word in ("ସ", "ସେ") and not block.origins and text[found.end():found.end() + 1] == ".":
                block.origins.append("sanskrit")
            elif word == "ଦ" and not block.origins:
                block.origins.append("native")
            elif word in labels.JOINERS or word == "ରୂପ":
                pass
            elif word in labels.LANGUAGES and "foreign" in block.origins and text[found.end():found.end() + 1] in ".) —":
                block.brackets.append(word)
            else:
                named = next((p for p, _, _ in labels.PLACES if p.fullmatch(word)), None)
                if not named or "regional" not in block.origins:
                    break
                block.brackets.append(word)
            i = last = found.end()
        elif found.group("number"):
            listed = re.match(rf"\d+\s*(?:[।.]|(?=(?:{ORIGIN})\s*\.))", text[i:])
            if listed and not block.classes and not block.origins:
                i += listed.end()                                  # "1। ସଂ. ବି." where the number stands before the labels
                continue
            break
        elif found.group("space") or found.group(0) in ".,;—–-:।'\"":
            i = found.end()
        else:
            break
    return block, last


# ---------------------------------------------------------------- senses

SEE_ODIA = re.compile(r"\(\s*(?:ଦେଖ|ଦେଖନ୍ତୁ|ଦେଖ\.|See|see)\s*[.)]?\s*\)?")
SEE_ENGLISH = re.compile(r"\(\s*[Ss]e+e?\.?\s*\)|\([Ss]e\)|\(\s*[Ss]ee\b(?=[^)]{0,3}$)")
NUMBERED = re.compile(r"(?:(?<=^)|(?<=[\s—;.,)\]]))\(?(\d{1,2})\s?[.।)]\s?(?=[^\d\s])(?!\(\s*[Ss]ee\b|[Ss]ee\b\W*$)")    # not in "Kāṅgu (3) (See)"
QUOTE = re.compile(r"^\s*(?:ଉ|ଉଦା|ଉଦାହରଣ)\s*[—.\-:]")


@dataclass(slots=True)
class Run:
    script: str                                                    # or, text, number, be, d, quote, note, open
    text: str
    fresh: bool = False                                            # a paragraph begins with it


LATIN = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff][A-Za-z\u00c0-\u024f\u1e00-\u1eff\u0300-\u036f'’.,;:()\-—\s\d]*")
ORDINAL = re.compile(tidy(r"(?:ମ|ୟ|ର୍ଥ|ଷ୍ଠ)(?![\u0b00-\u0b7f])"))      # "5ମ ଅବକାଶ"
LABELS_ONLY = re.compile(rf"\s*(?:(?:{'|'.join(sorted(map(re.escape, labels.CLASSES), key=len, reverse=True))}|ଓ|ବା)[\s.,]*)+[—\-–]*\s*")


def by_script(script: str, text: str) -> list[Run]:
    """DSAL lost some closing tags, so English can stand inside the Odia text; short names in it stay there."""
    if script != "or" or not re.search("[A-Za-z]", text):
        return [Run(script, text)]
    out, start = [], 0
    for found in LATIN.finditer(text):
        words = re.findall(r"[A-Za-z]{2,}", found.group(0))
        if len(words) < 3 or found.start() < start:
            continue
        begin = found.start()
        number = re.search(r"\d{1,2}\s?\.\s*$", text[start:begin])
        if number:
            begin = start + number.start()
        out += [Run("or", text[start:begin]), Run("text", text[begin:found.end()])]
        start = found.end()
    return [r for r in [*out, Run("or", text[start:])] if r.text.strip()]


DEFINED = re.compile(r"\s*[—–-]+\s*(?:\d+\s*[.,)]?\s*)?[(\"'“‘]*(?:A\b|[A-Za-z][a-z])")    # "—2. English"
BARE = re.compile(r"\s*(?:[—–-]+\s*)?(?:\d+\s*[.,)]?\s*)?[(\"'“‘]*(?:A\b|[A-Za-z][a-z])")         # the dash is missing
NUMBER_FIRST = re.compile(r"\s*\(?(\d{1,2})\s*[।.)]")
MARKS = " .।;,—–-"


def paragraph(pieces: list[Piece], n: int) -> str:
    end = next((k for k in range(n + 1, len(pieces)) if pieces[k].fresh), len(pieces))
    return "".join(p.text for p in pieces[n:end])


def defines(pieces: list[Piece], n: int) -> int:
    """The number of the sense that a paragraph is, which starts here and has its English; 0 if it is none."""
    text = paragraph(pieces, n) if pieces[n].fresh else ""
    number = NUMBER_FIRST.match(text)
    return int(number.group(1)) if number and DEFINED.search(text) else 0


def note_end(pieces: list[Piece], n: int, at: int) -> tuple[int, int]:
    """Where the note ends that opens at ``pieces[n].text[at]``: (piece, offset behind it).

    Its ``]`` can be missing or typed as ``)``. Then it ends where the next sense or an English definition begins.
    """
    squares = rounds = 0
    loose = False                                                  # the last sign was a ")" that nothing had opened
    quote = QUOTE.match("".join(p.text for p in pieces[n:n + 3])[at + 1:])
    before, listing = "", False                                    # the note has a list of its own
    outer = next((number for k in range(n, -1, -1) if (number := defines(pieces, k))), 0)
    for k in range(n, len(pieces)):
        piece = pieces[k]
        if piece.place == "verse":
            continue
        if k > n:
            following = next((c for p in pieces[k:] if p.place != "verse" for c in p.text if c in "[]"), "")
            number = defines(pieces, k)
            listing = listing or number == 1
            if number and (loose or quote or following != "]" or number == outer + 1 and outer and not listing):
                return k, 0
            if (loose or following != "]") and piece.script == "text" and (DEFINED if not loose else BARE).match(piece.text):
                return k, 0
        for i in range(at if k == n else 0, len(piece.text)):
            char = piece.text[i]
            if char == "[" and squares and loose:
                return k, i
            if char == "]" and squares == 1:
                return k, i + 1
            squares += {"[": 1, "]": -1}.get(char, 0)
            if char == ")" and not rounds and not before.isdigit():
                loose = True
            elif char not in MARKS and not char.isspace():
                loose = False
            rounds = max(0, rounds + {"(": 1, ")": -1}.get(char, 0))
            before = char if not char.isspace() else before
    return len(pieces), 0


def runs(pieces: list[Piece]) -> list[Run]:
    """The pieces of a block, with square brackets and verses set apart from the definitions."""
    out: list[Run] = []
    n, at = 0, 0
    while n < len(pieces):
        piece = pieces[n]
        if piece.place == "verse":
            out.append(Run("quote", piece.text))
            n, at = n + 1, 0
            continue
        script = "or" if piece.script == "label" else piece.script
        opens = piece.text.find("[", at)
        found = by_script(script, piece.text[at:opens if opens >= 0 else None])
        if found and not at:
            found[0].fresh = piece.fresh
        out += found
        if opens < 0:
            n, at = n + 1, 0
            continue
        end, behind = note_end(pieces, n, opens)
        held = ""
        for k in range(n, min(end + 1, len(pieces))):
            part = pieces[k].text[opens if k == n else 0:behind if k == end else None]
            if pieces[k].place == "verse":
                out.append(Run("quote", part))
            else:
                held += part
        out.append(Run("note", held[1:-1]) if held.endswith("]") and len(held) > 1 else Run("open", held[1:]))
        n, at = end, behind
    out = [r for r in out if r.text]
    for n in range(len(out) - 3, -1, -1):                          # "(ଇଂ. Auger; ଅଗର୍) କାଠକୁ": the bracket goes on behind the Latin letters
        one, two, three = out[n:n + 3]
        if one.script == three.script == "or" and two.script == "text" and SOURCE_OPEN.search(one.text):
            if re.match(r"[^()]*\)", three.text):
                out[n:n + 3] = [Run("or", f"{one.text} {three.text}")]
            elif re.fullmatch(r"[^()]*\)\s*", two.text):          # "(ଇଂ Bus) ଯାତ୍ରୀ ବୁହା ମଟର"
                out[n:n + 3] = [Run("or", one.text + two.text + three.text)]
    return out


ENDS_ENGLISH = re.compile(r"(?<![A-Za-z])((?:[A-Z][a-z']+|[a-z']{4,}|To|A|An)(?:[ ,;'’()-]+[A-Za-z'’]+)*[.)]*)\s*$")    # inside the Odia text


FROM_TO = re.compile(r"(?<!\d)(\d{1,2})\s*ରୁ\s*(\d{1,2})\s*$")       # "ବଳି 11 ରୁ 16 (ଦେଖ)"


def references(text: str) -> tuple[str, list[Reference]]:
    """Take ``ଅଅଁଳା 3 (ଦେଖ)`` out of an Odia definition."""
    found: list[Reference] = []

    def take(match: re.Match) -> str:
        for part in split_top(re.sub(r"(?<=\s)(?:ଓ|ବା|କିମ୍ବା|ଏବଂ)(?=\s)", ",", match.group(1)), ","):
            part = FROM_TO.sub(lambda m: "+".join(map(str, range(int(m.group(1)), int(m.group(2)) + 1))) or m.group(0), part)
            number = re.search(r"\s*(\d+(?:\+\d+)*)\s*$", part)
            for form in forms_in(part[:number.start()] if number else part):
                found.append(Reference(form, number.group(1) if number else ""))
        return " "

    out = re.sub(rf"([^;।—\[\]=:]*?)\s*{SEE_ODIA.pattern}", take, text)
    return SPACES.sub(" ", out).strip(), found


def read_senses(block: Block, pieces: list[Piece], first: str = "") -> None:
    """Sort the definitions into numbered senses; the numbers start again after a new word class."""
    current = Sense(first)
    scope: dict[str, Sense] = {first: current}
    everything = [current]
    number, said, begins = "", "", False                           # said: the Odia since the last English words

    def sense(wanted: str) -> Sense:
        if wanted not in scope:
            scope[wanted] = Sense(wanted)
            everything.append(scope[wanted])
        return scope[wanted]

    for run in runs(pieces):
        if run.script == "quote":
            block.quotes.append(clean(run.text))
        elif run.script in ("note", "open"):
            text = clean(run.text)
            if re.match(rf"(?:{labels.LANGUAGE})\s*[.—]", text) and not QUOTE.match(text):
                current.brackets.append(text)
            else:
                (block.quotes if QUOTE.match(text) else block.notes).append(text)
        elif run.script == "number":
            number, begins = run.text.strip(" .।"), run.fresh
        elif run.script == "or":
            text = clean(run.text)
            if number and said and re.fullmatch(r"\)\s*ଦେଖ(?:ନ୍ତୁ)?", text):
                text = ") (ଦେଖ)"
            if number and said and (meant := re.match(r"[।.)]*\s*(?=\(\s*(?:ଦେଖ|[Ss]ee))", text)):
                current.odia, text, number = current.odia.rstrip("( "), f"{number} {text[meant.end():]}", ""    # "କାଙ୍ଗୁ (3) (ଦେଖ)"
            if number:
                inside = said.count("(") > said.count(")") or not re.fullmatch(r"\d{1,2}", number)
                follows = begins and current.number.isdigit() and number == str(int(current.number) + 1) and not ORDINAL.match(text)    # "6ଗୋଦାବରୀ ନଦୀର …" without its stroke
                if not inside and (re.match(r"[।.)]", text) or not text or SENSE_BRACKET.match(text) or follows):
                    if number in scope and scope[number].odia:     # 1 for the second time: a new list
                        scope = {}
                    current = sense(number)
                    text = text.lstrip("।.) ")
                else:                                              # a number inside the text: 10 ପ୍ରକାର, (ମନୁ 9।122)
                    text = f"{number} {text}"
                number = ""
            said += text
            if LABELS_ONLY.fullmatch(text) and current.odia:       # "ବି.—" between two lists of senses
                for word in WORD.findall(text):
                    block.classes += labels.CLASSES.get(word, ())
                scope, current = {}, Sense()
                scope[""] = current
                everything.append(current)
                continue
            found, text = source_words(text)
            current.brackets += found
            current.odia = f"{current.odia} {text}".strip()
        elif run.script == "text":
            if number:
                current.odia += f" {number}"
                number = ""
            text, start = SPACES.sub(" ", run.text), 0
            for n, found in enumerate(NUMBERED.finditer(text)):
                before, wanted = text[start:found.start()], found.group(1)
                if start or re.search(r"[A-Za-z]", before):
                    current.english += before
                waits = not n and said and current.number and not re.search("[A-Za-z]", current.english)
                if not waits or wanted in scope and not re.search("[A-Za-z]", scope[wanted].english):
                    current = sense(wanted)                        # else a misprint: "2। କୁମ୍ଭୀର—1. Crocodile"
                start = found.end()
            current.english += text[start:]
            said = "" if re.search("[A-Za-z]", text) else said
        else:                                                      # Bengali or Hindi words inside a definition
            current.odia = f"{current.odia} {run.text.strip()}".strip()
    if number:
        current.odia += f" {number}"
    for one in everything:
        if not re.search("[A-Za-z]{2}", one.english) and (typed := ENDS_ENGLISH.search(one.odia)) and not re.search(r"\b[Ss]ee\b", typed.group(1)):
            one.english, one.odia = typed.group(1), one.odia[:typed.start(1)]
        one.odia, one.see = references(one.odia)
        one.odia = one.odia.strip(" —–-।.,;")
        one.english = SPACES.sub(" ", one.english).strip(" —–-,;")
    if not any(re.search("[A-Za-z]", s.english) or s.see for s in everything) and block.notes:
        inside = re.search(r"[—–]\s*(?:\d+\s*\.\s*)?((?:\([a-z][^()]*\) )?[A-Z][a-z]* [^\u0b00-\u0b7f]+)$", block.notes[-1])    # the whole definition in brackets
        everything[-1].english = inside.group(1).strip() if inside else ""
    block.senses += [s for s in everything if s.odia or s.english or s.see or s.brackets]


# ---------------------------------------------------------------- a whole entry

def read_relations(entry: Entry, text: str) -> None:
    """``(ଅଧିକାରୀ—ପୁଂ) (ଅଧିକାରୀଣୀ—ସ୍ତ୍ରୀ)`` and lists with the label after them."""
    for chunk in chunks_of(clean(text)):
        read_relation(entry, chunk)


def chunks_of(text: str) -> list[str]:
    """What stands in each outer bracket, and what stands between them; ¶ ends a list whose label follows a brace."""
    out, loose, i = [], "", 0
    while i < len(text):
        char = text[i]
        if char in OPEN and not loose.strip(" .।;,—-¶"):
            end = bracket(text, i)
            end = len(text) if end < 0 else end
            out.append(text[i + 1:end].rstrip(")] "))
            i, loose = end, ""
            continue
        if char == "¶":
            out.append(loose)
            loose = ""
        elif char in OPEN and bracket(text, i) > 0:                # an ending in brackets belongs to the word before it
            end = bracket(text, i)
            loose += text[i:end]
            i = end
            continue
        else:
            loose += char
        i += 1
    out.append(loose)
    return [c for c in (c.strip(" .।;,—-¶") for c in out) if WORD.search(c)]


def read_relation(entry: Entry, chunk: str) -> None:
    if chunk.startswith(("(", "[")) and bracket(chunk, 0) == len(chunk):
        chunk = chunk[1:-1].strip()
    if SEE_ODIA.search(chunk) and not AFTER.search(chunk):
        entry.see += [Reference(f) for f in forms_in(SEE_ODIA.sub("", chunk))]
        return
    first = FIRST.match(chunk)
    if first and WORD.search(chunk[first.end():]) and not LABELLED.fullmatch(chunk[first.end():]):    # ବିପରୀତ—ଅଭକ୍ଷ୍ୟ, but not ପୁସ୍ତୀ—ସ୍ତ୍ରୀ
        add_relations(entry, chunk[first.end():], first.group(1))
        return
    start = 0
    ends = sorted([*AFTER.finditer(chunk), *GLUED.finditer(chunk)], key=lambda m: m.start())
    for match in ends:
        if match.start() < start:
            continue
        if WORD.search(chunk[start:match.start()]):
            add_relations(entry, chunk[start:match.start()], match.group(1))
        elif entry.relations:                                      # a second label for the same forms
            pass
        start = match.end()
    rest = chunk[start:].strip(" .।;,—-()[]")
    if WORD.search(rest):
        if start or re.search("[A-Za-z]", rest) or len(rest) > 60:
            entry.unread.append(rest)
        else:                                                      # forms without a word on what they are
            entry.relations += [Relation(f, "unlabelled") for f in own_forms(entry, rest)]


def own_forms(entry: Entry, forms: str) -> list[str]:
    """Forms of the headword, without the words for what they are: ``ମନ୍ଗ୍(ଧାତୁ)`` in the entry of a root, ``ରସପାୟୀ (ପୁଂ.), ରସପାୟିନୀ (ସ୍ତ୍ରୀ)``."""
    forms = KIND_BEHIND.sub("", MALE_ENDING.sub(r"(\1)", forms))
    if "ଧାତୁ" in entry.printed:
        forms = re.sub(r"\s+ଧାତୁ(?=\s*(?:[,;]|$))", "", forms)
    forms = (GENDERS if MALE.search(forms) else GENDER).sub(",", forms)
    return [f for f in forms_in(forms) if not NO_FORM.fullmatch(f)]


def add_relations(entry: Entry, forms: str, label: str) -> None:
    what, marks = relation(label)
    if what == "example":
        entry.unread.append(f"{label}—{forms}")
    elif what == "see":
        entry.see += [Reference(f) for f in forms_in(forms)]
    else:
        entry.relations += [Relation(f, what, marks) for f in own_forms(entry, forms)]


def read_entry(raw: Raw) -> Entry:
    entry = Entry(raw)
    pieces = [Piece(p.place, p.script, tidy(SPACES.sub(" ", p.text)), p.block, p.fresh) for p in raw.pieces]
    entry.printed = "".join(p.text for p in pieces if p.place == "hw")
    entry.roman = "".join(p.text for p in pieces if p.place == "roman").strip()
    for name, script in (("bn", "be"), ("hi", "d"), ("other", "or")):
        words = " ".join(p.text for p in pieces if p.place == "syn" and p.script == script).strip(" ,;")
        if words:
            entry.synonyms[name] = clean(words)
    before = [p for p in pieces if p.place in ("before", "gender")]
    text = "".join(p.text for p in before)
    start = re.match(r"[\s.—,;]*", text).end()
    head, end = read_head(text[start:])
    if head.origins and before and before[-1].script in ("or", "text", "number"):
        # labels and definition stand outside DSAL's block: ପ୍ରାଦେ. (ସମ୍ବଲପୁର) ବି. (ସଂ. ଓଷ୍ଠ)—ଓଠ; …—Lip
        head.head = text[start:start + end].strip()
        read_senses(head, cut(before, start + end))
        entry.blocks.append(head)
    elif DEFINED.search(text) and not any(p.block for p in pieces):    # a definition without any label
        read_senses(head, cut(before, start))
        entry.blocks.append(head)
    elif text.strip(" .।;,—-"):
        read_relations(entry, bracing(before))
    numbers = sorted({p.block for p in pieces if p.block})
    for number in numbers:
        inside = defined_verses([p for p in pieces if p.block == number and p.place in ("head", "sense", "verse")])
        if number == numbers[0] != numbers[-1] and other_forms(inside):
            read_relations(entry, bracing(inside))                 # DSAL has "(X—ସ୍ତ୍ରୀ)" as a block of its own
            continue
        for part in parts(inside):
            text = "".join(p.text for p in part if p.place == "head")
            headless = not text.strip()
            if headless:                                           # the labels stand in the first definition
                text = labelled(part, 0)
            text = re.sub("\u0b4d\u0b2f", "\u0b4d\u0b5f", text)
            block, end = read_head(text)
            block.head = text[:end].strip()
            listed = re.match(r"\s*(\d+)\s*।", block.head) if headless else None
            read_senses(block, cut(part, end), listed.group(1) if listed else "")
            entry.blocks.append(block)
    return entry


def bracing(pieces: list[Piece]) -> str:
    text = "".join(f"—{p.text.strip(' —')}¶" if p.script == "label" and WORD.search(p.text) else p.text for p in pieces)
    return re.sub(r"\s*}\s*([^\s¶(]+)", r"—\1¶", text)              # ଉଦ୍ଗାର, ଉଦ୍ଗିରଣ } ବି


def defined_verses(pieces: list[Piece]) -> list[Piece]:
    """DSAL has some definitions as verses; a paragraph with its English is one."""
    out = list(pieces)
    starts = [n for n, p in enumerate(out) if p.fresh or n == 0 or p.place != out[n - 1].place]
    for one, after in zip(starts, [*starts[1:], len(out)]):
        if out[one].place != "verse":
            continue
        english = [p for p in out[one:after] if p.script == "text" and re.match(r"[\s—–-]*(?:\d+\s*\.\s*)?[(\"'“‘]*(?:A |[A-Z][a-z]+)", p.text)]
        if english:
            for n in range(one, after):
                out[n] = Piece("sense", out[n].script, out[n].text, out[n].block, out[n].fresh)
    return out


def other_forms(pieces: list[Piece]) -> bool:
    """A block without word class, English or reference, only with forms and what they are."""
    text = "".join(p.text for p in pieces)
    return not re.search(r"[A-Za-z]{3}", text) and all(p.place == "sense" for p in pieces) and not SEE_ODIA.search(text) \
        and bool(AFTER.search(text) or FIRST.match(text) or GLUED.search(text) or any(p.script == "label" for p in pieces) or "}" in text)


def labelled(pieces: list[Piece], n: int) -> str:
    """The Odia text of a paragraph that begins with an origin mark and a word class: ବୈଦେ. ବି. (ଫା.)—…"""
    text = ""
    for k in range(n, len(pieces)):
        if pieces[k].text.isspace() and not text.strip():
            text += pieces[k].text
            continue
        if text.strip() and pieces[k].fresh or pieces[k].script not in ("or", "number", "label") or pieces[k].place != "sense":
            break
        text += pieces[k].text
    if not BEGINS.match(text):
        return ""
    block, _ = read_head(text)
    return text if block.origins or block.classes else ""


CLASS = "|".join(sorted(map(re.escape, labels.CLASSES), key=len, reverse=True))
BEGINS = re.compile(rf"\s*(?:\d+\s*।?\s*)?(?:(?:{ORIGIN})(?:\s*[.(]|\s+(?:{CLASS})\s*[.(—-])|(?:{CLASS})\s*(?:[.(—-]|$))")


def parts(pieces: list[Piece]) -> list[list[Piece]]:
    """A block of DSAL's can hold another one, which begins with an origin mark in a new paragraph."""
    out: list[list[Piece]] = [[]]
    for n, piece in enumerate(pieces):
        if out[-1] and piece.fresh and piece.place == "sense" and any(p.place == "sense" and WORD.search(p.text) for p in out[-1]):
            text = labelled(pieces, n)
            if text and read_head(text)[0].origins and read_head(text)[0].classes:
                out.append([])
        out[-1].append(piece)
    return [p for p in out if p]


def cut(pieces: list[Piece], start: int) -> list[Piece]:
    """The pieces from an offset in their joined text on."""
    out = []
    for piece in pieces:
        size = len(piece.text)
        if start < size:
            out.append(Piece("verse" if piece.place == "verse" else "sense", piece.script, piece.text[max(0, start):], piece.block, piece.fresh and start <= 0))
        start -= size
    return out
