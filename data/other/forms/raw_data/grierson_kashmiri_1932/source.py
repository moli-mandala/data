"""The DSAL text of Grierson's dictionary: its articles, the slips put right in them, and their runs of type.

``runs`` turns the markup of one article into runs of one kind of type and ``readable`` writes them as one
line in which every kind has its own brackets: ‹bold Kashmiri›, {Nāgarī}, ⟨Persian⟩, _italic_, ¶ new paragraph.
"""
from __future__ import annotations

import csv
import gzip
import html
import json
import re
import unicodedata as ud
from dataclasses import dataclass
from pathlib import Path

PAGES = 1247
ARTICLES = 21163

# ------------------------------------------------------------------------------- reading


def snapshot_articles(path: Path):
    """Yield ``(page, ordinal, markup)`` from the saved pages or from the committed snapshot."""
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                yield item["page"], item["ordinal"], item["markup"]
        return
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"], "the page snapshot is not complete"
    for name in sorted(p.name for p in path.glob("[0-9]*.html")):
        text = (path / name).read_text(encoding="utf-8")
        page = int(Path(name).stem)
        start = text.index("<div class='container mb-5")
        end = text.index("<div class='container mb-3 roboto_slab_regular'", start)
        found = re.findall(r"<div>\s*(?:ADDENDA\s*)?(<hw>.*?)\s*</div>", text[start:end], re.S)
        assert len(found) == text.count("<hw>"), f"page {page}: an article was missed"
        for ordinal, markup in enumerate(found, 1):
            yield page, ordinal, re.sub(r"\s+", " ", markup).strip()


def table(name: str) -> list[dict[str, str]]:
    with open(Path(__file__).resolve().parent / name, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


# Slips of the DSAL text that the Nāgarī beside the word or the printed page puts right, applied in the order of the file:
# ``{(page, entry): [(DSAL's text, the text to read, reason)]}``
CORRECTIONS: dict[tuple[int, int], list[tuple[str, str, str]]] = {}
for line in table("corrections.csv"):
    CORRECTIONS.setdefault((int(line["Page"]), int(line["Entry"])), []).append((line["DSAL"], line["Read_As"], line["Reason"]))

# Meanings that the dictionary gives in a discussion instead of a definition, blank where what looks like one is none:
# ``{(page, entry, lemma): meaning}``
MEANINGS = {(int(line["Page"]), int(line["Entry"]), int(line["Lemma"])): line["Meaning"] for line in table("meanings.csv")}

# first words of a paragraph that are compounds and are still repeated whole by the long dash
WHOLE_WORD = {
    (50, 20, "asana-hanā"),        # --‹karüñᵘ̈›, feminine like ‹hanā›: to make a small laugh, to smile
    (56, 1, "ami-y"),              # ‹ami› with the emphatic suffix ‹-y›
    (117, 17, "bīra-bīr"),         # --‹karüñᵘ̈›, feminine: to make a throng
}

# On p. 329 the DSAL text holds nine entries three times; the last copy is the fullest: ``{copy: entry}``
REPEATED = {(329, n): (329, n + (18 if n < 14 else 9)) for n in range(5, 23)}


# words that the dictionary explains in the middle of a paragraph, without a sign that an entry begins
BEGINS = {
    (56, 1): "<b>amis<sup>ü</sup>-y</b> <d>अमिसू॒य् । अमुमेव</d>",
    (111, 12): "<b>bindu-nād</b>",
    (231, 5): "<b>dāñĕ dāñĕ</b>",
    (232, 15): "<b>kŏla-dīph</b>",
    (317, 7): "<b>gōv<sup>a</sup>rana āmot<sup>u</sup></b>",
    (330, 2): "<b>h<sup>a</sup>l diñ<sup>ü</sup></b>",
    (345, 5): "<b>hari-har</b> <d>",
    (419, 4): "<b>khŏshkas gaʦhun</b>",
    (446, 13): "<b>rāza-kŏmörī</b>",
    (576, 3): "<b>mandajĕ-hor<sup>u</sup></b>",
    (637, 5): "<b>nīm garm</b>",
    (659, 15): "<b>nā-sazāh</b> <d>",
    (663, 13): "<b>nityĕkarm</b>",
    (687, 12): "<b>phōja-lashkar</b>",
    (720, 7): "<b>phiʦ<sup>ü</sup>-müʦ<sup>ü</sup></b>",
    (865, 24): "<b>sūd<sup>u</sup>-mot<sup>u</sup></b> <d>",
    (869, 6): "<b>söhib-ĕ-hōsh</b>",
    (870, 12): "<b>shād-u-gamgīn</b>",
    (910, 26): "<b>sama-drĕshṭi</b>",
    (920, 10): "<b>sang-i-phāras</b>",
    (1092, 5): "<b>wā wā</b>",
    (1118, 10): "<b>wumādēvī</b>",
    (1144, 13): "<b>wūry na yūry</b>",
}


def corrected(page: int, ordinal: int, markup: str) -> tuple[str, list[str]]:
    markup, notes = ud.normalize("NFC", markup), []
    for old, new, reason in CORRECTIONS.get((page, ordinal), []):
        assert markup.count(old) == 1, f"p. {page}, entry {ordinal}: {old!r} is not there once"
        markup = markup.replace(old, new)
        notes.append(f"text corrected: {reason}")
    if (page, ordinal) in BEGINS:
        word = ud.normalize("NFC", BEGINS[page, ordinal])
        assert markup.count(word) == 1, f"p. {page}, entry {ordinal}: {word!r} is not there once"
        markup = markup.replace(word, "<p2>" + word)
        notes.append("an explained word in the middle of a paragraph made an entry of its own")
    return markup, notes


# ------------------------------------------------------------------------- letters and runs

SUPERSCRIPT = {
    "u": "ᵘ", "ü": "ᵘ̈", "u̇": "ᵘ̈", "i": "ⁱ", "a": "ᵃ", "ȧ": "ᵃ̇", "ạ": "ᵃ̣", "o": "ᵒ", "ĕ": "ᵉ̆",
    "e": "ᵉ", "y": "ʸ", "w": "ʷ", "s": "ˢ",
    # names of letters the site's font did not have
    "utildedotdot": "ᵘ̈̃", "utilde": "ᵘ̃", "utod": "ᵘ̈", "itod": "ⁱ", "umacr": "ᵘ̄",
}
# in the Nāgarī they left part of their name, {वुक॒॑रू?below;}, or a question mark, {मकु?र्}
LETTER = "[\u0904-\u0963]"
LOST_SIGNS = [(r"\?*dotbelow;", "\u093c"), (r"\?*below;", "\u0952"), (r"\?*above;", "\u0951"),
              (rf"(?<!\?)\u200c?\?{{1,3}};?(?={LETTER})|(?<={LETTER})(?:\?{{1,3}}(?=[\s-]|$)|;(?=-|{LETTER}))", ""),
              ("[\u200c\u200d]", ""), ("\u0962", "\u093f"), ("\u0963", "\u0940")]         # {बॢञू॒} for {बिञू॒}


def tidy_signs(text: str) -> str:
    """Each sign once, and the dot only under च, छ and ज, right after the letter.

    The DSAL text has some 600 dots twice, after the vowel sign or under a letter that has none on the page.
    """
    def one(match: re.Match) -> str:
        letter, signs = match.groups()
        dot = "\u093c" if "\u093c" in signs and letter in "चछज" else ""
        strokes = "".join(x for x in "\u0952\u0951" if x in signs)
        return letter + dot + re.sub("[\u093c\u0951\u0952]", "", signs) + strokes

    return ud.normalize("NFC", re.sub("([\u0904-\u0939])([\u0900-\u0903\u093c\u093e-\u094d\u0951\u0952]+)", one, ud.normalize("NFD", text)))


RUN = {"b": "b", "d": "d", "pa": "p", "i": "i"}
OPEN = {"b": "‹", "d": "{", "p": "⟨", "i": "_"}
CLOSE = {"b": "›", "d": "}", "p": "⟩", "i": "_"}


SCRIPTS = re.compile(r"([\u0904-\u0939][\u0900-\u097f]*(?:\s*[।-]?\s*[\u0904-\u0939][\u0900-\u097f]*)*|[\u0621-\u06d3][\u0600-\u06ff]*(?: [\u0621-\u06d3][\u0600-\u06ff]*)*)")


def roman(value: str) -> str:
    """One spelling per printed letter: the site writes some accents after or apart from it."""
    value = ud.normalize("NFD", value).replace("\ufe22", "").replace("\ufe23", "\u0303")
    value = re.sub(r"(\w[\u0300-\u036f]*)[˘](?!\w*[˘])", "\\1\u0306", value)
    value = re.sub(r"(\w[\u0300-\u036f]*)˜", "\\1\u0303", value)
    # vowel quality first, then length, then nasality
    order = {"\u0323": 0, "\u0307": 1, "\u0308": 2, "\u0302": 3, "\u0306": 4, "\u0304": 5, "\u0303": 6}

    def arrange(match: re.Match) -> str:
        marks = sorted(dict.fromkeys(match.group(2)), key=lambda m: order.get(m, 9))          # bō̈̈lih, with the two dots typed twice
        return match.group(1) + "".join(marks)

    value = re.sub(r"([aeiou\u1d43\u1d49\u2071\u1d52\u1d58])([\u0300-\u036f]{2,})", arrange, value, flags=re.I)
    return ud.normalize("NFC", value)


@dataclass
class Run:
    kind: str                    # b bold, d Nāgarī, p Persian, i italic, t plain, ¶ new paragraph
    text: str
    tag: str = ""                # ordinal of the <b> tag in the article; ``3.2`` after a split


def runs(markup: str) -> list[Run]:
    markup = re.sub(r"<letter>.*?</letter>", "", markup, flags=re.S)       # the heading of the next letter
    markup = markup.replace("udotdot;", "ü").replace("ūdotdot;", "ǖ")      # an entity that lost its first character
    markup = re.sub(r"<sup>(.*?)</sup>",
                    lambda m: SUPERSCRIPT.get(ud.normalize("NFC", m.group(1)), "{" + m.group(1) + "}"),
                    ud.normalize("NFC", markup), flags=re.S)
    out: list[Run] = []
    stack: list[str] = []
    position = 0
    bold = 0

    def add(text: str) -> None:
        text = re.sub(r"\s+", " ", html.unescape(text).replace("\xa0", " "))
        if not text:
            return
        kind = next((RUN[t] for t in reversed(stack) if t in RUN), "t")
        if kind == "d":
            for lost, sign in LOST_SIGNS:
                text = re.sub(lost, sign, text)
            text = tidy_signs(text)
        if kind == "t" and SCRIPTS.search(text):              # Nāgarī or Persian outside its own markup
            for number, part in enumerate(SCRIPTS.split(text)):
                if part:
                    out.append(Run("t" if number % 2 == 0 else "p" if re.search("[\u0600-\u06ff]", part) else "d", part))
            return
        if kind == "b":
            text = re.sub(r"(?<=\w)([\u0300-\u036f]?)- (?=\w)", r"\1-", roman(text))   # line-end hyphen
            text = re.sub(r"(?<=[^\W\d_aeiou]) (?=[ᵃᵉⁱᵒᵘ])", "", text)               # ‹trö̆p ᵘ̈rᵘ̈›
        if not text.strip() and kind != "t":
            kind = "t"
        if kind == "b" and len(out) > 1 and out[-1].kind == "t" and not out[-1].text.strip() \
                and out[-2].kind == "b" and not text.lstrip().startswith("--"):      # one phrase set as two bold runs
            blank = "" if out[-2].text.endswith("-") else " "
            out.pop()
            out[-1].text = out[-1].text.rstrip() + blank + text.lstrip()
        elif out and out[-1].kind == kind and kind in "tb":
            out[-1].text += text
        else:
            out.append(Run(kind, text, str(bold) if kind == "b" else ""))

    for match in re.finditer(r"<(/?)\s*([A-Za-z0-9]+)\b[^>]*>|</?\?/?>", markup):
        add(markup[position:match.start()])
        position = match.end()
        closing, tag = match.group(1), match.group(2)
        if tag == "p2" and not closing:
            out.append(Run("¶", ""))
        elif tag in RUN:
            if not closing:
                stack.append(tag)
                bold += tag == "b"
            elif tag in stack:
                del stack[len(stack) - 1 - stack[::-1].index(tag)]
    add(markup[position:])
    return join_split_nagari(out)


def join_split_nagari(items: list[Run]) -> list[Run]:
    """``{माद}({ध}){व्}`` is one printed word with an optional letter: make it one run."""
    out: list[Run] = []
    for item in items:
        if item.kind == "d" and out and out[-1].kind == "d":
            out[-1].text += item.text
            continue
        if item.kind == "d" and len(out) >= 2 and out[-2].kind == "d":
            link = out[-1].text
            if out[-1].kind == "t" and re.fullmatch(r"\s*\(|\)|\s?", link):
                out[-2].text += link + item.text
                out.pop()
                continue
        if item.kind == "t" and out and out[-1].kind == "d" and "(" in out[-1].text \
                and out[-1].text.count("(") > out[-1].text.count(")") and item.text.startswith(")"):
            out[-1].text += ")"
            item = Run("t", item.text[1:])
            if not item.text:
                continue
        out.append(item)
    return out


# ‹māsatᵘ̈rᵘ̈› (or ‹māsatᵃr›) ‹bĕñĕ› {मासत॒॑रू॒ (मासत्र्) ब्यञ}: one phrase with two spellings of its first word
TWO_FIRSTS = re.compile(r"‹([^›()]*)›\s*\(or(?: poet\.)? ‹([^›()]*)›\)\s*‹([^›()]*)›(?=\s*-{0,2}\s*\{[^}]*\([^}]*\)[^}]*\})")
SHARED_END = re.compile(r"‹([^›()]*)›?\s*\((or|and) ‹?([^›()]*)\)\s*(-?[^›()\s][^›()]*)›")


def readable(items: list[Run]) -> str:
    """One line per article for the parser, the audit and the reader."""
    text = "".join(" ¶ " if r.kind == "¶" else OPEN.get(r.kind, "") + r.text + CLOSE.get(r.kind, "")
                   for r in items)
    text = re.sub(r"(?<=[a-z])(?=‹)|(?<=[}⟩›])(?=or\b)", " ", text)         # in‹x›, ‹x› {क}or ‹y›
    text = SHARED_END.sub(lambda m: f"‹{m[1].strip().rstrip('-') if m[4][0] == '-' else m[1].strip()}{m[4]}› {m[2]} ‹{m[3].strip()}{m[4]}›", text)
    text = TWO_FIRSTS.sub(lambda m: f"‹{m[1].strip()}{'' if m[1].strip().endswith('-') else ' '}({m[2].strip()})"
                                    f"{'' if m[2].strip().endswith('-') else ' '}{m[3].strip()}›", text)
    text = re.sub(r"\bconj\. ‹([123])›", r"conj. \1", text)
    # {बीद}(or {भेद}-){न्याय्} and {क्ट}(or {क्त)काल्}: one word with a second spelling of a part
    text = re.sub(r"\{([^}]*)\}\s*\(or \{([^}()]*)\}(-?)\)\s*-?\{([^}]*)\}", r"{\1(\2)\3\4}", text)
    text = re.sub(r"\{([^}]*)\}\s*\(or \{([^}()]*)\)([^}]*)\}", r"{\1(\2)\3}", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ¶ ".join(same_verb(part) for part in text.split(" ¶ "))
    if AMENDED.search(text):
        text = re.sub(r"(?<=[\s‹{])'(?=[‹\w-])|(?<=[›\w.)])'(?=[›\s.,]|$)", "", text)
        text = AMENDED.sub(lambda m: ". " if "-" in m["dash"] else ". ¶ ", text)
    return text


def same_verb(paragraph: str) -> str:
    """``‹āh kaḍun› …, to sigh; ‹armān›-- {अर्मान्}--, to drive out longing``: write the verb out each time."""
    head = re.match(r"‹(?:[^›]* )?([^› ]+)› \{(?:[^}]* )?([^} ]+)\}", paragraph)
    if not head or not re.search(r"[;.] ‹[^›]*›-- ?\{[^}]*\} ?--", paragraph):
        return paragraph
    return re.sub(r"[;.] ‹([^›]*)›-- ?\{([^}]*)\} ?--", rf". ¶ ‹\1 {head[1]}› {{\2 {head[2]}}}", paragraph)


# in the ADDENDA: ``Add at end of article '--‹ʦānun› …'``
AMENDED = re.compile(r"\s*(?:Here (?:insert|add)[^.‹]*\.|For the article ‹[^›]*›, substitute the following\.|(?:At end of article add|Add at end of article|"
                     r"Add, as a new sub-article,|Add the following\.|Before ‹'?-[^›]*› insert)(?: the following\.)?|,? and in l\. \d+,)"
                     r"\s*¶?\s*'?(?=(?P<dash>-{0,2}‹'?-?))")


def matching(text: str, start: int) -> int:
    """Index just past the bracket that closes the one at ``start``, or -1."""
    depth = 0
    position = start
    while position < len(text):
        char = text[position]
        if char in "{⟨":
            position = text.find("}" if char == "{" else "⟩", position)
            if position < 0:
                return -1
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
            if depth == 0:
                return position + 1
        position += 1
    return -1
