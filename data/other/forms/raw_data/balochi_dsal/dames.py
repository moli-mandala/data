"""Read Dames's two Baluchi vocabularies (1881 and 1922) as DSAL has typed them, together with what its text lacks.

Letters: the fricatives that Dames sets in italics (1881) or underlines (1922) become ɣ x θ ð, his nasal n becomes ṅ; everything else stays as printed."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from entry import Entry, Phrase

NAME = {"1881": "dames1881balochi", "1922": "dames1922balochi"}
LANGUAGES = ("P|Si|S|A|Ar|Panj|panj|Paj|Skr|Sk|Z|Zend|Pehl|Pahl|Pázand|Pāzand|pázand|pāzand|Pashto|Pashtu|Br|H|T|Turki|Hindi|Sindhi|Sindh|Urdu|Eng|E|Port|Kurdish|Arm|Armenian")
ITALIC = {"gh": "ɣ", "kh": "x", "th": "θ", "dh": "ð", "n": "ṅ", "thún": "θún", "ghen": "ɣeṅ", "zh": "zh", "áh": "áh", "k": "k", "r": "r", "d": "d", "sh": "sh", "ng": "ng",
          "h": "h", "g": "g", "g̣h": "ɣ"}
LINES = {"ḵẖ": "x", "ṯẖ": "θ", "ḏẖ": "ð", "Ḵẖ": "X", "Ṯẖ": "Θ", "Ḏẖ": "Ð", "ṅ": "ṅ"}


def letters(html: str, book: str) -> str:
    """The text of one piece of a page with the marked letters as single signs."""
    html = re.sub(r"</?(?:bal|br/?|page[^>]*)>", " ", html).replace("&nbsp;", " ").replace("\xa0", " ").replace("&middot;", "-").replace("&amp;", "&")
    html = unicodedata.normalize("NFC", html)
    if book == "1881":
        html = re.sub(r"([gktd])<i>h</i>", r"<i>\1h</i>", html)
        html = re.sub(r"<i>([gktdr])</i>h", r"<i>\1h</i>", html)
        html = re.sub(r"<i>([^<]*)</i>", lambda m: ITALIC[m.group(1)] if m.group(1) in ITALIC else f"<i>{m.group(1)}</i>", html)
    else:
        for old, new in LINES.items():
            html = html.replace(old, new)
        html = html.replace("Ḵ", "X").replace("ḵ", "x").replace("ṯ", "θ").replace("ḏ", "ð")
    html = re.sub(r"[ʼʻ’‘`]", "'", html)
    html = re.sub(r"(?<![^\W\d_])([AIU])'(?=[^\W\d_ ])", lambda m: {"A": "Ā", "I": "Ī", "U": "Ū"}[m.group(1)], html)      # A' for a long capital
    html = re.sub(r"<i>\s*(\(?(?:See|Cf|Comp|q|v|i|e|and|or)\b[^<]{0,6})</i>", r"\1", html, flags=re.I)      # the references in italics
    html = re.sub(r"\s+([,.;:)])", r"\1", html)
    html = re.sub(r",\s*,", ",", html)
    html = re.sub(r"</?i>", "", html)
    html = re.sub(r"\(Cf\)\.?\s*", "Cf. ", html)
    html = re.sub(r"(?<=[.,])(?=\()", " ", html)
    html = re.sub(r"(?<![^\W\d_])(P|Si|S|A|Ar|Panj)\.,?'?(?=[^\W\d_]{2})", r"\1. ", html)      # a label with its full stop but no space
    html = re.sub(r"(?<![^\W\d_])(P|Si|S|A|Ar|Panj)\.,?'\s", r"\1. ", html)
    html = re.sub(r"(?<=[a-zæœ])-\s+(?=[a-zæœ])", "", html)                   # a word divided at the end of a line
    html = re.sub(r"(?<!\.)\.\s*\.(?!\.)", ".", html)
    return re.sub(r"\s+", " ", html).strip()


def typos() -> dict[str, str]:
    out = {}
    for line in (Path(__file__).resolve().parent / "dames_typos.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            wrong, right = line.split(" | ")
            out[wrong] = right
    return out


TYPOS = typos()
TYPO = re.compile("|".join(rf"(?<![^\W\d_])(?<!'){re.escape(w)}(?![^\W\d_])" for w in sorted(TYPOS, key=len, reverse=True)))


def mend(text: str) -> str:
    """The explanation without the slips of the typist and the printer that dames_typos.txt lists."""
    return TYPO.sub(lambda m: TYPOS[m.group(0)], text)


def pieces(html: str):
    """(kind, text): the running text, every phrase, and every group of phrases with one explanation."""
    rest = html
    out = []
    while rest:
        found = re.search(r"<curly>(.*?)</curly>|<p2>(.*?)</p2>", rest)
        if not found:
            out.append(("text", rest))
            break
        if rest[:found.start()].strip():
            out.append(("text", rest[:found.start()]))
        if found.group(1) is not None:
            words = re.findall(r"<p2>(.*?)</p2>", found.group(1))
            meaning = re.search(r"<curlytext>(.*?)</curlytext>", found.group(1))
            out.append(("group", (words, meaning.group(1) if meaning else "")))
        else:
            out.append(("phrase", found.group(2)))
        rest = rest[found.end():]
    return out


CLASS = [
    (r"v\. ?n\.|v\. ?i(?:ntr)?\.|v\. ?intr\.", ["verb", "intransitive"]), (r"v\. ?a\.|v\. ?tr?\.", ["verb", "transitive"]),
    (r"(?:v|V|y)\.?", ["verb"]), (r"s\.? ?\(?f\.?\)?", ["noun", "fem"]), (r"s\.? ?\(?m\.?\)?", ["noun", "masc"]), (r"s\.?", ["noun"]),
    (r"adj\.?", ["adjective"]), (r"adv\.?", ["adverb"]), (r"prep\.?", ["preposition"]), (r"conj\.?", ["conjunction"]),
    (r"(?:dem|poss|pers)\. ?pro(?:n|noun)?\.?|pro(?:n|noun)?\.?", ["pronoun"]), (r"int(?:erj)?\.", ["interjection"]), (r"\(?f\.\)?", ["noun", "fem"]), (r"\(?m\.\)?", ["noun", "masc"]),
]
CLASS_RE = [(re.compile(rf"(?:and )?(?:{p})(?=[ ,:;]|$)[,:;]?\s*"), c) for p, c in CLASS]


def classes_of(text: str):
    """(classes, rest of the text) where the text begins with the labels of a word class."""
    found: list[str] = []
    while True:
        text = text.lstrip(" ,;.")
        for pattern, names in CLASS_RE:
            m = pattern.match(text)
            # a bare "s" or "v" that DSAL lost the full stop of counts only before a comma or a capital-less word
            if m and not (m.group(0).strip() in {"s", "v", "a", "y", "V"} and found) and m.group(0).strip() not in {"and v", "and s", "pronoun", "pers", "y", "V"}:
                found += [n for n in names if n not in found]
                text = text[m.end():]
                break
        else:
            return found, text


ORIGIN = re.compile(rf"(?:^|(?<=[\s.;,(]))\(?\s*(?:\?\s*)?(?:(?:Cf{{1,2}}|cf|Se|Comp|See)\.?,?\s*)?(?:from (?:the )?)?(?:{LANGUAGES})(?:\.,?|,|:)?(?=\s|$|\))")
SEE = re.compile(r"\(?\s*(?:S\. See|v\. see|See|see|q\. ?v\.)\.?\s+([^.;)]+)[.;)]*")


def split_origin(text: str):
    """(meaning, what Dames says of the origin). The origin runs from the first name of a language to the end."""
    for m in ORIGIN.finditer(text):
        name = re.search(rf"(?<![^\W\d_])(?:{LANGUAGES})(?=[.,:]|\s|$|\))", m.group(0))
        label = name.group(0)
        after = text[m.end():]
        # "S." and "A." can be something else, and "T"/"E"/"H" need their full stop
        if label in {"S", "A", "T", "E", "H"} and not re.search(rf"{label}[.,]", m.group(0)):
            continue
        if label == "S" and re.match(r"\s*(?:See|A)\b", after) or label == "Z" and re.match(r"\s*(?:nummularia|oxyphylla|jujuba)", after) \
                or label == "T" and re.match(r"\s*(?:articulata|gallica|dioica)", after):           # Ziziphus and Tamarix
            continue
        return text[:m.start()].rstrip(" ,;(?"), text[m.start():].strip()
    return text, ""


SHORT = "P|Si|S|A|Ar|Panj|Paj|Skr|Br|H|T|Bi|Z"


def leading(text: str):
    """(rest, origin) where the languages stand before the meaning: "Si. north." or "(P. anjám) settlement"."""
    if m := re.match(rf"\(((?:{SHORT})\b(?:[.,]|(?<=Si) )[^)]*)\)[,.]?\s+(?=\S)", text):
        return text[m.end():], m.group(1).strip()
    if m := re.match(rf"((?:(?:{SHORT})[.,]+\s*)+)(?=\S)", text):
        return text[m.end():], m.group(1).strip()
    return text, ""


def read(book: str, page: str, number: int, html: str) -> Entry:
    """One entry as DSAL has it."""
    head = re.match(r"\s*<strong>(.*?)</strong>\s*(.*)$", html, re.S)
    body = re.sub(r"</?p1>", "", head.group(2))
    entry = Entry(NAME[book], page, number, letters(html, book), form=letters(head.group(1), book).strip(" ,."))
    return fill(entry, [(k, tuple([letters(w, book) for w in t[0]]) + (letters(t[1], book),) if k == "group" else letters(t, book)) for k, t in pieces(body)])


def fill(entry: Entry, parts) -> Entry:
    first = True
    for kind, value in parts:
        if kind == "text":
            if not value.strip(" .,;"):
                continue
            running(entry, value, first)
            first = False
        elif kind == "phrase":
            phrase(entry, value)
        else:
            *words, meaning = value
            for word in words:
                form, _, own = word.partition(",")
                own = own.strip(" .")
                meant = meaning.strip(" .")
                entry.phrases.append(Phrase(form.strip(" .,"), own if not meant or meant == "&c" else meant))
    entry.gloss = mend(entry.gloss)
    entry.remarks = [mend(r) for r in entry.remarks]
    for p in entry.phrases:
        p.gloss, p.remarks = mend(p.gloss), [mend(r) for r in p.remarks]
    return entry


PP = re.compile(r"(?<![\w.])\(?(?:p\. ?p(?:\.|(?![^\W\d_]))|P\. ?p\.(?= ?,)|P\.p\.|p p\.|p,p[.,]|p\.,p\.|[Pp]p\.?(?![^\W\d_]))[,:]?\s*(?:of\s+)?([^\s,.;)]+)[,.;)]*\s*")


INFLECTED = re.compile(r"(?:^|(?<=[\s,.;]))([Ii]mp(?:erative)?|[Ff]ut(?:ure)?)[.,:]*\s+(?:3rd pers\.,? sing\.,?\s+)?(?!of\b|and\b)((?:bi )?[^\s,.;()]+(?:; bilāṅ)?(?: biyā)?)[,.;]*\s*(?=.|$)")
NAMES = {"i": "imperative", "f": "future"}


def running(entry: Entry, text: str, first: bool) -> None:
    def labels(text):
        names, text = classes_of(text)
        entry.classes += [n for n in names if n not in entry.classes]
        return text
    text = labels(text)
    if m := re.match(r"or (?!perhaps|if\b)([^\s,]+),? ", text):                              # "gregh or giregh, v., …"
        entry.also.append(m.group(1))
        text = labels(text[m.end():])
    while (m := PP.search(text)) and not re.match(r"\(?(?:[Pp]\. ?p\.?|[Pp]p\.?),?\s*of\b", text[m.start():]):
        # the past participle stands before the meaning or in brackets behind it
        entry.stems.append(m.group(1))
        behind = text[m.end():]
        if more := re.match(r"(?:and|or) ([^\s,]+),\s*", behind):
            entry.stems.append(more.group(1))
            behind = behind[more.end():]
        text = labels((text[:m.start()].rstrip(" (") + " " + behind).strip())
    while (m := INFLECTED.search(text)) and not ORIGIN.search(text[:m.start()].replace("(P. ", "(")):
        entry.inflected.append((NAMES[m.group(1)[0].lower()], m.group(2)))
        text = (text[:m.start()].rstrip() + " " + text[m.end():]).strip(" ,;")
    if m := re.match(rf"((?:{SHORT})\.,? [^.]*?), (?=to )", text):        # "P. giriftan, gír, to take, accept"
        entry.origin.append(("", m.group(1)))
        text = text[m.end():]
    else:
        text, origin = leading(text)
        if origin:
            entry.origin.append(("", origin))
    meaning, origin = split_origin(text)
    while m := SEE.search(meaning):
        entry.see = entry.see or m.group(1).strip(" ,'()")
        meaning = (meaning[:m.start()].rstrip(" (") + " " + meaning[m.end():]).strip()
    meaning = re.sub(r"[ ,;(]*\(?(?:Cf|cf)\.?,?$", "", meaning.strip(" ,;:()" if meaning.count("(") != meaning.count(")") else " ,;:")).strip(" ,;:")
    if origin:
        entry.origin.append(("", origin))
    if meaning:
        meaning = re.sub(r"\.$", "", meaning).strip()
        if entry.gloss:
            entry.remarks.append(meaning)
        else:
            entry.gloss = meaning


PHRASE_LABEL = re.compile(rf"^\(?(?:(?:Cf|cf)\.?,?\s+)?(?:{LANGUAGES})[.,]")


def phrase(entry: Entry, text: str) -> None:
    text = text.strip()
    if PHRASE_LABEL.match(text):
        entry.origin.append(("", text))
        return
    if m := PP.match(text):
        entry.stems.append(m.group(1))
        return
    form, comma, gloss = text.partition(",")
    if not comma:
        m = re.match(r"(.+?)\s*([!?])\s*(.+)$", text)
        if m:
            form, gloss = m.group(1) + m.group(2), m.group(3)
        else:
            entry.remarks.append("PHRASE? " + text)
            return
    gloss, origin = split_origin(gloss.strip(" ."))
    if m := PP.match(gloss):
        entry.phrases.append(Phrase(form.strip(" .'"), gloss[m.end():].strip(" ."), ([origin] if origin else []) + [f"past participle {m.group(1)}"]))
        return
    entry.phrases.append(Phrase(form.strip(" .'"), gloss.strip(" ."), [origin] if origin else []))


def show(entry: Entry) -> str:
    bits = [entry.form + ("".join(f" ~{a}" for a in entry.also))]
    if entry.classes: bits.append("[" + " ".join(entry.classes) + "]")
    if entry.stems: bits.append("pp:" + "/".join(entry.stems))
    for name, form in entry.inflected: bits.append(f"{name[:3]}:{form}")
    bits.append("| " + entry.gloss)
    if entry.origin: bits.append("<< " + " ## ".join(t for _, t in entry.origin))
    if entry.see: bits.append("-> " + entry.see)
    if entry.remarks: bits.append("{" + " / ".join(entry.remarks) + "}")
    for p in entry.phrases: bits.append(f"// {p.form} = {p.gloss}" + (f" << {p.remarks[0]}" if p.remarks else ""))
    return " ".join(bits)
