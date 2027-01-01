"""Read the articles out of DSAL's pages of Gundert's Malayalam and English Dictionary."""

from __future__ import annotations

import csv
import html
import re
import tarfile
import unicodedata
from pathlib import Path

from malayalam import repair

BOX = ("rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular")
EMPTY = "Please click next to see digital content for this page."      # a page inside an article that ends later


def pages(archive: Path):
    """(page number, text) of every saved page."""
    with tarfile.open(archive, "r:xz") as handle:
        for member in sorted(handle, key=lambda item: item.name):
            if member.isfile() and member.name.endswith(".html"):
                yield int(Path(member.name).stem), handle.extractfile(member).read().decode("utf-8")


def articles(archive: Path) -> dict[tuple[int, int], str]:
    """(DSAL page, number on that page) → DSAL's markup of the article, from its first headword on."""
    found = {}
    for page, text in pages(archive):
        start = text.index(BOX[0]) + len(BOX[0]) + 2
        body = text[start:text.index(BOX[1], start)]
        first, *rest = re.split(r"(?=<hw>)", body)
        left_over = " ".join(re.sub(r"<[^>]*>?", " ", first).split())
        if left_over not in ("", EMPTY) or bool(left_over) == bool(rest):
            raise ValueError(f"page {page} opens with {left_over[:80]!r}")
        for number, article in enumerate(rest, 1):
            found[page, number] = article[:article.index("</div>")].strip()
    return found


def simplify(markup: str) -> str:
    """One line per article: ⟨Malayalam⟩, ⟦romanisation⟧, ¶ before every indented paragraph, plain text for the rest.

    The headword's own romanisation by DSAL is dropped: it was made from the script and breaks on some letters.
    """
    head = re.match(r"<hw>(.*?)</hw>", markup, re.S)
    bold = [html.unescape(b).strip() for b in re.findall(r"<b>(.*?)</b>", head.group(1), re.S)]
    natives = [b for b in bold[::2] if b != "&"]
    text = f"⟨{', '.join(natives)}⟩ " + markup[head.end():]
    text = text.replace('<span class="new_p">', "¶").replace("</span>", "")
    text = re.sub(r"<m>(.*?)</m>", lambda m: f"⟨{m.group(1)}⟩", text, flags=re.S)
    text = re.sub(r"<tran>(.*?)</tran>", lambda m: f"⟦{m.group(1)}⟧", text, flags=re.S)
    text = re.sub(r"</?(?:i|b|sup)>", "", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"⟨([^⟩]*)⟩", lambda m: malayalam(m.group(1)), text)
    parts = re.split(r"(⟨[^⟩]*⟩|⟦[^⟧]*⟧)", text)
    parts[::2] = [english(part) for part in parts[::2]]
    return re.sub(r" {2,}", " ", "".join(parts)).strip()


# Slips that DSAL's typists make again and again in Gundert's English and in his abbreviations.
TYPED = [(re.compile(pattern), right) for pattern, right in (
    (r"(?<=\s)([STCM]) \.(?=[\s(])", r"\1."),
    (r"\bV ?l\.", "V1."), (r"\bp1\.", "pl."), (r"\bfoil\.", "foll."), (r"\bObi\.", "Obl."), (r"\bTM\.", "T. M."), (r"\bN\.? ?p[rn]\.", "N. pr."),
    (r"\b(So|No) M\.", r"\1. M."), (r"\ba ([MTC])\.", r"a\1."), (r"(?<=\s)([A-Z][a-z]?)\.(?=(?:a?[A-Z][a-z]?|Tdbh)\.)", r"\1. "),
    (r"(?<=\.)(?=(?:a[MTC]|[TMCS]|T[eu])\.)", " "), (r"\bf\. ?i\.", "f. i."), (r"\bi\. ?q\.", "i. q."), (r"\bq\. ?v\.", "q. v."), (r"\baiso\b", "also"), (r"\btho\b", "the"),
    (r"(?<![\w.])l\.(?=\W|[A-Za-z]|$)", "1."), (r"(?<=[A-Z]\.)(?=N\. pr)", " "), (r"\ba\. (?=[TMC]\. ?(?:M|T|C|Te|Tu)\.)", "a"), (r"\bIbs\.", "lbs."), (r"\bden\.? ?V\.|\b[Vv]\. den\.|\bder\.? V\.", "denV."), (r"\bV\. N\.", "VN."),
    (r"\bAdV1\.", "Advl."), (r"(?<=[a-z.)])V([12])\b", r" V\1"), (r"(?<!\w)Tc\.", "Te."), (r"(?<!\w)CM\.", "C. M."),
    (r"\bC\. V\.", "CV."), (r"\bo\. ([ran])\.", r"v. \1."), (r"\bv\.([an])\.", r"v. \1."), (r"\b(a|n)\.v\.", r"\1. v."),
    (r"\((loc|doc|po|vu|jud|prov)\)", r"(\1.)"),
)]


def corrected(texts: dict[tuple[int, int], str], table: Path) -> dict[tuple[int, int], str]:
    """Apply corrections.csv; every correction must find its text exactly once."""
    with table.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["page"]), int(row["entry"])
            if texts[key].count(row["find"]) != 1:
                raise ValueError(f"{key}: {row['find']!r} stands {texts[key].count(row['find'])} times")
            texts[key] = texts[key].replace(row["find"], row["replace"])
    return texts


DONOR = re.compile(r"(?:Ar|P|H|E|Port|Syr|Turk|Heb|Dutch|Fr|Mahr|Dakh|Hind)\.\s?(?:&\s?)?$|^⟦(?:Ar|P|H|E|Port|Syr|Turk|Heb|G)\.")


def lettered(texts: dict[tuple[int, int], str], table: Path) -> dict[tuple[int, int], str]:
    """Put back the letters that DSAL could not type and gave as ``/?/``, after the list in letters.csv.

    In the romanisation of a Malayalam headword they stay: the script beside it says the same.
    """
    with table.open(encoding="utf-8", newline="") as handle:
        letters = sorted(((row["typed"], row["printed"]) for row in csv.DictReader(handle)), key=lambda r: (-len(r[0]), r[0]))
    out, used = {}, set()
    for key, text in texts.items():
        text = unicodedata.normalize("NFC", text)
        if "/?/" in text:
            parts = re.split(r"(⟦[^⟧]*⟧)", text, maxsplit=1)
            for i, part in enumerate(parts):
                if i != 1 or DONOR.search(parts[0][-8:]) or DONOR.search(part):
                    for typed, printed in letters:
                        if typed in part:
                            part = part.replace(typed, printed)
                            used.add(typed)
                    parts[i] = part
            text = "".join(parts)
        out[key] = text
    if unused := {typed for typed, _ in letters} - used:
        raise ValueError(f"{table.name}: lines without effect: {sorted(unused)[:10]}")
    return out


def respelled(texts: dict[tuple[int, int], str], table: Path) -> dict[tuple[int, int], str]:
    """Correct the English words that DSAL mistyped, after the list in english.csv."""
    with table.open(encoding="utf-8", newline="") as handle:
        words = {row["typed"]: row["printed"] for row in csv.DictReader(handle)}
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?!\w)")
    out, used = {}, set()

    def printed(match: re.Match) -> str:
        used.add(match.group(0))
        return words[match.group(0)]

    for key, text in texts.items():
        parts = re.split(r"(⟨[^⟩]*⟩|⟦[^⟧]*⟧)", text)
        parts[::2] = [pattern.sub(printed, part) for part in parts[::2]]
        out[key] = "".join(parts)
    if unused := set(words) - used:
        raise ValueError(f"{table.name}: lines without effect: {sorted(unused)[:10]}")
    return out


def balanced(text: str) -> str:
    """Move a bracket that closes or opens inside a stretch of Malayalam outside: ``(= ⟨കളരി) കൂത്തരങ്ങു⟩``."""
    def split(match) -> str:
        inner, out, depth, cut = match.group(1), [], 0, None
        for i, char in enumerate(inner):
            if char == "(":
                cut, depth = (i if not depth else cut), depth + 1
            elif char == ")":
                if not depth:
                    left, right = inner[:i].strip(), inner[i + 1:].strip(" ")
                    mark = re.match(r"[\s.,;:—–=?-]*", right).group(0)
                    rest = right[len(mark):]
                    return (f"⟨{left}⟩" if left else "") + ")" + mark.rstrip() + (" " + split(re.match("(.*)", rest)) if rest else "")
                depth -= 1
        if depth and cut is not None:
            left, right = inner[:cut].strip(), inner[cut + 1:].strip()
            return (f"⟨{left}⟩ " if left else "") + "(" + (split(re.match("(.*)", right)) if right else "")
        return f"⟨{inner}⟩"
    return re.sub(r"⟨([^⟩]*)⟩", split, text)


def read(archive: Path, folder: Path) -> dict[tuple[int, int], str]:
    """The articles as the book prints them, with every correction in ``folder`` applied."""
    texts = {key: simplify(markup) for key, markup in articles(archive).items()}
    texts = corrected(texts, folder / "corrections.csv")
    texts = respelled(lettered(texts, folder / "letters.csv"), folder / "english.csv")
    return {key: balanced(text) for key, text in texts.items()}


def english(text: str) -> str:
    for pattern, right in TYPED:
        text = pattern.sub(right, text)
    return text


def malayalam(text: str) -> str:
    """Repair one stretch of Malayalam; blanks at its ends move outside."""
    inner = repair(text.strip())
    if not inner:
        return " "
    return (" " if text[:1].isspace() else "") + f"⟨{inner}⟩" + (" " if text[-1:].isspace() else "")
