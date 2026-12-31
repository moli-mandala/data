#!/usr/bin/env python3
"""Read which texts each entry of the Old Marathi dictionary is cited from.

``tulpule.py`` kept the headword, meaning and etymology of an entry and left its quotations
out. The dictionary prints the sign of the text after every quotation (``Jñā. 9.40;``), and its
front matter gives a date for nearly all of these texts, so the signs say from when a word is
attested. This script reads them from the same Digital Dictionaries of South Asia pages and
writes ``tulpule_1999/citations.csv.gz`` (Entry_Key, Siglum, Locator), which ``attestations.py``
joins with ``data/texts/``.

A sign counts only where the dictionary prints it right after a quotation, after the previous
citation of the same quotation, or after the bracketed remark that follows a quotation. The
pages spell some signs in several ways; ``SPELLINGS`` and ``PLACES`` list them.

Run from the repository, with the folder or the ``pages.tar.xz`` that holds 001.html to 807.html::

    uv run --with beautifulsoup4 --with lxml python \
        data/other/forms/raw_data/tulpule_citations.py PAGES
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOURCE_ID = "tulpule1999"
SIGLA = ROOT / "data/texts/sigla.csv"
OUTPUT = Path(__file__).resolve().parent / "tulpule_1999/citations.csv.gz"

# Signs that the pages print in another way than the dictionary's own list of sources. A sign that
# only lacks an accent, or has a wrong one, needs no line here.
SPELLINGS = {"NāmGā": "Nām", "SopānGā": "Sopān", "MuktāGā": "Muktā", "Cāṅg": "CāṅgGā"}
# Places of inscriptions, printed short or in another spelling.
PLACES = {
    "Paṇḍhar": "Paṇḍharpūr", "Unhak": "Unhakdev", "Maṭh": "Maṭhgāv", "Dive": "Dive-Āgar",
    "Divẽ": "Dive-Āgar", "Dhābā": "Dhābādev", "Maṅgaḷ": "Maṅgaḷveḍhe", "Paḷas": "Paḷasdev",
    "Khāṭe": "Khāṭegrām", "Rāñjalī": "Rāñjlī", "Rāñjaḷī": "Rāñjlī", "Māṇḍavī": "Māṇḍvī",
    "Vazur": "Vajhur", "Venture": "Veture", "Parel": "Paraḷ", "Māṇakeśvara": "Māṇkeśvar",
    "Kavlāpūr": "Kavalāpūr",
}
ROMAN = {"": 0, "I": 1, "II": 2, "III": 3, "IV": 4}

WORD = r"[A-ZĀĪŪĒŌṚŚṢṬḌṆÑḶṄÄÖÜ][\wĀ-ỹ̃ïü-]*"
INSCRIPTION = re.compile(rf"({WORD}(?: {WORD})?)\.?,? (?:SI|CPI|S\.I|C\.P\.I)\b\.?,?(?: (I{{1,3}}|IV)\b)?[.,]*")
ARADHYA = re.compile(r"P\.? ?[ĀA]r[āa]dhya[\w-]*\.?")
SIGN = re.compile(rf"({WORD}(?:\(S\))?)(?=[.,;: \d(]|$)[.,]*")


def fold(value: str) -> str:
    """Letters only, without accents and case, to compare one spelling with another."""
    value = unicodedata.normalize("NFD", value.lower())
    return "".join(c for c in value if c.isalnum())


def plain(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value).replace("\xa0", " ")).strip()


class Signs:
    """The dictionary's own signs, from data/texts/sigla.csv."""

    def __init__(self, path: Path = SIGLA):
        with path.open(encoding="utf-8", newline="") as stream:
            signs = [r["Siglum"] for r in csv.DictReader(stream) if r["Source"] == SOURCE_ID]
        self.exact = {unicodedata.normalize("NFC", s) for s in signs}
        self.texts = {s for s in self.exact if not re.search(r" (SI|CPI)\b", s)}
        folded = Counter(fold(s) for s in self.texts)
        self.folded = {fold(s): s for s in self.texts if folded[fold(s)] == 1}
        # place -> {number of the inscription: sign}
        self.places: dict[str, dict[int, str]] = {}
        for sign in self.exact - self.texts:
            m = re.fullmatch(r"(.+) (?:SI|CPI)(?: (I{1,3}|IV))?", sign)
            if m:
                self.places.setdefault(fold(m[1]), {})[ROMAN[m[2] or ""]] = sign

    def text(self, word: str) -> str:
        if word in self.texts:
            return word
        if word in SPELLINGS:
            return SPELLINGS[word]
        if fold(word) in self.folded:
            return self.folded[fold(word)]
        return "Sū" if re.fullmatch(r"S[ūü][A-ZĀ][\wĀ-ỹ]*", word) else ""

    def inscription(self, place: str, number: str) -> str:
        """The sign of one inscription; ``Place SI`` where one of several is cited without number."""
        place = PLACES.get(place, place)
        found = self.places.get(fold(place))
        if not found:
            starts = [k for k in self.places if len(fold(place)) >= 4 and k.startswith(fold(place))]
            if len(starts) != 1:
                return ""
            found = self.places[starts[0]]
        if ROMAN[number or ""] in found:
            return found[ROMAN[number or ""]]
        if len(found) == 1:
            return next(iter(found.values()))
        return "" if number else found.get(0, "")


def read(text: str, signs: Signs) -> tuple[list[tuple[str, str]], list[str]]:
    """Citations in the words that follow one quotation, and what looks like one but is unknown."""
    found, unknown = [], []
    text = plain(text)
    # The first citation can follow a bracketed remark, a closing bracket or a meaning.
    for number, piece in enumerate(re.split(r";", text)):
        piece = piece.strip(" ,.)]")
        if number == 0:
            piece = re.sub(r"^(?:\([^()]*\)|\[[^\]]*\])\s*[.,]?\s*", "", piece)
        if not piece or re.match(r"\(?cf\b", piece):
            continue
        sign, end = "", 0
        if m := ARADHYA.match(piece):
            sign, end = "P. Ārādhya-carita", m.end()
        elif m := INSCRIPTION.match(piece):
            sign, end = signs.inscription(m[1], m[2] or ""), m.end()
            if not sign:
                unknown.append(m[0])
        elif m := SIGN.match(piece):
            sign, end = signs.text(m[1]), m.end()
            if not sign and re.match(r"\s*\d", piece[m.end():]):
                unknown.append(m[1])
        elif number == 0:
            # an English meaning stands between the quotation and the sign
            for m in SIGN.finditer(piece):
                if signs.text(m[1]) and re.match(r"\s*\d", piece[m.end():]):
                    sign, end = signs.text(m[1]), m.end()
                    break
        if sign:
            locator = re.match(r"[\s,.]*([^()\[\]]*)", piece[end:])[1].strip(" ,.;:")
            found.append((sign, locator if re.match(r"[\dl]", locator) else ""))
    return found, unknown


def pages(path: Path):
    """(page number, HTML) for a folder of pages or for the stored archive."""
    if path.is_dir():
        for file in sorted(path.glob("[0-9]*.html")):
            yield int(file.stem), file.read_text(encoding="utf-8")
        return
    with tarfile.open(path) as archive:
        members = {Path(m.name).stem: m for m in archive.getmembers() if m.name.endswith(".html")}
        for stem in sorted(members):
            if stem.isdigit():
                yield int(stem), archive.extractfile(members[stem]).read().decode("utf-8")


def quotations(html: str):
    """(entry number on the page, the words after each quotation up to the next one)."""
    from bs4 import BeautifulSoup, NavigableString, Tag

    def walk(node, out):
        for child in node.children:
            if isinstance(child, Tag):
                if child.name == "hw":
                    continue
                if child.name == "d":
                    out.append([""])
                elif child.name == "b" and child.get_text(strip=True).isdigit():
                    out.append(None)  # the number of a sense ends the words after a quotation
                else:
                    walk(child, out)
            elif isinstance(child, NavigableString) and out and out[-1] is not None:
                out[-1].append(str(child))

    soup = BeautifulSoup(html, "lxml")
    # tulpule.py numbers the entries of a page the same way
    for ordinal, hw in enumerate(soup.find_all("hw"), 1):
        out: list = []
        walk(hw.parent, out)
        for words in out:
            if words is not None:
                yield ordinal, "".join(words)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--unknown", type=int, default=0, help="print this many unread signs")
    args = parser.parse_args()
    signs = Signs()
    rows, unknown, number = {}, Counter(), 0
    for page, html in pages(args.pages):
        for ordinal, words in quotations(html):
            number += 1
            found, strange = read(words, signs)
            unknown.update(strange)
            for sign, locator in found:
                rows[f"tulpule:p{page}:e{ordinal}", sign, locator] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["Entry_Key", "Siglum", "Locator"])
    writer.writerows(rows)
    args.output.write_bytes(gzip.compress(text.getvalue().encode("utf-8"), 9, mtime=0))
    print(f"{number} quotations, {len(rows)} citations of {len({k for k, *_ in rows})} entries, "
          f"{sum(unknown.values())} signs not read")
    for sign, count in unknown.most_common(args.unknown):
        print(count, sign)


if __name__ == "__main__":
    main()
