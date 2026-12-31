"""The text of the dictionary: DSAL's paragraphs, with their typing errors repaired.

``entries.tsv.gz`` holds the 10,653 paragraphs as the Digital South Asia Library gives them
(page, number on the page, markup). ``python extract.py --archive pages.tar.xz`` builds it from a
copy of the site's 1,166 pages. ``corrections.csv`` lists every place where that text differs from
the printed page; ``load`` applies it and undoes two habits of the digital edition:

* Pashto words that stand side by side were typed into one tag in the wrong order. ``Y. X`` in the
  book (the end of one reference and the next headword) is ``X .Y`` in the text.
* Raverty's italic *æ* was typed ``œ``, and his apostrophe ``ʿ``; in the English text *æ*, *Æ*, *é*, *ê* and *à*
  came out as quotation marks, a circumflex and an ellipsis.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import tarfile
import unicodedata as ud
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRIES = HERE / "entries.tsv.gz"
CORRECTIONS = HERE / "corrections.csv"
PAGES = 1166
PARAGRAPHS = 10653

START = "rounded shadow px-4 py-3'>"
END = "<div class='container mb-3 roboto_slab_regular'"


def _clean(markup: str) -> str:
    return re.sub(r"\s+", " ", ud.normalize("NFC", markup)).strip()


def read_archive(path: Path) -> list[tuple[int, int, str]]:
    """Every paragraph of the saved pages: ``(page, number, markup)``."""
    out = []
    with tarfile.open(path) as archive:
        members = sorted((m for m in archive.getmembers() if re.search(r"\d{5}\.html$", m.name)),
                         key=lambda m: m.name)
        if len(members) != PAGES:
            raise SystemExit(f"{path}: {len(members)} pages instead of {PAGES}")
        for member in members:
            page = int(re.search(r"(\d{5})\.html$", member.name)[1])
            text = archive.extractfile(member).read().decode("utf-8")
            start = text.index(START) + len(START)
            body = text[start:text.index(END, start)]
            for number, part in enumerate(re.split(r'<span class="new_p">', body)[1:], 1):
                # three paragraphs run into the heading of the next letter
                markup = re.split(r"</span>\s*(?:</div>|<letter>)", part, maxsplit=1)[0]
                out.append((page, number, _clean(markup)))
    return out


def write_entries(entries: list[tuple[int, int, str]], path: Path = ENTRIES) -> None:
    text = "".join(f"{page}\t{number}\t{markup}\n" for page, number, markup in entries)
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as out:
        out.write(text.encode("utf-8"))


def read_entries(path: Path = ENTRIES) -> list[tuple[int, int, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="\n") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle]
    entries = [(int(page), int(number), markup) for page, number, markup in rows]
    if len(entries) != PARAGRAPHS:
        raise SystemExit(f"{path}: {len(entries)} paragraphs instead of {PARAGRAPHS}")
    return entries


def read_corrections(path: Path = CORRECTIONS) -> dict[tuple[int, int], list[dict]]:
    out = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[int(row["Page"]), int(row["Number"])].append(row)
    return out


def correct(page: int, number: int, markup: str, rows: list[dict]) -> str:
    for row in rows:
        if markup.count(row["Typed"]) != int(row["Count"]):
            raise ValueError(f"p. {page}, entry {number}: {row['Typed']!r} is not in the text")
        markup = markup.replace(row["Typed"], row["Printed"])
    return markup


def settle(markup: str) -> str:
    """Put lumped Pashto words in their printed order and use Raverty's letters."""

    def split(m: re.Match) -> str:
        text = m[1].strip()
        if "<" in text:
            return m[0]
        if re.search(r"\S ?[.;] ?\S", text):
            mark = re.search(r"[.;]", text)[0]
            parts = [x.strip() for x in re.split(r"[.;]", text)]
            if len(parts) == 2 and all(parts):
                after, before = parts
                words = ", ".join(f"<pa>{x.strip()}</pa>" for x in reversed(before.split(",")))
                return f"{words}{mark} <pa>{after}</pa>"
        if " ," in text:
            parts = [x.strip() for x in text.split(",") if x.strip()]
            return ", ".join(f"<pa>{x}</pa>" for x in reversed(parts))
        return m[0]

    markup = re.sub(r"<pa>(.*?)</pa>", split, markup)
    parts = re.split(r"(<i>.*?</i>|<pa>.*?</pa>)", markup)     # English text and Pashto words take turns
    for i, part in enumerate(parts):
        parts[i] = part.replace("œ", "æ") if i % 2 else part.translate(_ENGLISH_SIGNS).replace("Kœm", "Kæm")
    return "".join(parts).replace("ʿ", "’")


# letters of the English text that came out as signs: Crat‘va, sucr‚, tˆte-…-tˆte, ’alī (Æalī)
_ENGLISH_SIGNS = str.maketrans({"‘": "æ", "’": "Æ", "‚": "é", "ˆ": "ê", "…": "à"})


def load() -> list[tuple[int, int, str, str]]:
    """``(page, number, DSAL's markup, repaired markup)`` for every paragraph."""
    corrections = read_corrections()
    entries = read_entries()
    unknown = set(corrections) - {(page, number) for page, number, _ in entries}
    if unknown:
        raise ValueError(f"corrections for paragraphs that do not exist: {sorted(unknown)}")
    return [(page, number, markup,
             settle(correct(page, number, markup, corrections.get((page, number), []))))
            for page, number, markup in entries]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, required=True,
                        help="pages.tar.xz, the saved pages of the DSAL edition")
    args = parser.parse_args()
    entries = read_archive(args.archive)
    if len(entries) != PARAGRAPHS:
        raise SystemExit(f"{len(entries)} paragraphs instead of {PARAGRAPHS}")
    write_entries(entries)
    print(f"{len(entries)} paragraphs written to {ENTRIES}")


if __name__ == "__main__":
    main()
