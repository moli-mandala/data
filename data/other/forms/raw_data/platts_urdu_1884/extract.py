"""Cut the saved DSAL pages of Platts into articles, and apply the checked corrections.

An article is one ``<entry>``.  DSAL page numbers follow the printed pages; an article that runs
over a page break stands on the DSAL page where it ends (its ``<pb n="…"/>`` says so).

The saved pages are not in this repository.  Their articles are, untouched, in ``articles.jsonl.xz``
(one line per article: page, number on that page, HTML).  To write that file again::

    python extract.py …/pages.tar.xz        # checks each page against pages.csv first
"""
from __future__ import annotations

import csv
import hashlib
import json
import lzma
import re
import sys
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTICLES = HERE / "articles.jsonl.xz"
START = "rounded shadow px-4 py-3"
END = "container mb-3 roboto_slab_regular"


def cut_pages(archive: Path):
    """(page, number on that page, article HTML), untouched, from the archive of saved pages."""
    with (HERE / "pages.csv").open(encoding="utf-8", newline="") as handle:
        known = {f"{int(row['Page']):05d}.html": row for row in csv.DictReader(handle)}
    with tarfile.open(archive) as tar:
        members = {m.name[-10:]: m for m in tar.getmembers() if re.search(r"(?:^|/)\d{5}\.html$", m.name)}
        if set(members) != set(known):
            raise ValueError("the archive does not hold the pages of pages.csv")
        for name, member in sorted(members.items()):
            data = tar.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != known[name]["SHA256"]:
                raise ValueError(f"{name} differs from pages.csv")
            text = data.decode("utf-8")
            begin = text.index(START) + len(START) + 2
            number = 0
            for part in re.split(r"(?=<entry>)", text[begin:text.index(END, begin)]):
                if part.startswith("<entry>"):
                    number += 1
                    yield int(name[:5]), number, part.split("</div>", 1)[0].strip()
            if number != int(known[name]["Entries"]):
                raise ValueError(f"{name}: {number} articles, pages.csv counts {known[name]['Entries']}")


def articles(path: Path = ARTICLES):
    """(page, number on that page, article HTML) as DSAL has them."""
    with lzma.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield tuple(json.loads(line))


def read_corrections(path: Path) -> dict[tuple[int, int], list[dict]]:
    fixes = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            fixes[int(row["Page"]), int(row["Entry"])].append(row)
    return fixes


MARKED = re.compile(r"(<(?:hw|i|d|pa|at|he|is)>.*?</(?:hw|i|d|pa|at|he|is)>|<[^>]*>)", re.S)


def respell(html: str, wrong: str, right: str) -> tuple[str, int]:
    """Replace a whole word of the English text; headwords and italics are left alone."""
    word = re.compile(rf"(?<![\w'’ʼ]){re.escape(wrong)}(?![\w'’ʼ])")
    parts = MARKED.split(html)
    total = 0
    for i in range(0, len(parts), 2):
        parts[i], n = word.subn(right, parts[i])
        total += n
    return "".join(parts), total


def corrected(corrections: Path, words: Path | None = None, source: Path = ARTICLES):
    """Articles with their corrections applied: (page, number, part, raw HTML, corrected HTML, fixes).

    ``corrections`` repairs damaged passages, ``words`` typing errors in the English meanings.  A repair can
    divide an article that DSAL ran together with the next: the pieces are parts "", "b", "c".
    """
    fixes = read_corrections(corrections)
    spellings = read_corrections(words) if words else {}
    used = set()
    for page, number, raw in articles(source):
        html = unicodedata.normalize("NFC", raw)
        for fix in fixes.get((page, number), ()):
            if html.count(fix["Find"]) != int(fix["Count"] or 1):
                raise ValueError(f"p. {page}, entry {number}: {fix['Find']!r} does not occur "
                                 f"{fix['Count'] or 1} time(s)")
            html = html.replace(fix["Find"], fix["Replace"])
        for fix in spellings.get((page, number), ()):
            html, times = respell(html, fix["DSAL"], fix["Corrected"])
            if times != int(fix["Count"]):
                raise ValueError(f"p. {page}, entry {number}: {fix['DSAL']!r} found {times} time(s)")
        if (page, number) in fixes:
            used.add((page, number))
        done = fixes.get((page, number), []) + list(spellings.get((page, number), []))
        for part, piece in zip(("", "b", "c"), re.split(r"\s+(?=<entry>)", html.strip())):
            yield page, number, part, raw, piece, done
    missing = set(fixes) - used
    if missing:
        raise ValueError(f"corrections for articles that do not exist: {sorted(missing)[:5]}")


if __name__ == "__main__":
    lines = [json.dumps(article, ensure_ascii=False) for article in cut_pages(Path(sys.argv[1]))]
    with lzma.open(ARTICLES, "wt", encoding="utf-8", preset=9) as out:
        out.write("\n".join(lines) + "\n")
    print(len(lines), "articles")
