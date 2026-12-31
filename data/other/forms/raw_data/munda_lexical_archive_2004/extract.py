#!/usr/bin/env python3
"""Cut five dictionaries of the Munda Lexical Archive out of IndianLexicon.pdf as plain text.

The PDF reprints the archive's ASCII files page by page.  ``pdftotext -layout`` keeps the line
breaks, the indentation of subentries and every hyphen; only page numbers, blank page ends and the
archive's own trailing lists of incomplete IDs are dropped here.

    python3 -I extract.py IndianLexicon.pdf [output directory]
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

PDF_SHA256 = "b78a33a4c42f88852c299cabd3807c71a2014d6efd8051ff8c9ccedea99304f0"
SECTIONS = {"gutob": (3458, 3603), "juang": (3604, 3812), "korku": (3964, 4101),
            "remo": (4102, 4332), "sora": (4333, 4651)}
LICENCE_END = "use by speakers and students of the languages they describe, in perpetuity."


def section(pdf: Path, name: str) -> str:
    first, last = SECTIONS[name]
    pages = subprocess.run(["pdftotext", "-layout", "-f", str(first), "-l", str(last), str(pdf), "-"],
                           check=True, capture_output=True).stdout.decode("utf-8").split("\f")
    if len(pages) != last - first + 2 or pages[-1].strip():
        raise ValueError(f"{name}: expected {last - first + 1} pages")
    lines = []
    for number, page in enumerate(pages[:-1], first):
        page = page.rstrip()
        if not page.endswith(str(number)):
            raise ValueError(f"{name}: page {number} lost its number")
        lines += [f"=== page {number}", *page[:-len(str(number))].rstrip().split("\n")]
    text = "\n".join(line.rstrip() for line in lines) + "\n"
    heading = re.search(rf"^{name.title()}\n+Copyright \(c\) 2004", text, re.M)
    text = text[text.index(LICENCE_END, heading.start()) + len(LICENCE_END):]
    tail = re.search(r"^(?:These IDs have (?:fewer|only)|\d+ lines \(marked|\. #\d+x\.$|\^L$)", text, re.M)
    return (text[:tail.start()] if tail else text).strip("\n") + "\n"


def main() -> None:
    pdf = Path(sys.argv[1])
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("unexpected IndianLexicon.pdf")
    for name in SECTIONS:
        text = section(pdf, name)
        (output / f"{name}.txt").write_text(text, encoding="utf-8")
        print(name, len(text), "characters,", len(re.findall(r"#\d+x?\.", text)), "numbered records")


if __name__ == "__main__":
    main()
