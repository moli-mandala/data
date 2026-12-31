#!/usr/bin/env python3
"""Read David Stampe's "Munda Etyma" (1985): cognate sets that join Pinnow 1959 and Munda 1968.

``etyma.txt`` is the text layer of pp. 2713-2933 of IndianLexicon.pdf, which reprints the file
STAMPE-DM--MP.NEW.84.  A set has a meaning, one block of words per language, a remark (``|``), and
the numbers of the older works: V and C (vowel and consonant chapters) are Pinnow's sets, which
SEAlang and Jambu write V and K, and M is a page of Munda's thesis::

    ``^ear of grain'':
    So. A-gale
      ~ gAlE `ear of grain'.
    Kh. gOlE `ear of grain'.
    @(V182,M079)

    python3 -I read_sets.py IndianLexicon.pdf     # writes etyma.txt again
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF_SHA256 = "b78a33a4c42f88852c299cabd3807c71a2014d6efd8051ff8c9ccedea99304f0"
PAGES = 2713, 2933
LANGUAGES = {
    "So": "so", "Go": "go", "Gu": "gu", "Re": "re", "Gt": "gt", "Kh": "kh", "Ju": "ju", "Ku": "ko",
    "Sa": "sa", "Ma": "Mahali", "Mu": "mu", "Ho": "ho", "Bh": "Birhor", "Kw": "kw", "As": "Asuri",
    "Tu": "Turi", "Bj": "Birjia", "KW": "PKher",
}
# Proto-Gutob-Remo, Nihali and four varieties that Jambu has no words of
SKIPPED = {"GR", "Na", "Dh", "Mw", "Kr", "Bahn"}
LETTERS = str.maketrans({"A": "ə", "O": "ɔ", "E": "ɛ", "I": "ɪ", "U": "ʊ", "G": "ŋ", "J": "ñ",
                         "D": "ḍ", "T": "ṭ", "R": "ṛ", "N": "ṇ", "?": "ʔ", "+": "ɨ", "$": "ʃ", "@": "ə"})
# glosses that lost their opening quote in the file
REPAIRS = {
    "~ Ayu'b lumbA? a little after nightfall'.": "~ Ayu'b lumbA? `a little after nightfall'.",
    "~ basaG warm, hot, to boil'.": "~ basaG `warm, hot, to boil'.",
    "~ AloG? deep": "~ AloG? `deep'",
    "Sa. da? water": "Sa. da? `water'.",
    "Sa. khil certain sub-septs have this as part of their designation.":
        "Sa. khil `certain sub-septs have this as part of their designation'.",
    "Kh. murun (coralla of) mohua tree (%Bassia_latifolia)":
        "Kh. murun `(coralla of) mohua tree (%Bassia_latifolia)'",
}


def extract(pdf: Path) -> str:
    first, last = PAGES
    pages = subprocess.run(["pdftotext", "-layout", "-f", str(first), "-l", str(last), str(pdf), "-"],
                           check=True, capture_output=True).stdout.decode("utf-8").split("\f")[:-1]
    lines = []
    for number, page in enumerate(pages, first):
        page = page.rstrip()
        if not page.endswith(str(number)):
            raise ValueError(f"page {number} lost its number")
        lines += [f"=== page {number}", *page[:-len(str(number))].rstrip().split("\n")]
    text = "\n".join(line.rstrip() for line in lines)
    return text[:text.index("\nhttp://ling.lll.hawaii.edu")].rstrip() + "\n"     # address and licence follow


def house(form: str) -> str:
    """Stampe's ASCII letters in the letters that Jambu shows."""
    form = re.sub(r"'(?=[bdDjgʔ])", "ˀ", form.replace("`", ""))
    form = form.translate(LETTERS)
    return re.sub(r"~", "\u0303", form)


def read_forms(text: str) -> list[tuple[str, str]]:
    """The words of one language block with their glosses, without the remarks after ``|`` and ``!``."""
    text = re.sub(r"\|.*?(?=\n~|\Z)", "", text, flags=re.S)
    text = re.sub(r"!.*?(?=\n\s*~|\Z)", "", text, flags=re.S).replace("\n", " ")
    pieces, end = [], 0
    # a gloss closes with ' before a space, a stop or the end; ' inside a word is a glottal closure
    for match in re.finditer(r"`(.*?)'(?=[\s.,;)\[]|$)", text):
        pieces.append((text[end:match.start()], match[1]))
        end = match.end()
    if text[end:].strip(" .,;"):
        pieces.append((text[end:], ""))
    words = []
    for piece, gloss in pieces:
        piece = re.sub(r"(?:\bE\.g\.|#).*$", "", piece)
        for part in re.split(r"\s*(?:~(?=\s|$)|(?<=\s)~|,,?(?=\s|$)|;|(?<=[\w?')])/ )\s*", piece):
            part = re.sub(r"\([^)]*(?:\)|$)|\sM\d{3}\W*$", "", part).split("\\")[0].strip(" .,:")
            if part and not re.search(r"\?\?|[#)]|\. |  |^\[|^M", part):
                words.append((part, gloss))
    # "a ~ b `gloss'": the gloss belongs to both
    for i in range(len(words) - 2, -1, -1):
        if not words[i][1]:
            words[i] = words[i][0], words[i + 1][1]
    return words


def read_sets(path: Path = HERE / "etyma.txt") -> list[dict]:
    sets, current, state = [], None, ""
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if line.startswith("=== page"):
            page = int(line.split()[-1])
            continue
        line = REPAIRS.get(line, line)
        head = re.match(r"^``(.*)$", line)
        if head:
            current = {"set": len(sets) + 1, "page": page, "head": head[1], "body": [], "numbers": ""}
            sets.append(current)
            state = "body" if "''" in head[1] else "head"
        elif current is None:
            continue
        elif state == "head":
            current["head"] += " " + line
            state = "body" if "''" in line else "head"
        elif line.startswith("@"):
            current["numbers"] += line
        elif line:
            current["body"].append(line)
    for item in sets:
        gloss = re.sub(r"''.*$", "", item.pop("head")).replace("^", "").replace("_", " ")
        item["gloss"] = re.sub(r"\s+", " ", gloss).strip(" :")
        blocks, remark = [], False
        for line in item.pop("body"):
            tag = re.match(r"^([A-Z][A-Za-z]{0,3})(\.|\b(?=\s|$))\s*(.*)$", line)
            if tag and (tag[1] in LANGUAGES or tag[1] in SKIPPED) and (tag[2] == "." or tag[1] in ("KW", "GR", "Ho")):
                blocks.append([tag[1], tag[3]])
                remark = False
            elif line.startswith("|") or remark or not blocks:
                remark = True
            else:
                blocks[-1][1] += "\n" + line
        item["words"] = [(LANGUAGES[tag], house(form), gloss or item["gloss"])
                         for tag, text in blocks if tag in LANGUAGES for form, gloss in read_forms(text)]
        printed = re.findall(r"(cf\.[^)]*|)([VCM])(\d{3})([a-zA-Z]?)", item["numbers"])
        before_cf = re.split(r"\bcf\.", item["numbers"])[0]
        item["pinnow"] = [("K" if a == "C" else a) + str(int(n)) + x.lower()
                          for a, n, x in re.findall(r"([VC])(\d{3})([a-zA-Z]?)", before_cf)]
        item["munda"] = [int(n) for n in re.findall(r"M(\d{3})", before_cf)]
    return sets


if __name__ == "__main__":
    pdf = Path(sys.argv[1])
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("unexpected IndianLexicon.pdf")
    (HERE / "etyma.txt").write_text(extract(pdf), encoding="utf-8")
    print(len(read_sets()), "sets")
