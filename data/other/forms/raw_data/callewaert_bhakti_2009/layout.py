"""Read the PDF's glyphs and cut the two-column pages into dictionary entries.

A headword is set in bold PAVITRI at 16 pt and always begins its line; bold PAVITRI at 14 pt marks a
sub-headword, plain 14 pt a Hindi quotation or equivalent. Bold is drawn with text rendering mode 2,
which only shows in the content stream, so the glyphs are read with a small pdfminer device.
"""

from __future__ import annotations

import re
from multiprocessing import Pool

from pdfminer.pdfdevice import PDFTextDevice
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.utils import apply_matrix_pt

import pavitri

FIRST_PAGE, LAST_PAGE = 17, 2205      # PDF pages of the dictionary proper (1-16 are scanned front matter)
COLUMN_SPLIT = 299                    # x of the gutter
HEADER_Y = 745                        # running heads and page numbers stand above this line
CHAPTER_SIZE = 30                     # the 40 pt initial that opens each letter

# Markers round styled text. Private-use characters cannot occur in the source.
HEAD, HEAD_END = "\ue000", "\ue001"   # main headword
SUB, SUB_END = "\ue002", "\ue003"     # sub-headword
ITAL, ITAL_END = "\ue004", "\ue005"
BOLD, BOLD_END = "\ue006", "\ue007"   # bold roman: sense numbers and the bold ~ of an idiom
SUP, SUP_END = "\ue008", "\ue009"     # homonym numbers
MARKERS = {"H": (HEAD, HEAD_END), "B": (SUB, SUB_END), "I": (ITAL, ITAL_END),
           "b": (BOLD, BOLD_END), "S": (SUP, SUP_END)}
HINDI = "HBD"


class _Glyphs(PDFTextDevice):
    """Collect (text, font, size, rendering mode, x, y) for every glyph of a page."""

    def __init__(self, manager):
        super().__init__(manager)
        self.out = []

    def render_string(self, textstate, seq, ncs, graphicstate):
        self.mode = textstate.render
        return super().render_string(textstate, seq, ncs, graphicstate)

    def render_char(self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate):
        x, y = apply_matrix_pt(matrix, (0, rise))
        self.out.append((font.to_unichr(cid), str(font.fontname), abs(matrix[3]) * fontsize,
                         self.mode, x, y))
        return font.char_width(cid) * fontsize * scaling


def _read(job):
    path, first, last = job
    manager = PDFResourceManager(caching=True)
    pages = []
    with open(path, "rb") as handle:
        numbers = set(range(first - 1, last))
        for number, page in zip(sorted(numbers), PDFPage.get_pages(handle, pagenos=numbers)):
            device = _Glyphs(manager)
            PDFPageInterpreter(manager, device).process_page(page)
            pages.append((number + 1, lines(device.out), initials(device.out)))
    return pages


def read_pages(path, first=FIRST_PAGE, last=LAST_PAGE, processes=4, step=16):
    """Yield (PDF page, text lines, chapter initial) in page order."""
    jobs = [(str(path), a, min(a + step - 1, last)) for a in range(first, last + 1, step)]
    with Pool(processes) as pool:
        for pages in pool.imap(_read, jobs):
            yield from pages


def style(font: str, size: float, mode: int) -> str:
    """H headword, B sub-headword, D plain Hindi, L roman, b bold roman, I italic, S superscript."""
    if "PAVITRI" in font:
        return ("H" if size > 15 else "B") if mode == 2 else "D"
    if size < 8:
        return "S"
    if "Italic" in font:
        return "I"
    return "b" if mode == 2 else "L"


def is_initial(glyph) -> bool:
    return "PAVITRI" in glyph[1] and glyph[2] > CHAPTER_SIZE


def initials(glyphs) -> str:
    return pavitri.decode("".join(g[0] for g in glyphs if is_initial(g))).strip()


def lines(glyphs) -> list[dict]:
    """Group a page's glyphs into column lines holding (style, raw text) runs."""
    out = []
    for glyph in glyphs:
        text, font, size, mode, x, y = glyph
        if y > HEADER_Y or is_initial(glyph):
            continue
        kind, column = style(font, size, mode), 1 if x < COLUMN_SPLIT else 2
        if not out or out[-1]["column"] != column or abs(y - out[-1]["y"]) > 7:
            out.append({"column": column, "y": y, "runs": []})
        runs = out[-1]["runs"]
        if runs and runs[-1][0] == kind:
            runs[-1][1] += text
        else:
            runs.append([kind, text])
    return out


def opens_entry(runs) -> bool:
    """True when a line starts with a main headword, its homonym number or the hyphen of a suffix."""
    rest = [r for r in runs if r[0] != "S" and r[1].strip(" -&")]
    if not rest:
        return False
    if rest[0][0] == "H":
        return True
    # one headword (सुकिया) has its first syllable in plain type
    return (rest[0][0] in HINDI and len(rest) > 1 and rest[1][0] == "H"
            and not re.search(r"\s", rest[0][1] + rest[1][1][:1]))


def entries(pages) -> list[dict]:
    """Join lines into entries: a new one starts where a line opens with a main headword.

    ``number`` counts the entries that begin in the same column, so an entry's address (page,
    column, number) can be checked by eye. A homonym number may precede the headword.
    """
    out: list[dict] = []
    chapter, before = "", []
    for page, page_lines, initial in pages:
        chapter = initial or chapter
        counts = {1: 0, 2: 0}
        for line in page_lines:
            runs = [r for r in line["runs"] if r[1]]
            if not "".join(r[1] for r in runs).strip():
                continue
            if opens_entry(runs):
                counts[line["column"]] += 1
                out.append({"page": page, "column": line["column"], "number": counts[line["column"]],
                            "chapter": chapter, "runs": []})
            if not out:
                before.append((page, runs))
                continue
            out[-1]["runs"].extend([kind, text] for kind, text in runs)
    if before:
        raise ValueError(f"text before the first headword: {before[:3]}")
    return out


def join_runs(runs) -> list[list[str]]:
    """Merge runs of one style and put syllables back together that were split across two styles."""
    out: list[list[str]] = []
    for i, (kind, text) in enumerate(runs):
        if not text.strip() and i + 1 < len(runs) and runs[i + 1][0] in HINDI \
                and runs[i + 1][1].startswith("¡"):
            continue                                          # the blank of "छी" + " " + "ँचा"
        if out and out[-1][0] == kind:
            out[-1][1] += text
        else:
            out.append([kind, text])
    i = 1
    while i < len(out):
        left, right = out[i - 1], out[i]
        if left[0] in HINDI and right[0] in HINDI:
            if right[1].lstrip().startswith("¡"):             # "छी ँ" stands for "छीँ"
                left[1], right[1] = left[1].rstrip(), right[1].lstrip()
                if not left[1] and i > 1 and out[i - 2][0] in HINDI:
                    out.pop(i - 1)
                    i -= 1
                    continue
            while left[1] and left[1][-1] in pavitri.UNFINISHED and right[1][:1].strip() \
                    and right[1][0] not in "&]-¼½":
                right[1] = left[1][-1] + right[1]
                left[1] = left[1][:-1]
            if left[1] and left[1][-1].strip() and left[1][-1] not in "&]-½¼":
                while right[1] and right[1][0] in pavitri.DEPENDENT:
                    left[1] += right[1][0]
                    right[1] = right[1][1:]
            if not right[1]:
                out.pop(i)
            if not left[1]:
                out.pop(i - 1)
                i = max(1, i - 1)
                continue
            if i < len(out) and out[i - 1][0] == out[i][0]:
                out[i - 1][1] += out[i][1]
                out.pop(i)
                continue
        i += 1
    merged: list[list[str]] = []
    for kind, text in out:
        if merged and merged[-1][0] == kind:
            merged[-1][1] += text
        else:
            merged.append([kind, text])
    return merged


def marked(entry, warnings: list | None = None) -> str:
    """One Unicode string for an entry, with markers round headwords, italics, bold and superscripts."""
    out = ""
    for kind, raw in join_runs(entry["runs"]):
        text = pavitri.decode(raw, warnings) if kind in HINDI else raw
        if kind not in MARKERS or not text.strip():
            out += text
            continue
        for part in re.split(r"([\[\]])", text):              # brackets stay outside the markers
            core = part.strip()
            if not core or core in "[]":
                out += part
                continue
            start = part.index(core[0])
            end = start + len(core)
            out += part[:start] + MARKERS[kind][0] + core + MARKERS[kind][1] + part[end:]
    return mend(out)


def mend(text: str) -> str:
    """Rejoin headwords whose letters or hyphens are set partly in another type style."""
    letter = "[\u0900-\u0963\u0971-\u097f]"
    text = re.sub(f"{SUP_END} *-{HEAD}", f"{SUP_END} {HEAD}-", text)
    text = text.replace(f"{SUB}-{SUB_END}{HEAD}", HEAD + "-").replace(
        f"{HEAD_END}{SUB}-{SUB_END}", "-" + HEAD_END)
    text = text.replace(f"{SUB}-{SUB_END}", "-")
    text = re.sub(f"{SUB}([^{SUB_END}]*){SUB_END}{HEAD}([^{HEAD_END}]*){HEAD_END}",
                  f"{SUB}\\1\\2{SUB_END}", text)
    for start, end in ((HEAD, HEAD_END), (SUB, SUB_END)):
        text = re.sub(f"{end}({letter}+){start}", r"\1", text)
        text = re.sub(f"({letter}+){start}", f"{start}\\1", text)
        text = re.sub(f"{end}({letter}+)", f"\\1{end}", text)
    return text


VISIBLE = str.maketrans({HEAD: "<H>", HEAD_END: "</H>", SUB: "<B>", SUB_END: "</B>", ITAL: "<I>",
                         ITAL_END: "</I>", BOLD: "<b>", BOLD_END: "</b>", SUP: "<S>", SUP_END: "</S>"})


def visible(text: str) -> str:
    """The marked string with readable tags (for debugging and the corrections table)."""
    return text.translate(VISIBLE)


HIDDEN = {tag: chr(code) for code, tag in VISIBLE.items()}


def hidden(text: str) -> str:
    """The reverse of ``visible``."""
    return re.sub(r"</?[HBIbS]>", lambda m: HIDDEN[m.group()], text)
