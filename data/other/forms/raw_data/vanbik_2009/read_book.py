#!/usr/bin/env python3
"""Read the cognate sets of VanBik 2009 out of the PDF of the book into the tables beside this file.

    uv run python data/other/forms/raw_data/vanbik_2009/read_book.py STEDT_Monograph8_Proto-Kuki-Chin.pdf

writes ``sets.csv`` (one row for each numbered set), ``proto-forms.csv`` (its reconstructed forms, written out) and
``words.csv`` (the words cited under it, one row for each form).  The book prints the cognates of a set as

    Mara bā ‘be owed’; H. Lai bǎa-I, bàat-II ‘owe (money)’; …

with the forms slanted and the cognate part of a compound in bold.  ``corrections.csv`` has the places where that
punctuation is broken; anything else that does not fit it stops this script.  ``build.py`` makes the source of Jambu
from the tables and does not need the PDF.
"""
from __future__ import annotations

import collections
import csv
import re
import sys
import unicodedata as ud
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES = 626                                 # of the PDF; printed page 1 is page 29
FIRST, LAST = 65, 313                       # printed pages with the sets (chapter 4)
TONES = range(451, 517)                     # chapter 6
LANGUAGES = ("H. Lai", "F. Lai", "Mizo", "Tedim", "Thado Kuki", "Mara", "Paite", "Sizang", "M. Cho", "Khumi", "Asho",
             "Daai", "Kaang", "Matu", "Pang")
LEVELS = "PKC|PCC|PNC|PPC|PSPC"
RAISED = str.maketrans("0123456789h", "⁰¹²³⁴⁵⁶⁷⁸⁹ʰ", "\u0300")     # a grave falls on some raised figures
LOWERED = str.maketrans("0123456789vn", "₀₁₂₃₄₅₆₇₈₉ᵥₙ")
NFC = lambda text: ud.normalize("NFC", text)
NFD = lambda text: ud.normalize("NFD", text)


# --- the page: lines of runs [text, style], with i slanted, b bold (spaced out), u raised, d lowered -----------------
def page_lines(job: tuple[str, int]) -> list[dict]:
    import pdfplumber

    path, index = job
    with pdfplumber.open(path, pages=[index + 1]) as pdf:
        raw = pdf.pages[0].chars
    chars = []
    for k, c in enumerate(raw):
        a, _, skew, d, x, y = c["matrix"]
        size = round(abs(d), 2) or round(c["size"], 2)
        end = x + c["adv"] * abs(a or size)
        bold = "Bold" in c["fontname"]
        if k + 1 < len(raw):                                          # bold letters have one point more behind them
            n = raw[k + 1]
            if abs(n["matrix"][5] - y) < 4 and n["matrix"][4] > x:
                bold = bold or bool(c["text"].strip()) and 0.8 < n["matrix"][4] - end < 1.25
            else:                                                     # the last letter of a line is like the one before it
                bold = bold or bool(c["text"].strip()) and bool(chars) and chars[-1]["b"] and abs(chars[-1]["y"] - y) < 4
        if ud.combining(c["text"][0]) and chars:                      # an accent looks like the letter that bears it
            bold = chars[-1]["b"]
        slanted = abs(skew) > 0.1 * abs(a or 1) or "Italic" in c["fontname"] or "Oblique" in c["fontname"]
        chars.append({"y": y, "x": x, "size": size, "t": c["text"], "i": slanted, "b": bold, "end": end})
    pieces = []                                                       # characters that follow at about one height
    for c in chars:
        if pieces and abs(pieces[-1][-1]["y"] - c["y"]) < 6.5 and abs(pieces[-1][0]["y"] - c["y"]) < 6.5:
            pieces[-1].append(c)
        else:
            pieces.append([c])

    def base(cs):
        count = (collections.Counter(round(c["y"], 1) for c in cs if c["size"] >= 11.5 and c["t"].strip())
                 or collections.Counter(round(c["y"], 1) for c in cs))
        return count.most_common(1)[0][0]

    lines = []
    for piece in pieces:
        y = base(piece)
        hit = [line for line in lines if abs(line["y"] - y) < 6.5]
        if hit:
            hit[-1]["pieces"].append(piece)
            hit[-1]["y"] = base([c for p in hit[-1]["pieces"] for c in p])
        else:
            lines.append({"y": y, "pieces": [piece]})
    out = []
    for line in lines:
        cs = [c for p in sorted(line["pieces"], key=lambda p: min(c["x"] for c in p)) for c in p]
        if not any(c["t"].strip() for c in cs):
            continue
        y, runs = base(cs), []
        for c in cs:
            style = ("i" if c["i"] else "") + ("b" if c["b"] else "") + ("u" if c["y"] > y + 1 else "d" if c["y"] < y - 1 else "")
            if runs and runs[-1][1] == style:
                runs[-1][0] += c["t"]
            else:
                runs.append([c["t"], style])
        out.append({"y": round(y, 1), "x": round(min(c["x"] for c in cs if c["t"].strip()), 1),
                    "size": max(c["size"] for c in cs), "runs": runs})
    return sorted(out, key=lambda line: -line["y"])


def cut(pages: dict[int, list[dict]]) -> list[dict]:
    """The lines of each numbered set; headings without a number only point to another set, and the rest is prose."""
    sets, current, pointers = [], None, 0
    for page, lines in pages.items():
        margin = 108.2 if page % 2 else 72.2
        for line in lines:
            if line["y"] > 735:                                       # the page number
                continue
            text, x = "".join(t for t, _ in line["runs"]), round(line["x"] - margin, 1)
            number = re.match(r"\s*\[(\d{1,4}(?:\.\d)?)\]", text)
            if number and x < 6:
                current = {"Set": number[1], "lines": [], "open": True}
                sets.append(current)
            elif current is None:
                continue
            elif line["size"] < 11.5 or x < 30:
                current["open"] = False
            elif re.match(r"\s+[A-Z][A-Z' /()a-z0-9,.-]+\s+(PKC|PCC|PNC|PM)\s+\*", text):
                current["open"], pointers = False, pointers + 1
            if current["open"]:
                current["lines"].append({"x": x, "page": page, "runs": line["runs"]})
    assert len(sets) == 1358 and pointers == 136, (len(sets), pointers)
    return sets


def marked(lines: list[dict]) -> str:
    """The lines as one text: «…» slanted, {…} bold inside it, ¦ the end of a line, ‖ the end of a page."""
    pieces: list[list] = []

    def add(text, slanted, bold):
        if pieces and pieces[-1][1:] == [slanted, bold]:
            pieces[-1][0] += text
        else:
            pieces.append([text, slanted, bold])

    for k, line in enumerate(lines):
        for text, style in line["runs"]:
            text = re.sub("ı(?=[\u0300-\u036f])", "i", NFD(text).replace("\xa0", " "))
            add(text.translate(RAISED if "u" in style else LOWERED if "d" in style else {}), "i" in style, "b" in style)
        turned = k + 1 < len(lines) and lines[k + 1]["page"] != line["page"]
        add("\n‖" if turned else "\n", pieces[-1][1], pieces[-1][2])
    out = ""
    for text, slanted, bold in pieces:
        core = text.strip()
        if slanted and core:
            before, after = text[:len(text) - len(text.lstrip())], text[len(text.rstrip()):]
            out += before + ("«{" + core + "}»" if bold else "«" + core + "»") + after
        else:
            out += text
    out = out.replace("\n", " ¦ ")
    for _ in range(3):
        out = re.sub("»( *)«", r"\1", out)
    return out.replace("}{", "")


def split(lines: list[dict]) -> tuple[str, str]:
    """The heading and the cognates of a set; the remarks below them stand between slashes and are left out."""
    k = 1
    while k < len(lines) and lines[k]["x"] >= 150:
        k += 1
    end = k
    while end < len(lines) and not re.match(r"\s*/", "".join(t for t, _ in lines[end]["runs"])):
        end += 1
    plain = lambda part: marked(part).replace(" ¦ ", " ").replace("‖", "").strip()
    return (plain(lines[:1]) + " " + plain(lines[1:k])).strip(), marked(lines[k:end]).strip(" ¦‖")


# --- the heading ------------------------------------------------------------------------------------------------------
def heading(text: str) -> tuple[str, str, str]:
    m = re.match(rf"\[[\d.]+\]\s*(.*?)\s+({LEVELS})\s+(\*.*)$", text)
    return NFC(m[1].strip()), m[2], NFC(re.sub(r"\s+", " ", m[3]).strip())


# Headings that leave out what two forms share, or whose signs are broken: (form, stem, relation to the form before it)
HEADINGS = {
    "18": [("*ka-ɓee", "", ""), ("*kha-ɓee", "", "⪤")],
    "78": [("*ka-ɗii", "", ""), ("*kha-ɗii", "", "⪤")],
    "169": [("*θaa-paŋ", "", ""), ("*naaw-paŋ", "", "/")],
    "281": [("*kut-tum", "", ""), ("*khut-tum", "", "⪤")],
    "292": [("*wa-kok", "", ""), ("*wa-ʔok", "", "⪤")],
    "299": [("*kaay-kuaŋ", "", ""), ("*ŋaay-kuaŋ", "", "⪤")],
    "310": [("*mik-kuu", "I", ""), ("*mik-kuk", "II", ",")],
    "418": [("*tha-ruy", "", ""), ("*tha-hruy", "", "⪤")],
    "507": [("*ʔaar-θii", "", ""), ("*ʔaar-sii", "", "⪤")],
    "740": [("*tuy-khuu", "", ""), ("*tuy-huu", "", "⪤")],
    "800": [("*niŋ-yak", "I", ""), ("*niŋ-yaʔ", "II", ",")],
    "816": [("*ha-nii", "", ""), ("*ha-hnii", "", "⪤")],
    "990": [("*khuay-lul", "", ""), ("*khuay-hlul", "", "⪤")],
}


def proto_forms(number: str, level: str, text: str) -> list[dict[str, str]]:
    """Every form of a heading with its level, its stem (I, II) and its relation to the form before it."""
    out: list[dict[str, str]] = []
    if number in HEADINGS:
        return [{"Level": level, "Form": f, "Stem": s, "Relation": r} for f, s, r in HEADINGS[number]]
    text = re.sub(r"\*\s+", "*", text)
    text = re.sub(r"(?<=-I) (?=\*)", ", ", text)                       # *tay-I *tayʔ-II
    relation = ""
    for token in re.split(r"\s*([,;⪤])\s*", text):
        if token in (",", ";", "⪤"):
            relation = token
            continue
        m = re.fullmatch(rf"(?:({LEVELS}) )?(\S+?)(?:-(II|I))?", token)
        level = m[1] or level
        form = "*" + m[2].lstrip("*").lstrip("-")                      # *that-I, *-thaʔ-II: the hyphen is a slip
        out.append({"Level": level, "Form": form, "Stem": m[3] or "", "Relation": relation})
    for k in range(len(out) - 2, -1, -1):                              # *khaa-I, *khaat ⪤ *khaak-II
        if not out[k]["Stem"] and out[k + 1]["Relation"] == "⪤" and out[k + 1]["Stem"]:
            out[k]["Stem"] = out[k + 1]["Stem"]
    return out


# --- the cognates -----------------------------------------------------------------------------------------------------
LANGUAGE = re.compile("(?:" + "|".join(sorted(map(re.escape, LANGUAGES), key=len, reverse=True)) + ")(?![a-zA-Z])")


def corrections() -> dict[str, list[tuple[str, str]]]:
    out = collections.defaultdict(list)
    with (HERE / "corrections.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["Set"]].append((NFD(row["Printed"]), NFD(row["Read_As"])))
    return out


def flat(text: str) -> str:
    """One line: a hyphen at the end of a line stays, and a form that runs over two lines is one form."""
    text = re.sub(r"(-[}»]*)? ¦ ", lambda m: m[1] or " ", text)
    text = re.sub(r"  +", " ", text).strip()
    text = re.sub(r" ?> ?» ?«", " > ", re.sub(r"» ?> ?«", " > ", text))
    return re.sub(r"» (‖?)«", r" \1", text).replace("»«", "").replace("}{", "")


def closing(text: str, start: int, opens: str, closes: str) -> int | None:
    """The place behind the sign that closes the one at start; an apostrophe between letters closes nothing."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == opens:
            depth += 1
        elif text[k] == closes:
            if closes == "’" and k + 1 < len(text) and text[k + 1].isalpha() and text[k - 1].isalpha():
                continue
            depth -= 1
            if depth == 0:
                return k + 1
    return None


def tokens(text: str) -> list[tuple[str, str, int]]:
    """(kind, text, page turns before it): L language, S slanted form, G meaning, P brackets, or a sign."""
    out, k, turns = [], 0, 0
    while k < len(text):
        c, end, kind = text[k], None, "?"
        if c in " ‖":
            turns += c == "‖"
            k += 1
            continue
        language = LANGUAGE.match(text, k)
        if language:
            kind, end = "L", language.end()
        elif c == "«":
            kind, end = "S", text.index("»", k) + 1
        elif c == "‘":
            kind, end = "G", closing(text, k, "‘", "’")
        elif c == "(":
            kind, end = "P", closing(text, k, "(", ")")
        elif c in ";,.⪤":
            kind, end = c, k + 1
        assert end and kind != "?", text[max(0, k - 40):k + 40]
        piece = text[k:end]
        out.append((kind, (piece[1:-1] if kind in "SGP" else piece).replace("‖", ""), turns))
        turns += piece.count("‖")
        k = end
    return out


def read(toks: list[tuple[str, str, int]]) -> list[dict]:
    """The words of a set: language, printed form, grammar, meaning and remarks."""
    out, k, language = [], 0, None
    kind = lambda: toks[k][0] if k < len(toks) else None
    while k < len(toks):
        while kind() in (";", "."):
            k += 1
        if k >= len(toks):
            break
        if kind() == "L":
            language = toks[k][1]
            k += 1
        elif kind() in (",", "⪤"):
            k += 1
        assert kind() == "S", toks[max(0, k - 3):k + 4]
        word = {"Language": language, "Printed": toks[k][1], "turns": toks[k][2], "Grammar": [], "Remark": []}
        k += 1
        while kind() == "P":
            word["Grammar"].append(toks[k][1])
            k += 1
        assert kind() == "G", toks[max(0, k - 3):k + 4]
        word["Meaning"] = toks[k][1]
        k += 1
        while kind() == "P":
            word["Remark"].append(toks[k][1])
            k += 1
        assert kind() in (None, ";", ",", ".", "⪤"), toks[max(0, k - 3):k + 4]
        out.append(word)
    return out


# --- the forms of a word ----------------------------------------------------------------------------------------------
# One mark on the page where the text layer has two at the same place, or a mark that fell on a hyphen or an n.
ASHO = {("147", "pʻa´´"): "pʻa´", ("387", "tʻe´´"): "tʻe´", ("922", "a yo´´"): "a yo´", ("1159", "a wa´´"): "a wa´",
        ("1174", "wo´´"): "wo´", ("1234", "yi´´"): "yi´", ("293", "kʻu´´´-i"): "kʻu´´-i",
        ("453", "ʻsün -kʻo´´´"): "ʻsün-kʻo´´", ("1110", "ú´´- i-l̂i´´"): "ú´´-i-l̂i´´"}
# The forms of words whose own punctuation misleads: (form, stem, relation)
WORDS = {("1118", "H. Lai"): [("hlûum", "I", ""), ("hlǔum", "II", ",")],              # the book marks both as form I
         ("1349", "H. Lai"): [("thrǔul", "I", ""), ("thrulʔ", "II", ",")],             # and here both as form II
         ("1164", "M. Cho"): [("m-vi", "", ""), ("vi", "", "⪤")],
         ("1140", "Mizo"): [("vâwt", "I", ""), ("vàwt", "I", "⪤"), ("vàwh", "II", ",")],
         ("1352", "Mizo"): [("ṭhú hlǎwl", "I", ""), ("ṭhùt", "II", ",")],
         ("211", "Paite"): [("chin", "", "")], ("238", "Paite"): [("chil", "", "")]}
REMARKS = {("1140", "Mizo"): "vâwt has a long vowel, vàwt a short one", ("211", "Paite"): "spoken tsin",
           ("238", "Paite"): "spoken tsil"}


def as_on_the_page(number: str, language: str, form: str) -> str:
    """Repair what the text layer does to accents: two on one vowel, and the tone marks that Asho has after a syllable."""
    form = NFD(form)
    if language != "Asho":
        return NFC(re.sub("([\u0300\u0301\u0302\u030c])\\1+", r"\1", form))
    out = ""
    for c in form:
        loose = not out or out[-1] not in "aeiou\u0308"
        out += "´" if c == "\u0301" and loose else "`" if c == "\u0300" and out.endswith(" ") else c
    out = re.sub(r" +(?=[´`])", "", out)
    out = NFC(re.sub(r"(´+)-(´+)", r"\1\2-", out).replace("n´g", "ng´"))
    return ASHO.get((number, out), out)


def stems(number: str, language: str, printed: str) -> tuple[list[dict], str]:
    """The forms of a word.  Form II often leaves out what it shares with form I: nìŋ-zak-I, -zaʔ-II."""
    text = as_on_the_page(number, language, printed.replace("{", "").replace("}", ""))
    if (number, language) in WORDS:
        given = [{"Form": f, "Stem": s, "Relation": r, "Completed": ""} for f, s, r in WORDS[number, language]]
        return given, REMARKS.get((number, language), "")
    text = re.sub(r"(-I)\.(?= )", r"\1,", re.sub(r"\s+", " ", text.strip()))
    if re.search(r"-I (?![,⪤~>])\S+.*-II", text):
        text = re.sub(r"(-I)(?= [^,⪤~>])", r"\1,", text)
    text = text.replace(", ⪤", " ⪤").replace(" ,", ",").rstrip(",")
    source = re.search(r" \(< ([^)]*)\)$", text)
    if source:
        text = text[:source.start()]
    out, relation = [], ""
    for token in re.split(r"\s*(,|⪤|~|>)\s*", text):
        if token in (",", "⪤", "~", ">"):
            relation = token
            continue
        m = re.search(r"\s*-\s*(INV|III|II|I)$", token)
        form = re.sub(r"(?<=\S)(?:- | -)(?=\S)", "-", token[:m.start()] if m else token)        # ng- gi, a space too many
        out.append({"Form": form, "Stem": m[1] if m else "", "Relation": relation, "Completed": ""})
    for k in range(len(out) - 2, -1, -1):                              # the stem stands behind the last of two allofams
        if not out[k]["Stem"] and out[k + 1]["Relation"] in ("⪤", "~"):
            out[k]["Stem"] = out[k + 1]["Stem"]
    for before, form in zip(out, out[1:]):
        if form["Relation"] == ">":
            before["Stem"], form["Stem"] = before["Stem"] or "I", "II"
        elif form["Relation"] == ",":
            if not form["Stem"] and before["Stem"] == "I":
                form["Stem"] = "II"
            elif form["Stem"] == "II" and not before["Stem"]:
                before["Stem"] = "I"
        elif not form["Stem"]:
            form["Stem"] = before["Stem"]
    whole = re.split("([ -])", out[0]["Form"])
    for form in out[1:]:
        own = re.split("([ -])", form["Form"].lstrip("-"))
        missing = len(whole) - len(own)
        if missing > 0:
            form["Form"], form["Completed"] = "".join(whole[:missing] + own), "yes"
        else:
            form["Form"] = form["Form"].lstrip("-")
    return out, f"< {source[1]}" if source else ""


# --- chapter 6: the tones ---------------------------------------------------------------------------------------------
TONE_COLUMNS = ("Tone", "Mara", "H. Lai", "F. Lai", "Mizo", "Tedim", "Thado Kuki", "Khumi")
TONE_CELL = re.compile(r"(?:n/a|Ø|[1-4]s?|[HMLRF][sc]?|[-/])*")


def tone_cells(text: str) -> dict[str, str]:
    """The cells of a row: the proto-tone and seven languages.  The book leaves some cells without a hyphen."""
    cells = text.replace(" ~ ", "~").replace("*", "").strip().split(" ")
    if len(cells) == 9:                                                # a space too many
        cells.remove("")
    if len(cells) == 7:                                                # the first cell or the last one is missing
        cells = ["", *cells] if not re.match(r"[1-4n]", cells[0]) else [*cells, ""]
    assert len(cells) == 8 and all(TONE_CELL.fullmatch(part) for cell in cells for part in cell.split("~")), text
    return dict(zip(TONE_COLUMNS, ("" if cell == "-" else cell for cell in cells)))


def tones(pages: dict[int, list[dict]], sets: list[dict]) -> list[dict]:
    """The proto-forms with their tone figures, and the tones of seven languages.

    Some numbers of chapter 6 are those of another set (123 for 125, 416 for 417); the label tells which set it is.
    """
    bare = lambda label: re.sub(r"[\d₀-₉\s]", "", label).lower()
    by_label = collections.defaultdict(list)
    for row in sets:
        by_label[bare(row["Label"])].append(row["Set"])
    lines = [(page, "".join(t.translate(RAISED if "u" in style else {}) for t, style in line["runs"]).strip())
             for page, page_rows in pages.items() for line in page_rows]
    out = []
    for k, (page, line) in enumerate(lines):
        number = re.match(r"\[(\d{1,4}(?:\.\d)?)\]\s+(?=[A-Z])", line)
        if not number:
            continue
        text, j = line[number.end():], k + 1
        while j < len(lines) and j < k + 6 and not re.match(rf"({LEVELS})\s+Mara", lines[j][1]):
            text, j = text + " " + lines[j][1], j + 1
        if j == len(lines) or not re.match(rf"({LEVELS})\s+Mara", lines[j][1]):
            continue
        label, _, forms = re.match(rf"(.*?)\s*\b({LEVELS})\s*(\*.*)$", re.sub(r"\s+", " ", text)).groups()
        same = by_label.get(bare(label), [])
        out.append({"Set": number[1] if number[1] in same or len(same) != 1 else same[0], "Page": page,
                    "Number_There": number[1], "Label_There": label, "Forms": NFC(re.sub(r"\*\s+", "*", forms)).strip(),
                    **tone_cells(lines[j + 1][1])})
    return out


def read_tables(pages: dict[int, list[dict]], tone_pages: dict[int, list[dict]]) -> dict[str, list[dict]]:
    repairs, tables = corrections(), {"sets": [], "proto-forms": [], "words": []}
    for entry in cut(pages):
        number, first = entry["Set"], entry["lines"][0]["page"]
        head, body = split(entry["lines"])
        label, level, printed = heading(head)
        tables["sets"].append({"Set": number, "Page": first, "Level": level, "Label": label, "Printed": printed})
        for k, form in enumerate(proto_forms(number, level, printed), 1):
            tables["proto-forms"].append({"Set": number, "Place": k, **form})
        body = flat(body)
        for wrong, right in repairs.pop(number, []):
            assert body.replace("‖", "").count(wrong) == 1, (number, wrong, body)
            body = body.replace(wrong, right) if wrong in body else body.replace("‖", "").replace(wrong, right)
        start = next(line["page"] for line in entry["lines"][1:] if line["x"] < 150)
        for k, word in enumerate(read(tokens(body)), 1):
            forms, origin = stems(number, word["Language"], word["Printed"])
            remarks = [NFC(re.sub("[«»{}]", "", r).strip()) for r in word["Remark"]]
            literal = [r[1:-1] for r in remarks if re.fullmatch("“[^”]*”", r)]
            other = [r for r in remarks if not re.fullmatch("“[^”]*”", r)] + ([origin] if origin else [])
            bold = re.sub("\\}([ ´`\u0300-\u036f-]*)\\{", r"\1", NFD(word["Printed"]))
            bold = [as_on_the_page(number, word["Language"], p) for p in re.findall(r"\{([^}]*)\}", bold)]
            bold = [re.sub("-(INV|III|II|I)$", "", p).strip("- ") for run in bold for p in re.split("[,⪤~>] ?", run)]
            part = ", ".join(dict.fromkeys(filter(None, bold)))
            for place, form in enumerate(forms, 1):
                tables["words"].append({
                    "Set": number, "Word": k, "Place": place, "Page": start + word["turns"], "Language": word["Language"],
                    "Printed": NFC(word["Printed"]), **form, "Cognate_Part": part if place == 1 else "",
                    "Meaning": NFC(re.sub("[«»{}]", "", word["Meaning"])), "Literally": "; ".join(literal),
                    "Grammar": "; ".join(word["Grammar"]), "Remark": "; ".join(other)})
    assert not repairs, f"corrections of sets that do not exist: {sorted(repairs)}"
    tables["tones"] = tones(tone_pages, tables["sets"])
    return tables


def main() -> None:
    import pdfplumber

    path = sys.argv[1] if len(sys.argv) == 2 else sys.exit(__doc__)
    with pdfplumber.open(path) as pdf:
        assert len(pdf.pages) == PAGES, f"{path} has {len(pdf.pages)} pages, not {PAGES}: another edition?"
    wanted = [*range(FIRST, LAST + 1), *TONES]
    with ProcessPoolExecutor(4) as pool:
        pages = dict(zip(wanted, pool.map(page_lines, [(path, page + 27) for page in wanted], chunksize=8)))
    tables = read_tables({p: pages[p] for p in range(FIRST, LAST + 1)}, {p: pages[p] for p in TONES})
    for name, rows in tables.items():
        with (HERE / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
