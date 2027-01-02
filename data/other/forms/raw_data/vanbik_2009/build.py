#!/usr/bin/env python3
"""Write VanBik's Proto-Kuki-Chin (2009) as a source of Jambu, from the tables beside this file.

    uv run python data/other/forms/raw_data/vanbik_2009/build.py --install
    uv run python data/other/forms/raw_data/vanbik_2009/build.py            # are the installed files up to date?

Each numbered set of the book is an entry, headed by its first proto-form.  The other proto-forms and the words of the
modern languages follow under it, and further forms of a word (the second verb stem, a variant) under that word.  The
tables come from ``read_book.py``, apart from ``edits.csv``, which has the meanings and notes that are not taken over as
the book prints them.
"""
from __future__ import annotations

import collections
import csv
import io
import re
import sys
import unicodedata
from functools import cache
from pathlib import Path

from segments.tokenizer import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
STEM = "20270101-vanbik-kuki-chin"
KEY = "vanbik2009kukichin"
LANGUAGES = {                                                          # name in the book: (ID in Jambu, sound profile)
    "Mara": ("MaraChin", "vanbik-mara"), "H. Lai": ("HakhaChin", "vanbik-lai"), "F. Lai": ("FalamChin", "vanbik-lai"),
    "Mizo": ("Mizo", "vanbik-mizo"), "Tedim": ("TedimChin", "vanbik-tedim"), "Thado Kuki": ("ThadoChin", "vanbik-lai"),
    "Paite": ("PaiteChin", "vanbik-mizo"), "Sizang": ("SizangChin", "vanbik-sizang"),
    "M. Cho": ("MindatCho", "vanbik-mindat-cho"), "Asho": ("AshoChin", "vanbik-asho"),
    "Khumi": ("KhumiChin", "vanbik-khumi"), "Daai": ("DaaiChin", "vanbik-ipa"), "Kaang": ("KaangChin", "vanbik-ipa"),
    "Matu": ("MatuChin", "vanbik-ipa"), "Pang": ("Pangkhua", "vanbik-ipa")}
FULL_NAMES = {"H. Lai": "Hakha Lai", "F. Lai": "Falam Lai"}
STEMS = {"I": "verb Kuki-Chin-form-I", "II": "verb Kuki-Chin-form-II", "III": "verb Kuki-Chin-form-III",
         "INV": "verb Kuki-Chin-invariant", "": ""}
# Labels that the rules of label() would spoil: a word moved behind its bracket, a slip, an abbreviation
LABELS = {"129": "be born", "279": "have fellowship, associate", "295": "I, me, my", "508": "step- (father, mother, child)",
          "576": "wet, rain (continuously)", "738": "to skirt, go round", "865": "rude, overbearing, presumptuous",
          "1045": "return, go home", "1072": "avoid, go round", "1138": "circle, go round",
          "1176": "visit, check up (on something)", "1177": "have wales", "1183": "all (plural particle)",
          "1326": "return, go home"}
# Headings that leave out what two forms share (read_book.py writes them out)
HEADINGS = "18 78 169 281 292 299 310 418 507 740 800 816 990".split()
# Sets that the book takes for loans, in the remark below them
LOANS = {"225": "Perhaps a loan from Burmese: Written Burmese sûi ‘sheep’.",
         "284": "Probably an old loan from Burmese: Written Burmese kyaw ‘fry’.",
         "489": "Perhaps a recent loan from Burmese: Written Burmese ʔup ‘rule, govern’.",
         "1012": "Perhaps a loan from Burmese (Written Burmese lâ ‘mule’), but then already in Proto-Kuki-Chin, because "
                 "three of its branches have the word."}
ABBREVIATIONS = [(r"\bs\.?thg?\.?(?![a-z])", "something"), (r"\bs\.o\.", "someone"), (r"\bclf\.", "classifier"),
                 (r"\be\.g\.?(?=[a-z])", "e.g. "), (r"\be\.g(?=[ ,])", "e.g."), (r"\bi\.e(?=[ ,])", "i.e."),
                 (r"\betc(?=[,)])", "etc."), (r"  +", " "), (r" ([,;)])", r"\1"), (r",(?=[a-z])", ", "), (r"\( ", "(")]


def table(name: str) -> list[dict[str, str]]:
    with (HERE / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def by_set(name: str) -> dict[str, list[dict[str, str]]]:
    out = collections.defaultdict(list)
    for row in table(name):
        out[row["Set"]].append(row)
    return out


def label(number: str, text: str) -> str:
    """BOIL (v.)₁ / SIMMER: to boil, simmer."""
    if number in LABELS:
        return LABELS[number]
    parts = []
    for part in re.sub("[₀-₉]", "", text).split("/"):
        part = re.sub(r"\s+(?=\))|(?<=\()\s+", "", re.sub(r"\s+", " ", part).strip()).lower()
        part = re.sub(r"^(.+) \(v\.\)$", r"to \1", part)
        for short, long in (("(n.)", "(noun)"), ("(v.i.)", "(intransitive)"), ("(v.t.)", "(transitive)"),
                            ("(clf.)", "(classifier)")):
            part = part.replace(short, long)
        parts.append(part)
    return ", ".join(parts)


@cache
def profile(name: str) -> Tokenizer:
    return Tokenizer(str(ROOT / f"conversion/{name}.txt"))


def house(language: str, text: str) -> str:
    """The printed spelling of a language in the spelling of Jambu, as the build converts the forms."""
    out = profile(LANGUAGES[language][1])(unicodedata.normalize("NFC", text), column="IPA")
    assert "�" not in out, (language, text, out)
    return unicodedata.normalize("NFC", out.replace(" ", "").replace("#", " "))


def meaning(text: str) -> str:
    for pattern, full in ABBREVIATIONS:
        text = re.sub(pattern, full, text)
    return text.strip()


def note(language: str, forms: list[dict[str, str]], remark: str) -> list[str]:
    """The notes of a word and its further forms: literal meaning, cognate part, remark."""
    first, out = forms[0], []
    if first["Literally"]:
        out.append(f"literally ‘{first['Literally']}’")
    if first["Cognate_Part"]:                                          # printed in bold
        out.append("cognate part: " + ", ".join(house(language, part) for part in first["Cognate_Part"].split(", ")))
    if remark:
        out.append(re.sub("«([^»]*)»", lambda m: house(language, m[1]), remark))
    return ["; ".join(out)] + ["shortened in the book" if form["Completed"] else "" for form in forms[1:]]


def tone_text(rows: list[dict[str, str]]) -> str:
    """Chapter 6, which writes the proto-tones and lists the tones of seven languages."""
    found: dict[str, dict[str, list[str]]] = {}
    for row in rows:                                                   # some sets stand in two of its tables
        for name in ("Mara", "H. Lai", "F. Lai", "Mizo", "Tedim", "Thado Kuki", "Khumi"):
            values = found.setdefault(row["Forms"], {}).setdefault(name, [])
            if row[name] and row[name] not in values:
                values.append(row[name])
    out = []
    for forms, languages in found.items():
        tones = [f"{FULL_NAMES.get(name, name)} {' or '.join(values)}" for name, values in languages.items() if values]
        out.append(forms + ("" if re.search("[¹²³⁴]", forms) else ", tone not reconstructed")
                   + (f" ({', '.join(tones)})" if tones else ""))
    return "With tones: " + "; ".join(out) + "."


def installed() -> dict[Path, str]:
    proto, words, tones = by_set("proto-forms"), by_set("words"), by_set("tones")
    readings = by_set("other-readings")
    edits = {(row["Set"], row["Word"]): row for row in table("edits")}
    forms, entries, texts = [], [], []
    for entry in table("sets"):
        number = entry["Set"]
        head, own = proto[number], "pkc-" + number.replace(".1", "a")
        gloss, source = label(number, entry["Label"]), f"{KEY}[p. {entry['Page']}, no. {number}]"
        entries.append([own, head[0]["Level"], head[0]["Form"], gloss, source])
        for row in head:
            forms.append([row["Level"], own, row["Form"], gloss, "", "", "", source, "", "",
                          f"vanbik-{number}:p{row['Place']}", "", "", "", STEMS[row["Stem"]]])
        cited = collections.defaultdict(list)
        for row in words[number]:
            cited[row["Word"]].append(row)
        for place, rows in cited.items():
            edit = edits.pop((number, place), {"Gloss": "", "Tags": "", "Note": ""})
            language, key = rows[0]["Language"], f"vanbik-{number}:w{place}"
            assert not edit["Gloss"] and not edit["Tags"] and not edit["Note"] or edit["Form"] == rows[0]["Form"], edit
            notes = note(language, rows, edit["Note"])
            for k, row in enumerate(rows):
                tags = " ".join(dict.fromkeys(f"{STEMS[row['Stem']]} {edit['Tags']}".split()))
                forms.append([LANGUAGES[language][0], own if k == 0 else "", row["Form"],
                              edit["Gloss"] or meaning(rows[0]["Meaning"]), "", "", notes[k],
                              f"{KEY}[p. {row['Page']}, no. {number}]", "", "", key if k == 0 else f"{key}:variant:{k + 1}",
                              "" if k == 0 else key, "", "", tags])
        own_texts = []
        if number in HEADINGS:
            own_texts.append(("source-note", f"The book shortens the heading: {entry['Printed']}.", source))
        if number in tones:
            pages = list(dict.fromkeys(row["Page"] for row in tones[number]))
            own_texts.append(("source-note", tone_text(tones[number]), f"{KEY}[{'pp.' if pages[1:] else 'p.'} {', '.join(pages)}]"))
        for row in readings[number]:
            pages = row["Pages"]
            own_texts.append(("source-note", f"Elsewhere in the book: {row['Reading']}.",
                              f"{KEY}[{'pp.' if ',' in pages else 'p.'} {pages}]"))
        if number in LOANS:
            own_texts.append(("etymology", LOANS[number], source))
        texts += [[own, k, kind, "text", text, where] for k, (kind, text, where) in enumerate(own_texts, 1)]
    assert not edits, f"edits of words that do not exist: {sorted(edits)}"

    def text(rows: list[list], header: list[str] | None = None) -> str:
        out = io.StringIO(newline="")
        csv.writer(out, lineterminator="\n").writerows([header, *rows] if header else rows)
        return out.getvalue()

    return {ROOT / f"data/other/forms/{STEM}.csv": text(forms), ROOT / f"data/other/params/{STEM}.csv": text(entries),
            ROOT / f"data/other/entry_texts/{STEM}.csv":
                text(texts, ["Form_ID", "Position", "Kind", "Format", "Content", "Source"])}


def main() -> None:
    files = installed()
    if sys.argv[1:] == ["--install"]:
        for path, text in files.items():
            path.write_text(text, encoding="utf-8")
    elif sys.argv[1:]:
        sys.exit(__doc__)
    stale = [path for path, text in files.items() if not path.exists() or path.read_text(encoding="utf-8") != text]
    print(*(f"{path.relative_to(ROOT)}: {'out of date' if path in stale else 'up to date'}" for path in files), sep="\n")
    sys.exit(1 if stale else 0)


if __name__ == "__main__":
    main()
