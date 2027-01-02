#!/usr/bin/env python3
"""Add the Koch words of 2011-023 that the hand reading left out because of one sign.

The manual recovery of *The Koch of Bangladesh* (``sil_kochbd_2011_manual/``) kept 226 answers out of
the installed list, 138 of them Koch, because it did not want to guess what the small corner behind a
final stop means. Two other copies of the same words say it. The text layer of the report names the
glyph: number 9086, the corner of the unreleased stop, U+031A. And the survey of the Garos (2012-007)
prints the field lists of Nokshi and Kholchanda again, where its text layer has the same sign.

Each word keeps the letters that were read from the page image (``visible_base``). The sign goes behind
the letters that it follows in the text layer, or in the Garo survey where the text layer of this report
could not be decoded (three words). Both copies agree in all 82 words that can be read in both. Two
answers stay out: *dupu* 'snake' of Kholchanda and Uttor Nokshi has another sign there ("dup(u"), and the
Garo survey prints duɸu.

The rows follow the frozen target stage of the package, which stays as it is.
"""

from __future__ import annotations

import argparse
import csv
import io
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "sil_kochbd_2011_manual"
INSTALLED = HERE.parent / "20260826-sil-kochbd.csv"
AUDIT = HERE / "20260826-sil-kochbd-unreleased-audit.csv"
GARO = HERE / "20260826-sil-garobd-readings.csv"
SOURCE = "kim-ahmad-kim-sangma2011kochbd"
UNRELEASED = "\u031a"
# what the copies write in different ways or not at all: marks, brackets and spaces
MARKS = set(" \u032f\u0294\u0303()\ufffd")
SAME = str.maketrans({"ʰ": "h", "ɡ": "g", "ɾ": "r"})
AUDIT_FIELDS = ["Entry_Key", "Item", "Site_Code", "Gloss", "Visible_Base", "Text_Layer", "Garo_Survey",
                "Form", "Status", "Reason"]


def letters(form: str) -> list[str]:
    """The letters of a form and its unreleased signs, in a spelling that all copies share."""
    form = unicodedata.normalize("NFD", form).translate(SAME).replace("ɖʒ", "dʒ")
    return [char for char in form if char not in MARKS]


def same_word(base: str, copy: str) -> bool:
    return UNRELEASED in copy and [c for c in letters(copy) if c != UNRELEASED] == letters(base)


def with_sign(base: str, copy: str) -> str:
    """The word as read from the page, with the sign behind the letters that it follows in the copy."""
    places, count = set(), 0
    for char in letters(copy):
        if char == UNRELEASED:
            places.add(count)
        else:
            count += 1
    form, count = "", 0
    for char in unicodedata.normalize("NFD", base):
        form += char
        if char not in MARKS:
            count += 1
            form += UNRELEASED if count in places else ""
    return unicodedata.normalize("NFC", form)


def read(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def recover() -> tuple[list[list[str]], list[dict[str, str]]]:
    text_layer, garo = defaultdict(list), defaultdict(list)
    for row in read(PACKAGE / "legacy_20260826-sil-kochbd-audit.csv"):
        text_layer[row["Item"], row["Site_Code"]].append(row["Raw_Form"])
    for row in read(GARO):
        for code in row["Codes"]:
            if code in "bc":               # Nokshi and Kholchanda have these codes in both reports
                garo[row["Gloss"], code].append(row["Reading"])
    sites = {row["site_code"]: row for row in read(PACKAGE / "site_metadata.tsv", "\t")}
    rows, audit = [], []
    for row in read(PACKAGE / "staging_audit.tsv", "\t"):
        if row["disposition"] != "excluded_ambiguous" or row["role"] != "target":
            continue
        base, place = row["visible_base"], (row["item"], row["site_code"])
        printed = next((text for text in text_layer[place] if same_word(base, text)), "")
        parallel = next((text for text in garo[row["gloss"], row["site_code"]] if same_word(base, text)), "")
        form = with_sign(base, printed or parallel) if printed or parallel else ""
        if printed and parallel and letters(form) != letters(parallel):
            raise SystemExit(f"{row['entry_key']}: {form} here, {parallel} in the Garo survey")
        audit.append({
            "Entry_Key": row["entry_key"], "Item": row["item"], "Site_Code": row["site_code"],
            "Gloss": row["gloss"], "Visible_Base": base, "Text_Layer": printed, "Garo_Survey": parallel,
            "Form": form, "Status": "installed" if form else "excluded",
            "Reason": "" if form else "the sign is not the unreleased stop in the text layer",
        })
        if not form:
            continue
        site = sites[row["site_code"]]
        rows.append([
            "Koch", "", form, row["gloss"], "", form, f"lexical-similarity group {row['group']}",
            f"{SOURCE}[p. {row['printed_page']}, wordlist item {row['item']}, "
            f"site {row['site_code']} {site['site_name'].split(' (')[0]}]",
            "", "", row["entry_key"], "", "", "", site["dialect_tag"],
        ])
    return rows, audit


def installed_list() -> bytes:
    """The frozen stage of the package and, after it, the words that this program adds."""
    text = io.StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows(recover()[0])
    return (PACKAGE / "staged_forms.csv").read_bytes() + text.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    rows, audit = recover()
    print(f"{len(rows)} of {len(audit)} Koch answers with the sign of the unreleased stop can be read")
    if args.install:
        INSTALLED.write_bytes(installed_list())
        with AUDIT.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(audit)


if __name__ == "__main__":
    main()
