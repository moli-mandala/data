#!/usr/bin/env python3
"""Correct the links of September that lead to another word of similar spelling (corrections-20260914.tsv).

    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/correct_20260914.py            # compare
    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/correct_20260914.py --install  # write

The pass of 21 September 2026 compared Sheth's Sanskrit equivalents with Turner's headwords after
folding ś and s together, and it did not see the headwords that carry a homonym number.  It also took
the words as DDSA's text has them; some of these the printed book has otherwise (1 January 2027).
``-`` in the table takes a link away, a number puts the word under that entry instead, and an empty
field leaves the link as it is.  The link of a row that is no longer in the source goes too.
"""

from __future__ import annotations

import csv
import sys

from build_links import HERE, installed, source_rows
from etymology_assignments import FORMS_SIDECAR_DIR, with_versions, write_file

CORRECTIONS = HERE / "corrections-20260914.tsv"
PRAKRIT, SANSKRIT = "20260914-sheth", "20260914-sheth-sanskrit"


def corrections() -> list[dict[str, str]]:
    with CORRECTIONS.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def corrected() -> dict[str, list[dict[str, str]]]:
    """Both link files of September as they stand with the corrections."""
    source = {stem: source_rows(stem) for stem in (PRAKRIT, SANSKRIT)}
    files = {}
    for stem in (PRAKRIT, SANSKRIT):
        there = {row.id for row in source[stem].values()}
        files[stem] = [row for row in installed(stem) if row["Form_ID"] in there]
    for line in corrections():
        for sense in line["Senses"].split(","):
            place = f"sheth1923:{line['Entry']}:s{sense}"
            for stem, key, etymon in (
                (PRAKRIT, f"{place}:v1", line["Etymon"]),
                (SANSKRIT, f"{place}:sanskrit", line["Equivalent_Etymon"]),
            ):
                if not etymon:
                    continue
                form, citation = source[stem][key].id, source[stem][key].source.split(";")[0]
                rows = files[stem]
                at = next((n for n, row in enumerate(rows) if row["Form_ID"] == form), None)
                if etymon == "-":
                    if at is not None:
                        del rows[at]
                    continue
                note = (line["Reason"] if stem == PRAKRIT
                        else f"Sheth's Sanskrit equivalent {line['Equivalent']} is Turner's headword.")
                row = {
                    "Form_ID": form, "Etymon_ID": etymon, "Kind": "reflex", "Rank": "1",
                    "Status": "accepted", "Source": f"{citation};CDIAL[{etymon}]",
                    "Notes": note[0].upper() + note[1:] + ("" if note.endswith(".") else "."), "Pos": "",
                }
                if at is None:
                    # a few lines above the end, where two pull requests do not meet
                    rows.insert(len(rows) - 5, row)
                else:
                    rows[at] = row
    return {stem: with_versions(rows, installed(stem)) for stem, rows in files.items()}


def main() -> None:
    for stem, rows in corrected().items():
        same = installed(stem) == rows
        print(f"{stem}: {len(rows)} links, {'as installed' if same else 'changed'}")
        if "--install" in sys.argv[1:]:
            write_file(FORMS_SIDECAR_DIR / f"{stem}.csv", rows)
        elif not same:
            sys.exit(1)


if __name__ == "__main__":
    main()
