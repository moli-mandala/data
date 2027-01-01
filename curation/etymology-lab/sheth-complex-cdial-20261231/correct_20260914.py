#!/usr/bin/env python3
"""Correct the links of September that lead to a word of similar spelling (corrections-20260914.tsv).

    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/correct_20260914.py            # compare
    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/correct_20260914.py --install  # write

The pass of 21 September 2026 compared Sheth's Sanskrit equivalents with Turner's headwords after
folding ś and s together, and it did not see the headwords that carry a homonym number.  ``-`` in
the table takes a link away; a number puts the word under that entry instead.
"""

from __future__ import annotations

import csv
import sys

from build_links import HERE, ROOT, installed
from etymology_assignments import FORMS_SIDECAR_DIR, write_file

CORRECTIONS = HERE / "corrections-20260914.tsv"
PRAKRIT, SANSKRIT = "20260914-sheth", "20260914-sheth-sanskrit"


def corrections() -> list[dict[str, str]]:
    with CORRECTIONS.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def form_ids() -> dict[str, tuple[str, str]]:
    """Entry key → (permanent ID, citation) of the rows installed in September."""
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        return {
            row["Source_Key"]: (row["Form_ID"], row["Source"]) for row in csv.DictReader(handle)
            if row["Source_Key"].startswith("sheth1923:") and row["Status"] == "active"
        }


def corrected() -> dict[str, list[dict[str, str]]]:
    """Both link files of September as they stand with the corrections."""
    ids = form_ids()
    files = {stem: installed(stem) for stem in (PRAKRIT, SANSKRIT)}
    for line in corrections():
        for sense in line["Senses"].split(","):
            place = f"sheth1923:{line['Entry']}:s{sense}"
            for stem, key, etymon in (
                (PRAKRIT, f"{place}:v1", line["Etymon"]),
                (SANSKRIT, f"{place}:sanskrit", line["Equivalent_Etymon"]),
            ):
                form, source = ids[key]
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
                    "Status": "accepted", "Source": f"{source};CDIAL[{etymon}]",
                    "Notes": note[0].upper() + note[1:] + ("" if note.endswith(".") else "."), "Pos": "",
                }
                if at is None:
                    # a few lines above the end, where two pull requests do not meet
                    rows.insert(len(rows) - 5, row)
                else:
                    rows[at] = row
    return files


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
