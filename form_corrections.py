"""Corrections to single words of the manual source CSVs (``data/other/form-corrections.csv``).

Several importers store every word printed beside a headword as a variant of it, so the word also
receives the headword's origin. Where a source prints a *synonym* there (Kalasha *deh* 'village'
beside *grom*, from grā́ma), that origin belongs to another word. The table names these rows by
``Entry_Key`` and is applied while ``make_cldf.py`` reads the source CSVs, so the CSVs stay exactly
as their importers write them.

``Action`` is one of

* ``separate``: the word stays, but without the headword's origin, loan labels and variant link.
  An origin of its own goes in the etymology sidecar like any other.
* ``edit``: the form (``New_Form``) or meaning (``New_Gloss``) is replaced. The links stay.
* ``drop``: the row is not a word of the language, or repeats an entry the source has elsewhere.

``Form`` repeats the form in the source CSV. If the entry now holds another form, the build stops.
``python form_corrections.py`` (part of ``make check-sources``) also finds keys that no longer exist.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

PATH = Path(__file__).resolve().parent / "data/other/form-corrections.csv"
FORMS_DIR = PATH.parent / "forms"
FIELDS = ("Entry_Key", "Form", "Action", "New_Form", "New_Gloss", "Reason")
ACTIONS = {"separate", "edit", "drop"}


@dataclass(frozen=True)
class Correction:
    entry_key: str
    form: str
    action: str
    new_form: str
    new_gloss: str
    reason: str


def load(path: Path = PATH) -> dict[str, Correction]:
    corrections: dict[str, Correction] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path}: expected the columns {', '.join(FIELDS)}")
        for row in reader:
            item = Correction(*(row[field].strip() for field in FIELDS))
            if item.action not in ACTIONS:
                raise ValueError(f"{path}: unknown action {item.action!r} for {item.entry_key}")
            if item.new_form and item.action != "edit":
                raise ValueError(f"{path}: New_Form goes with 'edit' only ({item.entry_key})")
            if item.action == "edit" and not (item.new_form or item.new_gloss):
                raise ValueError(f"{path}: 'edit' needs a new form or meaning ({item.entry_key})")
            if not item.reason or item.entry_key in corrections:
                raise ValueError(f"{path}: missing reason or repeated key {item.entry_key}")
            corrections[item.entry_key] = item
    return corrections


def apply(row, corrections: dict[str, Correction]) -> bool:
    """Correct ``row`` (a ``make_cldf.Row``) in place; return False if it is to be left out."""
    item = corrections.get(row.entry_key)
    if item is None:
        return True
    if row.form != item.form:
        raise ValueError(f"{PATH.name}: {item.entry_key} is {row.form!r}, not {item.form!r}")
    if item.action == "drop":
        return False
    if item.action == "edit":
        if row.ipa == item.form:  # the source's own transcription, repeated in its Phonemic column
            row.ipa = item.new_form or row.ipa
        row.form = row.old_form = item.new_form or row.form
        row.gloss = item.new_gloss or row.gloss
        return True
    # Without its etymon number the word could fall together with a homonym of the same source, so
    # make_cldf compares its gloss too. Words that never had a number merge as before.
    row.separated = bool(row.param)
    row.param = row.cognateset = ""
    row.variant_of_key = row.borrowed_from_key = row.derivation_parent_keys = row.link_source = ""
    row.etymology = f"Listed with another word, whose origin it does not share: {item.reason}."
    row.gloss = item.new_gloss or row.gloss
    row.tags = " ".join(
        tag for tag in row.tags.split()
        if tag != "variant" and not re.fullmatch(r"loanword|loan:.*", tag)
    )
    return True


def problems(corrections: dict[str, Correction], forms_dir: Path = FORMS_DIR) -> list[str]:
    """Corrections whose entry no source CSV has, or has with another form."""
    found: dict[str, set[str]] = {key: set() for key in corrections}
    for path in sorted(forms_dir.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) > 10 and row[10] in found:
                    found[row[10]].add(row[2])
    return [
        f"{key}: expected {corrections[key].form!r}, found {sorted(forms) or 'no such entry'}"
        for key, forms in found.items() if forms != {corrections[key].form}
    ]


if __name__ == "__main__":
    if errors := problems(load()):
        raise SystemExit("\n".join(errors))
