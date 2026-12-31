#!/usr/bin/env python3
"""Jambu's own reconstructions: the proposals, the decisions on them, and their way into the tables.

``data/reconstructions/<family>.csv`` has one row for each proto-form that Jambu proposes, with the languages that
support it, and ``<family>-words.csv`` has the words that would hang on it.  The README there explains the columns.
A proposal has no effect until Aryaman Arora has accepted it (``accepted`` in the column ``Decision``).

    uv run python reconstructions.py check      # the lists are sound, and the files below are up to date
    uv run python reconstructions.py install    # write what is accepted into the sources

``install`` writes

* the accepted forms, as the source ``data/other/forms/<stem>.csv`` with its settings, and the entries of accepted
  new sets in ``data/other/params/<stem>.csv``.  While nothing is accepted, these files do not exist;
* the links of the words, in the etymology sidecars of their own sources.  A link to an entry that Jambu has anyway
  does not depend on a proposal.  A link to a new set waits until the set is accepted;
* a line in ``data/form-respellings.csv`` for each entry that gets a new headword, so that it keeps its address.

A published form stays the headword of its entry, with Jambu's own form below it as a variant.  Where an entry had only a
cited word at its head, ``select_own_headwords`` puts the accepted form in its place during the build.
"""

from __future__ import annotations

import csv
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "data/reconstructions"
FORMS = ROOT / "data/other/forms"
PARAMS = ROOT / "data/other/params"
REGISTRY = ROOT / "data/form-identities.csv"
RESPELLINGS = ROOT / "data/form-respellings.csv"
LANGUAGES = ROOT / "cldf/languages.csv"
OWN_TAG = "jambu-reconstruction"
KINDS = {"published", "none", "new"}
DECISIONS = {"", "accepted", "rejected"}

csv.field_size_limit(2**31 - 1)


@dataclass(frozen=True)
class Family:
    name: str     # data/reconstructions/<name>.csv
    source: str   # its key in cldf/sources.bib
    stem: str     # the source files that install writes
    order: int    # append_order of the source

    @property
    def mark(self) -> str:
        """Starts the note of every sidecar row that install writes."""
        return f"{self.source}: "


FAMILIES = (Family("munda", "jambu2026munda", "20261231-jambu-munda", 900),)


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def proposals(family: Family) -> list[dict]:
    return read(FOLDER / f"{family.name}.csv")


def words(family: Family) -> list[dict]:
    return read(FOLDER / f"{family.name}-words.csv")


@cache
def registry() -> dict[str, dict]:
    """The entries and words that the lists name, by their permanent IDs, from the registry of all words."""
    keys = {row["ID"] for family in FAMILIES for row in proposals(family) + words(family)}
    ids = {word["Form_ID"] for family in FAMILIES for word in words(family)}
    with REGISTRY.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        fields = next(rows)
        form_id, key, status = (fields.index(name) for name in ("Form_ID", "Legacy_ID", "Status"))
        return {row[form_id]: dict(zip(fields, row)) for row in rows
                if row[status] == "active" and (row[form_id] in ids or row[key] in keys)}


def entries() -> dict[str, dict]:
    return {row["Legacy_ID"]: row for row in registry().values()}


# ------------------------------------------------------------------------------- the build


def select_own_headwords(params: list[dict], forms_by_param: dict[str, list[dict]]) -> set[str]:
    """Head an entry that had no reconstruction with Jambu's own accepted one.

    A published reconstruction stays the headword.  Only a blank head, or a cited word with the tag
    ``not-reconstructed``, gives way; its sources stay with the entry.  Changes ``params`` in place and returns the
    IDs of the rows for the cited words, which the entry no longer needs.
    """
    def tags(row: dict) -> list[str]:
        return (row.get("Tags") or "").split()

    def same(a: str, b: str) -> bool:
        return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)

    replaced = set()
    for entry in params:
        rows = [r for r in forms_by_param.get(entry["ID"], ()) if r["Language_ID"] == entry["Language_ID"]]
        own = next((r for r in rows if OWN_TAG in tags(r)), None)
        if own is None:
            continue
        heads = [r for r in rows if r is not own and same(r["Form"], entry["Name"])]
        if entry["Name"].strip() and not any("not-reconstructed" in tags(r) for r in heads):
            continue
        entry["Name"] = own["Form"]
        entry["Source"] = ";".join(dict.fromkeys(filter(None, (entry.get("Source", ""), own["Source"]))))
        replaced.update(r["ID"] for r in heads)
    return replaced


# ------------------------------------------------------------------------------- what install writes


def language_names() -> dict[str, str]:
    return {row["ID"]: row["Name"] for row in read(LANGUAGES)}


def listed(codes: str, names: dict[str, str]) -> str:
    found = [names.get(code, code) for code in codes.split()]
    return " and ".join(filter(None, (", ".join(found[:-1]), found[-1] if found else "")))


def note(row: dict, names: dict[str, str]) -> str:
    """What the form rests on, in a sentence or two."""
    parts = [f"Regular in {listed(row['Regular'], names)}" + (
        f", but not in {listed(row['Irregular'], names)}." if row["Irregular"] else ".")] if row["Regular"] else []
    parts.append(row["Reason"])
    if row["Alternatives"]:
        parts.append(f"Also possible: {row['Alternatives']}.")
    if row["Comment"]:
        parts.append(row["Comment"])
    return " ".join(filter(None, parts))


def accepted(family: Family) -> list[dict]:
    return [row for row in proposals(family) if row["Decision"] == "accepted"]


def form_rows(family: Family, names: dict[str, str]) -> list[list[str]]:
    rows = []
    for row in accepted(family):
        key = row["ID"] if row["Kind"] == "new" else f"jambu-{row['ID']}"
        rows.append([row["Language_ID"], row["ID"], row["Form"], row["Gloss"], "", "", note(row, names),
                     family.source, "", "", key, "", "", "", OWN_TAG])
    return rows


def entry_rows(family: Family) -> list[list[str]]:
    return [[row["ID"], row["Language_ID"], row["Form"], row["Gloss"], family.source]
            for row in accepted(family) if row["Kind"] == "new"]


SETTINGS = """file: {stem}.csv
defaults:
  identity:
    legacy_ids: stem
    append_order: {order}
    dedupe_by_entry_key: true
  importer:
    commands:
      - [reconstructions.py, install]
    note: Writes the accepted rows of data/reconstructions/{name}.csv.
sources:
  {source}:
    forms: {{split_alternates: false}}
    reference: {{editor: Aryaman Arora and Anthropic Claude, ocr: false, etymology_provenance: jambu}}
"""


def link_rows(family: Family, names: dict[str, str]) -> list[dict]:
    """The sidecar rows, without the sidecar that they belong to."""
    listed_forms = {row["ID"]: row for row in proposals(family)}
    rows = []
    for word in words(family):
        proposal = listed_forms.get(word["ID"])
        if proposal and proposal["Kind"] == "new" and proposal["Decision"] != "accepted":
            continue
        how = "" if word["Fit"] == "regular" else f", {word['Fit']}"
        form = (proposal or {}).get("Form") or "the headword"
        rows.append({
            "Form_ID": word["Form_ID"],
            "Etymon_ID": word["ID"] if proposal and proposal["Kind"] == "new" else entries()[word["ID"]]["Form_ID"],
            "Kind": "reflex", "Rank": "1", "Status": "accepted", "Source": family.source,
            "Notes": f"{family.mark}{names.get(word['Language_ID'], word['Language_ID'])} {word['Form']} is what the "
                     f"sound laws make of {form}{how}", "Pos": "",
        })
    return rows


def respelling_rows(family: Family) -> list[dict]:
    return [{"Form_ID": entries()[row["ID"]]["Form_ID"], "Original": row["Form"],
             "Reason": f"{family.mark}own reconstruction in place of the cited word {row['Head']}"}
            for row in accepted(family) if row["Kind"] == "none"]


def csv_text(rows: list[list[str]]) -> str:
    import io
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def source_files(family: Family, names: dict[str, str]) -> dict[Path, str | None]:
    """The text of each file of the source; None for a file that must not exist."""
    forms, entries = form_rows(family, names), entry_rows(family)
    settings = SETTINGS.format(stem=family.stem, order=family.order, name=family.name, source=family.source)
    return {FORMS / f"{family.stem}.csv": csv_text(forms) if forms else None,
            FORMS / f"{family.stem}.yaml": settings if forms else None,
            PARAMS / f"{family.stem}.csv": csv_text(entries) if entries else None}


def sidecar_rows(family: Family, names: dict[str, str]) -> tuple[list, list[str]]:
    """All rows of all sidecars as install leaves them, and the words that another decision has linked since."""
    from etymology_assignments import ACCEPTED, AssignmentRow, SidecarResolver, read_assignments

    others = [row for row in read_assignments() if not row["Notes"].startswith(family.mark)]
    taken = {row["Form_ID"] for row in others if row["Rank"] == "1" and row["Status"] in ACCEPTED}
    resolver = SidecarResolver(registry().values())
    rows, left = [], []
    for row in link_rows(family, names):
        if row["Form_ID"] in taken:
            left.append(row["Form_ID"])
            continue
        path = resolver.path_for(row["Form_ID"])
        if path is None:
            raise ValueError(f"no source found for the word {row['Form_ID']}")
        rows.append(AssignmentRow(row, path=path))
    return others + rows, left


def install() -> None:
    from etymology_assignments import write_assignments

    problems = check(files=False)
    if problems:
        sys.exit("\n".join(problems))
    names = language_names()
    for family in FAMILIES:
        for path, text in source_files(family, names).items():
            if text is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(text, encoding="utf-8")
        rows, left = sidecar_rows(family, names)
        write_assignments(rows)
        kept = [row for row in read(RESPELLINGS) if not row["Reason"].startswith(family.mark)]
        with RESPELLINGS.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, ["Form_ID", "Original", "Reason"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(kept + respelling_rows(family))
        own = sum(row["Notes"].startswith(family.mark) for row in rows)
        print(f"{family.name}: {len(accepted(family))} accepted forms, {own} words linked, "
              f"{len(left)} left to the link that they got elsewhere")


# ------------------------------------------------------------------------------- check


def check(files: bool = True) -> list[str]:
    """What is wrong with the lists or, unless ``files`` is false, with the files made from them."""
    names, by_key = language_names(), entries()
    problems = []
    for family in FAMILIES:
        table = proposals(family)
        for key, count in Counter(row["ID"] for row in table).items():
            if count > 1:
                problems.append(f"{family.name}: {key} stands there {count} times")
        for row in table:
            where = f"{family.name}: {row['ID']}"
            if row["Kind"] not in KINDS or row["Decision"] not in DECISIONS or row["Language_ID"] not in names:
                problems.append(f"{where}: unknown Kind, Decision or Language_ID")
            if row["Form"] and (not row["Form"].startswith("*") or row["Form"] == row["Head"]):
                problems.append(f"{where}: an own form starts with * and differs from the headword")
            if not row["Form"] and not row["Reason"]:
                problems.append(f"{where}: neither a form nor a reason why there is none")
            if row["Decision"] == "accepted" and (not row["Form"] or row["Level"]):
                problems.append(f"{where}: accepted without a form, or for a level that has no language of its own yet")
            if row["Kind"] == "new":
                if row["ID"] in by_key and row["Decision"] != "accepted":
                    problems.append(f"{where}: not accepted, but it is an entry")
            elif row["ID"] not in by_key:
                problems.append(f"{where}: no such entry")
            elif by_key[row["ID"]]["Original"] not in (row["Head"], row["Form"]):
                problems.append(f"{where}: the entry is headed by {by_key[row['ID']]['Original']}, not by {row['Head']}")
            for column in ("Regular", "Irregular", "Other_Word"):
                if unknown := set(row[column].split()) - set(names):
                    problems.append(f"{where}: unknown language {' '.join(sorted(unknown))}")
        known = {row["ID"] for row in table} | set(by_key)
        seen = Counter(word["Form_ID"] for word in words(family))
        for word in words(family):
            where = f"{family.name}: {word['Form_ID']} ({word['Language_ID']} {word['Form']})"
            if seen[word["Form_ID"]] > 1:
                problems.append(f"{where}: under more than one entry")
            if word["ID"] not in known:
                problems.append(f"{where}: no entry {word['ID']}")
            if registry().get(word["Form_ID"], {}).get("Language_ID") != word["Language_ID"]:
                problems.append(f"{where}: no such word")
        if files and not problems:
            for path, text in source_files(family, names).items():
                if (path.read_text(encoding="utf-8") if path.exists() else None) != text:
                    problems.append(f"{path.relative_to(ROOT)} is out of date: run reconstructions.py install")
            from etymology_assignments import read_assignments
            wanted, _ = sidecar_rows(family, names)
            def own(rows):
                return sorted((r["Form_ID"], r["Etymon_ID"], r["Notes"]) for r in rows if r["Notes"].startswith(family.mark))
            if own(wanted) != own(read_assignments()):
                problems.append(f"{family.name}: the links in the sidecars are out of date: run reconstructions.py install")
    return problems


def main() -> None:
    command = sys.argv[1:]
    if command == ["install"]:
        install()
    elif command == ["check"]:
        problems = check()
        for problem in problems:
            print(problem)
        sys.exit(1 if problems else 0)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
