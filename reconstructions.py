#!/usr/bin/env python3
"""Jambu's own reconstructions: the proposals, the decisions on them, and their way into the tables.

``data/reconstructions/<family>.csv`` has one row for each proto-form that Jambu proposes, with the languages or dialects
that support it, and ``<family>-words.csv`` has the words that would hang on it.  A row of the kind ``chosen`` proposes no
form of its own: it says which of several published forms heads the entry.  The forms of single branches of Munda stand in
``munda.csv``, with the language of the branch.  The README there explains the columns.
A proposal has no effect until Aryaman Arora has accepted it (``accepted`` in the column ``Decision``).
Each row names in ``By`` the model of Claude that worked it out, by its key in ``cldf/sources.bib``.  The accepted form, its
text and its links have that key as their second source.

    uv run python reconstructions.py check      # the lists are sound, and the files below are up to date
    uv run python reconstructions.py install    # write what is accepted into the sources

``install`` writes

* the accepted forms, as the source ``data/other/forms/<stem>.csv`` with its settings, the entries of accepted new
  sets in ``data/other/params/<stem>.csv``, and what each form rests on, which its entry shows, in
  ``data/other/entry_texts/<stem>.csv``.  While nothing is accepted, these files do not exist;
* the links of the words, in the etymology sidecars of their own sources.  A link to an entry that Jambu has anyway
  does not depend on a proposal.  A link to a new set waits until the set is accepted;
* a line in ``data/form-respellings.csv`` for each entry that gets a new headword, so that it keeps its address.  The
  entries of DEDR go by its numbers and need none.

An accepted form heads its entry.  ``select_own_headwords`` puts it there during the build, and in the entries of DEDR
``select_pdr_headwords`` in ``unify_cldf.py``, which also puts the published forms there that ``chosen_heads`` names.
The published form that stood there stays below it as a variant, with its own source.  A cited word, which is no
reconstruction, gives way.

Most entries are there anyway, from a dictionary or a published list of old forms.  Those of Proto-Bodo-Garo that Burling has
a form for come from ``data/other/params/<published>.csv``, and the others are new.

The entries of Proto-Burushaski come from ``burushaski_cognates.py`` and ``burushaski_comparisons.py`` and have no
published form.  ``load_burushaski_catalog`` gives them the accepted ones during the build, so ``install`` writes nothing
for them but the texts.
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from burushaski_cognates import (
    BERGER_METHOD, BERGER_NOTE, BLANK_NOTE, COMPARISON_PREFIX, ENTRY_PREFIX, HUNZA_NAGER, HUNZA_NAGER_NOTE, LOAN_NOTE,
    load_catalog,
)

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "data/reconstructions"
FORMS = ROOT / "data/other/forms"
PARAMS = ROOT / "data/other/params"
TEXTS = ROOT / "data/other/entry_texts"
REGISTRY = ROOT / "data/form-identities.csv"
RESPELLINGS = ROOT / "data/form-respellings.csv"
LANGUAGES = ROOT / "cldf/languages.csv"
BIBLIOGRAPHY = ROOT / "cldf/sources.bib"
PDR_AUDIT = ROOT / "cldf/pdr-headword-audit.csv"
COMPARISON_AUDIT = ROOT / "data/burushaski-indo-aryan-comparisons-audit.csv"
OWN_TAG = "jambu-reconstruction"
LOAN_TAG = "loanword"
OLD_LOAN = "Old loan: "  # so begins the reason of a borrowed word, and then it says what shows that it is one
TEXT_POSITION = 1  # below what Rau's entry says itself
ABOVE_THE_END = 3  # so many lines of a sidecar stay below new links
KINDS = {"published", "none", "new", "chosen"}
DECISIONS = {"", "accepted", "rejected"}
LANGUAGE_COLUMNS = ("Regular", "Exception", "Irregular", "Other_Word", "Head_Regular")
AUTHORS = {
    "kobayashi2022": "Kobayashi 2022", "krishnamurti": "Krishnamurti 2003", "merriam2026dravidiandb": "Merriam and Fuls 2026",
    "pfeiffer2018": "Pfeiffer 2018", "southworth2005m": "Southworth 2005", "southworth2006proto": "Southworth 2006",
    "starostin2006dravidian": "Starostin 2006–2013", "burling1959protobodo": "Burling 1959",
}

csv.field_size_limit(2**31 - 1)


@dataclass(frozen=True)
class Family:
    name: str     # data/reconstructions/<name>.csv
    source: str   # its key in cldf/sources.bib
    stem: str     # the source files that install writes
    order: int    # append_order of the source
    language: str  # the proto-language of its entries
    numbered: bool = False  # its entries go by the numbers of a dictionary (DEDR) and not by permanent IDs
    dialects: tuple[str, ...] = ()  # its sets compare these dialects of one language, see ``load_burushaski_catalog``
    varieties: tuple[str, ...] = ()  # names in its lists that are no languages in cldf/languages.csv, only dialects
    published: str = ""  # the source file of the published forms, which also makes their entries

    @property
    def mark(self) -> str:
        """Starts the note of every sidecar row that install writes."""
        return f"{self.source}: "


FAMILIES = (
    Family("munda", "jambu2026munda", "20261231-jambu-munda", 900, "PMu"),
    Family("dravidian", "jambu2026dravidian", "20261231-jambu-dravidian", 901, "PDr", numbered=True),
    Family("burushaski", "jambu2026burushaski", "20261231-jambu-burushaski", 902, "PBr",
           dialects=("Hunza", "Nager", "Yasin")),
    Family("bodo-garo", "jambu2026bodogaro", "20270101-jambu-bodo-garo", 903, "PBG",
           varieties=("A’tong", "Tintekiya", "Harigaya", "Wanang", "Margan", "Chapra", "Koch-Rabha", "Debbarma", "Riang",
                      "Usoi"), published="20270101-stedt-proto-forms"),
)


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


def models() -> set[str]:
    """The models of Claude that cldf/sources.bib has: claude-opus-5-6."""
    return set(re.findall(r"^@misc\{(claude-[a-z0-9-]+),", BIBLIOGRAPHY.read_text(encoding="utf-8"), re.M))


def credit(family: Family, row: dict) -> str:
    """The sources of a form, a text or a link: the method, which has its own entry, and the model that applied it."""
    return f"{family.source};{row['By']}"


def headwords(family: Family) -> dict[str, str]:
    """The headword that each entry has in the built tables."""
    if family.numbered:
        return {row["Parameter_ID"]: row["Headword"] for row in read(PDR_AUDIT)}
    if family.dialects:
        return dict.fromkeys([ENTRY_PREFIX + item["Set_ID"] for item in load_catalog()]
                             + [row["Proto_Burushaski_ID"] for row in read(COMPARISON_AUDIT)], "")
    with (PARAMS / f"{family.published}.csv").open(encoding="utf-8", newline="") if family.published else nullcontext([]) as rows:
        waiting = {row[0]: row[2] for row in csv.reader(rows)}  # an entry has no permanent ID before its first build
    return waiting | {key: row["Original"] for key, row in entries().items()}


# ------------------------------------------------------------------------------- the build


def select_own_headwords(params: list[dict], forms_by_param: dict[str, list[dict]]) -> set[str]:
    """Head each entry that has an accepted reconstruction of Jambu's own with that form.

    A published form keeps its row, which makes it a variant below the new headword.  The entry goes on naming the
    source of the old one first, because the set is from there, and keeps its other tags (``verb``).  Changes ``params``
    and the row of the own form in place and returns the IDs of the rows for cited words (tag ``not-reconstructed``),
    which the entry no longer needs.
    """
    def tags(row: dict) -> list[str]:
        return (row.get("Tags") or "").split()

    def same(a: str, b: str) -> bool:
        return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)

    replaced = set()
    for entry in params:
        rows = [r for r in forms_by_param.get(entry["ID"], ()) if r["Language_ID"] == entry["Language_ID"]]
        own = next((r for r in rows if OWN_TAG in tags(r)), None)
        if own is None or same(own["Form"], entry["Name"]):
            continue
        heads = [r for r in rows if same(r["Form"], entry["Name"])]
        if entry["Name"].strip() and not heads:
            raise ValueError(f"{entry['ID']}: {entry['Name']} has no row of its own and would be lost below {own['Form']}")
        sources = [entry.get("Source", "") or ";".join(r["Source"] for r in heads), own["Source"]]
        entry["Name"] = own["Form"]
        entry["Source"] = ";".join(dict.fromkeys(filter(None, sources)))
        own["Tags"] = " ".join(dict.fromkeys(tag for r in (*heads, own) for tag in tags(r) if tag != "not-reconstructed"))
        replaced.update(r["ID"] for r in heads if "not-reconstructed" in tags(r))
    return replaced


def load_burushaski_catalog() -> list[dict]:
    """The sets of Proto-Burushaski, each with the form that Aryaman accepted for it, if there is one.

    The catalog has no set for a derived word, because it hangs on its base, nor for a word that only Hunza and Nager have.
    Where the form of such a word is accepted (the kind ``new``), it gets one here, and the second kind belongs to
    Proto-Hunza-Nager.  The entry of a word that Berger compares with one of Turner's comes from
    ``burushaski_comparisons.py``, which finds its accepted form here, too.
    """
    family = next(family for family in FAMILIES if family.dialects)
    own = {row["ID"].removeprefix(ENTRY_PREFIX): row for row in accepted(family)}
    sets = load_catalog() + [
        {"Set_ID": key, "Language_ID": row["Language_ID"], "Gloss": row["Gloss"], "Evidence_Keys": row["Evidence_Keys"],
         "Method": BERGER_METHOD, "Status": "accepted",
         "Notes": HUNZA_NAGER_NOTE if row["Language_ID"] == HUNZA_NAGER else BERGER_NOTE}
        for key, row in own.items() if row["Kind"] == "new" or key.startswith(COMPARISON_PREFIX)]
    for item in sets:
        if row := own.pop(item["Set_ID"], None):
            notes = item["Notes"].removeprefix(BLANK_NOTE)
            loan = row["Reason"].startswith(OLD_LOAN)
            if loan:  # the text on the entry says it better
                notes = notes.partition(LOAN_NOTE.partition("{}")[0])[0]
            item.update(Proto_Form=row["Form"], Tags=f"{OWN_TAG} {LOAN_TAG}" if loan else OWN_TAG,
                        Source=credit(family, row), Notes=notes)
    if own:
        raise ValueError(f"accepted forms without a Proto-Burushaski set: {sorted(own)}")
    return sets


def is_own(row: dict) -> bool:
    return OWN_TAG in (row.get("Tags") or "").split()


def chosen_heads() -> dict[str, dict]:
    """The published forms that Aryaman accepted as the headwords of their entries, by entry."""
    return {row["ID"]: row for family in FAMILIES for row in accepted(family) if row["Kind"] == "chosen"}


# ------------------------------------------------------------------------------- what install writes


def language_names() -> dict[str, str]:
    return {row["ID"]: row["Name"] for row in read(LANGUAGES)}


def listed(codes: str, names: dict[str, str]) -> str:
    found = [names.get(code, code) for code in codes.split()]
    return " and ".join(filter(None, (", ".join(found[:-1]), found[-1] if found else "")))


def bare(form: str) -> str:
    """A form without its star and its hyphens at the end, for comparisons."""
    return unicodedata.normalize("NFC", form).strip("*- ")


def note(row: dict, names: dict[str, str], alone: bool = True) -> str:
    """What the form rests on, in a few sentences.  Its entry shows them.  ``alone``: it goes back to no older entry."""
    reason = row["Reason"]
    old = row.get("Head", "").replace("**", "*")
    if row.get("Head_Source") in AUTHORS:
        old += f" ({AUTHORS[row['Head_Source']]})"
    if row["Kind"] == "chosen":
        written = "" if bare(row["Form"]) == bare(row["Printed"]) else f", who writes {row['Printed']}"
        regular, before = (len(row[column].split()) for column in ("Regular", "Head_Regular"))
        parts = [f"{row['Form']} is the form of {AUTHORS[row['Source']]}{written}. The sound laws lead from it to the words "
                 f"of {languages(regular)}, and from {old} to those of {languages(before)}."
                 if regular > before else f"{row['Form']} is the form of {AUTHORS[row['Source']]}{written}. It stands here "
                 f"in place of {old}."]
    else:
        parts = [f"{row['Form']} is Jambu’s own form"
                 + (f", in place of {old}" if row["Kind"] == "published" else "")
                 + (f". It is {names[row['Language_ID']]}" + (", because no other branch has the word" if alone else "")
                    if is_branch(row) else "") + "."]
        if reason.startswith(OLD_LOAN):
            source, _, reason = reason.removeprefix(OLD_LOAN).partition(". ")
            parts.append(f"It is an old loan: {source}.")
    if row["Regular"]:
        parts.append(f"Regular in {listed(row['Regular'], names)}" + "".join(
            f", {text} {listed(row[column], names)}"
            for column, text in (("Exception", "with one irregular sound change in"), ("Irregular", "but not in"))
            if row.get(column)) + ".")
    parts.append(reason)
    if row.get("Alternatives"):
        parts.append(f"Also possible: {row['Alternatives']}.")
    if row["Comment"]:
        parts.append(row["Comment"])
    return " ".join(filter(None, parts))


def languages(count: int) -> str:
    words = "no one two three four five six seven eight nine".split()
    return f"{words[count] if count < 10 else count} language{'' if count < 2 else 's'}"


def is_branch(row: dict) -> bool:
    """The form belongs to one branch only: nothing shows that the parent language of the whole family had it."""
    return row["Language_ID"] not in {family.language for family in FAMILIES}


def accepted(family: Family) -> list[dict]:
    return [row for row in proposals(family) if row["Decision"] == "accepted"]


def form_rows(family: Family) -> list[list[str]]:
    rows = []
    if family.dialects:
        return rows
    for row in accepted(family):
        if row["Kind"] == "chosen":
            continue
        key = row["ID"] if row["Kind"] == "new" else f"jambu-{row['ID']}"
        rows.append([row["Language_ID"], row["ID"], row["Form"], row["Gloss"], "", "", "",
                     credit(family, row), "", "", key, "", "", "", OWN_TAG])
    return rows


def entry_rows(family: Family) -> list[list[str]]:
    return [[row["ID"], row["Language_ID"], row["Form"], row["Gloss"], credit(family, row)]
            for row in accepted(family) if row["Kind"] == "new" and not family.dialects]


def text_rows(family: Family, names: dict[str, str]) -> list[list[str]]:
    older = {word["Form_ID"] for word in words(family)}  # an entry among them is the form of a branch below an older one
    rows = [[row["ID"], str(TEXT_POSITION), "etymology", "text", note(row, names, row["ID"] not in older),
             credit(family, row)] for row in accepted(family)]
    return [["Form_ID", "Position", "Kind", "Format", "Content", "Source"], *rows] if rows else []


SETTINGS = """file: {stem}.csv
defaults:
  transcription:
    convert: false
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
    reference: {{editor: Aryaman Arora and Claude Opus 5.6, ocr: false, etymology_provenance: jambu}}
"""


def link_rows(family: Family, names: dict[str, str]) -> list[dict]:
    """The sidecar rows, without the sidecar that they belong to."""
    listed_forms = {row["ID"]: row for row in proposals(family)}
    waiting = {key for key, row in listed_forms.items() if row["Kind"] == "new" and row["Decision"] != "accepted"}

    def address(key: str) -> str:
        """An entry goes by its own ID until its first build gives it a permanent one, here and in the sidecar."""
        return entries()[key]["Form_ID"] if key in entries() else key

    rows = []
    for word in words(family):
        if waiting & {word["ID"], word["Form_ID"]}:
            continue
        form = listed_forms.get(word["ID"], {}).get("Form") or "the headword"
        affix, irregular, difference = word["Fit"].partition("irregular")
        how = "" if affix in ("", "regular") else f", {affix.rstrip(', ')}"
        if irregular:
            how = f"belongs to {form}{how}, but the sound laws give another outcome{difference}"
        elif affix.startswith("because "):
            how = f"belongs to {form}{how}"
        else:
            how = f"is what the sound laws make of {form}{how}"
        name = word.get("Variety") or names.get(word["Language_ID"], word["Language_ID"])
        rows.append({
            "Form_ID": address(word["Form_ID"]), "Etymon_ID": address(word["ID"]),
            "Kind": "reflex", "Rank": "1", "Status": "accepted", "Source": credit(family, word),
            "Notes": f"{family.mark}{name} {word['Form']} {how}", "Pos": "",
        })
    return rows


def respelling_rows(family: Family) -> list[dict]:
    """The entries that an earlier build made under another headword.  A new one gets its address under the accepted form."""
    if family.numbered or family.dialects:
        return []
    respelled, rows = {row["Form_ID"] for row in read(RESPELLINGS)}, []
    for row in accepted(family):
        entry = entries().get(row["ID"])
        if row["Kind"] == "new" or not entry or (entry["Original"] == row["Form"] and entry["Form_ID"] not in respelled):
            continue
        rows.append({"Form_ID": entry["Form_ID"], "Original": row["Form"],
                     "Reason": f"{family.mark}own reconstruction in place of the "
                               f"{'published form' if row['Kind'] == 'published' else 'cited word'} {row['Head']}"})
    return rows


def csv_text(rows: list[list[str]]) -> str:
    import io
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def source_files(family: Family, names: dict[str, str]) -> dict[Path, str | None]:
    """The text of each file of the source; None for a file that must not exist."""
    forms, entries, texts = form_rows(family), entry_rows(family), text_rows(family, names)
    settings = SETTINGS.format(stem=family.stem, order=family.order, name=family.name, source=family.source)
    return {FORMS / f"{family.stem}.csv": csv_text(forms) if forms else None,
            FORMS / f"{family.stem}.yaml": settings if forms else None,
            PARAMS / f"{family.stem}.csv": csv_text(entries) if entries else None,
            TEXTS / f"{family.stem}.csv": csv_text(texts) if texts else None}


def sidecar_rows(family: Family, names: dict[str, str]) -> tuple[list, list[str]]:
    """All rows of all sidecars as install leaves them, and the words that another decision has linked since.

    A link that is there already keeps its place.  New ones go a few lines above the end of their sidecar, because two
    branches that both add rows at the very end cannot be merged without help.
    """
    from etymology_assignments import ACCEPTED, AssignmentRow, SidecarResolver, read_assignments

    present = read_assignments()
    taken = {row["Form_ID"] for row in present
             if row["Rank"] == "1" and row["Status"] in ACCEPTED and not row["Notes"].startswith(family.mark)}
    resolver = SidecarResolver(registry().values())
    links, left = {}, []
    for row in link_rows(family, names):
        if row["Form_ID"] in taken:
            left.append(row["Form_ID"])
            continue
        path = resolver.path_for(row["Form_ID"])
        if path is None:
            raise ValueError(f"no source found for the word {row['Form_ID']}")
        links[path, row["Form_ID"], row["Etymon_ID"]] = AssignmentRow(row, path=path)
    sidecars, new = defaultdict(list), defaultdict(list)
    for row in present:
        if row["Notes"].startswith(family.mark):
            row = links.pop((row.path, row["Form_ID"], row["Etymon_ID"]), None)
        if row is not None:
            sidecars[row.path].append(row)
    for (path, *_), row in links.items():
        new[path].append(row)
    for path, rows in new.items():
        place = max(len(sidecars[path]) - ABOVE_THE_END, 0)
        sidecars[path][place:place] = rows
    return [row for rows in sidecars.values() for row in rows], left


def write_sidecars(rows: list) -> None:
    """Writes only the sidecars that change, so that the lines of the others stay as they are."""
    from etymology_assignments import assignment_files, read_assignments, write_file

    sidecars = defaultdict(list)
    for row in rows:
        sidecars[row.path].append(row)
    for path in {*assignment_files(), *sidecars}:
        if path not in sidecars:
            path.unlink()
        elif read_assignments([path]) != sidecars[path]:
            write_file(path, sidecars[path])


def install() -> None:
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
        write_sidecars(rows)
        respelled, mine, new = read(RESPELLINGS), [], respelling_rows(family)
        for row in respelled:
            if row["Reason"].startswith(family.mark):
                mine.append({column: row[column] for column in ("Form_ID", "Original", "Reason")})
        if mine != new:  # else the rows stay where they are
            kept = [row for row in respelled if not row["Reason"].startswith(family.mark)]
            with RESPELLINGS.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, ["Form_ID", "Original", "Reason", "Language_ID", "Gloss"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(kept + new)
        own = sum(row["Notes"].startswith(family.mark) for row in rows)
        print(f"{family.name}: {len(accepted(family))} accepted forms, {own} words linked, "
              f"{len(left)} left to the link that they got elsewhere")


# ------------------------------------------------------------------------------- check


def check(files: bool = True) -> list[str]:
    """What is wrong with the lists or, unless ``files`` is false, with the files made from them."""
    names, makers = language_names(), models()
    problems = []
    for family in FAMILIES:
        table, heads = proposals(family), headwords(family)
        for row in table + words(family):
            if row["By"] not in makers:
                problems.append(f"{family.name}: {row['ID']}: By is no model of Claude in cldf/sources.bib: {row['By']!r}")
        for key, count in Counter(row["ID"] for row in table).items():
            if count > 1:
                problems.append(f"{family.name}: {key} stands there {count} times")
        for row in table:
            where = f"{family.name}: {row['ID']}"
            if row["Kind"] not in KINDS or row["Decision"] not in DECISIONS or row["Language_ID"] not in names:
                problems.append(f"{where}: unknown Kind, Decision or Language_ID")
            if row["Form"] and not row["Form"].startswith("*"):
                problems.append(f"{where}: a form starts with *")
            if row["Form"] and row["Form"] == row.get("Head") and not row["Reason"]:
                problems.append(f"{where}: a form that looks like the headword needs a reason (it can mean another sound)")
            if not row["Form"] and not row["Reason"]:
                problems.append(f"{where}: neither a form nor a reason why there is none")
            if row["Decision"] == "accepted" and (not row["Form"] or row.get("Level")):
                problems.append(f"{where}: accepted without a form, or for a level that has no language of its own yet")
            if row["Kind"] == "chosen" and (row["Source"] not in AUTHORS or not row["Printed"]):
                problems.append(f"{where}: a chosen form needs its author and the form as printed")
            if row["Kind"] == "new":
                if row["ID"] in heads and row["Decision"] != "accepted":
                    problems.append(f"{where}: not accepted, but it is an entry")
            elif row["ID"] not in heads:
                problems.append(f"{where}: no such entry")
            elif heads[row["ID"]] not in (row.get("Head", ""), row["Form"]):
                problems.append(f"{where}: the entry is headed by {heads[row['ID']]}, not by {row['Head']}")
            for column in LANGUAGE_COLUMNS:
                if unknown := set((row.get(column) or "").split()) - set(family.dialects or [*names, *family.varieties]):
                    problems.append(f"{where}: unknown language {' '.join(sorted(unknown))}")
        known = {row["ID"] for row in table} | set(heads)
        own = {row["ID"]: row for row in table if row["Kind"] == "new"}  # the form of a branch can hang on an older entry
        seen = Counter(word["Form_ID"] for word in words(family))
        for word in words(family):
            where = f"{family.name}: {word['Form_ID']} ({word['Language_ID']} {word['Form']})"
            if seen[word["Form_ID"]] > 1:
                problems.append(f"{where}: under more than one entry")
            if word["ID"] not in known:
                problems.append(f"{where}: no entry {word['ID']}")
            if own.get(word["Form_ID"], registry().get(word["Form_ID"], {})).get("Language_ID") != word["Language_ID"]:
                problems.append(f"{where}: no such word")
            if word.get("Variety") and word["Variety"] not in family.varieties:
                problems.append(f"{where}: unknown variety {word['Variety']}")
        if files and not problems:
            for path, text in source_files(family, names).items():
                if (path.read_text(encoding="utf-8") if path.exists() else None) != text:
                    problems.append(f"{path.relative_to(ROOT)} is out of date: run reconstructions.py install")
            from etymology_assignments import read_assignments
            wanted, _ = sidecar_rows(family, names)
            def own(rows):
                return sorted((r["Form_ID"], r["Etymon_ID"], r["Source"], r["Notes"]) for r in rows
                              if r["Notes"].startswith(family.mark))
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
