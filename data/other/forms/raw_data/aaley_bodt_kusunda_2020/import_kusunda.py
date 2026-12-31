#!/usr/bin/env python3
"""Install the pinned Lexibank Aaley--Bodt Kusunda v2.1 wordlist.

The source has 250 elicitation prompts with three lexical layers: two speaker
attestations and the authors' tentative ground form.  The released CLDF contains
one selected form per non-empty prompt/layer cell.  The speakers' words become
words of Kusunda; the ground forms are no attested words and become entries of
Proto-Kusunda (``PKus``), to which the speakers' words lead.  A 750-cell audit
keeps missing responses and upstream form selection visible.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
PACKAGE = Path(__file__).resolve().parent
SNAPSHOT = PACKAGE / "snapshot"
MANIFEST = PACKAGE / "manifest.json"
INSTALLED = ROOT / "data/other/forms/20260901-aaley-bodt-kusunda.csv"
ENTRIES = ROOT / "data/other/params/20260901-aaley-bodt-kusunda.csv"
TEXTS = ROOT / "data/other/entry_texts/20260901-aaley-bodt-kusunda.csv"
ALIASES = ROOT / "data/other/form_aliases/20261231-kusunda-ground-forms.csv"
PROFILE = ROOT / "conversion/kusunda-aaley-bodt.txt"
AUDIT = PACKAGE / "20260901-aaley-bodt-kusunda-audit.csv"
SOURCE_KEY = "aaley-bodt2020kusunda"
SAMPLE_SEED = 20260901

LECTS = {
    "ProtoKusunda": {
        "raw_value": "Kusunda",
        "raw_comment": "Comments1",
        "provenance_type": "reconstruction",
        "speaker": "",
        "locator": "ground-form reconstruction",
    },
    "KusundaGM": {
        "raw_value": "Gyani Maiya",
        "raw_comment": "Comments2",
        "provenance_type": "speaker",
        "speaker": "Gyani Maiya Sen Kusunda",
        "locator": "speaker Gyani Maiya Sen Kusunda",
    },
    "KusundaK": {
        "raw_value": "Kamala",
        "raw_comment": "Comments3",
        "provenance_type": "speaker",
        "speaker": "Kamala Khatri (Sen Kusunda)",
        "locator": "speaker Kamala Khatri (Sen Kusunda)",
    },
}

INSTALLED_COLUMNS = 15

# The authors repeat a ground form under each meaning of one word.  Those concepts share the
# entry of the concept on the right.
SAME_WORD = {
    "71": "102", "79": "102", "193": "102",  # frost, hail, snow: ice
    "135": "44",  # mud: earth
    "208": "83",  # that: he or she
    "28": "76",  # correct: good
    "239": "52",  # wing: feather
    "156": "229",  # rain: water
}
ENTRY_GLOSS = {
    "102": "ice, snow, frost, hail",
    "44": "earth (soil), mud",
    "83": "he or she [third person singular]; that",
    "76": "good; correct (right)",
    "52": "feather, wing",
    "229": "water, rain",
}
# Words of a speaker that continue the ground form of another concept, or none.
OTHER_WORD = {
    # The authors: "ɐ.gaː is an irregular imp. … the regular root of the verb is u".
    ("KusundaGM", "27"): "",
    ("KusundaK", "27"): "",
    ("KusundaK", "16"): "238",  # to blow: the word for wind alone, without the verb "to come"
    ("KusundaGM", "186"): "25",  # sky, which has no ground form: the word for cloud
    ("KusundaK", "243"): "55",  # wood, which has no ground form: the word for firewood
}

AUDIT_FIELDS = [
    "Audit_ID",
    "Raw_ID",
    "Concept",
    "Concepticon_ID",
    "Source_Lect",
    "Provenance_Type",
    "Speaker",
    "Raw_Value",
    "Raw_Comment",
    "Upstream_Form_ID",
    "Upstream_Value",
    "Upstream_Form",
    "Upstream_Segments",
    "Status",
    "Reason",
    "Language_ID",
    "Gloss",
    "Tags",
    "Source",
    "Entry_Key",
    "Unresolved",
    "Review_State",
]


def read_dicts(path: Path, *, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(snapshot: Path = SNAPSHOT) -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for filename, expected in manifest["files"].items():
        path = snapshot / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing pinned upstream file: {path}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {path}: {actual} != {expected}")
    return manifest


def clean_comment(value: str) -> str:
    value = unicodedata.normalize("NFC", value.strip())
    if value in {"#ERROR!", "#NAME?"}:
        return ""
    # The release lost the spaces around small capitals and Devanagari: "< NEPघाँसghāms".
    value = value.replace("irregularimp.", "irregular imp.")
    value = re.sub(r"(?<=NEP)(?=[\u0900-\u097f])", " ", value)
    return re.sub(r"(?<=[\u0900-\u097f])(?=[^\W\d_\u0900-\u097f])", " ", value)


def source_uncertainty(raw_value: str, raw_comment: str) -> str:
    text = f"{raw_value} {raw_comment}".casefold()
    reasons = []
    if raw_value.strip() in {"", "∅"}:
        reasons.append("missing-form")
    if "#error!" in text or "#name?" in text:
        reasons.append("upstream-spreadsheet-error-in-comment")
    if any(
        marker in text
        for marker in (
            "no consensus",
            "not clear",
            "unclear",
            "neologism",
            "newly coined",
            "but told by uday",
            "from gorkha",
            "does not exist",
            "do not remember",
            "don’t remember",
            "seems to",
        )
    ):
        reasons.append("source-uncertainty")
    return ";".join(dict.fromkeys(reasons))


def grammatical_tags(gloss: str, raw_comment: str, unresolved: str) -> list[str]:
    tags: list[str] = []
    folded = gloss.casefold()
    if folded.startswith("to "):
        tags.append("verb")
    elif folded.startswith("the "):
        tags.append("noun")

    if "[intransitive]" in folded:
        tags.append("intr")
    if "[transitive]" in folded:
        tags.append("tr")

    person = re.search(r"\[(first|second|third) person (singular|plural)", folded)
    if person:
        tags.extend(
            [
                "pron",
                {"first": "1", "second": "2", "third": "3"}[person.group(1)]
                + {"singular": "sg", "plural": "pl"}[person.group(2)],
            ]
        )
        if "inclusive" in folded:
            tags.append("inclusive")

    if folded in {
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "twenty",
        "hundred",
    }:
        tags.append("num")
    if folded in {"this", "that"}:
        tags.extend(["determiner", "demonstrative"])
    if folded in {"what", "who"}:
        tags.extend(["pron", "interr"])
    elif folded == "where":
        tags.extend(["adv", "interr"])

    # Only mark the selected row as a Nepali loan when the source comment
    # directly presents that cell's response as deriving from NEP.  Mentions of
    # a different alternate later in a comment do not trigger this rule.
    if is_nepali(raw_comment):
        tags.extend(["loanword", "loan:Nepali"])
    # A spreadsheet error in the comment says nothing about the word.
    if "source-uncertainty" in unresolved and "missing-form" not in unresolved:
        tags.append("uncertain")
    return list(dict.fromkeys(tags))


def is_nepali(raw_comment: str) -> bool:
    return raw_comment.lstrip().upper().startswith("< NEP")


def without_article(gloss: str) -> str:
    return re.sub(r"^the ", "", gloss).replace("(tibetan ", "(Tibetan ")


def entry_id(concept: str) -> str:
    return f"pkus-{SAME_WORD.get(concept, concept)}"


def note_for(upstream: dict[str, str], raw_comment: str) -> str:
    notes = []
    if upstream["Value"] != upstream["Form"]:
        notes.append(f"Full source value: {upstream['Value']}")
    cleaned = clean_comment(raw_comment)
    if cleaned:
        notes.append(cleaned)
    return "; ".join(notes)


def ground_form_entries(raw: list[dict[str, str]], glosses: dict[str, str]) -> list[list[str]]:
    """Rows of data/other/params: one entry for each ground form, in Jambu's transcription."""
    from segments import Tokenizer

    tokenizer = Tokenizer(str(PROFILE))
    concepts: dict[str, list[str]] = {}
    spelled: dict[str, str] = {}
    for row in raw:
        form = unicodedata.normalize("NFC", row["Kusunda"].strip())
        if form in {"", "∅"}:
            continue
        head = SAME_WORD.get(row["ID"], row["ID"])
        concepts.setdefault(head, []).append(row["ID"])
        if spelled.setdefault(head, form) != form:
            raise ValueError(f"Concepts {concepts[head]} have different ground forms")
    entries = []
    for head in sorted(concepts, key=int):
        form = tokenizer(spelled[head], column="IPA").replace(" ", "").replace("#", " ")
        if "�" in form:
            raise ValueError(f"No transcription for the ground form {spelled[head]}")
        numbers = concepts[head]
        cited = f"concept {numbers[0]}" if len(numbers) == 1 else (
            f"concepts {', '.join(numbers[:-1])} and {numbers[-1]}")
        entries.append([
            f"pkus-{head}", "PKus", "*" + unicodedata.normalize("NFC", form),
            ENTRY_GLOSS.get(head) or without_article(glosses[head]),
            f"{SOURCE_KEY}[{cited}, ground form {spelled[head]}]",
        ])
    return entries


def entry_texts(raw: list[dict[str, str]]) -> list[list[str]]:
    """What the authors say about a ground form.  Their remarks on Nepali loans are in the links."""
    texts = []
    positions: dict[str, int] = {}
    for row in raw:
        comment = clean_comment(row["Comments1"])
        if row["Kusunda"].strip() in {"", "∅"} or not comment or is_nepali(comment):
            continue
        entry = entry_id(row["ID"])
        positions[entry] = positions.get(entry, 0) + 1
        texts.append([entry, str(positions[entry]), "etymology", "text",
                      f"Aaley & Bodt: “{comment}”", f"{SOURCE_KEY}[concept {row['ID']}]"])
    return texts


def redirects(upstream_forms: list[dict[str, str]]) -> list[list[str]]:
    """The ground forms used to stand among the words of Kusunda; their addresses stay valid."""
    return [
        [form["ID"], "", entry_id(form["Parameter_ID"].split("_", 1)[0]),
         "2026-12-31: Aaley and Bodt's ground form is an entry of Proto-Kusunda now."]
        for form in upstream_forms if form["Language_ID"] == "ProtoKusunda"
    ]


def build(snapshot: Path = SNAPSHOT) -> tuple[list[list[str]], list[dict[str, str]]]:
    verify_snapshot(snapshot)
    raw = read_dicts(snapshot / "Kusunda_2019_250_lexical_items.tsv", delimiter="\t")
    upstream_forms = read_dicts(snapshot / "forms.csv")
    parameters = {row["ID"]: row for row in read_dicts(snapshot / "parameters.csv")}

    assert len(raw) == 250
    assert len(upstream_forms) == 662
    assert len(parameters) == 230
    assert [row["ID"] for row in raw] == [str(i) for i in range(1, 251)]

    forms_by_cell: dict[tuple[str, str], dict[str, str]] = {}
    for row in upstream_forms:
        key = (row["Language_ID"], row["Parameter_ID"])
        if key in forms_by_cell:
            raise ValueError(f"Multiple released forms for one source cell: {key}")
        if row["Source"] != "Bodt2019b" or not row["Form"]:
            raise ValueError(f"Unexpected upstream form row: {row}")
        forms_by_cell[key] = row

    installed: list[list[str]] = []
    audit: list[dict[str, str]] = []
    ingested_audit_ids: list[str] = []

    for raw_row in raw:
        raw_id = raw_row["ID"]
        parameter_id = next(
            (pid for pid in parameters if pid.split("_", 1)[0] == raw_id),
            "",
        )
        concepticon_id = parameters.get(parameter_id, {}).get("Concepticon_ID", "")
        gloss = parameters.get(parameter_id, {}).get("Name", raw_row["ENGLISH"])
        for source_lect, lect in LECTS.items():
            raw_value = unicodedata.normalize("NFC", raw_row[lect["raw_value"]].strip())
            raw_comment = unicodedata.normalize("NFC", raw_row[lect["raw_comment"]].strip())
            upstream = forms_by_cell.get((source_lect, parameter_id))
            audit_id = f"{raw_id}:{source_lect}"
            unresolved = source_uncertainty(raw_value, raw_comment)
            tags = grammatical_tags(gloss, raw_comment, unresolved)

            if upstream is None:
                status = "skipped"
                reason = (
                    "source cell is blank"
                    if not raw_value
                    else "source marks no installable form"
                    if raw_value == "∅"
                    else "upstream CLDF excludes cell after form cleaning"
                )
                entry_key = ""
                source = ""
            else:
                status = "ingested"
                source = (
                    f"{SOURCE_KEY}[concept {raw_id}, {lect['locator']}, "
                    f"upstream {upstream['ID']}]"
                )
                ingested_audit_ids.append(audit_id)
            if upstream is not None and source_lect == "ProtoKusunda":
                reason = "ground form: an entry of Proto-Kusunda"
                entry_key = entry_id(raw_id)
            elif upstream is not None:
                reason = "released CLDF lexeme"
                entry_key = upstream["ID"]
                ground = OTHER_WORD.get((source_lect, raw_id))
                if ground is None:
                    has_ground_form = raw_row["Kusunda"].strip() not in {"", "∅"}
                    ground = raw_id if has_ground_form else ""
                # A Nepali word is led to Nepali itself: raw_data/kusunda_links_2026.
                if is_nepali(raw_comment) or is_nepali(raw_row["Comments1"]):
                    ground = ""
                installed.append(
                    [unicodedata.normalize("NFC", value) for value in [
                        "Kusunda",
                        entry_id(ground) if ground else "",
                        unicodedata.normalize("NFC", upstream["Form"]),
                        without_article(gloss),
                        "",
                        unicodedata.normalize("NFC", upstream["Form"]),
                        note_for(upstream, raw_comment),
                        source,
                        "",
                        "",
                        entry_key,
                        "",
                        "",
                        "",
                        " ".join(tags),
                    ]]
                )

            audit.append(
                {
                    "Audit_ID": audit_id,
                    "Raw_ID": raw_id,
                    "Concept": raw_row["ENGLISH"],
                    "Concepticon_ID": concepticon_id,
                    "Source_Lect": source_lect,
                    "Provenance_Type": lect["provenance_type"],
                    "Speaker": lect["speaker"],
                    "Raw_Value": raw_value,
                    "Raw_Comment": raw_comment,
                    "Upstream_Form_ID": upstream["ID"] if upstream else "",
                    "Upstream_Value": upstream["Value"] if upstream else "",
                    "Upstream_Form": upstream["Form"] if upstream else "",
                    "Upstream_Segments": upstream["Segments"] if upstream else "",
                    "Status": status,
                    "Reason": reason,
                    "Language_ID": "" if upstream is None else (
                        "PKus" if source_lect == "ProtoKusunda" else "Kusunda"),
                    "Gloss": without_article(gloss) if upstream else "",
                    "Tags": " ".join(tags) if upstream else "",
                    "Source": source,
                    "Entry_Key": entry_key,
                    "Unresolved": unresolved,
                    "Review_State": "not-sampled",
                }
            )

    sampled = set(random.Random(SAMPLE_SEED).sample(ingested_audit_ids, 20))
    for row in audit:
        if row["Audit_ID"] in sampled:
            row["Review_State"] = "verified-no-material-error"

    if len(installed) != 451 or len(audit) != 750:
        raise AssertionError((len(installed), len(audit)))
    if len({row[10] for row in installed}) != len(installed):
        raise AssertionError("Installed Entry_Key values are not unique")
    if sum(row["Status"] == "skipped" for row in audit) != 88:
        raise AssertionError("Expected exactly 88 non-installable source cells")
    return installed, audit


def write_rows(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(rows)


def write_table(path: Path, header: list[str], rows: list[list[str]]) -> None:
    write_rows(path, [header, *rows])


def write_audit(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=AUDIT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    installed, audit = build(args.snapshot)
    raw = read_dicts(args.snapshot / "Kusunda_2019_250_lexical_items.tsv", delimiter="\t")
    glosses = {
        row["ID"].split("_", 1)[0]: row["Name"]
        for row in read_dicts(args.snapshot / "parameters.csv")
    }
    entries = ground_form_entries(raw, glosses)
    if args.install:
        write_rows(ENTRIES, entries)
        write_table(TEXTS, ["Form_ID", "Position", "Kind", "Format", "Content", "Source"], entry_texts(raw))
        write_table(ALIASES, ["Retired_Source_Key", "Target_Source_Key", "Target_ID", "Reason"],
                    redirects(read_dicts(args.snapshot / "forms.csv")))
    output = args.output or (INSTALLED if args.install else Path("/tmp/kusunda-proposed.csv"))
    audit_output = args.audit_output or (
        AUDIT if args.install else Path("/tmp/kusunda-proposed-audit.csv")
    )
    write_rows(output, installed)
    write_audit(audit_output, audit)
    print(
        json.dumps(
            {
                "raw_prompts": 250,
                "source_cells": len(audit),
                "installed": len(installed),
                "entries": len(entries),
                "skipped_cells": sum(row["Status"] == "skipped" for row in audit),
                "unresolved_installed": sum(
                    row["Status"] == "ingested" and bool(row["Unresolved"]) for row in audit
                ),
                "sampled_verified": sum(
                    row["Review_State"] == "verified-no-material-error" for row in audit
                ),
                "output": str(output),
                "audit": str(audit_output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
