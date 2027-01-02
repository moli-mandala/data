"""Build and apply conservative, form-less Proto-Burushaski comparative sets.

A shared meaning is not enough for a set.  The only evidence accepted here is a correspondence that
Berger's dictionary itself prints: the Yasin form that stands there with a Hunza or Nager word.  The words
of the other Burushaski sources hang on Berger's words (data/other/forms/raw_data/burushaski_links_2026/).

The checked-in ``data/burushaski_cognates.csv`` is the auditable boundary.
Its members are immutable source keys rather than generated Jambu form IDs.
During ``unify_cldf.py`` each accepted set becomes a Proto-Burushaski grouping
entry and each cited source form becomes a reflex of it. The catalog proposes no
form. An entry has one only where Aryaman accepted one of Jambu's own, from
``data/reconstructions/burushaski.csv`` (``reconstructions.load_burushaski_catalog``).
That list also adds sets, among them those of Proto-Hunza-Nager, for words that Yasin does not have.

The importer of Berger's dictionary writes the catalog, because it also keeps the names of the sets:
``data/other/forms/raw_data/berger_reading_2026/import_source.py --install``.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "data/burushaski_cognates.csv"
BERGER = ROOT / "data/other/forms/20260726-berger-auto.csv"
BERGER_HAND = ROOT / "data/other/forms/20220930-berger.csv"

FIELDS = [
    "Set_ID", "Proto_Form", "Gloss", "Evidence_Keys", "Method", "Status", "Notes"
]
ACCEPTED = {"accepted", "yes", "active"}
ENTRY_PREFIX = "pbsk-"  # with the ID of the set, what the build calls the entry until it has a permanent ID
BERGER_METHOD = "source-explicit-dialect-correspondence"
BERGER_NOTE = "Berger explicitly supplies the Hunza/Yasin correspondence."
LOAN_NOTE = " Berger also compares {}, so the word may be a loan."
BLANK_NOTE = "Form intentionally blank; "
HUNZA_NAGER = "PHN"  # the ancestor of these two dialects alone, where Yasin does not have the word
HUNZA_NAGER_NOTE = "Berger gives the word for Hunza and Nager only."
COMPARISON_PREFIX = "ia-"  # begins the ID of a set that ``burushaski_comparisons.py`` makes, for words that a source compares


@dataclass(frozen=True)
class SourceForm:
    language: str
    form: str
    gloss: str
    key: str
    parent_key: str
    tags: str
    source: str


def read_rich_rows(path: Path) -> list[SourceForm]:
    """Read Jambu's headerless rich import format: fifteen columns, and a sixteenth for who made a link."""
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        for raw in csv.reader(stream):
            if len(raw) not in (15, 16):
                raise ValueError(f"{path}: expected 15 or 16 columns, found {len(raw)}")
            rows.append(SourceForm(raw[0], raw[2], raw[3], raw[10], raw[11], raw[14], raw[7]))
    return rows


def comparison_form(value: str) -> str:
    """Loose comparison spelling used only after provenance/concept gating."""
    value = unicodedata.normalize("NFD", value.casefold())
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    value = value.replace("tɕ", "c").replace("dʑ", "j").replace("ts", "c")
    value = value.translate(str.maketrans({
        "ʰ": "h", "ː": "", "_": "", "-": "", " ": "", "ʈ": "t", "ɖ": "d",
        "ʂ": "s", "ʃ": "s", "ś": "s", "ṣ": "s", "ɕ": "s", "ʦ": "c",
        "ʧ": "c", "č": "c", "ć": "c", "ʤ": "j",
        "ʐ": "r", "ʒ": "r", "ŋ": "n", "ṅ": "n", "ɰ": "g", "χ": "q",
    }))
    return "".join(ch for ch in value if ch.isalpha())


def similarity(left: str, right: str) -> float:
    a, b = comparison_form(left), comparison_form(right)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _safe_set_id(prefix: str, key: str) -> str:
    tail = re.sub(r"[^a-z0-9]+", "-", key.casefold()).strip("-")
    return f"{prefix}-{tail}"


def is_yasin(row: SourceForm) -> bool:
    """Berger's Yasin forms carry the code of their dialect; older files called it a language."""
    return row.language == "Werch" or any(
        tag.startswith("dialect:Bur:Berger-YS:") for tag in row.tags.split()
    )


def discover_berger_sets(
    rows: Sequence[SourceForm], comparisons: dict[str, str] | None = None
) -> list[dict[str, str]]:
    """Accept Berger's explicit Hunza/Yasin lexical correspondences.

    Rows linked to a CDIAL etymon, loans and derived words must be left out of ``rows``: the
    first two are not inherited merely because two dialects share them, and a derived word
    already hangs on its base. ``comparisons`` holds what Berger says of a word's relations
    outside Burushaski; the set quotes it, because a word that Shina has too may be a loan.
    """
    by_key = {row.key: row for row in rows if row.key}
    children: dict[str, list[SourceForm]] = defaultdict(list)
    for row in rows:
        parent = by_key.get(row.parent_key)
        if parent and is_yasin(row) and not is_yasin(parent):
            children[parent.key].append(row)

    out = []
    for parent_key, variants in sorted(children.items()):
        parent = by_key[parent_key]
        keys = list(dict.fromkeys(member.key for member in [parent, *variants]))
        note = BLANK_NOTE + BERGER_NOTE
        compared = (comparisons or {}).get(parent.key, "")
        if re.match(r"(?:Shina|Khowar|Wakhi|Balti|Tibetan|Turkic|Urdu|Persian|Arabic|Kashmiri)\b", compared):
            note += LOAN_NOTE.format(compared)
        out.append({
            "Set_ID": _safe_set_id("berger", parent.key),
            "Proto_Form": "",
            "Gloss": parent.gloss,
            "Evidence_Keys": "|".join(keys),
            "Method": BERGER_METHOD,
            "Status": "accepted",
            "Notes": note,
        })
    return out


def berger_sets(paths: Sequence[Path] = (BERGER, BERGER_HAND)) -> list[dict[str, str]]:
    """The Hunza/Yasin sets of Berger's dictionary as the two source files have it now."""
    rows, comparisons = [], {}
    for path in paths:
        rows += read_rich_rows(path)
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                # Only words without a Turner number, a base or a loan tag are eligible.
                if not row[1] and not row[13] and "loanword" not in row[14].split():
                    comparisons[row[10]] = row[9]
    return discover_berger_sets([row for row in rows if row.key in comparisons], comparisons)


def primary_gloss(value: str) -> str:
    """A strict English first-sense key for cross-source dictionary matching."""
    value = re.sub(r"\([^)]*\)", "", value.casefold())
    value = re.split(r"[,;/]", value, maxsplit=1)[0]
    return re.sub(r"[^a-z]+", " ", value).strip()


def write_catalog(rows: Iterable[dict[str, str]], path: Path = CATALOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_catalog(path: Path = CATALOG) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["Status"].casefold() in ACCEPTED]


def apply_catalog(
    rows: list[list[str]], source_id_by_key: dict[str, str], catalog: Sequence[dict[str, str]]
) -> tuple[list[list[str]], list[tuple[str, str]]]:
    """Create proto nodes and re-home evidence rows as their reflexes.

    A set with an accepted form whose entry ``burushaski_comparisons.project_claims`` makes is left to that function.
    """
    by_id = {row[0]: row for row in rows}
    claimed: dict[str, str] = {}
    proto_rows: list[list[str]] = []
    proto_source_keys: list[tuple[str, str]] = []
    for item in catalog:
        set_id, own_form = item["Set_ID"], item.get("Proto_Form", "")
        if set_id.startswith(COMPARISON_PREFIX):
            continue
        if own_form and not item.get("Source"):
            raise ValueError(
                f"Proto-Burushaski {set_id}: Proto_Form must be blank here; an accepted form "
                "comes from data/reconstructions/burushaski.csv"
            )
        proto_id = ENTRY_PREFIX + set_id
        keys = [key for key in item["Evidence_Keys"].split("|") if key]
        evidence_ids = [source_id_by_key.get(key, "") for key in keys]
        missing = [key for key, form_id in zip(keys, evidence_ids) if not form_id]
        if missing:
            raise ValueError(f"Proto-Burushaski {set_id}: unknown evidence keys {missing}")
        language = item.get("Language_ID") or "PBr"
        # Where Hunza and Nager say the same, Berger has one word for both, and it is evidence enough for their ancestor.
        dialects = {tag for form_id in evidence_ids for tag in by_id[form_id][9].split() if tag.startswith("dialect:")}
        if len(set(evidence_ids)) < 2 and not (language == HUNZA_NAGER and len(dialects) > 1):
            raise ValueError(f"Proto-Burushaski {set_id}: fewer than two distinct evidence forms")
        for key, form_id in zip(keys, evidence_ids):
            previous = claimed.setdefault(form_id, set_id)
            if previous != set_id:
                raise ValueError(f"Burushaski form {key} occurs in both {previous} and {set_id}")
            child = by_id[form_id]
            if child[13] not in {"local", "variant"}:
                raise ValueError(
                    f"Proto-Burushaski {set_id}: {key} already has {child[13]} origin {child[11]}"
                )
            child[11], child[13], child[15], child[16] = proto_id, "reflex", "", ""

        proto = [
            proto_id, language, own_form, item["Gloss"], "", "", own_form,
            "", "", item.get("Tags") or "uncertain", item.get("Source", ""), "", item["Notes"],
            "", "", "", "",
        ]
        proto_rows.append(proto)
        proto_source_keys.append((proto_id, "proto-burushaski:" + set_id))
    return proto_rows, proto_source_keys


def derivations(
    catalog: Sequence[dict[str, str]], source_id_by_key: dict[str, str], pairs: Sequence[tuple[str, str]]
) -> tuple[list[tuple[str, str]], set[str]]:
    """Carry Berger's derivations over to the entries of the sets.

    ``pairs`` names the base of each derived word. A derived word has a set only where its own form
    was accepted. That entry is then derived from the entry of the base, if the base has one. Returns
    these pairs, and the words themselves: each is the reflex of its entry and stays derived from its
    base, which is no other hypothesis about its origin.
    """
    entry_of = {
        source_id_by_key[key]: ENTRY_PREFIX + item["Set_ID"]
        for item in catalog for key in item["Evidence_Keys"].split("|") if key
    }
    derived = [(word, base) for word, base in pairs if word in entry_of]
    return (
        [(entry_of[word], entry_of[base]) for word, base in derived if base in entry_of],
        {word for word, _ in derived},
    )
