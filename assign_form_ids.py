#!/usr/bin/env python3
"""Assign durable, content-independent public IDs to form nodes.

The legacy importer numbers reflexes from file order and etymon-local counters.  Those IDs change
when files are inserted, records are reordered, or a form is assigned to a different etymon.  This
post-unification pass gives every form an opaque ``f_…`` ID and rewrites the completed graph
atomically, except where the entry has a native CDIAL or DEDR identifier.  Those dictionary IDs
remain unchanged because they are stable source identifiers and useful citations.

Identity lives in ``data/form-identities.csv``.  A fingerprint is only a reconciliation aid: it is
computed from source transcription and provenance, never used again as the identity once a form
has entered the registry.  Consequently profile/normalisation changes do not change IDs.  When a
source supplies no immutable record key, a simultaneous source-text edit and row reorder may need
manual registry reconciliation; the script refuses ambiguous matches rather than silently moving
an ID to another form.

Run after ``unify_cldf.py`` and before ``concepts.py``.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import cognate_sets
import etymology_assignments as overlay
import section_addresses
from edges_build import validate_edge_dicts
from form_note_policy import apply_form_note_policy, unfounded_tags
from gloss_policy import public_gloss


ROOT = Path(__file__).resolve().parent
FORMS = ROOT / "cldf/forms.csv"
REGISTRY = ROOT / "data/form-identities.csv"
# Addresses that lead to a word which has another ID today: those of the site before August 2026, IDs
# that another word has absorbed, and the names of entries in their source files.
ADDRESSES = ROOT / "cldf/old-addresses.csv"
# Words whose source spelling was corrected (Form_ID, the new Original, Reason): they keep their ID.
RESPELLINGS = [ROOT / folder / "form-respellings.csv" for folder in ("data", "data/dedr", "data/other")]
# Curated etymology decisions live in per-source sidecars (see etymology_assignments.py); a single
# overlay file is still accepted through --assignments for tests and one-off tools.
SOURCE_KEYS = ROOT / "cldf/form-source-keys.csv"
GRAPH_FILE_COLUMNS = {
    "edges.csv": ("Child_ID", "Parent_ID"),
    # build intermediate; present only under `unify_cldf.py --legacy-cols` (else a no-op)
    "derivation.csv": ("Child_ID", "Parent_ID"),
    "forms-legacy.csv": ("ID", "Origin_ID", "Redirect", "Variant_Of", "Borrowed_From"),
    "merges.csv": ("Addendum_ID", "Main_ID"),
    # Optional structured source-prose sidecar consumed by jambu-static's DB builder.
    "entry-texts.csv": ("Form_ID",),
    # Records which evidence row supplied each DEDR display head. Keep the pointer durable even
    # when its source form receives an opaque public ID in this pass.
    "pdr-headword-audit.csv": ("Source_Form_ID",),
    # Article-level cross-family links normally retain native DEDR/CDIAL IDs, but keeping them in
    # the generic rewrite map makes the sidecar safe if either endpoint is ever canonicalized.
    "comparisons.csv": ("Entry_ID", "Compared_Entry_ID"),
    # These are normally regenerated later in the pipeline. Rewriting them too keeps a checkout
    # internally consistent immediately after the one-time ID migration.
    "form_concepts.csv": ("Form_ID",),
}

REGISTRY_FIELDS = [
    "Form_ID", "Legacy_ID", "Source_Key", "Fingerprint", "Source", "Language_ID", "Original",
    "Gloss", "Status",
]
ASSIGNMENT_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
EDGES_FIELDS = ["Child_ID", "Parent_ID", "Kind", "Rank", "Pos", "Source", "Note"]


def normalized(value: str) -> str:
    return " ".join((value or "").strip().split())


def source_identity(value: str) -> str:
    """Citation locators are mutable metadata, not part of a form's identity."""
    bare = re.sub(r"\[[^\]]*\]", "", value or "")
    return ";".join(sorted(filter(None, (normalized(item) for item in bare.split(";")))))


def primary_source(value: str) -> str:
    """The dictionary or survey a row comes from; supporting citations may be added later."""
    return normalized(re.sub(r"\[[^\]]*\]", "", (value or "").split(";", 1)[0]))


def fingerprint(row: dict[str, str], source_key: str = "") -> str:
    """Fingerprint raw-ish provenance, deliberately excluding generated transcription and graph."""
    if source_key:
        return hashlib.blake2b(
            ("jambu-source-key-v1\x1f" + source_key).encode("utf-8"), digest_size=16
        ).hexdigest()
    identity = "\x1f".join(
        (
            source_identity(row.get("Source", "")),
            normalized(row.get("Language_ID", "")),
            normalized(row.get("Original", "") or row.get("Form", "")),
            normalized(row.get("Gloss", "")),
            normalized(row.get("Native", "")),
        )
    )
    return hashlib.blake2b(identity.encode("utf-8"), digest_size=16).hexdigest()


def mint_id(fp: str, discriminator: str, used: set[str]) -> str:
    nonce = 0
    while True:
        seed = f"jambu-form-v1\x1f{fp}\x1f{discriminator}\x1f{nonce}".encode()
        # 64 bits gives a ~1 in 7.4 billion birthday-collision chance at 370k forms; the explicit
        # used-set check makes a collision harmless while keeping URLs substantially shorter.
        token = base64.b32encode(hashlib.blake2b(seed, digest_size=8).digest()).decode()
        candidate = "f_" + token.rstrip("=").lower()
        if candidate not in used:
            return candidate
        nonce += 1


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        return [], []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_rows(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# DEDR numbers a few supplementary entries with a letter: d583A, d4896(a). Same shape as
# ``unify_cldf.DEDR_PARAMETER_ID``.
DEDR_ENTRY_ID = re.compile(r"d\d+(?:[A-Za-z]|\([a-z]\))?")
# The words below a numbered entry have its number in their positional ID (d12-3, da5-1, dbia7-2),
# all others that of their file.
ENTRY_LAYER = re.compile(r"[a-z]+\d+(?:[A-Za-z]|\([a-z]\))?")


def has_dictionary_entry_id(row: dict[str, str]) -> bool:
    """Keep only native CDIAL and DEDR entry identifiers, and those of Jambu's own sets, as public IDs."""
    form_id = row.get("ID", "")
    language_id = row.get("Language_ID", "")
    sources = {part.strip() for part in row.get("Source", "").split(";")}
    is_cdial = language_id == "Indo-Aryan" and (
        bool(re.fullmatch(r"\d+[a-z]?", form_id))
        or (row.get("Status") == "entry" and "CDIAL" in sources)
    )
    is_dedr = language_id == "PDr" and bool(DEDR_ENTRY_ID.fullmatch(form_id))
    return is_cdial or is_dedr or bool(cognate_sets.NUMBER.fullmatch(form_id))


def legacy_position(legacy_id: str) -> tuple[str, int] | None:
    """Split a positional legacy ID such as ``0-137060`` into its layer and row index.

    The second answers of survey cells (``44-8314.2``) are a layer of their own (``44.2``), so that the answers of
    one cell, which share its spelling and can share its meaning, are never taken for each other.
    """
    layer, sep, index = (legacy_id or "").rpartition("-")
    index, dot, answer = index.partition(".")
    if not sep or not index.isdigit() or (dot and not answer.isdigit()):
        return None
    return layer + dot + answer, int(index)


def nearest_legacy_position(
    old_id: str, candidates: list[dict[str, str]], max_distance: int | None = None
) -> dict[str, str] | None:
    """Among same-fingerprint registry rows, the one whose legacy position lies closest."""
    position = legacy_position(old_id)
    if position is None:
        return None
    ranked = []
    for candidate in candidates:
        candidate_position = legacy_position(candidate.get("Legacy_ID", ""))
        if candidate_position and candidate_position[0] == position[0]:
            ranked.append((abs(candidate_position[1] - position[1]), candidate.get("Status") != "active", candidate))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[:2])
    # only decide when the nearest is unambiguous; an active identity outranks a retired
    # tombstone left at the same position by an earlier build
    if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2]:
        return None
    if max_distance is not None and ranked[0][0] > max_distance:
        return None
    return ranked[0][2]


def folded_node_split(registry_row: dict[str, str], row: dict[str, str]) -> bool:
    """True when ``row`` is (one of) the source record(s) behind ``registry_row``: same
    provenance and language, and its source form is the registry Original or one of the
    ``; ``-joined Originals of a node make_cldf folded from several survey sites."""
    original = row.get("Original", "") or row.get("Form", "")
    registry_sources = set(source_identity(registry_row.get("Source", "")).split(";"))
    row_sources = set(source_identity(row.get("Source", "")).split(";"))
    registry_parts = set(registry_row.get("Original", "").split("; "))
    row_parts = set(original.split("; "))
    if registry_row.get("Language_ID") != row.get("Language_ID", ""):
        return False
    # the node split: this row is one of the sites the registry node had folded
    if row_parts <= registry_parts and row_sources <= registry_sources:
        return True
    # the node grew: the registry record (folded or not) is now inside this row
    return registry_parts <= row_parts and registry_sources <= row_sources


def new_aliases(mapping: dict[str, str], old_aliases: dict[str, str]) -> dict[str, str]:
    """The addresses this build adds. A published positional address keeps naming its word.

    Adding one row to CDIAL moves every later row to a position that was the address of another
    word, so the new position of a row is recorded only where the old address names no live word.
    """
    live = set(mapping.values())
    return {
        old: new for old, new in mapping.items()
        if old != new and not (legacy_position(old) and old_aliases.get(old) in live)
    }


def lead_to_living_words(addresses: dict[str, str], active_ids: set[str]) -> None:
    """Let an address that led to a word which has gone into another one name the word of today.

    Each build records where its own retired words went. Without this, an address that an earlier build
    recorded would keep the ID of a word that is none any more.
    """
    for old in addresses:
        word, passed = addresses[old], {old}
        while word not in active_ids and word in addresses and word not in passed:
            passed.add(word)
            word = addresses[word]
        if word in active_ids:
            addresses[old] = word


def settle_unchanged_records(
    forms: list[dict[str, str]], registry: list[dict[str, str]], source_keys: dict[str, str],
    settled: dict[str, dict[str, str]],
) -> dict[str, str]:
    """Fingerprints of the generated rows. The records that did not change get their identities in ``settled``.

    A row added to or removed from a parser's output shifts every position below it, so a
    position can name a neighbouring homograph (CDIAL M. vās 'scent' and vās 'restingplace').
    Equal words of several villages are told apart by the item of the survey that each cites and by their number in it.
    Where a fingerprint then has as many generated rows as active identities, file order pairs them.
    These identities are settled first and no other row may take them.
    """
    fingerprints: dict[str, str] = {}
    rows_by_fp: dict[str, list[tuple[str, tuple[str, str]]]] = defaultdict(list)
    identities_by_fp: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in forms:
        if has_dictionary_entry_id(row):
            continue
        source_key = source_keys.get(row["ID"], "")
        fp = fingerprints[row["ID"]] = fingerprint(row, source_key)
        if not source_key and row["ID"] not in settled:
            rows_by_fp[fp].append((row["ID"], place_in_source(row, "ID")))
    taken = {identity["Form_ID"] for identity in settled.values()}
    for row in registry:
        if (
            row.get("Status") == "active" and row.get("Fingerprint") and not row.get("Source_Key")
            and row["Form_ID"] not in taken
        ):
            identities_by_fp[row["Fingerprint"]].append(row)

    for fp, cited_rows in rows_by_fp.items():
        records = identities_by_fp.get(fp, [])
        if len(records) > 1 or len(cited_rows) > 1:
            places = Counter(place for _, place in cited_rows)
            old_places = Counter(place_in_source(record, "Legacy_ID") for record in records)
            in_place = {
                place: record for record in records
                if "[" in (place := place_in_source(record, "Legacy_ID"))[0] and old_places[place] == places[place] == 1
            }
            settled.update((old_id, in_place[place]) for old_id, place in cited_rows if place in in_place)
            cited_rows = [(old_id, place) for old_id, place in cited_rows if place not in in_place]
            records = [record for record in records if place_in_source(record, "Legacy_ID") not in in_place]
        rows = [(legacy_position(old_id), old_id) for old_id, _ in cited_rows]
        identities = [(legacy_position(record.get("Legacy_ID", "")), record) for record in records]
        if not identities or None in dict(rows) or any(position is None for position, _ in identities):
            continue
        layers = Counter(layer for (layer, _), _ in rows)
        old_layers = Counter(layer for (layer, _), _ in identities)
        # A word can stand in two numbered entries. When the gloss of the one is corrected and then
        # equals that of the other (Konda iyoṇḍ in DEDR 410 and 5153), the other keeps its identity.
        unchanged = layers if layers == old_layers else {
            layer for layer, count in layers.items()
            if ENTRY_LAYER.fullmatch(layer) and old_layers[layer] == count
        }
        for (_, old_id), (_, identity) in zip(
            sorted((item for item in rows if item[0][0] in unchanged), key=lambda item: item[0]),
            sorted((item for item in identities if item[0][0] in unchanged), key=lambda item: item[0]),
        ):
            settled[old_id] = identity
    return fingerprints


def settle_shared_keys(
    forms: list[dict[str, str]], registry: list[dict[str, str]], source_keys: dict[str, str],
    settled: dict[str, dict[str, str]],
) -> None:
    """Tell words that share one key of their source apart by spelling and meaning. Their identities go into ``settled``.

    A dictionary can number the homonyms of one article (Bashir's Khowar baṣ² 'should' and baṣ³ 'place in a river').
    Their key does not say which one a row is, and when rows above them come or go, the old position of the one
    is the position of the other. A word with a corrected meaning is known by its spelling, and a respelled one by
    its meaning.
    """
    def spelling(record: dict[str, str]) -> str:
        return normalized(record.get("Original", "") or record.get("Form", ""))

    def meaning(record: dict[str, str]) -> str:
        return normalized(record.get("Gloss", ""))

    rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in forms:
        if (key := source_keys.get(row["ID"])) and row["ID"] not in settled and not has_dictionary_entry_id(row):
            rows[key].append(row)
    taken = {identity["Form_ID"] for identity in settled.values()}
    identities: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in registry:
        if record.get("Source_Key") in rows and record.get("Status") == "active" and record["Form_ID"] not in taken:
            identities[record["Source_Key"]].append(record)
    for key, records in identities.items():
        if len(records) == len(rows[key]) == 1:
            continue
        for word in (lambda record: (spelling(record), meaning(record)), spelling, meaning):
            pairs: dict = defaultdict(lambda: ([], []))
            for row in rows[key]:
                if row["ID"] not in settled:
                    pairs[word(row)][0].append(row["ID"])
            for record in records:
                if record["Form_ID"] not in taken:
                    pairs[word(record)][1].append(record)
            for old_ids, same in pairs.values():
                if len(old_ids) == len(same) == 1:
                    settled[old_ids[0]] = same[0]
                    taken.add(same[0]["Form_ID"])


def place_in_source(record: dict[str, str], id_column: str) -> tuple[str, str]:
    """What a record cites, and its number among the answers of one cell ("44-5765.2" is the second)."""
    return normalized(record.get("Source", "")), record.get(id_column, "").rpartition("-")[2].partition(".")[2]


def settle_cited_records(
    forms: list[dict[str, str]], registry: list[dict[str, str]], respellings: list[dict[str, str]]
) -> dict[str, dict[str, str]]:
    """The words of the reviewed respelling list that are named by their place in the book.

    A survey gives the same word for many villages, so its spelling and meaning do not tell which one a line is about.
    The line cites the village and item where the word stands now (``Source``) and the cell as it is spelled there.
    ``Answer`` is 2, 3 … for the later answers of a cell that holds several.
    """
    by_form_id = {row["Form_ID"]: row for row in registry if row.get("Status") == "active"}
    wanted: dict[tuple[str, str, str], dict[str, str]] = {}
    for line in respellings:
        identity = by_form_id.get(line["Form_ID"])
        place = (normalized(line["Source"]), normalized(line.get("Answer", "")), normalized(line["Original"]))
        if identity:
            if place in wanted:
                raise ValueError(f"two respelled forms name one place: {place}")
            wanted[place] = identity
    settled: dict[str, dict[str, str]] = {}
    if wanted:
        for row in forms:
            cell = normalized(row.get("Original", "") or row.get("Form", ""))
            identity = wanted.get((*place_in_source(row, "ID"), cell))
            if identity and identity["Language_ID"] == row.get("Language_ID", ""):
                settled[row["ID"]] = identity
    found = Counter(identity["Form_ID"] for identity in settled.values())
    for place, identity in wanted.items():
        # Once the registry has the word at this place, a later correction may move or respell it again.
        before = (*place_in_source(identity, "Legacy_ID"), normalized(identity["Original"]))
        rows = found[identity["Form_ID"]]
        if rows > 1 or not rows and place != before:
            raise ValueError(f"respelled form {identity['Form_ID']} matches {rows} generated rows: {place}")
    return settled


def settle_respelled_records(
    forms: list[dict[str, str]], registry: list[dict[str, str]], respellings: list[dict[str, str]],
    settled: dict[str, dict[str, str]],
) -> None:
    """Give each word on the reviewed respelling list its old identity under its new spelling.

    A word that was stored under the wrong language, or with the wrong meaning as well, has the right one in the
    column ``Language_ID`` or ``Gloss``; a blank there means that it stays. The word of a numbered entry is looked
    for in that entry, whatever its meaning is now. Equal words, such as one form in several dialects or entries,
    pair in file order. Where other records had the spelling before, the old positions tell which are meant.
    """
    by_form_id = {row["Form_ID"]: row for row in registry}
    pending: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for respelling in respellings:
        identity = by_form_id.get(respelling["Form_ID"])
        if not identity or identity.get("Status") != "active":
            continue
        language, spelling, gloss = (
            normalized(respelling.get(column) or identity[column]) for column in ("Language_ID", "Original", "Gloss")
        )
        # Nothing is left to do once the registry holds the new spelling and language.
        if (language, spelling) == (normalized(identity["Language_ID"]), normalized(identity["Original"])):
            continue
        entry = (legacy_position(identity.get("Legacy_ID", "")) or ("",))[0]
        place = ("entry", entry) if ENTRY_LAYER.fullmatch(entry) else ("meaning", gloss)
        pending[(primary_source(identity["Source"]), language, spelling, *place)].append(identity)
    if not pending:
        return
    wanted = {key[:3] for key in pending}
    rows: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for row in forms:
        word = (
            primary_source(row.get("Source", "")), normalized(row.get("Language_ID", "")),
            normalized(row.get("Original", "") or row.get("Form", "")),
        )
        if word in wanted and row["ID"] not in settled:
            rows[(*word, "meaning", normalized(row.get("Gloss", "")))].append(row["ID"])
            rows[(*word, "entry", (legacy_position(row["ID"]) or ("",))[0])].append(row["ID"])
    file_order = lambda legacy_id: legacy_position(legacy_id) or ("", 0)
    answer_number = lambda legacy_id: legacy_id.rpartition("-")[2].partition(".")[2]
    for key, identities in pending.items():
        found = sorted(rows[key], key=file_order)
        old_places = {identity["Legacy_ID"] for identity in identities}
        # A cell with two answers has both of them under its spelling, and each keeps its own identity.
        answers = {answer_number(place) for place in old_places}
        found = [row_id for row_id in found if answer_number(row_id) in answers]
        if len(found) > len(identities) and old_places <= set(found):
            # Other villages of the language had this spelling before. The words still stand at their old positions.
            found = [row_id for row_id in found if row_id in old_places]
        # An entry can hold the word once more than before, but a meaning that several words share names none of them.
        if len(found) < len(identities) or (key[3] == "meaning" and len(found) > len(identities)):
            names = ", ".join(identity["Form_ID"] for identity in identities)
            raise ValueError(f"respelled form {names} matches {len(found)} generated rows: {key}")
        for old_id, identity in zip(found, sorted(identities, key=lambda row: file_order(row["Legacy_ID"]))):
            settled[old_id] = identity


def places_in_book(record: dict[str, str]) -> set[str]:
    """The pages, villages or sentences that a record cites: ``census[p. 5]`` of ``census[p. 5];DEDR``."""
    return {citation for citation in map(normalized, record.get("Source", "").split(";")) if "[" in citation}


def folded_into(lost: dict[str, str], row: dict[str, str]) -> tuple[bool, bool, bool]:
    """Whether a row cites what a lost record cites, has its meaning, and stands in the same entry or file."""
    places = places_in_book(lost)
    meanings = {normalized(row.get("Gloss", "")), *map(normalized, row.get("Gloss", "").split("; "))}
    here, there = legacy_position(row["ID"]), legacy_position(lost.get("Legacy_ID", ""))
    return (
        bool(places) and places <= places_in_book(row),
        normalized(lost.get("Gloss", "")) in meanings,
        bool(here and there and here[0] == there[0]),
    )


def assign_ids(
    forms: list[dict[str, str]], registry: list[dict[str, str]], source_keys: dict[str, str] | None = None,
    respellings: list[dict[str, str]] | None = None,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    source_keys = source_keys or {}
    by_form_id = {row["Form_ID"]: row for row in registry if row.get("Form_ID")}
    # A retired tombstone can legitimately retain a positional legacy ID that was later reused.
    # Prefer the active identity regardless of CSV sort order; otherwise a retired row can steal
    # the lookup and cause curated assignments to appear to reference a missing form.
    by_legacy: dict[str, dict[str, str]] = {}
    for row in registry:
        legacy_id = row.get("Legacy_ID", "")
        if legacy_id and (
            legacy_id not in by_legacy or row.get("Status") == "active"
        ):
            by_legacy[legacy_id] = row
    by_fp: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_source_key: dict[str, list[dict[str, str]]] = defaultdict(list)
    # provenance + language + source form, without the gloss: the durable identity of a record
    # whose gloss was corrected and whose generated position moved
    by_record: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in registry:
        if row.get("Source_Key"):
            by_source_key[row["Source_Key"]].append(row)
        if row.get("Fingerprint"):
            by_fp[row["Fingerprint"]].append(row)
        by_record[(
            primary_source(row.get("Source", "")), normalized(row.get("Language_ID", "")),
            normalized(row.get("Original", "")),
        )].append(row)

    used = set(by_form_id)
    claimed: set[str] = set()
    mapping: dict[str, str] = {}
    snapshots: dict[str, dict[str, str]] = {}
    cited = [line for line in respellings or [] if line.get("Source")]
    settled = settle_cited_records(forms, registry, cited)
    fingerprints = settle_unchanged_records(forms, registry, source_keys, settled)
    settle_respelled_records(forms, registry, [line for line in respellings or [] if not line.get("Source")], settled)
    settle_shared_keys(forms, registry, source_keys, settled)
    reserved = {identity["Form_ID"] for identity in settled.values()}
    # The identity of a record that still stands at its old position is that record's own. A new
    # row with the same word must not take it (Pfeiffer's *cīr is given for d493 and for d2625,
    # and becomes a row below d493 only when another form heads that entry).
    in_place = {
        by_legacy[old_id]["Form_ID"] for old_id, fp in fingerprints.items()
        if old_id in by_legacy and by_legacy[old_id].get("Status") == "active"
        and by_legacy[old_id].get("Fingerprint") == fp
    }
    kept = reserved | in_place
    keys_in_use = set(source_keys.values())

    for row in forms:
        old_id = row["ID"]
        if has_dictionary_entry_id(row):
            continue
        source_key = source_keys.get(old_id, "")
        fp = fingerprints[old_id]
        match = by_form_id.get(old_id) or settled.get(old_id)
        legacy_match = by_legacy.get(old_id)
        if legacy_match and not match and legacy_match["Form_ID"] in reserved:
            legacy_match = None
        if legacy_match and not source_key and legacy_match.get("Source_Key") in keys_in_use:
            # The record that this position named has a key and is still in the build. A new word
            # of an entry can come to stand there and cite one of the same books (DEDR's Kannada
            # āca in entry 343, above the same word of KEED, whose article cites the entry).
            legacy_match = None
        if legacy_match and legacy_match["Form_ID"] in claimed:
            # An identity an earlier row already took cannot identify this one. When a row above
            # two same-fingerprint nodes (one form and gloss attested in two dialects) is removed,
            # the second node's old position names the first node's identity; it must fall through
            # to the nearest-position match below instead of being minted afresh.
            legacy_match = None
        if not match and source_key:
            # Some historical snapshots gained keys without updating their old
            # content fingerprint. The immutable key still identifies the row.
            candidates = [candidate for candidate in by_source_key.get(source_key, [])
                          if candidate["Form_ID"] not in claimed and candidate["Form_ID"] not in reserved]
            active_candidates = [candidate for candidate in candidates if candidate.get("Status") == "active"]
            candidates = active_candidates or candidates
            if len(candidates) == 1:
                match = candidates[0]
        if not match and legacy_match and legacy_match.get("Fingerprint") == fp:
            match = legacy_match
        if (
            not match and not source_key and legacy_match
            and legacy_match.get("Status") == "active"
            and ("; " in legacy_match.get("Original", "") or ";" in row.get("Source", ""))
            and folded_node_split(legacy_match, row)
        ):
            # A node that make_cldf had folded from several survey sites carries their
            # Originals joined by "; ". When a transcription change stops those sites from
            # sharing a display form, the site at the old position keeps the public ID and
            # the others are minted afresh; this must beat the fingerprint fallback, which
            # would otherwise revive the tombstone the fold had retired.
            match = legacy_match
        if not match and not source_key:
            # The same source record at the nearest generated position keeps its public ID
            # even when its gloss changed (a parser now fills it), it gained supporting
            # citations, and rows above it were removed. Prefer this over a fingerprint match,
            # which could otherwise revive a retired tombstone from an earlier gloss.
            record_key = (
                primary_source(row.get("Source", "")), normalized(row.get("Language_ID", "")),
                normalized(row.get("Original", "") or row.get("Form", "")),
            )
            candidates = [candidate for candidate in by_record.get(record_key, [])
                          if candidate["Form_ID"] not in claimed and candidate["Form_ID"] not in kept]
            active = [candidate for candidate in candidates if candidate.get("Status") == "active"]
            # An unchanged gloss names the record more surely than its position does.
            active = [candidate for candidate in active if candidate.get("Fingerprint") == fp] or active
            if active:
                match = nearest_legacy_position(old_id, active, max_distance=5000)
        if not match:
            candidates = [candidate for candidate in by_fp.get(fp, [])
                          if candidate["Form_ID"] not in claimed and candidate["Form_ID"] not in kept]
            if len(candidates) == 1:
                match = candidates[0]
            elif len(candidates) > 1:
                # Homographs with the same gloss in different articles (CDIAL H. saṛak 'road' under
                # 12269 and 13577) share a fingerprint. When rows above them were removed, their
                # positional legacy IDs no longer match exactly, but the nearest legacy position
                # still identifies each record; minting new IDs here would orphan curated
                # etymologies that reference the old ones.
                match = nearest_legacy_position(old_id, candidates)
        if not match and source_key:
            # A source may gain immutable record keys after it has already shipped with
            # provenance-based identities.  Preserve the existing public ID when the old
            # fingerprint identifies exactly one unclaimed registry row; the snapshot written
            # below upgrades that identity to the source key.  Never guess among duplicate
            # legacy attestations (for example, identical forms at multiple survey sites).
            legacy_fp = fingerprint(row)
            candidates = [
                candidate
                for candidate in by_fp.get(legacy_fp, [])
                if candidate["Form_ID"] not in claimed and candidate["Form_ID"] not in reserved
            ]
            if len(candidates) == 1:
                match = candidates[0]
        if not match and legacy_match:
            # This preserves a corrected source row when its old generated position did not move.
            registry_source_key = legacy_match.get("Source_Key", "")
            if source_key and registry_source_key:
                # Once both records have immutable keys, a reused positional ID must never
                # capture a neighbouring homograph after rows are inserted or reordered.
                same_source_record = registry_source_key == source_key
            else:
                # Older sources without immutable keys still need editorial corrections to a
                # gloss to preserve their public ID when provenance, language and source form
                # identify the same record at the same legacy position.
                same_source_record = folded_node_split(legacy_match, row)
            if same_source_record:
                match = legacy_match

        if match:
            form_id = match["Form_ID"]
            if form_id in claimed:
                match = None
        if not match:
            form_id = mint_id(fp, old_id, used)
            used.add(form_id)

        claimed.add(form_id)
        mapping[old_id] = form_id
        snapshots[form_id] = {
            "Form_ID": form_id,
            "Legacy_ID": old_id if not old_id.startswith("f_") else by_form_id.get(old_id, {}).get("Legacy_ID", ""),
            "Source_Key": source_key or (match.get("Source_Key", "") if match else ""),
            "Fingerprint": fp,
            "Source": row.get("Source", ""),
            "Language_ID": row.get("Language_ID", ""),
            "Original": row.get("Original", "") or row.get("Form", ""),
            "Gloss": row.get("Gloss", ""),
            "Status": "active",
        }

    # The reverse of a split: a transcription change can make make_cldf fold survey sites that
    # used to be separate nodes into one ("; "-joined Originals). The sites that lost their own
    # node are aliased to the survivor so their curated etymologies follow them. Many villages can
    # have one word, and a source that folds by meaning keeps one row for each meaning of it, so of
    # several rows the one that cites the place of the lost record is its survivor, or else the one
    # with its meaning.
    by_site: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for candidate in registry:
        if candidate.get("Status") == "active" and candidate["Form_ID"] not in claimed:
            for part in candidate.get("Original", "").split("; "):
                by_site[(normalized(candidate.get("Language_ID", "")), normalized(part))].append(candidate)
    survivors: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in forms:
        original = row.get("Original", "") or row.get("Form", "")
        if has_dictionary_entry_id(row) or row["ID"] not in mapping:
            continue
        folded = "; " in original or ";" in row.get("Source", "")
        sources = set(source_identity(row.get("Source", "")).split(";"))
        parts = {normalized(part) for part in original.split("; ")}
        for part in parts:
            for candidate in by_site.get((normalized(row.get("Language_ID", "")), part), []):
                # every site the old node carried is now inside this node, or both records cite one place in the book
                # and mean the same
                if (
                    {normalized(p) for p in candidate.get("Original", "").split("; ")} <= parts
                    and set(source_identity(candidate.get("Source", "")).split(";")) <= sources
                    and (folded or ("[" in row["Source"] and candidate["Source"] == row["Source"]
                                    and folded_into(candidate, row)[1]))
                ):
                    survivors[candidate["Form_ID"]][row["ID"]] = row
    for form_id, rows in survivors.items():
        lost = by_form_id[form_id]
        row = max(rows.values(), key=lambda row: folded_into(lost, row))
        # another dictionary's homograph in another entry holds neither
        if any(folded_into(lost, row)):
            mapping[form_id] = mapping[row["ID"]]
            claimed.add(form_id)

    # A parser may stop storing one printed word several times, as CDIAL's did with loans that
    # several languages may have lent. The copies are aliased to the one that stays in their place.
    kept: dict[str, list[dict[str, str]]] = defaultdict(list)
    for old in registry:
        if old["Form_ID"] in snapshots and old.get("Fingerprint"):
            kept[old["Fingerprint"]].append(old)
    for old in registry:
        if old.get("Status") != "active" or old.get("Source_Key") or old["Form_ID"] in claimed:
            continue
        copy = nearest_legacy_position(
            old.get("Legacy_ID", ""), kept.get(old.get("Fingerprint", ""), []), max_distance=50
        )
        if copy:
            mapping[old["Form_ID"]] = copy["Form_ID"]

    for old in registry:
        if old.get("Form_ID") not in snapshots:
            tombstone = dict(old)
            tombstone["Status"] = "retired"
            snapshots[old["Form_ID"]] = tombstone
    return mapping, sorted(snapshots.values(), key=lambda row: row["Form_ID"])


def rewrite_graph_file(path: Path, columns: tuple[str, ...], mapping: dict[str, str]) -> None:
    fields, rows = read_rows(path)
    if not fields:
        return
    for row in rows:
        for column in columns:
            row[column] = mapping.get(row.get(column, ""), row.get(column, ""))
    write_rows(path, fields, rows)


ACCEPTED = overlay.ACCEPTED
REJECTED = {"rejected", "no"}
# Kinds of link that only name another attested word: the word that was lent, the main word of a
# variant, the base of a derivative, a part of a compound.
NAMES_A_WORD = {"borrowed", "variant", "derived", "component"}
# The notes of an accepted link explain it and stay in its file. Only one that begins so goes into the
# tables with it: it names the part of the word that goes back to the entry (ni in Khumi kɨnni 'sky').
COGNATE_PART = "cognate part: "


def note_in_tables(assignment: dict[str, str]) -> str:
    note = assignment.get("Notes", "")
    return note if note.startswith(COGNATE_PART) else ""


# A dictionary sub-entry is identified as ``<entry>-<n>`` (CDIAL 103-2 under
# etymon 103), which is exactly the shape of the positional pre-ID
# ``<file>-<row>`` that make_cldf mints for source rows. Those two namespaces
# overlap, and inserting one source file re-issues every later pre-ID, so a
# retired sub-entry id can be picked up by an unrelated row and then aliased to
# it. Following that alias silently moves a curated etymology onto a different
# word: Zargari ``pani`` 'water' once acquired CDIAL 103 ``aŋkapāli`` 'embrace'
# this way. An assignment that names a sub-entry of its own etymon can only
# ever have meant that sub-entry, so when the sub-entry is gone the assignment
# is stale and is dropped rather than redirected.
SUBENTRY_SUFFIX = re.compile(r"-\d+[a-z]*$")


def is_retired_subentry(assignment: dict[str, str], active_ids: set[str]) -> bool:
    form_id = (assignment.get("Form_ID") or "").strip()
    etymon_id = (assignment.get("Etymon_ID") or "").strip()
    if not form_id or not etymon_id or form_id in active_ids:
        return False
    remainder = form_id[len(etymon_id):]
    return form_id.startswith(etymon_id) and bool(SUBENTRY_SUFFIX.fullmatch(remainder))


def drop_stale_subentry_assignments(
    assignments: list[dict[str, str]], active_ids: set[str]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    kept, stale = [], []
    for assignment in assignments:
        (stale if is_retired_subentry(assignment, active_ids) else kept).append(assignment)
    return kept, stale


def drop_repeated_assignments(
    assignments: list[dict[str, str]], led_on: set[int]
) -> list[dict[str, str]]:
    """Keep a link once that two words had before they became one entry.

    ``led_on`` holds the places of the rows whose word or parent goes by another ID since. Such a row
    goes if the entry has the same link already, or if it made one of the two words a variant of the
    other.
    """
    def link(row: dict[str, str]) -> tuple[str, ...]:
        return tuple(row.get(column) or "" for column in ("Form_ID", "Etymon_ID", "Kind", "Rank", "Pos"))

    seen = {link(row) for place, row in enumerate(assignments) if place not in led_on}
    kept = []
    for place, row in enumerate(assignments):
        if place in led_on:
            if link(row) in seen or (row["Form_ID"] == row["Etymon_ID"] and row["Kind"] == "variant"):
                continue
            seen.add(link(row))
        kept.append(row)
    return kept


def migrate_assignment_schema(assignments: list[dict[str, str]]) -> None:
    """One-time upgrade of legacy overlay rows (Relation column, implicit rank 1)."""
    for row in assignments:
        if "Kind" not in row or not row.get("Kind"):
            row["Kind"] = (row.get("Relation") or "reflex").strip() or "reflex"
        if not row.get("Rank"):
            row["Rank"] = "1"


def validate_assignments(forms: list[dict[str, str]], assignments: list[dict[str, str]]) -> None:
    """Hard-fail before any file is mutated (same contract as the legacy overlay)."""
    assignments = overlay.in_force(assignments)
    by_id = {row["ID"]: row for row in forms}
    linkable = {row["ID"] for row in forms if row.get("Status") != "unlinked"}
    # A base can gain its ancestry in this overlay before a derivative uses it.
    # Resolve chains to existing linkable nodes without depending on CSV order;
    # an unassigned base or a cycle of unlinked nodes is still not a valid target.
    pending = [
        (a.get("Form_ID", "").strip(), a.get("Etymon_ID", "").strip(), a.get("Kind"))
        for a in assignments
        if a.get("Status", "accepted").strip().lower() in ACCEPTED
        and a.get("Rank", "1") == "1"
        and a.get("Kind") in {"reflex", "borrowed", "derived", "component"}
    ]
    # A loan only names the word that was lent, a variant its main word, a derivative its base, a
    # compound its parts. None of these needs an origin of its own to stand there, and importers link
    # such words the same way (Borrowed_From_Key, Variant_Of_Key, Derivation_Parent_Keys). One that
    # has a row here must be settled first. Only a reflex leads to an entry or a word with an origin.
    settled = by_id.keys() - {child for child, _, _ in pending}
    parents = defaultdict(set)
    for child, parent, kind in pending:
        parents[child].add((parent, kind))

    def may_lead_to(target: str, kind: str) -> bool:
        return target in linkable or (kind in NAMES_A_WORD and target in settled)

    while True:
        additions = {child for child, targets in parents.items()
                     if child in by_id and all(may_lead_to(*target) for target in targets)} - linkable
        if not additions:
            break
        linkable.update(additions)
    for assignment in assignments:
        status = assignment.get("Status", "accepted").strip().lower()
        if status not in ACCEPTED | REJECTED:
            raise ValueError(f"unsupported assignment status {status!r}")
        form_id = assignment.get("Form_ID", "").strip()
        etymon_id = assignment.get("Etymon_ID", "").strip()
        if form_id not in by_id:
            raise ValueError(f"etymology assignment references missing form {form_id}")
        if status in REJECTED:
            continue
        if not may_lead_to(etymon_id, assignment.get("Kind")):
            raise ValueError(f"etymology assignment for {form_id} references missing etymon {etymon_id}")
        if assignment.get("Kind") not in {"reflex", "borrowed", "variant", "derived", "component"}:
            raise ValueError(f"unsupported assignment kind {assignment.get('Kind')!r} for {form_id}")
        if not re.fullmatch(r"[1-9]\d*", assignment.get("Rank", "1")):
            raise ValueError(f"bad assignment rank {assignment.get('Rank')!r} for {form_id}")
        if status == "uncertain" and assignment.get("Rank", "1") != "1":
            raise ValueError(f"uncertain assignment for {form_id} is not rank 1; "
                             "a lower rank is a hypothesis already")
        pos = assignment.get("Pos", "")
        if assignment.get("Kind") == "component":
            if not re.fullmatch(r"[1-9]\d*", pos):
                raise ValueError(f"bad component position {pos!r} for {form_id}")
        elif pos:
            raise ValueError(f"position on non-component assignment for {form_id}")
        # Legacy modelled a dictionary headword as an entry row plus an attested row beneath it;
        # both collapse onto one node here, so an importer resolving that pair emits a link from
        # the node to itself. Installing it makes the node its own etymon and drops it from the
        # headword list — 14,506 CDIAL entries vanished this way.
        if form_id == etymon_id:
            raise ValueError(f"etymology assignment for {form_id} points at itself")

    component_positions = defaultdict(list)
    for a in assignments:
        if a.get("Status", "accepted").strip().lower() in ACCEPTED and a.get("Kind") == "component":
            component_positions[a["Form_ID"]].append(int(a["Pos"]))
    for child, positions in component_positions.items():
        if len(positions) < 2 or sorted(positions) != list(range(1, len(positions) + 1)):
            raise ValueError(f"component Pos not contiguous for {child}: {positions}")


def apply_assignments(
    edges_path: Path, forms: list[dict[str, str]], assignments: list[dict[str, str]]
) -> int:
    """Patch the curated overlay into cldf/edges.csv (rank-1 upserts replace the accepted
    etymology; rank≥2 upserts add hypotheses; rejected rows delete generated edges, and only one of
    rank 1 deletes the accepted etymology: the form is `unlinked` then).
    A form gaining a rank-1 edge stops being `unlinked`; an `uncertain` one also tags the form.
    A row that only repeats the accepted link of a source file says who made it, unless the file
    does so itself (Link_Source)."""
    fields, edges = read_rows(edges_path)
    if not fields:
        raise ValueError(f"{edges_path} missing — run unify_cldf.py first")
    by_form = {row["ID"]: row for row in forms}
    rank1_by_child = {}
    for edge in edges:
        if edge.get("Rank") == "1" and edge.get("Kind") in {"reflex", "borrowed", "variant"}:
            rank1_by_child[edge["Child_ID"]] = edge
    # (child, parent) → its edges in table order: every lookup below is by that pair
    by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for edge in edges:
        by_pair[(edge["Child_ID"], edge["Parent_ID"])].append(edge)
    dropped: set[int] = set()  # id() of rejected edges, filtered out once at the end

    def add_edge(edge: dict[str, str]) -> None:
        edges.append(edge)
        by_pair[(edge["Child_ID"], edge["Parent_ID"])].append(edge)

    changed = 0
    for assignment in overlay.in_force(assignments):
        status = assignment.get("Status", "accepted").strip().lower()
        form_id = assignment.get("Form_ID", "").strip()
        etymon_id = assignment.get("Etymon_ID", "").strip()
        kind = assignment.get("Kind", "reflex")
        rank = assignment.get("Rank", "1")
        if status in REJECTED:
            group = by_pair.get((form_id, etymon_id), [])
            doomed = [e for e in group if e["Rank"] != "1" or rank == "1"]
            if doomed:
                dropped.update(id(e) for e in doomed)
                by_pair[(form_id, etymon_id)] = [e for e in group if e not in doomed]
                changed += len(doomed)
            if rank1_by_child.get(form_id) in doomed:
                del rank1_by_child[form_id]
                by_form[form_id]["Status"] = "unlinked"
            continue
        if status == "uncertain":
            form = by_form[form_id]
            form["Tags"] = " ".join(dict.fromkeys([*form.get("Tags", "").split(), "uncertain"]))
        if kind in {"derived", "component"}:
            # Derivations are non-attestation edges, so do not put them in the
            # reflex/loan rank-1 index or replace an unrelated ancestry edge.
            match = next((e for e in by_pair.get((form_id, etymon_id), ()) if
                e["Kind"] == kind and e["Rank"] == rank
                and e.get("Pos", "") == assignment.get("Pos", "")), None)
            if match is None:
                add_edge(dict(
                    Child_ID=form_id, Parent_ID=etymon_id, Kind=kind, Rank=rank,
                    Pos=assignment.get("Pos", ""), Source=assignment.get("Source", ""),
                    Note=assignment.get("Notes", ""),
                ))
                changed += 1
            else:
                values = dict(Source=match.get("Source") or assignment.get("Source", ""),
                              Note=assignment.get("Notes", ""))
                if any(match.get(k, "") != v for k, v in values.items()):
                    match.update(values)
                    changed += 1
            row = by_form.get(form_id)
            if rank == "1" and row is not None and row.get("Status") in ("unlinked", "entry"):
                row["Status"] = ""
                changed += 1
            continue
        if rank == "1":
            existing = rank1_by_child.get(form_id)
            if existing is not None:
                if (existing["Parent_ID"], existing["Kind"]) != (etymon_id, kind):
                    existing.update(
                        Parent_ID=etymon_id, Kind=kind,
                        Source=assignment.get("Source", ""), Note=note_in_tables(assignment),
                    )
                    changed += 1
                elif assignment.get("Source") and not existing.get("Source"):
                    existing["Source"] = assignment["Source"]
                    changed += 1
            else:
                edge = dict(
                    Child_ID=form_id, Parent_ID=etymon_id, Kind=kind, Rank="1", Pos="",
                    Source=assignment.get("Source", ""), Note=note_in_tables(assignment),
                )
                add_edge(edge)
                rank1_by_child[form_id] = edge
                changed += 1
            # An accepted rank-1 edge makes the node attested, so clear whichever parentless
            # Status it carried and keep forms.csv agreeing with edges.csv. `entry` applies to
            # dictionary sub-entries (CDIAL 9017-2) that the overlay re-homes onto their head.
            row = by_form.get(form_id)
            if row is not None and row.get("Status") in ("unlinked", "entry"):
                row["Status"] = ""
                changed += 1
        else:
            match = [e for e in by_pair.get((form_id, etymon_id), ()) if e["Rank"] != "1"]
            if match:
                for e in match:
                    if e.get("Note", "").startswith("review:") or e.get("Kind") != kind:
                        e.update(Kind=kind, Rank=rank, Source=assignment.get("Source", ""), Note="")
                        changed += 1
            else:
                add_edge(dict(
                    Child_ID=form_id, Parent_ID=etymon_id, Kind=kind, Rank=rank, Pos="",
                    Source=assignment.get("Source", ""), Note="",
                ))
                changed += 1
    if dropped:
        edges = [e for e in edges if id(e) not in dropped]
    edges.sort(key=lambda e: (
        e["Child_ID"], e["Kind"], int(e["Rank"] or 1), int(e["Pos"] or 0), e["Parent_ID"]
    ))
    # The last writer of cldf/edges.csv re-checks the shipped table against the same contract
    # `edges_build` enforces when it first derives the graph — otherwise overlay-only breakage
    # (self-edges, a headword given a parent) reaches the browser DB unnoticed.
    validate_edge_dicts(edges, {row["ID"]: row.get("Status", "") for row in forms})
    write_rows(edges_path, EDGES_FIELDS, edges)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forms", type=Path, default=FORMS)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--aliases", type=Path, default=ADDRESSES)
    parser.add_argument(
        "--assignments", type=Path, default=None,
        help="a single overlay CSV instead of the per-source sidecars (tests / one-off tools)",
    )
    parser.add_argument("--source-keys", type=Path, default=SOURCE_KEYS)
    parser.add_argument(
        "--fresh", action="store_true",
        help="replace a just-created registry during an unshipped migration (never use after curation)",
    )
    args = parser.parse_args()

    fields, forms = read_rows(args.forms)
    if not forms or "Status" not in fields or "Redirect" not in fields:
        raise ValueError(f"{args.forms} is not a unified Jambu forms table (edge-model format)")
    _, registry = read_rows(args.registry)
    if args.fresh:
        reverse = {
            row["Form_ID"]: row["Legacy_ID"]
            for row in registry
            if row.get("Form_ID") and row.get("Legacy_ID") and row.get("Status") == "active"
        }
        for row in forms:
            row["ID"] = reverse.get(row["ID"], row["ID"])
            row["Redirect"] = reverse.get(row.get("Redirect", ""), row.get("Redirect", ""))
        for name, columns in GRAPH_FILE_COLUMNS.items():
            rewrite_graph_file(args.forms.parent / name, columns, reverse)
        registry = []
    _, source_key_rows = read_rows(args.source_keys)
    source_keys = {
        row["Legacy_ID"]: row["Source_Key"]
        for row in source_key_rows
        if row.get("Legacy_ID") and row.get("Source_Key")
    }
    respellings = [row for path in RESPELLINGS for row in read_rows(path)[1]]
    mapping, next_registry = assign_ids(forms, registry, source_keys, [] if args.fresh else respellings)

    _, old_aliases = read_rows(args.aliases)
    if args.fresh:
        old_aliases = []
    addresses = {row["Legacy_ID"]: row["Form_ID"] for row in old_aliases if row.get("Legacy_ID")}
    # The position of a word is no address: the site never shows it, and the registry has it.
    entries = {mapping.get(row["ID"]) for row in forms if row["Status"] == "entry"}
    addresses.update(
        (old, new) for old, new in new_aliases(mapping, addresses).items()
        if not legacy_position(old) or new in entries
    )
    addresses.update(cognate_sets.merged())

    for row in forms:
        row["ID"] = mapping.get(row["ID"], row["ID"])
        row["Redirect"] = mapping.get(row.get("Redirect", ""), row.get("Redirect", ""))

    active_ids = {row["ID"] for row in forms}
    # An address of a section that is gone leads to the entry that has its words, if this build has it.
    addresses.update((old, new) for old, new in section_addresses.leads().items() if new in active_ids)
    # A policy migration may restore a source-owned dictionary ID that an earlier run aliased to
    # an opaque ID. Prefer the now-active dictionary ID and discard that obsolete redirect.
    restored_ids = {
        form_id: legacy
        for legacy, form_id in addresses.items()
        if legacy in active_ids and form_id not in active_ids
    }
    addresses = {legacy: form_id for legacy, form_id in addresses.items() if legacy not in active_ids}
    # The opaque ID was public until now, so keep it resolving to the restored entry.
    addresses.update(
        (form_id, legacy) for form_id, legacy in restored_ids.items() if DEDR_ENTRY_ID.fullmatch(legacy)
    )

    from source_key_aliases import apply_source_key_aliases
    apply_source_key_aliases(addresses, registry, next_registry, active_ids)
    lead_to_living_words(addresses, active_ids)
    # Within this build, a row is also found by its position.
    aliases = {**addresses, **{
        old: new for old, new in new_aliases(mapping, addresses).items() if old not in active_ids
    }}

    if args.assignments is not None:
        if not args.assignments.exists():
            write_rows(args.assignments, ASSIGNMENT_FIELDS, [])
        _, assignments = read_rows(args.assignments)
    else:
        assignments = overlay.read_assignments()
    assignments, stale = drop_stale_subentry_assignments(assignments, active_ids)
    # An addendum that is joined with its article only redirects: its words belong to the article.
    joined = {row["ID"]: row["Redirect"] for row in forms if row["Redirect"] and row["Status"] == "entry"}
    led_on = set()
    for place, assignment in enumerate(assignments):
        for column in ("Form_ID", "Etymon_ID"):
            value = restored_ids.get(assignment.get(column, ""), assignment.get(column, ""))
            assignment[column] = value if value in active_ids else aliases.get(value, value)
            if column == "Etymon_ID":
                assignment[column] = joined.get(assignment[column], assignment[column])
            if assignment[column] != value:
                led_on.add(place)
    migrate_assignment_schema(assignments)
    assignments = drop_repeated_assignments(assignments, led_on)
    validate_assignments(forms, assignments)

    # Do not mutate sidecar graph files until every assignment has validated. A bad assignment
    # must leave the whole pre-ID build intact rather than producing a half-rewritten graph.
    for name, columns in GRAPH_FILE_COLUMNS.items():
        rewrite_graph_file(args.forms.parent / name, columns, mapping)

    changed = apply_assignments(args.forms.parent / "edges.csv", forms, assignments)

    import nuristani_origins
    nuristani = nuristani_origins.apply_to_build(forms, args.forms.parent / "edges.csv", aliases)

    import dravidian_loans
    loans = dravidian_loans.apply_to_build(forms, args.forms.parent / "edges.csv", aliases)

    import turner_sections
    filed, undecided = turner_sections.apply_to_build(
        forms, args.forms.parent / "edges.csv", overlay.with_own_origin(assignments)
    )

    # Local source rows deliberately retain extraction and review prose for auditing. Apply the
    # public-note boundary only after identity reconciliation, so promoting citation locators or
    # hiding provenance cannot alter fingerprints, aliases, or durable form IDs.
    doubted = {row["Form_ID"] for row in assignments if row.get("Status", "").strip().lower() == "uncertain"}
    for row in forms:
        withdrawn_tags = set() if row["ID"] in doubted else unfounded_tags(
            row.get("Gloss", ""), row.get("Description", ""), row.get("Source", ""), row.get("Etymology", "")
        )
        notes, source, etymology, promoted_tags = apply_form_note_policy(
            row.get("Description", ""), row.get("Source", ""), row.get("Etymology", "")
        )
        row["Gloss"] = public_gloss(row.get("Gloss", ""), row.get("Source", ""))
        row["Description"] = notes
        row["Source"] = source
        row["Etymology"] = etymology
        row["Tags"] = " ".join(
            tag for tag in dict.fromkeys([*row.get("Tags", "").split(), *promoted_tags])
            if tag not in withdrawn_tags
        )

    # After the notes, because the page that a word cites can come from its note (shackle-auto), and the word that stays
    # takes over the citations of the one that goes.
    import editorial_changes
    joined = editorial_changes.apply_to_build(forms, args.forms.parent, aliases)

    write_rows(args.forms, fields, forms)
    write_rows(args.registry, REGISTRY_FIELDS, next_registry)
    if args.assignments is not None:
        write_rows(args.assignments, ASSIGNMENT_FIELDS, assignments)
    else:
        # Every row returns to the sidecar it was read from. Rows from the inbox
        # (data/other/forms/etymologies/_pending.csv) are filed under the source that owns their
        # child, resolved against the registry this build has just produced.
        overlay.write_assignments(assignments, overlay.SidecarResolver(next_registry))
        overlay.record_built_files()
    write_rows(
        args.aliases,
        ["Legacy_ID", "Form_ID"],
        [
            {"Legacy_ID": legacy, "Form_ID": form_id}
            for legacy, form_id in sorted(addresses.items())
            if legacy != form_id
        ],
    )
    print(
        f"assigned {len(mapping):,} durable form IDs; "
        f"kept {len(addresses):,} old addresses; applied {changed:,} etymology assignments; "
        f"found {nuristani['inherited']:,} Nuristani words under Indo-Aryan entries to be inherited "
        f"and {nuristani['borrowed']:,} borrowed; "
        f"recorded {loans['loan set']:,} words of Dravidian loan sets and "
        f"{loans['direct link']:,} other Dravidian links to Indo-Aryan as borrowed; "
        f"filed {len(filed):,} words under the section where Turner has them, {len(undecided):,} could go to two; "
        f"joined {joined['entry']:,} entries and {joined['word']:,} words with others, "
        f"and gave {joined['meaning']:,} entries another meaning"
        + (f"; dropped {len(stale):,} assignments on retired dictionary sub-entries"
           if stale else "")
    )


if __name__ == "__main__":
    main()
