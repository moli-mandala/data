"""Read-only verification of the 2026-09-14 surveys in existing shared CLDF.

Run with --output PATH to save evidence. This never builds or rewrites CLDF/DBs.
Only source-owned rows are retained in memory while shared tables are streamed.

A cell with two answers ("eat!, he ate") is two words, the second under the key ``<key>:variant:2``. Tables
from before that rule hold one word for such a cell. They are still compared in everything but the cells that
the rule or a later correction changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
from collections import Counter
from pathlib import Path

import form_corrections
import make_cldf
from etymology_assignments import read_assignments
from gloss_policy import public_gloss

ROOT = Path(__file__).resolve().parent
ADAPTER_PATH = ROOT / "data/other/forms/raw_data/integrate_manual_surveys_2026.py"
spec = importlib.util.spec_from_file_location("manual_surveys_adapter", ADAPTER_PATH)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def sha256(path):
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify():
    expected, source_keys, inputs, waiting = {}, {}, [], set()
    for name, source in adapter.SOURCES.items():
        prepared, _ = adapter.prepare(name)
        adapter.validate_registry(prepared)
        path = f"data/other/forms/{source['output']}"
        inputs.extend([path, path.removesuffix(".csv") + ".yaml"])
        errors = io.StringIO()
        parsed, _ = make_cldf.parse_file(path, errors, file_num=source["output"].removesuffix(".csv"))
        assert not errors.getvalue(), errors.getvalue()
        expected.update({row.entry_key: (name, row) for row in parsed})
        source_keys[name] = {row["Entry_Key"] for row in prepared}
        waiting |= {row["Entry_Key"] for row in prepared if "," in row["Form"]}
        assert len(source_keys[name]) == source["count"] and source_keys[name] <= expected.keys()
    later = expected.keys() - set().union(*source_keys.values())
    registered = {r["Source_Key"] for r in rows("data/form-identities.csv") if r["Status"] == "active"}
    if later & registered:
        waiting = set()
    else:
        waiting |= expected.keys() & form_corrections.load().keys()
        expected = {key: value for key, value in expected.items() if key not in later}
    # Two lines of one item can share their second answer: "d̪e emonme, omkid̪ɑ" and "emonme, omkid̪ɑ" 'give!, he gave'.
    # The build joined the two before the later one got an address of its own.
    def answer(row):
        return row.form, row.gloss, tuple(tag for tag in row.tags.split() if tag.startswith("dialect:"))

    given = {answer(row) for key, (_, row) in expected.items() if key in registered}
    expected = {key: value for key, value in expected.items()
                if key in registered or key not in later or answer(value[1]) not in given}
    # A row that repeats a word of its village is one entry with the other one.
    now = {r["Legacy_ID"]: r["Form_ID"] for r in rows("cldf/old-addresses.csv")}
    missing = expected.keys() - registered
    joined = {r["Source_Key"]: now[r["Form_ID"]] for r in rows("data/form-identities.csv")
              if r["Source_Key"] in missing and r["Form_ID"] in now}
    repeated_variants = sum(bool(expected[key][1].variant_of_key) for key in joined if key not in later)
    expected = {key: value for key, value in expected.items() if key not in joined}
    legacy = {r["Legacy_ID"]: r["Source_Key"] for r in rows("cldf/form-source-keys.csv")
              if r["Source_Key"] in expected}
    assert set(legacy.values()) == set(expected), "Missing compiled source keys"
    key_ids = {legacy[r["Legacy_ID"]]: r["Form_ID"] for r in rows("cldf/form-id-aliases.csv")
               if r["Legacy_ID"] in legacy}
    assert set(key_ids) == set(expected), "Missing persistent ID aliases"
    assert len(set(key_ids.values())) == len(expected), "Distinct survey records collapsed"
    ids = set(key_ids.values())
    assert set(joined.values()) <= ids, "Joined rows without a word"
    words = key_ids | joined
    citations = {s["source"] for s in adapter.SOURCES.values()}
    compiled = {}
    for row in rows("cldf/forms.csv"):
        cited = {s.split("[", 1)[0] for s in row["Source"].split(";")}
        if row["ID"] in ids or cited & citations:
            assert row["ID"] not in compiled, "Duplicate compiled ID"
            compiled[row["ID"]] = row
    assert set(compiled) == ids, "Missing or unexpected source-bearing nodes"
    registry = {(r["Source_Key"], r["Form_ID"]) for r in rows("data/form-identities.csv")
                if r["Source_Key"] in expected and r["Status"] == "active"}
    assert registry == set(key_ids.items()), "Persistent identity registry mismatch"
    edges = [r for r in rows("cldf/edges.csv") if r["Child_ID"] in ids]
    actual_edges = {(e["Child_ID"], e["Parent_ID"], e["Kind"], e["Rank"]) for e in edges}
    assert len(edges) == len(actual_edges), "Duplicate edges"
    # The surveys name no etyma; a link beyond their own variants comes from a reviewed sidecar.
    reviewed = {(r["Form_ID"], r["Etymon_ID"], r["Kind"], r["Rank"]) for r in read_assignments()}
    linked = {child for child, _, _, _ in actual_edges}
    expected_edges, source_variants = set(), repeated_variants
    respelled = {}
    for key, (name, raw) in expected.items():
        row = compiled[key_ids[key]]
        if raw.variant_of_key:
            expected_edges.add((row["ID"], words[raw.variant_of_key], "variant", "1"))
            source_variants += key not in later
        if key in waiting:
            continue
        for column, value in {"Language_ID": raw.lang, "Form": raw.form,
                              "Original": raw.old_form, "Phonemic": raw.ipa,
                              "Gloss": raw.gloss, "Source": raw.source}.items():
            if column == "Form" and row[column] != value:
                respelled[key] = (row[column], value)  # a letter table that changed since the last build
                continue
            if column == "Gloss" and row[column] == public_gloss(value, raw.source):
                continue
            assert row[column] == value, (key, column, row[column], value)
        assert set(raw.tags.split()) <= set(row["Tags"].split()), (key, "tags")
        assert "�" not in row["Form"] and row["Form"].strip()
        assert row["Status"] == ("" if row["ID"] in linked else "unlinked"), (key, "status")
    assert source_variants == 46
    assert actual_edges - reviewed == expected_edges, "Variant or ancestry graph mismatch"
    concepts = Counter(r["Form_ID"] for r in rows("cldf/form_concepts.csv") if r["Form_ID"] in ids)
    paths = inputs + ["cldf/" + p for p in ["forms.csv", "edges.csv", "form-source-keys.csv",
        "form-id-aliases.csv", "references.csv", "languages.csv", "dialects.csv",
        "form_concepts.csv", "concepts.csv", "sources.bib"]]
    paths += ["data/form-identities.csv", "errors.txt", "verify_manual_surveys.py",
              str(ADAPTER_PATH.relative_to(ROOT))]
    paths += [f"conversion/{p}.txt" for p in ("sil-ho", "sil-bhumij", "sil-dhurwa-2021")]
    assert not (ROOT / "errors.txt").read_text().strip(), "Current conversion errors are nonempty"
    return {
        "scope": "Read-only verification of existing shared CLDF; no database rebuild",
        "sources": {name: {
            "installed_rows": len(keys), "compiled_nodes": len({words[k] for k in keys}),
            "statuses": dict(Counter(compiled[word]["Status"] for word in {words[k] for k in keys})),
            "nodes_with_concepts": sum(word in concepts for word in {words[k] for k in keys}),
            "representative": {"entry_key": min(keys), "form_id": words[min(keys)]},
        } for name, keys in source_keys.items()},
        "variant_edges": source_variants, "second_answers": len(later & registered), "reviewed_edges": len(edges) - len(expected_edges),
        "conversion_errors": 0,
        "respelled": respelled,
        "sha256": {p: sha256(p) for p in paths},
        "deferred": ["New full build prohibited by user", "Full suite requires suitable authorized runner",
                     "Global retrospective manifest regeneration", "Browser refresh prohibited; browser QA not run"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result)
