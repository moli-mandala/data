#!/usr/bin/env python3
"""
checkpoint_b.py — one-shot verification of the edge-model data cutover (run after `make all`).

    python tests/checkpoint_b.py BASELINE_CLDF_DIR

Checks, against a pre-migration cldf/ snapshot:
  1. The durable form-ID set is byte-identical (no f_-ID churn from the Status predicate swap).
  2. edges.csv structural totals match the Phase-1 classifier stats.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from edges_util import load_edges  # noqa: E402

baseline = Path(sys.argv[1])
new = Path("cldf")
failures = 0


def fail(msg):
    global failures
    failures += 1
    print(f"FAIL: {msg}")


def ok(msg):
    print(f"ok: {msg}")


# ---- 1. durable ID set ----------------------------------------------------------------------

with (baseline / "forms.csv").open(encoding="utf-8") as f:
    old_ids = {r["ID"] for r in csv.DictReader(f)}
with (new / "forms.csv").open(encoding="utf-8") as f:
    new_rows = list(csv.DictReader(f))
new_ids = {r["ID"] for r in new_rows}
if old_ids != new_ids:
    fail(
        f"ID set changed: {len(old_ids - new_ids)} lost (e.g. {sorted(old_ids - new_ids)[:5]}), "
        f"{len(new_ids - old_ids)} gained (e.g. {sorted(new_ids - old_ids)[:5]})"
    )
else:
    ok(f"durable ID set identical ({len(new_ids)} ids)")

edges = load_edges(str(new / "edges.csv"))

# ---- 2. edge totals -------------------------------------------------------------------------

kinds = defaultdict(int)
for e in edges:
    key = (e["Kind"], "1" if e["Rank"] == "1" else "2+")
    kinds[key] += 1
print("edge totals:", dict(sorted(kinds.items())))
rank1_total = sum(n for (k, r), n in kinds.items() if r == "1" and k in ("reflex", "borrowed", "variant"))
attested = sum(1 for r in new_rows if r["Status"] == "")
if rank1_total != attested:
    fail(f"rank-1 attestation edges {rank1_total} != attested rows {attested}")
else:
    ok(f"rank-1 edges cover exactly the {attested} attested rows")

print("\nALL CHECKS PASSED" if not failures else f"\n{failures} FAILURES")
sys.exit(1 if failures else 0)
