"""Compiled graph assertions for sources subsequently annotated by reviewed sidecars."""
import csv
from pathlib import Path
from compiled import awaiting_rebuild, home, retired_words
from etymology_assignments import ACCEPTED, read_assignments

ROOT = Path(__file__).resolve().parents[1]


def assert_reviewed_source_graph(forms, source_edges=()):
    """No unreviewed outgoing edge; exact approved edges and linked status survive.

    In tables from before a change of the sources, links that were added since may be missing, and
    those that they correct or that belong to words that were given up may still be there."""
    by_id = {r['ID']: r for r in forms}
    expected = set(source_edges)
    for row in read_assignments():
        if (row['Form_ID'] in by_id or row['Etymon_ID'] in by_id) and row.get('Status', 'accepted').lower() in ACCEPTED and row['Etymon_ID']:
            expected.add((row['Form_ID'],home(row['Etymon_ID']),row['Kind'],row['Rank'] or '1',row.get('Pos','')))
    with (ROOT/'cldf/edges.csv').open() as stream:
        actual_rows = [(r['Child_ID'],r['Parent_ID'],r['Kind'],r['Rank'],r['Pos']) for r in csv.DictReader(stream) if r['Child_ID'] in by_id or r['Parent_ID'] in by_id]
    actual = set(actual_rows)
    assert len(actual_rows) == len(actual), 'Duplicate compiled edge tuples'
    waiting = awaiting_rebuild()
    assert {edge[0] for edge in actual - expected} <= retired_words() | {link[0] for link in waiting}
    assert {edge[:3] for edge in expected - actual} <= waiting
    linked = {r[0] for r in actual}
    for fid, row in by_id.items():
        assert row['Status'] == ('' if fid in linked else 'unlinked')
        assert not row['Redirect']
