"""Compiled graph assertions for sources subsequently annotated by reviewed sidecars."""
import csv
from pathlib import Path
from compiled import awaiting_rebuild, home, joined_words, place
from etymology_assignments import ACCEPTED, read_assignments

ROOT = Path(__file__).resolve().parents[1]


def assert_reviewed_source_graph(forms, source_edges=()):
    """No unreviewed outgoing edge; exact approved edges and linked status survive.

    In tables from before a change of the sources, links that were added since may be missing, and
    those that they correct or that belong to words that were given up or joined may still be there."""
    by_id = {r['ID']: r for r in forms}
    expected = set(source_edges)
    for row in read_assignments():
        if (row['Form_ID'] in by_id or row['Etymon_ID'] in by_id) and row.get('Status', 'accepted').lower() in ACCEPTED and row['Etymon_ID']:
            child, kind, rank = row['Form_ID'], row['Kind'], row['Rank'] or '1'
            parent = place(child, kind, row['Etymon_ID']) if rank == '1' else home(row['Etymon_ID'])
            expected.add((child, parent, kind, rank, row.get('Pos','')))
    with (ROOT/'cldf/edges.csv').open() as stream:
        actual_rows = [(r['Child_ID'],r['Parent_ID'],r['Kind'],r['Rank'],r['Pos']) for r in csv.DictReader(stream) if r['Child_ID'] in by_id or r['Parent_ID'] in by_id]
    actual = set(actual_rows)
    assert len(actual_rows) == len(actual), 'Duplicate compiled edge tuples'
    waiting = awaiting_rebuild()
    def word(link):
        row = by_id.get(link[0], {})
        return row.get('Language_ID'), row.get('Form'), *link[1:3]
    # A link may also have gone to a word spelled alike, with which a corrected meaning joins its own word.
    moved = {word(link) for link in waiting}
    left = {edge[0] for edge in actual - expected if word(edge) not in moved}
    assert left <= joined_words(by_id.values()) | {link[0] for link in waiting}, left
    assert {edge[:3] for edge in expected - actual} <= waiting
    linked = {r[0] for r in actual}
    for fid, row in by_id.items():
        assert row['Status'] == ('' if fid in linked else 'unlinked')
        assert not row['Redirect']
