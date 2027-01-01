"""Build the source files of Bhai Maya Singh's Panjabi Dictionary (Lahore, 1895).

    uv run python data/other/forms/raw_data/singh_panjabi_1895/import_source.py              # count only
    uv run python data/other/forms/raw_data/singh_panjabi_1895/import_source.py --install    # write the files
    uv run python data/other/forms/raw_data/singh_panjabi_1895/import_source.py --sample 7   # entries to compare with the book

Offline.  source.jsonl.xz holds DSAL's text of the 28,874 printed entries (extract.py makes it from the saved pages).
The way from there: extract.py corrects the text, parse.py reads an entry, words.py cuts it into words, lexicon.py finds
which words belong together, links.py looks for older words in CDIAL, rows.py makes the rows.  README.md explains the choices.
"""
import argparse
import csv
import hashlib
import io
import json
import lzma
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(folder) for folder in (HERE, ROOT) if str(folder) not in sys.path]

import assign_form_ids as ids  # noqa: E402
import extract  # noqa: E402
import rows as made  # noqa: E402
from etymology_assignments import with_later_rows  # noqa: E402

STEM = '20261231-singh-panjabi'
FORMS = ROOT / f'data/other/forms/{STEM}.csv'
TEXTS = ROOT / f'data/other/entry_texts/{STEM}.csv'
LINKS = ROOT / f'data/other/forms/etymologies/{STEM}.csv'
AUDIT = HERE / 'audit.csv.xz'
MANIFEST = HERE / 'manifest.json'
SAMPLE_SIZE = 20


def form_id(key, n):
    """The permanent ID that the build will give to row `n` (see `legacy_ids` in the YAML file)."""
    return ids.mint_id(ids.fingerprint({}, key), f'{STEM}-{n}', set())


def build():
    out = made.build(ROOT, form_id)
    check(*out)
    return out


def check(rows, texts, links, audit):
    keys = {row['Entry_Key']: row for row in rows}
    assert len(keys) == len(rows), 'an Entry_Key stands twice'
    with (ROOT / 'data/cdial/params.csv').open(encoding='utf-8', newline='') as handle:
        known = {row[0] for row in csv.reader(handle)}
    for row in rows:
        for value in row.values():
            assert value == unicodedata.normalize('NFC', value).strip() and '\n' not in value, row
        parents = [row[name] for name in ('Parameter_ID', 'Variant_Of_Key', 'Borrowed_From_Key', 'Derivation_Parent_Keys') if row[name]]
        assert len(parents) <= 1, ('more than one relation', row)
        assert all(row[name] for name in ('Language_ID', 'Form', 'Source', 'Entry_Key')), row
        for name in ('Variant_Of_Key', 'Derivation_Parent_Keys'):
            assert not row[name] or row[name] in keys and row[name] != row['Entry_Key'], row
        if row['Variant_Of_Key']:
            main = keys[row['Variant_Of_Key']]
            assert not main['Variant_Of_Key'] and main['Language_ID'] == row['Language_ID'], row
        number = (row['Parameter_ID'] or row['Borrowed_From_Key'][3:]).split('-')[0]
        assert not number or number in known, row
    order = {form_id(row['Entry_Key'], n): row for n, row in enumerate(rows)}
    for link in links:
        row = order[link['Form_ID']]
        assert not any(row[name] for name in ('Parameter_ID', 'Variant_Of_Key', 'Borrowed_From_Key', 'Derivation_Parent_Keys')), row
    assert {text['Entry_Key'] for text in texts} <= set(keys)
    entries = {f'{entry.page}.{entry.number}' for entry in extract.entries()}
    assert {line['Entry'].split(':')[0] for line in audit if line['Kind'] == 'headword'} == entries, 'an entry is not in the audit'
    assert {line['Entry_Key'] for line in audit} == set(keys), 'audit and rows differ'


def with_later_links(rows, links):
    """The importer's own lines of the etymology file, then those that were added to other words afterwards."""
    linked = (form_id(row['Entry_Key'], n) for n, row in enumerate(rows) if row['Parameter_ID'] or row['Variant_Of_Key'] or row['Borrowed_From_Key'])
    return with_later_rows(links, LINKS, linked)


def written(fields, lines, header=True):
    out = io.StringIO()
    writer = csv.DictWriter(out, fields, lineterminator='\n')
    if header:
        writer.writeheader()
    writer.writerows(lines)
    return out.getvalue().encode()


def summary(rows, texts, links, audit):
    kinds = Counter(line['Kind'] for line in audit)
    relation = Counter('link to CDIAL' if row['Parameter_ID'] else 'loan from a word in CDIAL' if row['Borrowed_From_Key'] else 'variant' if row['Variant_Of_Key'] else
                       'formed from another word' if row['Derivation_Parent_Keys'] else 'no relation' for row in rows)
    children = {link['Form_ID'] for link in links}
    relation['links in the etymology file'] = len(children)
    relation['no relation'] -= len(children)
    corrected = Counter(row['decision'] for row in extract.table(extract.HEADWORDS))
    return {
        'source': made.KEY, 'stem': STEM, 'permission': 'permission via the SARVA project',
        'inputs': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(HERE.iterdir())
                   if path.suffix in ('.csv', '.xz') and path.name not in (AUDIT.name, 'sample-review.csv')},
        'pages': len({entry.page for entry in extract.entries()}), 'entries': len({line['Entry'].split(':')[0] for line in audit if line['Kind'] == 'headword'}),
        'lines_of_the_audit': dict(sorted(kinds.items())), 'rows': len(rows), 'texts': dict(sorted(Counter(text['Kind'] for text in texts).items())),
        'rows_by_language': dict(sorted(Counter(row['Language_ID'] for row in rows).items())), 'rows_by_relation': dict(sorted(relation.items())),
        'corrected_headwords': dict(sorted(corrected.items())), 'corrected_texts': len(extract.table(extract.TEXTS))}


def sample(rows, texts, seed):
    """Entries drawn by chance, first the corrected text and then the rows made from it."""
    entries = {f'{entry.page}.{entry.number}': entry for entry in extract.entries()}
    picked = sorted(random.Random(seed).sample(sorted(entries), SAMPLE_SIZE), key=lambda name: [int(part) for part in name.split('.')])
    for name in picked:
        entry = entries[name]
        print(f'## {name}  {entry.roman}  {entry.gurmukhi}\n   ' + re.sub(r'</?i>', '_', re.sub(r'</?(?:pan|span)>', '', entry.markup.split('</hw>')[-1])))
        for row in rows:
            if re.fullmatch(rf'singh:p{entry.page}:e{entry.number}(?::.*)?', row['Entry_Key']):
                print('   -> ' + ' | '.join(f'{field}: {row[field]}' for field in made.FIELDS if row[field] and field != 'Source'))
                for text in texts:
                    if text['Entry_Key'] == row['Entry_Key']:
                        print(f"      {text['Kind']}: " + text['Content'].replace('\n', '\n      '))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--install', action='store_true', help='write the files of the source')
    parser.add_argument('--sample', type=int, metavar='SEED', help='print entries drawn by chance')
    options = parser.parse_args()
    out = rows, texts, links, audit = build()
    if options.sample is not None:
        return sample(rows, texts, options.sample)
    counts = summary(*out)
    if options.install:
        FORMS.write_bytes(written(made.FIELDS, rows, header=False))
        TEXTS.write_bytes(written(made.TEXT_FIELDS, texts))
        LINKS.write_bytes(written(made.LINK_FIELDS, with_later_links(rows, links)))
        AUDIT.write_bytes(lzma.compress(written(made.AUDIT_FIELDS, audit), preset=9))
        MANIFEST.write_text(json.dumps(counts, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
