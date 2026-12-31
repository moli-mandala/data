"""Read DSAL's copy of the dictionary, with our corrections to it.

    python extract.py pages.tar.xz manifest.json      write source.jsonl.xz from the saved pages

`source.jsonl.xz` holds one line for each entry, as DSAL gives it: [page, number on the page, markup].
"""
import csv
import hashlib
import json
import lzma
import re
import sys
import tarfile
import unicodedata
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).parent
SOURCE = HERE / 'source.jsonl.xz'
HEADWORDS = HERE / 'headword-corrections.csv'
TEXTS = HERE / 'text-corrections.csv'
CAPITALS = r'[A-ZÁÍÚṆṈṚṬḌḶÑ]'


class Entry(NamedTuple):
    page: int
    number: str       # place on DSAL's page; "1b" for a second entry that was run into the first
    roman: str
    gurmukhi: str
    markup: str       # from the word class on
    decision: str     # what was done about a headword whose two spellings disagree, '' where they agree


def page_entries(page, markup):
    """The entries of one saved page, with their white space evened out."""
    out = []
    for number, part in enumerate(re.split(r'(?=<hw>)', markup)[1:], 1):
        out.append([page, number, re.sub(r'\s+', ' ', part.split('</div>')[0]).strip()])
    return out


def read_pages(archive, manifest):
    """All entries of the saved pages; the pages must be the ones that the manifest lists."""
    pages = {page['file']: page for page in json.loads(Path(manifest).read_text(encoding='utf-8'))['pages']}
    out = []
    with tarfile.open(archive) as files:
        for member in files:
            if member.isfile() and Path(member.name).name in pages:
                page = pages.pop(Path(member.name).name)
                content = files.extractfile(member).read()
                assert hashlib.sha256(content).hexdigest() == page['sha256'], member.name
                found = page_entries(int(page['page']), content.decode('utf-8'))
                assert len(found) == page['headwords'], member.name
                out += found
    assert not pages, f'pages missing from the archive: {sorted(pages)}'
    return sorted(out)


def raw_entries():
    with lzma.open(SOURCE, 'rt', encoding='utf-8') as lines:
        return [json.loads(line) for line in lines]


def table(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def headword(markup):
    """(roman, Gurmukhi, the rest).  A word class or a second Gurmukhi word may stand on the wrong side of </hw>."""
    head, body = re.fullmatch(r'<hw>(.*?)</hw>(.*)', markup, re.S).groups()
    roman, gurmukhi = re.fullmatch(r'(.*?)<pan>(.*?)</pan>\s*', head, re.S).groups()
    label = re.search(r'\s*(<i>[a-z]\. ?[a-z]</i>\.)\s*$', roman)
    if label:
        roman, body = roman[:label.start()], f' {label[1]}{body}'
    second = re.match(r'\s*<pan>(.*?)</pan>', body)
    if second:
        gurmukhi, body = f'{gurmukhi.strip()} {second[1]}', body[second.end():]
    clean = (unicodedata.normalize('NFC', ' '.join(re.sub(r'</?i>', '', text).split())) for text in (roman, gurmukhi))
    return *clean, re.sub(r'\s*(</span>\s*)?$', '', body).strip()


def entries():
    """Every entry of the book, corrected."""
    texts, heads = {}, {(int(row['page']), row['entry']): row for row in table(HEADWORDS)}
    for row in table(TEXTS):
        texts.setdefault((int(row['page']), int(row['entry'])), []).append(row)
    out = []
    for page, number, markup in raw_entries():
        for row in texts.pop((page, number), ()):
            assert markup.count(row['copy']) == 1, row
            markup = markup.replace(row['copy'], row['read_as'])
        if markup.startswith('<hw>[N. B.'):
            continue  # a note on the letter V between two entries
        head, body = markup.split('</hw>')
        first, *more = re.split(rf'\s+(?={CAPITALS}{{4,}} <pan>)', body)  # entries run together at a page break
        parts = [(str(number), f'{head}</hw>{first}')]
        parts += [(f'{number}{letter}', '<hw>' + part.replace('</pan>', '</pan></hw>', 1)) for letter, part in zip('bcd', more)]
        for name, part in parts:
            roman, gurmukhi, body = headword(part)
            row = heads.pop((page, name), None)
            if row:
                assert (row['copy_roman'], row['copy_gurmukhi']) == (roman, gurmukhi), (row, roman, gurmukhi)
                out.append(Entry(page, name, row['roman'], row['gurmukhi'], body, row['decision']))
            else:
                out.append(Entry(page, name, roman, gurmukhi, body, ''))
    assert not texts and not heads, f'corrections without an entry: {[*texts, *heads][:5]}'
    return out


if __name__ == '__main__':
    found = read_pages(*sys.argv[1:3])
    with lzma.open(SOURCE, 'wt', encoding='utf-8', preset=9 | lzma.PRESET_EXTREME) as out:
        for entry in found:
            out.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f'{len(found)} entries from {len({entry[0] for entry in found})} pages')
