"""Load DSAL's articles and put them right with corrections.csv.

corrections.csv has one line per correction; `where` says what it is:
    a number   the Sindhi string with that number in the article (from 0) is printed as `printed`; an empty value drops
               it, and `›. ‹` inside a value parts two strings, `›. ¶ ‹` starts an article that DSAL ran on
    text       the words `typed`, which occur once in the article after its strings are right, are printed as `printed`
    spelling   the misprint `typed` of the book itself stands for `printed` (vagatables, vegetables)
    layout     the book sets the words `typed` in an unusual order or leaves a bracket open; `printed` says the same in
               the order that parse.py expects
    join       the record is the end of a phrase that began in the record `printed`; `typed` is what joins them
    inside     the book prints the record inside the article `printed`, where DSAL made it a headword
"""
import csv
import re
from collections import defaultdict

STRING = re.compile(r'‹([^›]*)›')


def corrections(path):
    out = defaultdict(list)
    with open(path, encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            out[int(row['page']), int(row['entry'])].append(row)
    return out


def number_pair(text):
    page, number = text.split('.')
    return int(page), int(number)


def with_strings(text, changes):
    """replace the Sindhi strings whose number is in changes: {number: (typed, printed)}"""
    out, at = '', 0
    for k, m in enumerate(STRING.finditer(text)):
        if k not in changes:
            continue
        typed, printed = changes[k]
        if typed != m.group(1):
            raise ValueError(f'string {k} is {m.group(1)!r}, not {typed!r}')
        out += text[at:m.start()]
        if printed:
            out += '‹' + printed + '›' + (' ¦ ' if '¶' in printed else '')
        at = m.end()
    return out + text[at:]


def corrected(raw, table):
    """({(page, number, part): text}, {(page, number): the article that it is printed in}); part is '' or 'b' for a run-on article"""
    texts, inside, joins = {}, {}, []
    unused = set(table) - set(raw)
    if unused:
        raise ValueError(f'corrections of unknown articles: {sorted(unused)}')
    for at, text in raw.items():
        rows = table.get(at, ())
        text = with_strings(text, {int(r['where']): (r['typed'], r['printed']) for r in rows if r['where'].isdigit()})
        for row in rows:
            if row['where'] in ('text', 'layout'):
                if text.count(row['typed']) != 1:
                    raise ValueError(f'{at}: {row["typed"]!r} occurs {text.count(row["typed"])} times')
                text = text.replace(row['typed'], row['printed'])
            elif row['where'] == 'spelling':
                end = '' if row['typed'].endswith('.') else '(?![A-Za-zæœ])'
                text, count = re.subn('(?<![A-Za-zæœ])' + re.escape(row['typed']) + end, row['printed'], text)
                if not count:
                    raise ValueError(f'{at}: no {row["typed"]!r}')
            elif row['where'] == 'join':
                joins.append((at, number_pair(row['printed']), row['typed']))
            elif row['where'] == 'inside':
                inside[at] = number_pair(row['printed'])
        texts[at] = re.sub(r'\s+', ' ', text).strip()
    for at, start, joiner in joins:
        first, second = texts[start], texts[at].replace(' ¦ ', ' ', 1)
        if not first.endswith('›') or not second.startswith('‹'):
            raise ValueError(f'{at} does not continue a phrase of {start}')
        space = '' if joiner == ',' else ' '
        texts[start] = f'{first}{space}{joiner} {second}' if joiner else f'{first[:-1]} {second[1:]}'
        texts[at] = ''
    out = {}
    for (page, number), text in texts.items():
        for part, piece in zip(['', *'bcdefg'], text.split(' ¶ '), strict=False):
            out[page, number, part] = piece.strip()
    return out, inside
