"""Write what the import produces: the installed tables, the audit, the review sample and the manifest."""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from model import KEY, clean
from render import SHAH
from rows import UNSURE

CITATION_FIELDS = ['Entry_Key', 'Siglum', 'Locator']
LINK_FIELDS = ['Form_ID', 'Etymon_ID', 'Kind', 'Rank', 'Status', 'Source', 'Notes', 'Pos']
SAMPLE_FIELDS = ['Unit_ID', 'Printed_Text', 'Rows', 'Texts', 'Link', 'Material_Error', 'Review_Note']
HERE = Path(__file__).resolve().parent
BIBLIOGRAPHY = ('Mewaram, Parmanand. 1910. A Sindhi–English Dictionary. Hyderabad, Sind: The Sind Juvenile Co-operative Society.')
ARCHIVE_SHA256 = '96592824b4eea2a17c6d21183366fa465966f4dd43edfd3cc4b7e05381680fc7'
REVIEWS = [dict(seed=f'{KEY}-review-{n}', size=20, material_errors=len(found), classes=sorted(set(found))) for n, found in enumerate((
    ['a word typed wrongly by DSAL'] * 2,
    ['a reference that led to the wrong word'],
    ['a word typed wrongly by DSAL'],
    ['a link to the wrong one of two CDIAL entries'],
    [],
    ['two words typed without the space between them'],
    ['the end of a neighbouring entry typed into this one'],
    ['words made from the second of two homonyms under the origin of the first'],
    [],
), 1)]                                                   # rounds of the review, the last one in sample-review.csv
BY_HAND = ['corrections', 'decisions', 'vowels', 'links', 'loans']


def read(path):
    with open(path, encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows, header=True):
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fields, lineterminator='\n')
        if header:
            writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def typed(path):
    """{(page, entry): the article as DSAL typed it}, which the audit repeats"""
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        found = map(json.loads, handle)
        return {tuple(map(int, record['entry'].split('.'))): record['typed'] for record in found}


# ---------------------------------------------------------------- links that the forms table cannot express
def permanent_ids(forms, wanted, stem, repository):
    """Entry_Key -> f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give"""
    from assign_form_ids import fingerprint, mint_id

    known = {row['Source_Key']: row['Form_ID'] for row in read(repository / 'data/form-identities.csv')
             if row['Source_Key'] in wanted and row['Status'] == 'active'}
    for index, row in enumerate(forms):
        key = row['Entry_Key']
        if key in wanted and key not in known:
            assert not row['Parameter_ID'], key
            known[key] = mint_id(fingerprint({}, key), f'{stem}-{index}', set())
    return known


def sidecar(rows, stem, repository):
    """the etymology sidecar: lenders' words, words that CDIAL lists under several entries, and doubtful loans"""
    linked = {key: link for key, link in rows.links.items() if link.sidecar}
    held = {row['Entry_Key'] for row in rows.forms if row['Variant_Of_Key'] or row['Derivation_Parent_Keys'] or row['Parameter_ID']}
    assert not held & set(linked), held & set(linked)
    ids, named = permanent_ids(rows.forms, set(linked), stem, repository), rows.linker.cdial.named
    out = []
    for row in rows.forms:
        link = linked.get(row['Entry_Key'])
        if not link:
            continue
        for rank, (parent, kind) in enumerate([(link.parent, link.kind), *link.others], 1):
            note = f'CDIAL derives the word from {named[parent]}' if parent.startswith('f_') else 'CDIAL lists the word under this entry too' if rank > 1 else ''
            if link.uncertain:
                note = f'Perhaps a loan, {link.remark}' if link.remark.startswith('judged by') else f'CDIAL asks whether the word is a loan from {link.lender}'
            out.append(dict(zip(LINK_FIELDS, (ids[row['Entry_Key']], parent, kind, rank, 'uncertain' if link.uncertain else 'accepted',
                                              rows.linker.credit(link, parent), note, ''))))
    return out


def with_later_links(own, rows, path, stem, repository):
    """the links made here, and after them those that the file has gained since for words that this import leaves without one,
    or for a word that Turner lists himself in another entry"""
    from etymology_assignments import TURNERS_WORD, with_later_rows

    kept = with_later_rows(own, path)
    free = {row['Entry_Key'] for row in rows.forms if not (row['Parameter_ID'] or row['Borrowed_From_Key'] or row['Variant_Of_Key'])}
    ids = set(permanent_ids(rows.forms, free, stem, repository).values())
    lost = sorted({row['Form_ID'] for row in kept[len(own):] if not row['Notes'].startswith(TURNERS_WORD)} - ids)
    if lost:
        raise SystemExit(f'{path.name}: the links of {len(lost)} IDs, such as {lost[0]}, fit no word that this import leaves without a link. '
                         'Take them out by hand')
    return kept


def citations(rows):
    """the words that the book marks "(Shah)", for the dates of texts (attestations.py)"""
    return [{'Entry_Key': row['Entry_Key'], 'Siglum': 'Shah', 'Locator': ''} for row in rows.forms if SHAH in row['Notes'].split('; ')]


# ---------------------------------------------------------------- the record of every article
def records(rows, typed, printed, inside, corrections):
    """one record for each article of DSAL's text: what was typed, what the book prints, and what became of it"""
    book, made = rows.book, {row['Entry_Key']: row for row in rows.forms}
    gone = {}
    for key, target in book.merged.items():
        gone.setdefault(place_of(key), []).append(f'{short(key)} is one word with {short(book.kept(key))}')
    for key, word in book.unexplained.items():
        gone.setdefault(place_of(key), []).append(f'{short(key)} {clean(word.forms[0])}: the book gives no meaning')
    doubts = {}
    for key, how, ref in book.doubts:
        doubts.setdefault(place_of(key), []).append(f"{short(key)}: {how}, {' or '.join(ref.get('to', ref.get('of', [])))}")
    phrases = Counter(at[:2] for _, at, _, _ in book.phrases)
    joined = {(int(r['page']), int(r['entry'])): r['printed'] for r in corrections if r['where'] == 'join'}
    changed = Counter((int(r['page']), int(r['entry'])) for r in corrections)
    for at, text in typed.items():
        keys = rows.made.get(at, [])
        parts = [t for (page, number, _), t in printed.items() if (page, number) == at]
        out = {'entry': '%d.%d' % at, 'typed': text}
        if ' ¶ '.join(parts) != text:
            out['printed'] = ' ¶ '.join(parts)
        out |= {'corrections': changed[at], 'status': 'rows' if keys else f'continues {joined[at]}' if at in joined else
                'phrases only' if phrases[at] else 'no row', 'printed_inside': '%d.%d' % inside[at] if at in inside else '',
                'rows': [short(k) for k in keys], 'phrases': phrases[at], 'gone': gone.get(at, []), 'doubts': doubts.get(at, [])}
        vowels, links, uncertain = {}, {}, {}
        for key in keys:
            row = made[key]
            said = rows.say.supplied(row['Native'], place_of(key, part=True))
            if said:
                vowels[row['Native']] = [row['Form'], *said]
            link = rows.links.get(key)
            if link and (link.rule or link.rejected):
                links[short(key)] = {n: v for n, v in (('parent', link.parent), ('kind', link.kind), ('rule', link.rule), ('word', link.word),
                                                      ('others', [p for p, _ in link.others]), ('lender', link.lender), ('rejected', link.rejected)) if v}
            reasons = ['vowels'] * (UNSURE in row['Notes']) + ['etymology'] * bool(link and link.uncertain)
            if reasons:
                uncertain[short(key)] = reasons
        out |= {'vowels': vowels, 'links': links, 'uncertain': uncertain, 'remarks': [f'{short(k)}: {t}' for k in keys for t in rows.remarks.get(k, ())]}
        yield {name: value for name, value in out.items() if value not in ('', [], {}, 0)}


def short(key):
    return key.removeprefix(KEY + ':')


def place_of(key, part=False):
    """'mewaram1910:p34:e5b:derived:1' -> (34, 5), or (34, 5, 'b')"""
    page, number, letter = re.match(r'[^:]*:p(\d+):e(\d+)([a-z]?)', key).groups()
    return (int(page), int(number), letter) if part else (int(page), int(number))


def write_audit(path, found):
    text = ''.join(json.dumps(record, ensure_ascii=False) + '\n' for record in found)
    with open(path, 'wb') as handle, gzip.GzipFile('', 'wb', 9, handle, mtime=0) as packed:
        packed.write(text.encode('utf-8'))


def sample(rows, printed, verdicts, seed, size=20):
    """articles in the order of a hash of the seed: what the book prints, what was made of it, and the reviewer's verdict"""
    units = sorted({at[:2] for at, text in printed.items() if text}, key=lambda at: hashlib.sha256(f'{seed}:{at[0]}.{at[1]}'.encode()).hexdigest())
    texts, made, out = {}, {row['Entry_Key']: row for row in rows.forms}, []
    for text in rows.texts:
        texts.setdefault(text['Entry_Key'], []).append(f"{text['Kind']}: {text['Content']}")
    for at in units[:size]:
        keys = rows.made.get(at, [])
        shown = [{k: v for k, v in made[key].items() if v and k not in ('Language_ID', 'Source', 'Link_Source')} for key in keys]
        links = {short(key): rows.links[key].parent for key in keys if key in rows.links and rows.links[key].parent}
        unit = '%d.%d' % at
        out.append({'Unit_ID': unit, 'Printed_Text': ' ¶ '.join(t for a, t in printed.items() if a[:2] == at),
                    'Rows': json.dumps(shown, ensure_ascii=False), 'Texts': '\n'.join(t for key in keys for t in texts.get(key, [])),
                    'Link': json.dumps(links, ensure_ascii=False) if links else '',
                    **{name: verdicts.get(unit, {}).get(name, '') for name in ('Material_Error', 'Review_Note')}})
    return out


# ---------------------------------------------------------------- counts and manifest
def statistics(rows, audit, side):
    def kind(row):
        link = rows.links.get(row['Entry_Key'])
        if row['Variant_Of_Key']:
            return 'variant of another row'
        if link and link.sidecar:
            return 'linked in the etymology sidecar'
        if row['Borrowed_From_Key']:
            return 'borrowed from a CDIAL headword'
        if row['Parameter_ID']:
            return 'under a CDIAL entry'
        return ('compound of other words' if '|' in row['Derivation_Parent_Keys'] else 'derived from another word') if row['Derivation_Parent_Keys'] else 'no link'

    evidence = Counter(value[1] for record in audit for value in record.get('vowels', {}).values())
    made_by = [row['Link_Source'] for row in rows.forms if kind(row) not in ('no link', 'linked in the etymology sidecar')] + [row['Source'] for row in side]
    return {'articles': len(audit), 'article_status': dict(Counter(re.sub(r' \d.*', ' another article', r['status']) for r in audit).most_common()),
            'corrections': sum(r.get('corrections', 0) for r in audit),
            'rows': len(rows.forms), 'row_links': dict(Counter(map(kind, rows.forms)).most_common()), 'sidecar_links': len(side),
            'links_made_by': dict(Counter(re.sub(r'\[.*?]', '', source) or 'the book itself' for source in made_by).most_common()),
            'loans': sum('loanword' in row['Tags'].split() for row in rows.forms),
            'uncertain': sum('uncertain' in row['Tags'].split() for row in rows.forms),
            'vowels_supplied': dict(evidence.most_common()), 'entry_texts': dict(Counter(t['Kind'] for t in rows.texts).most_common()),
            'phrases': len(rows.book.phrases), 'words_without_a_meaning': len(rows.book.unexplained), 'words_printed_twice': len(rows.book.merged)}


def manifest(root, outputs, counts, drawn):
    return {
        'source_id': KEY, 'bibliography': BIBLIOGRAPHY,
        'source': {
            'name': 'Digital Dictionaries of South Asia (DSAL), University of Chicago', 'url': 'https://dsal.uchicago.edu/dictionaries/mewaram/',
            'page_url': 'https://dsal.uchicago.edu/cgi-bin/app/mewaram_query.py?page=<n>', 'pages': 688, 'copied': '2026-12-31',
            'archive': 'pages.tar.xz', 'archive_sha256': ARCHIVE_SHA256, 'redistributed': False, 'permission': 'used with permission via the SARVA project',
        },
        'print': {
            'checked_against': 'the first edition, Hyderabad (Sind) 1910',
            'scan': 'https://archive.org/details/pyki_sindhi-english-dictionary-compiled-by-paramananda-mewarama-1910-hyderabad-the-si',
        },
        'scope': {
            'included': 'all 17,139 headwords of the dictionary and its Addenda (DSAL pages 1-688)',
            'excluded': ['title page, preface and abbreviations', 'words and phrases for which the book gives no meaning: audit only'],
        },
        'tables_made_by_hand': {f'{name}.csv': len(read(HERE / f'{name}.csv')) for name in BY_HAND},
        'links_made_with': {name: digest(HERE / name) for name in ('turner-words.csv', 'turner-entries.csv')},
        'outputs': {name: str(path.relative_to(root)) for name, path in outputs.items()},
        'counts': counts, 'seeded_sample_history': REVIEWS,
        'seeded_sample': {
            'seed': REVIEWS[-1]['seed'] if REVIEWS else '', 'size': len(drawn), 'unit_ids': [row['Unit_ID'] for row in drawn],
            'material_errors': sum(row['Material_Error'] == 'yes' for row in drawn), 'unreviewed': sum(not row['Material_Error'] for row in drawn),
        },
    }
