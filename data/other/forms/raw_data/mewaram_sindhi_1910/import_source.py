#!/usr/bin/env python3
"""Import Parmanand Mewaram, *A Sindhi–English Dictionary* (Hyderabad, Sind 1910).

The text is DSAL's (688 pages, 17,139 headwords), saved with permission via the SARVA project. The pages are not
redistributed, but ``audit.jsonl.gz`` repeats the text of every article, so that everything else can be made again without
them. Run from the git root (``data/``):

    python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py                        # dry run
    python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py --install              # write the installed files
    python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py --pages pages.tar.xz   # read DSAL's pages anew
    python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py --turner               # copy Turner's words anew

``corrections.csv`` puts DSAL's text right from a scan of the book, ``vowels.csv`` supplies the short vowels that the book
leaves out, ``decisions.csv`` holds what no rule can tell about the articles, ``links.csv`` and ``loans.csv`` do the same for
the links to CDIAL, ``turner-words.csv`` and ``turner-entries.csv`` are copies of what CDIAL has of Sindhi, and
``sample-review.csv`` has the verdicts on the last seeded sample. See README.md for the policy.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
import outputs  # noqa: E402
import parse  # noqa: E402
import turner  # noqa: E402
from articles import corrected, corrections  # noqa: E402
from link import Linker, converter  # noqa: E402
from model import Book, read_decisions  # noqa: E402
from readings import Readings  # noqa: E402
from rows import FORM_FIELDS, TEXT_FIELDS, Rows  # noqa: E402

ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))
STEM = '20261231-mewaram-sindhi'
OUTPUTS = {
    'forms': ROOT / f'data/other/forms/{STEM}.csv',
    'entry_texts': ROOT / f'data/other/entry_texts/{STEM}.csv',
    'etymologies': ROOT / f'data/other/forms/etymologies/{STEM}.csv',
    'citations': HERE / 'citations.csv',
    'audit': HERE / 'audit.jsonl.gz',
    'sample': HERE / 'sample.csv',
}


def book(typed, say):
    """(the words of the book, its corrected articles, {article: the one that the book prints it in})"""
    printed, inside = corrected(typed, corrections(HERE / 'corrections.csv'))
    found = Book({at: parse.parse(*parse.article(text)) for at, text in printed.items() if text}, inside, say, read_decisions(HERE / 'decisions.csv'))
    found.follow()
    return found, printed, inside


def build(typed):
    say = Readings(HERE / 'vowels.csv')
    words, printed, inside = book(typed, say)
    rows = Rows(words, say, Linker(converter(ROOT)))
    rows.build()
    return rows, printed, inside


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pages', help="DSAL's pages (pages.tar.xz); without it, the text that the audit repeats is used")
    parser.add_argument('--install', action='store_true', help='write the installed files')
    parser.add_argument('--turner', nargs='?', const=ROOT, type=Path, metavar='CLONE',
                        help="first copy Turner's words anew from the built tables of this repository, or of another clone of it")
    args = parser.parse_args()
    if args.turner:
        words, entries = turner.copies(args.turner)
        outputs.write_csv(HERE / 'turner-words.csv', turner.WORD_FIELDS, words)
        outputs.write_csv(HERE / 'turner-entries.csv', turner.ENTRY_FIELDS, entries)
    typed = {(page, number): text for page, number, text in extract.rows(args.pages)} if args.pages else outputs.typed(OUTPUTS['audit'])
    rows, printed, inside = build(typed)
    side = outputs.sidecar(rows, STEM, ROOT)
    audit = list(outputs.records(rows, typed, printed, inside, outputs.read(HERE / 'corrections.csv')))
    counts = outputs.statistics(rows, audit, side)
    for name, unused in (('decisions.csv', rows.book.unheeded()), ('links.csv', sorted(set(rows.linker.fixed) - rows.linker.used)),
                         ('vowels.csv', sorted(set(rows.say.table) - rows.say.used))):
        if unused:
            print(f'{name}: {len(unused)} lines without effect, {unused[:5]}', file=sys.stderr)
    if args.install:
        side = outputs.with_later_links(side, rows, OUTPUTS['etymologies'], STEM, ROOT)
        outputs.write_csv(OUTPUTS['forms'], FORM_FIELDS, rows.forms, header=False)
        outputs.write_csv(OUTPUTS['entry_texts'], TEXT_FIELDS, rows.texts)
        outputs.write_csv(OUTPUTS['etymologies'], outputs.LINK_FIELDS, side)
        outputs.write_csv(OUTPUTS['citations'], outputs.CITATION_FIELDS, outputs.citations(rows))
        outputs.write_audit(OUTPUTS['audit'], audit)
        drawn = []
        if outputs.REVIEWS:
            verdicts = {row['Unit_ID']: row for row in outputs.read(HERE / 'sample-review.csv')}
            drawn = outputs.sample(rows, printed, verdicts, outputs.REVIEWS[-1]['seed'], outputs.REVIEWS[-1]['size'])
            outputs.write_csv(OUTPUTS['sample'], outputs.SAMPLE_FIELDS, drawn)
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / 'manifest.json').write_text(text + '\n', encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
