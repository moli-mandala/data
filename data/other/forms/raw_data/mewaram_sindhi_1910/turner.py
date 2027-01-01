"""Turner's Sindhi words, as Jambu's tables had them when the links were made.

``turner-words.csv`` holds every Sindhi word of CDIAL with the entry or the word that it comes from, and those words of its
neighbours that lent one of them; ``turner-entries.csv`` holds the meanings under each of these entries. They are copies, so
that a later reading of CDIAL cannot change this package unseen: ``import_source.py --turner`` takes them anew from the built
tables of this repository. The search in them is that of Turner's Nepali dictionary (``../turner_nepali_1931/match.py``).
"""
import csv
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGUAGE = 'S'
LENDERS = {'Hindi': 'H', 'Punjabi': 'P', 'Lahnda': 'L', 'Gujarati': 'G'}                    # their words are in CDIAL
NAMES = {code: name for name, code in LENDERS.items()} | {'awan': 'Awankari', 'srk': 'Saraiki', 'Pers': 'Persian'}
WORD_FIELDS = ['Entry', 'Language', 'Form_ID', 'Form', 'Gloss', 'Parent', 'Kind']
ENTRY_FIELDS = ['Entry', 'Headword', 'Gloss', 'Meanings']


def matcher():
    name = 'turner_nepali_match'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / 'turner_nepali_1931/match.py')
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


MATCH = matcher()


def read(path):
    with open(path, encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


class Turner(MATCH.Cdial):
    """the copy, which answers like the tables themselves"""

    def __init__(self, folder=HERE):
        self.language = LANGUAGE
        self.words, self.head, self.under, self.gloss = defaultdict(list), {}, defaultdict(set), {}
        self.parent, self.named = {}, {}                 # word -> the entry or the word above it; a lender's word -> "Hindi aṭkal"
        for row in read(folder / 'turner-words.csv'):
            word = MATCH.Word(row['Form_ID'], row['Form'], row['Gloss'], row['Parent'], row['Kind'])
            self.words[row['Language'], MATCH.spelling(word.form)].append(word)
            self.parent[word.ident] = word.parent
            if row['Language'] != LANGUAGE:
                self.named[word.ident] = f"{NAMES[row['Language']]} {word.form}"
        for row in read(folder / 'turner-entries.csv'):
            self.head[row['Entry']] = MATCH.Head(row['Entry'], row['Headword'], row['Gloss'])
            if row['Meanings']:
                self.under[row['Entry'].split('-')[0]].add(row['Meanings'])


def copies(repository, folder=HERE):
    """(rows of turner-words.csv, rows of turner-entries.csv) from the built tables"""
    repository = Path(repository)
    languages = {row['ID'] for row in MATCH.Cdial.read(repository / 'cldf/languages.csv')} - {LANGUAGE}
    full = MATCH.Cdial(repository, LANGUAGE, tuple(sorted(languages)))
    every = {word.ident: (language, word) for (language, _), words in full.words.items() for word in words}
    todo = [ident for ident, (language, _) in every.items() if language == LANGUAGE]
    for row in read(folder / 'loans.csv'):               # lenders' words that Turner names, and the tables do not connect
        form = row['lender_word'].rpartition(' ')[2]
        if form:
            todo += [word.ident for word in full.words.get((LENDERS[row['lender'].split()[-1]], MATCH.spelling(form)), ())]
    kept = set()
    while todo:                                          # each word with the words above it, up to its entry
        ident = todo.pop()
        if ident in every and ident not in kept:
            kept.add(ident)
            todo.append(every[ident][1].parent)

    def entry(ident):
        seen = set()
        while ident in every and ident not in seen:
            seen.add(ident)
            ident = every[ident][1].parent
        return ident

    def number(ident):
        first, _, section = ident.partition('-')
        return (0, int(first), section.zfill(4)) if first.isdigit() else (1, 0, ident)

    words = [dict(zip(WORD_FIELDS, (entry(ident), language, ident, word.form, word.gloss, word.parent, word.kind)))
             for ident, (language, word) in every.items() if ident in kept]
    words.sort(key=lambda row: (number(row['Entry']), row['Language'], row['Form'], row['Form_ID']))
    entries = []
    for ident in sorted({row['Entry'] for row in words} | {row['Entry'].split('-')[0] for row in words}, key=number):
        head = full.head.get(ident)
        meanings = '; '.join(sorted(full.under.get(ident, ()))) if '-' not in ident else ''
        entries.append(dict(zip(ENTRY_FIELDS, (ident, head.form if head else '', head.gloss if head else '', meanings))))
    return words, entries
