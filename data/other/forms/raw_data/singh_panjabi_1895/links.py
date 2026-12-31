"""Which older word each headword goes back to: the entry of Turner's Comparative Dictionary (CDIAL) that prints it.

    uv run python links.py          write links.csv anew (needs the compiled tables in cldf/)

Turner took most of his Panjabi words from this very book, so a headword is linked when CDIAL prints the same word of
Panjabi (or of Lahnda, Multani, Pothohari, Kangri for the senses that the book marks as such) with a like meaning.
``link-decisions.csv`` holds the links that were decided by reading: words whose meaning the two books put differently,
words that the book itself derives from a Sanskrit word, and words that Turner marks as loans ("← H."). An empty parent
there means that the words are not the same.
``links.csv`` holds the outcome for every word that CDIAL has something for, so that the importer needs no tables.
"""
import csv
import re
import sys
import unicodedata
from collections import defaultdict
from functools import cache
from pathlib import Path

import lexicon
import match
from lexicon import short
from match import Match, shares

HERE = Path(__file__).parent
DECISIONS = HERE / 'link-decisions.csv'
LINKS = HERE / 'links.csv'
FIELDS = ('entry', 'form', 'kind', 'parents', 'lender', 'rule', 'considered')
LOOK_IN = {'P': ('P', 'L'), 'srk': ('srk', 'L', 'P'), 'poth': ('poth', 'L', 'P'), 'kgr': ('kgr', 'P')}      # languages, the closest first


def plain(form):
    """The form for the converter: lower case, no hyphens."""
    return form.lower().replace('-', '')


def folded(form):
    """A form without vowel length, nasal vowels, double consonants, and the differences between n and ṇ, b and v."""
    form = unicodedata.normalize('NFD', match.spelling(form))
    form = unicodedata.normalize('NFC', ''.join(c for c in form if c not in '\u0303\u0304\u0310\u0306\u0301'))
    return re.sub(r'(.)\1', r'\1', re.sub('[ṇŋñ]', 'n', form.replace('ʰ', 'h').replace('v', 'b')))


@cache
def decisions():
    """Links decided one by one: {entry: (kind of link, CDIAL entries with the best first, reason)}."""
    with DECISIONS.open(encoding='utf-8', newline='') as handle:
        return {row['entry']: (row['kind'], row['parents'].split(), row['reason']) for row in csv.DictReader(handle)}


class Linker:
    def __init__(self, repository, cdial=None):
        self.convert = match.converter(repository, 'singh')
        self.cdial = cdial or match.Cdial(repository, 'P', donors=('L', 'srk', 'poth', 'kgr'))
        self.near = defaultdict(list)
        for (language, _), found in self.cdial.words.items():
            for word in found:
                self.near[language, folded(word.form)].append(word)

    def form(self, item):
        return self.convert(plain(item.roman))

    def find(self, item, meaning):
        """The link of an entry, by the table of decisions or by the same word in CDIAL, and what was considered."""
        found = self.look_up(item, meaning)
        if short(item.key) not in decisions():
            return found
        kind, parents, reason = decisions()[short(item.key)]
        shown = [x for x in [f'{found.parent} ({found.rule})'] * bool(found.parent) + found.rejected if x.split(' ')[0] not in parents]
        return Match(parents[0], kind, reason, shown, [(p, kind) for p in parents[1:]]) if parents else Match(kind=kind, rule=reason, rejected=shown)

    def look_up(self, item, meaning):
        form, considered = self.form(item), []
        for language in LOOK_IN[item.language]:
            self.cdial.language = language
            found = self.settle(self.cdial.same_word(form, meaning), form, meaning)
            if found.parent:
                return found
            considered += found.rejected
        for language in LOOK_IN[item.language]:             # a spelling that differs in length, nasal vowel, n and ṇ or b and v
            near = [word for word in self.near.get((language, folded(form)), ()) if word.gloss and shares(meaning, word.gloss)]
            if len({word.parent.split('-')[0] for word in near}) == 1:
                return Match(near[0].parent, near[0].kind, f'nearly the same word ({near[0].form}) and meaning in CDIAL', considered)
        return Match(rule='another meaning in CDIAL' if considered else 'not in CDIAL', rejected=considered)

    def settle(self, found, form, meaning):
        """One of several CDIAL entries that all fit: the one that shares the first sense, and a number before a word of Jambu's own."""
        if found.parent or found.rule != 'several CDIAL entries fit':
            return found
        words = [w for w in self.cdial.words[self.cdial.language, match.spelling(form)] if w.gloss and shares(meaning, w.gloss)]
        first = re.split(r'[;,]', meaning)[0]
        for keep in (lambda w: not w.parent.startswith('f_'), lambda w: shares(first, w.gloss)):
            words = [w for w in words if keep(w)] or words
        roots = {w.parent.split('-')[0] for w in words}
        if len(roots) == 1:
            others = {(w.parent, w.kind) for w in self.cdial.words[self.cdial.language, match.spelling(form)]
                      if w.gloss and shares(meaning, w.gloss) and w.parent.split('-')[0] not in roots and not w.parent.startswith('f_')}
            return Match(words[0].parent, words[0].kind, 'same word in CDIAL, by the first meaning', found.rejected, sorted(others))
        return found


# ---------------------------------------------------------------- the outcome, kept in links.csv

def write(repository):
    """Look up every headword, and every compound that has a meaning, and write what was found."""
    linker, rows = Linker(repository), []
    names = {row['ID']: row['Name'] for row in linker.cdial.read(repository / 'cldf/languages.csv')}
    parents = [word.parent for found in linker.cdial.words.values() for word in found] + [parent for _, decided, _ in decisions().values() for parent in decided]
    lenders = {parent: '' for parent in parents if parent.startswith('f_')}
    for row in linker.cdial.read(repository / 'cldf/forms.csv'):
        if row['ID'] in lenders:
            lenders[row['ID']] = names[row['Language_ID']].split('-')[0]          # Hindi-Urdu
    for item in lexicon.load():
        found = linker.find(item, item.gloss) if item.words else linker.look_up(item, item.gloss) if item.gloss else Match()
        if found.parent or found.kind or found.rejected and item.words:
            by_turner = re.match(r'Turner (?:marks|takes) it (?:as (?:perhaps )?a loan )?from (?:West )?([A-Z][a-z]+)', found.rule)
            lender = by_turner[1] if by_turner else \
                lenders.get(found.parent, 'Sanskrit' if found.rule.startswith('the book derives') else '') if found.kind == 'borrowed' else ''
            assert all(kind == found.kind for _, kind in found.others), item
            rows.append((short(item.key), linker.form(item), found.kind, ' '.join([found.parent, *(p for p, _ in found.others)]).strip(), lender,
                         found.rule, ' | '.join(dict.fromkeys(found.rejected))))
    with LINKS.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(FIELDS)
        writer.writerows(rows)
    return rows


@cache
def table():
    """{entry: its line in links.csv, with the parents as a list}"""
    with LINKS.open(encoding='utf-8', newline='') as handle:
        return {row['entry']: {**row, 'parents': row['parents'].split()} for row in csv.DictReader(handle)}


if __name__ == '__main__':
    written = write(HERE.parents[4])
    print(f"{len(written)} lines, {sum(bool(row[3]) for row in written)} with a link", file=sys.stderr)
