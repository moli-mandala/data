"""Decide which CDIAL entry a Sindhi word belongs to.

Mewaram names no origins, so a word is linked where Turner's CDIAL prints the same Sindhi word:

1. ``links.csv``: decisions made by reading both books, for words that the two spell differently or explain with other
   words, for homonyms, and for look-alikes that are no match.
2. The same spelling, after the sound profile, and a word in common in the two meanings. The letters ٽ and ڊ also stand
   for *ṭr* and *ḍr*, which only Turner writes out: the book's *puṭu* 'son' is his *puṭru*.
3. The same spelling, where the meaning agrees with that of the entry or of its other words.
4. The same spelling under several entries that all fit: the entry whose Sindhi word is closest in meaning comes first,
   the others are kept as second choices.

CDIAL often lists a loan among the inherited words. ``loans.csv`` holds the Sindhi words that Turner's text calls loans
("H. X → S. Y"), with the lender where he names one, and nine that are loans by their sounds; they count as borrowed.
Look-alikes that are not linked go into the audit. Turner's words are those of ``turner-words.csv`` (see ``turner.py``).
"""
import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from turner import LANGUAGE, LENDERS, MATCH, Turner

HERE = Path(__file__).resolve().parent
NAMED = (*LENDERS, 'Sanskrit', 'Persian', 'Bihari')                                         # a tag loan:<name> each
CLAUDE = 'claude-opus-5-6'                                                                  # cldf/sources.bib; it made links.csv and loans.csv


@dataclass
class Link:
    parent: str = ''                                     # a CDIAL entry, or the lender's word (f_…)
    kind: str = ''                                       # reflex or borrowed
    others: list = field(default_factory=list)           # second choices: (parent, kind)
    rule: str = ''
    word: str = ''                                       # CDIAL's Sindhi word, if it is spelled differently
    lender: str = ''
    remark: str = ''                                     # what loans.csv says of the loan
    uncertain: bool = False
    rejected: list = field(default_factory=list)

    @property
    def sidecar(self):
        """Whether the etymology sidecar has to hold the link: a lender's word, several entries, or an uncertain link."""
        return self.parent.startswith('f_') or bool(self.others) or self.uncertain and bool(self.parent)

    @property
    def judged(self):
        """Whether it takes more than Turner's own word: the two books differ in spelling or meaning, or only the sounds show the loan."""
        return not self.rule.startswith('same word and meaning') or self.remark.startswith('judged by')

    @property
    def tags(self):
        """loanword, and the lender where the book names one language"""
        if self.kind != 'borrowed' and not self.lender:
            return []
        return ['loanword', *(f'loan:{name}' for name in [self.lender] if name in NAMED)]


class Linker:
    def __init__(self, convert, folder=HERE):
        self.cdial, self.convert = Turner(folder), convert
        self.loans = {}                                  # spelling -> rows of loans.csv
        with open(folder / 'loans.csv', encoding='utf-8', newline='') as handle:
            for row in csv.DictReader(handle):
                self.loan(row)
        with open(folder / 'links.csv', encoding='utf-8', newline='') as handle:
            self.fixed = {(row['key'], row['form']): row for row in csv.DictReader(handle)}
        self.used = set()
        self.with_r = defaultdict(list)                  # puṭu -> puṭru: ٽ and ڊ are also read ṭr and ḍr, and Turner writes that r
        for language, spelled in list(self.cdial.words):
            if language == LANGUAGE and re.search('[ṭḍ]r', spelled):
                self.with_r[re.sub('([ṭḍ])r', r'\1', spelled)].append(spelled)

    # ------------------------------------------------------------ loans.csv
    def loan(self, row):
        """mark CDIAL's word as a loan, or add the word that Turner names in the text only"""
        spelled = MATCH.spelling(row['word'])
        source = self.lenders_word(row) or row['entry']
        row = dict(row, source=source)
        self.loans.setdefault(spelled, []).append(row)
        words = self.cdial.words[LANGUAGE, spelled]
        mine = [i for i, word in enumerate(words) if self.root(word.parent) == row['entry']]
        for i in mine:                                   # without a lender's word here, that of the tables stays
            word = words[i]
            if source.startswith('f_') or not word.parent.startswith('f_'):
                words[i] = replace(word, parent=source, kind='borrowed')
        if not mine:
            if not row['gloss']:
                raise SystemExit(f'loans.csv: CDIAL has no Sindhi word {row["word"]} under {row["entry"]}')
            words.append(MATCH.Word('', row['word'], row['gloss'], source, 'borrowed'))

    def lenders_word(self, row):
        """the ID of the word that it was borrowed from, if CDIAL prints that: `kajal`, or `5306 jalṇā` under another entry"""
        entry, _, form = row['lender_word'].rpartition(' ')
        if not form:
            return ''
        code, entry = LENDERS[row['lender'].split()[-1]], entry or row['entry']
        found = [w for w in self.cdial.words.get((code, MATCH.spelling(form)), []) if self.root(w.parent) == entry]
        if not found:
            raise SystemExit(f'loans.csv: CDIAL has no {row["lender"]} word {form} under {entry}')
        return min(found, key=lambda w: not w.gloss).ident                 # Turner may name it once more in passing, without a meaning

    def root(self, ident):
        """the CDIAL entry that a word, a lender's word or a numbered section belongs to"""
        seen = set()
        while ident in self.cdial.parent and ident not in seen:
            seen.add(ident)
            ident = self.cdial.parent[ident]
        return ident.split('-')[0]

    def credit(self, link, parent):
        """who made the link to `parent`"""
        return f'CDIAL[{self.root(parent)}]' + f';{CLAUDE}' * link.judged

    def cells(self, link):
        """the cells of a row that hold its link to CDIAL"""
        where = {'Parameter_ID': link.parent} if link.kind == 'reflex' else {'Borrowed_From_Key': 'id:' + link.parent}
        return where | {'Link_Source': self.credit(link, link.parent)}

    def lender(self, link, spelled):
        """the lender and the doubt that loans.csv has for the word"""
        for row in self.loans.get(spelled, ()):
            if link.kind == 'borrowed' and self.root(link.parent) == self.root(row['source']):
                link.lender, link.remark, link.uncertain = row['lender'], row['remark'], row['status'] == 'uncertain'
                if row['status'] == 'tag only':          # a loan from outside Indo-Aryan
                    link.parent, link.kind, link.rule = '', '', 'a loan, ' + row['remark']
        return link

    # ------------------------------------------------------------ one word
    def spelled(self, roman):
        return MATCH.spelling(self.convert(roman))

    def words(self, spelled):
        return self.cdial.words.get((LANGUAGE, spelled), [])

    def link(self, key, readings, gloss):
        """readings: the roman forms of the word, the main one first"""
        row = self.fixed.get((key, readings[0]))
        if row:
            self.used.add((key, readings[0]))
            return self.by_hand(row, readings)
        rejected = []
        for roman in readings:
            mine = self.spelled(roman)
            written = [mine, *self.with_r.get(mine, ())]
            found = [word for spelled in written for word in self.words(spelled)]
            if not found:
                continue
            link = self.same(found, gloss)
            if link.parent:
                spelled = next(s for s in written if any(w.parent == link.parent for w in self.words(s)))
                if roman != readings[0]:
                    link.rule += ', as ' + self.convert(roman)
                if spelled != mine:
                    link.rule += ', where it is written ' + self.words(spelled)[0].form
                return self.lender(link, spelled)
            rejected += link.rejected
        return Link(rule='same form in CDIAL with another meaning' if rejected else '', rejected=list(dict.fromkeys(rejected)))

    def by_hand(self, row, readings):
        if not row['etymon']:
            return Link(rule='no link, decided by reading: ' + row['reason'])
        spelled = MATCH.spelling(row['cdial_word']) if row['cdial_word'] else self.spelled(readings[0])
        words, chosen = self.words(spelled), []
        for etymon in row['etymon'].split('|'):          # loans.csv may have put a lender's word in place of the entry
            here = ([w for w in words if w.parent == etymon]
                    or [w for w in words if self.root(w.parent) == etymon.split('-')[0]])
            if here:
                chosen.append((here[0].parent, here[0].kind))
            elif row['cdial_word']:
                raise SystemExit(f'links.csv: CDIAL has no Sindhi word {row["cdial_word"]} under {etymon}: {row}')
            else:                                        # Turner names the word in his text only
                chosen.append((etymon, 'borrowed' if etymon.startswith('f_') else 'reflex'))
        link = Link(*chosen[0], chosen[1:], 'decided by reading: ' + row['reason'], row['cdial_word'])
        return self.lender(link, spelled)

    def same(self, found, gloss):
        """CDIAL's placing of a word of the same spelling"""
        shares, supports = MATCH.shares, self.cdial.supports
        show = self.cdial._show
        fitting = [w for w in found if w.gloss and shares(gloss, w.gloss)]
        rule = 'same word and meaning in CDIAL'
        if not fitting:
            fitting = [w for w in found if not w.gloss or not w.parent.startswith('f_') and supports(w.parent, gloss)]
            rule = 'same word in CDIAL; the meaning agrees with that of the entry'
        if not fitting:
            return Link(rejected=[show(w) for w in found])
        parents = {}
        for word in fitting:                             # the best sense of each entry
            score = self.closeness(gloss, word.gloss)
            if word.parent not in parents or score > parents[word.parent][0]:
                parents[word.parent] = (score, word.kind)
        order = sorted(parents, key=lambda p: tuple(-x for x in parents[p][0]))
        first, root = order[0], order[0].split('-')[0]
        others = [(p, parents[p][1]) for p in order[1:] if p.split('-')[0] != root]
        if others and rule.startswith('same word and'):
            rule = 'same word and meaning under several CDIAL entries'
        return Link(first, parents[first][1], others, rule, rejected=[show(w) for w in found if w.parent not in parents])

    def closeness(self, gloss, other):
        """how early a sense of `gloss` agrees with `other`, and in how many words"""
        strong = MATCH.content(other)[0]
        senses = [MATCH.content(sense)[0] & strong for sense in re.split(r'[;,]', gloss)]
        first = next((k for k, words in enumerate(senses) if words), 99)
        return -first, sum(map(len, senses))


def converter(repository, profile='mewaram-sindhi'):
    """raw spelling of the source -> the letters of Jambu, as the build makes them"""
    from segments.tokenizer import Tokenizer

    convert = Tokenizer(str(Path(repository) / f'conversion/{profile}.txt'))
    return lambda form: unicodedata.normalize('NFC', convert(form, column='IPA').replace(' ', '').replace('#', ' '))
