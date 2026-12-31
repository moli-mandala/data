"""From the words of lexicon.py to what the repository stores: rows, longer texts, links with a file of their own, an audit.

Every headword and every compound is one row.  Verb phrases and sayings are no words, so they are listed in one text
with their headword.  The names of other words in notes are written like the forms, by the sound profile `singh`.
"""
import re
from collections import defaultdict
from functools import cache, cached_property

import compounds
import extract
import lexicon
import links
import match
import relate
import words
from lexicon import short
from relate import names

KEY = 'singh'                                               # in cldf/sources.bib
FIELDS = ('Language_ID', 'Parameter_ID', 'Form', 'Gloss', 'Native', 'Phonemic', 'Notes', 'Source', 'Cognateset', 'Etymology',
          'Entry_Key', 'Variant_Of_Key', 'Borrowed_From_Key', 'Derivation_Parent_Keys', 'Tags')
TEXT_FIELDS = ('Form_ID', 'Entry_Key', 'Position', 'Kind', 'Format', 'Content', 'Source')
LINK_FIELDS = ('Form_ID', 'Etymon_ID', 'Kind', 'Rank', 'Status', 'Source', 'Notes', 'Pos')
AUDIT_FIELDS = ('Entry', 'Kind', 'Copy_Roman', 'Copy_Gurmukhi', 'Correction', 'Read_As', 'Entry_Key', 'Stored_As', 'Links', 'Link_Rule',
                'Considered', 'References')
NOTHING = {'kind': '', 'parents': [], 'lender': '', 'rule': '', 'considered': ''}
TAGS = {'diminutive': 'diminutive', 'causative': 'caus', 'feminine': 'f', 'masculine': 'm', 'singular': 'sg', 'plural': 'pl', 'nominative': 'nom', 'genitive': 'gen',
        'oblique': 'obl', 'instrumental': 'instr', 'vocative': 'voc', 'ablative': 'abl', 'present': 'pres', 'past': 'pret', 'future': 'fut', 'imperative': 'impv', 'participle': 'participle'}
DIALECTS = {'M': 'Multani', 'Pot': 'Pothohari', 'K': 'Kangra'}


MORE = re.compile(r"[,:]|(?: (?:on|in|into|of|over|to|by|from|with|for|at))? (?:which|who|whose|that|where|when|(?<!than )is|found|common|commonly|uncommon|not|rare|"
                  r"used|occurring|cultivated|growing|occasionally|frequently|abundant|largely)\b")


def subject(meaning):
    """What a remark is about, in few words: `A tree (Shorea robusta, Nat. Ord. ...) which grows in the hills` is `A tree (Shorea robusta)`."""
    pieces = re.split(r'(?:;|(?<=plants):)\s+(?![^()]*\))', re.sub(r'^\([Ll]it[^()]*\)\s*', '', meaning.rstrip('. ')))
    last = next((piece for piece in reversed(pieces) if not re.match(r'\([a-z]\)', piece)), meaning)
    last = re.sub(r'\(([^(),;]*)[,;][^()]*\)', r'(\1)', last)
    end = MORE.search(last, 8)
    return last[:end.start()] if end else last


def prose(remarks, last):
    """What the book tells about a word.  A remark names the meaning that it is about, unless it is the only one and about the last meaning."""
    if len(remarks) == 1 and remarks[0][0] in ('', last):
        return remarks[0][1]
    return ' '.join(f'[{subject(meaning)}] ' * bool(meaning) + remark + '.' * (n < len(remarks) - 1 and remark[-1:] not in '.!?”"')
                    for n, (meaning, remark) in enumerate(remarks))


class Book:
    """The words of the dictionary with their links."""

    def __init__(self, repository):
        self.articles = words.articles()
        self.items = lexicon.load(self.articles)
        self.spell = match.converter(repository, 'singh')
        self.main = {}                                      # key of an item: the main spelling of the word
        self.members = defaultdict(list)                    # key of a main spelling: all spellings
        for main, variants in lexicon.families(self.items, lambda item: ' '.join(self.link(item)['parents'])):
            for item in (main, *variants):
                self.main[item.key] = main
        for item in self.items:
            if not item.words:
                self.main[item.key] = item.head or item
            self.members[self.main[item.key].key].append(item)
        self.by_article = defaultdict(list)
        for item in self.items:
            self.by_article[id((item if item.words else item.under).words.article)].append(item)

    @staticmethod
    def link(item):
        return links.table().get(short(item.key), NOTHING)

    @staticmethod
    def written(item):
        """The spelling of a word, with the hyphens that it is printed with."""
        return item.roman.replace(' ', '-') if item.hyphen else item.roman

    def show(self, name):
        """A name in a note: in italics, and spelled like the forms."""
        return f'*{self.spell(name.lower())}*'

    def show_all(self, found):
        return ', '.join(dict.fromkeys(self.show(name) for name in found))

    # ------------------------------------------------------------ how words hang together

    def base(self, item):
        """The word that an item is made from, by the book's own statement: (item, 'diminutive' and so on) or (None, '')."""
        for kind, _, label, other in item.links:
            if kind == 'form' and label != 'for' and other and other.key in self.main and other.language == item.language and self.formed(item, label):
                other = self.main[other.key]
                if other is not self.main[item.key]:
                    return other, label
        if item.under:
            others = [head for head in self.by_article[id(item.under.words.article)] if head.words and head.language == item.language]
            head = item.under if item.under.language == item.language else others[0] if others else None
            if head:
                return self.main[head.key], 'under'
        return None, ''

    @staticmethod
    def formed(item, label):
        """`BHAR Imper. of Bharná; fulness` names a second word: the noun is no imperative."""
        of_verb = {'imperative', 'participle', 'tense', 'past', 'future'} & set(label.split())
        return not label.startswith('also') and not (of_verb and lexicon.KINDS & set(item.info['tags']) - {'verb'})

    @staticmethod
    def of(label):
        """`diminutive of X`, but `from X` and `for X`"""
        return label if label in ('from', 'for') else f'{label} of'

    def lenders(self, item):
        """The languages that the word was borrowed from, None if the word is inherited or nothing is said."""
        link = self.link(self.main[item.key])
        if link['kind'] == 'reflex':
            return None
        found = [link['lender']] if link['lender'] else [name for other in self.members[self.main[item.key].key] for name in other.info['loan']]
        return list(dict.fromkeys(found)) if found or link['kind'] == 'borrowed' else None

    # ------------------------------------------------------------ the fields of a row

    def gloss(self, item):
        """The meaning, or that of the main spelling, or what the word is made from."""
        if item.gloss:
            return item.gloss
        for kind, name, label, other in item.links:
            if kind == 'form':
                meaning = re.split(r'; |(?<!\()\. ', other.gloss)[0] if other and other.gloss else ''
                return f"{self.of(label)} {self.show(self.written(other) if other else name).strip('*')}" + (f' (‘{meaning}’)' if meaning else '')
        return self.gloss(self.main[item.key]) if self.main[item.key] is not item else ''

    def notes(self, item):
        """What the entry says besides the meaning, in plain English."""
        out, made = [], self.gloss(item) if not item.gloss else ''
        said, bases, groups = {'same': 'same as', 'see': 'see', 'with': 'used with'}, [other for kind, *_, other in item.links if kind == 'form'], {}
        for kind, name, scope, other in item.links:
            if kind in ('same', 'see') and other and other.key in self.main and self.main[other.key] is self.main[item.key]:
                continue                                    # another spelling of this word, which its link tells already
            if kind == 'form' and made.startswith(self.of(scope)) or kind == 'see' and other and other in bases:
                continue
            label, scope = (said[kind], scope) if kind != 'form' else (('' if self.formed(item, scope) or scope.startswith('also') else 'also ') + self.of(scope), '')
            named = other and not (other.under and relate.apart(other.roman, name) > lexicon.REFERENCE)     # not a compound that stands under that name
            groups.setdefault((label, scope), []).append(self.show(self.written(other) if named else name))
        for (label, scope), found in groups.items():
            out.append(f"{label} {', '.join(dict.fromkeys(found))}" + (f' ({scope})' if scope else ''))
        if item.beside and self.main[item.beside.key] is not self.main[item.key]:
            out.append(f'explained together with {self.show(self.written(item.beside))}')
        if item.info['plural']:
            out.append('plural ' + self.show_all(name for text in item.info['plural'] for name in names(text)))
        out += [self.verb_forms(text) for text in item.info['parts']]
        if item.info['v']:
            out.append('also said with v')
        out += [text[0].lower() + text[1:] for text in item.info['usage']]
        if item.under and item.under.language != item.language and not self.base(item)[0]:
            out.append(f'given under {self.show(self.written(item.under))}')
        return '; '.join(dict.fromkeys(out))

    LABEL = re.compile(r'\b(pres(?:ent)? par[tṭ][ií]ciple|past par[tṭ][ií]ciple|future|passive|obl|pl|fem)\b[\s,.:;]*', re.I)

    def verb_forms(self, text):
        """`Present participle: phardá; Future: pharsáṇ` with the forms in our spelling."""
        out, cuts = [], [*self.LABEL.finditer(text)]
        for found, after in zip(cuts, [*(cut.start() for cut in cuts[1:]), len(text)]):
            label = {'obl': 'oblique', 'pl': 'plural', 'fem': 'feminine', 'present partíciple': 'present participle', 'past partíciple': 'past participle'}.get(
                found[1].lower().replace('ṭ', 't'), found[1].lower())
            out.append(f"{label} {self.show_all(names(text[found.end():after].strip(' .,:;')))}")
        assert out, text
        return ', '.join(out)

    def tags(self, item):
        out = list(item.info['tags'])
        for kind, _, label, _ in item.links:
            if kind == 'form' and self.formed(item, label):
                persons = [term[0] for term in label.split() if term in ('1st', '2nd', '3rd')]
                found = [TAGS[term] for term in label.split() if term in TAGS]
                out += [person + number for person in persons for number in ('sg', 'pl') if number in found] + [tag for tag in found if not persons or tag not in ('sg', 'pl')]
        if ' ' in self.written(item):
            out.append('multiword-expression')
        elif item.under or item.hyphen:
            out.append('compound')
        lenders = self.lenders(item)
        if lenders is not None:
            out += ['loanword', *(f'loan:{name}' for name in lenders)]
            if 'as perhaps a loan' in self.link(self.main[item.key])['rule']:
                out.append('uncertain')
        if item.language in words.DIALECT_TAGS:
            out.append(words.DIALECT_TAGS[item.language])
        return ' '.join(dict.fromkeys(out))

    def row(self, item):
        """(row, links for the file of links)"""
        row = dict.fromkeys(FIELDS, '') | {
            'Language_ID': item.language, 'Form': self.written(item).lower(), 'Gloss': self.gloss(item), 'Native': ', '.join(item.native), 'Notes': self.notes(item),
            'Source': f'{KEY}[p. {item.page}]', 'Etymology': '; '.join(text[0].upper() + text[1:] for text in item.info['etymology']),
            'Entry_Key': item.key, 'Tags': self.tags(item)}
        link, extra = self.link(item), []
        if self.main[item.key] is not item:
            row['Variant_Of_Key'] = self.main[item.key].key
        elif link['parents']:
            first = link['parents'][0]
            if len(link['parents']) > 1 or first.startswith('f_') or link['kind'] == 'borrowed' and '-' in first:
                extra = [(parent, link['kind'], n, link['rule']) for n, parent in enumerate(link['parents'], 1)]
            elif link['kind'] == 'borrowed':
                row['Borrowed_From_Key'] = f'id:{first}'
            else:
                row['Parameter_ID'] = first
        elif self.base(item)[0]:
            row['Derivation_Parent_Keys'] = self.base(item)[0].key
        return row, extra

    # ------------------------------------------------------------ longer texts

    def shown(self, item):
        """The spelling of a word that carries its longer texts: the main one, or the first one if the main one is another entry."""
        main = self.main[item.key]
        if not item.words:
            return main
        spellings = [other for other in self.by_article[id(item.words.article)] if other.words is item.words and self.main[other.key] is main]
        return main if main in spellings else spellings[0]

    def texts(self, item):
        """[(kind, format, content)] for what the book tells about the thing, and for the phrases and sayings of a headword."""
        out = []
        if item.info['remark'] and self.shown(item) is item:
            out.append(('source-note', 'text', prose(item.info['remark'], item.info['last'])))
        lines = self.phrases[0].get(item.key)
        if lines:
            out.append(('usage', 'markdown', '\n'.join(f'- {line}' for line in lines)))
        return out

    @cached_property
    def phrases(self):
        """({key of a headword: its phrases and sayings, each a line of markdown}, {article: what became of each of them})"""
        lines, became = defaultdict(list), defaultdict(list)
        for article in self.articles:
            heads = self.first_items(article)
            line_of = None                                  # the line that a further sense belongs to
            for n, run in enumerate(article.runs):
                if run.get('gap'):
                    continue
                if run.get('continues'):
                    if line_of:
                        lines[line_of][-1] += ';' + self.meaning(run)
                        became[id(article)].append((n + 1, 'further sense', line_of, run))
                    continue
                line_of = None
                if run['words'] and not lexicon.is_verb(run):
                    continue
                line_of = self.shown(lexicon.holder(article, heads, n)).key
                lines[line_of].append(self.phrase(run, article) if run['words'] else self.saying(run))
                became[id(article)].append((n + 1, 'verb phrase' if run['words'] else 'saying', line_of, run))
        return lines, became

    def first_items(self, article):
        """The words of the first headword of an article."""
        first = article.members[0]
        return [item for item in self.by_article[id(article)] if item.words and (item.page, item.number) == (first.page, first.number)]

    def phrase(self, run, article):
        """`*ādar karnā* ‘to treat with respect’`"""
        first = article.members[0]
        read = compounds.alternates(run['words'], [member.roman for member in article.members], f'{first.page}.{first.number}')
        label = ', '.join(DIALECTS[name] for name in run['dialects'])
        return ' or '.join(self.show(name) for name in read) + (f' ({label})' if label else '') + self.meaning(run)

    def meaning(self, run):
        info = words.about([lexicon.sense(run)])
        out = f" ‘{info['gloss']}’" if info['gloss'] else ''
        for kind, label in (('same', 'same as'), ('see', 'see'), ('with', 'used with')):
            if info[kind]:
                out += f"; {label} {self.show_all(name for text in info[kind] for name in names(text))}"
        for text in info['form']:
            label, _, named = text.rpartition(' of ')
            out += f'; {self.of(label)} {self.show_all(names(named))}'
        out += ''.join(f'; {text}' for text in info['etymology'])
        return out + ''.join(f'. {text}' for _, text in info['remark'])

    WORD = re.compile(r"[^\W\d_](?:[\w'’\u0300-\u036f-]*[\w\u0300-\u036f])?")

    def saying(self, run):
        """`*mū̃h dekʰke mukkā mārīe*. ...`: the words of the saying are in italics in the book, its translation is not."""
        text, style = run['text'], run['style']
        end = next((found.start() for found in self.WORD.finditer(text) if 'i' not in style[found.start():found.end()] and found[0] not in ('or', 'and')), len(text))
        found = re.search(r'[\s.,;(]+(?:[Ll]i[tṭ]|met|i\. ?e)\b', text[:end]) or not re.search(r'[.!?;:”"]\s*$', text[:end]) and \
            re.search(r'(?<=[.!?])\s+(?=(?:\S+\s+){1,3}\(?$)', text[:end])      # in italics too, but no part of the saying
        end = found.start() if found else end
        lead = re.match(r'(.*[\w\u0300-\u036f])?', text[:end], re.S)[0]
        rest = re.sub(r'\s*[—:-]*\s*\bProv(?:erb)?\b[.,]*\s*$', ' — Proverb', text[len(lead):])
        rest = re.sub(r'\s*[—:-]*\s*\bProv(?:erb)?\b[.,]*\s*(?:—\s*)?(?=[\w(“"])', ' — Proverb: ', rest)
        rest = re.sub(r'\s*—\s*', ' — ', rest).rstrip()
        shown = self.WORD.sub(lambda found: self.spell(found[0].lower()), lead)
        see = ''.join(f'; see {self.show(name)}' for text in run.get('see', ()) for name in names(text))
        return (f'*{shown}*' if shown else '') + rest + see


def build(repository, form_id):
    """(rows, texts, links, audit), each a list of dicts.  `form_id(key, n)` gives the permanent ID of the row with number n."""
    book = Book(repository)
    rows, texts, extra, audit = [], [], [], []
    for article in book.articles:
        for item in book.by_article[id(article)]:
            row, more = book.row(item)
            for parent, kind, rank, rule in more:
                source = f"CDIAL[{parent.split('-')[0]}];{row['Source']}" if parent[0] != 'f' else f"CDIAL;{row['Source']}"
                extra.append(dict(zip(LINK_FIELDS, (form_id(item.key, len(rows)), parent, kind, str(rank), 'accepted', source, rule, ''))))
            rows.append(row)
            for position, (kind, form, content) in enumerate(book.texts(item), 1):
                texts.append(dict(zip(TEXT_FIELDS, ('', item.key, str(position), kind, form, content, row['Source']))))
        audit += audited(book, article)
    return rows, texts, extra, audit


def audited(book, article):
    """One line for every headword, compound, phrase and saying of an article, with what became of it."""
    copies = extract_copies()
    out = []
    for item in book.by_article[id(article)]:
        link = book.link(item)
        main = book.main[item.key]
        base = book.base(item)[0]
        stored = f'variant of {short(main.key)}' if main is not item else 'linked' if link['parents'] else \
            f'formed from {short(base.key)}' if base else 'without a link'
        place, copy = f'{item.page}.{item.number}', ('', '', '')
        if item.words:
            copy = copies[place]
        refs = ' | '.join(f"{kind} {name}" + (f' ({scope})' if scope else '') + (f' > {short(other.key)}' if other else ' > ?' if kind != 'with' else '') for kind, name, scope, other in item.links)
        out.append(dict(zip(AUDIT_FIELDS, (short(item.key), 'headword' if item.words else 'compound', *copy, book.written(item), item.key, stored,
                                           ' '.join(link['parents']) and f"{link['kind']} {' '.join(link['parents'])}", link['rule'], link['considered'], refs))))
    for member in article.members:
        for place in member.merged:
            out.append(dict(zip(AUDIT_FIELDS, (place, 'headword', *copies[place], member.roman, member.key, 'the same word as the entry before it', '', '', '', ''))))
    first = article.members[0]
    told = {n: (kind, key, run['words'], 'in the usage text') for n, kind, key, run in book.phrases[1][id(article)]}
    before = []                                             # the compounds of the run before
    for n, run in enumerate(article.runs, 1):
        items = [item for item in book.by_article[id(article)] if not item.words and item.key.split(':c')[1].split(':')[0] == str(n)]
        if run.get('gap'):
            told[n] = ('later sense', out[0]['Entry_Key'], '', 'a sense of the headword')
        elif run.get('continues') and n not in told:
            told[n] = ('further sense', before[0].key, '', 'in the meaning of the compound before it')
        assert bool(items) != (n in told), (short(book.by_article[id(article)][0].key), n)
        before = items or before
    for n, (kind, key, words_of, stored) in sorted(told.items()):
        out.append(dict(zip(AUDIT_FIELDS, (f'{first.page}.{first.number}:c{n}', kind, words_of, '', '', '', key, stored, '', '', '', ''))))
    return out


@cache
def extract_copies():
    """{entry: (roman and Gurmukhi of DSAL's copy, what was corrected)}"""
    fixed, out = {(int(row['page']), row['entry']): row for row in extract.table(extract.HEADWORDS)}, {}
    for entry in extract.entries():
        row = fixed.get((entry.page, entry.number))
        out[f'{entry.page}.{entry.number}'] = (row['copy_roman'], row['copy_gurmukhi'], row['decision']) if row else (entry.roman, entry.gurmukhi, '')
    return out
