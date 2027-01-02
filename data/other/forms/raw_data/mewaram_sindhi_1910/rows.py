"""Build the installed rows and the entry texts from the words of the book."""
import re
from collections import defaultdict

from link import CLAUDE, Link
from model import INFLECTED, IRREGULAR, alike, bare, classes, clean, content, holds, shared, stem

KEY = 'mewaram1910'
FORM_FIELDS = ['Language_ID', 'Parameter_ID', 'Form', 'Gloss', 'Native', 'Phonemic', 'Notes', 'Source', 'Cognateset', 'Etymology',
               'Entry_Key', 'Variant_Of_Key', 'Borrowed_From_Key', 'Derivation_Parent_Keys', 'Tags', 'Link_Source']
TEXT_FIELDS = ['Form_ID', 'Entry_Key', 'Position', 'Kind', 'Format', 'Content', 'Source']
DIALECT = {'lower': 'dialect:S:la:Lari', 'upper': 'dialect:S:mewaram1910-upper-sind:Upper%20Sind'}
SPLIT = {name for name, (tags, _) in INFLECTED.items() if set(tags.split()) & {'pp', 'pret', 'participle'}}
UNSURE = 'short vowels not printed, supplied by comparison'
LENT = {'corruption of English': 'English', 'marked “Biluchi”': 'Balochi'}              # what the book says of a word -> the lender
SHORT = str.maketrans('āīūeoĩũãẽõ', 'aiuiuiuaiu', '\u0303\u0304')                         # a longer word may shorten the vowels of its base


def ordered(tags):
    return ' '.join(dict.fromkeys(t for t in tags if t))


class Rows:
    def __init__(self, book, readings, linker):
        self.book, self.say, self.linker = book, readings, linker
        self.words = book.words
        self.forms, self.texts = [], []
        self.links = {}                                  # key -> Link
        self.remarks = defaultdict(list)                 # key -> what the audit says about the row
        self.made = defaultdict(list)                    # (page, number) -> keys of its rows
        self.about = defaultdict(list)                   # (key, kind) -> texts
        self.lost = []                                   # phrases under a word that has no row

    # ------------------------------------------------------------ which word is which
    def root(self, word):
        """the word that a spelling variant or an inflected form belongs to in the end"""
        seen = {word.key}
        while word.variant_of in self.words and word.variant_of not in seen:
            word = self.words[word.variant_of]
            seen.add(word.key)
        return word

    def variants(self):
        """{key of the main word: the words that are other spellings of it}"""
        out = defaultdict(list)
        for word in self.words.values():
            if word.variant_of and word.relation not in INFLECTED:
                out[self.root(word).key].append(word)
        return out

    def spellings(self, word):
        """[(form, kind)]: the main form first; kind is '' or colloquial, upper, lower"""
        return [(form, '') for form in word.forms] + list(word.also)

    # ------------------------------------------------------------ links
    def link(self):
        spelled = self.variants()
        for word in self.words.values():
            if word.variant_of:
                continue
            readings = [self.say(f, word.at) for f, _ in self.spellings(word) if alike(f, word.forms[0])] or [self.say(word.forms[0], word.at)]
            readings += [self.say(v.forms[0], v.at) for v in spelled[word.key]]
            self.links[word.key] = self.linker.link(self.short(word.key), list(dict.fromkeys(readings)), word.gloss)
        for word in self.words.values():                 # muo 'dead' is the participle of maraṇu, but it continues another word
            if word.variant_of and (word.relation in SPLIT or word.relation not in INFLECTED):
                host = self.links.get(self.root(word).key, Link())
                link = self.linker.link(self.short(word.key), [self.say(word.forms[0], word.at)], word.gloss)
                if self.elsewhere(link, host, word.relation in SPLIT):
                    self.links[word.key] = link
                    self.remarks[word.key].append(f'kept apart from {self.short(word.variant_of)}: CDIAL has it under another entry')
                    if word.relation not in SPLIT:
                        word.notes.append(f'= <i>{self.say(self.words[word.variant_of].forms[0], self.words[word.variant_of].at)}</i>')
                    word.variant_of = ''

    def elsewhere(self, link, host, participle=False):
        """Whether CDIAL prints this very form under another entry than the main word: ukhelaṇu beside ukholaṇu 'to untie'"""
        if participle:
            return bool(link.parent) and self.linker.root(link.parent) != self.linker.root(host.parent)
        if link.kind == 'reflex' and host.kind == 'borrowed' and link.parent == host.parent:
            return True                                  # nīru 'indigo' is inherited, nīlu is not
        roots = {self.linker.root(parent) for parent in (host.parent, *(other for other, _ in host.others)) if parent}
        return (bool(link.parent) and link.rule.startswith(('same word and meaning', 'decided'))
                and self.linker.root(link.parent) not in roots and (bool(roots) or host.rule.startswith('no link')))

    def short(self, key):
        return key.removeprefix(KEY + ':')

    # ------------------------------------------------------------ the words of one article
    def families(self):
        """The headword is often the longer word. So a causative comes from the simple verb that stands beside it (bhij̄āiṇu 'to wet' from
        bhij̄aṇu 'to get wet'), and a word that leads to no origin comes from a word of its article that has one (roka 'prevention' from
        rokaṇu 'to stop')"""
        articles = defaultdict(list)
        for word in self.words.values():
            articles[word.at].append(word)
        for words in articles.values():
            for word in words:
                base = self.simple(word, words) if self.loose(word) else None
                if base and word.parents != [base.key]:
                    base.parents = [key for key in base.parents if key != word.key]
                    if word.key not in self.back(base):
                        word.parents = [base.key]
                        self.book.chosen.add(word.key)
                        self.remarks[word.key].append(f'causative of {self.short(base.key)}, which stands in the same article')
            for word in sorted(words, key=lambda w: w.role != 'head'):
                if not self.loose(word) or any(self.links.get(key, Link()).parent for key in self.back(word)):
                    continue
                hosts = [w for w in words if w is not word and not w.variant_of and self.links[w.key].parent and ' ' not in w.forms[0].strip()
                         and holds(word, w) and word.key not in self.back(w) and (self.vowel(word) == self.vowel(w) or shared(word.gloss, w.gloss))]
                if hosts:
                    host = min(hosts, key=lambda w: (-len(shared(word.gloss, w.gloss)), len(stem(w.forms[0])), 'verb' not in w.tags, w.key))
                    word.parents = [host.key]
                    self.book.chosen.add(word.key)
                    self.remarks[word.key].append(f'made from {self.short(host.key)}, the word of the same article that has an origin')

    def loose(self, word):
        """one written word without an origin of its own, for which nothing is decided by hand"""
        return not (word.variant_of or self.links[word.key].parent or word.key in self.book.decided or ' ' in word.forms[0].strip())

    def roman(self, word):
        return self.say(word.forms[0], word.at)

    def simple(self, word, words):
        """the verb in -aṇu from which a verb in -āiṇu is made"""
        if 'verb' not in word.tags or not self.roman(word).endswith('āiṇu'):
            return None
        root = self.roman(word)[:-4].translate(SHORT)
        found = [w for w in words if w is not word and 'verb' in w.tags and not w.variant_of and self.roman(w).endswith('aṇu')
                 and self.roman(w)[:-3].translate(SHORT) == root]
        return min(found, key=lambda w: (not self.links[w.key].parent, -len(shared(word.gloss, w.gloss))), default=None)

    def vowel(self, word):
        return re.search('[aiu]|$', self.roman(word).translate(SHORT))[0]

    def back(self, word):
        """the word and those that it goes back to, not beyond a word with an origin: its row names no parent"""
        todo, seen = [word.key], []
        while todo:
            key = todo.pop()
            if key in self.words and key not in seen:
                seen.append(key)
                if not self.links.get(key, Link()).parent:
                    todo += [self.words[key].variant_of, *self.words[key].parents]
        return seen

    # ------------------------------------------------------------ rows
    def source(self, word):
        return ';'.join(dict.fromkeys(f'{KEY}[p. {page}, entry {number}]' for page, number, _ in word.places))

    def add(self, word, key, form, tags, notes, **values):
        roman = self.say(form, word.at)
        if self.say.doubtful(form, word.at) or '?' in roman:
            tags, notes = [*tags, 'uncertain'], [*notes, UNSURE]
        gloss = word.senses.get(clean(form), word.gloss)
        row = dict.fromkeys(FORM_FIELDS, '') | dict(Language_ID='S', Form=roman, Gloss=gloss, Native=clean(form), Source=self.source(word),
                                                    Entry_Key=key, Notes='; '.join(dict.fromkeys(notes)), Tags=ordered(tags)) | values
        self.forms.append(row)
        self.made[word.at[:2]].append(key)
        return row

    def build(self):
        self.link()
        self.families()
        for word in self.words.values():
            self.main(word)
            self.alternates(word)
        self.phrases()
        self.check()

    def main(self, word):
        link = self.links.get(word.key, Link())
        notes = list(word.notes) + [f'used with <i>{self.say(f[0], word.at)}</i>' for kind, f, _ in word.texts if kind == 'beside']
        tags = self.tags(word, word.forms[0]) + [DIALECT[name] for name in word.region if name in DIALECT] + link.tags
        for remark, lender in LENT.items():
            tags += ['loanword', f'loan:{lender}'] if any(text.startswith(remark) for text in word.origin) else []
        values = {'Etymology': '; '.join(self.origin(word))}
        if word.variant_of:
            values['Variant_Of_Key'] = word.variant_of
            if word.relation not in INFLECTED or word.relation in ('corruption', 'contraction'):
                tags.append('alternate')
        elif link.sidecar:
            pass
        elif link.parent:
            values |= self.linker.cells(link)
        elif word.parents:
            values |= {'Derivation_Parent_Keys': '|'.join(word.parents), 'Link_Source': CLAUDE * (word.key in self.book.chosen)}
            tags += ['compound'] * (len(word.parents) > 1)
        self.add(word, word.key, word.forms[0], tags, notes, **values)
        self.words_about(word)

    def tags(self, word, form):
        """word class and form; a form of several written words is marked as one"""
        tags = list(word.tags)
        if ' ' in clean(form).strip():
            tags.append('conjunct-verb' if 'verb' in tags and bare(form).endswith('ڻ') else 'multiword-expression')
        return tags

    def origin(self, word):
        """what the book itself says about the origin of the word"""
        said = [text for text in word.origin if '?' not in text]
        for kind, forms, _ in word.texts:
            if kind == 'spelling':
                said.append(f'<i>{self.say.quoted(forms[0], word.at)}</i> {clean(forms[0])}'.replace('<i></i> ', ''))
        return said

    def alternates(self, word):
        """the other spellings that the article prints; a word that is no spelling of the first one gets a row of its own"""
        main, shown, count = word.forms[0], {self.linker.spelled(self.say(word.forms[0], word.at))}, 0
        for form, kind in self.spellings(word)[1:]:
            roman = self.linker.spelled(self.say(form, word.at))
            if roman in shown:
                continue
            twin = self.twin(word, form)
            if twin:
                self.remarks[word.key].append(f'{clean(form)} has its own article: {self.short(twin.key)}')
                continue
            shown.add(roman)
            count += 1
            key, tags = f'{word.key}:variant:{count}', [*self.tags(word, form), 'colloquial' if kind == 'colloquial' else '', DIALECT.get(kind, '')]
            link = self.linker.link(self.short(key), [self.say(form, word.at)], word.senses.get(clean(form), word.gloss))
            if (alike(form, main) or word.relation in IRREGULAR) and not self.elsewhere(link, self.links.get(self.root(word).key, Link()), word.relation in SPLIT):
                self.add(word, key, form, [*tags, 'alternate'], [], Variant_Of_Key=self.root(word).key if not word.relation else word.key)
                continue
            self.links[key] = link
            self.add(word, key, form, tags + link.tags, [f'= <i>{self.say(main, word.at)}</i>'],
                     **self.linker.cells(link) if link.parent and not link.sidecar else {})

    def twin(self, word, form):
        """the word that stands for this spelling, with the same meaning, in an article of its own"""
        root, said = self.root(word).key, self.linker.spelled(self.say(form, word.at))
        for other in self.book.table.get(('letters', bare(form)), ()):
            if other.key == word.key or other.key not in self.words or self.linker.spelled(self.say(other.forms[0], other.at)) != said:
                continue
            if self.root(other).key == root or classes(other) & classes(word) and content(word.gloss) <= content(other.gloss):
                return other
        return None

    # ------------------------------------------------------------ texts
    def quote(self, form, at):
        roman = self.say.quoted(form, at)
        return f'*{roman}* {clean(form)}' if roman else clean(form)

    def words_about(self, word):
        lines = defaultdict(list)
        for kind, forms, meaning in word.texts:
            named = ' or '.join(self.quote(f, word.at) for f in forms)
            if kind == 'usage':
                lines['usage'].append(named + (f' ‘{meaning}’' if meaning else ''))
            elif kind == 'see':
                lines['cross-reference'].append('see ' + named)
            elif kind in ('compare', 'opposite'):
                lines['comparison'].append(('cf. ' if kind == 'compare' else 'opposite: ') + named)
        for kind, texts in lines.items():
            for text in dict.fromkeys(texts):
                self.about[word.key, kind].append(text)

    def phrases(self):
        """the phrases go under the word that they are printed with"""
        for key, at, forms, meaning in self.book.phrases:
            key = self.book.kept(key)
            if key not in self.words:
                self.lost.append((key, at, forms, meaning))
                continue
            named = ' or '.join(self.quote(f, at) for f in forms)
            text = named + (f' ‘{meaning}’' if meaning else '')
            if text not in self.about[key, 'usage']:
                self.about[key, 'usage'].append(text)
        order = {row['Entry_Key']: (n, row['Source']) for n, row in enumerate(self.forms)}
        kinds = ['usage', 'comparison', 'cross-reference']
        for (key, kind), texts in sorted(self.about.items(), key=lambda x: (order[x[0][0]][0], kinds.index(x[0][1]))):
            content = texts[0] if len(texts) == 1 else '\n'.join('- ' + text for text in texts)
            self.texts.append(dict(zip(TEXT_FIELDS, ('', key, kinds.index(kind) + 1, kind, 'markdown', content, order[key][1]))))

    # ------------------------------------------------------------ checks
    def check(self):
        keys = {row['Entry_Key'] for row in self.forms}
        assert len(keys) == len(self.forms), 'an Entry_Key is used twice'
        up = {row['Entry_Key']: [k for k in (row['Variant_Of_Key'], *row['Derivation_Parent_Keys'].split('|')) if k] for row in self.forms}
        for key, parents in up.items():
            assert all(parent in keys for parent in parents), key
            todo, seen = list(parents), set()
            while todo:
                parent = todo.pop()
                assert parent != key, f'{key} goes back to itself'
                if parent not in seen:
                    seen.add(parent)
                    todo += up[parent]
