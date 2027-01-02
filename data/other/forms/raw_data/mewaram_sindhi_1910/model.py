"""From parsed articles to words: what each is called, what it means and which other word it belongs to.

    book = Book(articles, inside, say, decisions)
    book.follow()
    book.words        {key: Word}, in printed order
    book.merged       words that are printed twice: {key: the key of the word that stands for both}
    book.unexplained  words for which the book gives no meaning: {key: Word}
    book.doubts       references that name no word, or several: [(key, what is wrong, reference)]
"""
import csv
import difflib
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import cache

from parse import FORM, POS, bare
from render import render
from sindhi import MARKS, clean, clusters, roman, short

KEY = 'mewaram1910'

# What a form is to the word that it is printed under or that it names: (tags, words for the note)
INFLECTED = {
    'pp': ('pp', 'past participle'), 'past': ('pret', 'past tense'), 'presp': ('participle', 'present participle'), 'pl': ('pl', 'plural'),
    'imper': ('impv', 'imperative'), 'sg': ('sg', 'singular'), 'obl': ('obl', 'oblique form'), 'emph': ('emph', 'emphatic form'),
    'indic': ('', 'indicative'), 'inf': ('verb', 'infinitive'), 'future': ('fut', 'future'), 'fem': ('f', 'feminine'),
    'corruption': ('', 'corruption'), 'contraction': ('', 'contraction'),
}
DERIVED = {
    'dim': ('noun diminutive', 'diminutive'), 'n': ('noun', 'noun'), 'a': ('adj', 'adjective'), 'v': ('verb', 'verb'), 'vt': ('verb tr', 'transitive verb'),
    'vi': ('verb intr', 'intransitive verb'), 'adv': ('adv', 'adverb'), 'caus': ('verb caus', 'causative'), 'male': ('noun m', 'the male'),
    'passive': ('verb pass', 'passive'), 'interj': ('interj', 'interjection'), 'prep': ('prep', 'preposition'), 'conj': ('conj', 'conjunction'),
    'pron': ('pron', 'pronoun'), 'fruit': ('noun', 'the fruit'), 'root': ('noun', 'the root'), 'seed': ('noun', 'the seed'),
    'fibre': ('noun', 'the fibre'), 'freq': ('verb', 'frequentative'), 'comparative': ('adj', 'comparative'), 'from': ('', ''),
}
RELATED = {**INFLECTED, **DERIVED}
IRREGULAR = {'pp', 'past', 'presp', 'future', 'obl', 'pl', 'corruption'}                    # the book says so; the letters need not agree
SAID = {'n', 'a', 'v', 'vt', 'vi', 'adv', 'interj', 'prep', 'conj', 'pron'}               # only the class of the word
ORDER = ['noun', 'adj', 'adv', 'verb', 'tr', 'intr', 'caus', 'pass', 'pron', 'prep', 'conj', 'interj', 'm', 'f', 'sg', 'pl', 'obl', 'pret',
         'pp', 'participle', 'impv', 'diminutive']
CLASSES = {'noun', 'adj', 'adv', 'verb', 'pron', 'prep', 'conj', 'interj'}
VOICE = {'tr', 'intr', 'caus', 'pass'}


def kin(relation, tags):
    """the class of a form by what it is to a word with these tags: the diminutive of an adjective is an adjective too"""
    own = RELATED.get(relation, ('', ''))[0].split()
    return ['adj' if t == 'noun' and relation == 'dim' and 'adj' in tags and 'noun' not in tags else t for t in own]


@dataclass
class Word:
    key: str
    at: tuple                                       # (page, number, part) of the article
    role: str                                       # head, inner (a word that the article goes on to explain) or form (p. p., dim. ...)
    forms: list                                     # Sindhi spellings, the first is the main one
    labels: list = field(default_factory=list)
    gloss: str = ''
    tags: list = field(default_factory=list)
    owner: str = ''                                 # the word that this one is printed under
    relation: str = ''                              # what a form is to its owner
    refs: list = field(default_factory=list)
    of: list = field(default_factory=list)
    origin: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    texts: list = field(default_factory=list)       # (kind, words)
    region: list = field(default_factory=list)
    also: list = field(default_factory=list)        # (form, colloquial | upper | lower)
    senses: dict = field(default_factory=dict)      # another spelling that has one sense only -> that sense
    variant_of: str = ''
    parents: list = field(default_factory=list)
    own: bool = True                                # the book prints a meaning for it
    places: list = field(default_factory=list)      # the articles that print it
    via: str = ''                                   # the word that its meaning comes from
    named: str = ''                                 # the meaning that the book gives there for the word that it belongs to
    hosts: list = field(default_factory=list)       # further words that explain it
    goes: list = field(default_factory=list)        # [(key of the word that it refers to, same | ref)], where split() found it
    status: list = field(default_factory=list)      # for the audit


# ---------------------------------------------------------------- verb phrases
VERBS = sorted('ڪرڻ ٿيڻ ٿئڻ ڏيڻ ڎيڻ پوڻ ڪڍڻ هڻڻ اچڻ کائڻ رکڻ وجهڻ مارڻ وٺڻ پائڻ لڳڻ هئڻ وڃڻ هيڻ کڻڻ'.split(), key=len, reverse=True)
WHOLE = {'وياڪرڻ', 'وائکائڻ', 'سوکائڻ', 'پروجهڻ'}                                             # one word, although it ends like a verb of the list
OPEN = 'اآدڌڏڎڊڍذرڙزوءأؤٴ'                                                         # letters that do not join the next one


@cache
def parted(form):
    """DSAL often ran a verb on to its noun when the letter before it does not join: 'شاهوڏيڻ' is شاهو ڏيڻ"""
    head, _, last = form.rpartition(' ')
    letters = [m.start() for m in re.finditer('[^%s\u200d]' % MARKS, last)]
    plain = ''.join(last[i] for i in letters)
    for verb in VERBS:
        cut = len(plain) - len(verb)
        if plain.endswith(verb) and cut >= 2 and plain[cut - 1] in OPEN and plain not in WHOLE:
            return (head + ' ' + last[:letters[cut]] + ' ' + last[letters[cut]:]).strip()
    return form


def verbal(forms):
    """'X or Y ڪرڻ': the verb goes with X too; 'X ڪرڻ or ڪڍڻ': so does the noun with either verb"""
    phrase = next((f for f in forms if ' ' in f and bare(f).endswith('ڻ')), '')
    noun, _, verb = phrase.rpartition(' ')
    if not noun:
        return forms
    noun_of = noun.split()[-1]
    return [f if ' ' in f else f'{f} {verb}' if not bare(f).endswith('ڻ') or f.endswith('ڻِ') else
            f if contains(f, noun_of) or contains(noun_of, f) else f'{noun} {f}' for f in forms]


# ---------------------------------------------------------------- comparing words
@cache
def fold(form):
    """the letters without the ways of writing that carry no sound"""
    text = bare(clean(form))
    text = re.sub('(?<=[^ ])[ہه](?= |$)', '', text)
    return text.replace('ئ', 'ي').replace('ؤ', 'و').replace('ء', '').replace('ٴ', '').replace('آ', 'ا').replace('ڎ', 'ڏ')


def compatible(a, b):
    """the same letters, and no letter that carries two different short vowels"""
    x, y = clusters(clean(a)), clusters(clean(b))
    return len(x) == len(y) and all(p[0] == q[0] and (not short(p[1]) or not short(q[1]) or short(p[1]) == short(q[1])) for p, q in zip(x, y))


def first_vowel(form):
    """the short vowel that is marked on the first letter, or ''"""
    return next((short(marks) for _, marks in clusters(clean(form))), '')


@cache
def consonants(form):
    """roman consonants, without dots, aspiration and nasals"""
    base = ''.join(c for c in unicodedata.normalize('NFD', roman(form).lower().replace('ñ', 'n')) if not unicodedata.combining(c))
    return re.sub('[^bcdfgjklmprstvxyzqṇ]', '', base)


def alike(a, b):
    """two spellings of one word, as against two words of one meaning"""
    x, y = consonants(a), consonants(b)
    letters = difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()
    if not x or not y:
        return letters >= .5
    return difflib.SequenceMatcher(None, x, y).ratio() >= .6 and letters >= .4 or letters >= .66


ENDING = re.compile('(?:ائڻ|ڻ|و|ي|ا)$')


def stem(form):
    text = fold(form)
    return ENDING.sub('', text) if len(text) > 2 else text


def contains(derived, head):
    """does `derived` hold the stem of `head`, so that it can be made from it?"""
    whole = fold(derived)

    def inside(word):
        part = stem(word)
        x = re.sub('[اويء]', '', part)
        return len(part) >= 2 and part in whole or len(x) >= 2 and x in re.sub('[اويء]', '', whole)
    words = head.split()
    if len(words) > 1 and bare(words[-1]) in VERBS:                                 # the noun of a verb phrase
        words = words[:-1]
    return bool(words) and all(inside(word) for word in words)


# ---------------------------------------------------------------- the book
class Book:
    def __init__(self, articles, inside, say=None, decisions=()):
        """articles: {(page, number, part): items of parse.py}; inside: {(page, number): the article that prints it};
        say(form, at) -> roman letters; decisions: see read_decisions"""
        self.articles, self.inside, self.decisions = articles, inside, dict(decisions)
        self.say = say or (lambda form, at: roman(form))
        self.words, self.merged, self.unexplained, self.doubts, self.homonyms, self.turned = {}, {}, {}, [], [], []
        self.decided = set()                                                    # words whose parent decisions.csv names
        self.chosen = set()                                                     # words whose parent is not the one that the book puts them under
        self.heeded = set()                                                     # the decisions that a word took
        self.sequence = list(articles)
        self.order = {at: n for n, at in enumerate(self.sequence)}
        self.phrases = []                                                       # (key of the word it stands under, at, forms, meaning)
        self.items = {}                                                         # (at, item number) -> key, or 'phrase of <key>'
        before = ''
        for at, items in articles.items():
            before = self.read(at, items, before)

    # -------------------------------------------------------- one article
    def base(self, at):
        return f'{KEY}:p{at[0]}:e{at[1]}{at[2]}'

    def add(self, key, at, role, forms, **more):
        forms = [parted(f) for f in (clean(f).strip(' .,;') for f in forms) if f]                # forms in brackets come here first
        if more.get('gloss', '').startswith('to ') or any(x.startswith('v') for x in more.get('labels', ())):
            forms = verbal(forms)
        word = Word(key, at, role, list(dict.fromkeys(forms)), places=[at], **more)
        self.words[key] = word
        return word

    def read(self, at, items, before):
        base, say = self.base(at), lambda form: self.say(clean(form), at)
        head, host = None, None
        parent = self.inside.get(at[:2]) if not at[2] else None
        count = defaultdict(int)
        for index, item in enumerate(items):
            item = dict(item, forms=[parted(f) for f in item['forms']])
            r = render(item, say)
            gloss = r['gloss']
            if re.match(r'(?:idem|do|the same)\b\.?(?! as\b)', gloss, re.I):
                gloss = re.sub(r'^\s*[;,]?\s*', lambda m: '; ' if ';' in m.group(0) else ' ' if m.group(0) else '',
                               re.sub(r'^(?:idem|do|the same)\b\.?', '', gloss, flags=re.I))
                gloss = (before + gloss).strip()
            tags = [t for x in item['labels'] if x in POS for t in POS[x].split()] + r['tags']
            phrase = not item['labels'] and item['forms'] and all(' ' in f or '-' in f for f in item['forms'])
            under = self.base((*parent, '')) if parent else ''
            home = under if parent and self.items.get((at, 0)) == 'phrase' else base                    # 'to fall into a pit': no headword of its own
            if index == 0 and not (parent and phrase):
                host = head = self.add(base, at, 'head', item['forms'], owner=under, labels=list(item['labels']), gloss=gloss)
            elif phrase and not r['subs'] and not item['refs'] or not item['labels'] and not gloss and not item['refs']:
                self.phrases.append((under if index == 0 else home, at, item['forms'], gloss))
                self.items[at, index] = 'phrase'
                before = gloss or before
                if gloss or not head:
                    continue
                head.status.append('without a meaning in the book: ' + ' '.join(item['forms']))
                continue
            elif index == 0:
                host = head = self.add(base, at, 'head', item['forms'], owner=under, labels=list(item['labels']), gloss=gloss)
            else:
                count['derived'] += 1
                host = self.add(f"{base}:derived:{count['derived']}", at, 'inner', item['forms'], owner=home, labels=list(item['labels']), gloss=gloss)
            self.items[at, index] = host.key
            word = host
            before = gloss or before
            word.labels, word.gloss, word.tags, word.refs, word.of = list(item['labels']), gloss, tags, item['refs'], r['of']
            word.own, word.named = bool(gloss), r['named']
            word.origin += r['origin']
            word.notes += r['notes']
            word.region += r['region']
            word.also += [(clean(f), '') for f in r['also']] + [(clean(f), kind) for forms, kind in r['varieties'] for f in forms]
            word.texts += [('usage', forms, before if meaning.lower() == 'idem' else meaning) for forms, meaning in r['usage']]
            word.texts += [('opposite', [form], '') for form in r['opposite']] + [('compare', [form], '') for form in r['compare']]
            said = next((value for _, what, value in self.decisions.get(at, ()) if what == 'brackets' and index == 0), None)       # "X (Y)"
            if said:
                self.heeded.add((at, '', 'brackets'))
            if said == 'variant':
                word.forms += [clean(f) for f in r['spelling'] + r['beside'] if bare(clean(f)) not in {bare(x) for x in word.forms}]
            else:
                word.texts += [(said or kind, [form], '') for kind in ('spelling', 'beside') for form in r[kind]]
            for sub in r['subs']:
                relation = FORM.get(sub['label'], sub['label'])
                meaning = '' if sub['gloss'].lower() == 'idem' else sub['gloss']
                kind = 'inflection' if relation in INFLECTED else 'derived'
                count[kind] += 1
                form = self.add(f'{base}:{kind}:{count[kind]}', at, 'form', sub['forms'], labels=[sub['label']], gloss=meaning or gloss,
                                tags=kin(relation, word.tags), owner=word.key, relation=relation, own=bool(meaning))
                form.region += [sub['region']] if sub.get('region') else []
        return before

    # ------------------------------------------------------------ finding a word
    def index(self):
        self.table, self.printed = defaultdict(list), defaultdict(list)
        for word in self.words.values():
            self.printed[word.at].append(word)
            for form in word.forms:
                keys = {('exact', form), ('letters', bare(form)), ('sound', fold(form)), ('whole', fold(form).replace(' ', '').replace('-', ''))}
                for k in keys:
                    self.table[k].append(word)

    def named(self, form, inside=None, but=()):
        """[words that `form` can name], closest spelling first, and how close it is; headwords go before inner words"""
        form = clean(form).strip(' .,()')

        def look(how, key):
            return list({w.key: w for w in self.table.get((how, key), ()) if w.key not in but and (inside is None or w.at in inside)}.values())
        letters = look('letters', bare(form))
        close = [('exact', look('exact', form)), ('letters', [w for w in letters if any(compatible(form, f) for f in w.forms)])]
        far = [('letters', letters), ('sound', look('sound', fold(form))), ('whole', look('whole', fold(form).replace(' ', '').replace('-', '')))]
        for role in ('head', 'inner', 'form'):
            for how, found in close:
                same = [w for w in found if w.role == role]
                if same:
                    return same, how
        for how, found in far:
            for role in ('head', 'inner', 'form'):
                same = [w for w in found if w.role == role]
                if same:
                    return same, how
        return [], 'missing'

    def choose(self, word, found, number=None):
        """the one of several words that `word` refers to, or None"""
        if number and found[0].role == 'head' and len(found) >= number:
            return found[number - 1]
        found = [w for w in found if w.at == word.at] or found
        rules = [lambda w: w.own or w.refs, lambda w: w.own, lambda w: not word.own or shared(word.gloss, w.gloss),
                 lambda w: not classes(word) or not classes(w) or classes(word) & classes(w)]
        for rule in rules:
            found = [w for w in found if rule(w)] or found
        return found[0] if len(found) == 1 else None

    def refer(self, word, ref):
        """(the word that a reference means, how it was found, is it the same word?)"""
        targets, how = [], 'missing'
        if 'under' in ref:                                                      # "See X under Y"
            for form in ref['under']:
                hosts, at = self.named(form, but={word.key})
                targets, how = self.named(ref['to'][0], {w.at for w in hosts}, {word.key}) if hosts else ([], 'missing')
                if targets:
                    break
            if not targets:
                targets, how = self.named(ref['to'][0], but={word.key})
                how = 'not under it: ' + how
            target = self.choose(word, targets, ref.get('number')) if targets else None
            return target, how if target or not targets else 'ambiguous', False
        for form in ref['to']:
            targets, how = self.named(form, {word.at} if word.role == 'inner' else (), {word.key})
            if not targets:
                targets, how = self.named(form, but={word.key})
            if targets:
                break
        if not targets:
            return None, how, False
        if 'under' in ref['how']:                                               # "See under Y": the word itself is explained there
            inside = {w.at for w in targets if w.at != word.at}
            for form in word.forms:
                same, close = self.named(form, inside, {word.key})
                if same:
                    return self.choose(word, same) or same[0], 'itself, ' + close, True
            for form in word.forms:                                             # DSAL made articles of some inner words
                same, close = self.named(form, self.after(inside) - {word.at}, {word.key})
                same = [w for w in same if w.own and close in ('exact', 'letters')]
                if same:
                    return self.choose(word, same) or same[0], 'itself, after it, ' + close, True
            near = [(difflib.SequenceMatcher(None, fold(a), fold(b)).ratio(), w) for w in self.words.values() if w.at in inside and w.key != word.key
                    for a in word.forms for b in w.forms]
            near = sorted((x for x in near if x[0] >= .8 and alike_any(word, x[1])), key=lambda x: -x[0])
            if near:
                return near[0][1], 'near it: %.2f' % near[0][0], False
        target = self.choose(word, targets, ref.get('number'))
        return target, how if target else 'ambiguous', False

    def after(self, places, count=3):
        """the next articles"""
        return {at for place in places for at in self.sequence[self.order[place] + 1:][:count]}

    def phrased(self, word):
        """'commander: see under army', and the article has it as a phrase: the phrase gives the meaning"""
        for ref in word.refs:
            if word.own or 'under' in ref or 'under' not in ref['how'] or self.decision(word):
                continue
            target, _, same = self.refer(word, ref)
            inside = {w.at for form in ref['to'] for w in self.named(form, but={word.key})[0] if w.at != word.at}
            for owner, at, forms, gloss in self.phrases if target and not same else ():
                if at in inside | self.after(inside) and any(bare(clean(a)) == bare(b) for a in forms for b in word.forms):
                    word.gloss, word.own = gloss, True
                    word.hosts.append(owner)
                    return

    # ------------------------------------------------------------ what decisions.csv says
    def decision(self, word, kinds=('ref', 'same', 'none')):
        """(what, target) or None"""
        for form, what, value in self.decisions.get(word.at, ()):
            if what in kinds and (word.role == 'head' if not form else self.meant(word, form)) and not (
                    what == 'gloss' and word.role != 'form' and any(w.role == 'form' and self.meant(w, form) for w in self.printed[word.at])):
                self.heeded.add((word.at, form, what))
                if what == 'parent':
                    return what, [self.spot(one) for one in value.split(' + ') if one]
                return what, self.spot(value) if value and what not in ('gloss', 'class', 'sense') else value
        return None

    def meant(self, word, form):
        """is this the word that the decision names? The one that is spelled exactly so, or else one with the same letters"""
        exact = [w.key for w in self.printed[word.at] if clean(form) in w.forms]
        return word.key in exact if exact else any(bare(clean(form)) == bare(f) for f in word.forms)

    def unheeded(self):
        """decisions that name a word which the article does not have"""
        return sorted({(at, form, what) for at, rows in self.decisions.items() for form, what, _ in rows} - self.heeded)

    def spot(self, value):
        """'209.13 X' -> the word X of the article 209.13; '209.13' -> its headword"""
        at, _, form = value.partition(' ')
        words = self.printed[place(at)]
        found = [w for w in words if clean(form) in w.forms] or [w for w in words if any(bare(clean(form)) == bare(f) for f in w.forms)] if form else words[:1]
        if not found:
            raise ValueError(f'no word {value}')
        return found[0]

    # ------------------------------------------------------------ following "See ..."
    def follow(self):
        """give every word its meaning and its place beside the words that it belongs to"""
        self.index()
        self.split()
        self.index()
        for word in self.words.values():
            said = self.decision(word, ('gloss',))
            if said:
                word.gloss, word.own = said[1], True
            said = self.decision(word, ('class',))
            if said:
                word.tags = said[1].split() + [t for t in word.tags if t not in CLASSES and ('verb' in said[1] or t not in VOICE)]
            for form, what, value in self.decisions.get(word.at, ()):
                if what == 'sense' and any(clean(form) == clean(f) for f in word.forms[1:] + [f for f, _ in word.also]):
                    word.senses[clean(form)] = value
                    self.heeded.add((word.at, form, what))
            self.phrased(word)
        links = {word.key: self.links(word) for word in self.words.values()}
        self.related = {word.key: self.relations(word) for word in self.words.values()}
        for key, found in links.items():
            for target, what in found:
                if what == 'same' and not self.decision(self.words[key]) and self.apart(key, target):
                    word = self.words[key]
                    word.texts.append(('see', [self.words[self.kept(target.owner or target.key)].forms[0]], ''))
                    if 'verb' in word.tags and classes(word) != {'verb'} and not word.gloss.startswith('to '):     # 'v. t. See under pahu. n. A stone'
                        word.tags = [x for x in word.tags if x != 'verb' and x not in VOICE]
                elif what == 'same':
                    self.merge(key, target.key)
        self.targets = defaultdict(list)
        for key, found in links.items():
            self.targets[self.kept(key)] += [(self.kept(t.key), what) for t, what in found if what != 'same' and self.kept(t.key) != self.kept(key)]
        self.done = set()
        for word in list(self.words.values()):
            self.resolve(word)
        self.join()
        for word in self.words.values():
            self.attach(word)
        for word in self.words.values():
            word.gloss = re.sub('^also (?!of\\b|called\\b)', '', word.gloss)
        for key in [k for k, w in self.words.items() if not w.gloss]:
            self.unexplained[key] = self.words.pop(key)
        for word in self.words.values():                                        # an infinitive whose class is not printed
            if not classes(word) and word.gloss.startswith('to ') and bare(word.forms[0]).endswith('ڻ'):
                word.tags.insert(0, 'verb')
        self.settle()

    def apart(self, key, form):
        """'lolī: a lullaby. See under lolo (cake)': the article has a meaning that is not that of the form lolī of the other word"""
        word, host = self.words.get(key), self.words.get(self.kept(form.owner)) if form.owner else None
        if not word or not word.own:
            return False
        if form.role != 'form' or form.own:                                     # 'a hill. See under ...', and there 'a butt with the head'
            form = self.words.get(self.kept(form.key))
            if not form or form.key == word.key or not form.own or shared(word.gloss, form.gloss):
                return False
        elif not host or shared(word.gloss, host.gloss) or \
                not classes(form) & classes(word) and form.relation not in ('fem', 'pl'):
            return False
        self.homonyms.append((key, form.key))
        return True

    def kept(self, key):
        while key in self.merged:
            key = self.merged[key]
        return key

    def links(self, word):
        """[(target, same | ref)]"""
        said = self.decision(word)
        if said:
            return [(said[1], said[0])] if said[1] else []
        out = [(self.words[key], what) for key, what in word.goes]
        for ref in word.refs[len(out):]:
            target, how, same = self.refer(word, ref)
            if target:
                out.append((target, 'same' if same else 'ref'))
            else:
                word.texts.append(('see', ref['to'], ''))
                self.doubts.append((word.key, how, ref))
        return out

    def relations(self, word):
        """what the book says that a word is to another: [(relation, target or None, its name in the text)]"""
        given = self.decision(word, tuple(RELATED))
        if given:
            return [(given[0], given[1], given[1].forms[0])]
        out, picked = [], self.decision(word, ('of',))
        for relation, names in word.of:
            target = picked[1] or None if picked else None                       # 'of' without a place: no word of the book
            for name in names if not picked else ():
                for inside in ({word.at}, None):
                    found, how = self.named(name, inside, {word.key}) if not target else ([], '')
                    target = target or (self.choose(word, found) if found else None)
            if not target and not picked and relation != 'correlative':
                self.doubts.append((word.key, 'no word', {'of': names, 'relation': relation}))
            out.append((relation, target, names[0]))
        return out

    def split(self):
        """'A or B See X or Y', 'A or B See under Z', 'A, B See X etc.': every form belongs to the word that it stands for over there"""
        for word in list(self.words.values()):
            said = {clean(form): (form, value) for form, what, value in self.decisions.get(word.at, ()) if what == 'split' and clean(form) in word.forms}
            if word.own or len(word.forms) < 2 or not word.refs or self.decision(word) and not said:
                continue
            ref, groups = word.refs[0], {}
            main = max(word.forms, key=lambda form: likeness(form, ref['to']))                      # 'tofixāno, tofa See toba etc.': this is toba itself
            for k, form in enumerate(word.forms):
                own = dict(ref, to=[ref['to'][k]]) if len(ref['to']) == len(word.forms) else ref
                target, same = self.counterpart(word, form, own, fold(form) == fold(main))
                if form in said:
                    named, value = said[form]
                    self.heeded.add((word.at, named, 'split'))
                    target = self.spot(value) if value else None
                    same = bool(target) and any(bare(form) == bare(f) for f in target.forms)
                group = groups.setdefault(target.key if target else '', dict(forms=[], refs=[own], what='ref'))
                group['forms'].append(form)
                group['what'] = 'same' if same else group['what']
            if len(groups) < 2:
                continue
            for k, (key, group) in enumerate(groups.items()):
                goes = [(key, group['what'])] if key else []
                if k == 0:
                    word.forms, word.refs, word.goes = group['forms'], group['refs'], goes
                    continue
                base, n = self.base(word.at), 1
                while f'{base}:derived:{n}' in self.words:
                    n += 1
                self.add(f'{base}:derived:{n}', word.at, 'inner', group['forms'], labels=list(word.labels), tags=list(word.tags),
                         refs=group['refs'], goes=goes, owner='' if group['what'] == 'same' else word.key, own=False)

    def counterpart(self, word, form, ref, main):
        """(the word of the other article that `form` stands for, is it the same word?); 'pātiśāhu, pātiśāhī See bādiśāhu etc.'"""
        target, _, same = self.refer(replace(word, forms=[form]), ref)
        if target and not same and not main and 'under' not in ref['how'] and 'under' not in ref:
            others = [w for w in self.printed[target.at] if w.key != word.key and (w.at != word.at or w.own)]
            near = max(others, key=lambda w: likeness(form, w.forms), default=target)
            if likeness(form, near.forms) > max(.6, likeness(form, target.forms)):
                target = near
        return target, same

    def merge(self, one, two):
        """two words are one: the row of the article stays, or that of the word which explains it"""
        one, two = self.words[self.kept(one)], self.words[self.kept(two)]
        if one.key == two.key:
            return
        keep, gone = (one, two) if one.role == 'head' and two.role != 'head' else (two, one)
        named = keep is two and keep.refs                                       # only named in brackets there, and explained in a third place
        for sense in senses_of(gone.gloss) if gone.own or not keep.gloss and not named else ():
            if not keep.gloss or content(sense) - content(keep.gloss):
                keep.gloss = '; '.join(x for x in (keep.gloss, sense) if x)
        if not keep.own or not classes(keep):
            keep.tags += [t for t in gone.tags if t not in keep.tags]
            keep.labels = keep.labels or gone.labels
        keep.forms += [f for f in gone.forms if all(bare(f) != bare(g) for g in keep.forms)]
        for name in ('of', 'origin', 'notes', 'texts', 'region', 'also', 'places'):
            mine = getattr(keep, name)
            mine += [x for x in getattr(gone, name) if x not in mine]
        keep.senses |= gone.senses
        self.related[keep.key] = self.related.get(keep.key, []) + [x for x in self.related.get(gone.key, []) if x not in self.related.get(keep.key, [])]
        if gone.owner and gone.owner != keep.key:
            if keep.owner:
                keep.hosts.append(gone.owner)
            else:
                keep.owner, keep.relation = gone.owner, gone.relation
        keep.own = keep.own or gone.own
        for word in self.words.values():
            if word.owner == gone.key:
                word.owner = keep.key
        self.merged[gone.key] = keep.key
        del self.words[gone.key]

    def resolve(self, word, path=()):
        """a word without a meaning of its own means what the word means that it is referred to"""
        if word.key in self.done:
            return
        self.done.add(word.key)
        links = [(self.words[key], what) for key, what in self.targets.get(word.key, ())]
        for target, what in links:
            if target.key in path:
                word.status.append('refers to a word that refers back')
                continue
            self.resolve(target, path + (word.key,))
            if word.own and word.gloss.startswith('also '):                     # "See X. Also ..."
                word.gloss = '; '.join(senses_of(target.gloss) + [word.gloss[5:]])
                word.via = word.via or target.key
                continue
            if word.own:
                word.texts.append(('see', [target.forms[0]], ''))
                continue
            for sense in senses_of(target.gloss):
                if sense not in senses_of(word.gloss):
                    word.gloss = '; '.join(x for x in (word.gloss, sense) if x)
            if not classes(word):
                word.tags += [t for t in target.tags if t in INHERITED and t not in word.tags]
            root = target
            while root.via and root.via in self.words:
                root = self.words[root.via]
            word.via = word.via or target.key
            near = next((t for t in (root, target) if alike_any(word, t)), None)
            if near and not word.variant_of:
                word.variant_of = near.key
            elif not near:
                word.texts.append(('see', [target.forms[0]], ''))
        if word.gloss:
            return
        hosts = [self.words[word.owner]] if word.role == 'form' and word.owner in self.words else []
        for host in hosts + [self.words[self.kept(t.key)] for relation, t, _ in self.related.get(word.key, ()) if t and relation != 'correlative']:
            if host.key != word.key and host.key not in path:
                self.resolve(host, path + (word.key,))
                word.gloss = word.gloss or host.gloss

    # ------------------------------------------------------------ words printed twice
    def join(self):
        """a word that is explained inside an article and has an article of its own as well"""
        self.index()
        for word in list(self.words.values()):
            if word.role == 'head' or word.key not in self.words:
                continue
            same = [w for w in self.table.get(('letters', bare(word.forms[0])), ()) if w.key != word.key and w.key in self.words and w.at != word.at
                    and any(compatible(a, b) for a in word.forms for b in w.forms)]
            twins = [w for w in same if w.role == 'head' and self.one_word(word, w)]
            if twins:
                self.merge(twins[0].key, word.key)
                continue
            twins = [w for w in same if w.role == 'inner' and w.own and self.one_word(word, w) and
                     (not word.own or len(shared(word.gloss, w.gloss)) * 2 >= min(len(content(word.gloss)), len(content(w.gloss))))]
            if twins and twins[0].key not in self.merged:
                first, second = (word, twins[0]) if word.role != 'form' and word.at < twins[0].at else (twins[0], word)
                self.merge(second.key, first.key)

    def one_word(self, word, twin):
        host = self.words.get(word.owner)
        if word.role == 'form' and host:
            if any(RELATED.get(r) and any(bare(clean(n)) == bare(f) for f in host.forms for n in names) for r, names in twin.of):
                return any(not x or not y or x == y for x, y in [(first_vowel(host.forms[0]), first_vowel(twin.forms[0]))])
            if word.relation in INFLECTED and 'verb' in host.tags and 'noun' in twin.tags:            # ḇandhi 'embankment', ḇandhi 'bind!'
                return False
            vowels = [first_vowel(w.forms[0]) for w in (word, host, twin)]
            if word.relation in SAID and not vowels[0] and all(vowels[1:]) and vowels[1] != vowels[2] and 'verb' not in twin.tags:
                return False                                                    # the unmarked noun of g̠uṭkaṇu 'to coo' is not g̠iṭkāra
        if classes(word) and classes(twin) and not classes(word) & classes(twin):
            return False
        return bool(shared(word.gloss, twin.gloss))

    # ------------------------------------------------------------ what a word belongs to
    def attach(self, word):
        host = self.words.get(word.owner)
        if host and word.relation in SAID and word.role == 'head' and (word.own or word.via):
            if holds(word, host) and 'verb' not in word.tags:                   # named in brackets there, explained here: no 'noun of ...'
                word.parents.append(host.key)
            elif 'verb' not in host.tags and (holds(host, word) if 'verb' in word.tags else made_from(host, word)):
                host.parents.append(word.key)                                   # 'ghumtārī: a stroll (v. ghumaṇu)'
        elif host and word.relation:
            self.relate(word, word.relation, host)
        elif host and not word.variant_of and holds(word, host):
            word.parents.append(host.key)
        for key in word.hosts:
            other = self.words.get(self.kept(key))
            if other and other.key != word.key and holds(word, other) and other.key not in word.parents:
                word.parents.append(other.key)
        for relation, target, name in self.related.get(word.key, ()):
            target = self.words.get(self.kept(target.key)) if target else None
            if relation == 'correlative':
                word.texts.append(('compare', [name], ''))
            elif target and target.key != word.key:
                self.relate(word, relation, target)
            elif relation != 'from':
                word.notes.append(f'{RELATED[relation][1]} of <i>{self.say(clean(name), word.at)}</i>' + f' ‘{word.named}’' * bool(word.named and word.own))
                word.gloss = word.gloss or word.named

    def relate(self, word, relation, host):
        name = RELATED.get(relation, ('', relation))[1]
        word.tags += [t for t in kin(relation, host.tags) if t not in word.tags]
        near = holds(word, host) or relation in IRREGULAR                           # 'saṭho, p. p. of sahaṇu' looks unlike its verb
        if relation in INFLECTED and (not word.own or word.role == 'form' and relation == 'pl') and (near or alike_any(word, host)):
            word.variant_of, word.relation = word.variant_of or host.key, word.relation or relation
        elif near and not word.variant_of and host.key not in word.parents:
            word.parents.append(host.key)
        if name and all(not note.startswith(f'{name} of') for note in word.notes):
            word.notes.append(f'{name} of <i>{self.say(host.forms[0], host.at)}</i>' + f' ‘{word.named}’' * bool(word.named))

    # ------------------------------------------------------------ one base for every word
    def settle(self):
        """a compound has two parents, any other word the nearest one; and no word goes back to itself"""
        for word in self.words.values():
            if word.variant_of:
                key = self.kept(word.variant_of)
                gone = self.unexplained.get(key)
                word.variant_of = key if key in self.words and key != word.key else ''
                if gone and self.kept(gone.owner) in self.words:
                    word.parents.append(self.kept(gone.owner))
        for word in self.words.values():
            parents = []
            for key in map(self.kept, word.parents):
                if key in self.unexplained:                                     # no row: its own article is the next best
                    key = self.kept(self.unexplained[key].owner)
                if key in self.words and key != word.key and key not in parents:
                    parents.append(key)
            if len(parents) > 1 and not joined(word, [self.words[key] for key in parents]):
                near = {key: self.nearness(word, self.words[key]) for key in parents}
                parents = [max(parents, key=near.get)]                          # the first of equals: the article that prints it
            said = self.decision(word, ('parent',))
            word.parents = parents
            if said:
                word.parents, word.variant_of = [self.kept(target.key) for target in said[1]], ''
                self.decided.add(word.key)
                self.chosen.add(word.key)
        self.turn()
        for word in list(self.words.values()):
            while circle := self.circle(word):
                self.open(circle)

    def turn(self):
        """'udāsāī: sadness. udāsu: sad': the alphabet puts the longer word first, but it is made from the shorter one"""
        under = defaultdict(list)
        for word in self.words.values():
            named = {self.kept(t.key) for relation, t, _ in self.related.get(word.key, ()) if t}
            if len(word.parents) == 1 and not word.variant_of and word.parents[0] not in named and word.key not in self.decided and \
                    (not word.relation or word.relation in SAID):
                under[word.parents[0]].append(word)
        for key, words in under.items():
            host = self.words[key]
            shorter = [w for w in words if made_from(host, w)]
            if not shorter or host.variant_of:
                continue
            base = self.words[host.parents[0]] if host.parents else min(shorter, key=lambda w: ('verb' in w.tags, not letters(host).startswith(letters(w)), w.at, w.key))
            if not host.parents:
                host.parents = [base.key]
                self.chosen.add(host.key)
            if base in shorter:
                base.parents = []
            for word in shorter:
                if word is not base and holds(word, base):
                    word.parents = [base.key]
                    self.chosen.add(word.key)
                self.turned.append((word.key, key, base.key))

    def nearness(self, word, parent):
        a, b = (re.sub('(aṇu|[aiuāīūeoõĩũã̃]+)$', '', self.say(w.forms[0], w.at)) for w in (word, parent))
        return difflib.SequenceMatcher(None, a, b).ratio()

    def circle(self, word):
        """the words on the way from `word` back to itself"""
        todo, seen = [(word, [word])], set()
        while todo:
            here, way = todo.pop()
            for key in [here.variant_of] * bool(here.variant_of) + here.parents:
                if key == word.key:
                    return way
                if key in self.words and key not in seen:
                    seen.add(key)
                    todo.append((self.words[key], [*way, self.words[key]]))
        return []

    def open(self, circle):
        """'kufāru, plural of kāfaru. kufaru: blasphemy' and 'kāfaru, from kufaru': the word that is only printed in the article
        of another one is the base; else the one that comes first"""
        keys = {word.key for word in circle}
        base = next((w for w in circle if w.owner in keys and w.owner in w.parents), None) or min(circle, key=lambda w: (w.at, w.key))
        base.parents = [key for key in base.parents if key not in keys]
        if base.variant_of in keys:
            base.variant_of = ''


INHERITED = {'noun', 'adj', 'adv', 'verb', 'tr', 'intr', 'caus', 'pass', 'pron', 'prep', 'conj', 'interj', 'm', 'f', 'pl', 'participle'}


def place(text):
    """'124.34b' -> (124, 34, 'b')"""
    page, number, part = re.fullmatch(r'(\d+)\.(\d+)([a-z]?)', text).groups()
    return int(page), int(number), part


def read_decisions(path):
    """{(page, number, part): [(form of the word or '', what, target)]}"""
    out = defaultdict(list)
    with open(path, encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            out[place(row['page'] + '.' + row['entry'])].append((row['word'], row['what'], row['value']))
    return out


def joined(word, parents):
    """are the parents the parts of the word, one after the other?"""
    whole, spans = fold(word.forms[0]).replace(' ', ''), []
    for parent in parents:
        part = stem(parent.forms[0])
        start = whole.find(part)
        if len(part) < 2 or start < 0:
            return False
        spans.append((start, start + len(part)))
    spans.sort()
    return all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def senses_of(gloss):
    out, depth, start = [], 0, 0
    for i, c in enumerate(gloss):
        depth += (c in '([') - (c in ')]')
        if c == ';' and depth <= 0:
            out.append(gloss[start:i].strip())
            start = i + 1
    return [x for x in out + [gloss[start:].strip()] if x]


def likeness(form, others):
    return max(difflib.SequenceMatcher(None, fold(form), fold(other)).ratio() for other in others)


def holds(word, host):
    """is one spelling of the word made from the host?"""
    return any(contains(a, b) for a in word.forms for b in host.forms)


def letters(word):
    """the letters of a word without the ending that only shows its class"""
    text = fold(word.forms[0]).replace('يي', 'ي')
    return re.sub('ڻ$', '', text) if 'verb' in word.tags else re.sub('[وا]$', '', text)


def made_from(host, word):
    """does the host have all letters of the word and more? 'marīżu' (sick) and 'marżu' (sickness)"""
    if 'verb' in host.tags or ' ' in host.forms[0].strip() or ' ' in word.forms[0].strip():
        return False
    whole, part = iter(letters(host)), letters(word)
    return 2 <= len(part) < len(letters(host)) and all(c in whole for c in part)


STOP = set('a an the to of or and in on at by for with from as is be it its any one some kind which that this used up out off into make made cause '
           'person thing other etc also very not no who'.split())


def content(gloss):
    return {re.sub('(?:ing|ed|es|s|e)$', '', w) for w in re.findall('[a-z]+', gloss.lower()) if w not in STOP and len(w) > 2}


def shared(a, b):
    return content(a) & content(b)


def classes(word):
    return CLASSES & set(word.tags)


def alike_any(a, b):
    return any(alike(x, y) for x in a.forms for y in b.forms)
