"""The dictionary as a list of words: headwords and compounds, and how they hang together.

An `Item` becomes one row.  Spellings that the book gives for one word are variants of one main item; a compound hangs
under the headword that explains it; "the same as X" and "see X" are followed to the item they mean.
"""
import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import compounds
import relate
import words
from match import shares

READINGS = Path(__file__).parent / 'reference-readings.csv'
PAIRS = Path(__file__).parent / 'spelling-pairs.csv'
PHRASES = Path(__file__).parent / 'phrase-words.csv'
BRACE = .36         # members of one brace that are nearer than this are spellings of one word
REFERENCE = .2      # so are two entries of which one refers to the other
ALTERNATIVE = .3    # and two compounds in one line, word by word
GUESS = .15         # a name in a reference may be this far from an entry with a like meaning
NEAR_GUESS = .09    # or this far if a word with another meaning is spelled nearly like the name
BLIND_GUESS = .07   # and this far from one whose meaning cannot be compared
AGAIN = .18         # a compound that only says "see X" and one under X that is nearer than this are the same
OWN_WORD = .04      # and X is a word of the compound itself if it is nearer than this


@dataclass(eq=False)
class Item:
    key: str
    page: int
    number: str
    roman: str
    native: list
    language: str
    info: dict                      # what words.about() says of it
    words: object = None            # the Word it is a spelling of; None for a compound
    under: object = None            # the headword that a compound stands under
    hyphen: bool = False            # a headword printed with hyphens, which `roman` has as spaces
    head: object = None             # the item that this one is another spelling of
    beside: object = None           # the first member of the brace, for a member that is another word
    gloss: str = ''                 # its own meaning, or that of the word it is the same as
    lent: object = None             # the item whose meaning it was given
    links: list = field(default_factory=list)       # (kind, name, scope or label, item or None) for every name in a reference
    place: str = ''                 # how the tables of decisions call the entry that holds its references

    def __repr__(self):
        return f'<{self.key} {self.roman}>'


# ---------------------------------------------------------------- headwords

def headword_items(articles):
    out = []
    for article in articles:
        for n, word in enumerate(words.words(article)):
            mains = []
            for member in article.members:
                item = Item(member.key + word.suffix, member.page, member.number, member.roman, member.gurmukhi, word.language,
                            words.about(word.senses, member.classes if n == 0 else ''), word, hyphen=member.hyphen)
                near = [(relate.apart(item.roman, main.roman), k) for k, main in enumerate(mains)]
                if near and min(near)[0] <= BRACE:
                    item.head = mains[min(near)[1]]
                else:
                    item.beside = mains[0] if mains else None
                    mains.append(item)
                out.append(item)
    return out


# ---------------------------------------------------------------- compounds

def is_verb(run):
    return run['classes'].startswith('v') or not run['classes'] and run['words'].split()[-1].endswith(('ṉá', 'ná', 'ṉí', 'ní'))


def like(one, other):
    """Whether two alternatives of a compound are spellings of one word."""
    a, b = one.split(), other.split()
    if len(a) == len(b):
        return all(relate.apart(x, y) <= ALTERNATIVE for x, y in zip(a, b))
    return relate.apart(one, other) <= REFERENCE


@cache
def phrase_words():
    """Phrases that belong to another word than `holder` would guess: {entry: [(first words, number or language of the word)]}."""
    out = defaultdict(list)
    with PHRASES.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            out[row['entry']].append((row['begins'], row['word']))
    return {entry: sorted(found, key=lambda pair: -len(pair[0])) for entry, found in out.items()}


def holder(article, items, n):
    """The word of an article that the run with number `n` belongs to: the one with the last sense before it.

    A label such as (M.) holds for its own sense only, so a phrase after that sense goes back to the general word.  A saying
    goes with the phrase or the sense that it follows.
    """
    run, entry = article.runs[n], f'{article.members[0].page}.{article.members[0].number}'
    word = next((word for begins, word in phrase_words().get(entry, ()) if (run['words'] or run['text']).startswith(begins)), '')
    if word.isdigit():
        return next(item for item in items if item.words.number == int(word) - 1 and item.language == 'P')
    senses = [group for group in article.groups if group['after_runs'] <= n] or article.groups[:1]
    before = [m for m in range(senses[-1]['after_runs'], n) if not article.runs[m].get('gap') and not article.runs[m].get('continues')]
    if not run['words'] and not word and before:
        return holder(article, items, before[-1])
    language = word or (words.LANGUAGES[run['dialects'][0]] if run.get('dialects') else 'P' if run['words'] else '')
    senses = [group for group in senses if language in [words.LANGUAGES[dialect] for dialect in group['dialects'] or ['']]] or senses[-1:]
    fitting = [item for item in items if senses[-1]['number'] in [sense['number'] for sense in item.words.senses]]
    return next((item for item in fitting if item.language == language), (fitting or items)[0])


def compound_items(article, items):
    """The items for the compounds of an article.  `items` are those of its first member, one for each word."""
    out, before = [], []
    heads = [member.roman for member in article.members]
    entry = f'{article.members[0].page}.{article.members[0].number}'
    for n, run in enumerate(article.runs):
        if run.get('continues'):
            for item in before:                             # a further sense of the compound before it
                item.info = merge(item.info, words.about([sense(run)]))
            continue
        before = []
        if not run['words'] or is_verb(run):
            continue
        under = holder(article, items, n)
        info = words.about([sense(run)])
        language = words.LANGUAGES[run['dialects'][0]] if run['dialects'] else under.language
        made = []
        spellings = compounds.alternates(run['words'], heads, entry)
        for k, spelling in enumerate(spellings):
            item = Item(f'{items[0].key}:c{n + 1}' + (f':{k + 1}' if k else ''), under.page, under.number, spelling, [], language,
                        {**info, 'tags': gender(info['tags'], run['classes'], k) if len(spellings) == 2 else info['tags']}, under=under)
            item.head = next((main for main in made if main.head is None and like(main.roman, spelling)), None)
            made.append(item)
        before = made
        out += made
    return out


def sense(run):
    return {'form': [], 'plural': [], 'parts': '', 'v': False, 'from': [], 'made': [], 'origins': [], **run}


def merge(one, other):
    out = {key: value + [x for x in other[key] if x not in value] if isinstance(value, list) else value for key, value in one.items()}
    out['gloss'] = '; '.join(part for part in (one['gloss'], other['gloss']) if part)
    return out


def gender(tags, classes, k):
    """`X, Y s. m. f.` gives each of two alternatives its own gender."""
    order = [label for label in classes.split() if label in ('m', 'f')]
    if len(order) == 2:
        return [tag for tag in tags if tag not in ('m', 'f')] + order[k:k + 1]
    return tags


# ---------------------------------------------------------------- references

def dotless(name):
    """Without the difference between n, ṇ and ṉ, which the book often confuses."""
    return re.sub('[ṇṉ]', 'n', relate.joined(name))


def best(found, item):
    """Of several entries with the same spelling, the one that suits the word that refers to it."""
    def rank(other):
        kinds = {'noun', 'verb', 'adj', 'adv'}
        return (other.language != item.language, not (item.gloss and other.gloss and shares(item.gloss, other.gloss)),
                other.under is not None, not (kinds & set(item.info['tags']) & set(other.info['tags'])))
    return min(found, key=rank)


@cache
def readings():
    """Names in references that are misprinted or lead astray: {(entry, name): (entry that is meant, or '', first words of the one sense that is meant)}."""
    with READINGS.open(encoding='utf-8', newline='') as handle:
        return {(row['entry'], row['name']): (row['means'], row['sense']) for row in csv.DictReader(handle)}


def article(item):
    return (item.words or item.under.words).article


def explained(item, name, other, found, spelled, parts):
    """What a compound without a meaning refers to: `gaj pípal, see Gaj` is no elephant but the plant GAJPÍPAL.

    That is the same compound under any other entry, or the nearest one under the entry that is named; otherwise that
    entry itself, unless its name is only a word of the compound.
    """
    if any(article(entry) is article(item) for entry in found):
        return other
    ways = [item.roman, ' '.join(reversed(item.roman.split()))]
    same = [part for way in ways for part in spelled[relate.joined(way)] if article(part) is not article(item)]
    if same:
        return same[0]
    near = [(min(relate.apart(way, part.roman) for way in ways), not part.info['gloss'], n, part) for n, part in
            enumerate(part for entry in found if entry.words for part in parts[id(article(entry))])]
    if near and min(near)[0] <= AGAIN:
        return min(near)[3]
    own = item.roman.split()
    return None if len(own) > 1 and min(relate.apart(word, name) for word in own) <= OWN_WORD else other


def follow(items, phrases=()):
    """Look up every name in a reference.  `phrases` are the verb phrases, which can be named but are no items."""
    index = relate.Index([*items, *phrases])
    by_key = {item.key: item for item in items}
    siblings, homographs, spelled, parts = (defaultdict(list) for _ in range(4))
    for item in items:
        item.gloss = item.info['gloss']
        if item.gloss:
            spelled[relate.joined(item.roman)].append(item)
        if item.under:
            parts[id(article(item))].append(item)
        if item.words:
            siblings[id(item.words)].append(item)
            homographs[item.page, item.number].append(item)
    for item in items:
        own = siblings[id(item.words)] if item.words else [item]
        item.place = short(own[0].key) if item.under else f'{own[0].page}.{own[0].number}'
        references = [(kind, reference) for kind in ('same', 'see', 'with', 'form') for reference in item.info[kind]]
        for kind, reference in references:
            label, _, named = reference.rpartition(' of ')          # diminutive of X
            scope = label or ', '.join(item.info['scope'])
            for name in relate.names(named):
                meant, _ = readings().get((item.place, name), (None, ''))
                if meant is not None:
                    item.links.append((kind, name, scope, by_key[long(meant)] if meant else None))
                elif kind == 'with':
                    item.links.append((kind, name, scope, None))
                else:
                    found = index.find(name, own)
                    itself = any(relate.joined(name) == relate.joined(other.roman) for other in own)
                    if itself and not any(relate.joined(name) == relate.joined(other.roman) for other in found):
                        continue                            # a word that refers to itself
                    if item.gloss and not any(other.gloss and shares(item.gloss, other.gloss) for other in found) and (kind != 'form' or not found):
                        like = index.guess(name, own, NEAR_GUESS if found else GUESS, lambda other: other.gloss and shares(item.gloss, other.gloss))
                        found = [other for other in found if relate.joined(other.roman) == relate.joined(name) or not other.gloss] or like or \
                            [other for other in found if dotless(other.roman) == dotless(name)]
                    if not found and not item.gloss:
                        found = index.guess(name, own, BLIND_GUESS)
                    other = best(found, item) if found else None
                    if item.under and not item.gloss and kind in ('same', 'see') and not (other.under if other else any(link[3] for link in item.links)):
                        named, other = other, explained(item, name, other, found, spelled, parts)
                        name = named.roman if named and other else name
                    holder = item
                    if other and item.words and kind in ('same', 'see') and item.gloss and other.info['gloss'] and not shares(item.gloss, other.info['gloss']):
                        holder = next((word for word in homographs[item.page, item.number] if word is not item and word.language == item.language and
                                       word.info['gloss'] and shares(word.info['gloss'], other.info['gloss'])), item)
                    holder.links.append((kind, name, scope, other))         # at the end of an entry it may hold for the first word


def short(key):
    """singh:p23:e4:c2 -> 23.4:c2"""
    return key[7:].replace(':e', '.', 1)


def long(name):
    return 'singh:p' + name.replace('.', ':e', 1)


def lend(items):
    """Give an entry without a meaning that of the entry it refers to."""
    for _ in range(4):
        for item in items:
            if not item.gloss:
                for kind, name, _, other in item.links:
                    if other and other.gloss and kind in ('same', 'see') and other.lent is not item:
                        _, begins = readings().get((item.place, name), ('', ''))
                        item.gloss, item.lent = one_sense(other.gloss, begins), other
                        break


def one_sense(gloss, begins):
    """The part of a meaning that begins with these words, up to the next semicolon outside brackets."""
    return next(part for part in re.split(r'; (?![^()]*\))', gloss) if part.startswith(begins)) if begins else gloss


PHRASE = re.compile(r'..(?:[dḍ]e|lai|já|ra[hi]+|chukk|suṭṭ|chhaḍḍ|pai|ho|kar|baiṭh)[ṉn]á$')    # bhul jáṉá, dikhádeṉá
CAUSATIVE = re.compile(r'á(?:[uwhl]|hu|wa|la)?[ṉn]á$')
KINDS = {'noun', 'verb', 'adj', 'adv', 'pron', 'num', 'prep', 'postp', 'conj', 'interj'}


@cache
def pairs():
    """Entries that refer to each other and were decided one by one: {(entry, entry): whether they are one word}."""
    with PAIRS.open(encoding='utf-8', newline='') as handle:
        return {tuple(sorted((row['entry'], row['other']))): row['decision'] == 'one word' for row in csv.DictReader(handle)}


def kinds(item):
    """The word classes of an item.  A meaning that begins with `to` makes a verb even if the label is misprinted."""
    return KINDS & set(item.info['tags']) | ({'verb'} if re.search(r'(?:^|; )to [a-z]', item.info['gloss']) else set())


def ending(item):
    """The last vowel of a spelling, a, i or u, or nothing after a consonant.  A final ṇ only makes the vowel nasal."""
    return {'á': 'a', 'í': 'i', 'e': 'i', 'ú': 'u', 'o': 'u', 'a': 'a', 'i': 'i', 'u': 'u'}.get(item.roman.rstrip('ṇ')[-1:], '')


def built_alike(item, other):
    """No for a verb and its causative, a verb and a phrase with it, a noun and its diminutive or the word formed from it."""
    one, two = kinds(item), kinds(other)
    explained = item.info['gloss'] and other.info['gloss']
    if 'verb' in one & two or 'verb' in one | two and not explained:
        return bool(PHRASE.search(item.roman)) == bool(PHRASE.search(other.roman)) and \
            bool(CAUSATIVE.search(item.roman)) == bool(CAUSATIVE.search(other.roman))
    if one and two and not one & two:
        return not explained or 'verb' not in one | two and ending(item) == ending(other)
    genders, genders2 = {'m', 'f'} & set(item.info['tags']), {'m', 'f'} & set(other.info['tags'])
    return ending(item) == ending(other) or not genders or not genders2 or bool(genders & genders2)


def one_word(item, other, scope):
    """Whether an entry and the one it refers to are spellings of one word."""
    if not item.words or not other.words or scope or item.language != other.language:
        return False
    decided = pairs().get(tuple(sorted((short(item.key), short(other.key)))))
    if decided is not None:
        return decided
    return relate.apart(item.roman, other.roman) <= REFERENCE and built_alike(item, other) and \
        (not item.info['gloss'] or not other.info['gloss'] or shares(item.info['gloss'], other.info['gloss']))


def families(items, parent=lambda item: ''):
    """The headwords in groups that are spellings of one word: [(main item, its variants)], every item once.

    `parent` gives the older word that an item is linked to.  Two spellings with different parents stay apart, and so does
    a spelling that is too far from the main one.
    """
    heads = [item for item in items if item.words]
    order, root = {id(item): n for n, item in enumerate(heads)}, list(range(len(heads)))

    def top(n):
        while root[n] != n:
            root[n] = n = root[root[n]]
        return n

    referred = defaultdict(int)
    for item in heads:
        others = [item.head] if item.head else []
        for kind, _, scope, other in item.links:
            if other and kind in ('same', 'see'):
                referred[id(other)] += 1
                if one_word(item, other, scope):
                    others.append(other)
        for other in others:
            a, b = top(order[id(item)]), top(order[id(other)])
            root[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for item in heads:
        groups[top(order[id(item)])].append(item)
    out = []
    for group in groups.values():
        mains = []
        for item in sorted(group, key=lambda it: (not it.info['gloss'], not parent(it), -referred[id(it)], order[id(it)])):
            near = [(relate.apart(item.roman, main.roman), n) for n, (main, _) in enumerate(mains) if parent(item) in ('', parent(main))]
            if near and min(near)[0] <= BRACE:
                mains[min(near)[1]][1].append(item)
            else:
                mains.append((item, []))
        out += mains
    return sorted(((main, sorted(rest, key=lambda it: order[id(it)])) for main, rest in out), key=lambda pair: order[id(pair[0])])


def phrase_items(article, items):
    """The verb phrases of an article, for the references that name one."""
    out = []
    for n, run in enumerate(article.runs):
        if run.get('words') and is_verb(run):
            info = words.about([sense(run)])
            for spelling in compounds.alternates(run['words'], [member.roman for member in article.members], short(items[0].key)):
                out.append(Item(f'{items[0].key}:c{n + 1}', items[0].page, items[0].number, spelling, [], items[0].language, info, under=items[0], gloss=info['gloss']))
    return out


def load(articles=None):
    """All items of the book."""
    articles = articles or words.articles()
    heads = headword_items(articles)
    by_article = defaultdict(list)
    for item in heads:
        if item.key.split(':e')[1].split(':')[0] == item.words.article.members[0].number and item.page == item.words.article.members[0].page:
            by_article[id(item.words.article)].append(item)
    parts = [made for article in articles for made in compound_items(article, by_article[id(article)])]
    items = heads + parts
    follow(items, [made for article in articles for made in phrase_items(article, by_article[id(article)])])
    lend(items)
    return items
