"""From entries to words.

Entries that the book joins with a brace share one explanation, so they make one article.  An article is cut into
words: a sense with an origin of its own is another word of the same spelling, and a sense marked (M.), (Poṭ.) or
(K.) belongs to another language of the west or the hills.
"""
import csv
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import extract
import headwords
import parse
import relate

HERE = Path(__file__).parent
HOMOGRAPHS = HERE / 'homographs.csv'
SPELLING = HERE / 'spelling.csv'
LATIN = HERE / 'latin.csv'
LATER = HERE / 'later-senses.csv'
ALIKE = .36                     # how far a word may be from the headword that its entry calls the same
LANGUAGES = {'': 'P', 'M': 'srk', 'Pot': 'poth', 'K': 'kgr'}
DIALECT_TAGS = {'srk': 'dialect:srk:mult:Multan'}


@dataclass
class Member:
    """One headword of an article."""
    key: str
    page: int
    number: str
    roman: str
    gurmukhi: list
    classes: str
    hyphen: bool = False                            # printed with hyphens between its parts, which `roman` has as spaces
    merged: list = field(default_factory=list)      # entries with the same roman, which only add a Gurmukhi spelling


@dataclass
class Article:
    members: list
    groups: list
    runs: list


@dataclass
class Word:
    """A word of one language: the senses of an article that belong together."""
    article: Article
    number: int
    language: str
    suffix: str
    senses: list


def roman(entry):
    """Singh's spelling in lower case.  A raised dot parts two letters that look like one: ਸਬਹਾ is sab·há.

    After n, m, l and ṛ the book writes the h now under the letter and now beside it in one and the same root
    (ਪੜ੍ਹਨਾ, ਪੜਹਾਉਣਾ), so there the dot only stands where a syllable is repeated or the suffix -hár begins.
    """
    if 'h' not in entry.roman.lower() or 'ਹ' not in entry.gurmukhi:
        return headwords.clean_roman(entry.roman)
    steps, _, path = headwords.pair(entry.gurmukhi, entry.roman)
    row, _ = headwords.units(entry.gurmukhi)
    out, before = '', None                              # before: the letter with its own vowel that was written last
    for step, piece, _, same in path:
        letter = steps[step][2] if piece and step is not None and steps[step][0] == 'C' and same else None
        if piece == 'h' and letter is not None and letter - 1 == before and out[-1] in 'kgcjṭḍtdpbnmlṛ':
            out += '·'
        out += piece
        if piece:
            before = letter if letter is not None and row[letter].vowel else None
    return re.sub(r'(?<=[nmlṛ])·(?!h(?:árá?|orá)$)', '', out) if not re.match(r'(h..)·\1', out) else out


# ---------------------------------------------------------------- misprints in the English

@cache
def misprints():
    """{wrong: [(right, entry or '')]} and a pattern that finds any of them."""
    table = {}
    with SPELLING.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            table.setdefault(row['wrong'], []).append((row['right'], row['entry']))
    words = '|'.join(re.escape(word) for word in sorted(table, key=len, reverse=True))
    return table, re.compile(rf'(?<![\w\u0300-\u036f])(?:{words})(?![\w\u0300-\u036f])', re.I)


LINE_END = re.compile(r'(?<=[a-z])- (?=(?!and\b|or\b)[a-z])')                      # a hyphen at the end of a line: pot- belly
V_TOO = re.compile(r'\s*\((?:<i>)?V(?:</i>)?\.?\)')                                # also said with v
BROKEN_COMMA = re.compile(r"(?<![\w.])([A-Za-z]{3,})\.(?=\s+[a-z])")          # restless, unsteady, unstable. uncertain
ABBREVIATED = set("""abl acc adj adv arab beng caus cent comp cont contr conj cor corr dat dim emphat eng fem fut gen gram hind imper imperf indef indic inst instr
    intj intr irreg lit mas masc memb met nat nom obl opp ord part past per pers person plur port prep pres pret pron prov sans sec sing syn var ver viz voc""".split())


def comma(found):
    """A full stop inside a sentence is a comma that lost its tail, unless it ends an abbreviation."""
    return found[0] if found[1].lower() in ABBREVIATED else found[1] + ','


@cache
def latin():
    """{wrong: right} for the names of plants, animals and plant families, and a pattern that finds any of them."""
    with LATIN.open(encoding='utf-8', newline='') as handle:
        table = {row['name']: row['read_as'] for row in csv.DictReader(handle)}
    return table, re.compile('|'.join(rf'(?<![^\W_]){re.escape(name)}(?![^\W_])' for name in sorted(table, key=len, reverse=True)))


def respell(markup, numbers, used=None):
    """Correct the misprints of the English, which is in roman type, and of the Latin.  Panjabi words stay as they are."""
    table, pattern = misprints()
    names, name = latin()

    def named(found):
        if used is not None:
            used.add(found[0])
        return names[found[0]]

    def right(found):
        for word, only in table[found[0].lower()]:
            if not only or only in numbers:
                if used is not None:
                    used.add((found[0].lower(), only))
                return word[0].upper() + word[1:] if found[0][0].isupper() else word
        return found[0]

    markup = re.sub(r'(?<=Ord\. <i>)([A-Z][a-z]+)œ\b', r'\1æ', name.sub(named, markup))      # the names of families end in -æ
    pieces = re.split(r'(<i>.*?</i>|<[^>]*>)', markup)
    return ''.join(piece if piece.startswith('<') else BROKEN_COMMA.sub(comma, pattern.sub(right, LINE_END.sub('-', piece))) for piece in pieces)


# ---------------------------------------------------------------- articles

def label_and_body(markup):
    text, style = parse.flat(markup)
    label, end = parse.classes_at(text, style, 0)
    return label, text[end:].strip()


def articles():
    """The entries of the book, those under one brace together."""
    out, waiting = [], []
    for entry in extract.entries():
        label, body = label_and_body(entry.markup)
        if not body:
            waiting.append((entry, label))      # a headword whose explanation stands after the next one
            continue
        if out and body and out[-1][2] == body and not waiting:
            out[-1][0].append((entry, label))
        else:
            out.append([[(e, own or label) for e, own in waiting] + [(entry, label)], entry.markup, body])
            waiting = []
    assert not waiting
    return [article(entries, markup) for entries, markup, _ in out]


def article(entries, markup):
    members = []
    for entry, label in entries:
        spelling, native = roman(entry), headwords.standard(entry.gurmukhi, entry.roman)
        same = next((m for m in members if m.roman.replace('·', '') == spelling.replace('·', '')), None)
        if same:
            same.merged.append(f'{entry.page}.{entry.number}')
            if native not in same.gurmukhi:
                same.gurmukhi.append(native)
        else:
            members.append(Member(f'singh:p{entry.page}:e{entry.number}', entry.page, entry.number, spelling, [native], label, '-' in entry.roman))
    numbers = {f'{entry.page}.{entry.number}' for entry, _ in entries}
    markup, with_v = V_TOO.subn('', respell(markup, numbers))      # it ends the entry, but holds for the headword
    parsed = parse.parse(markup)
    hand_back(parsed, numbers)
    hand_up(parsed, [member.roman for member in members], numbers)
    groups = [{**group, 'number': n, 'v': bool(with_v)} for n, group in enumerate(plurals(parsed['groups']), 1)]
    if groups and groups[0]['plural']:
        for member in members:
            member.classes = re.sub(r' pl$', '', member.classes)
    runs = parsed['runs']
    for kind, names in parsed['references'].items():        # they stand after the last saying, but hold for the headword
        holder = runs[-1] if kind == 'see' and not translated(runs[-1]) else sense_for(names[0], groups, numbers)
        holder[kind] = holder.get(kind, []) + names
    return Article(members, groups, runs)


@cache
def later_senses():
    """Whose sense or reference it is where `hand_back` or `hand_up` would guess wrongly: [(entry, first words, owner)].

    The owner is the headword, the compound before it, or the sense of the headword with a dialect label.
    """
    with LATER.open(encoding='utf-8', newline='') as handle:
        return [(row['entry'], row['begins'], row['belongs_to']) for row in csv.DictReader(handle)]


def hand_back(parsed, numbers):
    """Give the headword its later senses: BAṆD ... :—baṇd baṇd aḍḍ karná, v. a. To disjoint;—a. Closed, shut.

    A word class after a compound begins a further sense of the compound.  After a saying or a verb phrase it begins one
    of the headword, unless both are verbs.  The run leaves a gap, so that the compounds keep their numbers.
    """
    last, owner = None, ''
    for n, run in enumerate(parsed['runs']):
        if not run.get('continues'):
            last, owner = run, ''
            continue
        verbs = [other['classes'].startswith('v') for other in (last, run)]
        owner = next((owner for entry, begins, owner in later_senses() if entry in numbers and run['text'].startswith(begins)), '') or owner or \
            ('headword' if not last['words'] or verbs == [True, False] else 'compound')
        if owner == 'headword':
            sense = {key: value for key, value in run.items() if key not in ('words', 'continues')}
            parsed['groups'].append({**sense, 'after_runs': n, 'kind': 'class'})
            parsed['runs'][n] = {'words': '', 'classes': '', 'text': '', 'style': '', 'gap': True}
    parsed['groups'].sort(key=lambda group: group['after_runs'])


def hand_up(parsed, heads, numbers):
    """Give the headword a reference that ends the entry: DUÁLÁ ... :—duálá nikalṉá, v. n. To become bankrupt; i. q. Dawálá."""
    run = parsed['runs'][-1] if parsed['runs'] else {}
    if not run.get('words') or not run['text']:
        return
    for kind in ('same', 'see'):
        for reference in run[kind][-1:]:
            named = relate.names(reference)
            own, others = (min(relate.apart(word, name) for word in spellings for name in named) for spellings in (heads, relate.names(run['words'])))
            owner = next((owner for entry, begins, owner in later_senses() if entry in numbers and reference.startswith(begins)), '') or \
                ('headword' if own <= ALIKE and own < others - .03 else 'compound')
            if owner != 'compound':
                run[kind].pop()
                sense_for(reference, parsed['groups'], numbers)[kind].append(reference)


def sense_for(reference, groups, numbers):
    """The sense that a reference at the end of an entry holds for: the last one, but one with a dialect label only if that is decided."""
    general = [group for group in groups if not group['dialects']]
    dialect = any(owner == 'dialect' and entry in numbers and reference.startswith(begins) for entry, begins, owner in later_senses())
    return groups[-1] if dialect or not general else general[-1]


def translated(run):
    """Whether the book explains a saying: its translation is not in italics."""
    return any(ch.isalpha() and mark != 'i' for ch, mark in zip(run['text'], run['style']))


LOCAL = r"[^\W\d_][\w'’\u0300-\u036f-]*"
PLURAL = re.compile(rf"({LOCAL}(?:, {LOCAL})*)(?:\. |\.?$)")
FORMS = re.compile(rf"(?:(?:obl|pl)\. {LOCAL}(?:, |$))+")


def plurals(groups):
    """Move the plural that some nouns name before the meaning to a field of its own: s. f. pl. Láháṇ. (M.) A rope."""
    out, waiting = [], []
    if len(groups) > 1 and FORMS.fullmatch(groups[0]['text']):                  # s. f. obl. hellí, pl. hilláṇ. (M.) A kite
        groups = [{**groups[1], 'classes': groups[0]['classes'], 'parts': groups[0]['text']}, *groups[2:]]
    for group in groups:
        found = PLURAL.match(group['text']) if group['classes'].split()[-1:] == ['pl'] else None
        group = {**group, 'plural': waiting}
        if waiting:
            group['classes'] = re.sub(r' pl$', '', group['classes'])
        if found and re.search(r'[áíúṇṉṭḍṛ]', found[1]):
            group.update(classes=group['classes'][:-3], text=group['text'][found.end():], plural=waiting + [found[1]])
            if not group['text'] and len(groups) > 1:
                waiting = group['plural']
                continue
        out.append(group)
        waiting = []
    return out


# ---------------------------------------------------------------- words of one spelling

@cache
def homographs():
    """Decisions about senses, by the entry and the number of the sense."""
    with HOMOGRAPHS.open(encoding='utf-8', newline='') as handle:
        return {(int(row['page']), row['entry'], int(row['sense'])): row['decision'] for row in csv.DictReader(handle)}


def holds_on(classes, text):
    """Whether the label of the sense before can hold for this one: a verb is no `small tree`, an adjective no `yoke` and a noun not `To pant`."""
    first = (classes.split() or [''])[0]
    return not (first == 's' and re.match('To ', text) or first == 'v' and not re.search(r'\bto\b', text, re.I)
                or first in ('a', 'ad', 'adv', 'prep') and re.match('(?:An?|The) ', text, re.I))


def words(article):
    """The words of an article, the first one first."""
    number, origins, before, out = 0, set(), '', {}
    for group in article.groups:
        n, own = group['number'], group['classes'] and (group['classes'] != before or not group['dialects'])
        before = group['classes'] or before
        classes = before if own or holds_on(before, group['text']) else ''
        if group['classes'].split() == ['part'] and group['parts'] and out:     # "part. jíuṇdá; Future: jíwegá"
            last = list(out.values())[-1][-1]
            last['parts'] = f"Present participle: {group['text']}; {group['parts']}"
            last['same'] += group['same']
            continue
        origin = {*group['origins'], *(statement for *_, statement in group['from'])}
        decisions = {homographs().get((m.page, m.number, n)) for m in article.members} - {None}
        new = n > 1 and bool(origin - origins) if not decisions else decisions == {'new word'}
        if new:
            number, origins = number + 1, set()
        origins |= origin
        for dialect in group['dialects'] or ['']:
            out.setdefault((0 if decisions == {'first word'} else number, LANGUAGES[dialect]), []).append({**group, 'classes': classes})
    first = next(iter(out))[1] if out else 'P'
    return [Word(article, number, language, (f':{number + 1}' if number else '') + (f':{language}' if language != first else ''), senses)
            for (number, language), senses in out.items()]


# ---------------------------------------------------------------- meanings and remarks

STOPS_NOT = re.compile(r"(?:^|[\s(“\"'.])(?:Nat|Ord|lit|Lit|met|meṭ|viz|Dr|Mr|St|No|Vol|sp|var|syn|cf|Capt|Col|Gen|Sir|Hind|Pers|Arab|pl|plur|sing|fem|"
                       r"mas|masc|instr|abl|Beng|Port|&c|[Cc]aus|\w)$")
VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|cannot|may|might|will|would|should|must|does|do|did|consists?|contains?|grows?|occurs?|yields?|"
    r"gives?|takes?|makes?|means?|becomes?|borrows|goes|comes?|lies|begins|resembles?|reckon|say|says|believe|included?|includes|differs?|"
    r"denotes?|appears?|seems?|eats?|carry|carries|wear|causes?|follows?|bears?|ripens?|attains|reaches|attacks|lasts|stands?|serves|refers|"
    r"stirs|keeps?|told|went|came|took|gave|died|varies|vary|lives?|breeds|rests|collect|receives|obtains|amounts|embrace|presses|drag|"
    r"distribute|encouraged|escape|confine|shout|exact|sell|harass|dance|rub|joined|barked|works|quarrelled|germinates|corresponds?|promotes|bare|wrap|"
    r"results|cures|mortgages|remains|furnishes|destroys?|cooks|claim|deducts|appropriated|depends|swells?|shrivels?|approaches|worship|"
    r"advanced|ruled|marry|succeeded|terminated|prevails?|wrested|ejected|emits|prayed|sank|induces|constitutes|distinguishes|considers?|"
    r"flies|signifies|conquer|divided|retains|presents|brings|falls)\b")
ALWAYS = re.compile(r"(?:It|Its|They|Their|This|These|He|She|His|There|When|If|Some|Each|According|Both|We|Also used|Also given|Used|Much used|"
                    r"Introduced|Imported|Said to|Common in|Not uncommon|Seeds used|Is|Has|Usually|Sometimes|Hence|Thus|Timber|Abundant|Supposed|"
                    r"Grows|Sown|Identified|Called|Also called|For English or Latin name)\b(?!,| one\b| although| very\b)")
RELATIVE = re.compile(r"\b(?:who|which|that|when|where|whose|whom|what|to|as|if|until|till)\b[^,;]*$")
NAMING = re.compile(r"[(“\"']*(?:An?|One|Any|Some one|To|O|How|Or)\b(?! (?:man|boy|person|traveller)\b)")      # how a meaning begins


LITERAL = re.compile(r'\(?(?:[Ll]it|[Ii]n comp)\b[^;()]*(?:\([^()]*\))?[^;()]*\)?\.?')
NUMBER = re.compile(r'(?:^|(?<=[.;:] ))\(?(\d)(?:\.?\)|\.) ')


def numbered(text):
    """The meanings that the book numbers: `1. Gum Benjamin ... 2. Frankincense`.  A numbered list inside a remark is left alone."""
    found = list(NUMBER.finditer(text))
    if not found or found[0][1] != '1' or '.' in text[:found[0].start()]:
        return [text]
    starts = [0, *(number.start() for number in found[1:]), len(text)]
    return [NUMBER.sub('', text[a:b]).strip().rstrip(';') for a, b in zip(starts, starts[1:])]


def sentences(text):
    """The sentences of a meaning.  A full stop inside brackets or after an abbreviation does not end one."""
    out, start, depth = [], 0, 0
    for i, ch in enumerate(text):
        depth = max(0, depth + (ch == '(') - (ch == ')'))
        stop = re.match(r'(?:[.!?][”"]?|(?<=[.!?])\))(?=\s+[“"(]?[A-Z])', text[i:]) if ch != ')' else \
            i and text[i - 1] in '.!?' and re.match(r'\)(?=\s+[“"(]?[A-Z])', text[i:])
        if stop and not depth and not (ch == '.' and STOPS_NOT.search(text[start:i])):
            out.append(text[start:i + stop.end()].strip())
            start = i + stop.end()
    return [s for s in out + [text[start:].strip()] if s]


def tells(sentence):
    """Whether a later sentence tells something about the thing, rather than what the word means."""
    if ALWAYS.match(sentence.lstrip('(“"')):
        return True
    if NAMING.match(sentence):
        sentence = re.sub(r'\([^()]*\)', '', sentence)
        return bool(re.search(r'\b(?:is|are) called\b', sentence)) or not sentence.startswith(('To ', 'O ', 'How ')) and \
            any(not RELATIVE.search(sentence[:verb.start()]) for verb in VERB.finditer(sentence))
    return bool(VERB.search(sentence))


ASIDE = re.compile(r"(?:(?:it|its|they|their|these|he|this|(?:when|if) [a-z ]+,? it|ordinarily it|sometimes it|by some|in the Punjab this|at the time|"
                   r"the (?:wood|acorns)) (?!in Panj)(?:[A-Za-z'’,-]+ ){0,8}?(?:\([^()]*\),? )?|(?:the (?:name|bird|ear)|these) )"
                   r"(?:is|are|was|were|has|have|had|can|may|might|will|would|should|must|does|do|consists?|contains?|grows?|occurs?|includes|yields?|"
                   r"snare|hold|executes|attacks|varies|means|signifies|shoot|forms|resembles)\b(?! (?:the vessels|a kind)\b)")
CLAUSES = re.compile(r'(?:[;:](?:—)?|,(?= (?:it|these|the (?:name|bird|ear)) (?:is|are|was|grows|resembles)\b)) (?![^(]*\))')


def asides(sentence):
    """Whether each clause of a sentence is a remark, and the clause: The litter on an elephant; when it has no canopy it is called haudá; a dome."""
    out, at, joint = [], 0, ''
    for mark in [*CLAUSES.finditer(sentence), None]:
        if mark and mark[0] == ', ' and re.match('(?:when|if) ', sentence[at:]):
            continue                                    # when half ripe, it is called ...
        clause = sentence[at:mark.start() if mark else None]
        told = bool(out) and bool(ASIDE.match(clause))
        if out and out[-1][0] == told:
            out[-1][1] += sentence[at - len(joint):at] + clause
        else:
            out.append([told, clause[0].upper() + clause[1:] if told else clause])
        at, joint = (mark.end(), mark[0]) if mark else (None, '')
    return out


def meaning_and_remark(text, derived=False):
    """What a sense means, sentence by sentence, and what the book goes on to tell about the thing.

    A word that is `derived` from another one needs no meaning of its own.
    """
    parts = sentences(text)
    n = 0 if parts and (derived and re.match(r'(?:It is u|U)sed ', parts[0]) or parts[0].startswith('This definition breaks off')) else 1
    if len(parts) > 1 and LITERAL.fullmatch(parts[0]) and not ALWAYS.match(parts[1]) and not re.match(r'(?:In|The phrase) ', parts[1]):
        n = 2                                           # (lit. beloved.) One of the Brahmins who officiate at weddings.
    while n < len(parts) and not tells(parts[n]):
        n += 1
    if n < len(parts) and re.match(r'\([A-Z][^)]*\) ', parts[n]) and not ALWAYS.match(parts[n][1:]):  # (Latin name) is common in ...
        end = parts[n].index(')') + 1
        parts[n:n + 1] = [parts[n][:end], parts[n][end:].strip()]
        n += 1
    more = [p for p in parts[n:] if re.match(r'(?:An?|The) ', p) and not tells(p)]    # a further meaning after the remark
    clauses = [clause for part in parts[:n] for clause in asides(part)]
    first = next((i for i, (told, _) in enumerate(clauses) if told), len(clauses))
    return [clause for _, clause in clauses[:first]], [clause for told, clause in clauses[first:] if not told] + more, \
        ' '.join([clause + '.' * (not clause.endswith(('.', '.)'))) for told, clause in clauses if told] + [p for p in parts[n:] if p not in more])


# ---------------------------------------------------------------- one sense, field by field

NEGATED = re.compile(r"A\b[.,]?\s*(?:not|prio\.)|Aj a goat")                     # A not, jog fit.
ALSO = re.compile(r"\(?(?:Also(?: call[eë]d| written)?|Called also|Properly) ((?!used)(?:" + LOCAL + r")(?:(?:,| or| and)? " + LOCAL + r"){0,3})\.?\)?")
USED = re.compile(r"\((?:Rarely |Also )?[Uu]sed\b[^)]{0,60}\)|(?:Rarely|Also) used\b.{0,40}|Also used metaphorically")


IN_SENSE = re.compile(r'[\s;,.]*\(?(?:\b(?:also|and)\b,? )?\b(in (?:the|this) (?:first|last|former|latter|best)(?: last)?(?: sense)?)\b[ ,]*\)?(?= and\b|;|$)')
LAST_PLURAL = re.compile(rf"[,;.] pl\. ({LOCAL}(?:, {LOCAL})*)\.?$")
LEFT_OVER = re.compile(r'(?:^|[\s;,.]+)(?:[Aa]lso|and|and also)\b[\s,;]*$')         # ...; also the same as X
IN_PLACES = re.compile(r'[\s;,.]*\bin some places the \S+ is$')                 # ... the same as X


def read(sense):
    """The meaning, remarks and origin of a sense, with everything that is no meaning put in a field of its own.

    A remark comes with the meaning that it is about.
    """
    text, scope = sense['text'], []
    if sense['same'] or sense['see'] or sense['with']:      # a reference that holds for one of the senses only
        scope = [found[1] if found[1].endswith('sense') else found[1] + ' sense' for found in IN_SENSE.finditer(text)]
        scope += ['in some places'] if IN_PLACES.search(text) else []
        text = LEFT_OVER.sub('', IN_SENSE.sub('', IN_PLACES.sub('', text))).strip()
    text = re.sub(r',? as in$', '', text)
    last = LAST_PLURAL.search(text)                     # A son, pl. jáíáṇ
    last = last if last and re.search(r'[áíúṇ]', last[1]) else None
    text = text[:last.start()] if last else text
    text = re.sub(r'^Is (an?|the|spoken)\b', lambda word: word[1].capitalize(), text)       # Is a tree which is common in ...
    derived, meanings, remarks = any(not re.match('f(?:rom|or) of ', name) for name in sense['form']), [], []
    for part in numbered(text):
        found, more, remark = meaning_and_remark(part, derived)
        meanings += found + more
        remarks += [(found[-1] if found else '', remark)] if remark else []
    if len(meanings) == 1 and NEGATED.match(meanings[0]) and remarks:
        meanings, remarks = [*meanings, remarks[0][1]], []
    out = {'scope': scope, 'meaning': [], 'remark': [], 'same': list(sense['same']), 'plural': list(sense['plural']) + ([last[1]] if last else []), 'usage': [],
           'origin': [re.sub(r'\bwork\b|\bward\b', 'word', statement) for *_, statement in sense['from']] + sense['made'] + sense['origins']}
    for n, part in enumerate(meanings):
        if len(meanings) > 1 and n == 0 and NEGATED.match(part):
            out['origin'].append(part.rstrip('.'))
        elif len(meanings) > 1 and re.fullmatch(rf'pl\. {LOCAL}\.', part):
            out['plural'].append(part[4:-1])
        elif re.fullmatch(rf'{LOCAL}(?:, {LOCAL})*\.?', part) and all(re.search(r'[áíúṇṉṭḍṛ]', name) for name in part.split(',')) and 'ship' not in part:
            out['same'].append(part.rstrip('.'))        # i. q. left out
        elif ALSO.fullmatch(part) and re.search(r'[áíúṇṉṭḍṛ]', part):
            out['same'].append(ALSO.fullmatch(part)[1])
        elif n and USED.fullmatch(part):
            out['usage'].append(part.strip('(). '))
        else:
            out['meaning'].append(part)
    for meaning, remark in remarks:
        if ALSO.fullmatch(remark) and re.search(r'[áíúṇṉṭḍṛ]', remark):
            out['same'].append(ALSO.fullmatch(remark)[1])
        elif USED.fullmatch(remark):
            out['usage'].append(remark.strip('(). '))
        else:
            out['remark'].append((meaning, remark))
    return {**sense, **out}


# ---------------------------------------------------------------- word classes, meanings and origins of a word

CLASS_TAGS = {'s': 'noun', 'm': 'm', 'f': 'f', 'ad': 'adv', 'adv': 'adv', 'adj': 'adj', 'pron': 'pron', 'proṉ': 'pron', 'prep': 'prep',
              'pṛep': 'prep', 'postp': 'postp', 'conj': 'conj', 'con': 'conj', 'intj': 'interj', 'íntj': 'interj', 'inter': 'interj',
              'part': 'participle', 'particle': 'part', 'num': 'num', 'pl': 'pl', 'sing': 'sg', 'voc': 'voc', 'obl': 'obl', 'fut': 'fut'}


def tags(classes):
    """The tags for a label such as `s m`, `v a n` or `m a`.  An `a` is transitive after a `v` and an adjective elsewhere."""
    out, verb = [], False
    for label in classes.lower().split():
        if label == 'v':
            verb = True
            out.append('verb')
        elif verb and label in 'anu':
            out.append('tr' if label == 'a' else 'intr')
        else:
            verb = False
            tag = 'adj' if label == 'a' else CLASS_TAGS.get(label)
            if tag:
                out.append(tag)
    return list(dict.fromkeys(out))


NAMES = set("""O I God Providence Nat Barahm Adam Adam's Abyssinia Arabia Bengal Brahmans Chinese Christmas Dehli Dera Egypt Egyptian English Europe European
    French Friday Ganges Gulab Gundapur Greece Grecian Gr Hassan Hazara Hindu Hindus Hindú Iceland India Indian Indra Indra's Italian Jhelum Karishna Khatran Krishna Krishna's
    Madras Mecca Monday Mughals Muhamad Muhammad's Muhammadan Muhummadan Persia Persian Pharaoh Plato Poh Prussian Ravana Rigveda Roman Rome Saharanpur
    Sanskrit Satan Saturday Saturn Sikh Sikhs Simla Solomon Sunday Thibetan Thursday Trans Tuesday Turkey Turkish Vedas Vishnu Vishnú Wednesday Yama's
    Abelmoschus Acer Aconitum Aegle Aerua Allium Alœ Amaranthus Ammannia Amyris Anabasis Andromeda Andropogon Anethum Artemisia Arum Asteracantha Astragalus Avena Ballota Bauhinia
    Benincasa Bombax Boucerosia Brassica Buxus Cannabis Caroxylon Casarca Cassia Celosia Centaurea Chamærops Chavica Chenopodium Chrysanthemum Cicer Cimex Citrus Cleome Cyperus
    Cuminum Cucurbita Cymbopogon Cæsalpinia Datisca Datura Dolichos Eleusine Elæodendron Eryngium Eugenia Ficus Fagopyrum Francoeuria Guilandina Helianthus Holcus
    Indigofera Ipomea Jasminum Jatropha Juniperus Lallemantia Lepidium Luffa Lycium Macrones Mathiola Melilotus Mentha Ocymum Ophelia Panderia
    Pentatropis Petroselinum Phaseolus Phœnix Picrorhiza Pistacia Pisum Plectranthus Plumbago Polyanthes Portulaca Ptychotis Punica
    Quercus Saccharum Sageretia Salix Salsola Salvadora Sarcostemma Sedum Solanum Spondias Sterculia Suæda Tamarix Terminalia Trichodesma Trifolium
    Urginia Vernonia Viola Vitex Vitis Zinziber Zizyphus""".split())
OUTSIDE = {'Arabic': 'Arabic', 'Persian': 'Persian', 'English': 'English', 'Eng.': 'English', 'Turkish': 'Turkish', 'Turkí': 'Turkish', 'Turki': 'Turkish', 'Tatari': 'Turkic',
           'Tátár': 'Turkic', 'Tátárí': 'Turkic', 'Portuguese': 'Portuguese', 'Port.': 'Portuguese', 'French': 'French', 'Greek': 'Greek', 'Hebrew': 'Hebrew',
           'Latin': 'Latin', 'Pashto': 'Pashto', 'Pushto': 'Pashto', 'Syriac': 'Syriac'}


def small(text):
    """A meaning in lower case, but for names.  Singh begins every sense with a capital."""
    def first(found):
        word = found[2]
        return found[0] if word in NAMES or re.match(r'\.\s*[A-Z]', text[found.end():]) or re.search(r'[áíúṇṉṭḍṛ]', word) else \
            found[1] + word[0].lower() + word[1:]
    return re.sub(r"((?:(?:^|; )(?:\([^()]*\) )?[(“\"']*(?:[Ll]it\.,? |[Mm]et\. )?|\([Ll]it\.? ))([A-ZÆŒ][^\W\d_'’]*(?:'s)?)", first, text).replace('(Lit.', '(lit.')


def gloss(meanings):
    """The senses in one line: `; ` between them, but none around a bracket.  The book also has a colon between two senses."""
    meanings = [re.sub(r'(?<=[\w)])(?<! plants)(?<! for)(?<!æ): (?=[A-Za-z(])|(?<=æ): (?=[A-Z])', '; ', meaning) for meaning in meanings]
    out = ''
    for part in dict.fromkeys(small(p if re.search(r'&c\.$|\bp\.m\.$', p) else p.rstrip('. ')) for p in meanings):
        out += (' ' if out and (part.startswith('(') or re.fullmatch(r'\([^()]*\)', out)) else '; ' if out else '') + part
    return out


def about(senses, own=''):
    """Everything about a word that needs no other entry: tags, gloss, remarks, origin and references by name."""
    senses = [read(sense) for sense in senses]
    out = {field: [x for sense in senses for x in sense[field]] for field in
           ('scope', 'remark', 'same', 'see', 'with', 'form', 'plural', 'usage')}
    labels = [tags(own if n == 0 and own else sense['classes']) for n, sense in enumerate(senses)]
    out['tags'] = list(dict.fromkeys(tag for tag in [t for label in labels for t in label if t not in ('m', 'f', 'pl')] +
                                     [t for label in labels for t in label]))
    meanings = [part for sense in senses for part in sense['meaning']]
    out['gloss'], out['last'] = gloss(meanings), meanings[-1] if meanings else ''
    out['etymology'] = list(dict.fromkeys(x for sense in senses for x in sense['origin']))
    donors = [name for sense in senses for language, *_ in sense['from'] for name in re.findall(r'\w+\.?', language)] + \
        [name for sense in senses for name in sense['origins']]
    out['loan'] = list(dict.fromkeys(OUTSIDE[name] for name in donors if name in OUTSIDE))
    out['parts'] = [sense['parts'] for sense in senses if sense['parts']]
    out['v'] = any(sense['v'] for sense in senses)
    return out
