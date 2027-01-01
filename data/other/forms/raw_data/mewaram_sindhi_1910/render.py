"""From a parsed article part (parse.py) to what Jambu stores: gloss, tags, origin, notes, phrases and relations."""
import re

from meaning import NAMES, REGION, STYLE, SUBJECT, expanded, lower_first, senses
from parse import POS, similar

SLOT = re.compile(r'⟦(?:([^:⟦⟧]*):)?([^⟦⟧]*)⟧')
RELATION = {                                                     # "(dim. of X)"
    'dim': 'dim', 'p. p': 'pp', 'p.p': 'pp', 'past part': 'pp', 'past participle': 'pp', 'pl': 'pl', 'plu': 'pl', 'plural': 'pl',
    'fem': 'fem', 'feminine': 'fem', 'caus': 'caus', 'causal': 'caus', 'causative': 'caus', 'cau': 'caus', 'causative form': 'caus',
    'obl. pl': 'obl', 'obl': 'obl', 'oblique': 'obl', 'obl. sing': 'obl', 'oblique form': 'obl', 'oblique plural': 'obl', 'inflected pl': 'obl',
    'obl. form': 'obl', 'inflected form': 'obl', 'oblique case': 'obl', 'inflected': 'obl', 'inflection': 'obl', 'oblique singular': 'obl',
    'sing': 'sg', 'sing. form': 'sg', 'singular': 'sg', 'past': 'past', 'p. t': 'past', 'past.t': 'past', 'past tense': 'past',
    'imper': 'imper', 'imp': 'imper', 'imperative': 'imper', 'sing. imper': 'imper', 'pres. p': 'presp', 'present part': 'presp', 'present participle': 'presp',
    'cor': 'corruption', 'corr': 'correlative', 'corruption': 'corruption', 'n. cor': 'corruption', 'a corruption': 'corruption',
    'contr': 'contraction', 'contraction': 'contraction', 'short form': 'contraction', 'passive': 'passive', 'emph': 'emph', 'emphatic form': 'emph',
    'nom. pl': 'pl', 'n. pl': 'pl', 'agent case': 'obl', 'male': 'male', 'freq': 'freq', 'frequentative': 'freq', 'intensive': 'freq',
    'derived': 'from', 'abs. n': 'n', 'comp': 'comparative', 'mas': 'male', 'pres. part': 'presp', 'pr. p': 'presp',
    'locative': 'obl', 'loc': 'obl', 'dat': 'obl', 'gen': 'obl', 'ablative': 'obl', 'abl': 'obl', 'locative case': 'obl', 'genitive': 'obl',
    'p. tense': 'past', 'obl. of the pl': 'obl', 'pl. oblique': 'obl', 'plu. oblique': 'obl', 'oblique pl': 'obl', 'poss. case': 'obl', 'obj. case': 'obl', 'correlative': 'correlative',
}
PLAIN = {'male': 'male', 'male plant': 'male', 'small': 'dim', 'fruit': 'fruit', 'seed': 'seed', 'passive': 'passive', 'causative': 'caus'}
LABEL_OF = {'v. t. caus': 'caus.', 'p. p': 'p. p.', 'p.p': 'p. p.', 'n. dim': 'dim.', 'dim': 'dim.', 'pl': 'pl.', 'n. pl': 'pl.', 'fem': 'fem.', 'n. fem': 'fem.',
            'caus': 'caus.', 'past part': 'p. p.', 'abs. n': 'abs. n.', 'pres. p': 'pres. p.', 'past': 'past', 'p. t': 'past', 'imper': 'imper.', 'Imper': 'imper.', 'imp': 'imper.'}
REL = '|'.join(re.escape(x).replace(r'\.', r'\.?').replace(r'\ ', r'\s*') for x in sorted(RELATION, key=len, reverse=True))
OF = re.compile(r'\(?\s*(?:[Tt]he\s+|[Aa]n?\s+)?(?:only in the\s+)?(?<![A-Za-z])(%s)\.?\)?\.?\s*(?:form\s+)?(?:of|(?<=corr)\s*to|(?<=corr\.)\s*to|(?<=cor)|(?<=cor\s))\s*(⟦[^⟦⟧:]*⟧(?:\s*(?:,|or|and|&)\s*⟦[^⟦⟧:]*⟧)*)(?:,?\s*etc\b\.?)?\s*(\)?)\s*[.,;]?' % REL, re.I)
FROM = re.compile(r'\(\s*_?([Ff]rom|[Ff]r\.|[Dd]erived from)_?\s*(⟦[^⟦⟧:]*⟧[^()]*)\)\s*\.?')
OPPOSITE = re.compile(r'[,;(]?\s*\b(?:(?:as\s+|the\s+)?opp(?:osite(?=\s*(?:to|of))|osed)?)\b\.?\s*(?:to|of)?\s*(?:an? )?(⟦[^⟦⟧:]*⟧(?:\s*(?:,|or|and|&)\s*⟦[^⟦⟧:]*⟧)*)(?:\s*under\s*⟦[^⟦⟧]*⟧)?\s*\)?')


REMARK = {'Hindu': 'used by Hindus', 'a bird': ''}
SHAH = 'used in Shāh jo Risālo'                                 # the poet Shāh Abdul Latīf
CLASS = '|'.join(re.escape(x).replace(r'\ ', r'\s*') for x in sorted(POS, key=len, reverse=True))


def worded(m, out, say):
    """'(X n. Meaning)': a word with its own class and meaning"""
    x = re.match(r'\(\s*⟦([^:⟦⟧]*)⟧\s*,?\s*_\s*(%s)\s*\.?\s*_\s*\.?\s*([^()⟦⟧]*)\)' % CLASS, m.group(0))
    out['subs'].append(dict(label=x.group(2), forms=x.group(1).split('|'), gloss=english(x.group(3), say)))
    return ' '


def key(label):
    return re.sub(r'\s+', ' ', label.strip(' .').lower()).replace('p.p', 'p. p')


def words(slot):
    """the Sindhi strings of one or more ⟦…⟧"""
    return [w for m in SLOT.finditer(slot) for w in m.group(2).split('|') if w.strip()]


def derived(said, say):
    """'⟦X⟧ + ⟦Y⟧' -> '<i>X</i> + <i>Y</i>', '⟦X⟧ A tail' -> '<i>X</i> ‘a tail’'"""
    said = SLOT.sub(lambda m: f'<i>{say_all(m.group(2), say)}</i>', said).strip(' .,')
    said = re.sub(r'(?<=</i> )(An?|The)(?= )', lambda m: m.group().lower(), said)
    return re.sub(r'(?<=</i> )((?:[A-Z]|an? |the )[^,<]*[^,<\s])', r'‘\1’', said)


def render(item, say):
    """item -> dict; `say` turns a Sindhi string into roman letters"""
    text = re.sub(r'\s+', ' ', item['text'])
    out = dict(tags=[], origin=[], notes=[], usage=[], also=[], of=[], opposite=[], region=[], subs=[], refs=item['refs'],
               spelling=list(item['spelling']), beside=list(item['beside']), compare=[], varieties=[], named='')
    m = re.match(r'\s*\(\s*⟦([^:⟦⟧]*)⟧\s*\)\s*\.?', text)                                         # "X n. (Y) meaning"
    if m and item['forms'] and re.search(r'[A-Za-z]', text[m.end():]):
        out['spelling' if similar(item['forms'][0], m.group(1).split('|')[0]) else 'beside'] += m.group(1).split('|')
        text = text[m.end():]

    def compare(m):
        out['compare'] += words(m.group(1))
        return ' '
    text = re.sub(r'\(\s*_?(?:cf|comp)\.?_?\.?\s*(⟦[^:⟦⟧]*⟧)\s*\)', compare, text)
    text = re.sub(r',?\s*(?:\bwhich\s+[Ss]ee\b|_?(?<![A-Za-z])q\. ?v_?\.?_?)\s*[.,]?(?:\s*under\s*⟦[^⟦⟧]*⟧)?\s*\.?', ' ', text)
    text = re.sub(r'\bSee\s+etc\.,\s*under\s*⟦[^⟦⟧]*⟧', ' ', text)
    text = re.sub(r'(\[[^\][]*\](?:\s*\.?\s*\(_[a-z]+_\.?\))?)\s*\.?\s*(?:or|and|&)\s*[,.]?\s*(?=\[)', r'\1 ', text)
    text = re.sub(r'\b[Ii]n\s*\[(?:pl|plu)\]\s*\.?\s*', ' (in the plural) ', text)
    text = re.sub(r'(⟦[A-Za-z][^:⟦⟧]*:[^⟦⟧]*⟧)\s*,?\s*in\s*(?=⟦[A-Za-z][^:⟦⟧]*:)', r'\1 ', text)
    text = re.sub(r'\[(%s)\]\s*\.?\s*of\s*(?=⟦)' % '|'.join(map(re.escape, LABEL_OF)), lambda m: LABEL_OF[m.group(1)] + ' of ', text)

    # "(colloq. X)", "(X Up. S.)": what the word is in another style or place
    def variety(m):
        out['varieties'].append((words(m.group(0)), 'colloquial' if 'olloq' in m.group(0) else 'lower' if 'L' in SLOT.sub('', m.group(0)) else 'upper'))
        return ' '
    text = re.sub(r'\(\s*_?[Cc]olloq\.?_?\.?\s*⟦[^:⟦⟧]*⟧\s*\)|\(\s*⟦[^:⟦⟧]*⟧\s*,?\s*_?(?:Up|L|U)\. ?S\.?_?\.?\)', variety, text)
    text = re.sub(r'\(\s*_?Hindi_?\s*⟦([^:⟦⟧]*)⟧\s*\)', lambda m: out['origin'].append(f'Hindi <i>{say_all(m.group(1), say)}</i>') or ' ', text)

    text = re.sub(r'(\(\s*(?:[Ff]rom|[Ff]r\.)\s*)⟦(?:n|a|v|v\. ?t|v\. ?i):([^⟦⟧]*⟧\s*\))', r'\1⟦\2', text)
    # forms of the word (n., a., p. p., dim. ...) are rows of their own
    def sub(m):
        label, forms = m.group(1), [f for f in m.group(2).split('|') if f.strip()]
        rest = re.sub(r'^\W*(?:etc|&c)\b\.?\W*$', '', m.group(3) or '')
        out['subs'].append(dict(label=label, forms=forms, gloss=english(rest, say) if rest else ''))
        return ' '

    def placed(m):
        out['subs'].append(dict(label=m.group(1), forms=m.group(2).split('|'), gloss='', region='lower' if m.group(3) == 'L' else 'upper'))
        return ' '
    text = re.sub(r'\(\s*⟦(?!ref:|under:)([A-Za-z][^:⟦⟧]*):([^⟦⟧]*)⟧\s*_(Up|L|U)\. ?S_?\.?_?\s*\)', placed, text)
    text = re.sub(r'\(\s*⟦(?!ref:|under:)([A-Za-z][^:⟦⟧]*):([^⟦⟧]*)⟧\s*,?\s*([^()⟦⟧]*[A-Za-z][^()⟦⟧]*)\)\s*\.?', sub, text)
    text = re.sub(r'\(\s*⟦([^:⟦⟧]*)()⟧\s*,?\s*_\s*(?:%s)\s*\.?\s*_\s*\.?\s*[^()⟦⟧]*\)\s*\.?' % CLASS, lambda m: worded(m, out, say), text)
    text = re.sub(r'(?:[Ii]ts\s+(male|fruit|seed)(?:\s+is)?|(Male plant))\s*(⟦[^:⟦⟧]*⟧)\s*\.?',
                  lambda m: out['subs'].append(dict(label=PLAIN[(m.group(1) or m.group(2)).lower()], forms=words(m.group(3)), gloss='')) or ' ', text)
    text = re.sub(r'\(\s*(?:[Ii]ts\s+)?_?(male|[Mm]ale plant|[Ss]mall|[Ff]ruit|[Ss]eed|passive|causative)_?\s*(⟦[^:⟦⟧]*⟧)\s*\.?\s*\)',
                  lambda m: out['subs'].append(dict(label=PLAIN[m.group(1).lower()], forms=words(m.group(2)), gloss='')) or ' ', text)
    text = re.sub(r'\(?\s*_small_\s*⟦([^:⟦⟧]*)⟧\s*\)?', lambda m: out['subs'].append(dict(label='dim', forms=m.group(1).split('|'), gloss='')) or ' ', text)
    text = re.sub(r'(?:\(\s*[Ii]n|\()?\s*⟦(?!ref:|under:)([A-Za-z][^:⟦⟧]*):([^⟦⟧]*)()⟧\s*(?:\)|\.)?', sub, text)
    text = re.sub(r'\b(?:See|see|Same as|same as|Vide|vide)(?: also)?(?: under)?\s*\.?\s*⟦ref:[^⟦⟧]*⟧(?:\s*under\s*⟦under:[^⟦⟧]*⟧)?\s*[.,;]?', ' ', text)
    text = re.sub(r'⟦(?:ref|under):[^⟦⟧]*⟧', ' ', text)
    text = re.sub(r'_\s*(of|to|only|from)\b', r'_ \1', text)
    plain = re.sub(r'_((?:%s)\.?)_' % REL, r'\1', text, flags=re.I)

    last = item['labels'][-1] if item['labels'] else ''
    if re.match(r'\s*of\s*⟦', plain) and last in LABEL_OF:
        plain = LABEL_OF[last] + ' ' + plain.lstrip()

    def meaning(m):
        out['named'] = lower_first(m.group(2).strip())
        return m.group(1)
    plain = re.sub(r'((?:p\. ?p|\[[Ii]mper\]\s*|imper)\.?\s*of\s*⟦[^⟦⟧:]*⟧\s*\)?)\.?\s*(To [a-z][^.;()⟦⟧]*)', meaning, plain)

    def of(m):
        if re.search(r'\(\s*from\s*⟦[^⟦⟧]*⟧,\s*$', plain[:m.start()]):                                      # "(from X, plural of Y the branch of a tree)"
            return m.group(0)
        out['of'].append((RELATION[relkey(m.group(1))], words(m.group(2))))
        return ' ' if m.group(3) or not m.group(0).lstrip().startswith('(') else ' ('
    plain = OF.sub(of, plain)
    plain = re.sub(r'\(\s*(?=[.)\[]|$)', ' ', plain)

    def origin(m):
        out['origin'].append('from ' + derived(m.group(2), say))
        out['of'].append(('from', words(m.group(2))))
        return ' '
    plain = FROM.sub(origin, plain)

    def opposite(m):
        out['opposite'] += words(m.group(1))
        return ' ' if m.group(0).lstrip().startswith('(') == m.group(0).rstrip().endswith(')') else '('
    plain = re.sub(r'_[Oo]pp(?:osite|osed)?\.?(?: to)?_\s*\.?\s*(?:to\b)?', 'opp to ', plain)
    plain = re.sub(r'\bopp to\b', 'opposed to', OPPOSITE.sub(opposite, plain))
    plain = re.sub(r'\(\s*(?:also|or)\s+(⟦[^⟦⟧:]*⟧)\s*\)', lambda m: out['also'].extend(words(m.group(1))) or ' ', plain)
    plain = re.sub(r'\(?\s*\b[Aa]lso\s+(⟦[^⟦⟧:]*⟧)\s*\)?\s*[.;]?', lambda m: out['also'].extend(words(m.group(1))) or ' ', plain)

    # "cor. of Center", "(cor. of Lord) The Viceroy": an English word
    def english_word(m):
        word = m.group(2).strip("'‘’")
        out['origin'].append('corruption of ' + (word if word.lower() == 'frank' else f'English ‘{word.lower() if word not in NAMES else word}’'))
        rest = plain[m.end():]
        alone = not re.search(r'[A-Za-z]', re.sub(r'\([^()]*\)', '', rest))
        if m.group(0).lstrip()[:1] == '(' or not m.group(1).strip() and m.start() == 0 and not alone:
            return ' '
        return f"{m.group(1).strip() or '; '} {word if word in NAMES else word.lower()} "
    plain = re.sub(r"(^\s*|[.;]\s*|(?<=[a-z]) (?=_?cor_?\.))(?:_?n\. )?\(?_?cor_?\.?_?\s*of ('?[A-Za-z]+'?)[.;]?\s*\)?", english_word, plain, flags=re.I)

    # phrases: "(as X Evil speaker)", "(X Evil speaker)"
    def phrase(m):
        out['usage'].append((words(m.group(1)), english(m.group(2), say)))
        return ' '
    plain = re.sub(r'\(\s*(?:as|as in|thus|e\. ?g\.?|_e\. ?g_\.?)?[,:]?\s*(⟦[^⟦⟧:]*⟧)\s*,?\s*((?:[A-Z]|_?to\b|a\b|an\b|the\b)[^()⟦⟧]*)\)', phrase, plain)
    plain = re.sub(r'(?:\(\s*(?:as|as in|thus|e\. ?g\.?|_e\. ?g_\.?)[,:]?|,?\s*\bas\s*\()\s*(⟦[^⟦⟧:]*⟧)\s*\)', lambda m: out['usage'].append((words(m.group(1)), '')) or ' ', plain)

    plain = re.sub(r'[,;]?\s*\b(?:as|thus|e\. ?g\.)[,:]?\s*(⟦[^⟦⟧:]*⟧)\s*((?:[A-Z][^.;⟦⟧()]*(?:\([^()⟦⟧]*\))?[^.;⟦⟧()]*)?)(?=[.;]|\s*$)', phrase, plain)
    # labels
    single = len(senses(re.sub(r'\([^()]*\)', ' ', plain))) <= 1

    def label(m):
        inside, k = m.group(1), key(re.sub('_', '', m.group(1)))
        k2 = re.sub(r'^in ', '', re.sub(r'[.\s]+', ' ', k).strip())
        first = not re.search(r'[A-Za-z]', re.sub(r'\([^()]*\)', '', plain[:m.start()]))
        if k2 in REGION:
            if single or first:
                out['region'].append(REGION[k2])
                return ' '
            return ' (Upper Sind) ' if REGION[k2] == 'upper' else ' (Lower Sind) '
        if k in ('shah', 'shah-jo-risalo', "shah's"):
            out['notes'].append(SHAH)
            return ' '
        if k2 in ('indic', 'ind'):
            out['notes'].append('marked “indicative”')
            return ' '
        if k in STYLE:
            if single or first:
                out['tags'].append(STYLE[k])
                return ' '
            return ' (%s) ' % SUBJECT.get(k, STYLE[k])
        if k in ('pl', 'plu', 'plural', 'in pl', 'n. pl', 'n. plural', 'fem', 'mas') and (single or first):
            out['tags'].append('f' if k == 'fem' else 'm' if k == 'mas' else 'pl')
            return ' '
        if re.fullmatch(r'in comp(osition|ounds?)?', k):
            return ' (in compounds) '
        if k in SUBJECT and ('_' in inside or k in ('hind', 'mah', 'naut', 'gram', 'com', 'med', 'bot', 'arith', 'geom', 'math')):
            return ' (%s) ' % SUBJECT[k]
        c = re.fullmatch(r'corr?\.? ?of ([^⟦⟧]+)', k)
        if c:
            out['origin'].append('corruption of ' + re.sub('_', '', inside).split(' of ', 1)[-1].split('of ', 1)[-1].strip(' .'))
            return ' '
        if re.match(r'\s*_In ', inside):
            return ' (in ' + inside.strip()[4:] + ') '
        if k == 'biluchi':
            out['origin'].append('marked “Biluchi”')
            return ' '
        if re.fullmatch(r'[1-9]|i{1,3}', k):
            return ' ; '
        return m.group(0)
    plain = re.sub(r'\(([^()]*)\)', label, plain)
    plain = re.sub(r'\[([^\][]*)\]\s*\.?', lambda m: class_mark(m, out), plain)
    plain = re.sub(r'(⟦[^⟦⟧]*⟧)\s+([A-Z][a-z]*)\b', lambda m: after_word(m, plain), plain)
    out['gloss'] = english(plain, say)
    alone = re.fullmatch(r'\(([^()]*)\)', out['gloss'])                         # "See X (used only in the pl.)": a remark, no meaning
    if alone and (item['refs'] or out['of']):
        out['gloss'] = ''
        out['notes'] += [x for x in [REMARK.get(alone.group(1), alone.group(1))] if re.search('[a-z]', x)]
    elif alone:
        out['gloss'] = alone.group(1)
    if item['refs']:                                                             # what is left of "See X, etc. under Y"
        out['gloss'] = re.sub(r'(^|; )(?:etc\.?|also|under|same as|and|or|\(\d(?: & \d)?\))(?=;|$)', '', re.sub(r'\b(etc\.?,? )+(?=etc|under)', '', out['gloss'], flags=re.I),
                              flags=re.I).strip(' ;')
    return out


FIELDS = set(SUBJECT.values()) - {'Hindu', 'Muslim', 'in the plural', 'in compounds'}


def after_word(m, text):
    """'... of X The next sense': a full stop is missing, but not inside a bracket"""
    if m.group(2) in NAMES:
        return m.group(0)
    before = text[:m.start()]
    if before.count('(') > before.count(')'):
        return f'{m.group(1)} {m.group(2).lower()}'
    return f'{m.group(1)}. {m.group(2)}'


def class_mark(m, out):
    k = m.group(1).strip()
    if k in POS:
        out['tags'] += POS[k].split()
        return ' ; '
    return m.group(0)


def relkey(text):
    t = re.sub(r'\s+', ' ', text.strip()).lower()
    if t in RELATION:
        return t
    for x in RELATION:
        if re.fullmatch(re.escape(x).replace(r'\.', r'\.?').replace(r'\ ', r'\s*'), t):
            return x
    raise KeyError(text)


def say_all(slot, say):
    said = [say(w) for w in slot.split('|') if w.strip()]
    return ', '.join(said[:-1]) + ' or ' + said[-1] if len(said) > 1 else ''.join(said)


def english(text, say):
    """running English -> gloss: senses joined by semicolons, first letters lower-cased, Sindhi words in roman letters"""
    text = re.sub(r'(\(_?(?:literally|liter|lit|orig(?:inally)?)_?)\._? ([A-Z0-9])', lambda m: m.group(1) + (' ' if m.group(1).count('_') != 1 else '_ ') + m.group(2).lower(), text, flags=re.I)
    text = re.sub(r'\(_?liter_?(?= [a-z])', '(literally', text)
    text = re.sub(r'\(_?orig(?:inally)?_?(?= [a-z])', '(originally', text, flags=re.I)
    text = re.sub(r'_([^_]*)_', lambda m: '_' + re.sub(r'([;.]) (?=[A-Z]|[^.]{4,})', r'_\1 _', m.group(1)) + '_', expanded(text))
    text = SLOT.sub(lambda m: ' ' + say_all(m.group(2), say) + ' ', text)
    text = re.sub(r'\s+([,.;:)!?])', r'\1', re.sub(r'\(\s+', '(', text))
    text = re.sub(r'\(\s*[;,.]+\s*', '(', re.sub(r'\s*:\s*$|(?<=\S)\s+[Aa]lso\s*\.?\s*$', '', text))
    text = re.sub(r'\(\s*[.,;]*\s*$', ' ', re.sub(r'\(\s*[.,;]*\s*\)', ' ', text))
    parts = []
    for sense in senses(text):
        sense = lower_first(re.sub(r'\s+', ' ', re.sub(r'^[\s)]+', '', sense)).strip(' ,.;') + ('.' if re.search(r'(&c|etc)\.$', sense.strip()) else ''))
        sense = re.sub(r'_([^_]*)_', r'\1', sense)
        sense = re.sub(r'\s+([,.;:)])', r'\1', sense).strip()
        sense = re.sub(r'[,;]?\s+(?:e\. ?g|viz|thus)\.?$', '', sense)                 # it introduced a phrase that is stored apart
        sense = re.sub(r'(?<!etc)(?<!&c)(?<! [a-z])\.\)', ')', sense)
        if sense.count('(') < sense.count(')'):
            sense = sense[::-1].replace(')', '', 1)[::-1]
        if sense.count('(') > sense.count(')'):
            sense += ')'
        sense = re.sub(r'(?<![A-Za-z])([A-Z]\. ?[A-Z])$', r'\1.', sense)
        if re.search(r'[A-Za-z0-9]', sense) and sense not in parts:
            parts.append(sense)
    gloss = re.sub(r'\s*[.,;]?\s*[—–]\s*$', '', '; '.join(parts))
    gloss = re.sub(r'\s+', ' ', gloss.replace('_', ''))
    gloss = re.sub(r'; (\((?:Upper|Lower) Sind\))(?=; |$)', r' \1', gloss)       # a region stands after the sense that it belongs to
    gloss = re.sub(r'(^|; )(\([^()]*\)); ', r'\1\2 ', gloss)                      # any other bracket alone belongs to the next sense,
    last = re.search(r'; \(([^()]*)\)$', gloss)
    if last and last.group(1) in FIELDS:                                         # '(gram.)' before the phrases: it says nothing about the word itself
        return gloss[:last.start()]
    return re.sub(r'; (\([^()]*\))$', r' \1', gloss)                              # and the last one to the sense before it
