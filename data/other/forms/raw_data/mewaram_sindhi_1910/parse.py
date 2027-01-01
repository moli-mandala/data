"""Cut Mewaram's articles, as DSAL keyed them, into words, forms, meanings, phrases and references.

    parse(*article(text)) -> [Item, ...]

The first Item is the headword.  Every other Item is a Sindhi word or phrase that the article goes on to explain.
An Item is a dict: forms (alternates in printed order), labels (printed word classes), text (the meaning, with other
Sindhi strings kept in place as ⟦label:form|form⟧), subs (p. p., dim., fem. ... forms), refs ("See X [under Y]"),
idem (the meaning is that of the item before), spelling (a fuller spelling in brackets), beside (a word in brackets
that goes with the form, as the object of a verb) and typed (the string as DSAL has it).
"""
import difflib
import re
from functools import cache

MARKS = '\u064b-\u0652\u0654\u0670'
COMMAS = '،٬٫‚,'


@cache
def bare(text):
    return re.sub('[%s\u200d]' % MARKS, '', text)


def similar(a, b):
    a, b = bare(a).replace(' ', ''), bare(b).replace(' ', '')
    return difflib.SequenceMatcher(None, a, b).ratio() >= .5


# ---------------------------------------------------------------- one-line notation -> tokens
def tokens_of(text):
    """[(kind, text)]: S a Sindhi string, I italic type, T plain type"""
    out, at = [], 0
    for m in re.finditer(r'‹([^›]*)›|_([^_]*)_', text):
        if text[at:m.start()].strip():
            out.append(('T', text[at:m.start()]))
        out.append(('S', m.group(1).strip()) if m.group(1) is not None else ('I', m.group(2).strip()))
        at = m.end()
    if text[at:].strip():
        out.append(('T', text[at:]))
    return out


CLASS = r'(n|a|adv|v\. ?t|v\. ?i|u|inter|prep|conj|pron|pro|pl)'


def italics(text):
    """Italic type that runs on past a label or a bracket: '_n. (naut_.)' -> '_n_. (_naut_.)'"""
    text = re.sub(r'_%s\. ?\(([^_()]*)(\.?\)|)_' % CLASS, lambda m: f'_{m.group(1)}_. (_{m.group(2)}_{m.group(3)}', text)
    text = re.sub(r'_\(([^_()]*)(?:\)_|_\))', r'(_\1_)', text)
    text = re.sub(r'_%s\. ([^_]*?),? See_' % CLASS, r'_\1_. _\2_. _See_', text)
    text = re.sub(r'_%s\. (lit)_\.' % CLASS, r'_\1_. _\2_.', text)
    text = re.sub(r'_(?!(?:abs|comp|prep|pron|inter|past|pres|cor|fem|dim|caus|poss|obl|nom)\.)([^_]*[a-z]{2})\. (n|a|adv|v\. ?[ti])_\.', r'_\1_. _\2_.', text)
    text = re.sub(r'_abs_\. _n_', '_abs. n_', text)
    text = re.sub(r'\((_[a-z]+_\.) (?:or|&) _[a-z]+_\. (?=‹)', r'(\1 ', text)               # '(a. or adv. X)'
    text = re.sub(r'_See_ ?\. ?under\b', '_See_ under', text)
    text = re.sub(r'_past_\.? & _p\. ?p_', '_p. p_', text)
    text = re.sub(r'_v\. ?([ti])_\.? ?(?:&|or|and) _([ti])_?\.', r'_v. \1_. & _v. \2_.', text)
    text = re.sub(r'_(v\. t)\. (p\. p)_\. (‹[^›]*›)', r'_\1_. (_\2_. \3)', text)
    return re.sub(r'_([a-z. ]+) of_', r'_\1_ of ', text)


def article(text):
    """(headword tokens, body tokens)"""
    head, _, rest = italics(text).partition(' ¦ ')
    return tokens_of(head), tokens_of(rest)


# ---------------------------------------------------------------- labels
POS = {
    'n': 'noun', 'a': 'adj', 'adj': 'adj', 'adv': 'adv', 'v. t': 'verb tr', 'v.t': 'verb tr', 'v. i': 'verb intr', 'v.i': 'verb intr',
    'v. a': 'verb tr', 'v.a': 'verb tr', 'v. n': 'verb intr', 'v': 'verb', 'prep': 'prep', 'conj': 'conj', 'con': 'conj', 'inter': 'interj',
    'interj': 'interj', 'pro': 'pron', 'pron': 'pron', 'p. p': 'pp', 'p.p': 'pp', 'u': 'noun', 'abs. n': 'noun', 'abs n': 'noun',
    'n. pl': 'noun pl', 'pl': 'pl', 'fem': 'f', 'dim': 'diminutive', 'n. dim': 'noun diminutive', 'n. fem': 'noun f',
    'caus': 'verb caus', 'v. t. caus': 'verb tr caus', 'past part': 'pp', 'pres. p': 'participle', 'present part': 'participle',
    'imper': 'impv', 'Imper': 'impv', 'imp': 'impv', 'imp.': 'impv', 'n. a': 'noun adj', 'n. n': 'noun', 'r. t': 'verb tr',
    'a. t': 'verb tr', 'a. l': 'verb intr', 'n. & a': 'noun adj', 'a. & prep': 'adj prep', 'a. & adv': 'adj adv', 'a. & n': 'adj noun',
    'n. or a': 'noun adj', 'passive': 'verb pass', 'comp. n': 'noun', 'a. n': 'adj noun', 'prep. fem': 'prep f', 'n. inter': 'interj',
    'pron. a': 'pron adj', 'a. pl': 'adj pl', 'c. n': 'noun', 'prs': 'pron', 'v i': 'verb intr',
}
# labels that introduce a form of the word before them
FORM = {
    'p. p': 'pp', 'p.p': 'pp', 'past part': 'pp', 'past': 'past', 'Past': 'past', 'p. t': 'past', 'past.t': 'past', 'past tense': 'past',
    'pres. p': 'presp', 'present part': 'presp', 'dim': 'dim', 'n. dim': 'dim', 'fem': 'fem', 'n. fem': 'fem', 'female': 'fem',
    'pl': 'pl', 'plu': 'pl', 'plural': 'pl', 'n. pl': 'pl', 'nom. pl': 'pl', 'imper': 'imper', 'Imper': 'imper', 'imp': 'imper',
    'abs. n': 'n', 'abs n': 'n', 'abs': 'n', 'n': 'n', 'comp. n': 'n', 'a': 'a', 'adj': 'a', 'v': 'v', 'v. t': 'vt', 'v.t': 'vt',
    'v. i': 'vi', 'v.i': 'vi', 'adv': 'adv', 'caus': 'caus', 'Caus': 'caus', 'sing': 'sg', 'male': 'male', 'mas': 'male', 'masc': 'male',
    'obl': 'obl', 'obl. pl': 'obl', 'oblique': 'obl', 'emph': 'emph', 'Emph': 'emph', 'passive': 'passive', 'indic': 'indic',
    'inter': 'interj', 'prep': 'prep', 'conj': 'conj', 'pron': 'pron', 'pro': 'pron', 'fruit': 'fruit', 'root': 'root', 'fibre': 'fibre',
    'abs.n': 'n', 'pass': 'passive', 'inf': 'inf', 'pres. part': 'presp', 'future': 'future', 'imp. pl': 'imper',
}
ENGLISH = set('Gummy Ligulate Phlomis-like Myrobalan In Nolens Semen Coitus Pudendum Membrum Deo Same China Gum'.split())  # italic, but no plant names
SEE_LABEL = re.compile(r'^(?:(.*?)[.,]?\s*)?\b([Ss]ee)\.?$')
# words after which a Sindhi string belongs to the English sentence
FUNCTION = re.compile(
    r"\b(of|as|from|with|the|a|an|by|in|to|like|and|or|called|under|see|than|for|on|thus|e\. ?g\.?|i\. ?e\.?|viz\.?|also|word|words|at|"
    r"is|are|was|but|into|between|term|terms|form|either|name|named|say|says|being|his|her|its|their|corruption|same|opp\.?|"
    r"contraction|perhaps|particle|before|after|not|only|a double|&|means|affixed|verb|vowel|without|lit\.?|cor\.?|corr\.?|against)"
    r"[\s,:(“\"'—-]*$", re.I)
REFERENCE = re.compile(r'\b(See\s*\.?(?: also)?(?: under)?|see(?: also)?(?: under)?|[Aa]lso see(?: under)?|Same as|same as|'
                       r'The same as|Vide|vide)\s*\.?\s*$')


def split_label(text):
    """an italic run -> (word-class label or None, does it end in 'See', the rest, which belongs to the meaning)"""
    text = text.strip().strip('.').strip()
    m = SEE_LABEL.match(text)
    if m:
        label = (m.group(1) or '').strip(' .')
        if not label:
            return None, True, ''
        if label in POS:
            return label, True, ''
    if text in POS:
        return text, False, ''
    m = re.match('^' + CLASS + r'\.\s*([A-Z].+)$', text)
    if m and m.group(1) in POS:
        return m.group(1), False, m.group(2)
    return None, False, text


# ---------------------------------------------------------------- the order of Sindhi strings
def alternates(text):
    """'A، B' was keyed from right to left while the line reads from left to right: B stands first in print"""
    return [x for x in reversed(re.split(r'\s*[%s]+\s*' % COMMAS, text)) if x.strip()]


def uncross(tokens, logical=()):
    """Undo the reversed order of strings that run across a full stop: keyed 'Y .X' is printed 'X. Y'."""
    out = []
    for kind, text in tokens:
        if kind != 'S':
            out.append((kind, text))
            continue
        text = text.strip()
        m = re.match(r'^(.*\S)\s*\.\s*(\S.*)$', text)
        if m and not re.match(r'^[).;\s]*$', m.group(2)) and not re.search(r'[A-Za-z]', text):
            first, second = m.groups()
            if text not in logical:
                first, second = second, first
            out += [('S', first.strip(' ' + COMMAS)), ('T', '. '), ('S', second.strip(' ' + COMMAS))]
            continue
        m = re.match(r'^(.*?)([.;)]+)$', text)
        if m and m.group(1).strip() and '(' not in text:
            out += [('S', m.group(1).strip()), ('T', m.group(2) + ' ')]
            continue
        out.append(('S', text))
    return out


def dashed(text):
    """'X A–B': the dash stands for the words that X A and X B share -> [X A, X B]"""
    parts = [x.strip() for x in re.split(r'\s*[-–—]\s*', text) if x.strip()]
    if len(parts) != 2 or '(' in text:
        return [text]
    first, second = parts
    if len(first.split()) == 1 and len(second.split()) > 1:                                      # A–B X: either word goes with X
        return [first + ' ' + ' '.join(second.split()[1:]), second]
    if len(first.split()) > 1:
        same = bare(second)[:2] == bare(first)[:2] and not similar(first.split()[-1], second)
        return [first, second if same else ' '.join(first.split()[:-1] + [second])]
    a, b = bare(first), bare(second)
    if len(b) >= .75 * len(a):
        return [first, second]
    at = a.rfind(b[0], 1)
    cut = at if at > 0 and abs(len(a) - at - len(b)) <= 2 else len(a) - len(b)
    letters = [m.start() for m in re.finditer('[^%s]' % MARKS, first)]
    return [first, first[:letters[cut]] + second]


def bracketed(text):
    return re.fullmatch(r'\([^()]*\)', text.strip())


def pairs(tokens):
    """Two Sindhi strings with nothing between them: one phrase set on two lines, or two separate strings."""
    out = []
    k = 0
    while k < len(tokens):
        if not (tokens[k][0] == 'S' and k + 1 < len(tokens) and tokens[k + 1][0] == 'S'):
            out.append(tokens[k])
            k += 1
            continue
        first, second = tokens[k][1], tokens[k + 1][1]
        ahead, behind = alternates(first) or [''], alternates(second) or ['']
        before = [x for x in out if not (x[0] == 'T' and x[1].strip(' .') == '')]
        last = before[-1] if before else ('', '')
        after = tokens[k + 2] if k + 2 < len(tokens) else ('', '')
        label = split_label(last[1])[0] if last[0] == 'I' else None
        said = last[1].rstrip() if last[0] == 'T' else ''
        closing = after[0] == 'T' and after[1].lstrip().startswith(')')
        listed = len(ahead) > 1 or len(behind) > 1                                               # commas inside the strings
        choice = after[0] == 'T' and re.match(r'\s*,?\s*or\b', after[1])
        start, end = bare(ahead[-1]).split(), bare(behind[0]).split()
        if bracketed(first) or bracketed(second):
            tokens = tokens[:k] + [('S', first + ' ' + second)] + tokens[k + 2:]                 # a phrase with a bracket
        elif listed or choice and len(start) > 1 and len(end) > 1 and start[0] == end[0]:
            out += [('S', first), ('T', ', ')]                                                   # a list, broken at the line end
            k += 1
        elif re.search(r'\bas$', said) and not after[0] == 'I' and not choice:
            tokens = tokens[:k] + [('S', first + ' ' + second)] + tokens[k + 2:]                 # "as X Y"
        elif len(start) == 1 and len(end) > 1 and start[0] == end[0]:
            tokens = tokens[:k] + tokens[k + 1:]                                                 # the catchword, then the whole
        elif label and not closing or last[0] == 'I' and SEE_LABEL.match(last[1].strip(' .')) or \
                (FUNCTION.search(said) and not re.search(r'\b(or|and|&)$', said)):
            out.append(('S', first))                                                             # the object of "n.", "See", "of"
            out.append(('T', '. '))
            k += 1
        elif bare(second).startswith(bare(first)) and ' ' not in first and len(end) == 1 and not label:
            tokens = tokens[:k] + tokens[k + 1:]
        elif choice and similar(ahead[-1], behind[0]) and len(start) == len(end) == 1:
            out += [('S', first), ('T', ', ')]                                                   # alternates
            k += 1
        else:
            tokens = tokens[:k] + [('S', first + ' ' + second)] + tokens[k + 2:]
    return out


PLAIN_FORM = re.compile(r'^(.*?)(\(?\s*)\b(p\. ?p|past part|dim|fem|pl|[Ii]mper|imp|abs\. ?n|caus|pres\. p|plu|plural)\.\s*$', re.S)
PLAIN_POS = re.compile(r'^(.*?[.;!?)(]\s*|\s*)\b(n|a|adv|v)\.\s*$', re.S)


def plain_labels(tokens):
    """labels that were keyed as plain type"""
    out = []
    for k, (kind, text) in enumerate(tokens):
        if kind == 'T' and k + 1 < len(tokens) and tokens[k + 1][0] == 'S':
            m = PLAIN_FORM.match(text)
            if m:
                if (m.group(1) + m.group(2)).strip():
                    out.append(('T', m.group(1) + m.group(2)))
                out += [('I', m.group(3)), ('T', '. ')]
                continue
            m = PLAIN_POS.match(text)
            if m:
                if m.group(1).strip():
                    out.append(('T', m.group(1)))
                out += [('I', m.group(2)), ('T', '. ')]
                continue
        out.append((kind, text))
    return out


def bracketed_labels(tokens):
    """'(fem.) X' and '(Fruit) X' are written like 'fem. X'"""
    out = []
    k = 0
    while k < len(tokens):
        if tokens[k][0] == 'T' and tokens[k][1].rstrip().endswith('(') and k + 3 < len(tokens) and tokens[k + 1][0] == 'I' \
                and tokens[k + 3][0] == 'S' and re.fullmatch(r'\s*\.?\s*\)\s*\.?\s*', tokens[k + 2][1]) \
                and tokens[k + 1][1].strip(' .').lower() in ('fem', 'dim', 'fruit', 'pl', 'plu', 'root', 'fibre'):
            if tokens[k][1].rstrip()[:-1].strip():
                out.append(('T', tokens[k][1].rstrip()[:-1]))
            out += [('I', tokens[k + 1][1].strip(' .').lower()), ('T', '. ')]
            k += 3
            continue
        m = re.match(r'^(.*)\((fem|dim|fruit|pl|plu|root|fibre)\.?\)\s*\.?\s*$', tokens[k][1], re.S | re.I) if tokens[k][0] == 'T' else None
        if m and k + 1 < len(tokens) and tokens[k + 1][0] == 'S':
            if m.group(1).strip():
                out.append(('T', m.group(1)))
            out += [('I', m.group(2).lower()), ('T', '. ')]
            k += 1
            continue
        out.append(tokens[k])
        k += 1
    return out


def strings(text):
    return [y for x in alternates(text) for y in dashed(x)]


def seams(text):
    """what stands before each of these strings but the first: a comma, or 'or' for the dash"""
    return [',' if k == 0 else 'or' for x in alternates(text) for k, _ in enumerate(dashed(x))][1:]


JOIN = re.compile(r'^\s*(?:,\s*)?(or|and|&|,|/|or,)\s*$')


def groups(tokens):
    """Gather Sindhi strings joined by 'or' into one ('G', [forms in printed order], [links], typed, [the link before each form but the first]) token."""
    out = []
    k = 0
    while k < len(tokens):
        if tokens[k][0] != 'S':
            out.append(tokens[k])
            k += 1
            continue
        forms, links, typed, j = strings(tokens[k][1]), [], [tokens[k][1]], k
        before = seams(tokens[k][1])
        while j + 2 < len(tokens) and tokens[j + 1][0] == 'T' and JOIN.match(tokens[j + 1][1]) and tokens[j + 2][0] == 'S':
            links.append(JOIN.match(tokens[j + 1][1]).group(1))
            j += 2
            more = strings(tokens[j][1])
            before += ([links[-1]] if forms else []) + seams(tokens[j][1]) if more else []
            forms += more
            typed += [links[-1], tokens[j][1]]
        if forms:
            out.append(('G', forms, links, ' '.join(typed), before))
        k = j + 1
    return out


def brackets(form):
    """'X (Y)' -> (X, fuller or other spelling Y, None) or (X, None, word Y that goes with X)"""
    m = re.fullmatch(r'\s*(.*?)\s*\(([^()]*)\)\s*(.*?)\s*', form)
    if not m:
        return re.sub('[()]', '', form).strip(), None, None
    main, inside = (m.group(1) + ' ' + m.group(3)).strip(), m.group(2).strip()
    if m.group(1) and m.group(3) or not main or not inside:                                     # a bracket inside a phrase
        return re.sub(r'\s+', ' ', re.sub('[()]', ' ', form)).strip(), None, None
    return (main, inside, None) if similar(main, inside) else (main, None, inside)


# ---------------------------------------------------------------- articles -> items
def new(kind, forms, typed=''):
    item = dict(kind=kind, forms=[], labels=[], text='', refs=[], subs=[], idem=False, spelling=[], beside=[], typed=typed)
    for form in forms:
        main, spelling, beside = brackets(form)
        if main:
            item['forms'].append(main)
        if spelling:
            item['spelling'].append(spelling)
        if beside:
            item['beside'].append(beside)
    return item


def open_brackets(gs):
    """Close or drop the brackets that the print opens but never closes: 'cool (as a day. X v. t. To settle'."""
    stack = []
    for k, g in enumerate(gs):
        if g[0] == 'T':
            for m in re.finditer('[()]', g[1]):
                if m.group(0) == '(':
                    stack.append((k, m.start()))
                elif stack:
                    stack.pop()
    out = list(gs)
    for k, at in reversed(stack):
        if any(g[0] == 'G' for g in out[k + 1:]):
            text = out[k][1]
            closed = re.fullmatch(r'(\([^()]*?)(\s*[.;]\s*)', text[at:])
            out[k] = ('T', text[:at] + (closed.group(1) + ')' + closed.group(2) if closed else text[at + 1:]))
    return [g for g in out if g[0] != 'T' or g[1].strip()]


def parse(head, rest, logical=()):
    head = groups(pairs(uncross(head, logical)))
    gs = open_brackets(groups(bracketed_labels(plain_labels(pairs(uncross(rest, logical))))))
    forms = [f for g in head if g[0] == 'G' for f in g[1]]
    cur = new('head', forms, ' '.join(g[3] if g[0] == 'G' else g[1].strip() for g in head))
    items = [cur]
    depth = 0                   # open brackets
    fresh = True                # no meaning yet, so a label is the word class
    context = ''                # the text since the last Sindhi string
    k = 0

    def add(text):
        nonlocal depth
        cur['text'] += text
        depth = max(0, depth + text.count('(') - text.count(')'))

    while k < len(gs):
        g = gs[k]
        after = gs[k + 1] if k + 1 < len(gs) else ('END', '')
        if g[0] == 'I':
            pos, see, remainder = split_label(g[1])
            label = g[1].strip().strip('.')
            if label not in FORM and label[:1].lower() + label[1:] in FORM:
                label = label[:1].lower() + label[1:]
            at = k + 1 if after[0] == 'G' else k + 2 if (after[0] == 'T' and re.fullmatch(r'\s*[.:,]*\s*', after[1])
                                                          and k + 2 < len(gs) and gs[k + 2][0] == 'G') else None
            if at and not see and label in FORM:
                own = fresh and depth == 0 and not cur['labels'] and label in POS and not context.strip(' .,(')
                if own and label in ('n', 'a', 'adv', 'v. t', 'v. i', 'v.t', 'v.i'):
                    cur['labels'].append(pos)
                    context = ''
                    k += 1
                    continue
                m = re.search(r'\s*\[([^\]]*)\]\s*\.?\s*(?:or|and|&)\s*$', cur['text'])                            # "a. or adv. X": X is both
                if m:
                    cur['text'] = cur['text'][:m.start()] + ' '
                cur['subs'].append(dict(label=label, rel=FORM[label], forms=[f for f in gs[at][1]], bracket=depth > 0))
                cur['text'] += f'⟦{label}:' + '|'.join(gs[at][1]) + '⟧'
                context = '§'
                k = at + 1
                fresh = False if depth == 0 else fresh
                continue
            if see:
                if pos and fresh:
                    cur['labels'].append(pos)
                elif pos:
                    cur['text'] += f' [{pos}] '
                add(' See ')
                context += ' See '
                k += 1
                continue
            if pos and depth == 0 and (fresh or re.search(r'(^|[.;!?)⟧&]|\bor|\band)\s*$', cur['text'])
                                       or after[0] == 'T' and re.match(r'\s*\.\s*[A-Z("]', after[1])):
                if fresh or re.fullmatch(r'\s*(or|&|and|,)?\s*', context) and cur['labels'] and not cur['text'].strip(' .or&and,'):
                    cur['labels'].append(pos)
                else:
                    cur['text'] += f' [{pos}] '
                if remainder:
                    context += ' ' + remainder
                    add(' _' + remainder + '_' if re.match(r'[A-Z][a-zæœ]+ [A-Za-zæœ]', remainder) and remainder.split()[0] not in ENGLISH else ' ' + remainder)
                    fresh = False
                k += 1
                continue
            add('_' + g[1] + '_')
            context += g[1]
            k += 1
            fresh = False if depth == 0 else fresh
            continue
        if g[0] == 'T':
            text = g[1]
            m = re.match(r'\s*\(\s*([1-9])\s*\)', text)
            if m and cur['refs'] and context == '§':                                             # "See X (2)": the second headword X
                cur['refs'][-1]['number'] = int(m.group(1))
                text = text[m.end():]
                if not text.strip():
                    k += 1
                    continue
            if fresh and re.fullmatch(r'\s*[.,]?\s*(or|&|and)?\s*' if depth == 0 else r'\s*[.,]?\s*', text):   # 'a. or adv.', '(mimosa natans or pudica)'
                context += text
                k += 1
                continue
            if fresh and not cur['text'].strip():
                text = re.sub(r'^\s*[.,;]\s*', '', text)
            if re.match(r'\s*(Idem|Do|do|idem)\b', text) and not cur['text'].strip(' .'):
                cur['idem'] = True
            add(text)
            context += text
            k += 1
            if text.strip(' .()') and depth == 0:
                fresh = False
            continue
        # Sindhi strings
        said = re.sub(r'\s+', ' ', context).rstrip()
        ref = REFERENCE.search(said)
        labelled = after[0] == 'I' and split_label(after[1])[:2] != (None, False)
        then = after[1] if after[0] == 'T' else ''
        main, spelling, beside = brackets(g[1][0]) if len(g[1]) == 1 else (g[1][0], None, None)
        if fresh and cur['labels'] and not cur['text'].strip(' .') and (
                bracketed(g[3]) or cur['kind'] == 'head' and not labelled and re.match(r'\s*[A-Z]', then)
                and len(cur['forms']) == 1 and similar(cur['forms'][0], g[1][0])):
            cur['spelling'] += [re.sub('[()]', '', f).strip() for f in g[1]]
            k += 1
            continue
        kind = 'inline'
        if not ref and re.fullmatch(r'\W*[Ff]or', said) and not re.sub(r'[Ff]or|\W', '', cur['text']) and not re.match(r'\s*\)', then):
            ref = re.search('[Ff]or', said)                                                      # "For X (which see)": a variant of X
            cur['text'] = ''
        if g[1] and fresh and cur['labels'] and re.fullmatch(r'\W*[Oo]r', said) and not labelled:
            cur['forms'] += g[1]
            context = ''
            k += 1
            continue
        if ref:
            kind = 'ref'
        elif cur['refs'] and re.search(r'\bunder\s*$', said):
            kind = 'under'
        elif depth > 0:
            kind = 'inline'
        elif re.search(r'\bopp\.$', said, re.I) or \
                re.search(r'\b(kinds[:;]|myrobalans:|fruit:)$', said) and not re.match(r'\s*[A-Z]', then):
            kind = 'inline'
        elif not said or said.endswith('§'):
            kind = 'new'
        elif labelled and re.search(r'\b(after|for|words,|of,|(?<!opp\. )(?<!opposed )to|without"?)$', said):    # "yearning after X v. i. To long for"
            kind = 'new'
        elif said.endswith(',') and len(g[1]) == 1 and re.match(r'\s*[A-Z]\w+' if ' ' in g[1][0] else r'\s*(To|A|An|The)\b', then) and not re.search(r'\b(as|with|of the),$', said):
            kind = 'new'
        elif re.search(r'[.;!?):—]["”’]?$', said):
            kind = 'new'
        elif labelled and not FUNCTION.search(said):
            kind = 'new'
        elif re.match(r'\s*[A-Z(]', then) and not FUNCTION.search(said) and not said.endswith(','):
            kind = 'new'
        elif said.endswith(',') and (labelled or re.match(r'\s*\.?\s*(Idem|Do)\b', then)):
            kind = 'new'
        if kind == 'ref':
            named, number = [], None
            for form in g[1]:                                                                    # "See X (1)", the number keyed inside the string
                m = re.fullmatch(r'(.*\S)\s*\(\s*([1-4١٢٣٤ا])\s*\)', form)
                named.append(m.group(1) if m else form)
                number = int(m.group(2).translate(str.maketrans('١٢٣٤ا', '12341'))) if m else number
            cur['refs'].append(dict(how=ref.group(0).strip(' .').lower(), to=named))
            if number:
                cur['refs'][-1]['number'] = number
            cur['text'] += '⟦ref:' + '|'.join(named) + '⟧'
            context = '§'
            fresh = False
        elif kind == 'under':
            cur['refs'][-1]['under'] = g[1]
            cur['text'] += '⟦under:' + '|'.join(g[1]) + '⟧'
            context = '§'
        elif kind == 'inline':
            named = [re.sub('[()]', '', f) if bracketed(f) else f for f in g[1]]
            listed = {',': '⟧, ⟦', 'and': '⟧ and ⟦', '&': '⟧ and ⟦'} if {'and', '&'} & set(g[4]) else {}         # "X, Y and Z"
            slot = '⟦' + named[0] + ''.join(listed.get(seam, '|') + f for seam, f in zip(g[4], named[1:])) + '⟧'
            cur['text'] += f'({slot})' if bracketed(g[3]) else slot
            context += 'w'
            fresh = False if depth == 0 else fresh
        else:
            cur = new('derived', g[1], g[3])
            items.append(cur)
            context = ''
            fresh = True
            depth = 0
        k += 1
    if not cur['labels'] and len(cur['subs']) == 1 and re.fullmatch(r'⟦[^⟦⟧]*⟧[\s.]*', cur['text']):  # "X p. p. Y": X is the p. p. of Y
        cur['labels'], cur['text'] = [cur['subs'][0]['label']], ' of ⟦' + '|'.join(cur['subs'][0]['forms']) + '⟧'
        cur['subs'] = []
    return items
