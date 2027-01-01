"""Parse the DDSA DEDR pages (cached in ``dedr.pickle``) into ``dedr_new.csv``.

    uv run python parse.py               # full run; outputs are replaced atomically on success
    uv run python parse.py --entry 360   # parse the named entries only and print their rows
"""

import argparse
import sys
import tempfile
import pickle
import os
import urllib.request
import re
import json
import copy
import csv
from bs4 import BeautifulSoup
from collections import defaultdict
from enum import Enum
from tqdm import tqdm

from abbrevs import (
    abbrevs, dialects, replacements, fixes, entry_initial_glosses,
    shared_section_glosses, source_markup_repairs, latin_genera, repaired_page,
    website_number_corrections,
)
from cleanup import footer_note, is_footer_misparse
from parser_utils import (
    STEM_CLASS,
    cite_equivalents,
    clean_form_html,
    close_compact_run,
    close_spaced_length_marks,
    join_line_ends,
    continue_gloss,
    derived_form,
    detach_inline_latin_glosses,
    detach_leading_grammatical_note,
    detach_trailing_forward_grammatical_note,
    cut_comments,
    expand_initials,
    grammatical_tag,
    grammatical_tags,
    group_derived_forms,
    is_prose_misparse,
    leaves_bracket_open,
    names_next_word,
    marker_only_tags,
    mark_plain_language_labels,
    mark_unbolded_compact_forms,
    mark_unbolded_gender_forms,
    opens_word_remark,
    propagate_shared_glosses,
    rebalance_brackets,
    repair_botanical_markup,
    resolve_idem,
    split_alternatives,
    split_word_remark,
    split_forms,
    split_label_runs,
    split_source_labels,
    source_label,
    split_language_spans,
    split_tagged_forms,
    strip_grammatical_markers,
    take_doubt,
    take_word_remarks,
    trim,
)
from remarks import LOCAL, OLD_NUMBERS, resolve_equivalents, split_remarks

TOTAL_PAGES = 514
APPENDIX = 509
ERR = False

_cli = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_cli.add_argument("--entry", nargs="+", metavar="NUMBER", help="parse only these DEDR entry numbers (appendix: a123) and print their rows as CSV")
ARGS = _cli.parse_args()
ONLY = set(ARGS.entry or [])

# useful regexes
l = '(' + "|".join(sorted([re.escape(x) for x in abbrevs], key=lambda x: -len(x))) + r')'
langs_regex = re.compile(r'(' + l + r')(\.|$)')
l += r'\.?'
regex = re.compile(r'(<i>|<b>|^)*' + l + r'(([^\(\)\[\]]*?(\[.*?\]|\(.*?\)))*?[^\(\)\[\]]*?)(?=((<i>|<b>)*' + l + r'|DED|DEN|</div>|$))')
lemmata = re.compile(r'(<b>|^)(.*?)(</b>|$)(.*?)((?=<b>)|$)')
formatter = re.compile(r'<.*?>')
# "(b) Ta.", "(<i>b</i>) <b><i>Ta.": a further part of the article, but not "cf. 372(a) Ta. ār"
subsection = re.compile(
    r'(?<!\d)(?<!\d<[bi]>)(?<!\d<[bi]><[bi]>)(?:<[bi]>)*'
    r'\((?:<[bi]>)*[a-e](?:</[bi]>)*\)(?:\s|</?[bi]>)*(?=' + l + r')'
)
comma_split = re.compile(r',(?![^\(]*?\))')
dialects = {(source_label(label), lang): value for (label, lang), value in dialects.items()}
_LEXICAL_SLASH_SENTINEL = '\ue010'
ALSO = '\ue011'  # where a meaning mentions a second word
SHARED_REMARK = re.compile(r'\((?:also )?(?:obl|gen|acc|stem|incl)\b')  # said of every word before it


def split_entry_sections(value):
    """Split source-level slash notes while preserving slashes inside bold lexical forms."""
    pieces = []
    cursor = 0
    for match in re.finditer(r'(?:\s+|(?<=[.;:]))/\s*', value):
        pieces.append(value[cursor:match.start()])
        inside_bold = (
            value.rfind('<b>', 0, match.start())
            > value.rfind('</b>', 0, match.start())
        )
        following = BeautifulSoup(value[match.end():], 'html.parser').get_text(
            ' ', strip=True
        )
        comparison_cue = bool(re.match(
            r'(?:cf|perhaps|prob|poss|borrow|loan|influenc|relationship|areal)\b',
            following,
            re.IGNORECASE,
        ))
        source_separator = (
            not inside_bold
            and bool(following)
            and (not following[0].islower() or comparison_cue)
        )
        pieces.append(
            ' / ' if source_separator
            else match.group().replace('/', _LEXICAL_SLASH_SENTINEL)
        )
        cursor = match.end()
    pieces.append(value[cursor:])
    protected = ''.join(pieces)
    return [
        part.replace(_LEXICAL_SLASH_SENTINEL, '/')
        for part in re.split(r'( / |(?=Cf\.))', protected)
    ]


def strip_embedded_cross_family_notes(value):
    """Remove balanced parenthetical/bracketed CDIAL notes but retain their HTML boundaries.

    Several DEDR comparisons occur inside the gloss of the final Dravidian form instead of in a
    slash section.  Leaving them there both truncates that gloss and can emit the cited IA lemma
    as another reflex.  The source wording is retained by cross_family.py.
    """
    opening = {'(': ')', '[': ']'}
    closing = {')': '(', ']': '['}
    stack = []
    ranges = []
    for index, character in enumerate(value):
        if character in opening:
            stack.append((character, index))
        elif character in closing:
            for stack_index in range(len(stack) - 1, -1, -1):
                if stack[stack_index][0] != closing[character]:
                    continue
                _, start = stack[stack_index]
                del stack[stack_index:]
                fragment = value[start:index + 1]
                if re.search(r'\bCDIAL\b', BeautifulSoup(fragment, 'html.parser').get_text(' '), re.I):
                    ranges.append((start, index + 1))
                break

    # Prefer the outer comparison group when nested parentheses occur inside the note.
    selected = []
    for start, end in sorted(ranges, key=lambda pair: (pair[0], -pair[1])):
        if selected and selected[-1][0] <= start and end <= selected[-1][1]:
            continue
        selected.append((start, end))
    for start, end in reversed(selected):
        # Preserve tags which opened or closed inside the note so the surrounding lexical HTML
        # remains balanced (DEDR 195 closes its headword's <b> inside the comparison bracket).
        tag_tokens = []
        open_tags = []
        for match in re.finditer(r'<(/?)\s*([A-Za-z0-9]+)[^>]*>', value[start:end]):
            token = [match.group(2).lower(), bool(match.group(1)), match.group(), True]
            tag_tokens.append(token)
            if not token[1]:
                open_tags.append(len(tag_tokens) - 1)
                continue
            paired = next(
                (position for position in reversed(open_tags)
                 if tag_tokens[position][0] == token[0]),
                None,
            )
            if paired is not None:
                tag_tokens[paired][3] = False
                token[3] = False
                open_tags.remove(paired)
        tags = ''.join(token[2] for token in tag_tokens if token[3])
        value = value[:start] + tags + value[end:]
    return value

def is_bold_or_italic(tag):
    return tag.name in ('b', 'i') and not (any([x.name in ('b', 'i') for x in tag.children]))

# response caching logic
soups = []
cached = False
if os.path.exists('dedr.pickle'):
    with open('dedr.pickle', 'rb') as fin:
        soups = pickle.load(fin)
    cached = True
print('Caching?', cached, file=sys.stderr)

# file (written to a sibling temp file and renamed on success; --entry prints instead)
if ONLY:
    fout = sys.stdout
else:
    _fd, _temporary = tempfile.mkstemp(prefix='dedr_new.csv.', dir='.')
    fout = os.fdopen(_fd, 'w')
writer = csv.writer(fout)
footer_notes = defaultdict(list)
if os.path.exists('footer_notes.csv'):
    with open('footer_notes.csv') as fin:
        for param, note_html in csv.reader(fin):
            note_soup = BeautifulSoup(note_html, 'html.parser')
            footer_notes[param].extend(str(note_soup.body or note_soup).removeprefix('<body>').removesuffix('</body>').split('<br>'))

count = 1

ref_ct = defaultdict(int)
# every hand repair must still match its entry's text; a stale one is an error, not a no-op
unused_repairs = {
    (number, old)
    for number, pairs in source_markup_repairs.items()
    if not ONLY or number in ONLY
    for old, _ in pairs
}

# go through each entire digitised page
for page in tqdm(range(1, TOTAL_PAGES + 1), disable=bool(ONLY)):
    if ERR: print(page)

    # a single-entry run only touches the pages that carry that entry
    if ONLY and cached and not any(
        re.search(r"<number>\s*" + re.escape(wanted.lstrip('a')) + r"\s*</number>", soups[page - 1])
        for wanted in ONLY if (page >= APPENDIX) == wanted.startswith('a')
    ) and not any(
        corrected_page == page and corrected in ONLY
        for (corrected_page, _), corrected in website_number_corrections.items()
    ):
        continue
    
    # get content
    link = "https://dsal.uchicago.edu/cgi-bin/app/burrow_query.py?page=" + str(page)
    resp = None
    if not cached: resp = urllib.request.urlopen(link)
    if ERR: print('fetched page')

    # html parse, split into entries
    soup = None
    if cached: soup = BeautifulSoup(soups[page - 1], 'html5lib')
    else:
        soup = BeautifulSoup(resp, 'html5lib').find(class_='hw_result')
        soups.append(str(soup))
    soup = repaired_page(page, str(soup)).split('<number>')
    if ERR: print('made soup')

    # for each entry on the page, parse
    for entry_index, entry in enumerate(soup):
        # prettify
        entry = entry.replace('\n', '')
        entry = BeautifulSoup('<number>' + entry, 'html.parser')

        # only if this is an actual entry
        if entry.find('number'):

            # store and get rid of number
            number: str = entry.find('number').text
            entry.find('number').decompose()
            typed_number = number
            number = website_number_corrections.get((page, number.strip()), number)
            if page >= APPENDIX:
                number = 'a' + number
            if ONLY and number.strip() not in ONLY:
                continue

            # Some page snapshots contain a short entry followed by a longer
            # continuation carrying the same number.  Parse only the final,
            # complete occurrence to avoid duplicate rows.
            later_numbers = [
                chunk.split('</number>', 1)[0].strip()
                for chunk in soup[entry_index + 1:]
                if '</number>' in chunk
            ]
            if typed_number in later_numbers:
                continue

            if ERR: print(entry)
            # Source-level slashes introduce comparison commentary; a slash inside a bold form is
            # a lexical alternative and must remain in the reflex parser.
            entry_str = split_entry_sections(cut_comments(str(entry)))
            for i in range(1, len(entry_str)):
                for f in sorted(fixes, key=lambda x: -len(x)):
                    # neither a label in italics nor that of a cross-reference: "or with 1831 Ta. kuḷaṟu",
                    # and no source or donor at the end of a bracket: "Kor. (O.)", "(&lt; Mar.)"
                    entry_str[i] = re.sub(
                        rf'(?<!<i>)(?<!\d )(?<!\d\) )(?<!cf\. ){re.escape(f)}(?!</i>|\))', f'<b><i>{f}</i></b>', entry_str[i]
                    )
            
            # antecedent for ``id.`` (idem), carried across sections
            last_gloss = entry_initial_glosses.get(str(number), '')
            entry_rows = []
            for section_num, section in enumerate(entry_str):
                # Numeric ``Cf.`` tails point to another DEDR entry; their
                # bold headword is not another reflex in the current entry.
                preceded_by_slash = (
                    section_num > 0 and entry_str[section_num - 1].strip() == '/'
                )
                # cross_family.py owns the comparison tail (including its wording and cited
                # forms). A later explicitly labelled DEDR subsection can follow that note in
                # the same HTML run, however; resume only at that subsection (e.g. d1110 (b)).
                if preceded_by_slash or re.match(r'\s*Cf\.', section):
                    next_subsection = subsection.search(section)
                    if not next_subsection:
                        continue
                    section = section[next_subsection.start():]
                section = strip_embedded_cross_family_notes(section)
                section = repair_botanical_markup(section, abbrevs, latin_genera)
                for old, new in source_markup_repairs.get(str(number), []):
                    if old in section:
                        section = section.replace(old, new)
                        unused_repairs.discard((str(number), old))
                section = split_source_labels(split_label_runs(close_spaced_length_marks(join_line_ends(section))))
                section = cite_equivalents(group_derived_forms(rebalance_brackets(section)))
                section = mark_plain_language_labels(section, abbrevs)
                entry = BeautifulSoup(section, 'html.parser')

                section_label, spans = split_language_spans(section, abbrevs)
                section_rows = []

                doubt_ahead = section_label.rstrip().endswith('?')
                for span in spans:
                    lang = abbrevs[span[0].strip('.')]
                    # "? <b><i>Tu.</i> moraṇi, morāni</b> id." doubts all words of the language
                    language_doubted = doubt_ahead
                    span[1], doubt_ahead = take_doubt(span[1])
                    # Indo-Aryan/Sanskrit forms in a DEDR comparison tail are evidence for an
                    # article-level cross-family claim, not Dravidian reflexes of this etymon.
                    # data/cross_family.py resolves their printed CDIAL IDs into the dedicated
                    # comparisons table and audits unresolved prose.
                    if lang == 'OIA':
                        continue
                    span[1] = mark_unbolded_gender_forms(span[1].strip())
                    span[1] = close_compact_run(mark_unbolded_compact_forms(span[1]))
                    span[1] = detach_inline_latin_glosses(span[1], abbrevs, latin_genera)

                    # get every forms + gloss pairing (delineated by bold tags)
                    rows = []
                    last_paren = False
                    space_before = False
                    word_remark = ''  # the open bracket about the last word, as printed so far
                    doubted = False  # a question mark stands before the next word
                    also_words = []
                    pending_tags = []
                    pending_form_tags = []
                    for y in lemmata.finditer(span[1]):
                        if ERR: print('    lemma', y)
                        printed = y.group(4).split('\t')[0]
                        gloss = y.group(4).strip(' ').split('\t')[0]
                        spaced, space_before = space_before, printed.endswith(' ')
                        names_next = y.end() < len(span[1]) and names_next_word(printed)
                        previous_doubt, doubted = doubted, False
                        before = word_remark or (rows[-1][3] if last_paren else '')
                        if not leaves_bracket_open(before + gloss):
                            gloss, doubted = take_doubt(gloss)

                        if word_remark:
                            word_remark = continue_gloss(
                                word_remark, spaced, y.group(2), printed.startswith(' '), gloss
                            )
                            if leaves_bracket_open(word_remark):
                                continue
                            rows[-1][16], gloss = split_word_remark(word_remark)
                            word_remark = ''
                            rows[-1][14] = " ".join(
                                dict.fromkeys(rows[-1][14].split() + grammatical_tags(gloss))
                            )
                            rows[-1][3] = strip_grammatical_markers(gloss)
                            last_paren = leaves_bracket_open(gloss)
                            continue

                        # "to scold; (also <b>par̤ivu</b>) blame" adds a word for the last sense
                        also = last_paren and re.search(r'\(also$', rows[-1][3])
                        if also and gloss.startswith(')') and re.search(r'\w', y.group(2)):
                            also_words.append(re.sub(r'\[([^\[\]]+)\]', r'(\1)', y.group(2).strip()))
                            rows[-1][3] = rows[-1][3][:also.start()] + ALSO + strip_grammatical_markers(gloss[1:])
                            rows[-1][14] = " ".join(dict.fromkeys(rows[-1][14].split() + grammatical_tags(gloss)))
                            last_paren = leaves_bracket_open(rows[-1][3])
                            continue

                        if last_paren:
                            lemma_tags = marker_only_tags(y.group(2))
                            extra_tags = list(dict.fromkeys(
                                lemma_tags + grammatical_tags(gloss, before=rows[-1][3])
                            ))
                            rows[-1][14] = " ".join(
                                dict.fromkeys(rows[-1][14].split() + extra_tags)
                            )
                            marker = '' if lemma_tags else y.group(2)
                            rows[-1][3] = continue_gloss(
                                rows[-1][3], spaced, marker, printed.startswith(' '),
                                strip_grammatical_markers(gloss, before=rows[-1][3]),
                            )
                            last_paren = leaves_bracket_open(rows[-1][3]) or names_next
                            continue

                        marker_tags = marker_only_tags(y.group(2))
                        if y.group(2) == 'Voc.' or marker_tags:
                            if rows:
                                rows[-1][14] = " ".join(
                                    dict.fromkeys(rows[-1][14].split() + marker_tags)
                                )
                            else:
                                pending_tags = list(dict.fromkeys(pending_tags + marker_tags))
                            marker = y.group(2) if not marker_tags else ''
                            if rows:
                                rows[-1][3] = continue_gloss(
                                    rows[-1][3], spaced, marker, printed.startswith(' '),
                                    strip_grammatical_markers(gloss),
                                )
                                last_paren = leaves_bracket_open(rows[-1][3]) or names_next
                            continue
                        
                        form_html = re.sub(r',\s*\d+\.$', '.', OLD_NUMBERS.sub('', y.group(2)).strip())
                        # "<b>ambï id.</b>": the meaning is in the run of the word
                        if inner := re.fullmatch(r'(.*\S)\s+((?:id|sp)\.)', form_html, re.DOTALL):
                            form_html, gloss = inner[1], f'{inner[2]} {gloss}'.strip()
                        # an empty run, or a word that the gloss cites: "a measure <b>(kwa·x)</b> of grain"
                        cited = re.fullmatch(r'(?:\((\S[^()]+)\))?', formatter.sub('', form_html))
                        if rows and cited and not STEM_CLASS.fullmatch(cited[1] or ''):
                            rows[-1][14] = " ".join(
                                dict.fromkeys(rows[-1][14].split() + grammatical_tags(gloss))
                            )
                            rows[-1][3] = continue_gloss(
                                rows[-1][3], spaced, y.group(2), printed.startswith(' '),
                                strip_grammatical_markers(gloss),
                            )
                            last_paren = leaves_bracket_open(rows[-1][3]) or names_next
                            doubted = doubted or previous_doubt and not cited[1]
                            continue
                        # "; <i>fem.</i> akattōḷ" shares the meaning of the word before it
                        derived = derived_form(form_html)
                        if derived:
                            form_html = derived[2]
                        # the last words of a language end in a full stop, as sentences do
                        words = derived or not rows or re.search(r';\s*(?:\([^()]*\)\s*)*$', rows[-1][3])
                        words = words or not formatter.sub('', rows[-1][2]).strip()  # "<i>Kor.</i> (T.) kibari."
                        prose = is_prose_misparse(form_html) and not (words and form_html.endswith('.'))
                        form_html = expand_initials(form_html, rows)
                        if not prose and form_html.endswith('.') and not form_html.endswith('..'):
                            form_html = form_html[:-1]
                        if vocabulary := re.search(r'\s*\((?:<i>)?Voc\.(?:</i>)?\s*\d+[^()]*\)', form_html):
                            form_html = form_html.replace(vocabulary[0], '')
                            gloss = f'{vocabulary[0].strip()} {gloss}'
                        previous_tags, form_html = detach_leading_grammatical_note(form_html)
                        if previous_tags and rows:
                            rows[-1][14] = " ".join(
                                dict.fromkeys(rows[-1][14].split() + previous_tags)
                            )
                        initial_form_tags = derived[1] if derived else pending_form_tags
                        pending_form_tags, gloss = detach_trailing_forward_grammatical_note(gloss)
                        if initial_form_tags and re.fullmatch(
                            r"[^\s<>]+\.", formatter.sub('', form_html).strip()
                        ):
                            form_html = form_html.rstrip().removesuffix('.')
                        # "piṛu (<i>pl.</i> <b>piṛka</b>) worm": the plural is a remark on the word
                        # and belongs neither to its meaning nor, as a tag, to the word itself.
                        if opens_word_remark(gloss):
                            word_remark, gloss = gloss, ''
                        tags = list(dict.fromkeys(pending_tags + grammatical_tags(gloss)))
                        if form_html.startswith('?'):
                            form_html = form_html[1:].lstrip()
                            previous_doubt = True
                        if previous_doubt or language_doubted:
                            tags.append('uncertain')
                        pending_tags = []
                        gloss = strip_grammatical_markers(gloss)
                        cleaned_form, gloss = clean_form_html(form_html, gloss)
                        if prose:
                            if rows:
                                rows[-1][3] += (' ' if rows[-1][3] else '') + cleaned_form
                            continue
                        row = [
                            lang, 'd' + str(number), cleaned_form, gloss, '', '', '', 'dedr',
                            f'{section_num}:{section_label}', '', '', '', '', '', ' '.join(tags),
                            split_tagged_forms(form_html, initial_form_tags),
                            '',  # a remark on the word that stands between it and its meaning
                            '',  # the remarks that follow its meaning
                            derived[:2] if derived and rows else None,  # "feminine" of the word before it
                            bool(re.fullmatch(r'\s*(?:\([^()]*\)\s*)?,\s*(?:\([^()]*\)\s*)*', printed)),  # a list goes on
                            None,  # tags of an origin that is told of the last word only
                        ]
                        # "<i>caus.</i> (S.) <b>tih-</b>, (Ph.) <b>tihtānā</b> to feed" labels both
                        if rows and rows[-1][18] and rows[-1][19] and not derived:
                            row[18] = rows[-1][18]
                            row[15] = [
                                (form, list(dict.fromkeys(row[18][1] + form_tags))) for form, form_tags in row[15]
                            ]

                        # extract parentheticals from previous row--they are sources or notes about this one
                        if rows:
                            if rows[-1][3].endswith(')'):
                                paren = rows[-1][3].rfind('(')
                                trailing = rows[-1][3][paren:]
                                trailing_tags = grammatical_tags(trailing)
                                if trailing_tags:
                                    rows[-1][14] = " ".join(
                                        dict.fromkeys(rows[-1][14].split() + trailing_tags)
                                    )
                                    rows[-1][3] = rows[-1][3][:paren].rstrip()
                                else:
                                    row[6] = trailing[1:-1]
                                    rows[-1][3] = rows[-1][3][:paren]
                        
                        # extract parentheticals from this row
                        if row[2].startswith('('):
                            paren = row[2].find(')')
                            row[6] += (' ' if row[6] else '') + row[2][:paren].strip(' ()')
                            row[2] = row[2][paren + 1:].strip()

                        note_tag = grammatical_tag(row[6])
                        if note_tag:
                            row[14] = " ".join(dict.fromkeys(filter(None, row[14].split() + [note_tag])))
                            row[6] = ""

                        rows.append(row)

                        if leaves_bracket_open(gloss) or names_next:
                            last_paren = True

                        if ERR: print('        done with forms')
                    
                    for row in rows[:]:
                        senses = row[3].split(ALSO)
                        row[3] = ''.join(senses)
                        for at in range(1, len(senses)):
                            form_html, after = also_words.pop(0), ''.join(senses[at:])
                            second = [*row]
                            second[2] = clean_form_html(form_html, '')[0]
                            second[3] = after if re.match(r'\s*\w', after) else trim(senses[at - 1]).split('; ')[-1]
                            second[14] = " ".join(tag for tag in row[14].split() if tag == 'uncertain')
                            second[15], second[16] = split_tagged_forms(form_html), ''
                            rows.insert(rows.index(row) + at, second)

                    # Source/dialect markers sometimes sit between a group of
                    # forms and their shared gloss.  Carry that gloss backwards
                    # over otherwise empty rows in the same language span.
                    for row in rows:
                        # "cuvar, cevar (coll.), civar wall": the words share the meaning that
                        # follows, and the bracket belongs to the word.
                        listed = re.fullmatch(r'(\((?!<i>Voc)[^()]*\))\s*,\s*', row[3])
                        if listed and row is not rows[-1] and not split_remarks(listed[1])[2]:
                            row[2], row[3] = f'{row[2]} {listed[1]}', ''
                            if row[15]:
                                form, form_tags = row[15][-1]
                                row[15][-1] = (f'{form} {listed[1]}', form_tags)
                        row[3] = re.sub(r'<([ib])>\s*</\1>', '', row[3])
                        row[3] = re.sub(r'\(\s*\)', '', row[3])
                        row[3] = trim(re.sub(r' {2,}', ' ', row[3])).lstrip(') ')
                        remark, row[3] = take_word_remarks(row[3])
                        row[16] = f'{row[16]} {remark}'.strip()
                        # "püs̱y, üly (< Badaga huli) id." is about the last word, "a, b id. (< Skt.)" about both
                        before = re.match(r'\((?:[^()]|\([^()]*\))*\)', row[3])
                        of_one = bool(before and split_remarks(before[0])[2])
                        row[3], remarks, origins, remark_tags = split_remarks(row[3])
                        row[17], row[9] = '; '.join(remarks), '; '.join(origins)
                        if of_one:
                            row[20] = [tag for tag in remark_tags if tag not in row[14].split()]
                        row[14] = " ".join(dict.fromkeys(row[14].split() + remark_tags))
                        # "(&lt; rāk-p-; rākt-) to rub", "(j = dz) id."
                        remark, row[3] = take_word_remarks(row[3], before_idem=True)
                        row[16] = f'{row[16]} {remark}'.strip()
                        # "<i>fem.</i> koṟavati, koṟaviti (commonly fortune-tellers)" has no meaning of its own
                        if row[18] and (use := re.fullmatch(r'\(([^()]*)\)', row[3])):
                            row[3], row[17] = '', '; '.join(filter(None, (use[1], row[17])))
                        if row[3] in ('etc', 'etc.'):  # "<i>caus.</i> nāṇcisu, etc.; nāñcike shame"
                            row[3] = ''
                        if re.fullmatch(r'before (?:consonants?|vowels?)', row[3]):
                            # "expr. remoteness [a before consonant, avv before vowel]"
                            row[16], row[3] = f'({row[3]})', 'id.'
                    for pos, row in enumerate(rows):
                        use = re.fullmatch(
                            r'(.*[,;] )?((?:only |as )?in(?: phrase| song[- ]units?)?)(:?)', row[3]
                        )
                        if use and (use[3] or not use[1]) and pos + 1 < len(rows):
                            # "pallī, in: eṛpā-pallī household", "ar half, in: ar sōla a measure"
                            whole = formatter.sub('', rows[pos + 1][2]).strip(' ,;')
                            sense = next((later[3] for later in rows[pos + 1:] if later[3]), '')
                            row[3] = f"{use[1] or ''}{use[2]} {whole}: {sense}"
                        # "before personal suffixes, e.g. muˀeṭ we three": the example is a word of its own
                        row[3] = re.sub(r',? (?:e\.g|i\.e)\.?$', '', row[3].rstrip(': '))
                    for pos, row in enumerate(rows):
                        last = pos  # of the words that a comma joins to a labelled one
                        while rows[last][19] and not rows[last][3] and last + 1 < len(rows) and rows[last + 1][18]:
                            last += 1
                        base = next((other for other in reversed(rows[:pos]) if not other[18]), None)
                        if row[18] and base and not rows[last][3]:
                            base_word = re.sub(r'\s*\([^()]*\)', '', formatter.sub('', base[2]))
                            base_word = re.split(r'[,;/]', base_word.strip(' ,;/'))[0].strip()
                            row[3], row[9] = base[3], row[9] or base[9]
                            row[17] = '; '.join(filter(None, (f'{row[18][0]} of {base_word}', row[17])))
                            shared = [tag for tag in base[14].split() if tag in ('loanword', 'uncertain')]
                            row[14] = " ".join(dict.fromkeys(row[14].split() + shared))
                        if not row[3]:
                            for later in rows[pos + 1:]:
                                if later[3]:
                                    row[3] = later[3]
                                    row[17] = row[17] or later[17]
                                    if later[20] is not None:
                                        break
                                    row[9] = row[9] or later[9]
                                    shared = [tag for tag in later[14].split() if tag in ('loanword', 'uncertain')]
                                    row[14] = " ".join(dict.fromkeys(row[14].split() + shared))
                                    break

                    for pos, row in enumerate(rows):
                        # "ali- (aliv-, aliñj-) to dissolve; (alip-, alic-) id. (tr.)": the same
                        # base with the stems of another class
                        if pos and not row[2] and STEM_CLASS.fullmatch(row[6]):
                            row[2] = f"{rows[pos - 1][2].split(' (')[0]} ({row[6]})"
                            row[6] = ""

                        forms = row[15] or [(form, []) for form in split_forms(row[2])]
                        for replacement in replacements:
                            row[6] = row[6].replace(replacement, replacements[replacement])

                        # refs and dialects: "(Oll. S.)" gives the word to Ollari and to Salur
                        attested = defaultdict(list)
                        for ref in row[6].split():
                            ref = ref.strip(' ,;')
                            if known := dialects.get((source_label(ref), row[0])):
                                attested[known[1] or row[0]].append(known[0])
                            else:
                                ref_ct[(ref, row[0])] += 1

                        # add forms for each dialect
                        for dial, dial_refs in (attested or {row[0]: []}).items():
                            for place, (form, form_tags) in enumerate(forms, 1):
                                new_row = row[::]
                                new_row[0] = dial
                                new_row[7] = ';'.join(dict.fromkeys(filter(None, [row[7], *dial_refs])))
                                if row[20] is not None and place < len(forms):
                                    new_row[9] = ''
                                    new_row[14] = " ".join(tag for tag in row[14].split() if tag not in row[20])
                                new_row[14] = " ".join(
                                    dict.fromkeys(new_row[14].split() + form_tags)
                                )

                                if ERR: print('        form', form)
                                raw_form = form.strip()
                                if is_prose_misparse(re.sub(r'\.\.+$', '', raw_form)):  # not "cũĩ..."
                                    continue
                                form = formatter.sub('', form).strip()
                                if doubt := re.match(r'(?:\?|\(\?\))\s*(?=\S)', form):
                                    form = form[doubt.end():]
                                    new_row[14] = " ".join(dict.fromkeys([*new_row[14].split(), 'uncertain']))

                                # extract parentheticals from this row
                                if form.startswith('('):
                                    paren = form.find(')')
                                    new_row[6] += (' ' if new_row[6] else '') + form[:paren].strip(' ()')
                                    form = form[paren + 1:].strip()

                                # handle parse fails for Turner cognates
                                if lang == 'OIA' and (form == '' or 'no.' in form):
                                    continue

                                # Repair a common source typo where the closing
                                # parenthesis falls just outside the bold lemma.
                                if form.count('(') == form.count(')') + 1 and new_row[3].startswith(')'):
                                    form += ')'
                                    new_row[3] = new_row[3][1:].lstrip()

                                # "avaḷ, avar, atu (before consonant)" is about the last word, but
                                # "ēn, ēneŋ (acc.-dat. niŋgeŋ, gen. nī)" gives the cases of both
                                remark = formatter.sub('', row[16])
                                if place < len(forms) and not (
                                    SHARED_REMARK.match(remark) and not any('/' in word for word, _ in forms)
                                ):
                                    remark = ''
                                new_row[6] = LOCAL.get(formatter.sub('', new_row[6]).strip(), new_row[6])
                                new_row[6] = '; '.join(filter(None, (new_row[6].strip(' ;'), remark, row[17])))
                                new_row[6] = re.sub(r'</?(?:super|xref="[a-z]+")>', '', new_row[6])  # "S.3"

                                for altform in split_alternatives(form):
                                    new_row[2] = altform.strip(" ;.,/")
                                    if new_row[2] and not is_footer_misparse(new_row[2]):
                                        section_rows.append(new_row[:15])
                                    elif new_row[2]:
                                        note = footer_note(raw_form, new_row[3])
                                        param = 'd' + str(number)
                                        if note and note not in footer_notes[param]:
                                            footer_notes[param].append(note)
                                    count += 1

                shared_fallback = shared_section_glosses.get((str(number), section_num), '')
                output_rows = propagate_shared_glosses(section_rows, shared_fallback)
                last_gloss = resolve_idem(output_rows, last_gloss)
                entry_rows += output_rows

                if ERR: print('    done with spans')

            resolve_equivalents(entry_rows, abbrevs)
            writer.writerows(entry_rows)
    
    if ERR: print('deleting')
    if not cached: del resp
    if ERR: print('deleted')

# print top values in ref_ct
for key in sorted(ref_ct, key=lambda x: ref_ct[x], reverse=True)[:100]:
    print(key, ref_ct[key], file=sys.stderr)

if unused_repairs:
    if not ONLY:
        fout.close()
        os.remove(_temporary)
    sys.exit('source_markup_repairs that no longer match their entry: '
             + '; '.join(f'{number}: {old!r}' for number, old in sorted(unused_repairs)))

# close file
if ONLY:
    sys.exit(0)
fout.close()
os.replace(_temporary, 'dedr_new.csv')

with open('footer_notes.csv', 'w') as fout:
    writer = csv.writer(fout, lineterminator='\n')
    for param, notes in footer_notes.items():
        writer.writerow([param, f"<html><body>{'<br>'.join(notes)}</body></html>"])

if not cached:
    with open('dedr.pickle', 'wb') as fout:
        pickle.dump(soups, fout)
