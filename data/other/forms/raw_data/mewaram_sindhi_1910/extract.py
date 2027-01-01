"""Read DSAL's saved pages of Mewaram's dictionary into one line per article.

    rows(pages)        pages.tar.xz, or a folder with NNNNN.html -> (page, number of the article on the page, text)

In the text ‹…› is Sindhi, _…_ italic type and ¦ the end of the headword.  Nothing is corrected here (see articles.py).
"""
import html
import re
import tarfile
from pathlib import Path

START, END = 'rounded shadow px-4 py-3', 'container mb-3 roboto_slab_regular'
# On these pages the text after an article's own <div>, and the text before the first headword of a page, belong to an article.
LOOSE = range(577, 594)


def pages(source):
    if Path(source).is_dir():
        for path in sorted(Path(source).glob('*.html')):
            yield int(path.stem), path.read_text(encoding='utf-8')
        return
    with tarfile.open(source) as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('.html')]
        for member in sorted(members, key=lambda m: m.name):
            yield int(Path(member.name).stem), archive.extractfile(member).read().decode('utf-8')


def plain(markup):
    return html.unescape(re.sub(r'<[^>]*>', '', markup))


def line(markup):
    """markup of (a part of) an article -> the one-line notation"""
    markup = markup.replace('<ڍٻيِ/si>', 'ڍٻيِ</si>')                          # one broken tag, page 260
    markup = re.sub(r"<div class='?\s*$", '', markup)                              # a tag cut in two before the next article
    markup = re.sub(r'</?div[^>]*>|</?span[^>]*>', ' ', markup)
    markup = re.sub(r'</?sup>', '', markup)
    out, at = '', 0
    for m in re.finditer(r'<(si|i)>(.*?)</\1>', markup, re.S):
        before = plain(markup[at:m.start()])
        out += (before if before.strip() else '')
        out += ('‹%s›' if m.group(1) == 'si' else '_%s_') % re.sub(r'\s+', ' ', plain(m.group(2))).strip()
        at = m.end()
    rest = plain(markup[at:])
    return re.sub(r'\s+', ' ', out + (rest if rest.strip() else '')).strip()


def articles(source):
    """[[page, number, markup]]"""
    out = []
    for page, text in pages(source):
        start = text.index(START) + len(START) + 2
        parts = re.split(r'(?=<hw>)', text[start:text.index(END, start)])
        if page in LOOSE and out and plain(parts[0]).strip():
            out[-1][2] = re.sub(r"<div class='?\s*$", '', out[-1][2]) + ' ' + parts[0].strip()
        for number, part in enumerate(parts[1:], 1):
            own, _, after = part.partition('</div>')
            out.append([page, number, own.strip() + (after.strip() if page in LOOSE else '')])
    return out


def rows(source):
    for page, number, markup in articles(source):
        m = re.match(r'\s*<hw>(.*?)</hw>(.*)$', re.sub(r'\s+', ' ', markup), re.S)
        yield page, number, line(m.group(1)) + ' ¦ ' + line(m.group(2))
