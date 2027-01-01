import pybtex

from make_refs import SourceStyle


def formatted(kind, title, **fields):
    more = "".join(f", {field} = {{{text}}}" for field, text in fields.items())
    entry = f"@{kind}{{key, author = {{Grahame Bailey}}, year = {{1908}}, title = {{{title}}}{more}}}"
    return pybtex.PybtexEngine().format_from_string(entry, SourceStyle, output_backend="markdown")


def test_titles_keep_the_capitals_of_the_bibliography():
    title = "Linguistic Survey of India: Tamil Nadu"
    assert title in formatted("techreport", title, institution="Language Division")
    assert title in formatted("misc", title)
    assert title in formatted("article", title, journal="Indian Linguistics")
    assert f"*{title}*" in formatted("book", title, publisher="Oxford University Press")
