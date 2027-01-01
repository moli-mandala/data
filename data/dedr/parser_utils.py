import re


TAG = re.compile(r"<.*?>")

GRAMMATICAL_MARKERS = {
    "n": "noun",
    "v": "verb",
    "vb": "verb",
    "adj": "adj",
    "adv": "adv",
    "fem": "f",
    "masc": "m",
    "f": "f",
    "m": "m",
    "neut": "n",
    "hon": "honorific",
    "sg": "sg",
    "pl": "pl",
    "du": "du",
    "tr": "tr",
    "intr": "intr",
    "caus": "caus",
    "pass": "pass",
    "refl": "refl",
    "intens": "intensive",
    "obl": "obl",
    "nom": "nom",
    "acc": "acc",
    "dat": "dat",
    "gen": "gen",
    "loc": "loc",
    "abl": "abl",
    "instr": "instr",
    "inf": "inf",
    "impv": "impv",
    "pres": "pres",
    "fut": "fut",
    "pp": "pp",
}

ITALIC = re.compile(r"<i>(?P<content>.*?)</i>", re.DOTALL)


def _tag_text(value):
    return TAG.sub("", value).strip()


def _grammatical_marker(value):
    """Return a schema tag for one exact, lowercase grammatical abbreviation."""
    text = _tag_text(value).strip(" ()")
    if not text.endswith("."):
        return ""
    # Case matters: DEDR ``Tr.`` is a Gondi source/dialect, while ``tr.`` is
    # the transitivity label.
    return GRAMMATICAL_MARKERS.get(text[:-1], "")


def _grammatical_markers(value):
    text = _tag_text(value).strip(" ()")
    if text == "pl. action":
        return ["pl"]
    tags = []
    fields = re.findall(r"[a-z]+\.", text)
    if not fields:
        fields = re.split(r"\s*,\s*", text)
    for field in fields:
        tag = _grammatical_marker(field)
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def grammatical_tags(*html_values):
    """Extract ordered schema tags from explicitly italic grammatical labels."""
    tags = []
    for value in html_values:
        for match in ITALIC.finditer(value or ""):
            for tag in _grammatical_markers(match.group("content")):
                if tag not in tags:
                    tags.append(tag)
    return tags


def grammatical_tag(value):
    """Extract a tag from a marker-only bold lemma such as ``n.``."""
    return _grammatical_marker(value)


def marker_only_tags(value):
    """Return tags only when the entire value is grammatical-label markup."""
    text = _tag_text(value).strip(" ()")
    if text == "pl. action":
        return ["pl"]
    fields = re.findall(r"[a-z]+\.", text)
    remainder = re.sub(r"[a-z]+\.", "", text)
    if not fields or remainder.strip(" ,"):
        return []
    tags = []
    for field in fields:
        tag = _grammatical_marker(field)
        if not tag:
            return []
        if tag not in tags:
            tags.append(tag)
    return tags


def strip_grammatical_markers(value):
    """Lift italic grammatical labels out of display text after tagging them."""
    def replace(match):
        return "" if _grammatical_markers(match.group("content")) else match.group(0)

    value = ITALIC.sub(replace, value or "")
    value = re.sub(r"<i>\s*</i>", "", value)
    value = re.sub(r"\(\s*\)", "", value)
    value = re.sub(r"\s+([,;:.])", r"\1", value)
    return re.sub(r" {2,}", " ", value).strip()


def detach_leading_grammatical_note(form_html):
    """Detach ``(tr.);``-style labels that describe the preceding lemma."""
    pattern = re.compile(
        r"^\s*(?:\(\s*<i>(?P<label_out>.*?)</i>\s*\)|"
        r"<i>\s*\((?P<label_in>.*?)\)\s*</i>)\s*;\s*",
        re.DOTALL,
    )
    match = pattern.match(form_html)
    if not match:
        return [], form_html
    tags = _grammatical_markers(match.group("label_out") or match.group("label_in"))
    return (tags, form_html[match.end():]) if tags else ([], form_html)


def detach_trailing_forward_grammatical_note(gloss_html):
    """Detach a post-semicolon label that introduces the following lemma."""
    pattern = re.compile(
        r"^(?P<body>.*?;)\s*<i>(?P<label>.*?)</i>"
        r"(?P<source>\s*\([^)]*\))?\s*$",
        re.DOTALL,
    )
    match = pattern.match(gloss_html or "")
    if not match:
        return [], gloss_html
    tags = _grammatical_markers(match.group("label"))
    if not tags:
        return [], gloss_html
    return tags, (match.group("body") + (match.group("source") or "")).strip()


def split_tagged_forms(form_html, initial_tags=None):
    """Split a bold lemma run and associate local grammatical labels."""
    parts = re.split(r"([;,])(?![^()]*\))", form_html)
    active = list(initial_tags or [])
    trailing = re.search(r"<i>.*?</i>\s*$", form_html, re.DOTALL)
    if trailing:
        active = list(dict.fromkeys(active + grammatical_tags(trailing.group(0))))
    result = []
    sticky = {"noun", "verb", "adj", "adv"}
    delimiter = ""
    for part in parts:
        if part in {",", ";"}:
            delimiter = part
            if part == ";":
                active = [tag for tag in active if tag in sticky]
            continue
        if not part.strip():
            continue
        markers = grammatical_tags(part)
        prefix = re.match(r"^\s*(?:\(\s*)?<i>.*?</i>(?:\s*\))?\s*", part, re.DOTALL)
        if prefix and markers:
            active = markers[:]
        tags = list(dict.fromkeys(active + markers))
        form, _ = clean_form_html(part, "")
        form = re.sub(r"^\([^)]*\)\s*", "", form).strip()
        if form:
            result.append((form, tags))
        delimiter = ""
    return result


_SENTENCE_ABBREVIATION = re.compile(r"(?:^|[\s(])(?:[Cc]f|esp|e\.g|i\.e|viz|lit|[A-Z])\.$")


def _starts_language_run(before, abbreviations):
    """True when tag-stripped section text ``before`` ends where a new language may begin.

    That is the section start or a sentence-final period at parenthesis depth 0, not the
    period of ``Cf.``/``esp.``/``e.g.``, of an initial (the authority ``R. Br.``) or of another
    label (the cross-reference chain ``Cf. 776 Ka. Te. eggu``).
    """
    if before.count("(") > before.count(")"):
        return False
    stripped = before.rstrip()
    if not stripped:
        return True
    if not stripped.endswith(".") or _SENTENCE_ABBREVIATION.search(stripped):
        return False
    previous = re.search(r"(\S+)\.$", stripped)
    if previous and previous.group(1) in abbreviations:
        # ``Br.`` of the botanical authority ``R. Br.`` still ends the gloss
        return bool(re.search(r"(?:^|\s)[A-Z]\.\s*\S+\.$", stripped))
    return True


def mark_plain_language_labels(section, abbreviations):
    """Italicise language labels that the source left in plain or bold type.

    ``split_language_spans`` relies on italics, but DSAL sometimes sets a label inside the
    lemma's bold run (``<b>Ka. aḍalu</b>``, ``<b>Kuwi</b> (F.)``) or as plain text before it
    (``fear. Te. <b>aḍalu</b>``, ``only. Kuwi (Isr.) <b>apka</b>``), filing those forms under
    the previous language. Only a label that opens a sentence counts: cross-references
    (``Or with 1221 <b>Ta. kappu</b>``) and comparison prose keep their markup.
    """
    labels = sorted((label for label in abbreviations if len(label) > 1), key=len, reverse=True)
    label_pattern = "|".join(re.escape(label) for label in labels)
    in_bold = re.compile(rf"<b>\s*(?P<label>(?:{label_pattern})\.?)(?=\s|</b>)")
    before_bold = re.compile(
        rf"(?<![\w>/=-])(?P<label>(?:{label_pattern})\.?)"
        rf"\s*(?:\([^()<>]*\)\s*)?(?=<b>(?!\s*<i>))"
    )

    def outside(position, opening, closing):
        return section.rfind(opening, 0, position) <= section.rfind(closing, 0, position)

    edits = []
    for match in in_bold.finditer(section):
        if not outside(match.start(), "<i>", "</i>"):
            continue
        if _starts_language_run(_tag_text(section[:match.start()]), abbreviations):
            edits.append((match.start("label"), match.end("label")))
    for match in before_bold.finditer(section):
        if not outside(match.start(), "<i>", "</i>") or not outside(match.start(), "<b>", "</b>"):
            continue
        if _starts_language_run(_tag_text(section[:match.start()]), abbreviations):
            edits.append((match.start("label"), match.end("label")))
    for start, end in sorted(edits, reverse=True):
        section = f"{section[:start]}<i>{section[start:end]}</i>{section[end:]}"
    return section


def split_language_spans(section, abbreviations):
    """Split one entry section at language labels, including malformed HTML.

    The DEDR source frequently leaves a surrounding ``<b>`` open across a
    language boundary.  BeautifulSoup then nests the following language in the
    preceding lemma, so DOM ancestry/source positions are not reliable.  The
    language labels themselves are consistently italicised; scanning their raw
    markup preserves the intended boundary.
    """
    labels = sorted(abbreviations, key=len, reverse=True)
    label_pattern = "|".join(re.escape(label) for label in labels)
    # A label may carry a source (``Ma. (DCV)``) and follow a Latin name that closes the
    # previous gloss (``Tetrameles nudiflora. Ma. (DCV)``); the source's parenthesis may
    # close only after the italics (``<i>Bel. (LSB</i> 2.2)``). Punctuation slips (``Ko..``,
    # ``Malt;``, ``Koḍ:``) still end a label.
    label_at_end = re.compile(
        rf"(?P<prefix>.*?)(?P<label>{label_pattern})(?:\.\.?|[;:])?"
        rf"(?:\s*(?P<suffix>\([^()]*\)?))?"
    )
    coordinated = re.compile(rf"(?:(?:{label_pattern})\.?\s*,\s*)+(?:{label_pattern})\.?")
    markers = []

    for match in re.finditer(r"<i>(?P<content>.*?)</i>", section, re.DOTALL):
        text = _tag_text(match.group("content"))
        end = match.end()
        if coordinated.fullmatch(text):
            # ``PālKu., ĀlKu.`` gives one form list for both lects
            names = [name.strip().rstrip(".") for name in text.split(",")]
            markers.append((match.start(), end, names[-1], "", "", names[:-1]))
            continue
        found = label_at_end.fullmatch(text)
        if not found:
            continue
        prefix = found.group("prefix")
        label = found.group("label")
        source_suffix = found.group("suffix") or ""
        if source_suffix and not source_suffix.endswith(")"):
            closing = re.match(r"(?:</[bi]>|[^()<])*?\)", section[end:end + 100])
            if not closing:
                continue
            source_suffix += TAG.sub("", closing.group())
            end += closing.end()
        # A malformed bold run can put the preceding grammatical note in the
        # same italic element, e.g. ``<i>(tr.). Kui</i>``.  Do not interpret
        # ordinary italic prose ending in a short language-like token. A doubtful
        # comparison is marked ``? Koḍ.``.
        if prefix and (len(prefix) > 40 or not re.search(r"[.)?]\s*$", prefix)):
            continue
        markers.append((match.start(), end, label, prefix.strip(), source_suffix, []))

    # A few entries mark an uncertain language as plain text (``? Go. (Mu.)``)
    # rather than italics.  The parenthetical followed by a bold lemma makes
    # this narrow fallback distinguishable from cross-references such as
    # ``with 11 Ta. akar``.
    uncertain = re.compile(
        rf"\?\s*(?P<label>{label_pattern})\.?\s*(?=\([^)]*\)\s*<b>)"
    )
    for match in uncertain.finditer(section):
        if any(start <= match.start() < end for start, end, *_ in markers):
            continue
        markers.append((match.start(), match.end(), match.group("label"), "", "", []))

    markers.sort()
    spans = []
    section_label = section[: markers[0][0]] if markers else section
    for index, (start, end, label, _, source_suffix, co_labels) in enumerate(markers):
        next_start = markers[index + 1][0] if index + 1 < len(markers) else len(section)
        content = (source_suffix + ' ' if source_suffix else '') + section[end:next_start]
        if index + 1 < len(markers):
            next_prefix = markers[index + 1][3]
            if next_prefix:
                prefix = re.sub(r"[\s.?]+$", "", next_prefix)
                content += f"<i>{prefix}</i>"
        for co_label in co_labels:
            spans.append([co_label, content])
        spans.append([label, content])
    return _tag_text(section_label), spans


def split_forms(value):
    """Split a bold lemma run without splitting punctuation in parentheses."""
    pieces = re.split(r"[;,](?![^()]*\))", value)
    return [piece.strip() for piece in pieces if piece.strip()]


def split_alternatives(value):
    """Split slash alternatives, but preserve slashes inside parentheses."""
    return [piece.strip() for piece in re.split(r"/(?![^()]*\))", value)]


def propagate_shared_glosses(rows, fallback=""):
    """Fill definitionless forms from the nearest defined form in a section.

    Compact DEDR entries frequently state a meaning once and then give bare
    equivalents for several further languages.  Ties prefer the preceding
    definition, matching the dictionary's normal forward-sharing convention.
    """
    # Parenthetical material in the gloss position is commonly an inflection
    # or source displaced by malformed markup, not a definition.
    for row in rows:
        detail = _tag_text(row[3]).strip()
        if re.fullmatch(r"\([^)]*\)", detail) or (fallback and detail.startswith("(")):
            row[2] = f"{row[2]} {row[3]}".strip()
            row[3] = ""

    defined = [
        index for index, row in enumerate(rows)
        if row[3].strip() and not _tag_text(row[3]).lstrip().startswith("(")
    ]
    if not defined:
        if fallback:
            for row in rows:
                if not row[3].strip():
                    row[3] = fallback
        return rows
    for index, row in enumerate(rows):
        if not row[3].strip():
            nearest = min(defined, key=lambda pos: (abs(pos - index), pos > index))
            row[3] = rows[nearest][3]
    return rows


_BOLD_ITALIC_HEAD = re.compile(r"<b><i>([^<]+)</i>")
_ITALIC_WITH_BOLD = re.compile(r"<i>((?:(?!</i>).)*<b>(?:(?!</i>).)*)</i>", re.DOTALL)
_TAGS = re.compile(r"<[^>]+>")


def _is_latin_name_run(text, abbrevs, genera=()):
    """True for a scientific name (with synonyms/authority), false for a language label.

    ``genera`` lists the genus names shorter than eight letters that the source sets alone
    (``Cassia``, ``Cuon``); longer single words are accepted without a list.
    """
    text = text.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z .,()&;/=\[\]-]*", text):
        return False
    tokens = [token.strip("().,;[]") for token in text.split()]
    for index, token in enumerate(tokens):
        if token in abbrevs or token.rstrip(".") in abbrevs:
            # an abbreviated genus before its epithet (``O. punctatus``) is not Oriya ``O.``
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            if not (len(token) == 1 and following[:1].islower()):
                return False
    return len(tokens) >= 2 or len(tokens[0]) >= 8 or tokens[0] in genera


def _is_citation_xref(html, abbrevs):
    """A bold ``<xref>`` naming a work (``IIJ``, ``LSI``), never a lemma; ``CDIAL`` is a label."""
    found = re.fullmatch(r"\s*<b>\s*<xref=\"[^\"]*\">([^<]+)</xref=\"[^\"]*\">\s*</b>\s*", html)
    return bool(found and re.fullmatch(r"[A-Z][A-Za-z]*", found.group(1))
                and found.group(1) not in abbrevs)


def repair_botanical_markup(section, abbrevs, genera=()):
    """Unbold italic species names so they stay inside the gloss instead of becoming forms.

    The source sets Latin names as ``<i><b>Linum usitatissimum</b></i>`` (or folds them into
    the next language's bold run, ``<b><i>Bombax malabaricum. Ma.</i> ilavam</b>``), the same
    bold the parser relies on to find lemmata; language labels use the same nesting
    (``<i><b>Go.</b></i>``), so the decision is made on the text. Citations of works are set
    the same way (``<i><b><xref="iij">IIJ</xref="iij"></b></i>``) and are unbolded too.
    """
    labels = "|".join(sorted(map(re.escape, abbrevs), key=len, reverse=True))
    # ``Barbus. Ma.``, ``C. fistula. ? Koḍ.`` (a doubtful comparison), ``A. Farnesiana. Te. (VPK)``
    head_and_label = re.compile(
        rf"(?P<head>.+?)\.\s+(?P<doubt>\?\s*)?(?P<label>(?:{labels})\.?(?:\s*\([^()]*\))?)"
    )

    def bold_head(match):
        inner = match.group(1)
        found = head_and_label.fullmatch(inner)
        if found and _is_latin_name_run(found.group("head"), abbrevs, genera):
            doubt = "? " if found.group("doubt") else ""
            return f"<i>{found.group('head')}</i>. {doubt}<b><i>{found.group('label')}</i>"
        if _is_latin_name_run(inner, abbrevs, genera):
            return f"<i>{inner}</i><b>"
        return match.group(0)

    def unbold(match):
        inner = match.group(1)
        body, _, tail = inner.partition("(Voc.")
        if _is_latin_name_run(_TAGS.sub("", body), abbrevs, genera):
            body = body.replace("<b>", "").replace("</b>", "")
            if tail:
                # <i><b>B. malabaricum (Voc.</b></i> 3126) -> name, then the citation marker
                return f"<i>{body.strip()}</i> (<i>Voc.</i>{tail.replace('</b>', '')}"
            return f"<i>{body}</i>"
        if _is_citation_xref(inner, abbrevs):
            return f"<i>{inner.replace('<b>', '').replace('</b>', '').strip()}</i>"
        return match.group(0)

    section = _BOLD_ITALIC_HEAD.sub(bold_head, section)
    section = _ITALIC_WITH_BOLD.sub(unbold, section)
    return re.sub(r"<b>\s*</b>", "", section)


# parse.py's lemma scan: a bold run (or the span start) up to ``</b>``, then its gloss
_LEMMA = re.compile(r"(<b>|^)(.*?)(</b>|$)(.*?)((?=<b>)|$)")
_ITALIC_RUN = re.compile(r"<i>(?P<text>(?:(?!</?i>).)*?)</i>", re.DOTALL)


def _is_latin_gloss(text, abbrevs, genera=()):
    """An italic scientific name glossing forms (``(D. speciosa), Careya arborea``), not a
    work cited in a source note (``Papers relating to the Aboriginal Tribes …``)."""
    core = text.strip().lstrip("([").strip()
    tokens = core.split()
    if not tokens or not re.fullmatch(r"[A-Z][a-z]*\.?", tokens[0].rstrip(",;)")):
        return False
    if len(tokens) > 1 and not re.match(r"[a-z(]", tokens[1]):
        return False
    if re.search(r"\b(?:of|the|to|and|in|on|for|by|with|from)\b", core):
        return False
    return _is_latin_name_run(core, abbrevs, genera)


def detach_inline_latin_glosses(span, abbrevs, genera=()):
    """End a lemma's bold run at the italic scientific name that glosses it.

    The source can set a gloss inside the bold form run:
    ``<b>araḷi, alari <i>Nerium odorum; Plumeria acuminata</i></b>`` or
    ``<b>uka-maram <i>(D. speciosa), Careya arborea</i>; malay-uka <i>Aleurites moluccana</i></b>``.
    Left there, the name's ``;`` and ``,`` (or the next form after it) make it part of the form
    list. A name that follows form text and is followed by ``;``/``,`` and another form, or ends
    the run while containing ``;``/``,`` itself, is moved out of the bold.
    """
    def lemma(match):
        opening, body, closing, rest = match.group(1), match.group(2), match.group(3), match.group(4)
        out, cursor = [], 0
        for italic in _ITALIC_RUN.finditer(body):
            if italic.start() < cursor:
                continue
            text = _tag_text(italic.group("text"))
            after = body[italic.end():]
            delimiter = re.match(r"\s*[;,]\s*(?=\S)", after)
            trailing = not _tag_text(after).strip()
            before = _tag_text(body[:italic.start()])
            if not (
                re.search(r"[^\W\d_]", _tag_text(body[cursor:italic.start()]))
                and before.count("(") <= before.count(")")
                and _is_latin_gloss(text, abbrevs, genera)
                and (delimiter or (trailing and re.search(r"[;,]", text)))
            ):
                continue
            out.append(body[cursor:italic.start()].rstrip() + "</b> " + italic.group(0))
            if delimiter:
                out.append(delimiter.group(0).rstrip() + " <b>")
                cursor = italic.end() + delimiter.end()
            else:
                out.append(after)
                cursor = len(body)
        if not out:
            return match.group(0)
        if cursor < len(body):
            out.append(body[cursor:])
        else:
            closing = ""  # the run was closed before its trailing name
        return opening + "".join(out) + closing + rest

    return re.sub(r"<b>\s*</b>", "", _LEMMA.sub(lemma, span))


IDEM = re.compile(r"^\]?\s*id\.?(?=$|[\s,;(])")
_TRAILING_CITATION = re.compile(
    r"(?:\s*\(<i>Voc\.</i>[^)]*\)|[.;]?\s*DED[SN(), ]*\d+(?:\s*,\s*\d+)*)\s*$"
)


def antecedent_gloss(gloss):
    """The meaning an ``id.`` refers back to: the previous gloss minus its source citations."""
    previous = None
    while previous != gloss:
        previous, gloss = gloss, _TRAILING_CITATION.sub("", gloss).rstrip(" ;,.")
    return gloss


DITTO = re.compile(r"\bdo\.(?!\w)")
_SIZE = r"(?:very )?(?:small(?:er)?|larger?|big(?:ger)?|little|tiny|great(?:er)?|long(?:er)?|short(?:er)?)\s+"


def write_out_idem(gloss, last, ditto_base):
    """Write out ``id.`` or ``do.`` in one gloss.

    ``last`` is the gloss before it and ``ditto_base`` the last one that had no ``do.``.
    Returns the gloss and these two for the next one.
    """
    match = IDEM.match(gloss)
    if match:
        if last:
            rest = gloss[match.end():]
            if rest and not rest[0] in ",;. ":
                rest = " " + rest
            antecedent = antecedent_gloss(last)
            # ``id., X`` following ``id., X`` repeats the same addition; do not stack it
            if rest.strip(" ,;.") and antecedent.endswith(rest.strip(" ,;.")):
                rest = ""
            gloss = last = (antecedent + rest).strip()
        return gloss, last, ditto_base
    if DITTO.search(gloss):
        if ditto_base:
            # ``small do.`` = "small <preceding noun>"; substitute the antecedent's head
            # sense. Consecutive ``small do.`` rows all refer to the same base.
            head_sense = re.split(r"[;,]", antecedent_gloss(ditto_base), maxsplit=1)[0].strip()
            # ``'large cowry', 'small do.'`` is a small cowry
            if re.search(_SIZE + r"do\.", gloss):
                head_sense = re.sub(r"^(?:an? |the )?" + _SIZE, "", head_sense)
            gloss = DITTO.sub(head_sense, gloss)
    elif gloss.strip():
        ditto_base = gloss
    return gloss, gloss if gloss.strip() else last, ditto_base


def resolve_idem(rows, previous=""):
    """Expand DEDR's ``id.`` (idem) to the gloss of the preceding form.

    The dictionary writes ``id.`` for "same meaning as the form before", across
    language boundaries and often followed by a source citation (``id. (Voc. 46)``,
    ``id. DED 4``) or an addition (``id., afterwards``).  ``previous`` carries the last
    gloss of the preceding section so an ``id.`` opening a section still resolves.
    Returns the last resolved gloss for the caller to carry forward.
    """
    last = ditto_base = previous
    for row in rows:
        row[3], last, ditto_base = write_out_idem(row[3], last, ditto_base)
    return last


def mark_unbolded_compact_forms(span):
    """Mark a bare comma-list of forms in compact cross-language entries."""
    if '<b>' in span or '</b>' in span:
        return span
    match = re.fullmatch(r"\s*(?P<body>.+?)\.\s*", span, re.DOTALL)
    if not match:
        return span
    parts = [part.strip() for part in re.split(r",(?![^()]*\))", match.group('body'))]
    if not parts or any(not part for part in parts):
        return span
    # Bare compact forms contain no prose-like multiword segment.  Spaces used
    # around a middle dot and inside a parenthetical variant are harmless.
    for part in parts:
        plain = re.sub(r"\([^)]*\)", "", _tag_text(part))
        plain = re.sub(r"\s*[··]\s*", "·", plain).strip()
        if re.search(r"\s", plain):
            return span
    return f"<b>{match.group('body')}</b>."


def clean_form_html(form_html, gloss):
    """Return cleaned lemma markup and gloss, repairing common source markup."""
    # Botanical names are occasionally italicised *inside* the bold lemma,
    # with no separately marked gloss (``virigi <i>Cordia sebestena</i>``).
    italic_suffix = re.fullmatch(r"(.*?)\s*<i>([^<]+)</i>\s*", form_html, re.DOTALL)
    if italic_suffix and len(italic_suffix.group(2).split()) >= 2:
        form_html = italic_suffix.group(1)
        gloss = " ".join(filter(None, (italic_suffix.group(2).strip(), gloss)))

    form = _tag_text(strip_grammatical_markers(form_html))
    marker_names = "|".join(sorted(map(re.escape, GRAMMATICAL_MARKERS), key=len, reverse=True))
    form = re.sub(rf"^(?:{marker_names})\.\s*", "", form)
    # A language boundary can cut an unclosed bold run immediately after its
    # sentence punctuation: ``<b><i>fem.</i> polati. <i>Tu.</i>``.
    if grammatical_tags(form_html) and re.fullmatch(r"[^\s.]+\.", form):
        form = form[:-1]
    return form.strip(), gloss


def mark_unbolded_gender_forms(span):
    """Bold forms that follow an italic ``fem.``/``masc.`` source label."""
    pattern = re.compile(
        r"<i>(?P<label>fem|masc)\.</i>\s*(?P<form>[^<.;]+)(?P<end>[.;])"
    )

    def replace(match):
        before = span[:match.start()]
        # A language span can start inside a bold element and therefore have
        # unbalanced tag counts.  The nearest boundary remains reliable.
        if before.rfind('<b>') > before.rfind('</b>'):
            return match.group(0)
        form = match.group('form').strip()
        if not form or form.startswith(')'):
            return match.group(0)
        return f"<b><i>{match.group('label')}.</i> {form}</b>{match.group('end')}"

    return pattern.sub(replace, span)


def is_prose_misparse(raw_form):
    """Recognise prose made bold only because the source HTML is malformed."""
    raw_form = raw_form.strip()
    if re.match(r"^\s*<i>.*?</i>", raw_form, re.DOTALL) and grammatical_tags(raw_form):
        marked_forms = split_tagged_forms(raw_form)
        if marked_forms and all(re.fullmatch(r"\S+", form) for form, _ in marked_forms):
            return False
    if raw_form.endswith("."):
        return True
    text = _tag_text(raw_form)
    if re.fullmatch(r"[A-Z]\.\s+[a-z][a-z-]+", text):
        return True
    return text.lower() in {"kill", "proof", "split (tr.)"}
