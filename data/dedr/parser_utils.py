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
    "nt": "n",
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
    "abl": "abl",
    "instr": "instr",
    "inf": "inf",
    "impv": "impv",
    "pres": "pres",
    "fut": "fut",
    "pp": "pp",
}

# Labels that name a form of the word or the case that it governs. "a·ḷm (<i>obl.</i> a·ḷt-)" and "to become
# known (<i>dat.</i>, to a person)" say nothing about the word as it is cited.
OTHER_FORMS = {"obl", "nom", "acc", "dat", "gen", "abl", "instr", "pres", "fut"}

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
    if re.match(r"(?!I )[A-Z]", text) or "aux." in text:  # "B. v." is short for Bauhinia vahlii
        return []
    tags = []
    fields = re.findall(r"[a-z]+\.", text)
    if not fields:
        fields = re.split(r"\s*,\s*", text)
    for field in fields:
        tag = _grammatical_marker(field)
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def _labels_the_word(value, match, before=""):
    """False for a label that is part of a remark: "(back-formation from <i>pl.</i>)".

    A bracket may hold a label of the word beside other things, as in "(<i>tr.</i>; <i>Voc.</i> 9)".
    ``before`` is the text that stands before ``value`` when the bracket opens there.
    """
    label_start, label_end = match.start() + len(before), match.end() + len(before)
    value = before + value
    if OTHER_FORMS.intersection(_grammatical_markers(match["content"])):
        rest = value[label_end:].lstrip()
        return value[:label_start].strip() in ("", "(") and not re.match(r"\w|<b>", rest)
    depth, start = 0, None
    for at, sign in enumerate(value[:label_start]):
        if sign in "([":
            depth += 1
            start = at if depth == 1 else start
        elif sign in ")]":
            depth = max(0, depth - 1)
    if not depth:
        return True
    end = len(value)
    for at in range(label_end, len(value)):
        depth += (value[at] in "([") - (value[at] in ")]")
        if not depth:
            end = at
            break
    around = re.split(r"[;,]", value[start + 1:label_start])[-1] + re.split(r"[;,]", value[label_end:end])[0]
    rest = ITALIC.sub(lambda other: "" if _grammatical_markers(other["content"]) else other[0], around)
    return not re.search(r"\w", re.sub(r"(?<!-)\b(?:and|or)\b", "", _tag_text(rest)))


def grammatical_tags(*html_values, before=""):
    """Extract ordered schema tags from explicitly italic grammatical labels."""
    tags = []
    for value in html_values:
        for match in ITALIC.finditer(value or ""):
            markers = _grammatical_markers(match.group("content"))
            if markers and _labels_the_word(value, match, before):
                tags += [tag for tag in markers if tag not in tags]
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


def strip_grammatical_markers(value, before=""):
    """Lift italic grammatical labels out of display text after tagging them."""
    value = value or ""

    def replace(match):
        label = _grammatical_markers(match.group("content")) and _labels_the_word(value, match, before)
        return "" if label else match.group(0)

    value = ITALIC.sub(replace, value)
    value = re.sub(r"<i>\s*</i>", "", value)
    value = re.sub(r"\(\s*(?:(?:and|or)\s*)?[;,]?\s*\)", "", value)
    value = re.sub(r"\(\s*[;,]\s*", "(", re.sub(r"\s*[;,]\s*\)", ")", value))
    value = re.sub(r"\s+([,;:.])", r"\1", value)
    return re.sub(r" {2,}", " ", value).strip()


# What the editors say about an entry after its last meaning: "For orli/urli, see 994."
_COMMENT = re.compile(
    r"(?:For|Or(?!\.)|Possibly|Probably|Perhaps|Initial|These|There has|Also cf\.|Cf(?!\.)|All the|The element|Some items|"
    r"Special development|Since all)\b"
)
# ... and in the middle of an entry
_INNER_COMMENT = re.compile(
    r"For forms with initial <b>h-</b>[^.]*MBE 1980b\.|\[[^\[\]]* is without etymology[^\[\]]*\]"
)
_COMMENT_END = re.compile(
    r"(?:\s+|(?<=[.;:]))/ |\s*(?:Cf\.|DED|DEN\b|<c>|<br|</?div|(?:<[bi]>)+\s*\([a-e]\)|$)"
)


def comments(entry):
    """Where the HTML of an entry holds a comment of the editors, as (start, end).

    Its cross-references look like words of the language before them ("For ilai/ila, see 497").
    """
    inner = [match.span() for match in _INNER_COMMENT.finditer(entry)]
    found, depth, runs, end = [], 0, 0, 0
    for token in re.finditer(r"<(/?)([bi])>|[()\[\]]|(?:(?<=[.\])>])|(?<=[.\])>] ))(?:\s*\?)?\s*(?=[A-Z])", entry):
        if token.start() < end:
            continue
        if token[2]:
            runs = max(0, runs + (-1 if token[1] else 1))
        elif token[0] in ("(", "["):
            depth += 1
        elif token[0] in (")", "]"):
            depth = max(0, depth - 1)
        elif not depth and not runs and _COMMENT.match(entry, token.end()):
            end = _COMMENT_END.search(entry, token.end()).start()
            found.append((token.start(), end))
    return sorted(found + [span for span in inner if not any(start < span[1] and span[0] < end for start, end in found)])


def cut_comments(entry):
    """The HTML of an entry without the comments of the editors, which entry_texts.py keeps."""
    entry = re.sub(r"<c>APPENDIX</c>.*", "", entry, flags=re.DOTALL)  # the heading after the last entry
    for start, end in reversed(comments(entry)):
        entry = entry[:start] + entry[end:]
    return entry


def trim(text):
    """Strip the punctuation around a meaning, but not the ends of "&lt;", "etc." and "interj."."""
    text = text.strip(";,./ ")
    text = re.sub(r"(?<=[a-z]{3})\.\s*</i>$", "</i>", text)  # "<i>Lactuca scariola.</i>"
    text = re.sub(r"(&(?:lt|gt|amp))$", r"\1;", text)
    return re.sub(r"(?:(?<=[\s(])etc|\binterj|\bVoc)$", r"\g<0>.", text)


def leaves_bracket_open(text):
    """Whether a bracket opened in ``text`` is not closed in it. Stray closing brackets do not count.

    A square bracket counts only with words after it: "[cf. 2814 Ta. <b>cēr</b>]" cites a word, but
    "[<b>pūti</b> ashes]" adds one.
    """
    depth = 0
    for bracket in re.findall(r"[()]", text):
        depth = depth + 1 if bracket == "(" else max(0, depth - 1)
    note = text.rfind("[")
    return depth > 0 or note > text.rfind("]") and bool(re.search(r"\w", _tag_text(text[note:])))


_LABEL = "|".join(sorted(map(re.escape, GRAMMATICAL_MARKERS), key=len, reverse=True))
_LABELS = rf"(?:{_LABEL})\.(?:(?:\s*,)?\s*(?:(?:and|or)\s+)?(?:{_LABEL})\.)*"


def flatten_runs(section):
    """Drop the bold of a grammatical label and of the name of a work, which are no words.

    "to card <i><b>(tr.);</b></i>", "(S. <i><b>Gramm.</b></i> 63)", "<i><b>(Voc.</b></i> 261".
    """
    section = re.sub(r"<i><b>(\(?)(Voc|Gramm|VPK)\.?</b></i>", r"\1<i>\2.</i>", section)
    # "to burn <i><b>(intr.)</b>; caus.</i> <b>nirustānā</b>": two labels in one run
    section = re.sub(rf"<i><b>(\(?(?:{_LABELS})\)?)</b>; ", r"<i>\1</i>; <i>", section)
    return re.sub(rf"<i><b>((?:{_LABEL})\.)</b></i>", r"<i>\1</i>", section)


def write_out_labels(section):
    """Write a label out where it is part of the meaning.

    "<b>nellūru <i>n. pr.</i></b> a town", "<b>pērkka <i>tr.</i></b> of <b>pēruka</b>",
    "<b>jōhō <i>interj.</i></b> terminating every song".
    """
    section = re.sub(r"\s*<i>(?:<b>)?\s*n\.\s?pr\.\s*(?:</b>)?</i>(</b>)?", r"\1 n. pr.", section)
    section = re.sub(r"\s*<i>n\.</i>(</b>)?(?= of\b)", r"\1 name", section)
    section = re.sub(r"\s*<i>(?:<b>)?interj\.(?:</b>)?</i>(</b>)?", r"\1 interj.", section)
    return re.sub(
        rf"\s*<i>({_DERIVED}|voc\.)</i>(</b>)?(?=\s+of <b>)",
        lambda label: f"{label[2] or ''} {DERIVED_FORMS.get(label[1], ('vocative',))[0]}", section,
    )


def _plain_voc(match):
    """"<i>Voc.</i>" for the number of the Gondi vocabulary, with the other runs left as they are."""
    opened, closed = re.findall(r"[bi]", match[1]), re.findall(r"[bi]", match[2])
    before = "".join(f"</{name}>" for name in closed if name not in opened)
    after = "".join(f"<{name}>" for name in opened if name not in closed)
    return f"{before}<i>Voc.</i>{after}"


def rebalance_brackets(section):
    """Take a bracket out of a bold or italic run that its other half does not belong to.

    DSAL's runs often end or begin a word too late: "(cf. 2553 Kol. <b>siḍ); atan</b> there" hides
    the word atan in the remark on the word before it, and "<i>(tr.) (Voc.</i> 1925)" loses the
    number. Stem classes such as "(<b>-pp-, -tt-)</b> to bind" are a lemma of their own.
    """
    section = write_out_labels(flatten_runs(section))
    section = re.sub(r"((?:<[bi]>){1,2})Voc\.((?:</[bi]>){1,2})(?=\s*\d)", _plain_voc, section)
    # "(<i>Gramm.; Voc.</i> kōssānā)": two labels in one run
    section = re.sub(r"<i>(\s*[A-Za-z]+\.);([^<]*)</i>", r"<i>\1</i>;<i>\2</i>", section)
    pieces = re.split(r"(<[^<>]*>|[()\[\]])", section)
    tags = []  # the runs that are open, as (name, number of the opening piece)
    brackets = []  # the brackets that are open, as (piece, runs)
    moved = {}
    for index, piece in enumerate(pieces):
        if name := re.fullmatch(r"<(/?)([bi])>", piece):
            if not name[1]:
                tags.append((name[2], index))
            elif tags and tags[-1][0] == name[2]:
                tags.pop()
        elif piece in ("(", "["):
            brackets.append((index, tuple(tags)))
        elif piece in (")", "]") and brackets and "([".index(pieces[brackets[-1][0]]) == ")]".index(piece):
            opening, runs = brackets.pop()
            here = tuple(tags)
            inner = "".join(pieces[here[len(runs)][1]:index]) if len(here) > len(runs) else ""
            content = "".join(pieces[opening + 1:index])
            if (
                piece == ")" and runs != here and [name for name, _ in runs] == ["b"] == [name for name, _ in here]
                and re.match(r"\s*(?:<i>[a-z.]+</i>\s*\S|\S+-|r,)", content) and len(content) < 250
                and not re.search(r"\.\s*(?:<[bi]>)*[A-Z]", content)
            ):
                # "<b>varu (vār-</b>, <i>imp.</i> <b>vā; vant-)</b>": one word and its stems
                for at in range(opening, index):
                    if pieces[at] in ("<b>", "</b>"):
                        pieces[at] = ""
                continue
            if here[: len(runs)] == runs and inner and not re.match(r"(?:<[bi]>)*\s*-", inner):
                moved[index] = here[len(runs):]
            elif runs[: len(here)] == here and len(runs) > len(here):
                run = runs[len(here):]
                end = next((at for at in range(opening, index) if pieces[at] == f"</{run[0][0]}>"), opening)
                words = re.sub(r"<[^<>]*>", "", "".join(pieces[end:index]))
                if re.match(r"(?:</?[bi]>)*Voc\.", content) or {name for name, _ in run} == {"b"} and re.search(r"\w", words):
                    moved[opening] = run
                elif [name for name, _ in run] == ["b"] and not words.strip():
                    # "<b>malōl (<i>pl.</i> malōhk</b>)": the bracket closes one tag too late
                    pieces[end], pieces[index] = f"{piece}</b>", ""
    out = []
    for index, piece in enumerate(pieces):
        if index not in moved:
            out.append(piece)
            continue
        names = [name for name, _ in moved[index]]
        close, reopen = "".join(f"</{name}>" for name in reversed(names)), "".join(f"<{name}>" for name in names)
        if piece in ("(", "["):
            out.append(f"{close}{piece}{reopen}")
        else:
            following = re.match(r"[.;,:]*\s*", pieces[index + 1])[0]
            pieces[index + 1] = pieces[index + 1][len(following):]
            out.append(f"{close}{piece}{following}{reopen}")
    section = re.sub(r"((?:<[bi]>){1,2})Voc\.((?:</[bi]>){1,2})(?=\s*\d)", _plain_voc, "".join(out))
    # "<b>? <i>Tu.</i> moraṇi</b>": the question mark is about the words and not one of them
    section = re.sub(r"((?:<[bi]>)+)\s*\?\s+(?=[<\w*(])", r"? \1", section)
    for _ in range(2):
        section = re.sub(r"<([bi])>(\s*)</\1>", r"\2", section)
    # "<i>Eudynamis honorata</i><b>; (kuyilv-, kuyiṉṟ-)</b> to call": the stop is not part of the word
    section = re.sub(r"<b>(\s*[;,]\s+)", r"\1<b>", section)
    # "<i>(gen.</i> <b>mā</b>)": the bracket holds more than the label
    section = re.sub(r"<i>\((?=[^()<>]*</i>)", "(<i>", flatten_runs(section))
    # "<b>hēru</b> <b>(<i>pl.</i> hērka)</b> pair": the bracket goes with the word before it
    return re.sub(r"</b>(\s*)<b>(?=\()", r"\1", section)


# Labels that make the next word a form of the one before it: "to dance; <i>pl. action</i> ētka"
DERIVED_FORMS = {
    "fem.": ("feminine", ["f"]), "fern.": ("feminine", ["f"]), "masc.": ("masculine", ["m"]),
    "hon.": ("honorific", ["honorific"]), "pl.": ("plural", ["pl"]), "epic. pl.": ("epicene plural", ["pl"]),
    "pl. action": ("plural action", []), "pl action": ("plural action", []),
    "caus.": ("causative", ["caus"]), "cs.": ("causative", ["caus"]), "tr.": ("transitive", ["tr"]),
    "intr.": ("intransitive", ["intr"]), "intens.": ("intensive", ["intensive"]),
    "intens. of caus.": ("intensive of the causative", ["caus", "intensive"]),
    "motion": ("motion form", []), "motion base": ("motion form", []), "pass.": ("passive", ["pass"]),
    "refl.": ("reflexive", ["refl"]), "refl.-pass.": ("reflexive and passive", ["refl", "pass"]),
    "refl. and pass.": ("reflexive and passive", ["refl", "pass"]),
    "refl. or pass.": ("reflexive or passive", ["refl", "pass"]), "neg.": ("negative", []),
    "vb.n.": ("verbal noun", ["noun"]), "vb. n.": ("verbal noun", ["noun"]),
    "vb. noun": ("verbal noun", ["noun"]), "verbal n.": ("verbal noun", ["noun"]),
    "adj.": ("adjective", ["adj"]),
}
_DERIVED = "|".join(sorted(map(re.escape, DERIVED_FORMS), key=len, reverse=True))


def group_derived_forms(section):
    """Give each word that is a form of the one before it a bold run of its own, label included.

    "<b>akattōn</b> servant; <b><i>fem.</i> akattōḷ; akaṅkai</b> palm of hand": the feminine shares
    the meaning before it and not the one behind the run.
    """
    # "; <i>caus.</i> (SR.) <b>X" and "; <i>pl. action</i><b> X": the label goes to its word
    section = re.sub(
        rf"(;\s*)<i>\s*({_DERIVED})\s*</i>\s*((?:\([^()]*\)\s*)?)<b>\s*(?=[^\s<])", r"\1\3<b><i>\2</i> ", section
    )
    pieces = re.split(rf"(<b>|</b>|;|[()\[\]]|<i>\s*(?:{_DERIVED})\s*</i>)", section)
    bold, depth, derived = False, 0, False
    out = []
    for at, piece in enumerate(pieces):
        if piece == "<b>":
            bold, derived = True, False
        elif piece == "</b>":
            bold = derived = False
        elif piece in ("(", "["):
            depth += 1
        elif piece in (")", "]"):
            depth = max(0, depth - 1)
        elif piece == ";" and bold and not depth:
            label_follows = not pieces[at + 1].strip() and re.match(r"<i>", pieces[at + 2]) if at + 2 < len(pieces) else False
            if (derived or label_follows) and re.search(r"\w", re.sub(r"<[^<>]*>", "", "".join(pieces[at + 1:at + 4]))):
                piece = "</b>;<b>"
                derived = False
        elif re.fullmatch(rf"<i>\s*(?:{_DERIVED})\s*</i>", piece) and bold and not depth:
            derived = not re.sub(r"<[^<>]*>|[\s;]", "", "".join(out).rsplit("<b>", 1)[-1])
        out.append(piece)
    return "".join(out)


# "\ue012Ta. māmaṉ\ue013 …": the word that a word is said to equal, marked for resolve_equivalents
EQUAL, END_EQUAL = "\ue012", "\ue013"
_EQUIVALENT = r"(?P<label>(?:[A-Z][\wāḍĀ]*\.?\s+)?)(?P<word>[^<>;.=()]*[^<>;.=()\s])\.?(?P<part>\s*<i>(?:n|vb|v|adj)\.</i>)?"


def _cite_in_run(match):
    """"<b>aḷuku = aluku <i>n.</i>; aḷukari</b>" to "<b>aḷuku</b> =aluku <i>n.</i>; <b>aḷukari</b>"."""
    groups, out = re.split(r";(?![^()]*\))", match["words"]), []
    for at, group in enumerate(groups):
        end = ";" if at < len(groups) - 1 else ""
        equal = re.fullmatch(rf"(?P<own>(?:<i>[^<>]*</i>|[^=<>])*[^=<>\s]) = {_EQUIVALENT}(?P<rest>.*)", group, re.DOTALL)
        if equal and not leaves_bracket_open(equal["own"]) and re.search(r"[^\W\d_]", equal["own"]):
            rest = f"<b>{equal['rest']}" if equal["rest"].strip() else ""
            out.append(
                f"<b>{equal['own']}</b> {EQUAL}{equal['label']}{equal['word']}{END_EQUAL}{equal['part'] or ''}"
                f"{end}{rest}{'</b>' if rest else ''}"
            )
        else:
            out.append(f"<b>{group}</b>{end}" if group.strip() else end)
    text = "".join(out)
    return text if EQUAL in text else match[0]


def cite_equivalents(section):
    """Keep the word behind an equals sign out of the word list, and mark it.

    "<b>adalu</b> = <b>adir <i>vb.</i>; adarisu</b> to make tremble" is no word adir that means 'to
    make tremble': adalu means the same as adir. Brackets, as in "garlic (= Ta. <b>veḷḷ-uḷḷi</b>)",
    are part of the meaning.
    """
    section = re.sub(r"<i>((?:n|vb)\.) ([A-Z]\S*\.)</i>", r"<i>\1</i> <i>\2</i>", section)
    section = re.sub(r"<b>(?P<words>(?:(?!</?b>).)*? = (?:(?!</?b>).)*)</b>", _cite_in_run, section)

    def cite(match):
        if leaves_bracket_open(re.split(r"[.;] (?=[A-Z]|$)", _tag_text(section[:match.start()]))[-1]):
            return match[0]
        return f"{EQUAL}{match['before'] or ''}{match['label']}{match['word']}{END_EQUAL}{match['part'] or ''}{match['stop']}<b>"

    section = re.sub(
        rf"=\s*(?P<before>[A-Z][\wḍ]*\.\s*)?<b>{_EQUIVALENT}(?P<stop>\s*;?)", cite, section
    )
    return re.sub(r"<b>\s*</b>", "", section)


_LABEL_RUN = re.compile(
    rf"(?P<open>(?:<[bi]>)+)(?P<text>\s*\(?\s*{_LABELS}(?:\s*[();,.]+\s*(?:{_LABELS})?)*)\s*(?P<close>(?:</[bi]>)+)"
)


def source_label(printed):
    """A dialect or source label without its type and full stop: "S.3" for "S.<super>3</super>"."""
    return TAG.sub("", printed).rstrip(".")


_SOURCE_LABEL = r"\((?:<i>)?(?:(?:[A-ZḌṬ][A-Za-z-]{0,5}|inscr|loc)\.?,?\s?(?:<super>\d</super>)?)+(?:</i>)?\)"


def split_source_labels(section):
    """End a run of bold words before a label: "<b>kassa, (Isr.) kasa</b>" has two sources."""
    runs = re.split(r"(</?b>)", section)
    depth = 0
    for at, run in enumerate(runs):
        if run in ("<b>", "</b>"):
            depth = max(0, depth + (1 if run == "<b>" else -1))
        elif depth and run.count("<i>") == run.count("</i>"):
            runs[at] = re.sub(rf"([,;])\s*({_SOURCE_LABEL})\s*(?=\w)", r"</b>\1 \2 <b>", run)
    return "".join(runs)


def split_label_runs(section):
    """Give each grammatical label its own italics.

    "to shake <i><b>(tr.); n.</b></i> a shake" is "to shake (<i>tr.</i>); <i>n.</i> a shake".
    """
    def separate(match):
        text = match["text"]
        if not re.search(r"[();]", text) or re.fullmatch(rf"\s*\(\s*{_LABELS}\s*\)\s*", text):
            return match[0]
        opened, closed = (re.findall(r"[bi]", match[part]) for part in ("open", "close"))
        still_open = "<b>" * max(0, opened.count("b") - closed.count("b"))
        italics = "<i>" * max(0, opened.count("i") - closed.count("i"))  # "<i><b>(tr.).</b> Go.</i>"
        closing = "</b>" * max(0, closed.count("b") - opened.count("b"))
        *before, last = re.split(rf"({_LABELS})", text)[:-1]
        end = re.split(rf"({_LABELS})", text)[-1]
        before = "".join(re.sub(rf"^{_LABELS}$", r"<i>\g<0></i>", piece) for piece in before)
        return f"{closing}{before}{still_open}<i>{last}</i>{end}{italics}"

    return _LABEL_RUN.sub(separate, section)


def join_line_ends(section):
    """Join what the digital text divides at the end of a printed line ("&lt;-&gt;")."""
    section = re.sub(r"(?<=[\d.])&lt;-&gt;\s*(?=\w)", "-", section)  # "12-14", "refl.-pass."
    section = re.sub(r"\s*&lt;-&gt;\s*(?=[^\W\d_]|\([^\W\d_]+\)[^\W\d_])", "", section)
    return re.sub(r"\s*&lt;-&gt;", "-", section)


def close_spaced_length_marks(section):
    """``ca · vrm`` is ``ca·vrm``: in some entries DSAL sets the length mark of Kota and Toda apart.

    It also puts a space after every glottal stop: ``riˀ -``, ``muˀ eṭ``.
    """
    section = re.sub(r"(?<=\w) ([·\u0387])(?: (?=\w)|(?=\s*<))", r"\1", section)
    return re.sub(r"(?<=\wˀ) (?=[\w\-\]])", "", section)


# A question mark that stands by itself after a word, with or without a source behind it:
# "to dig. ? <b><i>Kur.</i> arxnā</b> id.", "with that; ? (Ph.) <b>ānai</b> much".
_DOUBT = re.compile(r"(?<=[\s.;,:)>\]])\?(?P<after>(?:\s|<[^<>]*>|\([^()]*\))*)$")


def take_doubt(text):
    """Cut the question mark off that ends ``text``; it doubts the word that follows."""
    doubt = _DOUBT.search(text)
    return (text[:doubt.start()] + doubt["after"], True) if doubt else (text, False)


# "(-pp-, -tt-)" or "(alip-, alic-)": nothing but verb stems
STEM_CLASS = re.compile(r"\S+-(?:,? +\S+-)*")


# What a bracket after a word says when it is about that word and not part of the meaning
_WORD_REMARK = re.compile(
    r"(?:usually|only|also|often|always|irregular|old|complete|conjugated|written|spelled|variant|allomorph|"
    r"when numerated|before|in cpds|in some dialects|should be|for all persons)\b.*|"
    r"(?:[\w.-]+[ -])*(?:pl|sg|obl|stems?|past|pres|fut|dat|acc|gen|loc|imper|impv|imp|voc|neg|nom|ppl|gerunds?)\.?|"
    r"obl\. (?:and in cpds\.|personal|for both)|"
    r"\w, not", re.DOTALL
)


# "(Mu.)" or "(A. W. Mu. Ma.)" before a meaning
_SOURCE_LABELS = re.compile(r"(?:[A-ZḌṬ][A-Za-z-]{0,6}\.\d?,?\s*)+")


def split_word_remark(text):
    """The brackets with other forms of the word, and the meaning: "(incl.) (gen. mā) we"."""
    remark, rest = split_first_bracket(text)
    while re.match(rf"\s*\(<i>[^<>]*\b(?:{_LABEL})\.</i>", rest):
        more, rest = split_first_bracket(rest)
        remark += more
    return remark, rest


def split_first_bracket(text):
    """("(<i>pl.</i> piṛka)", " worm") of "(<i>pl.</i> piṛka) worm"."""
    depth = 0
    for at, sign in enumerate(text):
        depth += (sign == "(") - (sign == ")")
        if sign == ")" and depth <= 0:
            return text[:at + 1], text[at + 1:]
    return text, ""


def opens_word_remark(gloss):
    """True when ``gloss`` is an open bracket about the word before it.

    "piṛu (<i>pl.</i> <b>piṛka</b>) worm" and "a·g- (<b>a·y-/a·n-</b>; some forms from <b>a·-</b>)
    to become" give other forms of the word there, unlike "(&lt; <b>rāk-p-</b>)" or "(i.e. <b>…".
    """
    bracket = re.fullmatch(rf"\s*(?:\(<i>(?:incl|excl)\.</i>\)\s*)?\((?P<label>[^()]*)", gloss)
    if not bracket:
        return False
    label = _tag_text(bracket["label"]).strip()
    return not label or bool(_WORD_REMARK.fullmatch(label))


def take_word_remarks(gloss, before_idem=False):
    """("(before vowel)", "two") of "(before vowel) two", or a second stem: "(nūṟṟu-) 100".

    With ``before_idem`` any bracket before "id." but a source label is about the word:
    "(misprinted jagon) id."
    """
    remarks = []
    if correction := re.match(r"\s*\[(i\.e\. [^\[\]]+)\]\s*(?=\w)", gloss):  # "adka [i.e. <b>aṛka</b>] id."
        remarks.append(f"({correction[1]})")
        gloss = gloss[correction.end():]
    while gloss.lstrip().startswith("("):
        bracket, rest = split_first_bracket(gloss.lstrip())
        remark = _tag_text(bracket).strip("() ")
        if (
            not _WORD_REMARK.fullmatch(remark)
            and not re.fullmatch(r"(?:(?:i\.e|prob)\. (?:\S+ )?)?[^\s()]+-", remark)
            and (not before_idem or not IDEM.match(rest.lstrip()) or _SOURCE_LABELS.fullmatch(remark))
        ):
            break
        remarks.append(bracket)
        gloss = rest.lstrip(" ,;")
    return " ".join(remarks), gloss


def continue_gloss(gloss, space_before, word, space_after, text):
    """Add a word that a gloss cites in bold, and what follows it, with the printed spaces.

    "(for <b>twï·ṟ-</b>, see 3566)" reaches the parser as three pieces.
    """
    for piece, spaced in ((word, space_before), (text, space_after or not word and space_before)):
        if piece and spaced and gloss and not gloss.endswith((" ", "(")) and piece[0] not in ",;:.)":
            gloss += " "
        gloss += piece
    return gloss


# the end of a meaning that goes on with a bold word: "bamboo pot used at <b>ti·</b>-dairy"
_NAMES_NEXT = re.compile(
    r"\b(?:pair[- ]?word for|of|with|as|at|the|an?|than|opposed to|called(?: also)?|wom[ae]n's name|"
    r"man's name|expression|beyond|local Oriya)\s*$"
)


def names_next_word(text):
    """Whether a meaning breaks off, without punctuation, before a word of the language it mentions."""
    return bool(_NAMES_NEXT.search(_tag_text(text)))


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
    parts = re.split(r"([;,])(?![^()]*\))(?![^<>]*</i>)", form_html)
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
    if leaves_bracket_open(before):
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
        markers.append((match.start("label"), match.end(), match.group("label"), "", "", []))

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
                content += f"<i>{prefix}</i>" + (" ? " if next_prefix.endswith("?") else "")
        for co_label in co_labels:
            spans.append([co_label, content])
        spans.append([label, content])
    return _tag_text(section_label), spans


def split_forms(value):
    """Split a bold lemma run without splitting punctuation in parentheses."""
    pieces = re.split(r"[;,](?![^()]*\))", value)
    return [piece.strip() for piece in pieces if piece.strip()]


def split_alternatives(value):
    """Split slash alternatives, but preserve slashes inside parentheses.

    In a phrase the slash can stand for one word only: ``bala key/gey`` is *bala key* or *bala gey*,
    ``arm/aṛm nay`` *arm nay* or *aṛm nay*.
    """
    pieces = [piece.strip() for piece in re.split(r"/(?![^()]*\))", value)]
    if len({len(re.sub(r"\([^()]*\)", "", piece).split()) for piece in pieces if piece}) < 2:
        return pieces
    phrases = [""]
    for part in re.findall(r"(?:\([^()]*\)|[^\s()])+", re.sub(r"\s*/\s*(?![^()]*\))", "/", value)):
        words = re.split(r"/(?![^()]*\))", part)
        phrases = [f"{phrase} {word}".strip() for phrase in phrases for word in words]
    return phrases


def propagate_shared_glosses(rows, fallback=""):
    """Fill definitionless forms from the defined form before them in a section.

    Compact DEDR entries frequently state a meaning once and then give bare
    equivalents for several further languages, as if each had ``id.``: "Ta. kaṭalai
    Bengal gram. Ma. kaṭala. Ka. kaḍale, kaḍle". Only forms with nothing before them
    take the first definition that follows.
    """
    # Parenthetical material in the gloss position is commonly an inflection
    # or source displaced by malformed markup, not a definition.
    for row in rows:
        detail = _tag_text(row[3]).strip()
        if re.fullmatch(r"\([^)]*\)", detail) or (fallback and detail.startswith("(")):
            row[2] = f"{row[2]} {detail}".strip()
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
            row[3] = rows[max((pos for pos in defined if pos < index), default=defined[0])][3]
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
            # an abbreviated genus before its epithet (``O. punctatus``, ``H. Wightiana``) is not
            # Oriya ``O.`` or Hindi ``H.``
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            if not (len(token) == 1 and re.match(r"[a-z]|\w{4,}(?:ana|anum|anus)$", following)):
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
            trailing = not re.search(r"\w", _tag_text(after))
            before = _tag_text(body[:italic.start()])
            if not (
                re.search(r"[^\W\d_]", _tag_text(body[cursor:italic.start()]))
                and before.count("(") + before.count("[") <= before.count(")") + before.count("]")
                and _is_latin_gloss(text, abbrevs, genera)
                and (delimiter or trailing)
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


# "id.", also after a source, "(Mu.) id., spill", and in a phrase, "in kuta ve'uri: id."
IDEM = re.compile(
    r"^(?P<label>\((?:[A-ZḌṬ][A-Za-z-]{0,6}\.\d?,?\s*)+\) |(?:[^:]*[,;] )?(?:only |as )?in [^:]+: )?"
    r"\]?\s*id\.{0,2}(?=$|[\s,;(])"
)
_TRAILING_CITATION = re.compile(
    r"(?:\s*\(<i>Voc\.</i>[^)]*\)|[.;]?\s*DED[SN(), ]*\d+(?:\s*,\s*\d+)*)\s*$"
)


# "(Tr.) to weep loudly, (Ph.) to cry out": the informants of one word, sense by sense
_SENSE_LABEL = re.compile(r"(?:^|(?<=[,;] ))\((?:[A-ZḌṬ][A-Za-z-]{0,6}\.\d?,?\s*)+(?:also)?\) ")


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
            addition = antecedent_gloss(rest)
            if addition.strip(" ,;.") and antecedent.endswith(addition.strip(" ,;.")):
                rest = rest[len(addition):]
            else:  # another word, so not the informants of the first one
                antecedent = _SENSE_LABEL.sub("", antecedent)
            last = (antecedent + rest).strip()
            gloss = (match["label"] or "") + last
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
    bare = re.sub(r"<b>\s*$", "", span)  # the run of the next language label
    if '<b>' in bare or '</b>' in bare:
        return span
    match = re.fullmatch(r"\s*(?P<body>.+?)\.\s*", bare, re.DOTALL)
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


def close_compact_run(span):
    """Close a bold run that goes on into the next language, where it holds words.

    In "<i>Kol.</i></b> (Kin.) <b>moseli. <i>Pa.</i> mōca" the run after a source is a word;
    in "to destroy, ruin, <b>kill. <i>Ka.</i> caṭṭu</b>" it is the end of the meaning.
    """
    label = r"\s|[,;]|</?[bi]>|\((?:[^()<]|</?(?:super|[bi])>)*\)"
    return re.sub(
        rf"((?:^|</b>)(?:{label})*)<b>((?:(?!</?b>).)+?)\.\s*(?:</b>\s*)?(?=(?:DED[^<>]*)?$)",
        r"\1<b>\2</b>.", span,
        flags=re.DOTALL
    )


def clean_form_html(form_html, gloss):
    """Return cleaned lemma markup and gloss, repairing common source markup."""
    # Botanical names are occasionally italicised *inside* the bold lemma,
    # with no separately marked gloss (``virigi <i>Cordia sebestena</i>``).
    italic_suffix = re.fullmatch(r"(.*?)\s*<i>([^<]+)</i>\s*", form_html, re.DOTALL)
    if italic_suffix and len(italic_suffix.group(2).split()) >= 2 and not marker_only_tags(italic_suffix.group(2)):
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


def derived_form(form_html):
    """("causative", ["caus"], "dup- (-t-)") of "<i>caus.</i> dup- (-t-)", else None."""
    label = re.match(rf"\s*<i>\s*({_DERIVED})\s*</i>\s*(?=\S)", form_html)
    return (*DERIVED_FORMS[label[1]], form_html[label.end():]) if label else None


def expand_initials(form_html, rows):
    """"kai m." under mugiyuni is "kai mugiyuni", and "k. āpini" under kilikili "kilikili āpini"."""
    def full(match):
        for row in reversed(rows):
            for word in split_forms(_tag_text(row[2])):
                if word.startswith(match[1]):
                    return word.split()[0]
        return match[0]

    if not re.search(r"\s", form_html.strip()):
        return form_html
    return re.sub(r"(?<![\w.])([^\W\d_][\u0300-\u036f]*)\.(?=\s|$)", lambda match: (
        full(match) if match[1].islower() else match[0]
    ), form_html)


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
