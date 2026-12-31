"""Read the articles of Grierson's *Dictionary of the Kashmiri Language* (1916–32).

The Digital South Asia Library's text keeps the printed page, bold Kashmiri, Nāgarī, Persian
and italic runs, but not the structure inside an article.  This module cuts each article into
headword, printed variants, inflected forms, compounds and phrases, and separates definitions
from references, examples and remarks.  It decides nothing about what is installed.

Printed conventions it relies on (the dictionary's own key):

* ``-x``   a compound whose first member is the first member of the paragraph's first word;
* ``—x``   (``--x`` in the DSAL text) the same first member followed by ``x`` as a separate word: after ‹atha-chakh›
           the phrase --‹chalun› is ‹atha chalun›.  The headword itself is repeated whole, also when it is a compound:
           --‹dyunᵘ› under ‹adal-badal› is ‹adal-badal dyunᵘ› (as are the words in ``source.WHOLE_WORD``);
* ``˚``    the rest of the headword, left unprinted;
* ``id.``  the meaning of the word just before; ``i.q.`` the same as the word named;
* Persian script stands only beside words taken from Persian, or from Arabic through it.
"""
from __future__ import annotations

import collections
import re
import unicodedata as ud
from dataclasses import dataclass, field
from multiprocessing import Pool

from definitions import CASES, Definition, define, same_as
from joints import follow, restore_members
from lemmas import Entry, Form, cut, inflected, printed_forms, read_lemma, sentence_splits, set_native
from nagari import Witness, apart, learn_members, repair_blanks, repair_raised, spellings
from paradigm import paradigm
from source import MEANINGS, REPEATED, WHOLE_WORD, corrected, readable, runs

# ------------------------------------------------------------- whole articles: full spellings


@dataclass
class Node:
    """One lemma of an article with every form written out in full."""
    kind: str
    text: str
    entry: Entry
    meaning: Definition
    forms: list[Form] = field(default_factory=list)
    inflections: list[Form] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)      # what was expanded, resolved or left open


@dataclass
class Article:
    page: int
    ordinal: int
    markup: str
    text: str
    nodes: list[Node]
    repeats: str = ""                                    # the entry of which the DSAL text has this second copy

    @property
    def key(self) -> str:
        return f"grierson-kashmiri:p{self.page}:e{self.ordinal}"


# ``in the following:--‹kāṭh-kasūr› {काठ्-कसूर्}`` ends a clause; ``in the following: --‹karun› --{करुन्}`` repeats the headword
COLON_DASH = re.compile(r"(:\s*)--\s*(?=‹(?!-)[^›]*›(?!\s*--\s*\{))")
REST_OF_WORD = re.compile(r"(?<![^\s-])([^\W\d_ᵃᵉᵒᵘⁱ][\u0300-\u036f]*(?:[^\W\d_ᵃᵉᵒᵘⁱ][\u0300-\u036f]*){0,3})[ᵒ˚](?![^\s-])")
ONSET = re.compile(r"[^aeiouāīūēōăĕĭŏŭäëïöüạẹọȧôêîûǖ\u1d43\u1d49\u2071\u1d52\u1d58\s-]*", re.I)


def onset(word: str) -> str:
    """Letters before the first vowel, whatever accents the vowel carries."""
    plain_word = "".join(c for c in ud.normalize("NFD", word) if not ud.combining(c))
    count = len(re.match(r"[^aeiou\u1d43\u1d49\u2071\u1d52\u1d58\s-]*", plain_word, re.I).group(0))
    return word[:count]


def letters(word: str) -> list[str]:
    """Base letters with their accents."""
    return re.findall(r"[^\u0300-\u036f][\u0300-\u036f]*", ud.normalize("NFD", word))


def expand_rest(form: Form, heads: list[Form]) -> list[str]:
    """``rūda-ʦhᵒ`` under ``ʦhĕnun``: write out the headword that the ring stands for."""
    notes = []
    is_vowel = lambda letter: letter[0] in "aeiouᵃᵉⁱᵒᵘ"

    def full(match: re.Match) -> str:
        start = match.group(1)
        for head in heads:
            if head.roman.startswith(start):
                notes.append(f"{match.group(0)} = {head.roman}")
                return head.roman
        for head in heads:                    # ‹wŏᵒ› beside wuzanāwun, ‹jyānᵒ› beside jānawār: other vowels, same consonants
            own, word = letters(start), letters(head.roman)
            wanted = [x for x in own if not is_vowel(x) and x not in "yw"] or [x for x in own if not is_vowel(x)]
            position = 0
            while wanted and position < len(word):
                if word[position] == wanted[0]:
                    wanted.pop(0)
                elif not is_vowel(word[position]) and word[position] not in "yw":
                    break
                position += 1
            if wanted or not position:
                continue
            while is_vowel(own[-1]) and position < len(word) and is_vowel(word[position]):
                position += 1
            value = ud.normalize("NFC", start + "".join(word[position:]))
            notes.append(f"{match.group(0)} = {value}")
            return value
        notes.append(f"{match.group(0)} not resolved")
        return match.group(0)

    if REST_OF_WORD.search(form.roman) and not (len(form.roman) <= 4 and not form.mark and not heads):
        form.roman = REST_OF_WORD.sub(full, form.roman)
    return notes


def bracketed(form: Form) -> tuple[list[Form], str]:
    """``ʦŏ(u)satatimᵘ̈`` prints two spellings: give the first in full and the others beside it."""
    value = form.roman
    groups = list(re.finditer(r"\(([^()]*)\)", value))
    if not groups:
        return ([], "bracket" if re.search(r"[()]", value) else "")

    def without(text: str, script: bool = False) -> str:
        text = re.sub(r"(\s?)\([^()]*\)(\s?)", lambda m: " " if m[2] or (m[1] and re.match(r"\w", text[m.end():])) else "", text)
        return re.sub(r"\s+", " ", text.replace(" -", "-") if script else text).strip()

    main = Form(without(value), number=form.number, labels=form.labels, mark=form.mark, run=form.run, tag=form.tag)
    main.native = form.native
    numbered = re.fullmatch(r"(.*?\D)\s*(\d+)", main.roman)
    if numbered:
        main.roman, main.number = numbered.groups()
    out, note = [main], "two spellings"
    for group in groups:
        before, inner, after = without(value[:group.start()] + "\0"), group.group(1).strip(), without("\0" + value[group.end():])
        before = before.rstrip("\0") if not value[:group.start()].endswith(" ") else before.rstrip("\0").rstrip() + " "
        after = after.lstrip("\0")
        if re.search(r"[+'‘=]", inner) or not re.search(r"\w", inner):
            note = "explained" if inner != "?" else "doubtful"
            continue
        if inner.startswith("?"):
            note = "doubtful second spelling"
        inner = re.sub(r"\s*\d+$", "", inner.lstrip("? ") if re.search(r"[ -]", before.strip()) else inner.lstrip("?- "))
        for other in re.split(r"\s*,\s*", inner):
            spelled = respell(re.sub(r"\s*\d+\s*$", " ", before), re.sub(r"[ᵃᵒ˚]$", "", other) if "," in inner else other, after)
            out.append(Form(spelled, labels=form.labels, mark=form.mark, run=form.run,
                            tag=form.tag + "~" + (str(len(out)) if len(out) > 1 else "")))
    return out, note


def respell(before: str, inner: str, after: str) -> str:
    """The whole word that a bracketed spelling stands for."""
    if before.endswith(" "):                                  # a whole word: ‹chüʦᵘ̈ (chë̆ʦᵘ̈) dāl›
        value = " ".join(before.split()[:-1] + [inner.replace(" ", "")]) + (after if after.startswith(("-", " ")) or not after else " " + after)
        return re.sub(r"\s+", " ", value).strip()
    if inner.endswith("-"):                                   # a whole member: ‹kshīra-(khīra-)sāgar›
        return "-".join(before.rstrip("-").split("-")[:-1] + [inner]) + after
    lead = onset(inner)
    marks = letters(before)
    if lead == inner:                                         # consonants only
        last, first = "".join(marks[-1:]), letters(inner)[0]
        if last and last[0] == first[0] and (last != first or len(letters(inner)) > 1):
            return ud.normalize("NFC", "".join(marks[:-1]) + inner) + after      # ‹vishn(ṇ)ŏrpan›, ‹g(gr)ā̃gali›
        return before + inner + after                         # ‹phŏl(l)anāwun›, ‹but(h)-shikan›
    if lead:
        cut_at = before.rfind(lead)
        keep = before[:cut_at] if cut_at >= 0 else before[: max(before.rfind("-"), before.rfind(" ")) + 1]
        return re.sub(r"\s+", " ", keep + inner + after).strip()
    while marks and onset(marks[-1]) == "" and marks[-1] not in "- ":
        marks.pop()
        if len(letters(inner)) == 1 and not ("".join(marks[-1:]) == "a" and re.search(r"a[iu]\W*$", ud.normalize("NFD", before))):
            break
    return re.sub(r"\s+", " ", ud.normalize("NFC", "".join(marks)) + inner + after).strip()


def fitting(roman: str, *candidates: str) -> str:
    """The Nāgarī that spells the word: as printed, or with the part that its dash stands for.

    A Sanskrit gloss that lost its bar is cut off by the number of words.
    """
    count = roman.count(" ") + 1
    options = []
    for number, value in enumerate(dict.fromkeys(filter(None, candidates))):
        options.append((apart(roman, value), number, value))
        words = re.sub(r"\s*-\s*", "-", value).split()
        if len(words) > count:
            options.append((apart(roman, " ".join(words[:count])), number, " ".join(words[:count])))
    return min(options, default=(0, 0, ""))[2]


def script_for(roman: str, here: dict[str, str]) -> str:
    """The Nāgarī of a word all of whose members are printed in Nāgarī in the same article."""
    parts = [here.get(part) if len(part) > 1 or part.isalpha() else part for part in re.split(r"([ -])", roman)]
    return "".join(parts) if all(parts) else ""


def attach(form: Form, base: Form | None, own: Form | None, here: dict[str, str], whole: bool = False) -> Form:
    """Write a dashed form out in full from its paragraph's first word, or from its own lemma.

    ``whole``: the long dash repeats all of the paragraph's first word, also when that is a compound.
    """
    native = re.sub(r"(?<=\S)\s*-\s*(?=\S)", "-", form.native)          # {मैँश-} (or {माँ॑श-}) {द्वद्}
    out = Form(form.roman, native, form.number, list(form.labels), "", form.run, form.tag)
    printed = native.strip(" -")
    if not form.mark:
        first = base.native.strip("-").split(" ")[0].split("-")[0] if base and base.native else ""
        first = first or here.get(re.split(r"[ -]", out.roman)[0], "")
        dashed = form.native.startswith("-") and first
        out.native = fitting(out.roman, printed, f"{first}-{printed}" if dashed and printed else "")
        return out
    if own is not None:                                       # an inflected form replaces the last members
        words, script = own.roman.split(" "), own.native.split(" ")
        joined = ""
        if form.mark == "--":
            count = len(form.roman.split(" "))
            if len(words) <= count and "-" in own.roman:      # ‹mukāwan-kōmᵘ̈› or --‹kömᵘ̈›
                out.roman = own.roman.rsplit("-", 1)[0] + "-" + form.roman
                joined = own.native.rsplit("-", 1)[0] + "-" + printed if "-" in own.native else ""
            elif len(words) > count:
                out.roman = " ".join(words[:-count] + [form.roman])
                joined = " ".join(script[:-count] + [printed]) if len(script) == len(words) else ""
        else:                                                 # keep what the printed hyphen stands for
            out.roman = follow(own.roman, form.roman)
            joined = follow(own.native, printed) if printed and len(re.split("[ -]", own.native)) == len(re.split("[ -]", own.roman)) else ""
        out.native = fitting(out.roman, joined, printed) if printed else ""
        return out
    if base is None or not base.roman:
        out.roman, out.native = form.mark + form.roman, printed
        return out
    word, script = base.roman.split(" ")[0], base.native.split(" ")[0]
    whole = whole and form.mark == "--"
    if base.roman.count(" ") != base.native.count(" ") or (not whole and word.count("-") != script.count("-")):
        script = ""                                           # the two spellings are not divided alike
    if not whole:
        word, script = word.strip("-").split("-")[0], script.strip("-").split("-")[0]
    script = script or script_for(word, here)
    between = " " if form.mark == "--" else "-"
    out.roman = word + between + form.roman
    out.native = fitting(out.roman, script + between + printed if script else "", printed) if printed else ""
    return out


def share_end(forms: list[Form]) -> list[str]:
    """``‹trọ̆pᵒrᵘ-motᵘ› or ‹trupurᵘ-›``: two spellings of the first member, and the second member printed only once."""
    notes = []
    for number, form in enumerate(forms):
        if not form.roman.endswith("-"):
            continue
        beside = [f for f in forms[max(number - 1, 0):number] + forms[number + 1:number + 2] if re.search(r"[^\s-]-[^\s-]+$", f.roman)]
        if beside:
            end, script = beside[0].roman.rsplit("-", 1)[1], beside[0].native.rsplit("-", 1)
            notes.append(f"{form.roman} = {form.roman}{end}")
            form.roman += end
            form.native = f"{form.native.strip('-')}-{script[1]}" if form.native.strip("-") and len(script) == 2 else ""
    return notes


def share_script(forms: list[Form], witness: Witness) -> None:
    """{शपोश-(शपुशि॒-)त॑लु॒} beside ‹shĕpōshĕ-tolᵘ› or ‹shĕpushⁱ-tolᵘ›: to each spelling its own Nāgarī."""
    for form in forms:
        if "(" in form.native:
            options = spellings(form.native)
            if len(options) == 1:                             # two brackets: the first spelling of each part
                options = [re.sub(r"\s+", " ", re.sub(r"\([^()]*\)", "", form.native)).strip()]
            native = witness.choose(form.roman, options)
            for other in forms:
                if not other.native and len(options) > 1:
                    found = witness.choose(other.roman, options)
                    other.native = found if witness.misfit(other.roman, found) <= witness.misfit(form.roman, native) else ""
            form.native = native


ONLY_FORM = re.compile(rf"\(?(?:(?:only|usually|noted|used) )*in (?:the )?((?:(?:sg|pl|{CASES[3:-1]})\. ?)+‹[^›]*›(?: \{{[^}}]*\}})?(?: or ‹[^›]*› \{{[^}}]*\}})?)")


def only_form(definition: str, lemma: str) -> list[Form]:
    """``used in pl. ‹kŏnjĕ› {…}``: the one form in which a word occurs."""
    found = ONLY_FORM.match(definition)
    forms = inflected(re.sub(r"\s*।[^}]*", "", found[1]))[0] if found else []
    for form in forms:
        form.run += lemma[:lemma.rindex(definition)].count("‹")
    return forms


REMARKED = re.compile(r"\b[Tt]his (?:verb|word) is (?:also|often|sometimes) (?:spelt|written|pronounced) ‹([^›]*)› (\{[^{}]*\}(?:\(\{[^{}]*\}\)\{[^{}]*\})?)")


def remarked(lemma: str) -> list[Form]:
    """``… cut off. This verb is often spelt ‹bĕnnun› {…}``: a second spelling that stands after the definition."""
    found = REMARKED.search(lemma)
    forms = printed_forms(found[1], "", lemma[:found.start(1)].count("‹")) if found else []
    if forms:
        set_native(forms, re.sub(r"[{}]", "", found[2]))
    return forms


MEMBER = re.compile(r"(?:(?:only|used|noted|found|occurring|as) )*in(?: the (?:compounds?|phrases?|expressions?))?")
EQUATED = re.compile(r",? ?\bi\.q\. ‹[^›\s-]+(?: \d)?›")             # i.q. ‹swād 2›, but not i.q. ‹yŏga-phyurᵘ›
ELSEWHERE = "explained elsewhere"


def known_from_phrase(entries: list[Entry]) -> None:
    """``‹sôdᵘ› {…} in ‹dūnᵘ-sôdᵘ›, p. 223_b,_ l. 27, i.q. ‹swād 2›, q.v.``

    The phrase stands in full in another article, and it is the headword that is the same as ‹swād 2›.  In
    ``‹gāv 1› {… । रन्ध्रम्} in ‹phĕkⁱ-gav› m. a hole`` the Sanskrit shows that the meaning belongs to the headword, too.
    """
    if len(entries) < 2 or not MEMBER.fullmatch(entries[0].definition):
        return
    for entry in entries[1:]:
        if not entry.sanskrit and not any(form.native for form in entry.forms):
            entry.flags.append(ELSEWHERE)
    head, phrase = entries[:2]
    same = EQUATED.search(phrase.definition)
    if ELSEWHERE not in phrase.flags or not (head.sanskrit or same):
        return
    start = 0 if head.sanskrit else same.start()
    if head.sanskrit:
        head.labels, phrase.labels = head.labels + phrase.labels, []
    head.definition, phrase.definition = phrase.definition[start:].lstrip(", "), phrase.definition[:start]


def conjunctions(entry: Entry) -> None:
    """``agar conj. if``: without a number a conjunction; only four verbs in -un have lost the number of their conjugation."""
    if not any(form.roman.rstrip("., ").endswith("un") for form in entry.forms):
        for item in [entry, *entry.forms]:
            item.labels = ["conjnct." if label.strip() == "conj." else label for label in item.labels]


def parse_article(page: int, ordinal: int, markup: str) -> Article:
    """Cut one article into lemmas and read each of them as printed."""
    if (page, ordinal) in REPEATED:
        return Article(page, ordinal, markup, readable(runs(markup)), [], "p. {}, entry {}".format(*REPEATED[page, ordinal]))
    mended, corrections = corrected(page, ordinal, markup)
    items = sentence_splits(runs(mended))
    tags = [r.tag for r in items if r.kind == "b"]
    text = COLON_DASH.sub(r"\1", readable(items))
    if text.count("‹") != len(tags):
        tags = [str(n + 1) for n in range(text.count("‹"))]
    nodes: list[Node] = []
    lemmas = cut(text)
    entries = [read_lemma(lemma.text) for lemma in lemmas]
    known_from_phrase(entries)
    for lemma, entry in zip(lemmas, entries):
        entry.inflections = (paradigm(lemma.text) if not nodes else []) or entry.inflections or only_form(entry.definition, lemma.text)
        entry.forms += remarked(lemma.text)
        node = Node(lemma.kind, lemma.text, entry, define(entry.definition, bool(entry.labels)))
        node.meaning.relation = entry.relation or node.meaning.relation
        node.meaning.same += [same for bracket in entry.brackets if bracket.startswith("i.q.") for same in same_as(bracket)]
        entry.labels += [x for x in node.meaning.labels if x not in entry.labels]
        conjunctions(entry)
        if (page, ordinal, len(nodes)) in MEANINGS:
            meaning = MEANINGS[page, ordinal, len(nodes)]
            if meaning.startswith("+ "):
                node.meaning.gloss += "; " + meaning[2:]
                node.notes.append("further meaning taken from the discussion in the entry")
            else:
                node.meaning.gloss = meaning
                node.notes.append("meaning put together from the discussion in the entry")
        for form in entry.forms + entry.inflections:
            position = lemma.start + max(form.run, 1) - 1
            form.tag = (tags[position] if position < len(tags) else f"x{position}") + form.tag
            node.notes += filter(None, [repair_blanks(form)])
        nodes.append(node)
    nodes[0].notes += corrections
    return Article(page, ordinal, markup, text, nodes)


def printed_words(article: Article) -> list[Form]:
    return [form for node in article.nodes for form in node.entry.forms + node.entry.inflections]


SHORTENED = re.compile(r"(?<![^\s(-])([^\W\d_]{1,3})[ᵒ˚](?![^\s,;.)])")


def whole_words(gloss: str, words: list[str]) -> str:
    """``(ʦĕ sā˚, in thy presence)``: within a meaning the ring after a few letters stands for the rest of the headword."""
    return SHORTENED.sub(lambda m: next((word for word in words if word.startswith(m[1])), m[0]), gloss)


def complete(article: Article, witness: Witness) -> Article:
    """Settle each printed spelling with the Nāgarī beside it and write every form out in full."""
    heads: list[Form] = []
    before: list[Form] = []                                   # the words of the lemma just before
    base: Form | None = None
    whole = True
    here: dict[str, str] = {}                                 # the Nāgarī of every word printed in this article
    for form in printed_words(article):
        for word, native in witness.words(form):
            here.setdefault(ud.normalize("NFC", word), native)
    for node in article.nodes:
        entry = node.entry
        node.notes += witness.share_out(entry.forms)
        for number, form in enumerate(entry.forms + entry.inflections):
            node.notes += witness.settle(form)
            node.notes += expand_rest(form, [f for f in entry.forms[:number] if not REST_OF_WORD.search(f.roman)] + heads + before)
        printed: list[Form] = []
        for form in entry.forms:
            spelled, note = bracketed(form)
            if note:
                node.notes.append(f"{form.roman}: {note}")
            printed += spelled or [form]
        share_script(printed, witness)
        before = [Form(w) for f in entry.forms[:1] for w in re.split(r"[ -]", f.roman) if len(w) > 2]
        if node.kind == "main":
            for form in printed:
                first = node.forms[0] if node.forms and "-" in node.forms[0].roman[1:-1] else None
                if form.mark and first:                       # ‹bar-mandĕñ› or ‹-mandiñ›
                    node.forms.append(attach(form, None, first, here))
                    continue
                full = attach(Form(form.roman, form.native, form.number, form.labels, "", form.run, form.tag), None, None, here)
                if form.mark:
                    full.roman = "-" + full.roman
                node.forms.append(full)
            node.notes += share_end(node.forms)
            heads = node.forms
            base, whole = node.forms[0] if node.forms else None, True
        else:
            for form in printed:
                if node.kind == "paragraph" and not node.forms:
                    form.mark = ""
                node.notes += filter(None, [node.forms and restore_members(form, node.forms[0])])
                # ‹titha pöṭhⁱ› or --‹pöṭhin›: beside a word printed in full the dash stands for the start of that word
                full = node.forms[0] if node.forms and not printed[0].mark else None
                node.forms.append(attach(form, base, full, here, whole))
            if node.kind == "paragraph" and node.forms:
                # ‹yĕḍᵘ̈-› or ‹yüḍᵘ̈-dôdᵘ› {य॑डू॒-दोदु॒}: the Nāgarī stands beside the second spelling
                base = next((f for f in node.forms if f.native and node.forms[0].roman.endswith("-")), node.forms[0])
                whole = base.roman in [f.roman for f in heads] or (article.page, article.ordinal, base.roman) in WHOLE_WORD
            node.notes += share_end(node.forms)
        bent = [variant for form in entry.inflections for variant in bracketed(form)[0] or [form]]
        share_script(bent, witness)
        for form in bent:
            node.notes += filter(None, [node.forms and restore_members(form, node.forms[0])])
            node.inflections.append(attach(form, base, node.forms[0] if node.forms else None, here, whole))
        node.notes += share_end(node.inflections)
        for form in node.inflections:
            form.roman = form.roman.rstrip("-") or form.roman
        for form in node.forms + node.inflections:
            node.notes += [note for note in witness.settle(form) if note not in node.notes]
            if form.native and apart(form.roman, form.native) > max(2, len(form.roman) // 6):
                node.notes.append(f"{form.native} left out: it does not spell {form.roman}")
                form.native = ""
        node.meaning.gloss = whole_words(node.meaning.gloss, [form.roman for form in node.forms + heads])
    return article


SHARED: dict[str, Witness] = {}                           # what the worker processes of ``read`` know of the whole dictionary


def complete_shared(article: Article) -> Article:
    return complete(article, SHARED["witness"])


def compare(raw, jobs: int = 1) -> tuple[list[Article], Witness]:
    """All articles as printed, and what the two spellings of every word teach about each other."""
    with Pool(jobs) as pool:
        articles = pool.starmap(parse_article, raw, chunksize=200)
    known: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for article in articles:
        learn_members(printed_words(article), known)
    for article in articles:
        for node in article.nodes:
            for form in node.entry.forms + node.entry.inflections:
                labels = form.labels or (node.entry.labels if form in node.entry.forms else [])
                node.notes += filter(None, [repair_raised(form, known, " ".join(labels))])
    witness = Witness()
    for article in articles:
        witness.learn_readings(printed_words(article))
    for article in articles:
        witness.learn_words(printed_words(article))
    return articles, witness


def read(raw, jobs: int = 1) -> list[Article]:
    """All articles, each word settled with the evidence of the whole dictionary."""
    articles, witness = compare(raw, jobs)
    with Pool(jobs, SHARED.update, ({"witness": witness},)) as pool:
        return pool.map(complete_shared, articles, chunksize=200)
