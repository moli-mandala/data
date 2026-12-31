"""Which works the dictionary quotes each word from: ``to set (Rām. 974); to come to an end (L.V. 3, 44, 98; K.Pr. 18)``.

A reference printed straight after a spelling or a case form belongs to the row of that form, every
other one to the headword or phrase that it stands under.  References that follow a word named for
comparison (``cf. ‹phūn›, K.Pr. 163``) belong to that word and are left out.
"""
from __future__ import annotations

import re
from typing import Iterator, NamedTuple

from rows import Builder
from source import matching

# The works named in the dictionary's list of abbreviations, by the letters that stand for them
WORKS = {
    "B.Gr.": "Burkhard, Das Verbum, die Nomina, und die Präpositionen der Kâçmîrîsprache, translated by Grierson (Indian Antiquary)",
    "D.": "Drew, Jummoo and Kashmir Territories",
    "El.": "Elmslie, Kashmírí Vocabulary",
    "Gr.Gr.": "Grierson, Essays on Kāçmīrī Grammar",
    "Gr.M.": "Grierson, Kāshmīrī Manual",
    "H.": "Hātim's Tales, collected by Stein, edited by Grierson (London, 1923)",
    "I.K.": "Īśvara Kaula, Kaśmīra-śabdāmṛta, edited by Grierson (Calcutta, 1898)",
    "K.": "Dīna-nātha, Śrī-Kṛṣṇāvatāra-carita, edited by Grierson (Calcutta, 1928)",
    "K.Pr.": "Knowles, Dictionary of Kashmiri Proverbs",
    "L.": "Lawrence, The Valley of Kashmir",
    "L.V.": "Lallā-Vākyāni, edited by Grierson and Barnett (London, 1920)",
    "RT.": "Rāja-Taraṅgiṇī, edited by Stein",
    "RT.Tr.": "Rāja-Taraṅgiṇī, translated by Stein",
    "Rām.": "Divākara-Prakāśa Bhaṭṭa, Śrī-Rāmāvatāra-carita, edited by Grierson (Calcutta, 1930)",
    "Rām. P.": "the same, printed edition in the Persian character",
    "W.": "Wade, Kashmīrī Grammar",
    "YZ.": "the Kāshmīrī version of Yūsuf and Zulaikhā, edited by Burkhard",
    "Śiv.": "Kṛṣṇa Rāzdān, Śiva-pariṇaya, edited by Grierson (Calcutta, 1924)",
}
TYPED = {                                                     # how DSAL has them, without the last stop
    "L.V.": r"L\.\s?V|LV", "K.Pr.": r"K\s?\.\s?Pr", "Gr.Gr.": r"Gr\.\s?Gr", "Gr.M.": r"Gr\.?\s?M", "B.Gr.": r"B\.\s?Gr", "I.K.": r"I\.\s?K|IK",
    "RT.Tr.": r"R\.?\s?T\.\s?Tr", "RT.": r"R\.?\s?T", "Rām. P.": r"R[āa]m\.\s?P", "Rām.": r"R[āa]m", "Śiv.": r"[ŚS]iv", "YZ.": r"Y\.?\s?Z", "El.": "El",
    "H.": "H", "K.": "K", "L.": "L", "W.": "W", "D.": "D",
}
STOP, LEFT_OUT = r"\.(?![^\W\d])", r"(?=,?\s*\d|[;)])"          # ‹Śiv, 86›, ‹Gr.M)›, but not ‹Rām›, the god
NAMES = list(TYPED)
SIGLUM = re.compile(r"(?<![\w.‹])(?:" + "|".join(f"(?P<s{n}>(?:{TYPED[name]})(?:{STOP}{'|' + LEFT_OUT if len(name) > 2 else ''}))"
                                               for n, name in enumerate(NAMES)) + ")")
DIVIDED = {"H.", "RT.", "RT.Tr.", "I.K."}                      # quoted by tale, book or chapter, in Roman numerals

ROMAN = r"(?:[ivxl]+|[IVX]+)"
LABELS = (r"\b(?:(?:sg|pl|[mf]|c\.\s?g|voc|nom|acc|dat|abl|ag|gen|loc|obl|instr|id|an|inan|adj|adv|pron|pass|fut|past|pres|perf|part|caus|impve|cond|poet|emph|"
          r"indef|interrog|subst|e\.g|bis|ter)\.|and|in|also|always|declined|passim|esp\.)(?!\w)")
# what may stand between two numbers, and between the letters and the first: a spelling, a remark in brackets, a label
BETWEEN = re.compile(rf"(?:\s|,|_[^_]*_|\([^()]*\)|\{{[^}}]*\}}|{LABELS}|--)*")
FIRST = re.compile(rf"(?:\s|,|_[^_]*_|\((?!\d)[^()]*\)|\{{[^}}]*\}}|‹[^›]*›(?=,?\s*[\divx])|{LABELS}|\bpp?\.|\bnotes? (?:on|to)\b|--)*")
NUMBER = re.compile(r"\d+(?:-\d+)*(?![\d/])(?=ff?\b|n\b|\W|_|$)")
LINES = re.compile(r"\s?_[a-m](?:[-, ]*[a-m])*[;,.]*_")          # 1108_c,_ the lines between two verses
COUNTED = re.compile(r"\s+(?:feet|foot|inch|inches|years|days|hours|months|times|men|yards|miles|pounds|sers|maunds|annas|rupees|parts|1/\d)\b|\s+(?:and \d )?(?:p\.\s?p\.|past\b)")
GROUP = re.compile(rf"({ROMAN})(?:[,.]\s*|\s+(?=\d|_)|(?=[);]))")


class Citation(NamedTuple):
    start: int
    end: int
    siglum: str
    locator: str


def numbers(text: str, position: int, siglum: str) -> tuple[list[str], int]:
    """The numbers from here on, as far as they belong to one work or one part of it."""
    found: list[str] = []
    pages = rf"(?:{NUMBER.pattern}|[ivxl]+(?=[,;) ]))" if siglum == "Gr.Gr." else NUMBER.pattern
    while True:
        lead = (BETWEEN if found else FIRST).match(text, position)
        number = re.compile(pages).match(text, lead.end())
        divided = re.compile(r"\s*;").match(text, position) if found and not number else None
        if divided:                                            # 1449 (_shĕkth_); _shĕkᵃth,_ 1146
            lead = BETWEEN.match(text, divided.end())
            number = re.compile(pages).match(text, lead.end())
        stop = re.compile(r"\. (?=\d\d+[,;)])").match(text, position) if found and not number else None
        if stop:                                               # 1121. 1190, 1250
            number = re.compile(pages).match(text, stop.end())
        if not number or COUNTED.match(text, number.end()) or found and not re.search(r"[,;._)]|\band\b", text[position - 2 : number.start()]):
            return found, position
        found.append(number[0])
        position = number.end()
        lines = LINES.match(text, position) if siglum == "Rām." else None
        if lines:
            found[-1] += re.sub(r"[_;. ]", "", lines[0]).strip(",").replace(",", "")
            position = lines.end()
        more = re.compile(r"\s*(?:(ff?)\b\.?|(n)\b\.?|_(n)[.,;]*_|(notes?)\b)").match(text, position)
        if more:
            found[-1] += " " + next(filter(None, more.groups())) + ("." if not more[4] else "")
            position = more.end()
        etc = re.compile(r",?\s*etc\.|,?\s*_(?:et )?passim[;,.]?_").match(text, position)
        position = etc.end() if etc else position


def citations(text: str) -> Iterator[Citation]:
    """Every work quoted in a text, with the places in it: verses, pages, tales and paragraphs."""
    position = 0
    while found := SIGLUM.search(text, position):
        siglum = NAMES[int(found.lastgroup[1:])]
        position = found.end()
        parts: list[str] = []
        joint = ", "
        bracket = re.compile(rf"\s*\((?=\d|{ROMAN},)").match(text, position)           # W. (34) spells; I.K. (iv, 119)
        start = bracket.end() if bracket else position
        if siglum in DIVIDED:
            while True:
                lead = re.compile(r"\s*;?").match(text, position) if parts else None
                group = GROUP.match(text, (BETWEEN if parts else FIRST).match(text, lead.end() if lead else start).end())
                if not group:
                    break
                places, position = numbers(text, group.end(), siglum)
                parts.append(", ".join([group[1], *places]))
                etc = re.compile(r",?\s*etc\.").match(text, position)
                position = etc.end() if etc else position
            joint = "; " if parts else joint
        if not parts and siglum == "El.":
            page = re.compile(r",?\s*\(?(pp?\. ?\d+)").match(text, position)
            parts, position = ([page[1]], page.end()) if page else ([], position)
        elif not parts:
            parts, position = numbers(text, start, siglum)
            position = position if parts else found.end()
        if siglum == "H." and not parts and re.match(r"\s*_(?!passim)", text[found.end():]):
            continue                                          # H. _khā jānā_: Hindī
        if siglum == "W." and re.search(r"\bE\., and $", text[:found.start()]):
            continue                                          # N., S., E., and W.
        if siglum == "Rām." and not parts and re.search(r"\b[^\W\d_a-z]\w+ $", text[:found.start()]):
            continue                                          # hallo, Manasā Rām.
        yield Citation(found.start(), position, siglum, joint.join(parts))


# ------------------------------------------------------------------- whose reference it is

# between a word and the reference printed straight after it: its Nāgarī, its Persian letters, an earlier reference
BESIDE = re.compile(r"(?:\s|[,;(]|\{[^}]*\}|⟨[^⟩]*⟩|_[^_]*_|\0|\b(?:or|and|also|so|in|as in|e\.g\.|esp\.|spelt|written|usually|once|only|noted|m\.\s?c\.|poet\.|q\.v\.)(?!\w))*")
# ``cf. ‹x›, K.Pr. 17`` and ``cf. ‹x› in L. 76``: the reference is to the word compared; ``i.q. ‹x› (Śiv. 68)``, ``cf. ‹x›, and L. 333``: it is not
COMPARED = re.compile(r"(?:\b(?:[Cc]f|opp\. to|[Ss]\.\s?v|like)\.?|\b(?:[Ss]ee|opposite of|equivalent to|opposed to)|=)[^;:.()\[\]¶]*$")
OF_IT = re.compile(r"(?:\s*\{[^}]*\})?,?(?: as)?(?: in)? (?:_[^_]*_ )?(?:\0[\0, ]*)?")


def owner(text: str, citation: Citation, earlier: list[Citation], runs: set[int]) -> int | None:
    """The bold word that a reference belongs to, by its number; 0: the headword or phrase described; None: a word only compared."""
    before = text[: citation.start]
    for other in earlier:                                      # (El.; Gr.Gr. 23): both after the same word
        before = before[: other.start] + "\0" * (other.end - other.start) + before[other.end :]
    run = before.count("‹")
    if not run:
        return 0
    start, end = [m.span() for m in re.finditer("‹[^›]*›", before)][-1]
    beside = BESIDE.fullmatch(before[end:].rstrip(". ") + " ")
    opened = text.rfind("(", 0, citation.start)
    closed = matching(text, opened) if opened > start else -1
    if (closed > citation.start and run + 1 in runs and "‹" not in text[opened:closed]                                # or (vill., L.V. 3, 44; K. 98) ‹lūstᵘ›
            and re.search(r"(?:\bor|\band|,|\balso|\bbut)\s*$", text[:opened]) and re.match(r"\s*(?:also |sometimes )?-{0,2}‹", text[closed:])):
        return run + 1
    if run in runs and beside:
        return run
    if run not in runs and OF_IT.fullmatch(before[end:]) and COMPARED.search(before[:start]):
        return None
    return 0


def cited_rows(builder: Builder) -> list[tuple[str, str, str]]:
    """Every row with the works it is quoted from: (key, siglum, places), one line for a work."""
    found: dict[tuple[str, str], list[str]] = {}
    for article in builder.articles:
        first = builder.enlarged.get(article.key)
        for number, node in enumerate(article.nodes):
            keys: dict[int, str] = {}                          # number of the bold word -> its row
            for form in node.forms + node.inflections:
                if builder.row_of(article, form):
                    keys.setdefault(form.run, builder.row_of(article, form))
            home = next((builder.row_of(article, f) for f in node.forms if builder.row_of(article, f)), "")
            if not home and first and not number:              # an entry of the ADDENDA that adds to a word
                home = builder.row_of(first.article, first.form)
            if not home:
                continue
            earlier: list[Citation] = []
            for citation in citations(node.text):
                run = owner(node.text, citation, earlier, set(keys))
                earlier.append(citation)
                if run is not None:
                    found.setdefault((keys.get(run, home), citation.siglum), []).append(citation.locator)
    return [(key, siglum, "; ".join(dict.fromkeys(filter(None, places)))) for (key, siglum), places in found.items()]
