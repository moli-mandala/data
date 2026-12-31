"""Read what follows the heading of an article: meanings, phrases and compounds, other forms of the word, remarks.

The dictionary writes   1. meaning REF; another REF. — 2. meaning REF. Freq. in phrase {pali} meaning REF.
                        — aor. {form} REF. — Caus. {word} meaning REF. — Cp. word.   ¶ {-second part} meaning REF.

``statements`` cuts that at dashes, sense numbers and sentence ends, ``read_body`` sorts the pieces.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from gloss import clean, quotes, tidy
from heading import fold, word_classes
from markup import LETTER, REF, closing_any

LONG = 1100                                              # characters of an article that explains and does not only define
Known = Callable[[str], bool]                            # tells whether a word is a headword of the dictionary

CASES = "nom|voc|acc|gen|dat|instr|abl|loc"
FORMS = (r"(?:(?:orig|old|poet|metric|contr|Ved|Vedic|late|Prk|rare|usual|another|double|by-form)\.?\s+)*"
         r"(?:[123](?:st|nd|rd)\s*)?(?:(?:pres|praes|praet|pret|aor|fut|pot|opt|imper|condit|cond|perf|ppr|pp|ger|grd|infin|"
         r"inf|caus|pass|med|act|denom|desid|des|intens|"
         r"ind|trs|n\. ag|n\. abstr|abstr|compar|superl|comp|fem|f|m|nt|pl|sg|adv|adj|neg|" + CASES + r"|II|I|⟨ii\.?⟩|[123](?:st|nd|rd))\b\.?\s*(?:&\s*)?)+")
FORM = re.compile(FORMS + r"(?=[{(˚]|\s*$|" + REF + ")", re.I)
ITALIC_LABEL = re.compile("‹(" + FORMS + ")›", re.I)            # "‹aor.› 1st sg. {avacaŋ}"
ABBREVIATED = set("""N Np Npl Ep Ed Eds q v e g i viz lit fig l ll C Cy T B BB S SS Sk BSk Ved Vedic P Pr Prk cp Cp opp Opp freq Freq esp Esp comb expl
pl sg nom acc gen dat instr abl loc voc adj adv nt m f n pp ppr aor ger grd inf fut pres Pres Fut Aor Pot pot imper Imper Caus caus Pass pass Med med Denom Desid Des Intens
trs intr etc sc scil prob orig sq sqq foll prec ref refs resp diff var cpd cpds Cpd Cpds Rh D Mrs Mr Dr Prof Bdhgh gr t vol p pp No no Nos nos St Bk b d h usu syn quot translated
interr indef pers pron part indecl interj num ord card compar superl conj prep pref suff dial onom onomat Lat Gr Goth Ger Ohg Ags Av E Fr c w opt perf ib ibid op cit ad abstr
As Am Or Soc J R A Bud Mand tech gram phil psych geogr bot zool archit med. ep
Compar Superl Grd Inf Ppr Pp Abstr Fem Neg Nom Acc Gen Dat Instr Abl Loc Voc Sg Pl Opt Cond Condit Perf Pret Praet Ind Act Comp Adv Trs Intrs""".split())


@dataclass
class Statement:
    text: str
    number: str = ""                                     # a printed sense number or letter
    lead: str = ""                                       # what stands before it: "—", ".", "¶" or "" at the start


NUMBER = re.compile(r"(?:\(?([1-9]\d?|[IVX]{1,4}|[A-D]|[a-h])[.)]+|\(([ivx]{1,4})\))\s*(?=\S)")


FIRST = re.compile(r"1[.)]\s+(?=[a-z({\"‹])")


def statements(text: str) -> list[Statement]:
    """Cut a paragraph at " — ", at sense numbers and at sentence ends, but not inside brackets or quotation marks."""
    out: list[Statement] = []
    start, index, lead = 0, 0, ""

    def close(end: int, next_start: int, next_lead: str) -> None:
        nonlocal start, lead
        piece = text[start:end].strip()
        if piece.strip(" .;,"):
            out.append(Statement(piece, lead=lead))
        start, lead = next_start, next_lead

    def reached() -> int:
        """The number of the sense that is being read, 0 before the first."""
        found = (NUMBER.match(piece.lstrip()) for piece in [text[start:index], *(one.text for one in reversed(out))])
        return next((int(number.group(1)) for number in found if number and (number.group(1) or "").isdigit()), 0)

    while index < len(text):
        sign = text[index]
        if sign in "([":
            end = closing_any(text, index)
            index = end if end > 0 else index + 1
            continue
        if sign == '"':
            end = text.find('"', index + 1)
            index = end + 1 if 0 < end < index + 400 else index + 1
            continue
        if sign == "{":
            end = text.find("}", index)
            index = end + 1 if end > 0 else index + 1
            continue
        if sign == "—" or sign == "-" and re.match(r"- (?:\d|\([a-d]\))", text[index:]) and text[index - 1:index] == " ":
            close(index, index + 1, "—")
        elif sign == "1" and FIRST.match(text, index) and re.search(r"[.:;,)\]]\s$", text[start:index]):
            close(index, index, ".")                     # "variously, differently. 1. (abs.) … — 2. …"
        elif sign == "." and (number := re.match(r"\.\s+([2-9])\.\s+(?=\S)", text[index:])) and int(number.group(1)) == reached() + 1:
            close(index, index + 1, ".")                 # "the burning of a reed REF. 2. the sacrificial fire"
        elif sign == "." and re.match(r"\.\s+(?=[A-ZĀĪŪÑṬḌ({‹\"])", text[index:]):
            before = re.search(rf"([{LETTER}]+)$", text[start:index])
            following = text[index + 1:].lstrip()
            if re.fullmatch(r"\s*\(?(?:\d+|[IVX]+|[A-Da-h])", text[start:index]) or before and before.group(1) in ("I", "II", "III") and following[0] in "{(":
                pass                                     # "6. (fig.) to take up", "Caus. II. {āhārapeti}"
            elif not before or before.group(1) not in ABBREVIATED or before.group(1) in ("C", "B", "S", "D", "E", "BB", "SS", "etc", "v") and re.match(r"[A-Z][a-z]+ ", following):
                if not (before and following[0] in "{(" and before.group(1) in ABBREVIATED):
                    close(index, index + 1, ".")
        index += 1
    close(len(text), len(text), "")
    numbered: list[Statement] = []
    count, letter = 0, ""
    for item in out:
        body = item.text
        if (bare := re.match(r"([1-9])\s+(?=[a-z(\"])", body)) and int(bare.group(1)) == count + 1:      # "2 to take down"
            body = body[:1] + "." + body[1:]
        found = NUMBER.match(body) if not re.match(r"[IVXABCD]\. (?=[a-z]|$)", body) or re.match(r"I\. ", body) else None
        while found and found.end() < len(body) and not _word_class(body, letter):
            item.number += (found.group(1) or found.group(2)) + "."
            letter = found.group(1) or ""
            body = body[found.end():]
            found = NUMBER.match(body)
        if number := re.search(r"(\d)\.$", item.number):
            count = int(number.group(1))
        item.text = body.strip()
        numbered.append(item)
    return numbered


def _word_class(text: str, before: str) -> bool:
    """Whether "f. agārinī" and "c. acc." begin with an abbreviation; after a sense "e." the "f." is the next letter."""
    return bool(re.match(r"f\. ?(?=[{˚-]|$)", text) and before != "e" or re.match(rf"c\. ?(?:{CASES}|inf|ger|ppr|pp|part)\b", text))


def pieces(text: str) -> list[tuple[str, str]]:
    """A statement cut at its references and at ";": [(sign before, text)]."""
    out, start, index, sign = [], 0, 0, ""
    while index < len(text):
        char = text[index]
        if char in "([":
            end = closing_any(text, index)
            index = end if end > 0 else index + 1
            continue
        if char == '"':
            end = text.find('"', index + 1)
            index = end + 1 if 0 < end < index + 400 else index + 1
            continue
        if char == ";" or char == REF:
            out.append((sign, text[start:index].strip(" ,;.")))
            start, sign = index + 1, char
            if char == REF:
                after = re.match(r"\s*([.;,:]*)\s*", text[index + 1:])
                start = index + 1 + after.end()
                sign = REF + after.group(1)[:1]
                index = start
                continue
        index += 1
    out.append((sign, text[start:].strip(" ,;.")))
    return [(sign, piece) for sign, piece in out if piece]


# ---------------------------------------------------------------- sorting the pieces

BOLD = r"\{[^{}]*\}(?:\s*(?:&|,|or|and)\s*\{[^{}]*\})*"
GRAMMAR = r"(?:nom|voc|acc|gen|dat|instr|abl|loc|pl|sg|aor|ger|grd|inf|fut|pres|ppr|pp|pot|imper|med|caus|pass|compar|superl|fem|nt|f|m|adj|adv)\."
# a piece that begins like this says something about the word, wherever it stands
REMARK = re.compile(rf"""\(?\s*(?:
      cp\.|see\b|opp\.|opposed\sto|v\.\s?l\.|vv\.\s?ll\.|read\b|reads\b|reading\b|is\b|are\b|was\b|should\b|may\b|must\b|can\sbe\b
    | spelt|spelled|spelling|misprint|misreading|spurious|corr\.|quoted|quot\.|translated|translation|trsl|trans\.|transl\.|cf\.
    | not\sto\sbe\s(?:conf|mixed|connected|derived|taken|corr|read)|q\.\s?v\.|w\.\s?r\.|passim|ibid|ib\.|etc\b\.?$|{GRAMMAR}(?=\s*(?:{{|˚|$|{REF}))
    | combined\s(?:with|in)|coupled\swith|contrasted\swith|according\sto\s(?:C|B|Dh|K|M|R)|[A-Z]\.\s(?:v\.|reads|expl)
    )""", re.X)
# and like this when it follows a reference or a semicolon
LATER = re.compile(rf"""\(?\s*(?:
      also\b|as\b|often\b|usually\b|freq\.|frequently|mostly\b|always\b|esp\.|especially|generally|sometimes|only\b|otherwise
      |similarly|thus\b|so\b|viz\.|e\.\s?g\.|i\.\s?e\.|id\.|etc\.
    | explained|explains|explanation|expl\.|defined|definition|contrasted|together\b|in\b|with\b|where\b|which\b|whereas|while\b
    |when\b|according\b|probably|perhaps|possibly|doubtful|either\b|or\b|and\b|&
    | here\b|there\b|this\b|these\b|it\b|we\b|has\b|have\b|other\b|more\b|for\b|by\b|on\b|at\b|from\b|of\b|but\b|if\b|note\b
    |foll\.|both\b|then\b|used\b|said\b|appl|found\b|occurs|occurring|cpd|metaphor|simile|not\b|meaning\b|again\b|even\b|yet\b
    |no\b
    | {GRAMMAR})""", re.X)
ADVERB = (r"(?:only|always|mostly|usually|often|freq\.?|frequently|very\sfreq\.|very\soften|esp\.|especially|generally|"
          r"nearly\salways|almost\salways|chiefly|sometimes|also|either|both|occurring|occurs)")
TAIL = re.compile(rf"""[\s,(;:.]*(?:
      \b(?:{ADVERB}\s)*(?:{ADVERB}|occurring|occurs|found|used|written|spelt|spelled|said|combined|coupled|contrasted|connected)\s
          (?:only\s|freq\.\s|often\s|found\s|used\s|usually\s|always\s|esp\.\s|very\s|so\s)*
          (?:in\s(?:{BOLD}|phrase|phrases|cpd|cpds|comb|combination|combn|connection|formula|set|sequence|instr|loc|acc|abl|gen
          |pl|sg|neg|the\s(?:phrase|cpd|formula|combination|sense|form)|cert|ster|stock|this\s(?:phrase|sense))
            |as\s(?:{BOLD}|adj|adv|nt|f|m|tt|t\.|neg|pl|pp|epithet|syn|-˚|˚-|˚|{REF})|combined|coupled|with\s(?:{BOLD}|ref|acc
            |loc|gen|instr|abl|dat|inf|neg|[{LETTER}]*[āīūŋñṇṭḍḷ])|together|contrasted|at\s{REF}|written|spelt|appl|joined|neg\.
            |pl\.|nt\.|{BOLD}|‹|˚|-˚|{REF})(?!\w).*
    | \bin\s(?:the\s)?(?:phrase|phrases|cpd|cpds|combination|combinations|formula|ster\.\s\w+|stock\s\w+)\b.*
    | \bin\s(?:the\s)?foll\.\s.* | \bin\s{BOLD}.* | \b(?:v\.|vv\.)\s?ll?\.\s.*
    | \bcp\.\s.* | \bsee\s(?:also\b|under\b|below|above|{{|‹|[{LETTER}˚-]*[āīūŋñṇṭḍḷ˚]).* | \bopp\.\s.* | \bopposed\sto\s{BOLD}.* | \bsyn\.\s.*
    | \b(?:explained|explains|explanation|defined|translated|quoted|misprint|spelt|spelled)\b\s(?:by|as|at|in|with|under|also)\b.*
    | \bviz\.\s*(?:{BOLD}|‹|˚|\().* | \be\.\sg\.\s*(?:{BOLD}|‹|˚|{REF}|[{LETTER}-]*[āīūŋñṇṭḍḷ]).* | \bas\s(?:adj|adv|nt|f
    |m)\.\s*[{{˚(].* | \bas\s\{{.*
    | \b(?:{FORMS})(?=[{{˚]|{REF}|[{LETTER}]*[āīūŋñṇṭḍḷ]).* | \b(?:{GRAMMAR}\s*)+$
    | \bwith\s(?:ref|reference)\b.* | \b(?:Np|Npl)\..*
)$""", re.X)
# "only in neg. {an˚} dislike", "always in combination with {x}: meaning"
CONTEXT = re.compile(rf"""(?P<how>\(?(?:{ADVERB}\s|used\s|found\s|occurring\s|quoted\s)*(?:(?:in|as|with|of|at)\s|˚ŋ)?(?:the\s|a\s|its\s)?[^{{}}]*?)
    (?P<words>{BOLD}|˚-|˚[{LETTER}]+)\)?(?P<label>(?:\s*\((?:[^()]*)\))*)\s*[:,=]?\s*(?P<meaning>.+)$""", re.X)


@dataclass
class Sense:
    number: str = ""
    tags: list[str] = field(default_factory=list)
    grammar: list[str] = field(default_factory=list)                      # "c. acc.", "-˚"
    texts: list[tuple[str, str]] = field(default_factory=list)            # (the word or phrase it is the meaning of, meaning)


@dataclass
class Inflected:
    label: str                                                            # as printed: "3rd sg. aor."
    words: list[str]                                                      # as printed: "acchi" or "˚bhavitvā"
    meaning: str = ""
    lead: str = ""                                                        # "—" or "." if it begins a statement, else ""
    of: str = ""                                                          # by hand: "manasikarohi" under mano is of manasikaroti
    passing: bool = False                                                 # named within a sentence


@dataclass
class Body:
    senses: list[Sense] = field(default_factory=list)
    phrases: list[tuple[str, str, str]] = field(default_factory=list)     # (Pali, its label, meaning)
    explained: set[str] = field(default_factory=set)                      # the phrases explained within a sentence
    forms: list[Inflected] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)


KNOWN = {"trs": "tr", "trs.": "tr", "trans.": "tr", "intr": "intr", "intr.": "intr", "intrs.": "intr", "lit": "", "lit.": "", "pass.": "pass", "med.": "", "act.": ""}
NAME = re.compile(r"(?:N\. of|Np|Npl|Ep\.|Name of)")
# capitals that begin a remark and not a meaning: "Forms: …", "It refers to …", "The context shows that …"
FRAME = re.compile(r"""(?:Notes?|Forms?|Cases?|Inflections?|Declensions?|Meanings?|Applications?|Appld|Phrases|Cpds?|Compounds
    |On|It|As|In|At|This|These|There|Here|With|For|By|Of|Other|Others|Various|Variously
    |Unspecified|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Further|Similarly|Otherwise|Best|Late|Later|Var|Personified
    |Miscellaneous|Main|General|Regular|Special|Universe|Regional|Scope|Characteristics|Characteri[sz]ation|Constituents
    |Declension|Statistics|Traditional|Oblique|Adverbial(?:ly)?|Dialectical|Pre-Buddhistic|Kilesa|Toev|Der|Neg|Abs|Num|Cpd
    |Part\.|Stages|Valuation|Understanding|Active|Passive|Idg|Ency|Metaph|Epic|Ditto|Sen|SA|DA|Younger|Pleonasti\w*|Another
    |Generalizing
    |Unspecified|Crude|Connotation|Etymology|Import|Literal|Elliptical|Repeated|Derivation|Derivations|Full|Cognate|Rare|Only
    |Also|Usually|Often|Freq|Frequent|Primary|Original|Hence|Thus|Before|From|Pres|Part|Impf|Imper
    |Pot|Fut|Aor|Inf|Ger|Grd|Instr|Loc|Abl|Gen|Dat|Acc|Nom|Voc|Sg|Pl|Pass|Caus|Med|Very|More|Most|To\sbe|Sometimes|Generally
    |Especially|Esp|Particular|Applied|Used|Combined|Opposed|Opp|See|Cp|Same|Either|Both|Objective
    |Subjective|Physical|Psychologically|Ethical|Ethically|Fig|Lit|Trs|Intrs|Indef|Indefinite|Dependent|Copulative|Pali|Pāli|Sk
    |BSk|Vedic|Prk|Kern|Bdhgh|Dhpāla|Buddhaghosa|C|T|M|D|J|S|A(?=\.|\s[A-Z])|Quite|Not(?!\s[a-z])|All|Some|One\sof\sthe|When
    |Where|While
    |If|Since|After|His|Their|Its|What|Which|Who|Perhaps|Prob|Probably|Doubtful|Possibly|Seems|According|Concerning|Regarding
    |References|Passages|Explained|Translated|Trsl|Defined|Definition|Def|Quoted|Name(?!\sof)|Names)\b""", re.X)
VERBAL = re.compile(r"(?:The|A|An|That|To)\b.*\b(?:is|are|was|were|has|have|had|shows?|means|refers?|denotes?|occurs?|seems?|"
                    r"contains?|gives?|may|should|can|stands?)\b")
LEFTOVER = re.compile(r"[\s,;.()]*(?:(?:at|on|in|sq|sqq|ch|st|nd|rd|th|sg|pl|decl|pref|lit|fig|id|etc|cases?|forms?|meanings?|"
                      r"or|and|also|in general|the same|same|sim|do|ditto|resp|ff|foll|n|adj|adv|adverbially|as (?:n|noun|adj|"
                      r"adv|pp|subst|epithet|epithets)|with|of|by|for)[\s,;.()]*)+")
# "{-puñña} (adj.) one who has done good deeds", "{akkanta & akkamana} …"
PHRASE = re.compile(rf"""(?P<words>(?:\{{[^{{}}]+\}}|[˚-][{LETTER}'’]+(?:-[{LETTER}'’]+)*[˚-]?
    |[{LETTER}]+˚)(?:\s*(?:&|,|or|and)\s*(?:\{{[^{{}}]+\}}|[˚-][{LETTER}'’]+))*)
    (?P<label>(?:\s*(?:\((?:[^()]|\([^()]*\))*\)|\[[^\[\]]*\]|(?:adj|adv|nt|f|m|n|abstr|pp|pl|sg)\.))*)\s*[:=]?\s*(?P<meaning>.*)$""", re.X | re.S)
NOT_MEANING = re.compile(r"(?:and|or|&|is|are|was|see|cp|opp|which|whereas|also|etc|freq|frequently|only (?:neg|in)|imper|ref|"
                         r"to be (?:read|corr)|but)\b|[A-Z][a-z]+\s(?:reads|says|explains|proposes)")
# "with bowed head", "in front of", "as far as the waist" are meanings; "in cpd. {x}", "at REF", "with ref. to", "as in jānāti" are remarks
PLACED = re.compile(rf"""(?:in|at|with|as|for|under|where|if)\b(?:\s(?:the|a|an|one|two|three|its|his|foll\.|following|similar
    |certain|various|original|orig\.|usual))*[\s:]*(?:$|[{REF}{{‹"˚=—-]|(?<!\ba\s)\(|\d+(?:%|\s*$|\s(?:passages?|places?
    |instances?|cases?))|[^\s]*[āīūŋñṇṭḍḷṃâîûêô˚]
    |(?:abl|above|abstr|acc|adjs?|advs?|analogy|answer|aor|appl\w*|at|attr\w*|below|both|caus|combinations?|combns?|combined
    |comb|commentary|compar|comparisons?|composition|compounds?|contradistinction|contrast|correl\w*|cpds?|dat|def|defin\w*|dial
    |diff|different\sforms|dubitative|e\.\s?g|enclitic|enumerat\w*|Ep|epithets?|etc|exclam\w*|expl\w*|expressions?|fem|fig|foll
    |follows|form\w*|function|fut|general|gen|ger|grd|heading|id|if|in|Index|inf|instr|interrog\w*|itself|lists?
    |lit|loc|many\sother|meanings?|med|metaph\w*|metr\w*|names?|neg|next|nom|nouns?|nt|on|opp\w*|orig|pass\.|passages?|phrases?
    |pl|pos|pot|pp|ppr|prec|predicates?|pred|pref\w*|prep|pres|pron|pronoun|quot\w*|redupl\w*|ref\w*|regard|relation|repetition
    |same|senses?|sequence|series|set|sg|simil\w*|stanzas?|ster|stock|subst|superl|such|syn\w*|term|terms|that|these
    |this\s(?:sense|meaning|phrase|passage|case)|those|titles?|to|translation|trsl\w*|tt|var|variations|variants?|verbs?|verses?
    |voc|well\sas|whom|[b-z]|[A-Z]\S*)(?!\w)
    )""", re.X)


MORE_FORMS = re.compile(r"(?:(?:&|and|or|also)\s*)?\{[^{}]*\}(?:\s*(?:&|,|or|and)\s*\{[^{}]*\})*")


def _without_tail(text: str) -> str:
    """The text up to the remark that ends it. A bracket after which the definition goes on is no end: "to turn back (opp. gacchati), to flee"."""
    masked, index = list(text), 0
    while (start := next((at for at in range(index, len(text)) if text[at] in "(["), -1)) >= 0:
        end = closing_any(text, start)
        index = end if end > 0 else start + 1
        if end > 0 and re.match(r"[\s,;]*[a-z\"]", text[end:]):
            masked[start + 1:end - 1] = "·" * (end - start - 2)
    found = TAIL.search("".join(masked))
    return text[:found.start()] if found else text


def label_at_start(text: str) -> tuple[list[str], str, str]:
    """(tags, place, rest) of a definition that begins with "(nt.)", "adj. (-˚)" or "(lit.)"."""
    tags, place = [], ""
    while True:
        found = re.match(r"\(([^()]*)\)[:,]?\s*", text) or re.match(r"‹\(?([^‹›]*?)\)?›\s*", text) or re.match(
            r"((?:(?:adj|adv|nt|f|m|n|trs|intr|pp|indecl|interj|lit|interr|copulative|adversative|num|card|part|prep|pref|conj|"
            r"demonstr|pers|pron)\.\s*(?:&\s*)?)+):?\s*(?=\(|[a-z\"{])", text)
        if not found or not text[found.end():]:
            return tags, place, text
        inner = found.group(1).strip()
        classes = [KNOWN[inner]] if inner in KNOWN else word_classes(inner)
        if classes is None:
            return tags, place, text
        tags += [tag for tag in classes if tag and tag not in tags]
        place = place or ("-˚" if "-˚" in inner else "˚-" if "˚-" in inner else "")
        text = text[found.end():]


def read_phrase(text: str, known: Known) -> tuple[str, str, str]:
    """(Pali, label, meaning) of "{-puñña} (adj.) one who has done good deeds"."""
    found = PHRASE.match(text)
    if not found:
        return "", "", ""
    meaning = found["meaning"]
    if NOT_MEANING.match(meaning) or PLACED.match(meaning):
        meaning = ""
    meaning, _, _ = tidy(_without_tail(meaning), known)
    words = re.sub(r"\s+", " ", re.sub(r"[{}]", "", found["words"])).strip(" ,;.:")
    return words, found["label"].strip(), meaning if clean(meaning) else ""


# "— f. cārikā journey, wandering", "Caus. gilāpeti to make swallow": another word, though not in bold type
PLAIN = re.compile(rf"(?<=[—;.,({REF}]\s)((?:f|fem|Caus|Pass|Denom|Desid|Intens)\.(?:\sI{{1,2}}\.)?)\s([{LETTER}]{{3,}}[aiuāīūŋ])(?=[\s,;.:({REF}])")


def read_body(text: str, known: Known, heads: frozenset[str] = frozenset()) -> Body:
    """Sort what follows a heading; ``heads`` are the words of that heading."""
    out, sense = Body(), Sense()
    out.senses.append(sense)
    text = PLAIN.sub(r"\1 {\2}", ITALIC_LABEL.sub(r"\1", text))
    text = re.sub(r"^\s*(?:lit|orig)\.\s(?=[a-z\"(])", "", re.sub(rf"^[\s.:;,—{REF}-]+(?!˚)", "", text))
    for count, paragraph in enumerate(re.split(r"\s*¶\s*", text)):
        note = False
        compounds = bool(count and re.match(r"\{?[-˚(]|—\s*\{", paragraph))
        owner, counted = None, 0                             # the form whose meanings are being told, and its last sense number
        earlier = len(out.phrases)
        for item in statements(paragraph):
            note = bool(re.match("‹(?:Note|N\\. B)", item.text)) or note and item.lead == "." and not item.number
            if note:
                out.remarks.append(item.text)
                continue
            if compounds and item.lead == "—" and (bare := re.match(r"\{([^{}˚\s-]+)\}", item.text)) and not any(fold(head)[:3] in fold(bare.group(1)) for head in heads):
                item.text = "{-" + item.text[1:]             # the hyphen printed as a dash: "— {samaṇa}" for pacchā-samaṇa
            if owner and item.number in (f"{counted + 1}.", f"{'abcdefghi'[counted]}."):   # "Caus. {roceti}: 1. to be pleased REF. — 2. to choose REF"
                counted += 1
            else:
                owner = None
            if item.number and not owner:
                sense = Sense(item.number)
                out.senses.append(sense)
            form = False                                     # the piece before named a form: "aor. {asari} REF & {sari} REF"
            for index, (sign, piece) in enumerate(pieces(item.text)):
                if form and (more := MORE_FORMS.fullmatch(piece)) and not re.match(r"(?:f|nt|adj|abstr)\b", out.forms[-1].label):
                    out.forms[-1].words += [word for word in re.findall(r"\{([^{}]*)\}", more.group(0)) if word not in out.forms[-1].words]
                    continue
                before = len(out.forms)
                if index and len(text) > LONG and not re.match(r"\{|˚|-", piece) and not FORM.match(piece):
                    out.remarks.append(piece)            # in a long article these are examples and not meanings
                    continue
                own = Sense() if owner else sense
                _sort(piece, index, sign, item, count, own, out, known, compounds)
                form = len(out.forms) > before
                if form:
                    owner, counted = _owner(out, piece)
                elif owner and own.texts:                    # "Caus. {sāveti} to tell, announce REF; to play REF"
                    owner.meaning = "; ".join(filter(None, [owner.meaning, *(meaning for _, meaning in own.texts)]))
        plain = _unbracketed(paragraph)
        if not compounds:
            _passing(paragraph, plain, out, known)
        _explained(paragraph, plain, earlier, heads, out, known)
        if not compounds:
            _classed(paragraph, earlier, heads, out)
    out.senses = [one for one in out.senses if one.texts]
    return out


# "only in instr. {asmanā}", "to grant, admit, fut. {anudassati}": forms that are named within a sentence …
PASSING = re.compile(rf"(?<![\w.{{˚-])(?P<label>{FORMS})(?:also\s|usually\s|:|{REF}|\s)*(?P<word>\{{[^{{}}˚\s]+\}})", re.I)
# … but not "aor. of {vac}", "with inf. {carituŋ}", "Cp. BSk. pp. {x}"
NOT_OWN = re.compile(r"(?:\b(?:of|with|w|c|from|fr|for|to|than|like|see|cp|cf|opp|under|after|BSk|Sk|Prk|has|only)\b\.?|"
                     r"[=+<>])\s*(?:also\s|the\s|a\s|an\s|here\s)*$", re.I)
AND_FORM = re.compile(rf"[\s,{REF}]*(?:&|and|or|also)\s*(\{{[^{{}}˚\s]+\}})")


def _unbracketed(text: str) -> str:
    """The text up to its note, with a blank for every letter that stands in brackets."""
    text = text.split("‹Note")[0]
    plain = list(text)
    for index, char in enumerate(text):
        if char in "([" and plain[index] == char and 0 < (end := closing_any(text, index)):
            plain[index:end] = " " * (end - index)
    return "".join(plain)


def _passing(text: str, plain: str, out: Body, known: Known) -> None:
    given = {word for form in out.forms for word in form.words}
    placed = [(max(text.find("{" + form.words[0]), 0) if form.words else 0, form) for form in out.forms]
    for index in range(1, len(placed)):                      # a form that is not found in this paragraph stays behind the one before it
        placed[index] = (max(placed[index][0], placed[index - 1][0]), placed[index][1])
    for found in PASSING.finditer(plain):
        start, brace = found.start("label"), found.start("word")
        if NOT_OWN.search(plain[:start]) or found["word"].strip("{}") in given:
            continue
        piece = next((piece for _, piece in pieces(text[brace:])), "")
        words, remark, meaning = read_phrase(piece, known)
        words = re.split(r"\s*(?:&|,|\bor\b|\band\b)\s*", words) if words else [found["word"].strip("{}")]
        end = found.end("word")
        while more := AND_FORM.match(plain, end):
            words.append(more.group(1).strip("{}"))
            end = more.end()
        words = [word for word in dict.fromkeys(words) if word not in given]
        given |= set(words)
        lead = plain[:start].rstrip()[-1:]
        placed.append((start, Inflected(f"{found['label'].strip()} {remark}".strip(), words, meaning, lead if lead in ("—", ".") else "", passing=True)))
    out.forms = [form for _, form in sorted(placed, key=lambda one: one[0])]


# "a pit, a cavity: {akkhi˚} the socket of the eye": phrases and compounds explained within a sentence …
BOLD_WORDS = re.compile(BOLD)
# … but not the words that the authors compare or refer to: "fr. {x}", "in contrast to {x}" …
REFERRED = re.compile(r"""(?:\b(?:of|from|fr|than|like|see|cp|cf|opp|opposed|under|after|for|into|to|by|on|read|reads|reading
    |corr|expl|explained|defined|means|meaning|equals|same|syn|synonym|synonymous|contrasted
    |confused|connected|identical|instead|BSk|Sk|Prk|Vedic|Np|Npl|e\.\s?g|i\.\s?e)\b\.?|[=+<>])\s*(?:(?:also|as|the|a|an|here|in
    |under|to|with|by)\s)*$""", re.X | re.I)
# … nor what they say of a word: "{x} is found only in …", "{x} as opposed to …"
SAID = re.compile(r"""(?:almost|appearing|because|denot\w*|designat\w*|enumerated|formed|forms|interchanges?|mentioned|pre?s\.?$
    |reappears|represents?|shares?|shortened|since|still|tends?|throughout|translated|unless|occurs?|occurring|follow\w*|found
    |used|see|refers?|referring|belongs?|stands?|standing|expl\w*|according|probably|perhaps|possibly|prob|usually|often|always
    |only|also|has|have|had|is|are|was|were|does|do|did|being|been
    |may|might|must|should|would|could|can|cannot|gives?|given|means?|seems?|appears?|comes?|goes|said|says|appl\w*
    |correspond\w*|combin\w*|comb|together|contrasted|opposed|as(?!\s(?:if|it\sis|far|long|much|many)\b)|(?:at|in|on|by|with|for
    |from|to|after|before)\s(?:which|whom|it|this\s(?:cpd|connection)|old\sverses|meaning|poetry|second|all\scases)|of|and|or
    |but|when|where|which
    |who|what|whereas|while|than|then|thus|so|not|instead|e\.?\s?g|i\.?\s?e|etc|id|ib|ibid|cp|cf|q\.\s?v|v\.\s?l|viz|both|either
    |neither|resp|respectively|ending|reading|spelling|formula|phrase|here|there|this|that|these|those|its?|we|he
    |she|they|you|their|his|her|our|sqq?|pp?|foll|to\sbe\s(?:read|corrected|corr|taken|understood|distinguished|compared|derived
    |expl\w*|classed|judged)
    |the\s(?:same|latter|former|first|second|last|foll|meaning|reading|above|words?|term|phrase|formula|usual|following|passage
    |verb|root|prefix|stem|base|form|etym\w*|C|M))\b|[^\s"'(\w]""", re.X | re.I)


# "kusalaŋ {karoti} to do what is good", "metta-{cittaŋ}", "˚ŋ {deti}": the word before, though not in bold type
BEFORE = re.compile(rf"(?<![\w.˚-])(?:˚[{LETTER}]+|(?=[{LETTER}-]*[āīūŋñṇṭḍḷ-])[{LETTER}]+(?:-[{LETTER}]+)*)(?: |-)$")


def _explained(text: str, plain: str, earlier: int, heads: frozenset[str], out: Body, known: Known) -> None:
    given = {word for words, _, _ in out.phrases for word in (words, *re.split(r"\s*(?:&|,)\s*", words))} | {word for form in out.forms for word in form.words} | heads
    placed, last = [], 0
    for phrase in out.phrases[earlier:]:                     # a phrase that is not found stays behind the one before it
        last = max(last, text.find("{" + re.split(r"\s*(?:&|,|:)\s*", phrase[0])[0]))
        placed.append((last, phrase))
    for found in BOLD_WORDS.finditer(plain):
        words = re.split(r"\}\s*(?:&|,|or|and)\s*\{", found.group(0).strip("{}"))
        if REFERRED.search(plain[max(0, found.start() - 40):found.start()]) or given.issuperset(words):
            continue
        sentence = statements(text[found.start():found.start() + 700])
        phrase, label, meaning = read_phrase(next((piece for _, piece in pieces(sentence[0].text)), "") if sentence else "", known)
        if meaning and phrase not in given and not SAID.match(meaning) and (meaning[0].islower() or meaning[0] in "\"('"):
            given |= {phrase, *words}
            if (before := BEFORE.search(plain[:found.start()])) and phrase[0] not in "˚-":
                phrase = before.group(0) + phrase
            out.explained.add(phrase)
            placed.append((found.start(), (phrase, label, meaning)))
    out.phrases[earlier:] = [phrase for _, phrase in sorted(placed, key=lambda one: one[0])]


# "{hatthinī} (f.) a she-elephant", "{aggena} (instr.) in the beginning", "{˚ŋ} adv. with the wind", "{anaṇa} (adj.) free from debt" are forms, too
NOMINAL = re.compile(rf"\W*(?:(?:{CASES}|f|fem|nt|m|pl|sg|adv|adj|abstr|compar|superl|as|used|both|or|&)\b[\W]*)+")
ENDINGS = {"ŋ", "ā", "aŋ", "ena", "āya", "ato", "e", "ī", "ikā", "inī", "tā", "tta", "ttaŋ", "āni", "so"}


def _classed(text: str, earlier: int, heads: frozenset[str], out: Body) -> None:
    named = []
    for phrase in out.phrases[earlier:]:
        words, label, _ = phrase
        printed = [one for one in re.split(r"\s*&\s*", words)]
        if not label or not NOMINAL.fullmatch(label) or heads & set(printed) or any(re.search(r"[\s-]", one.strip("˚-")) for one in printed):
            continue
        class_of = " ".join(re.findall(r"[a-z]+", label)).replace("as adv", "adv").replace("used ", "")
        if any(re.fullmatch(f"(?:{fold(head)})?t?tan?", fold(printed[0].strip("˚-"))) for head in heads):       # khādita: "{khāditatta} (nt.) the fact of being eaten"
            class_of += " abstr"
        if all(_negated(one, heads) for one in printed):
            named.append((phrase, "neg. " + class_of, printed))
        elif class_of != "adj" and all(one.strip("˚-") in ENDINGS if one[0] in "˚-" else _inflects(one, heads) for one in printed):
            named.append((phrase, class_of, printed))
    if not named:
        return
    out.phrases[earlier:] = [one for one in out.phrases[earlier:] if one not in [phrase for phrase, _, _ in named]]
    placed, last = [], 0
    for form in out.forms:                                   # a form that is not found in this paragraph stays behind the one before it
        last = max(last, text.find("{" + form.words[0]) if form.words else 0)
        placed.append((last, form))
    placed += [(max(text.find("{" + words[0]), 0), Inflected(label, words, phrase[2], "—")) for phrase, label, words in named]
    out.forms = [form for _, form in sorted(placed, key=lambda one: one[0])]


def _negated(word: str, heads: frozenset[str]) -> bool:
    """"anaṇa" beside aṇa, "akkhama" beside khama."""
    word = fold(word)
    return any(word in ("a" + head, "a" + head[0] + head, "an" + head) for head in map(fold, heads))


def _inflects(word: str, heads: frozenset[str]) -> bool:
    """Whether a word has the stem of the headword and only another ending: hatthinī and hatthin, aggena and agga."""
    for head in heads:
        same = len(os.path.commonprefix([fold(word), fold(head)]))
        if same >= max(3, len(head) - 2) and len(word) - same <= 3:
            return True
    return False


VOICE = re.compile(r"\b(?:caus|pass|denom|desid|des|intens|neg)\b", re.I)


def _owner(out: Body, piece: str) -> tuple[Inflected | None, int]:
    """The form just read, if the meanings that follow are its own and not the headword's, and the sense number it has reached."""
    form = out.forms[-1]
    number = int(bool(re.search(r"\}[\s:]*(?:1\.|\(?[1a]\))\s", piece)))
    told = any(sense.texts for sense in out.senses)
    return (form, number) if told and (number or form.meaning or VOICE.search(form.label)) else (None, 0)


def _phrase(text: str, out: Body, known: Known) -> bool:
    words, label, meaning = read_phrase(text, known)
    if words and meaning:
        out.phrases.append((words, label, meaning))
    return bool(words and meaning)


def _sort(piece: str, index: int, sign: str, item: Statement, count: int, sense: Sense, out: Body, known: Known, compounds: bool) -> None:
    first = index == 0 and (item.number != "" or item.lead in ("", "—"))
    while first and piece[:1] in "([" and 0 < (end := closing_any(piece)) < len(piece) - 1 and re.match(r"\s*[a-z\"]", piece[end:]) and quotes(piece[1:end - 1], known):
        out.remarks.append(piece[:end])                  # "2. (cp. āvijjhati 3) going to, approach"
        piece = piece[end:].strip()
    tags, place, rest = label_at_start(piece)
    if (found := FORM.match(piece)) and piece[found.end():found.end() + 1] in ("{", "˚", ""):
        words, label, meaning = read_phrase(piece[found.end():], known)
        if words and compounds:                              # "-māṇavaka a young serpent; f. ˚ikā": a form of the compound
            out.remarks.append(piece)
            return
        if words:
            out.forms.append(Inflected((found.group(0) + label).strip(), re.split(r"\s*(?:&|,|\bor\b|\band\b)\s*", words), meaning, "" if index else item.lead))
            return
    if re.match(rf"\{{|˚[{LETTER}]|-[{LETTER}]", rest) or re.match(r"[a-z]\.\s*-", rest):
        if not _phrase(rest, out, known):
            out.remarks.append(piece)
        return
    bare = rest.lstrip("‹( ")
    capital = bare[:1].isupper() and not NAME.match(bare)
    if REMARK.match(rest) or not first and (LATER.match(rest) or bare[:1].isupper()) or capital and (FRAME.match(bare) or VERBAL.match(bare) or bool(out.senses[0].texts) and not item.number):
        out.remarks.append(piece)
        _inside(piece, out, known)
        return
    if count and not item.number:
        out.remarks.append(piece)
        return
    context = ""
    if first and re.match(rf"\(?(?:{ADVERB}|in|as|found|used)\b", rest) and (found := CONTEXT.match(rest)) and len(found["how"]) < 90 and not re.search(r"\bnot\b", found["how"]):
        context, rest = re.sub(r"[{}]", "", found["words"]), found["meaning"]
        out.remarks.append(found["how"] + found["words"] + found["label"])
    body = _without_tail(rest).strip(" ,;.")
    if len(body) < len(rest.strip(" ,;.")):
        tail = rest[len(body):].strip(" ,;.")
        out.remarks.append(tail)
        _inside(tail, out, known)
        body = re.sub(r"[\s,]+(?:only|mostly|usually|often|also|esp\.|especially|generally|always|and|or|with|in|as|at|of|for|the)$", "", body)
    body = re.sub(r"[\s,;(]*(?:\b(?:is|are|as|all|which)\s)*\b(?:enumerated|given|discussed|mentioned|described|quoted|"
                  r"distinguished|found|defined|detailed)(?:\s(?:at|in|under|on|as))?$", "", body)
    if LEFTOVER.fullmatch(body):
        out.remarks.append(body)
        return
    meaning, grammar, dropped = tidy(body, known)
    out.remarks += dropped
    sense.grammar += [one for one in grammar if one not in sense.grammar]
    if place and place not in sense.grammar:
        sense.grammar.append(place)
    sense.tags += [tag for tag in tags if tag not in sense.tags]
    if clean(meaning):
        sense.texts.append((context, meaning))
    elif not _phrase(body, out, known) and meaning:
        out.remarks.append(meaning)


INSIDE = re.compile(r"\b(?:in|as|with)\s(?:the\s|foll\.\s|stock\s|ster\.\s|id\.\s)*(?:phrases?|cpds?\.?|combinations?|comb\.|"
                    r"combined|formula|sequence|instr\.|loc\.|abl\.|acc\.|expressions?)?\s*(?=\{|[˚])")


def _inside(remark: str, out: Body, known: Known) -> None:
    """The phrases that a remark explains: "in phrase {iriyaŋ kappeti} to wander about"."""
    for found in INSIDE.finditer(remark):
        _phrase(remark[found.end():], out, known)
