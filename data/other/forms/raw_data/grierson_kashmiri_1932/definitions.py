"""The meaning in the text that follows a lemma, apart from references, examples and remarks."""
from __future__ import annotations

import re
import unicodedata as ud
from dataclasses import dataclass, field

from grammar import LABEL
from nagari import by_rule
from source import matching

# --------------------------------------------------------------------- cited works and places in them

PLACE = r"(?:\d[\d\-]*|[ivxlcIVX]+\b)(?:,?\s*(?:(?:and )?\d[\d\-]*|[ivxlcIVX]+\b|ff?\.|etc\.))*"
CITED = (r"(?:R\.\s?T\.\s?Tr|LV|B\.\s?Gr|D|El|Gr\.\s?Gr|Gr\.\s?M|H|I\.\s?K|K\.\s?Pr|K\.|K|L\.\s?V|L|Rām(?:\.\s?P)?|RT(?:\.\s?Tr)?|"
         r"Śiv|W|YZ|Gr|Ram|Siv|H\.\s?K|Skt|Hindī|Hindōstānī|Prs|Ar)\.?")

COMMENT = r"\s*\((?:sg|pl|[mf]|voc|id|an|inan|spelt|adj|adv|with|nom|acc|dat|ag|abl|gen|_|‹)[^()]*\)"           # Śiv. 158 (voc.), 1216 (voc.)
NOTED = r"(?:(?:only|once|noted|used|occurring|found|as|e\.g\.),? )*in"              # noted only in, as in, e.g. in
CITATION = re.compile(rf"(?:(?:^|,? ){NOTED}(?= ))?[,;]?\s*(?:\bcf\.\s*)?(?<![\w.]){CITED}\s*{PLACE}(?:{COMMENT}(?:,\s*{PLACE})?)*(?:\s*_[^_]*_)?")


def drop_citations(text: str) -> str:
    """Take out the cited works with what leads to them: ``a rope (only noted in L.V. 107)``."""
    return CITATION.sub(lambda m: ", used" if "used" in m[0] and re.match(r" (?:to|as|by|of)\b", text[m.end():]) else "", text)


def is_reference(inner: str) -> bool:
    """A bracket holding nothing but cited works, places in them and the spellings found there."""
    if re.fullmatch(rf"\s*(?:the )?_[^_]*_(?: \w+)? of {CITED}\s*{PLACE}\W*", inner):            # (the _jall_ of L. 146)
        return True
    rest = re.sub(r"_[^_]*_|\{[^}]*\}|⟨[^⟩]*⟩", " ", inner)
    if re.match(rf"\s*(?:esp\. |also |so |e\.g\. )?{CITED}(?=[\s,;:]|$)", rest) and ("." in rest[:8] or rest.startswith("El,")):
        return True
    if re.match(r"\s*(?:cf\.|[Ss]ee|=|i\.\s?q\.|opp\. to|s\.\s?v\.|q\.\s?v\.|qq\.\s?v\.)", rest):
        return True
    rest = re.sub(r"‹[^›]*›", " ", rest)
    named = re.search(rf"(?<!\w){CITED}(?!\w)", rest) or re.search(r"\bpp?\.\s?\d|\bll?\.\s?\d", rest)
    rest = re.sub(rf"(?<!\w){CITED}(?!\w)", " ", rest)
    rest = re.sub(r"\b(?:etc|ff?|pp?|ll?|notes?|passim|and|sic|ib|id|vv?|n|bis|ter|or|cf|see|[ivxlc]+|s\.\s?vv?|ab|bel|[abc]|so|in)\b\.?", " ", rest)
    return bool(named) and not re.search(r"[^\W\d_]", rest)


# ----------------------------------------------------------------------------- definitions

CASES = r"(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)"

SHORT = re.compile(
    r"(?:^|[\s(‹_'\"])(?:N|N\.\s?P|St|Mt|Mr|Dr|No|Sir|e\.g|i\.e|cf|Cf|viz|esp|genl|gen|usu|lit|met|fig|spec|tech|incorr|opp|corr|obsc|imperat|"
    r"Skt|Prs|Ar|Hind|H|Ksh|Eng|Pers|Pkt|Mus|Hin|syn|foll|prob|poss|u\.w|vbs?|o\.\s?of\s?s|sq|sg|pl|nom|acc|dat|ag|abl|voc|"
    r"loc|instr|obl|m|f|n|adj|adv|subst|conj|inf|part|pron|interj|emph|suff|p|pp|l|ll|col|s\.\s?v|s\.\s?vv|i\.\s?q|c\.\s?g|n\.\s?ag|"
    r"El|K|W|L|D|B|Gr|Gr\.\s?Gr|Gr\.\s?M|K\.\s?Pr|L\.\s?V|Śiv|Rām|Ram|RT|YZ|vol|chap|ch|ed|spp?|var|c|a|b|ft|in|lb|oz|Rs|as|Co|Bot|Zool|"
    r"v|[A-Z])\.$")
TARGET = r"(?:-{0,2}\s*‹[^›]+›(?:\s*-{0,2}\{[^}]*\})?)"
CROSS = re.compile(
    r"(?P<how>\b[Cc]f\b\.?(?: also)?|(?<![\w.])v\.(?= ?‹)|\b[Ss]ee(?: also)?(?: under| s\.\s?v\.)?|\b[Ii]\.\s?q\.|\b[Tt]he same as|(?<!\w)=|\bs\.\s?vv?\.|\bopp\. (?:to|of))\s*"
    rf"(?P<rest>(?:the (?:preceding|next|foregoing|following),? ?(?:and )?|(?:(?:{TARGET}(?:,? (?:above|below)\b)?|ab\b\.?|bel\b\.?|qq?\.\s?v\b\.?|s\.\s?vv?\.|"
    r"pp?\. ?\d+ ?_? ?[ab]?,?_?|col\. ?_?[ab],?_?|ll?\. ?[\d\-, ]+(?:ff?\.)?|and|or|also|under|[,&]|\d+)\s*)+))")
BESIDE = r"the (?:preceding|foregoing|following|next)\b"
# what a word is to another one: ``sg. dat. of ‹x›``, ``an old form of ‹x›``, ``poet. for ‹x›``
KIND = (r"(?:m\.\s?c\.|[mfn]\.|fem\.|masc\.|c\.\s?g\.|(?:in)?an\.|sg\.|pl\.|sing\.|plur\.|"
        r"(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\.(?:-(?:dat|acc|abl|ag)\.)?|[123](?:st|nd|rd|\.)?|pers\.|p\.\s?p\.|part\.|perf\.|past|"
        r"pres\.|fut\.|freq\.|conj\.|pass\.|impers\.|ord\.|card\.|benedictive|cond\.|aor\.|impve\.|pol\.|polite|inf\.|n\.\s?ag\.|abs\. n(?:\.|oun)|"
        r"caus(?:al|ative|\.)|dim(?:inutive|in\.|\.)|emph(?:atic|\.)|indef\.|poet(?:ical|ic|\.)|vill\.|village|vulg(?:ar|\.)|wom\.|"
        r"old(?:er)?|obs\.|rare|contracted|shortened|lengthened|learned|corrupt(?:ed|ion)?|incorr?(?:\.|ect)|contr\.|irreg\.|multiplicative|"
        r"Kāshmīrī|Skt\.|Persian|regular|usual|by-form|forms?|spellings?|contraction|variant|variation|oblique|alternative|reduplicated|"
        r"plural|singular|dative|genitive|ablative|vocative|nominative)")
RELATION = re.compile(
    rf"\(?\s*(?:(?:properly|prop\.|perhaps|apparently|prob\.|probably|really|as),? )?(?:(?:an?|the|one of the|another|other) )?"
    rf"(?P<what>(?:(?:{KIND})(?:,| and| or)?\s*)+(?:of|for)|(?<![^\s(,])for(?!\s+the\b))\s+"
    rf"(?P<target>{TARGET.replace('[^›]+', '[^›]*[^›\\W\\d_][^›]*')}(?:(?:,? and |,? or |, ){TARGET})*|{BESIDE})(?P<tail>,?\s*(?:(?:qq?\.\s?v|ab|bel)\.,?\s*)*\)?)")
ONLY_RELATED = re.compile(rf"\W*(?:(?:also|an?|the|prop\.) )*(?:(?:{KIND})[, ]*)+(?:of|for) (?:{TARGET}(?:, | and | or )?)+\W*")
POINTER = re.compile(
    rf"[,;]?\s*(?:(?:as|see|which see|and see|described|for (?:which|this|details|an account of which),? see)\s+)?(?:(?:in|under|s\.\s?v\.)\s+)?(?:the compound\s+)?"
    rf"(?:{TARGET}[,;]?\s*(?:s\.\s?v\.\s*{TARGET},?\s*)?)?(?:\bpp?\.\s?\d+,? ?(?:col\. )?_? ?[ab]?,?_?|\bcol\. ?_?[ab],?_?)"
    r"(?:,?\s*ll?\.\s?\d[\d,\- ]*(?:ff?\.)?)?(?:,?\s*qq?\.\s?v\.)?")
ILLUSTRATION = re.compile(
    rf"(?:(?:e\.g\.|as in|as|hence|thus|so|similarly|also|and|whence|esp\.|met\.),?\s*)*{TARGET}\s*,?\s*(?!qq?\.\s?v|bel\b|ab\b|p\.|s\.\s?v(?!\. an? )|and\b|or\b|is\b|being\b)[^\W\d_(].*",
    re.S)
AT_END = [
    (r"\bN\.\s?P\.,? (?:N\.|name) of\b|\bN\. of\b", "name of"), (r"\bN\.\s?P\.(?= [A-ZĀĪŪŚṢ])", "proper name,"), (r"\bN\.\s?P\.?(?!\w)", "proper name"), (r"\bo\. of s\.", "out of sight"), (r"\bu\.w\.\s?vbs\.", "used with verbs"),
    (r"\bu\.\s?w\.\s?(?=(?:a )?vbs?\.)", "used with "), (r"\bu\.w\.", "used with"), (r"\bvbs\.", "verbs"), (r"\bvb\.", "verb"),
    (r"\ba proper N\.", "a proper name"), (r"\bthe N\.(?= used\b)", "the name"), (r"\bgenl(?:\.|$)", "generally"), (r"(?<=; )gen\. (?=an? )", "generally "), (r"(?<=\b(?:or) )met$|(?<=\band )met$", "metaphorically"), (r"\busu\.", "usually"), (r"\besp\.", "especially"),
    (r"\bmet\.", "metaphorically"), (r"\bmeton\.", "by metonymy"), (r"\blit\.", "literally"),
    (r"\(inan\.\)", "(inanimate)"), (r"\(an\.\)", "(animate)"), (r"\(an\. and inan\.\)", "(animate and inanimate)"),
    (r"\bprim\. suff\.", "primary suffix"), (r"\bsec\. suff\.", "secondary suffix"), (r"\bpres\. part\.", "present participle"),
    (r"\baccording to El\.", "according to Elmslie"), (r",? ?(?:\bin )?\b(?:El|Gr\.\s?M|Gr\.\s?Gr)\.(?: \([mf]\.\))?(?=\))", ""), (r"\bi\.\s?q\.(?= \S)", "the same as"),
    (r"\bused (?:--?)?˚(?:--?)?", "used at the end of compounds"), (r"--?˚", "at the end of compounds"), (r"˚--?(?: in compounds\b)?", "at the beginning of compounds"),
    (r"^as ab\.? but ", "but "), (r",?(?: used)? as (?:ab|bel)\.?(?=$|[;)])", ""), (r"\bab(?:\.(?=\W|$)|$)", "above"), (r"\bbel(?:\.(?=\W|$)|$)", "below"),
    (r"\btranslated (?:by |as )?(?='[^']+')", ""), (r"^'([^']+)'$", r"\1"),
    (r"\bw(?:ith|\.) ref\.(?= to\b)", "with reference"), (r"\bKsh\.", "Kāshmīrī"), (r"\bSk[tr]\.", "Sanskrit"), (r"\bpostpos\.", "postposition"),
    (r"\bin sense of acc\.?(?=$|[;)])", "in the sense of the accusative"), (r"\bsuff\.", "suffix"), (r"\bpleon\.", "pleonastic"), (r"\bconjnct\.", "conjunction"), (r"\bobl\.(?= (?:form|case)\b)", "oblique"),
]

# ``reaping used --˚``, ``used --˚ a dish``: written out, the remark needs the commas that the sign did without
NO_COMMA_BEFORE = re.compile(r"(?<=[\w)])(?<!generally)(?<!only)(?<!often)(?<!mostly)(?<!usually)(?<!sometimes)(?<!frequently)(?<!when)(?<!are)(?<!is)(?<!sense)"
                             r" (?=used at the end of compounds)")
NO_COMMA_AFTER = re.compile(r"(?<=used at the end of compounds) "
                            r"(?!(?:to|as|in|with|of|for|by|after|and|or|like|metaphorically|when|only|especially|where|is|before)\b)(?=\w)")


def related_word(match: re.Match) -> tuple[str, str]:
    """``("sg. dat. of", "akh")`` from a match of RELATION; ``the preceding`` where no word is named."""
    words = re.findall(r"‹([^›]+)›", match["target"])
    return match["what"], words[0] if words else match["target"]


def plain(text: str) -> str:
    """Definition text without the marks of the page's type."""
    text = re.sub(r"‹([^›]*)›", lambda m: COPIED.sub(last_raised, m[1]), text)
    text = re.sub(r"[‹›_¶]", "", text).replace("ī˜", "ī̃").replace("ĕ˜", "ĕ̃").replace("Ӕ", "Æ")      # typed as a Cyrillic letter
    return re.sub(r"\s+", " ", text).strip()


# the last raised vowel of a word typed like its first one, in words quoted without their Nāgarī: ‹sọ̆ngᵒlᵒ›
COPIED = re.compile(r"[^\s\-,;]*?([ᵃᵉᵒᵘ][\u0300-\u036f]*)[^\s\-,;]*?(?P<last>\1)(?![\u0300-\u036f\w])")


def last_raised(match: re.Match) -> str:
    word = ud.normalize("NFD", match[0])
    spot = [m.start() for m in re.finditer("[ᵃᵉⁱᵒᵘ]", word)][-1]
    return ud.normalize("NFC", word[:spot]) + (by_rule(word, spot, {}, 0) or match["last"])


SENTENCE_IN_BRACKET = re.compile(r"\.\]\0 [A-ZĀĪŚṢ]")       # […; YZ. 397.] In K.Pr. 82, …


ONLY_NAMED = re.compile(rf"\s*(?:e\.g\. )?(?:cf\. )?{TARGET},?\s*(?:s\.\s?vv?\..*)?|\s*(?:so |and |also )?{TARGET}(?: alone)?, [a-z].*")       # (e.g. cf. ‹x›; ‹y-l.›, vegetable stalks; ‹z›, s.v. ‹w›)


def drop_references(text: str) -> str:
    """Take out brackets that only cite works or point to other articles."""
    out, position, dropped = [], 0, -1
    while position < len(text):
        if text[position] in "([":
            opening, closing = text[position], ")" if text[position] == "(" else "]"
            end = matching(text, position)
            if end > 0:
                inner = text[position + 1:end - 1]
                spelling = re.fullmatch(r"\s*_[^_A-Z][^_]*_\s*", inner)       # 1757, 1758, (_yimiy_) 356
                if is_reference(inner) or re.fullmatch(r"\s*_(?:passim|sic|id\.|v\.\s?l\.|[mf]\.)_\s*", inner) \
                        or (spelling and (dropped == len("".join(out).rstrip()) or re.search(r"[\d,;.]\s*$", "".join(out)))):
                    while out and out[-1] == " ":
                        out.pop()
                    dropped = len("".join(out).rstrip())
                else:
                    inner = drop_references(inner)
                    inner = drop_citations(inner)
                    inner = re.sub(r"\s+", " ", POINTER.sub(" ", re.sub(r",? for which,? see\b.*$", "", inner)))
                    inner = "; ".join(re.sub(r",? \(?cf\. .*", "", c).strip() for c in inner.split(";")
                                      if not ONLY_NAMED.fullmatch(c) and not re.match(r"\s*(?:\?\s*)?(?:for [^;]{0,80}?,? )?(?:cf\.|see\b|i\.\s?q\.)", c) and not re.search(r"\bgend\.|\bsee\s*$", c))
                    inner = re.sub(r"^e\.g\.; ", "e.g. ", re.sub(r"^[\s,;.]+|[\s,;]+$", "", inner))
                    out.append(opening + inner + closing if re.search(r"\w", inner) else "")
                if SENTENCE_IN_BRACKET.search(text[:end] + "\0" + text[end:]):
                    out.append(".")
                position = end
                continue
        out.append(text[position])
        position += 1
    return "".join(out)


def balance(text: str) -> str:
    """Close a bracket that the text leaves open, and drop one that was never opened.

    Nearly every time the text has ``(cf. ‹x›, p. 5 (K.Pr. 7).`` for ``(cf. ‹x›, p. 5) (K.Pr. 7).``
    """
    pair, stack, unclosed, never_opened = {")": "(", "]": "["}, [], [], []
    for position, char in enumerate(text):
        if char in "([":
            stack.append(position)
        elif char in ")]":
            if not any(text[p] == pair[char] for p in stack):
                never_opened.append(position)
                continue
            while text[stack[-1]] != pair[char]:
                unclosed.append(stack.pop())
            stack.pop()
    if not (stack or unclosed or never_opened):
        return text
    put = {position: "" for position in never_opened}
    for start in unclosed + stack:
        ends = [m.start() for m in re.finditer(r"\.(?=\s+[A-ZĀĪŪṚŚṢṬḌ¶]|\s*$)", text) if m.start() > start and not SHORT.search(text[start:m.end()])]
        inner = text.find("(", start + 1)
        stop = min([*ends[:1], *([inner] if inner > 0 else []), len(text)])
        while stop > start + 1 and text[stop - 1] == " ":
            stop -= 1
        put[stop - 1] = text[stop - 1] + (")" if text[start] == "(" else "]")
    return "".join(put.get(position, char) for position, char in enumerate(text))


# A square bracket that speaks about the word: its paradigm, its gender, what others say of it
ASIDE = re.compile(r"\s*(?:[A-ZĀĪŪṚŚṢṬḌ]\S* \S+ \S+ |(?:sg|pl)\. nom\.|in (?:declension|fut\.|the (?:past|fut|sing|pl))|these are\b)")


def drop_asides(text: str, found: list[str]) -> str:
    """Take square brackets that are no part of the meaning out of the definition."""
    out, position = [], 0
    while (start := text.find("[", position)) >= 0:
        end = matching(text, start)
        if end < 0:
            break
        aside = ASIDE.match(text[start + 1:end - 1])
        out.append(text[position:start] if aside else text[position:end])
        if aside:
            found.append(plain(re.sub(r"\s*-{0,2}\{[^}]*\}", "", text[start + 1:end - 1])))
            if SENTENCE_IN_BRACKET.search(text[:end] + "\0" + text[end:]):
                out.append(".")
        position = end
    return "".join(out) + text[position:]


def sentences(text: str) -> list[str]:
    out, start, depth = [], 0, 0
    for position, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif char == "¶" and text[start:position].rstrip(" _").endswith("."):       # a new paragraph, not a new group of senses
            out.append(text[start:position].strip())
            start, depth = position, 0
        elif char in ".?!" and depth == 0:
            after = text[position + 1:]
            if after.startswith("_"):
                after = after[1:]
            if after and not re.match(r"['’\"”]?\s+[-?A-ZĀĪŪṚŚṢṬḌÉ‹'‘(_¶]|\s*$", after):
                continue
            if char == "." and re.search(r"\betc$", text[start:position]) and re.match(r" \([a-z]", after):          # to form the design, etc. (of)
                continue
            short = SHORT.search(text[start:position + 1])
            if char == "." and short and after.strip() and not (short[0].endswith("s.v.") and re.match(r" (?:The|This|These|It|See|In|Cf)\b", after)):
                continue
            stop = position + 1 + (text[position + 1:position + 2] in ("'", "’", '"', "”"))        # "how do you do?" Cf. ‹x›
            out.append(text[start:stop].strip())
            start = stop
    if text[start:].strip():
        out.append(text[start:].strip())
    return [s for s in out if re.search(r"\w", s)]


def split_level(text: str, mark: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for position, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif char == mark and depth == 0:
            parts.append(text[start:position])
            start = position + 1
    return parts + [text[start:]]


# A bracket that speaks about the word instead of its meaning.
REMARK = re.compile(
    r"\s*(?:only (?:m|f|pl|sg|El)\b.*|(?:rarely|usually|rare) (?:sg|pl)\..*|with (?:the )?indef\. art\..*|m\.\s?c\.(?: for)?\W*|[mf]\. and [mf]\."
    r"|(?:sg|pl)\. (?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\b.*|(?:with (?:the )?)?suff\..*|(?:usually |generally |often )?[Gg]overning\b.*"
    r"|(?:[Tt]his|the|these) (?:(?:word|verb|form|causal|fem|masc|above)\b|(?:f|m|pl|sg)\.).*|This .*|for the (?:gen|dat|abl|ag|pl|sg)\. of this word\b.*"
    r"|as the (?:first|last|second) member of\b.*|as if from\b.*|of ‹.*|(?:for\b)?\W*with conflation with\b.*|sometimes\b.*\bspelt\b.*"
    r"|(?:(?:often|sometimes|usually|generally|also),? )?(?:especially |esp\. )?in the (?:Persian|Roman|Nāgarī|Śāradā) character.*"
    r"|(?:an?|the) (?:direct(?:ly)? )?(?:word |term |expression |verb |form )?(?:borrowed|corruption|Skt|Sanskrit|Persian|Hindī|Urdū|Arabic)\b.*"
    r"|connected with ‹.*|(?:directly )?borrowed\b.*|h(?:is|er) (?:wife|husband)(?: is\b|,| ‹).*|a female \S+ is\b.*|(?:by|among) [Pp]a[nṇ][dḍ]its.*"
    r"|(?:also|often|usually|generally|genl\.|usu\.|sometimes|frequently|occasionally|incorrectly|less correctly|properly|better|or|commonly) "
    r"(?:(?:in|only|by [^()]*) )?(?:written|spelt|pronounced|pl\.|fem\.|masc\.|in (?:the )?(?:pl|sg)|used in (?:the )?(?:pl|sg)).*"
    r"|(?:but )?(?:also|often|usually|generally|sometimes|frequently|occasionally) (?:[a-z]+ )?(?:‹|written|spelt|pronounced|[mf]\.).*|(?:qy|query)\b.*"
    r"|(?:only |generally |usually )?used (?:only )?in (?:the )?(?:pl|sg)\..*|when used (?:as|alone)\b.*|as (?:subst|pron)\..*"
    r"|(?:only |chiefly )?noted (?:only )?in\b.*|(?:for|also) (?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\.,?|(?:some|often|usual)\w* [mf]\.,?(?:\W*see\b.*)?|spelt\b.*|so explained\b.*|reported as\b.*|fut\. used\b.*|N\.\s?B\..*"
    r"|(?:(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl|sg|pl|[mf]|(?:in)?an)\.[,\s]*){2,}|vb\. (?:in)?tr(?:ans)?\."
    r"|(?:[Ii]n )?the (?:Roman|Persian|Nāgarī|Śāradā) character\b.*|[Ii]n the (?:Roman|Persian|Nāgarī|Śāradā)\b.*|so translated\b.*"
    r"|perhaps, in this (?:meaning|sense)\b.*|(?:it|he|she|this|these|they|here)(?:self)? (?:is|are|was|has|means)(?: here)? (?:used|spelt|written|properly|really|the same|another)\b.*"
    r"|in (?:some |the |an? )?(?:comps?\.?|compounds?|modern|old)\b.*|although\b.*|declined like\b.*|corruption\b.*|in this (?:sense|meaning)\b.*|\??\s*(?:spelling|gend)\b.*"
    r"|(?:(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl|sg|pl|inf|impve|fut|pres|past|p\.\s?p|[mf]|(?:in)?an)\.(?: [123]\b)?,?\s*)+-{0,2}\s*‹.*|inf\. or verbal noun\b.*"
    r"|(?:rarely |usually |mostly |chiefly |also )?(?:as (?:an? )?)?(?:pron|adj|adv|subst|postpos)\.(?: adj\.)?|as pronoun|in (?:El|W|L|K|H|Gr\.\s?M|Śiv|Rām)\b.*"
    r"|as\. subst\..*|(?:and|or),? (?:as (?:an? )?|according to )[^()]*\b(?:an|[mf]|adj|adv|subst)\..*|we should expect\b.*|the use of ‹.*|for which$"
    r"|in\W*(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\. .*|for other compounds\b.*|so reported.*|_?sic_?\b.*|see\W*$|(?:for|see|see under) ?(?:\d|‹).*|q\.\s?v\..*"
    r"|(?:[Ff]or|or|and|cf\.|i\.e\.|as in|e\.g\.|as|in|opp\. to|opposed to|contrasted with|distinguished from|not|properly|also|esp\. in|as in the phrase) ‹.*"
    r"|-{0,2}\s*‹[^›]*›(?:\s*(?:,|is\b|means\b|for\b|being\b|=)|\s*$).*|according to (?:some|El|Gr|K|W|H|native|the)\b.*"
    r"|-{0,2}\s*‹[^›]*› with (?:the )?(?:emph|suff|indef)\b.*|note (?:that |the )?\b.*|an? comp(?:\.|ound)\b.*|for short\b.*|(?:Pers|Prs|Ar)\.\s*"
    r"|the gender is\b.*|according to (?:IK|I\.\s?K|L|RT)\b.*|\?\s*an? mistake\b.*|(?:probably |perhaps |apparently )?(?:a jingle of|the same word as) ‹.*"
    r"|this is an? \S+ word\b.*|\?\s*,? where the meaning\b.*"
    r"|(?:compounded of|derived from|formed from|corrupted?|cor\. from|for (?:the )?(?:Skt|Sanskrit|Prs|Persian|Ar|Arabic)\b|from (?:Skt|Sanskrit|Persian|Hindī|Prs|Ar|the English|English))\b.*)", re.S)
ORIGIN = re.compile(r"^this is an? \w+ word\b|^\W*[Cc]f\. (?:the )?(?:Skt|Sanskrit|Hindī|Hindōstānī|Panjābī|Prs|Persian|Ar|Arabic|Pkt)\b|^for (?:the )?(?:Skt|Sanskrit|Prs|Persian|Ar|Arabic)\b|\b(?:borrowed|corrupt(?:ed|ion)|cor\. from|derived from (?!the past\b)|compounded of|from (?:Skt|Sanskrit|Persian|Hindī|Prs|Ar|the English|English))\b")
# ``as in ‹x›, …``: the phrase itself stays in the audit
SPOKEN_OF = (r"(?:(?:such |the |this )?(?:following |foregoing )?(?:phrases?|compounds?|expressions?|idioms?|words?|sentences?)(?: (?:such as|like|as))?|such|like|as|the (?:preceding|following))")
EXAMPLE = re.compile(
    rf",?\s*(?:(?:\bas(?: for example| e\.g\.)?,? in|\bas, e\.g\.|\be\.g\.|, ?as|[.,;]? ?\b[Tt]hus|, ?so"
    rf"|\b(?:(?:usually|esp\.|only|generally|chiefly|commonly|mostly|frequently|also|often) )*(?:(?:used|noted|found|occurs)(?: (?:met\.|only|chiefly|mostly|esp\.))* )?in),?\s*"
    rf"(?:{SPOKEN_OF}[,:]?\s*(?:-{{1,2}}\s*)?)*)-{{0,2}}\s*‹.*$", re.S)
# ``a tooth, used in the following``: the phrases come after it as lemmas of their own
ANNOUNCES = re.compile(
    rf"(?:,? (?:(?:as|used|noted|found|occurs|only|chiefly|mostly|also|esp\.) )*in,? {SPOKEN_OF}|(?:,| used| noted| as)(?: (?:only|chiefly|mostly))? in)(?:,? {SPOKEN_OF})*[\s,:.-]*$")


def drop_examples(text: str) -> str:
    """Cut each level of brackets at the first example phrase in it."""
    groups: list[str] = []
    out, position = [], 0
    while position < len(text):
        end = matching(text, position) if text[position] in "([" else -1
        if end > 0:
            inner = drop_examples(text[position + 1:end - 1])
            out.append(f"\0{len(groups)}\0")
            groups.append(text[position] + inner + text[end - 1] if re.search(r"\w", inner) else "")
            position = end
        else:
            out.append(text[position])
            position += 1
    return re.sub(r"\0(\d+)\0", lambda m: groups[int(m[1])], EXAMPLE.sub("", "".join(out)))


SAME = "{id}"                                        # stands in a gloss for the meaning of the lemma just before
NOT_A_DEFINITION = re.compile("|".join([
    r"(?:Th(?:is|e|ese|ose)|All|An?|Its|In)(?: the)? (?:(?:following|first|second|last|modern|usual|regular|causal|peculiar|above|alternative|same|correct|proper|"
    r"Kāshmīrī|Hindū|Musalmān|Skt\.|Ksh\.|old) )*(?:word|verb|vowel|letter|mātrā|forms?|f\.|pl\.|sg\.|dem\.|compounds?|phrases?|spelling|member|language|sense|meaning|"
    r"causal|caus\.|conjugation|declension|derivation|name '|following|examples?|instances?|references?|quotations?)\b",
    r"(?:This|These|Those|It|They|He|She) (?:(?:also|often|usually|sometimes) )?(?:is|are|was|were|has|have|takes|occurs|may|can|must|should|governs?)\b",
    r"(?:Many|Most|Some|Other|Several|English|Kāshmīrī|Persian|Hindī) (?:\w+ )?(?:writers|authors|authorities|people|dictionaries)\b",
    r"the word is (?:masc|fem)\b|Apparently translated\b|In the (?:past|pres|fut|sing|plur|sg|pl)\w*\.?(?: tense)?\b|Another meaning of|(?:of )?which (?:it )?is (?:the|prob|perhaps|apparently)|(?:probably |perhaps )?another spelling\b|In [^.]{0,40}\bthis word\b",
    r"(?:(?:is|are|but|apparently|commonly|chiefly|mostly|only|also|often|usually|generally|very|esp\.|especially) )*(?:only |mostly |chiefly |apparently )*"
    r"(?:noted|occurs|found|quoted)(?: (?:only|chiefly|mostly|once))?\W*(?:$|(?:in|by|with|as)\b)",
    r"(?:(?:is|are|but|apparently|commonly|chiefly|mostly|only|also|often|usually|generally|very) )*used(?: (?:only|chiefly|mostly|apparently|esp\.|especially))* "
    r"(?:in|with|for) (?:the )?(?:following|proper names|fem|masc|feminine|masculine|sg|pl|singular|plural|nom|acc|dat|ag|abl|gen|voc|loc|instr|obl|compounds?|phrases?|poetry(?! as))\b[^;,]*$",
    r"(?:is|are) (?:(?:also|properly|usually|very|often|commonly|generally|only|chiefly|sometimes|always|frequently|occasionally) )*(?:used|written|spelt|pronounced|the|a|an|employed)\b",
    r"(?:also|often|usually|sometimes) (?:written|spelt|in|as|voc|fem|pl)\b|has (?:here )?‹|(?:pl|sg)\. with emph\b",
    r"(?:and )?(?:frequently|often) in the Persian character\b|used as an? (?:adj|adv|subst|interj)\.? its\b|At end of|After|Under|Add\b|Hence\b|For (?:the )?(?:words|other|further|most|compounds|an?|details)\b|a verb found only\b",
    r"to be distinguished from\b|for such words as\b|\? meaning\b|(?:(?:only|sometimes|often|usually|generally|also|chiefly|mostly) )*used at the (?:end|beginning) of compounds\W*$|[Ii]n, \S+ is for\b|[Ii]n (?:El|W|L|K|H|Gr\.\s?M|Gr\.\s?Gr|Śiv|Rām)\.? (?:spelt|written|it|this|the word)\b|(?:also|from|in the following(?: \w+)?|in these|as below|as ab|with emph|used as (?:adv|adj|subst|interj)|q\.\s?v|s\.\s?v|(?:the )?preceding|id)\W*$|with (?:the )?suff\.",
]), re.S)


@dataclass
class Definition:
    gloss: str = ""
    crosses: list[tuple[str, str, str]] = field(default_factory=list)  # (how, printed target, article it stands in)
    same: list[tuple[str, str, str]] = field(default_factory=list)     # (what is said, printed target, article it stands in)
    relation: tuple[str, str] | None = None                           # (what of/for, printed target)
    rest: list[str] = field(default_factory=list)                     # later sentences
    labels: list[str] = field(default_factory=list)                   # grammar printed after a reference
    remarks: list[str] = field(default_factory=list)                  # brackets about the word, not its meaning
    compared: list[str] = field(default_factory=list)                 # words of other languages set beside it


def drop_remarks(text: str, found: list[str]) -> str:
    """Take the brackets about the word itself out of a definition, at any depth."""
    out, position = [], 0
    while position < len(text):
        if text[position] in "([":
            end = matching(text, position)
            if end > 0:
                inner = text[position + 1:end - 1]
                if REMARK.fullmatch(inner) or ONLY_RELATED.match(inner):
                    found.append(plain(inner) if not ONLY_RELATED.match(inner) else inner)
                else:
                    out.append(text[position] + drop_remarks(inner, found) + text[end - 1])
                position = end
                continue
        out.append(text[position])
        position += 1
    return re.sub(r"\s+(?=[,;:)])", "", re.sub(r"\s*\(\W*\)", "", "".join(out)))


def pointed(how: str, rest: str) -> list[tuple[str, str, str]]:
    """``see ‹na kē̃h› under ‹na kū̃h›``: the word meant, and the article it is to be looked for in."""
    out: list[tuple[str, str, str]] = []
    for m in re.finditer(r"(?P<under>(?:\bs\.\s?vv?\.|\bunder)\s*)?(?P<dash>-{0,2})\s*‹(?P<word>[^›]+)›", rest):
        if m["under"] and out:
            out = [(h, word, within or m["word"]) for h, word, within in out]
        elif how == "v.":
            out.append(("see", m["word"], ""))
        elif m["dash"] == "--" and not m["under"]:            # i.q. --‹anun›: the phrase with the same first word
            out.append((how, "--" + m["word"], ""))
        elif m["under"] or re.search(r"\bs\.\s?v|\bunder", how):
            out.append((how, "", m["word"]))
        else:
            out.append((how, m["word"], ""))
    return out


DOUBTED = re.compile(r"(?:(?<![^\s(])\?|\b(?P<word>prob(?:ably)?|perhaps|apparently|possibly|nearly)\b\.?)[\s,(]*$", re.I)


def same_as(text: str) -> list[tuple[str, str, str]]:
    """``a dance, i.q. ‹x›``, ``a dance (i.q. ‹x›)``: words that the dictionary equates with one it explains.

    The first member says how far that goes: the whole word, one of several senses, or perhaps.
    """
    found = []
    text = re.sub(r"\s*\(((?:\?\s*)?i\.\s?q\. -{0,2}‹(?:[^()]|\([^()]*\))*)\)", r", \1", text)
    clauses = split_level(sentences(text)[0], ";") if sentences(text) else []
    several = sum(not POINTS_ELSEWHERE.match(x.strip(" ,¶")) for x in clauses) > 1
    for m in CROSS.finditer(text):
        how, before = re.sub(r"\s+", " ", m["how"]).lower(), text[:m.start()]
        if not re.match(r"i\. ?q|the same as|=", how) or before.count("(") > before.count(")") or before.count("[") > before.count("]"):
            continue
        if not re.match(r"-{0,2}\s*‹", m["rest"]) or re.search(r"\bnot $", before):      # 4 ‹ʦaph› = 1 ‹phula›
            continue
        doubt = DOUBTED.search(before)
        lead = re.sub(r"\((?:[^()]|\([^()]*\))*\)|\{[^}]*\}", "", before[:doubt.start()] if doubt else before)
        lead = re.split(r"[;¶]|(?<!\b[a-z])(?<!\b[a-z][a-z])\.\s", lead)[-1]
        if "‹" in lead:                                       # ‹gul-ĕ-anār›, i.q. ‹gulnār›: said of another word
            continue
        alone = not re.search(r"\w", re.sub(r"\b[Tt]his (?:word|verb) is (?:really )?", "", lead))
        rest = re.split(r"(?<=v\.) +(?=-{0,2}‹)|(?<=\bab\.) +(?=-{0,2}‹)|(?<=\bbel\.) +(?=-{0,2}‹)", m["rest"])[0]
        found.append((alone, "perhaps" if doubt and not doubt["word"] else doubt["word"].lower() if doubt else "", rest))
    out: list[tuple[str, str, str]] = []
    for alone, doubt, rest in found:
        whole = (alone and sum(x[0] for x in found) == 1) or not several
        said = f"{'probably' if doubt == 'prob' else doubt} {'the same as' if whole else 'in one sense the same as'}".strip()
        out += [(said[0].upper() + said[1:], target, within) for _, target, within in pointed("i.q.", rest)]
    return out


# What may stand before the meaning: the part of speech, the case governed, a particle in the form
LABELLED = re.compile(
    r"(?:(?:also|only|generally|usually|commonly|or) )?(?:(?:used|employed|occurs) )?(?:only )?[Aa]s (?:an? )?"
    r"(?P<label>(?:adj|adv|subst|interj|postpos|conjnct|prep|pron)\.(?:\s?(?:c\.\s?g|[mf]|an|inan)\.)*)(?!\s*(?:in|of|for|with) ‹)[,:]?\s*")
GOVERNING = re.compile(rf"[Gg]overning (?:the )?{CASES}\.(?:(?:,| or| and)+(?: optionally| occasionally| sometimes)?(?: \((?:[^()]|\([^()]*\))*\))? (?:the )?{CASES}\.(?: of (?:the )?gen\.)?)*[,;:]?\s*")
FORM_USED = re.compile(                                       # used in pl. ‹kŏnjĕ› f.pl. delay
    rf"(?:(?:only|usually|generally|commonly|mostly) )*(?:used|noted|found)? ?(?:only )?in (?:the )?(?:(?:sg|pl|sing|plur|{CASES[3:-1]})\.\s?)+,? ?{TARGET}[,.]?\s*(?:\([^()]*\)\s*)?(?=\S)")


LETTERED = re.compile(r"^[A-Z]\.(?= (?:[Aa]s )?(?:adj|adv|subst|postpos)\.)\s*")         # A. adv. near … B. postpos. …


def lead_in(text: str, out: Definition) -> str:
    """Take what is printed before the meaning, and is no part of it, off the definition."""
    before = None
    while text != before:
        before = text = text.strip(" ,;:")
        label, governing = LABELLED.match(text), GOVERNING.match(text)
        if label:
            out.labels.append(label["label"])
            text = text[label.end():]
        elif governing:
            out.remarks.append(governing[0].strip(" ,;:"))
            text = text[governing.end():]
        elif re.match(r"with emph\. ‹[^›]*›", text):
            out.labels.append("emph.")
            text = re.sub(r"^with emph\. ‹[^›]*›", "", text)
        text = re.sub(r"^(?:etc\.,|decl\. \d,?|pol\.(?= id\.)|(?:Sanskrit|Skt\.),(?= [mf]\.)|derived from conj\. part\.,?|in all (?:its|the above) (?:senses|meanings)(?=[,;]))\s*", "", LETTERED.sub("", text))
        text = re.sub(r"^(?:used (?:--?)?˚,? )?(?:as (?:an? )?(?:adj|adv|subst)\.,? )?(?:in|with) the following (?:meanings|senses)\W+", "", text)
        text = re.sub(rf"^of (?:the )?(?:ab|bel)\.,? |^in {TARGET},? p\. .*?q\.\s?v\.\s+(?=I\.\s?q\.)", "", text)      # m.pl. of the ab., …
        if re.match(r"abl\. of (?:the )?sg\. gen\.\s", text):                # a genitive, itself declined
            out.labels.append("abl.")
            text = re.sub(r"^abl\. of (?:the )?sg\. gen\.\s*", "", text)
        if text.startswith("(") and (end := matching(text, 0)) > 0 and REMARK.fullmatch(drop_references(text[1:end - 1])):
            out.remarks.append(plain(drop_references(text[1:end - 1])))
            text = text[end:]
        if FORM_USED.match(text):
            text = re.sub(rf"^(?:{LABEL.pattern}\s*)*(?:\((?:[mf]|sg|pl)\.[^()]*\))?", "", FORM_USED.sub("", text, 1))
    return text


MULTIPLIED = re.compile(r"(?:one of the forms|the (?:special )?form) (?:which|used for) (?:the cardinal number )?‹([^›]+)›"
                        r"(?:[^;.‹]*? in multiplication(?: by a number exceeding ten)?|(?: \(q\.\s?v\.\))? (?:takes|assumes) when used\b[^;,‹]*)")
WORDED = [(r"^in old Ksh\. the equivalent of(?= ‹)", "old form of"), (r"^in El\. for(?= ‹)", "form of"),
          (r"^a form (?:sometimes )?used in villages instead of(?= ‹)", "village form of"),
          (rf"^(?:one of )?the forms (?:used|taken) in {CITED}(?: \(\d+\))? (?:for|by)(?= ‹)", "form of"),
          (r"^(?:a common misspelling for|a misprint for _[^_]*_ i\.e\.|incorr\. from)(?= ‹)", "incorrect form of")]
# a word of another language set beside this one: ``cf. Hindī _bidrī_``
COMPARED = re.compile(r"\??\s*\b[Cc]f\. (?:the )?(?:Skt|Sanskrit|Hindī|Hindōstānī|Arabic-Hindī|Prs|Persian|Ar|Arabic|Panjābī|Pkt|Sindhī|Lahndā)\b(?:[^;()¶‹⟨]|⟨[^⟩]*⟩)*")
SAME_AS_BESIDE = re.compile(r"(?:with|in|having|has) (?:the )?same (?:meanings?|sense) as the (?P<beside>preceding|foregoing|following|next)\b,?")


# ``…; similarly, ‹x›``: the word that led to the next entry
LED_TO = re.compile(r"(?:[;,.]?\s*\b(?:[Ss]imilarly|[Hh]ence|[Tt]hus|[Ww]hence|[Ss]o|as subst\.|such as(?: the following)?)|[;,] (?:especially|genl\.|generally))(?:\s*\([^()]*\))?[,:]*[\s¶]*$")


# ``a journey (El.) (? ‹pö̃than 3›, q.v.)``: the word that this one may be, named without ``i.q.``
UNSAID = re.compile(r"(?P<before>[.,;)]\s+|\s\()\?\s*(?=‹[^›]*›(?:\s*\{[^}]*\})?(?:,? q\.\s?v\.?)?[\s.)]*$)")


def define(printed: str, labelled: bool = True) -> Definition:
    out = Definition()
    printed = re.sub(rf"(?:^|,? ){NOTED}\s*$", "", LED_TO.sub("", printed))                    # a bracelet in ‹x-y› …
    text = balance(re.sub(r"\s+", " ", printed).strip(" ,;:.¶"))
    text = UNSAID.sub(r"\g<before>? i.q. ", text)
    if labelled and text == "the same":
        out.labels.append("id.")
        return out
    text = SAME_AS_BESIDE.sub(r"i.q. the \g<beside>", drop_asides(text, out.remarks), 1)
    out.compared = [plain(re.sub(r"\s*\{[^}]*\}|[⟨⟩]", "", sentences(m[0])[0])).strip(" .,") for m in COMPARED.finditer(text)]
    text = re.sub(r"^(?:An additional meaning is |and (?=N\. of\b))|,? v\. the prec\b\.?", "", text)
    text = re.sub(r"^see (?:ab|bel)\.,? (?=(?:by|from|to|of|in|with|this|that|these|those|he|she|it|they)\b)", "", text)
    text = MULTIPLIED.sub(r"form of ‹\1›", lead_in(text, out), 1)
    for pattern, value in WORDED:
        text = re.sub(pattern, value, text)
    text = re.sub(r"(?P<before>\S+)\. (?=\((?:of|esp|in|used|when|to|said|on|by|at)\b[^()]*\))",             # thrown about. (of dust, seeds, etc.)
                  lambda m: m[0] if SHORT.search(f" {m['before']}.") or m["before"] in ("ab", "bel", "etc") else m["before"] + " ", text)
    text = re.sub(rf"^in {CITED}\s*{PLACE},\s*(?=(?:apparently|prob|perhaps|properly)\b)", "", text)      # in K.Pr. 162, apparently f. of ‹x›
    also = re.match(rf"i\.\s?q\. {TARGET},\s*", text)
    related = RELATION.match(text) or also and RELATION.match(text, also.end())                     # i.q. ‹zāv›, 2 p.p. of ‹zyonᵘ›
    if related:
        out.relation = related_word(related)
        text = text[related.end():]
        if related.group(0).lstrip().startswith("(") and ")" not in related["tail"]:
            text = re.sub(r"^[^()]*\)", "", text)               # the rest of the opening bracket
        text = lead_in(text.strip(" ,;:."), out)
    out.crosses = [cross for m in CROSS.finditer(text) for cross in pointed(re.sub(r"\s+", " ", m["how"]).lower(), m["rest"])]
    out.same = same_as(text)
    text = re.sub(r"\s*-{0,2}\{[^}]*\}", "", drop_references(text))
    text = re.sub(r"\s*\(\s*=?\s*⟨[^⟩]*⟩\s*\)|\s*=?\s*⟨[^⟩]*⟩", " ", text)
    text = re.sub(r"\s+", " ", drop_remarks(text, out.remarks)).strip(" ,;:.¶")
    for number, remark in enumerate(out.remarks):             # a fat stupid woman (f. of ‹gūṭhᵘ›)
        related = RELATION.match(remark)
        if related and not out.relation:
            out.relation = related_word(related)
        out.remarks[number] = plain(remark)
    found = sentences(text)
    while found:
        gloss = one_sentence(LETTERED.sub("", found.pop(0).lstrip("¶ ")), out, labelled)
        if gloss and not NOT_A_DEFINITION.match(gloss):
            out.gloss = re.sub(r"^(?:To|A|An|The|Of|In|With|One|That|Used|Any|By|At|On|For|From|Or|And|Having|Being|As|Moreover)\b(?! N\.)",
                               lambda m: m[0].lower(), gloss)
            out.gloss = re.sub(r"(?:^|(?<=[,'] )|(?<= of ))id\b\.?(?= \(|$)", SAME, out.gloss)          # 'food-smarting', id.
            while found and re.match(r"¶ \(?(?:to|be|as|[a-z]+,) ", found[0]):          # further senses in a paragraph of their own
                more = one_sentence(found.pop(0).lstrip("¶ "), out)
                out.gloss += "; " * bool(more) + more
            break
        if gloss:
            out.remarks.append(gloss)
            if not labelled:                                  # a comment on a letter or a form, not a meaning
                break
    out.rest = found
    return out


# the _chhenrāwun_ of K.Pr. 119; i.q. _drab_ of L. 72; probably the _gaun, Elæagnus parvifolia_ of L. 74
NAMED_BY_WHOM = re.compile(rf" of (?!Skt|Prs|Ar\b|Hind){CITED}(?:\s*{PLACE})?(?=[\s,;.)]|$)")
NAMED_BY = re.compile(rf",?\s*(?:(?:prob|probably|perhaps|apparently)\.? )?(?:the same as|i\.\s?q\.|the) _[^_]*_(?: \w+)?{NAMED_BY_WHOM.pattern}(?:,? and (?:the )?_[^_]*_{NAMED_BY_WHOM.pattern})*")


# ``, with suff. of indef. art. ‹-jĕshᵃnāh›``: the word with an ending, printed after its meaning
WITH_ENDING = re.compile(rf"(?:^|,?\s+)(?:(?:pl|sg|{CASES[3:-1]})\.\s*)*with (?:the |an? )?(?:emph\b|(?:indef\. |interjectional )*(?:suff(?:ix)?|art|interjection)\b|interjectional ‹|‹[^›]*› (?:of|indicating) (?:the )?indef)")


def without_ending(clause: str) -> str:
    for found in WITH_ENDING.finditer(clause):
        before = clause[:found.start()]
        meaning = re.match(r"(?:= ‹[^›]*›)?\W*(?:pl\. )?with emph\. (?:‹y›,|_y,_) (?=[a-z])", clause)          # = ‹boḍᵘ›, with emph. ‹y›, even great
        if meaning:
            return clause[meaning.end():]
        if before.count("(") == before.count(")") and not re.search(r"\bsuff", before):          # a suffix is explained by its examples
            return before
    return clause


ONLY_AS = r"(?<!long )(?<!soon )(?<!far )(?<!much )(?<!well )(?<!many )as"


def cut_clause(clause: str) -> str:
    """One clause of a definition without the references, the spellings of others and the examples in it."""
    bare = re.sub(rf"[,;]?\s*\bsee (?:also )?{CITED}[^()]*(?=\)|$)", "", without_ending(clause))
    bare = re.sub(rf"(?:^|(?<=[,;] ))[Aa]ccording to {CITED}\s*{PLACE}(?: \(_[^_]*_\))?,?\s*(?:it is )?", "", bare)
    bare = NAMED_BY.sub(lambda m: NAMED_BY_WHOM.sub("", m[0]) if re.search(r"\b[A-Z][a-zæœ]+ [a-zæœ]+_", m[0]) else "", bare)      # keep a Latin name
    bare = CROSS.sub(lambda m: " " if re.search(r"[‹\d]|\b(?:ab|bel|qq?|pp?|col|ll?|s)\b|the (?:prec|fore|next|foll)", m["rest"]) else m[0], bare)
    bare = re.sub(r",? where it (?:is so translated|occurs)$", "", drop_citations(POINTER.sub(" ", bare)))
    bare = re.sub(r",? as (?:ab|bel)\. (?=\([mf]\.\) )", "; ", re.sub(r",? see art\.[^();]*", "", bare))
    bare = re.sub(r",\s*(?:ab|bel)\b\.?$|\s*\((?:so |used )?as (?:ab|bel)\.,?\)", "", bare)          # reaped (as above)
    bare = re.sub(r",? s\.\s?v\. _[^_]*_,?|,? also written ‹.*$|, but the corresponding form\b.*$|^\W*for all of which\W*$", "", bare)
    bare = re.sub(r",?\s*\bqq?\.\s?v\b\.?", "", bare)
    bare = re.sub(r"^but El\. _[^_]*_,? ", "but according to Elmslie, ", bare)
    bare = re.sub(rf"(?:^|,?\s+)(?:and |so |but )?(?:El|W|L|K\.\s?Pr|Gr\.\s?M)\.?(?: s\.\s?v\. _[^_]*_)? (?:(?:also )?(?:spells|has|writes|gives|describes|says|translates|calls|explains)\b[^;]*|_[^_]*_(?:,? (?:and|or) _[^_]*_)*[,;]?)", "", bare)
    bare = re.sub(rf",?\s*\bused in as equivalent to\b.*$|,? and probably due to confusion\b.*$|[.,]? According to {CITED}[^()]*", "", bare)
    bare = re.sub(r",?\s+\(?\??\s*\b[Cc]f\.\s.*$|, for (?:all of |an account of )?which\W*$", "", bare)
    if not re.match(r"(?:an? )?(?:\w+ )?(?:prim|sec|secondary|primary)\.? suff", bare):          # a suffix is explained by its examples
        bare = re.sub(r",? (?:and|or)$", "", ANNOUNCES.sub("", drop_examples(bare)))
    bare = re.sub(r",? (?:(?:only|chiefly|mostly) )?(?:used|noted|found)(?: only)? in (?:the )?[^;()]*\bfollowing\b[^;()]*$|:?--+$", "", bare)
    if bare != clause:
        bare = re.sub(r"\s+", " ", re.sub(r"\s*\([?,;.\s]*(?:with|from|for)?\s*\)", "", bare)).strip(" ,;:")
        bare = re.sub(rf"(?:(?: in)? such(?: (?:compounds|phrases|words))?)?(?:,? (?:and|or|cf\.?|{ONLY_AS})|, in)*$", "", bare)
        bare = re.sub(rf"(?:,? (?:e\.g\.|i\.e\.)|(?<=\betc\.),? as)[\s.]*$|,? {ONLY_AS}\s*\.$", "", bare)
        bare = re.sub(r"(?<!\bnot)(?<!\bis),? used$", "", bare)
    return bare


POINTS_ELSEWHERE = re.compile(
    rf"(?:\?\s*)?(?:for [^;]{{0,40}},? )?(?:see\b(?! ‹[^›]*›, (?:an?|the) )|cf\.|which see\b|compare\b)|\(\??\s*cf\.[^()]*\)$|(?:K\.\s?Pr|El|W|L)\.(?: and \w+\.)? (?:both )?(?:spells?|writes?)\b"
    rf"|(?:(?:used|only|noted) )*in (?:the )?(?:two |three )?following\W*$"
    rf"|(?:Sanskrit |Skt\. )?(?:(?:{CASES[3:-1]}|sg|pl|fem|masc|[mf])\.\s?)+,?\s*{TARGET}(?:,? see s\.\s?v\.?)?\W*$|(?:(?:or |and )?{TARGET},?\s*)+s\.\s?v\.?\W*$|\((?:as (?:an? )?(?:pron|adj|adv|subst)\.[^()]*|(?:with|as) (?:{CASES[3:-1]})\.|(?:(?:in)?an\.|[mf]\.|\s)+)\)$")
EMPTY = re.compile(r"(?:\d|in compounds|so\b|hence|prob|cf|ib|and|or|q\.v|s\.vv?|also|ab|bel|the same|as|in|used|etc|from|for|is|with|of|the|id|noted|see|\W)*", re.I)
LATIN_NAME = r"[A-ZÆŒ][a-zæœ]+,? [A-Za-zæœ]+"                 # _Wrightea antidysenterica_ (El.): the only meaning of some plants
ONLY_CITED = re.compile(rf"(?=.*(?:{CITED}|‹))(?:{CITED}|[\d\s,;.()ivxl-]|_(?!{LATIN_NAME}\W*_)[^_]*_|‹[^›]*›)+")


# ``conjnct. and (H. x, 14)``: a meaning, though the same word mostly only leads to the next phrase
LITTLE_WORD = re.compile(r"(?:and|or|also|for|of|from|with|by|to|but|if|as|on|at)(?: also)?")


RELATED_AT_END = re.compile(rf"(?:^|,|(?<=[?)])| (?=incorr\.))\s*(?:(?:properly|apparently|perhaps|probably|prob\.) )?(?P<what>(?:(?:{KIND})(?:,| and)?\s*)+(?:of|for))\s+(?P<target>{TARGET}),?\s*(?:q\.\s?v\.?|ab\.?|bel\.?)?(?:,? also {TARGET}|,? see p\. .*)?\W*$")


SPLIT_AT_LINE_END = re.compile(r"([^\W\d_]+)- (?!(?:or|and|to|a)\b)([^\W\d_]+)")
SOLID = frozenset("""
    outsiders pawnbroker cupboard courtyard hunchback undergoing hunchbacked offspring blackmailing rosebud householder gadabout
    chessboard earthenware forenoon barndoor topmost extraordinary dunghill headstrongness cookhouse popcorn buckwheat outturn
    outcaste thunderstorm rebuilding housebreaking praiseworthy watchman gunpowder straightforward transplanted headquarters
    humpbacked coppersmith undertaken meantime topknot shopkeeping childbirth network blackamoor
""".split())


def whole_word(match: re.Match) -> str:
    """A word that the printed line or column divided: ``under- taken``, ``rope- dancer``."""
    joined = match[1] + match[2]
    return joined if joined in SOLID else f"{match[1]}-{match[2]}"


def doubts_in_words(gloss: str) -> str:
    """The sign of doubt before a meaning, ``a certain bird, ? a lark (? the bulbul)``, written out."""
    gloss = re.sub(r"\(\?,?\s*(?:=\s*)?(?=(?:apparently|perhaps|probably)\b)", "(", gloss)
    gloss = re.sub(r"(^|\(|;\s)\?,?\s*(?:=\s*)?(?=[\w'])", r"\1perhaps ", gloss)
    return re.sub(r"(?<=[\w)'])(?:,\s*| )\?\s*(?=[a-z'])", ", perhaps ", gloss)


def one_sentence(text: str, out: Definition, labelled: bool = False) -> str:
    """The definition in one sentence, without the clauses that only point elsewhere or give examples."""
    clauses: list[str] = []
    announced = False
    for number, clause in enumerate(split_level(text, ";")):
        clause = clause.strip()
        if announced:                                         # used in the following phrases: ‹x›, …; ‹y›, …
            break
        announced = bool(re.search(r"\b(?:used|noted|found|occurs?)\b[^;()]*\bfollowing\b[^;()‹]*:-*\s*(?:-{1,2})?‹", clause))
        if number and (clause[:1].isupper() and NOT_A_DEFINITION.match(clause)
                       or re.match(rf"so {LABEL.pattern}|(?:pl|sg)\. with emph\b|the (?:causal|passive|fem|masc|pl|sg)\b[^;]*\bis\W+(?:also )?‹", clause)):
            continue
        clause = re.sub(r"^conj\. ([123])\b\.?(?: \((?:[^()]|\([^()]*\))*\))?,?\s*(?=to\b)", r"(conj. \1) ", clause) if number else clause
        if number and re.fullmatch(rf"\W*{CITED}[\d\s,-]*(?:_[^_]*_?|\bid\.)\W*|\W*id\.\W*", clause):
            continue                                          # Gr.M. _shāṭh_; L.V. 84-5, id.
        if (number and (ILLUSTRATION.fullmatch(clause) or re.match(rf"in {CITED}\s*{PLACE},? ‹", clause) or re.match(r"_[^\WA-Z\d_][^_]*_ (?:to|an?|the)\b", clause))) or POINTS_ELSEWHERE.match(clause):
            continue
        at_end = None if out.relation else RELATED_AT_END.search(clause if not number or re.search(r"\bcaus\. of\b", clause) else "")
        if at_end \
                and clause[:at_end.start()].count("(") == clause[:at_end.start()].count(")"):         # he entered, 2 p.p. of ‹aʦun›
            out.relation = related_word(at_end)
            clause = clause[:at_end.start()]
        bare = cut_clause(clause)
        if re.fullmatch(r"\W*\?\s*(?:spelling|meaning)\W*", bare):    # ‹gös› (YZ. 90), ? meaning
            out.labels += ["? spelling"] if "spelling" in bare else []
            continue
        if number and re.fullmatch(r"(?:so )?(?:as|with) (?:an? )?(?:adj|adv|subst|pron|suff)\.(?:\s*(?:adj|pron|an|inan|[mf])\b\.?|\s*of (?:the )?indef\. art\..*)*\W*", bare):
            continue
        if POINTS_ELSEWHERE.match(bare) or not (labelled and not number) and re.fullmatch(r"(?:and|or|also|with|of|the|in|etc|as|\W)*", re.sub(r"-{0,2}‹[^›]*›", "", bare)) or ONLY_RELATED.fullmatch(bare):
            continue                                          # a phrase whose meaning stood elsewhere
        if bare in ("in all its meanings", "in all its senses", "like which it is impersonal"):       # i.q. ‹x›, q.v., in all its meanings
            out.remarks += ["This verb is impersonal"] if bare.endswith("impersonal") else []
            continue
        label = LABEL.match(bare)
        while label and not clauses and re.match(r"[\s,;]|$", bare[label.end():]):
            out.labels.append(re.sub(r"\s+", " ", label.group(0)))      # i.q. ‹sāl 1› m. an invitation
            bare = re.sub(r"^(?:and|or)(?: also)? ", "", bare[label.end():].strip(" ,;:"))
            label = LABEL.match(bare)
        if labelled and not number and LITTLE_WORD.fullmatch(bare.rstrip(".")):
            clauses.append(bare.rstrip("."))
        elif re.search(r"[^\W\d_]", bare) and not EMPTY.fullmatch(bare) and not ONLY_CITED.fullmatch(bare) and bare not in clauses:
            clauses.append(bare)
    if len(clauses) > 1 and clauses[1].startswith(clauses[0] + ";"):
        clauses.pop(0)
    gloss = SPLIT_AT_LINE_END.sub(whole_word, plain("; ".join(clauses)))
    gloss = re.sub(r"^= ?(?:Sanskrit|Skt\.|Hindī|Persian) [^,;]*,\s*", "", gloss).lstrip("= ")
    for pattern, value in AT_END:
        gloss = re.sub(pattern, value, gloss)
    gloss = NO_COMMA_BEFORE.sub(", ", NO_COMMA_AFTER.sub(", ", gloss))
    gloss = re.sub(r"(^|; )(\d), (?=\w)", r"\1(\2) ", gloss)
    gloss = re.sub(r"(?<=[a-z)])\. (?=at the (?:end|beginning) of compounds it\b)", "; ", gloss)
    gloss = re.sub(r"\s+([,;:.)])", r"\1", gloss)
    gloss = re.sub(r"(?: ?\((?:[ivxl]+, \d+[;, ]*)+\)|[;,] [ivxl]+, \d+\.?$)", "", gloss)    # H. viii, 13; xii, 11: tale and paragraph
    gloss = re.sub(r"(?<=[^\W\d_]{3})(?<!\betc)(?<!\bfig)(?<!\bsuff)(?<!\bconj)(?<!\bsubst)(?<!\bobsc)(?<!\bcons)\.(?=;)|(?<=[)])\.(?=;)|(?<=;),|(?<=,):", "", gloss)
    gloss = re.sub(r"(?<=[^\W\d_]),(?=[^\W\d_])", ", ", gloss)
    gloss = re.sub(r",(?=[;,.])", "", re.sub(r"\(\s+", "(", gloss)).strip(" ,;:")
    gloss = re.sub(r",?\s+s\.\s?vv?\.?$|,? for further particulars$|[,;]\s*(?=\))|[.,;]?\s+\?$", "", gloss)
    gloss = re.sub(r"(^|[;,] )([^,;()]+), \2(?=[;,]|$)", r"\1\2", gloss)
    gloss = re.sub(r"(?<=\))[\s.]+$", "", re.sub(r"\.\s*\.$", ".", re.sub(r"\s*\. ?\. ?\.", " …", gloss)))
    gloss = re.sub(r"^\?\s*,\s*|[;,]? ?\b[Cc]f\.?$|(?<=\b(?:soon|long|much|such|well) as)\.$|(?<=\bfar as)\.$|(?<=\bmany as)\.$", "", gloss)
    if gloss.endswith(".") and not SHORT.search(gloss) and not re.search(r"\betc\.$", gloss):
        gloss = gloss[:-1].rstrip()
    gloss = re.sub(r"[;,] (?:written|such as(?: the following)?)$", "", gloss)
    gloss = re.sub(r"(?<=\w) '(?=[;,)]|$)", "'", re.sub(r"(?<=\w)(?<!\betc)\.(?=['\"]$)", "", gloss))        # 'at the last load (‹lākh›)'
    gloss = re.sub(r"(\b(?:etc|sp|fig|adj|adv|masc|m\.sg|suff)|\d lb)$", r"\1.", gloss)          # the full stop of an abbreviation is not that of the sentence
    return doubts_in_words(gloss)
