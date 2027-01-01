"""Readable remarks for the Munda Lexical Archive files that keep the archive's typing code.

Donegan and Stampe typed their files in ASCII and marked the parts of a remark with signs::

    |<gaD>(Z) `to be cut'.  *Des.<aDu>(G) `gone'.  Syn. <ha-bo->(C).  ^bird.  ??CUT?

``|`` opens an analysis of the word, ``*`` or ``#`` a comparison or the source of a loan, ``!`` a
remark, ``^`` a word for the archive's own index, and ``??`` a question that the editors put to
themselves.  The source files keep these remarks as they are.  For sources that declare
``notes.munda_archive`` in their YAML settings (``ho`` for the file with its own letters, else ``true``), ``form_note_policy`` calls this module when
the build writes the public notes: forms appear in Jambu's letters, meanings in quotation marks,
language labels in full, and what was meant only for the editors or for our own audit is left out.
``gloss_policy`` calls it for the words that a meaning cites.
"""

from __future__ import annotations

import re
import unicodedata

# The five files read in 2026 use the same names (raw_data/munda_lexical_archive_2004).
LANGUAGES = {
    "Kh": "Kharia", "Sa": "Santali", "Mu": "Mundari", "So": "Sora", "Gu": "Gutob", "Re": "Remo", "Go": "Gorum",
    "Gt": "Gtaʔ", "Ju": "Juang", "H": "Hindi", "Hi": "Hindi", "Or": "Oriya", "O": "Oriya", "B": "Bengali",
    "Skt": "Sanskrit", "Sk": "Sanskrit", "De": "Desia", "Des": "Desia", "Engl": "English", "Eng": "English",
    "Tel": "Telugu", "Te": "Telugu", "Sad": "Sadani", "Dr": "Dravidian", "Drav": "Dravidian", "IA": "Indo-Aryan",
    "KonDa": "Konda", "Konda": "Konda",
}
LETTERS = {
    "D": "ḍ", "T": "ṭ", "R": "ṛ", "N": "ṇ", "L": "ḷ", "G": "ŋ", "J": "ñ", "O": "ɔ", "E": "ɛ", "A": "ə",
    "?": "ʔ", "'": "ʔ", "@": "ə", "w": "v", "+": "ɨ", "~": "\u0303", ":": "\u0304",
    "[": "", "]": "", ".": "-", "=": "-",
}
# Ho writes c as ch, length as _ and the checked vowel as a colon, and its capital vowels mean nothing.
HO = {**{v: v.lower() for v in "AEIOU"}, "_": "\u0304", "=": "\u0304\u0303", ":": "ʔ", "ch": "c"}
WORDS = {"Syn.": "synonym", "Caus.": "causative", "Cf.": "cf.", "E.g.": "e.g.", "See": "see", "Nom.": "nominal"}

# What our own importers wrote about their reading. It stays in the source file.
AUDIT = re.compile(
    r"(?:Explicit|Direct|Complete source|Two explicit|Three explicit|Source (?!grammatical analysis|header)|"
    r"Archive explicitly|Archived reference prose)"
)
HEADER = re.compile(r"Source header/component bracket transcription\(s\), full-form alignment not established: ")
GRAMMAR = re.compile(r"Source grammatical analysis: [A-Z]+(?:\((?P<inside>(?:[^()]|\([^()]*\))*)\)?)?\.?\s*")
MARKER = re.compile(
    r"\?\?|(?<!\S)(?:[|!]|[*#](?=[A-Z?<])|"
    r"\^+(?=[\w'-]+(?:, \^[\w'-]+)*\s*(?:\.|$)))|"
    r"(?<![^\s|])(?:Syn\.|Caus\.|Cf\.|E\.g\.|See |Nom\.)(?=\s*(?:also |in )?[<`])"
)
# Queries about layout, grammar or analysis. They do not put the form or its meaning in doubt.
LAYOUT_QUERY = re.compile(
    r"(?i)subent|example|head\?|split|\bcuts?\b|\bvar|format|anal|pattern|etym|\bid\b|\badd\b|not in de|zap|"
    r"class|\badj|\badv|noun|plur|caus|subj|inter\?|gr\?|recipr|loan|lok|sent\.|\bdem|echo|idiom|partic|v2|"
    r"revise|cf|xref|order|here|previous|orig\.? as|combin|infl|prefix|suffix|dial|syn\b|redup|recip|"
    r"productive|compound|citation|correspond|why |where|^source\?*\.?$|part of speech|\bv[ti]\b|^conj|^from$"
)
PROTECTED = re.compile(r"<<?[^<>]*>?>|`[^`]*?'(?!\w)")


def letters(form: str, ho: bool = False) -> str:
    """The archive's typing code in the letters that Jambu shows."""
    if ho:
        form = "".join(HO.get(part, part) for part in re.split(r"(ch|.)", form))
    else:
        form = re.sub(r"(?<=[kgcjTDtdpb])h", "ʰ", form)
    form = re.sub(r"\s*=\s*", "=", form)
    return unicodedata.normalize("NFC", "".join(LETTERS.get(char, char) for char in form))


def segments(text: str) -> list[tuple[str, str]]:
    """Cut a remark at its signs; signs inside <forms> and `meanings' do not count."""
    covered = [match.span() for match in PROTECTED.finditer(text)]
    cuts = [
        match for match in MARKER.finditer(text)
        if not any(start < match.start() < end for start, end in covered)
    ]
    found = [("", text[: cuts[0].start()] if cuts else text)]
    for match, following in zip(cuts, [*cuts[1:], None]):
        found.append((match[0].strip(), text[match.end(): following.start() if following else len(text)]))
    return found


def readable(text: str, ho: bool = False) -> str:
    """One remark with its forms in Jambu's letters and the archive's signs removed."""
    text = re.sub(r"\{[A-Z(),. ]*\}\s*(?=`|<|$)|#@|--\|", "", text.replace("``", "`").replace("''", "'"))
    text = re.sub(r"\b([A-Z][A-Za-z]{0,4})\.?(?=\s*(?:\*?<|\?|$|[,;]))", lambda m: LANGUAGES.get(m[1], m[0]), text)
    text = re.sub(r"(?<=>)(?:\([A-Za-z:*]{1,3}\)|DED\b)|<\s*>", "", text)
    text = re.sub(r"(?<=[\w.?])(?=\*?<)", " ", text)
    text = re.sub(r"<+([^<>]*)>+", lambda m: letters(m[1], ho), text)
    text = re.sub(r"`([^`]*?)'(?!\w)", lambda m: f"‘{m[1]}’" if m[1].strip(" ?") else "", text)
    # The notes on Ho also name words outside the brackets: "poetic parallel of piRi".
    text = re.sub(r"(?<![\w<])[a-z]+[DGJNRT][A-Za-z:]*", lambda m: letters(m[0], ho), text)
    text = text.replace("\\", " / ").replace("^", "").replace("_", " ").replace(",,", ", ")
    text = re.sub(r"\(\s*\)|\?{2,}|(?<![^\s(])~(?=[-\w])|Phonology:.*", "", re.sub(r"\s+", " ", text))
    text = re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"\s+", " ", re.sub(r",(?=[^\s\d])", ", ", text)))
    if text.count("`") == 1:  # a meaning that the archive does not close
        text = text.replace("`", "‘").rstrip(" .") + "’"
    return re.sub(r"[<>{}`]", "", text).strip(" .;:,|*#")


# A word of the archive's languages inside a meaning: "kuRci tree", "the spirits of anDiya".
CODED = re.compile(r"(?<![\w<])(?=[A-Za-z:_~=-]*(?:[a-z~:_=][A-Z]|~|_))[A-Za-z][A-Za-z:_~=]*(?:-[A-Za-z:_~=]+)*")


def public_meaning(gloss: str, ho: bool = False) -> str:
    """A meaning for the site: cited words in Jambu's letters, the archive's quotation marks closed."""
    text = CODED.sub(lambda m: letters(m[0], ho), gloss)
    text = re.sub(r"\b(B|Des)\.(?=\w)", lambda m: LANGUAGES[m[1]] + " ", text)
    text = re.sub(r"`([^`']*[^`'\s][^`']*)(?:'(?!\w)|$)", r"‘\1’", text)
    return re.sub(r"\s+([,.;)])", r"\1", re.sub(r"`\s*'?", "", text)).strip()


def public_remarks(notes: str, etymology: str, ho: bool = False) -> tuple[str, str]:
    """(notes, etymology) for the site from the remarks that a source row keeps."""
    remarks: list[str] = []
    origins: list[str] = []
    for text in (notes, etymology):
        text = re.sub(r"(?<=\S )Archived reference prose:.*", "", text)
        if AUDIT.match(text):
            continue
        if header := HEADER.match(text):
            heard = ", ".join(letters(item) for item in re.findall(r"\[(.*?)\](?=;|$)", text[header.end():]))
            if heard:
                remarks.append(f"also transcribed [{heard}]")
            continue
        if analysis := re.match(r"Source header analysis: ([^\s]+?)\.(?=\s|$)", text):
            remarks.append(f"analysis: {letters(analysis[1].replace('[', '-').replace(']', '-'), ho)}")
            text = text[analysis.end():]
        if grammar := GRAMMAR.match(text):
            # The label itself is in the tags; "caus. of <are> `to descend'" says more.
            if "<" in (grammar["inside"] or ""):
                remarks.append(readable(grammar["inside"], ho).replace("caus. of", "causative of"))
            text = text[grammar.end():]
        for sign, part in segments(text):
            if sign in ("??", "^"):
                continue
            shown = readable(part, ho)
            if not re.search(r"\w", shown):
                continue
            if sign in ("*", "#"):
                donor = re.fullmatch(r"\W*(Loan|[A-Z][A-Za-z]{0,3})\.?\s*(\?)?\W*", part)
                if donor and donor[1] == "Loan":
                    shown = "Perhaps a loanword" if donor[2] else "Marked as a loanword"
                elif donor and donor[1] in LANGUAGES:
                    shown = f"{'Perhaps from' if donor[2] else 'From'} {LANGUAGES[donor[1]]}"
                elif not re.match(r"(?i)loan|cf\.|from |perh|prob|poss|form ", shown):
                    shown = f"Cf. {shown}"
                origins.append(shown[0].upper() + shown[1:])
            elif sign == "|":
                remarks.append(re.sub("^Caus. of", "causative of", shown) if shown.startswith("Caus. of")
                               else f"analysis: {shown}")
            else:
                remarks.append(f"{WORDS[sign]} {shown}" if sign in WORDS else shown)
    return "; ".join(dict.fromkeys(remarks)), ". ".join(dict.fromkeys(origins))


def is_doubted(gloss: str, notes: str, etymology: str) -> bool:
    """Whether the archive itself questions this form or its meaning."""
    queries = [part for text in (notes, etymology) for sign, part in segments(text) if sign == "??"]
    return "?" in gloss or any(re.search(r"\w", query) and not LAYOUT_QUERY.search(query.strip()) for query in queries)
