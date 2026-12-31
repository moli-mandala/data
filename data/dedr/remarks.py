"""Sort what DEDR prints after a word into its meaning and the remarks on it.

A definition runs on into references ("to climb (*Voc.* 8). DED(S, N) 34"), doubts ("corpse (or
with 277 Ta. ar̤i)"), loans ("a letter (< Te.)") and names of informants. Only the meaning stays in
the gloss. References go to the note, with links to the entries they name, and origins to the
etymology. The numbers of the first edition (DED, DEDS, DEN) are left out: the text of the entry
keeps them (entry_texts.py).
"""

import re

from parser_utils import END_EQUAL, EQUAL, IDEM, trim

# The languages behind the labels that remarks use, for readers who do not know DEDR's labels.
LANGUAGES = {
    "Ta": "Tamil", "Ma": "Malayalam", "Ir": "Irula", "Ālu": "Ālu Kurumba", "Ko": "Kota", "To": "Toda",
    "Ka": "Kannada", "Koḍ": "Kodagu", "Tu": "Tulu", "Te": "Telugu", "Kol": "Kolami", "Nk": "Naikri",
    "Pa": "Parji", "Ga": "Gadaba", "Go": "Gondi", "Konḍa": "Konda", "Pe": "Pengo", "Manḍ": "Manda",
    "Kui": "Kui", "Kuwi": "Kuwi", "Kur": "Kurux", "Malt": "Malto", "Br": "Brahui", "Kor": "Koraga",
    "Bel": "Belari", "Badaga": "Badaga", "Bad": "Badaga", "IA": "Indo-Aryan", "NIA": "New Indo-Aryan",
    "Skt": "Sanskrit", "Pkt": "Prakrit", "Mar": "Marathi", "H": "Hindi", "Or": "Oriya", "Halbi": "Halbi",
    "Beng": "Bengali", "Guj": "Gujarati", "Pers": "Persian", "Ar": "Arabic", "Bal": "Balochi",
    "Sgh": "Sinhala", "Port": "Portuguese", "Eng": "English", "OMar": "Old Marathi", "OTa": "Old Tamil",
}
_LANGUAGE = "|".join(sorted(map(re.escape, LANGUAGES), key=len, reverse=True))

_SUBSECTION = r"\s*\(\s*(?:<[bi]>)*\s*[a-e]\s*(?:</[bi]>)*\s*\)"
_DED = (
    rf"(?:<[bi]>)*DE(?:DS?|N|S(?=\())(?:</[bi]>)*(?:\s*\([SN](?:\s*[,.]\s*[SN])*\))?\s*\d+[A-Z]?(?:{_SUBSECTION})?"
)
_OLD_NUMBERS = (
    rf"(?:(?:in part )?from\s+)?{_DED}(?:\s*,\s*(?:(?:and\s+)?(?:from\s+)?{_DED}|\d+(?!\d*[.\w])))*"
)
OLD_NUMBERS = re.compile(
    rf"\s*\((?:[A-Z][\w.]*\s+)?{_OLD_NUMBERS}\)\.?|[\s.;,]*(?:\band\s+)?{_OLD_NUMBERS}\.?", re.IGNORECASE
)

# "s.v. 410(a)", "[see 397]", "in 2920 Ta. ñāṉṟu": a number after one of these words is an entry,
# but not in "ten (in 11, 12, 14-18)"
_ENTRY = re.compile(
    r"(?P<before>(?:\b(?:[Cc]f\.(?: also| esp\.)?|[Ss]ee(?: also)?|s\.v\.|with|[Aa]t|add|contrast|App\.|"
    r"(?:and|for|in|of)(?=\s+(?:\d{3}|\d+(?:\([a-e]\))? [A-Z])))\s+|"
    r"\[(?:see\s+)?|, (?=\d+(?:\([a-e]\))? (?:[A-Z]|\d)|\d{3,4}(?:\([a-e]\))?$))(?:s\.v\.\s+)?)"
    r"(?P<number>\d{1,4}[AB]?)(?![\d/.]|\s*(?:years|days|months|kinds))"
)
_MORE_ENTRIES = re.compile(r"(?P<before></a>(?:\s*\([a-e]\))?(?:,? and|,) )(?P<number>\d{2,4})(?=[,;.)\]]|$| and)")
_CITES_ENTRY = re.compile(
    r"(?:\b(?:[Cc]f\.(?: also| esp\.)?|[Ss]ee(?: also)?|s\.v\.|with|[Oo]r at|add|contrast|App\.|forms in|"
    r"infl\. by \S+ in|by \S+ in)\s+(?:s\.v\.\s+)?\d|\[(?:see )?\d{2,4}\])|\bcf\. |^cf\.|^(?:\S+, )?see\b|"
    r"^contrast\b|\b(?:in|or|to) (?:e\.g\. )?(?:\d{3,4}\b(?! ?(?:A\.?D|B\.?C|years))|\d+\([a-e]\))|\bs\.v\. |"
    r"^\S.*, \d{3,4}(?:\([a-e]\))?$|^is .*\?$|^>"
)
_CITES_WORK = re.compile(
    r"\bDBIA\b|\bCDIAL\b|\b(?:1[89]|20)\d\d[a-z]?\b(?!\))|\bpp?\.\s*\d|§|\bno\.\s*\d|\b[A-Z][\w.]*,? \d+\.\s?\d+\b|"
    r"\bcomm(?:\.|unicated|unication)\s+(?:by|from)\b|^(?:so|also) (?:K|Kitt|Gramm)\.$|^(?:Tolk|Lush)\. \w+\. \d|"
    r"\bVoc\. ?\S+|\bVoc\.$|\bGramm\.(?: \S+)?$|^(?:TGT|TS|TPM|BDCG|MBE|LSI)\b|\bBull\. |"
    r"^(?:Kamaleswaran|Pfeiffer|Krishnamurti|Emeneau|Annamalai|Burrow|Zvelebil|Subrahmanyam|Shanmugam|Caldwell)\d?, |"
    r"^Burrow from |^Gai, "
)
_PEOPLE = "Kamaleswaran|Pfeiffer|Krishnamurti|Emeneau|Annamalai|Burrow|Zvelebil|Subrahmanyam|Shanmugam|" \
    "Elfenbein|MBE|Garman|Rivers|Winfield|Bray|Garg|Ramaswami Aiyar"
_INFORMANTS = re.compile(
    rf"(?=.*(?:{_PEOPLE}))(?:{_PEOPLE}|(?:{_LANGUAGE})\.|and|for|from|with|(?:18|19|20)\d\d[a-z]?|[,;&.\s])+", re.I
)
# What a bracket after the meaning says about the word: "ten (in 11-13)", "mother (in songs)"
_USE = re.compile(
    r"(?:(?:only|mostly|usually|often|also) )?in (?:some |a )?(?:songs?\b|cpds|compounds|place names|\d).*|"
    r"conservative speech|only (?:in|with|as|recorded)\b.*|with neg\b.*|usually in neg.*|complete neg.*|"
    r"for all persons.*|old name|not in vocabulary|all pl\. forms|"
    r"\S+ cent\.?|(?:inscr\. |c\. )?A\.D\. \d+.*|"
    r"(?:obl|pl|gen|dat|nom|acc|loc|neg|imper|fem|masc)\. (?!action).*|loc\.|past tense paradigm.*"
)
LOCAL = {"loc.": "local usage", "loc. var.": "local variant"}  # elsewhere "loc." is the locative
_GONDI_VOCABULARY = re.compile(r"Voc\.\s*(?P<numbers>\d+[a-z]?(?:\s*(?:,|and|&)\s*\d+[a-z]?)*)")
_LOAN = re.compile(
    rf"(?P<doubt>\?|[Pp]rob\.|[Pp]robably|[Pp]ossibly|[Pp]erhaps|said to be|[Oo]r|\? or)?\s*"
    rf"(?:[Bb]orrowing from|(?:borrowed )?<|(?<=^or )(?=N?IA$))\s*(?P<language>{_LANGUAGE})(?![\w-])\.?\s*(?P<word>[^;]*)"
)
_HEDGES = {
    "": "from", "?": "perhaps from", "? or": "perhaps from", "or": "or from", "prob.": "probably from",
}
_OTHER_ENTRY = re.compile(
    r"(?:\?\s*)?(?:or (?:both )?(?:cf\.|at|with|to|from)\s*(?:s\.v\.\s*)?\d|or .*\b(?:in|at) \d{3,4}|(?:or )?do forms )"
)


def expand_labels(text):
    """``cf. 5153 Ta. yāṇṭu`` names Tamil by a label that only DEDR's readers know."""
    return re.sub(
        rf"(?<![\w.*-])({_LANGUAGE})\.(?=\s|$|[,;)])|(?<![\w.*-])(Badaga|IA|NIA)(?![\w-])",
        lambda match: LANGUAGES[match[1] or match[2]], text
    )


def finish(remark):
    """Take off the punctuation after a remark, but not the full stop of "so K." and "etc."."""
    remark = re.sub(r"\s+(?=[,;.])|\s(?=\s)", "", remark).strip(" ,;")
    return remark if re.search(r"(?:^|[\s(])(?:[A-Z]|Kitt|Gramm|etc|cent|f)\.$", remark) else remark.rstrip(". ")


def link_entries(text):
    """Turn the entry numbers of a cross-reference into links."""
    def link(match):
        number = match["number"].lower()
        appendix = "App." in match["before"]
        before = match["before"].replace("App.", "").replace("s.v.", "under").replace("  ", " ")
        before = before.lstrip() if appendix else before  # "see App. 46"
        entry = f"d{'a' if appendix else ''}{number.upper() if number[-1] in 'ab' else number}"
        label = f"DEDR {'appendix ' if appendix else ''}{match['number']}"
        return f'{before}<a data-entry="{entry}">{label}</a>'

    text, more = _ENTRY.sub(link, text), 1
    while more:  # "see DEDR 947, 2908"
        text, more = _MORE_ENTRIES.subn(link, text)
    return text


def _origin(plain):
    """``("perhaps from Indo-Aryan", tags)`` for "? < IA", None for a remark of another kind."""
    found = _LOAN.fullmatch(plain)
    if found:
        doubt = (found["doubt"] or "").lower()
        words = _HEDGES.get(doubt, f"{doubt} from")
        tags = ["loanword"] + ["uncertain"] * (doubt not in ("", "said to be"))
        return " ".join(filter(None, (words, LANGUAGES[found["language"]], expand_labels(found["word"])))), tags
    if re.search(r"(?:^|[\s(\[])<\s*\S|\S > \S|\S \+ \S|^Skt\. \S|^either from ", plain):
        return link_entries(expand_labels(plain)), []
    return None


def split_remarks(gloss):
    """Return ``(meaning, notes, origins, tags)`` of one printed definition."""
    notes, origins, tags = [], [], []
    text = OLD_NUMBERS.sub("", gloss.replace("<at>Q</at>", "θ"))
    text = re.sub(r"</?(?:at|super|c|div|xref)(?:=[^<>]*)?>", "", text)

    def sort(part):
        """Put one part of a bracket where it belongs; return it if it is part of the meaning."""
        plain = re.sub(r"<[^<>]*>", "", part).replace("&lt;", "<").replace("&gt;", ">").strip(" ,")
        if vocabulary := re.search(rf"(?:^|, ){_GONDI_VOCABULARY.pattern}[ .]*$", plain):
            notes.append(f"Burrow & Bhattacharya 1960, no. {vocabulary['numbers']}")
            return re.sub(r",?\s*(?:<i>)?Voc\..*", "", part).strip()
        if not _USE.fullmatch(plain) and (origin := _origin(plain)):
            origins.append(finish(origin[0]))
            tags.extend(origin[1])
        elif (
            _CITES_ENTRY.search(plain) or _CITES_WORK.search(plain) or _INFORMANTS.fullmatch(plain)
            or _USE.fullmatch(plain)
        ):
            if _OTHER_ENTRY.match(plain):
                tags.append("uncertain")
            notes.append(finish(link_entries(expand_labels(LOCAL.get(plain, plain)))))
        else:
            return expand_labels(part.strip()) if plain.startswith("=") else part.strip()
        return ""

    def bracket(match):
        inner = match[1]
        before, after = match.string[:match.start()].rstrip(), match.string[match.end():].strip(" ;,.")
        plain = re.sub(r"<[^<>]*>", "", inner).strip()
        if before.endswith(".") and not after and re.match(r"[A-Z].*\.$", plain):
            # a sentence of its own: "night. (An old Dr. internal sandhi in Ga. Go.: *nalk- > *naṟk-.)"
            notes.append(finish(link_entries(expand_labels(plain.replace("&lt;", "<").replace("&gt;", ">")))))
            return ""
        parts = re.split(r"(?<!&lt)(?<!&gt)(?<!&amp);(?![^\[]*\])", inner)
        if re.match(r"obl\. ", plain):
            parts = [inner]  # "we (obl. em- excl.; am- incl.)"
        # "to digest; (Shanmugam) to dissolve" says whose meaning follows
        if len(parts) == 1 and before and after and _INFORMANTS.fullmatch(plain):
            return match[0]
        kept = [kept for part in parts if (kept := sort(part))]
        return f"({'; '.join(kept)})" if kept else ""

    def square_bracket(match):
        """"[see 557 Ta. u]" and "[< Or.]" are remarks as well; "[i.e. stick dance]" is not."""
        remark = re.match(r"\s*(?:cf\.|see\b|for\b.*\bsee\b|(?:said to be|prob\.|\?)?\s*&lt;)", match[1])
        return "" if remark and not sort(match[1]) else match[0]

    text = re.sub(r"\(((?:[^()]|\([^()]*\))*)\)", bracket, text)
    text = re.sub(r"\[([^\[\]]*)\]", square_bracket, text)
    text = re.sub(r"\s+([,;:.)\]])", r"\1", re.sub(r"\s{2,}|\s*<i></i>", " ", text))
    text = re.sub(r"(?<!\.)\.\s+\.(?!\.)", ".", re.sub(r"(&[a-z]+;)|([;,])(?:\s*[;,.])+", r"\1\2", text))
    text = re.sub(r"^etc\.\s+(?=[\w(])", "", trim(text))  # "ray-, reyānā, etc. to descend"
    if text.count("]") > text.count("["):
        text = text.rstrip("]")
    if text.count(")") > text.count("("):
        text = re.sub(r"^([^()]*)\)", r"\1", text)
    text = re.sub(r"\bn\. ?pr\.(?=\s)", "proper name", text)
    text = re.sub(r"proper name (?!of\b)", "proper name: ", re.sub(r"\bn\. of\b", "name of", text))
    # what stands before the next part of the article: "swiftly.<i>(b)</i>", "a Toda. ("
    text = re.sub(r"(?:\.\s*(?:<i>)?\(\s*(?:<i>)?[a-e](?:</i>)?\s*\)(?:</i>)?|"
                  r"(?<=[a-z])(?:<i>\([a-e]\)</i>|\(<i>[a-e]</i>\))|\.?\s*[\[(])$", "", text)
    if not re.search(r"\b[2-9]\.? |\(\w\)", text):  # numbered senses may repeat each other
        text = "; ".join(dict.fromkeys(text.split("; ")))
    return text, notes, origins, list(dict.fromkeys(tags))


_SAME_AS = re.compile(rf"{EQUAL}([^{END_EQUAL}]*){END_EQUAL}")


def resolve_equivalents(rows, label_ids):
    """Give a word that only equals another one the meaning of that word, and say so in its note.

    "Ko. ma·mn = Ta. māmaṉ" has no meaning of its own. ``rows`` are those of the entry and
    ``label_ids`` maps DEDR's labels to language IDs.
    """
    def plain(word):
        return re.sub(r"\s*\(.*", "", word).strip(" -")

    def meaning_of(word, languages, own):
        defined = [
            row for row in rows
            if row is not own and row[3] and EQUAL not in row[3] and not IDEM.match(row[3])
        ]
        # the word itself; in another dialect; "nuvvu (pl. nuvvulu)"; "kica-guṭṭu"
        for fits in (
            lambda row: row[0] in languages and plain(row[2]) == plain(word),
            lambda row: plain(row[2]) == plain(word),
            lambda row: row[0] in languages and plain(word) in re.split(r"[\s(),;]+", f"{row[2]} {row[6]}"),
            lambda row: row[0] in languages and row[2].startswith(f"{plain(word)}-"),
        ):
            if found := next(filter(fits, defined), None):
                return found[3]
        return ""

    def resolve(row, group):
        same = _SAME_AS.match(row[3])
        label = re.match(r"(\S+?)\.?\s+", same[1])
        label = label[1] if label and label[1] in label_ids else ""
        words = [word.strip() for word in same[1].removeprefix(label).strip(" .").split(",")]
        if len(words) == len(group) > 1:
            words = [words[next(place for place, other in enumerate(group) if other is row)]]
        languages = {label_ids[label]} if label else {row[0]}
        meaning = next(filter(None, (meaning_of(word, languages, row) for word in words)), "")
        printed = f"{LANGUAGES.get(label, label)} {', '.join(words)}".strip()
        rest, use = row[3][same.end():], ""
        if _USE.fullmatch(rest.strip(" ;,.")):
            rest, use = "", f" {finish(rest)}"  # "= reṇḍu in some cpds."
        if re.match(r"\s*\w", rest):
            meaning, rest = "", rest.strip()  # "= Ta. makiṭi trial of magical powers"
        elif meaning and set(row[14].split()) & {"noun", "verb"}:
            verbal = "verb" in row[14].split()  # "= aluku n.", which is also a verb
            senses = [sense for sense in meaning.split("; ") if sense.startswith("to ") == verbal]
            meaning = "; ".join(senses) or meaning
        rest = re.sub(r"^\s*[,;]?\s*etc\.?$", "", rest).strip(" ;,.")
        return "; ".join(filter(None, (meaning, rest))), f"= {printed}{use}"

    equal, groups = [row for row in rows if _SAME_AS.match(row[3])], {}
    for row in equal:
        groups.setdefault((row[0], row[3]), []).append(row)
    waiting = [(row, groups[row[0], row[3]]) for row in equal]
    for _ in range(3):  # "mo·my = mimy" waits for "mimy = Ta. māmi"
        for row, group in waiting:
            if _SAME_AS.match(row[3]):
                meaning, printed = resolve(row, group)
                if meaning:
                    row[3], row[6] = meaning, "; ".join(filter(None, (printed, row[6])))
    for row, group in waiting:
        if _SAME_AS.match(row[3]):
            row[3] = resolve(row, group)[1]
    for row in rows:
        row[3] = _SAME_AS.sub(lambda same: f"= {expand_labels(same[1])}", row[3])
