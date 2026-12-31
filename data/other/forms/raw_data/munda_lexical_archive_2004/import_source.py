#!/usr/bin/env python3
"""Install the Sora, Gutob, Korku, Juang and Remo files of the Munda Lexical Archive.

``<language>.txt`` are the archive's own ASCII files as reprinted in IndianLexicon.pdf, cut out by
``extract.py``.  A record looks like

    <form>(witness),,<variant>(witness) {POS} ``gloss''. |analysis. *comparison. !remark. #1234.

The archive prints a compound under its own headword and again under each of its parts.  Those
copies share a serial number and differ only in the last digit of the ID, so a serial is one
lexeme here and its fullest copy is the one that is read.

    python3 data/other/forms/raw_data/munda_lexical_archive_2004/import_source.py --install
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, optional, row, sha256, split_top_level  # noqa: E402

PDF_SHA256 = "b78a33a4c42f88852c299cabd3807c71a2014d6efd8051ff8c9ccedea99304f0"
STEM = "20261231-donegan-stampe-{}"
# language ID, bibliography key, witnesses already in Jambu from their own source, sample seed
FILES = {
    "sora": ("so", "DSSO", "", 7924),
    "gutob": ("gu", "DSGU", "", 3221),
    "korku": ("ko", "DSKO", "", 3259),
    "juang": ("ju", "DSJU", "P", 3816),   # P = Pinnow 1960 (PJDW)
    "remo": ("re", "DSRE", "B", 4919),    # B = Bhattacharya 1968 (bhattacharya1968bonda)
}
DIALECTS = {("juang", "K"): "dialect:ju:mla-juang-keonjhar:Keonjhar",
            ("juang", "D"): "dialect:ju:mla-juang-dhenkanal:Dhenkanal"}

PREFIX = re.compile(r"\s*(?:\^T\d+|X{2,}|%{2,3}|\*{3}|\+)\s*")
HEAD = re.compile(r"(?P<mark>[?~*$]*)<(?P<form>[^<>]*)>(?P<homonym>\^*)\s?"
                  r"(?:\((?P<witness>[^()]*(?:\([^()]*\))?[^()]*)\)?)?(?P<late>[A-Z]\d*(?=[\s,;/\\{]))?")
SEPARATOR = re.compile(r"\s*(,,,?|[,;]|//?|\\\\?|\||=)\s*(?=[?~*$]*<)")
SENSE = re.compile(r"\s*(?:\{(?P<pos>[^{}]*)\})?\s*(?:``(?P<gloss>.*?)''(?!'))?\s*\.?")
BRACKET = re.compile(r"\s*\[([^\]]*)\](?=\s*\{)")
# The same with a lost closing quote, and a sense that follows later in the commentary.
LAME_SENSE = re.compile(r"\s*(?:\{(?P<pos>[^{}]*)\})?\s*``(?P<gloss>[^`]*?)(?:'(?=[.,]?\s*[|@*!{#%]|[.,]?\s*$)|"
                        r"(?=\.\s*(?:[|@!%*#]|Cf)|\.?\s*$))[.,]?")
LATER_SENSE = re.compile(r"(?<!Nom\. )\.\s+\{(?P<pos>[A-Z][^{}]*)\}\s*``(?P<gloss>.*?)''")
RECORD_END = re.compile(r"#(\d*)([a-z]?)\.\s*$")

POS = {"N": "noun", "NOUN": "noun", "NB": "noun", "NK": "noun", "NM": "noun", "NW": "noun", "NY": "noun",
       "ND": "noun", "NKA": "noun", "NCF": "noun", "ADJ": "adj", "ADV": "adv", "NUM": "num", "PP": "postp",
       "POST": "postp", "PRON": "pron", "PRO": "pron", "PR": "pron", "PN": "pron", "DEM": "demonstrative",
       "INTERR": "interr", "CONJ": "conj", "CONN": "conj", "INTERJ": "interj", "IND": "indecl",
       "INDECL": "indecl", "SX": "suffix", "PX": "prefix", "IX": "affix", "AX": "affix", "NEG": "neg",
       "PARTICLE": "part", "PRTCL": "part", "PRT": "part", "PARC": "part", "CAUS": "caus", "ONOM": "onomatopoeia"}
VERB = re.compile(r"V(?:[TI]{0,2}|X)?[CN]?[12]?(?:IRR|PAS)?")
LANGUAGES = {"Kh": "Kharia", "Sa": "Santali", "Mu": "Mundari", "So": "Sora", "Gu": "Gutob", "Re": "Remo",
             "Go": "Gorum", "Gt": "Gtaʔ", "Ju": "Juang", "Kw": "Korwa", "H": "Hindi", "Hi": "Hindi",
             "Or": "Oriya", "O": "Oriya", "B": "Bengali", "Sk": "Sanskrit", "Skt": "Sanskrit", "Nep": "Nepali",
             "Khm": "Khmer", "Nic": "Nicobarese", "Bahn": "Bahnar", "Khs": "Khasi", "Pal": "Palaung",
             "De": "Desia", "Des": "Desia", "Engl": "English", "Eng": "English", "Tel": "Telugu",
             "Tam": "Tamil", "Sad": "Sadani", "As": "Assamese", "Pk": "Prakrit", "Pkt": "Prakrit",
             "Pers": "Persian", "Port": "Portuguese", "Kur": "Kurux", "Malt": "Malto",
             "MuN": "Naguri Mundari", "MuH": "Hasada Mundari", "HoB": "Ho", "KJ": "Kharia-Juang", "IA": "Indo-Aryan"}
DONOR = re.compile(r"\W*(?:Loan|IA|Des?|Or|O|H|Hi|Hindi|Skt?|B|Engl?|English|Marathi|Tel|Sad|Nep|Pers|"
                   r"Port|Arabic|Oriya|Desia)\b\.?\s*(?:\(\?\)|\?)?")
# "??" that doubts one item of a list and leaves the rest standing: "So.<sata>??, B.<chata>", "Ho<hake>, ??<duba>".
ITEM_DOUBT = re.compile(r"<[^<>]*>|`[^`]*?'(?!\w)|(?:(?<=[^\s!|*@$({#?])|(?<=[,;] )|(?<= )(?=\?+,)|"
                        r"(?<=[*$])(?=\?+(?:[A-Z][A-Za-z]{0,3}\.?)?<))\?{2,}(?![?)])(?P<close>(?=[\s,.;:}\]]|$))?")
COMPARED = re.compile(rf"(?:{'|'.join(sorted(set(LANGUAGES.values()), key=len, reverse=True))}),? \S")
ONLY_FORMS = re.compile(r"(?:\??<[^<>]*>(?:\([^()?]*\))?(?:\?|\s*\(\?\))?\s*[,;/]?\s*)+\.?")  # a remark that names nothing but forms
KIND = re.compile(r"(?:(Onom\w*)|Redupl?\w*)\b\W*")  # what kind of word it is, among the comparisons
INDEX_WORDS = re.compile(r"(?:\^+[\w'-]+[,.;?\s]*)+")  # "^bird." after the gloss, for the archive's own index
# Queries of the archive's editors about their own layout or analysis, not about form or meaning.
LAYOUT_QUERY = re.compile(
    r"(?i)subent|example|head\?|split|\bcuts?\b|\bvar|format|anal|pattern|etym|\bid\b|\badd\b|not in de|zap|"
    r"class|\badj|\badv|noun|plur|caus|subj|inter\?|gr\?|recipr|loan|lok|sent\.|\bdem|echo|idiom|partic|v2|"
    r"revise|cf|xref|order|here|previous|orig\.? as|combin|infl|prefix|suffix|dial|syn\b|redup|recip|"
    r"productive|compound|citation|correspond|why |where")
WORDS = {"Nom.": "nominal", "Caus.": "causative", "Pl.": "plural", "Fem.": "feminine", "Masc.": "masculine",
         "Syn.": "synonym", "Ant.": "antonym", "Gen.": "genitive", "Loc.": "locative", "Acc.": "accusative",
         "Cf.": "cf.", "E.g.": "e.g.", "Ex.": "e.g.", "See": "see", "Lit.": "literally", "Dial.": "dialect",
         "Var.": "variant", "Orig.": "original"}
SENTENCE = re.compile(r"(?<!\w)(?:Nom\.|Caus\.|Pl\.|Fem\.|Masc\.|Syn\.|Ant\.|Gen\.|Loc\.|Acc\.|Cf\.|E\.g\.|Ex\.|See |"
                      r"Lit\.|Dial\.|Var\.|Orig\.)")
# Labels inside the commentary, and what the editors wrote there to themselves.
LABELS = {"NCF": "combining form", "CF": "combining form", "FF": "full form", "CAUS": "causative", "PRON": "pronoun",
          "ADJ": "adjective", "ADV": "adverb", "INTERJ": "interjection", "EXCLAM": "exclamation", "BOUND": "bound form",
          "ONOM": "onomatopoeic", "IA": "Indo-Aryan", "NHZ": "N. H. Zide",
          **{word: word.lower() for word in ("VERB", "PREPOSITION", "PLURAL", "SUFFIX", "PARTICLE", "NEGATIVE",
                                             "CONDITIONAL", "PARTICIPLE", "IDIOM")}}
PHONOLOGY = re.compile(r"Phonology:[^%]*?(?=%|\?\?[A-Z]|$)")  # sound rules, as "nD ~ ND ~ *N ~ n"
EDITORIAL = re.compile(r"CHECK HEADWORD|SEE FILE.*|; REGEN.*|\[\[NEWLY FETCHED.*|\?* ?phonotactics\b\?*|"
                       r"but this does not exist otherwise.*|\?assuming .*|\(ND/nd\?\)|\bLDLL\b|ill\. Elwin.*|"
                       r"\(latter var\. not hw yet\).*|^(?:An or an|ID)\W*$|"
                       r",? ?\bcf\. \d+[a-z]?(?:(?:, |-)\d+[a-z]?)*\.?\s*$|(?<=cf\. )\d+[a-z]? (?=<)|^analysis\W*$")
NAME = re.compile(r"(?:man|woman|boy|girl)'s \^?(?:nick)?\^?name|proper name|goddess")  # among the noun phrases, {NP}
PLACEHOLDERS = {"X", "x", "G", "g", "F", "di"}  # the archive's stand-ins for a missing gloss
# Slips of the printed text, most of them a lost delimiter. The text files keep what is printed.
REPAIRS = {
    "gutob": {"<sopna sob. sob>": "<sopna sob.sob>", "{N. `a ^rope, a ^sling, a ^net'.": "{N} ``a ^rope, a ^sling, a ^net''.",
              "``^rectum. Cf. <mula>": "``^rectum''. Cf. <mula>", "<g[in]ir>. N}": "<g[in]ir> {N}",
              "<zo~ki>. NB}": "<zo~ki> {NB}", "o?~-Doi>": "o~?-Doi>", "``^armpit. ??recte": "``^armpit''. ??recte",
              "#8720.        ; ": "#8720.\n", "`to not be. !": "`to not be'. !", "cloth, etc.. !<maj": "cloth, etc.'. !<maj",
              "_#V0345": "@V0345", "over'. V0698": "over'. @V0698", "xDMKbefore": "before",
              "animate N or PRON": "animate noun or pronoun",
              "!in . @": "@", "!etc. @": "@", "!dial. ": "!dialectal. ", "??M|F.": "", "!inanimate (k+a~g)": "!inanimate (<k+a~g>)", "{#Bhat. Gender.": "",
              "!first two inanimate, last two animate": "!<-Di?>, <Di?-ke> inanimate, <-nu-Di?>, <Di?-ke> animate",
              "*cf. De.<zvai~>": "*De.<zvai~>", "!<bi+ren>": "!<bi-ren>", "*<nOk>(GM)": "*De.<nOk>(GM)"},
    "juang": {"<kaR~a>,H o<kaNa>": "<kaR~a>,<kaNa>", "<sUndArA>(beautiful)": "<sUndArA> `beautiful'", "<ObLeb->M)": "<ObLeb->(M)", "``^courtyard [K], ^door [MP]. Cf.": "``^courtyard [K], ^door [MP]''. Cf.",
              "ripe ^fruit. *Kh.": "ripe ^fruit''. *Kh.", "ripe ^fruit [M]. *Kh.": "ripe ^fruit [M]''. *Kh.",
              "``^cooked'?. *H.": "``^cooked''?. *H.", " Syn. 0.": "", "(older than speaker[P],": "(older than speaker) [P],",
              "^idol'''": "^idol''", "``bachelors''. ^dormitory": "``bachelors' ^dormitory",
              "in the village'.": "in the village''.", "<biri'd>''. {ADJ} ``prob. ": "<biri'd>. |prob. ", "<dvarA>'": "<dvarA>",
              "_#H.<jvArA>": "Cf. H.<jvArA>", "``??', <lur>(:)'": "``??''", "``??', <luD>(:)'": "``??''",
              "Semantics cf. DED, etc.; ": "", "H. kOa>": "H. <kOa>", "<panO}": "<panO>", ">/-tAm>": "/-tAm>",
              "leucXryphXs": "leucoryphos", "<dOrPONO>": "<dOrpONO>", "Mu., He??<": "Mu., Ho??<", "; B??.<": "; B.??<",
              "*$Nom. with infix <[Vn]> of <jOg->(:) `to sweep'; So.": "|nominal with infix <[Vn]> of <jOg->(:) `to sweep'. *So.",
              "+NCF <-luD>(:), <-lur>(:). NCF. `^ear'.": "|NCF <-luD>, <-lur>.", "+NCF <-lur>(:), <-luD>(:).": "|NCF <-lur>, <-luD>.",
              "!`Sal tree [M]'. ": "", "H. Sk.<svadU>": "H., Sk.<svadU>", "#4790.#?? <sanO": "#4790.\n<sanO",
              "*$<-rui> `?'; Sa.": "|<-rui> `?'. *Sa.", "*<-rui> `?'; Sa.": "|<-rui> `?'. *Sa.", ", ??-etc.": ", etc.", "*Anal.??; H.": "*H.", "|Anal??.": "|.", "*$I.e. <": "|<"},
    "korku": {"<u<i~ta>": "<ui~ta>", "<cikha> echo form. ^everywhere.": "<cikha> echo form.",
              "``to ^bring''. |With <l> mode (see supp. 6). {V2} ``to ^take''. |With <y> mode (see supp. 6).":
              "``to ^bring (with the l mode); to ^take (with the y mode)''.", "#16521.o <puri koro>": "<puri koro>", "your parents' curse": "your parents’ curse"},
    "remo": {"``^!applied": "``''. !applied", "{ADJ ``": "{ADJ} ``", "<lekhon-kaRi.": "<lekhon-kaRi>.",
             "hubrsoso/da''": "hubrsoso/da", "<Danay-e). |": "<Danay-e>. |", "?original unclear": "??original unclear", "!L ": "!", "!L?.": "*Loan?.",
             "`bird of prey'. ^bird.": "`bird of prey'.", "Eng. <semuk'": "E.g. <semuk'", "*{Des.<penDom>": "*Des.<penDom>", "*poss. loan from Or.<pahiba>": "*?Or.<pahiba>", "fishhook' (si'->(B)": "fishhook' (<si'->(B)"},
    "sora": {"{X} ``^squishy''. !ind.": "{IND} ``^squishy''.", "!R?.": "", "!mng?.": "??meaning?.",
             "the man who limp''. !s.": "the man who limps''.", "``dried slices''. of mango.": "``dried slices of mango''.", "!s. #7190.": "#7190.", "{^for, ^do, to be ^up_to} ``!wegen''": "{X} ``^for, on ^account of (German wegen); to ^do, to be ^up_to''",
             "Prater 197ff., pl. ??(p. 177)": "Prater 197ff., pl. (p. 177)", "ch. 10; 1951: ch. ??)": "ch. 10)",
             "be ^alone_!cf. <AnsOj?,ansojAn>''.": "be ^alone''. Cf. <AnsOj?>, <ansojAn>.", "``to ^amuse. ??ter?": "``to ^amuse''.",
             "<gaj(sic?)-saG-gaj>": "<gaj-saG-gaj>", "{AsOG-taG-ab>(L)": "<AsOG-taG-ab>(L)", "<eRAGOr>)": "<eRAGOr>", "<Olay>) {N}": "<Olay> {N}",
             "{N} (1) ``^leaf''": "{N} ``^leaf''", "``X''. !ACCUSATIVE CASE.": "``accusative case''.",
             "^infatuated (#R)''": "^infatuated''",
             "<OnDOD-le>(L);. cf. Sogad dialect <kOnDOta>; cf. <OnDOD-le>,,<kOnDOD-le> upward) {ADV}":
             "<OnDOD-le>(L) {ADV}",
             # second senses, which the archive prints after the compounds of the first
             "#50072. (2) ``^page, ^paper, ^letter, ^book''. <iD-Ol>":
             "#50072.\n<Ol>\\\\<Ola>(LMy) {N} ``^page, ^paper, ^letter, ^book''\n<iD-Ol>",
             "?? #40193. (2) ``": "#40193.\n<Ola>//<Ol>(@) {N} ``", "`ola leaf'. {V(lay)}": "`ola leaf'.\n{V(lay)}",
             "#49020. (2) {SX}": "#49020.\n<-JEn> {SX}", "`my house'. <DOG-JEn>": "`my house'.\n<DOG-JEn>",
             "<JEn-i> (1) {PRON}": "<JEn-i> {PRON}",
             "<tAb+b-Da>(My) {V(liJ)} ``id.,": "<tAb+b-Da>(My) {V(liJ)} ``to sink, to be immersed, to drown,",
             "``id., spec. in water": "``to sink something, to immerse, to drown (tr.), spec. in water",
             "made of <s.>": "made of <sun.sun-Ab>", "to ????OCATIVE PARTICLE": "vocative particle??",
             "<(God)?s wounds>": "(God)’s wounds", "carry-give-''": "carry-give''", "^carry-^give-''": "^carry-^give''", "2nd pl. <amben>": "2nd pl. (<amben>", "[kAJiD>": "<kAJiD>", "Bil. (am>": "Bil. <am>",
             "{AbmAG-bOj>": "<AbmAG-bOj>", "<D[An]Oj>,d[An]Oj.dOj>": "<D[An]Oj>, <D[An]Oj.DOj>",
             "!(is latter var. @?)??.": "", "!(is <A-mAG> @?; cf. mAG-JEn (?))??.": "",
             "''. V(liJ) ``": "''. {V(liJ)} ``", "!s[An]Ad-da?.": "!<s[An]Ad-Da>?.",
             "<jaba> come on!to many, <jai> come on!to one": "<jaba> `come on!' to many, <jai> `come on!' to one",
             "{V(lay)} (1) ``to hit a target, to strike home, to catch something precisely''; (2) ``(fig.)":
             "{V(lay)} ``to hit a target, to strike home, to catch something precisely; (fig.)",
             "{INTERJ} (1) (with question intonation) ``okay?, is that okay?''. (2 ) (with declarative intonation) ``^okay, ^all_right''. !Syn.":
             "{INTERJ} ``okay?, is that okay? (with question intonation); ^okay, ^all_right (with declarative intonation)''. Syn.",
             "<jaba> come on! to many, <jai> come on! to one": "<jaba> `come on!' to many, <jai> `come on!' to one",
             "*<ej> cf. Gu.<ij>? feces": "|<ej> cf. Gu.<ij>? `feces'", "Sa.<a?> bow.": "Sa.<a?> `bow'.",
             "Kh.<ba?> paddy.": "Kh.<ba?> `paddy'.", "<Er> three?.": "<Er> `three?'.",
             "<tiD> bird, <OGgEr> male, <amOn-sel>": "<tiD> `bird', <OGgEr> `male', <amOn-sel>",
             "!nonfinite V or ADV??": "!nonfinite verb or ADV??"},
}

CONSONANTS = {"D": "ḍ", "T": "ṭ", "R": "ṛ", "N": "ṇ", "L": "ḷ", "G": "ŋ", "J": "ñ", "O": "ɔ", "E": "ɛ",
              "A": "ə", "I": "ɪ", "U": "ʊ", "S": "ṣ", "$": "ś", "?": "ʔ", "'": "ʔ", "@": "ə", "w": "v", "Y": "y",
              "+": "ɨ", "~": "\u0303", ":": "\u0304", "[": "", "]": "", ".": "-", "=": "-"}


def letters(text: str) -> str:
    """The archive's ASCII as the letters that Jambu displays (see README.md for the evidence)."""
    text = re.sub(r"(?<=[a-zA])H", "ḥ", re.sub(r"(?<=[kgcjTDtdpb])h", "ʰ", text))
    text = re.sub(r"\.{2}", ".", re.sub(r"\s*=\s*", "=", text))
    return unicodedata.normalize("NFC", "".join(CONSONANTS.get(char, char) for char in text))


def records(name: str) -> list[dict]:
    """Join the printed lines of each record; a line-final hyphen always belongs to the form."""
    found, lines, page = [], [], None

    def flush():
        if lines:
            raw = lines[0][1]
            for _, line in lines[1:]:
                raw += line if raw.endswith("-") else " " + line
            for old, new in REPAIRS[name].items():
                raw = raw.replace(old, new)
            raw = re.sub(r"\(\((\^[^()]*)\)\)", r"(\1)", raw)  # an added index word
            for piece in re.split(r"(?<=\d\.)(?=[?+]+<)|\n", raw):
                found.append({"page": lines[0][0], "raw": piece})
            lines.clear()

    for line in (HERE / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        if marker := re.fullmatch(r"=== page (\d+)", line):
            page = int(marker[1])
        elif not line.strip():
            flush()
        else:
            lines.append((page, line.strip()))
            if RECORD_END.search(line):
                flush()
    flush()
    return found


def parse(record: dict) -> dict:
    """Split a record into head forms, senses and commentary without interpreting them."""
    raw = record["raw"].split("%% <")[0] if record["raw"].startswith("<") else record["raw"]
    position = match.end() if (match := PREFIX.match(raw)) else 0
    heads, separator = [], ""
    while match := HEAD.match(raw, position):
        witness = (match["witness"] or "") + (match["late"] or "")
        heads.append({"form": match["form"].strip(), "witness": witness, "mark": match["mark"],
                      "separator": separator})
        position = match.end()
        if bracket := BRACKET.match(raw, position):
            heads[-1]["bracket"], position = bracket[1], bracket.end()
        if not (match := SEPARATOR.match(raw, position)):
            break
        separator, position = match[1], match.end()
    if match := re.compile(r"\s*:(?!\w)").match(raw, position):
        position = match.end()
    if heads and (match := re.compile(r"[^{}<|*!@#`]{1,24}(?=\{[A-Z?])").match(raw, position)) and match[0].strip():
        heads[-1]["mark"] += "?" * ("??" in match[0])  # an editor's query between form and label
        position = match.end()
    end = RECORD_END.search(raw)
    raw = raw[:end.start()].rstrip() if end else raw
    senses = []
    while (match := SENSE.match(raw, position)) and (match["pos"] is not None or match["gloss"] is not None):
        if match["gloss"] is None and (lame := LAME_SENSE.match(raw, position)):
            match = lame
        senses.append((match["pos"] or "", match["gloss"] or ""))
        position = match.end()
    if not senses and (match := LAME_SENSE.match(raw, position)):
        senses, position = [(match["pos"] or "", match["gloss"])], match.end()
    rest = raw[position:]
    if senses:
        for later in LATER_SENSE.finditer(rest):
            senses.append((later["pos"], later["gloss"]))
        rest = LATER_SENSE.sub(". ", rest)
    return {**record, "id": end[1] if end else "", "heads": heads, "senses": senses, "rest": rest.strip()}


def segments(rest: str) -> list[tuple[str, str]]:
    """Commentary as (marker, text); markers inside <forms> and `quotes' do not count."""
    rest = PHONOLOGY.sub("", rest)
    rest = ITEM_DOUBT.sub(lambda m: m[0] if m[0][0] in "<`" else
                          " " * (m.string[m.start() - 1] not in " *$") + "(?)" + " " * (m["close"] is None), rest)
    found, marker, start, index = [], "", 0, 0
    while index < len(rest):
        if rest[index] == "<" and (end := rest.find(">", index)) > 0:
            index = end + 1
            continue
        if rest[index] == "`" and (end := re.compile(r"'(?!\w)").search(rest, index)):
            index = end.end()
            continue
        fresh = index == 0 or rest[index - 1] in " .)]'>"
        token = ""
        if query := re.compile(r"\?{2,}(?=\))").match(rest, index):  # "(form??)" doubts the form, not the entry
            index = query.end()
            continue
        if rest.startswith("??", index):
            token = "??"
        elif rest[index] in "|!":
            token = rest[index]
        elif rest.startswith("{#", index):
            token = "*"
            index += 1
        elif rest[index] == "*" and fresh and re.match(r"\*[\\^$?~*]*(?:[A-Z]|perh|prob|poss|form|\(?\?)", rest[index:]):
            token = "*"
        elif rest[index] == "@" and re.match(r"@[@*]*[A-Z\d:(.*,?]", rest[index:]):
            token = "@"
        elif rest[index] == "%" and re.match(r"%\d+v?\.", rest[index:]):
            token = "%"
        elif index and rest[index - 1] == " " and SENTENCE.match(rest, index):
            compared = re.match(r"Cf\.\s*([A-Z][a-z]{0,3})\.?\s*<", rest[index:])
            token = "*" if compared and compared[1] in LANGUAGES else "." if marker != "??" else ""
            if token:
                found.append((marker, rest[start:index]))
                marker, start = token, index
                index += 1
            else:
                index += 1
            continue
        if token:
            found.append((marker, rest[start:index]))
            index += len(token)
            marker, start = token, index
        else:
            index += 1
    found.append((marker, rest[start:]))
    return [(mark, text.strip()) for mark, text in found if re.search(r"[\w<]", text)]


def comparisons(notes: str, etymology: str) -> tuple[str, str, list[str]]:
    """Some records leave out the asterisk before their comparisons, which then end the notes."""
    if loan := re.fullmatch(r"(?:(.*); )?([A-Z][\w-]+) loan(\?)?", notes):  # "English loan"
        return (loan[1] or "", etymology or f"{'Perhaps from' if loan[3] else 'From'} {loan[2]}",
                ["loanword"] + ["uncertain"] * bool(loan[3]))
    parts = notes.split("; ")
    start = len(parts)
    while start and COMPARED.match(parts[start - 1]):
        start -= 1
    listed = "; ".join(parts[start:])
    words = set(re.findall(r"\w+", listed))
    if len(words - set(re.findall(r"\w+", etymology))) > len(words) / 2:  # not a copy of the same list
        etymology = f"{etymology}; {listed}" if etymology else f"Cf. {listed}"
    return "; ".join(parts[:start]), etymology, []


def closed(text: str) -> str:
    """Close a bracket that the archive leaves open, and drop one that nothing opened."""
    kept, awaited = [], []
    for char in text:
        if char in "([":
            awaited.append(")" if char == "(" else "]")
        elif char in ")]":
            if char not in awaited:
                continue
            awaited.remove(char)
        kept.append(char)
    return "".join(kept) + "".join(reversed(awaited))


def readable(text: str) -> str:
    """Commentary or gloss text with its forms in Jambu's letters and the archive's markup removed."""
    text = re.sub(r"(?<=>)Ram\b\.?", " (Ramamurti)", EDITORIAL.sub("", text))
    text = re.sub(r"\bEngl?\.?\s*((?:\([a-z]+\) ?)?)<([^<>]*)>", r"English \1\2", text)  # not in the archive's letters
    text = re.sub(r"\{[^{}]*\}\s*(?=`)|(?<=>)(?:[A-Z]{1,3}|[A-Z]\d+|My|Mon(?:osi)?)\b|\s*\[[:*]\]", "", text)
    text = re.sub(r"(?<=>)\s*V[A-Z]{1,3}(?:\(-\w+\))?(?=\s+`)", "", text)  # the class of a cited verb
    text = re.sub(r"(?<![\w<>])'([^'`<>]+)'(?!\w)", r"`\1'", text)
    text = re.sub(r"\[([^\[\]]*(?:[a-z][?~]|[a-z]'?[TDRNLGJOEA])[^\[\]]*)\]", lambda m: f"[{letters(m[1])}]", text)
    text = re.sub(r"[\\^]+([VCK]\d+)", r"Munda Etyma \1", re.sub(r"<\[([^\[\]<>]+)\]>", r"<-\1->", text))
    text = re.sub(r"(?<![A-Z]\.)\b([A-Z][a-zA-Z]{0,3})\.?(?:\([A-Z]{1,3}\))?"
                  r"(?=\s*(?:\(\?\)\s*)?(?:[~$?*]*<|[,;`]|\.?\s*$))",
                  lambda m: LANGUAGES.get(m[1], m[0]), text)
    text = re.sub(r"(?<=>)\((?:[A-Z][A-Za-z]{0,3}\d*|[:*])\)[A-Z]?|(?<=>)[A-Z]\b|(?<=[a-z])\([A-Z]{1,3}\d?\)", "", text)
    text = re.sub(r"\s*\\+\s*(?=<)", " / ", re.sub(r"<[?\s]*>", "", text))
    text = re.sub(r"(?<=[\w.])(?=[~$*]*<)", " ", re.sub(r"^\s*\^\d+\w?\.?", "", text))
    text = re.sub(r"<[^<>]*>|[^<>]+", lambda m: m[0] if m[0].startswith("<") else
                  re.sub(r"~(?=\s*$)|[$^\\](?=[A-Z*?^\\(]|$)", "", m[0]), text)
    text = re.sub(r"\b[A-Z]{2,}\b(?![^<>]*>)", lambda m: LABELS.get(m[0], m[0]), text)
    text = re.sub(r"<+([^<>]*)>+", lambda m: letters(m[1]) if m[1].strip() else "", text)
    text = re.sub(r"``?(.*?)''?(?!\w)", lambda m: f"‘{m[1]}’" if m[1].strip(" ?") else "", text)
    text = re.sub(r"(?<![\w-])([A-Za-z])(\w*[a-z][TDRNLG]\w*)", lambda m: m[1] + letters(m[2]), text)
    text = re.sub(r"[<>{}`]|''", "", text.replace("->", "→").replace("|", "/"))
    text = text.replace("^", "").replace("_", " ").replace("%", "").replace("\\", " / ")
    text = re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"\?{2,}", "?", re.sub(r"\s+", " ", text)))
    text = re.sub(r"([,;])(?:\s*[,;])+\s*|(?<=’)(,)(?=\w)|(;)(?=\w)", lambda m: f"{m[1] or m[2] or m[3]} ",
                  re.sub(r"\(\s*\)", "", text.replace("vb. noun", "verbal noun")))
    return closed(text.strip(" .;:,|"))


def other_forms(text: str, heads: list[dict]) -> str:
    """A remark that is only a form: the head form cut into its parts, or another form of the word."""
    known = {fold(head["form"]): len(re.findall(r"[-.\[]", head["form"])) for head in heads}
    forms = [form.strip() for part in re.findall(r"<([^<>]*)>", text) for form in part.split(",")]
    if all(fold(form) in known for form in forms):
        cut = any(len(re.findall(r"[-.\[]", form)) > known[fold(form)] for form in forms)
        return "analysis: " + readable(re.sub(r"(?<=\w)\[|\](?=\w)", "-", text)) if cut else ""
    others = readable(re.sub(r"<([^<>]*)>(?:\([^()]*\))?", lambda m: "" if m[1] in
                             {head["form"] for head in heads} else m[0], text))
    return f"cf. {others}" if others else ""


def commentary(rest: str, heads: list[dict]) -> tuple[str, str, list[str], list[str]]:
    """(notes, etymology, tags, item numbers) from the commentary of one copy of a record."""
    notes, etymology, tags, items = [], [], [], []
    for marker, text in segments(rest):
        if marker == "@":
            items += re.findall(r"\b[A-Z]?\d+[a-z]?\b", text)
            continue
        if marker == "%" or not marker and INDEX_WORDS.fullmatch(text):
            continue
        if marker == "??":
            if not LAYOUT_QUERY.search(text):
                tags.append("uncertain")
            continue
        if marker == "*" and (kind := KIND.match(text)):
            tags.append("onomatopoeia" if kind[1] else "reduplicated")
            text = text[kind.end():]
        shown = other_forms(text, heads) if marker == "!" and ONLY_FORMS.fullmatch(text) else readable(text)
        if not re.search(r"\w", shown):
            continue
        if marker == "*":
            donor = DONOR.match(text)
            if donor:
                tags.append("loanword")
                if "?" in donor[0]:
                    tags.append("uncertain")
            if donor and not re.search(r"<[^<>]*\w[^<>]*>", text):
                shown = "Marked as a loanword" if shown.startswith("Loan") else (
                    ("Perhaps from " if shown.startswith("?") else "From ") + shown.lstrip("? ").removesuffix(" loan"))
            elif donor and text.startswith(";", donor.end()):  # the donor first, then what else compares
                shown = (f"{'Perhaps from' if '?' in donor[0] else 'From'} {readable(donor[0]).strip(' ?()')}; "
                         f"cf. {readable(text[donor.end():])}")
            else:
                shown = re.sub(r"^\?\s*(?=\w|-)", "perhaps ", shown)
                if not re.match(r"(?i)cf\.|from |perh|prob|poss|form ", shown):
                    shown = f"cf. {shown}"
            etymology.append(shown[0].upper() + shown[1:])
        elif marker == "|":
            notes.append(f"analysis: {re.sub('^Cf', 'cf', shown)}")
        else:
            first = SENTENCE.match(text)
            if first and first[0].strip() in WORDS:
                shown = f"{WORDS[first[0].strip()]} {readable(text[first.end():])}".strip()
                if shown in WORDS.values():
                    continue
            notes.append(shown)
    return "; ".join(notes), ". ".join(etymology), tags, items


def grammar(label: str) -> tuple[list[str], list[str]]:
    """Tags and readable leftovers (verb class, causative base) of one POS label."""
    tags, notes = [], []
    outer = re.sub(r"\(.*?\)\)?|\bof\b.*", " ", label)
    for token in re.findall(r"[A-Z]+[12]?", outer):
        if token in POS:
            tags.append(POS[token])
            tags += {"NK": ["kinship"], "NKA": ["kinship"]}.get(token, [])
        elif VERB.fullmatch(token):
            tags.append("verb")
            tags += [name for letter, name in (("T", "tr"), ("I", "intr")) if letter in token[:3] and "IRR" not in token]
            if token[-1] in "12":
                notes.append(f"verb class {token[-1]}")
        elif token in ("VP", "NP", "PH", "PHRASE"):
            tags += [{"V": "verb", "N": "noun"}.get(token[0], ""), "multiword-expression"]
    inner = " ".join(re.findall(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)", label))
    if re.search(r"\bCAUS\b", label):
        tags.append("caus")
        if base := re.search(r"(?i)caus\.? of (<[^<>]*>.*)", label):
            notes.append(f"causative of {readable(base[1].rstrip(')'))}")
    if tags and tags[0] == "verb" and (kind := re.match(r"\(?-?([a-z]+[JE]?)\)?(?:$|[,|])", inner)):
        notes.append(f"verb class -{letters(kind[1])}")
    if "NCF" in label:
        notes.append("combining form")
    return [tag for tag in tags if tag], notes


def joined(first: str, second: str) -> str:
    """Two witness labels as one, each letter once."""
    return "".join(dict.fromkeys(re.findall(r"My|[A-Z][a-z]*\.?\d*|[^A-Za-z]", first + second)))


def witnesses(text: str) -> set[str]:
    text = re.sub(r"Bo\.\d+|LS\d+|[EH]\d[\d,]*|\(.*?\)|My|[^A-Za-z]", lambda m: "Y" if m[0] == "My" else "", text)
    return set(re.sub(r"[a-z\d]", "", text))


def queried(gloss: str) -> str:
    """The editors' question mark as "(?)" after the words it doubts: "?jail", "night(?)", "silently ?"."""
    gloss = re.sub(r"(?<!\w)\?(?=[A-Za-z])([^,;()]*[^,;()\s])", r"\1 (?)", gloss)
    return re.sub(r"(?<!\bof)(?<!\bis),? +\?$|(?<=\w)\(\?\)", " (?)", gloss)


def gloss_for(gloss: str, own: set[str]) -> str:
    """Drop gloss parts that the archive labels, as in ``above [K]; sky [MP]'', for other witnesses."""
    if not re.search(r"\[[A-Z]+\d*\]", gloss):
        return gloss
    kept = []
    for group in split_top_level(gloss, ";"):
        labels = re.findall(r"\[([A-Z]+)\d*\]", group)
        whole = len(labels) == 1 and re.search(r"\[[A-Z]+\d*\]\W*$", group)
        parts = [group] if whole and ";" in gloss else split_top_level(group, ",")
        chosen = [re.sub(r"\s*\[[A-Z]+\d*\]", "", part) for part in parts
                  if not own or not (found := re.findall(r"\[([A-Z]+)\d*\]", part))
                  or own & set("".join(found))]
        if chosen:
            kept.append(", ".join(chosen))
    return "; ".join(kept) or re.sub(r"\s*\[[A-Z]+\d*\]", "", gloss)


def paired(text: str, index: int) -> str:
    """Pick one side of paired masculine|feminine glosses and labels."""
    return re.sub(r"([^\s()|,]+)\|([^\s()|,]+)", lambda m: m[index + 1], text)


def expand(heads: list[dict]) -> list[dict]:
    """Give every head form its witness, its place in a pair and whether it is a combining form."""
    found = []
    for index, head in enumerate(heads):
        for side, form in enumerate(re.split(r"\s*\|\s*|(?<=-ge) = |(?<=[a-zA-Z]) = (?=\S+[-+ ][lr])", head["form"])):
            witness = head["witness"] or next((later["witness"] for later in heads[index:] if later["witness"]), "")
            place = side if "|" in head["form"] else 1 if head["separator"] == "|" else 0
            readings = optional(form.replace("(-)", "-"))  # -(ba) leaves no hyphen behind
            readings = [readings[0], *(reading.rstrip("-") for reading in readings[1:])]
            found += [{**head, "form": reading, "witness": witness, "side": place} for reading in readings]
    for index, head in enumerate(found):  # full//combining and combining\\full
        if head["separator"].startswith("/"):
            for later in found[index:]:
                later["combining"] = True
        elif head["separator"].startswith("\\"):
            for earlier in found[:index]:
                earlier["combining"] = True
    return found


def fold(form: str) -> str:
    return re.sub(r"[^a-z?'+]", "", form.lower())


def fullness(copy: dict) -> tuple:
    glosses = [gloss for _, gloss in copy["senses"] if re.search(r"[A-Za-z]", gloss)]
    return bool(glosses), copy["id"].endswith("1"), len("".join(glosses)), len(copy["rest"])


def lexemes(name: str) -> tuple[list[list[dict]], list[dict]]:
    """Group the copies of each lexeme; a serial used for unrelated words gives several groups."""
    serials, loose = defaultdict(list), []
    for record in map(parse, records(name)):
        if record["heads"]:
            serials[record["id"][:-1] if record["id"] else f"unnumbered:{record['heads'][0]['form']}"].append(record)
        else:
            loose.append(record)
    groups = []
    for serial, copies in serials.items():
        parts: list[list[dict]] = []
        for copy in copies:
            shapes = {fold(head["form"]) for head in copy["heads"]}
            for part in parts:
                if shapes & {fold(head["form"]) for other in part for head in other["heads"]}:
                    part.append(copy)
                    break
            else:
                parts.append([copy])
        for number, part in enumerate(parts):
            for copy in part:
                copy["key"] = f"{name}-mla2004:{serial}" + (f":{'bcdefg'[number - 1]}" if number else "")
            groups.append(sorted(part, key=fullness, reverse=True))
    merged: dict[frozenset, list[tuple[set, list[dict]]]] = defaultdict(list)
    for part in groups:  # the same record is sometimes printed again under another serial, or without its last senses
        meanings = {re.sub(r"[^a-z]", "", gloss.lower()) for _, gloss in part[0]["senses"]} - {""} or {part[0]["key"]}
        same = merged[frozenset(head["form"] for head in part[0]["heads"])]
        for number, (known, copies) in enumerate(same):
            if meanings <= known:
                copies.extend(part)
                break
            if known < meanings:
                same[number] = (meanings, [*part, *copies])
                break
        else:
            same.append((meanings, part))
    return [copies for same in merged.values() for _, copies in same], loose


def prepare(name: str) -> tuple[list[list[str]], list[dict]]:
    language, source, installed, _ = FILES[name]
    groups, loose = lexemes(name)
    rows = []
    audit = [{"record": f"{name}:page {item['page']}", "raw": item["raw"], "keys": [],
              "status": "excluded", "reason": "editorial text without a head form"} for item in loose]
    for copies in groups:
        main = copies[0]
        entry = {"record": f"{name}:{main['id'] or main['key']}", "page": main["page"], "raw": main["raw"], "keys": []}
        audit.append(entry)
        audit += [{"record": f"{name}:{copy['id']}", "page": copy["page"], "raw": copy["raw"], "keys": [],
                   "status": "copy", "same_as": entry["record"]} for copy in copies[1:]]
        senses = [(pos, gloss) for pos, gloss in main["senses"] if re.search(r"[A-Za-z]", gloss)]
        if not senses:
            entry.update(status="excluded", reason="heading, affix or comment without a gloss")
            continue
        if all(re.fullmatch(r"S", pos) for pos, _ in senses):
            entry.update(status="excluded", reason="example sentence, not a lexeme")
            continue
        heads, seen = [], {}
        for copy in copies:
            for head in expand(copy["heads"]):
                if head["form"] in seen or not re.search(r"\w", head["form"]):
                    earlier = seen.get(head["form"], head)
                    earlier["witness"] = joined(earlier["witness"], head["witness"])
                    continue
                seen[head["form"]] = {**head, "witness": joined(head["witness"], "")}
                head = seen[head["form"]]
                heads.append(head)
        notes, etymology, tags, items = commentary(main["rest"], main["heads"])
        for copy in copies[1:]:
            more, other, extra, numbers = commentary(copy["rest"], copy["heads"])
            notes, etymology = notes or more, etymology or other
            tags += [tag for tag in extra if tag == "loanword" and other == etymology]
            items += numbers
        notes, etymology, extra = comparisons(notes, etymology)
        known = {f"see {letters(head['form'])}" for head in heads}  # "see X" from a copy listed under its variant
        notes = "; ".join(note for note in notes.split("; ") if note not in known)
        tags += extra
        full = [head for head in heads if not head.get("combining")] or heads
        base = None
        for head in [*full, *(head for head in heads if head not in full)]:
            own = witnesses(head["witness"])
            if "*" in head["mark"] or head["witness"].strip("()") == "*":
                entry.setdefault("left_out", []).append([head["form"], "reconstructed by the editors"])
                continue
            if installed and (own and own <= set(installed) or not own and re.search(r"[:]", head["witness"])
                              or not own and re.search(r"\d", head["witness"])):
                entry.setdefault("left_out", []).append([head["form"], f"witness {head['witness'] or 'none'}"])
                continue
            glosses, grammatical, remarks = [], [], []
            for pos, gloss in senses:
                pos, gloss = paired(pos, head["side"]), paired(gloss, head["side"])
                labels, extra = grammar(pos)
                if "multiword-expression" in labels and NAME.search(gloss):
                    labels = ["proper-noun"]
                grammatical += labels
                remarks += extra
                if gender := re.fullmatch(r"[A-Z]+\(([MF])\)", pos):
                    grammatical.append(gender[1].lower())
                glosses.append(queried(readable(gloss_for(gloss, own))))
            text = re.sub(r"\bid$", "id.", "; ".join(dict.fromkeys(filter(None, glosses))))
            if (not re.search(r"[A-Za-z]", text) or text.removeprefix("to ").rstrip("? ()") in PLACEHOLDERS
                    or head["form"] == "X"):
                entry.setdefault("left_out", []).append([head["form"], "no gloss for this witness"])
                continue
            if head.get("combining") and "combining form" not in remarks:
                remarks.append("combining form")
            if head.get("bracket"):
                remarks.append(f"[{letters(head['bracket'])}]")
            doubtful = "?" in head["mark"] or "??" in " ".join(gloss for _, gloss in senses) or "(?)" in text
            key = main["key"] + (f":v{len(entry['keys']) + 1}" if entry["keys"] else "")
            locator = [f"entry {main['id']}" if main["id"] else f"p. {main['page']}"]
            if head["witness"].strip(":@?^ "):
                locator.append("witness " + re.sub(r"[^\w.,]", "", head["witness"]))
            locator += [f"item {', '.join(dict.fromkeys(items))}"] if items else []
            rows.append(row(
                language, head["form"], text, f"{source}[{', '.join(locator)}]", key,
                notes="; ".join(dict.fromkeys(filter(None, [*remarks, notes]))), etymology=etymology,
                variant_of=base or "",
                tags=[*grammatical, *tags, "uncertain" if doubtful else "",
                      *(DIALECTS[name, letter] for letter in sorted(own) if (name, letter) in DIALECTS)]))
            base = base or key
            entry["keys"].append(key)
        if entry["keys"]:
            entry["status"] = "ingested"
        else:
            entry.update(status="excluded", reason="only forms that Jambu already has from their own source"
                         if installed else "no usable head form")
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    for name, (_, _, _, seed) in FILES.items():
        rows, audit = prepare(name)
        inputs = {"IndianLexicon.pdf": PDF_SHA256, f"{name}.txt": sha256(HERE / f"{name}.txt")}
        summary = finish(STEM.format(name), HERE, name, rows, audit, seed=seed, inputs=inputs, install=args.install)
        print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
