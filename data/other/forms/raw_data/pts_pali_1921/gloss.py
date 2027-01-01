"""Turn a printed definition into a meaning without references, grammar and Pali quotations.

``tidy`` drops brackets that quote or compare, stops before the first Pali word that is not part of an English
phrase ("the kaṭhina cloth" stays, "to plait, twist, spin, esp. suttaŋ" ends at "spin") and writes out abbreviations.
What it takes away is returned as well, so that the audit can show it.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from markup import LETTER, REF, closing_any

HOMOGRAPHS = set("a an i go are have no pure he me so to do as at be by is it my on or us we man men mama pose care same more "
                 "some sake male vase gave hand land".split())
CASE = (r"(?:nom|voc|acc|gen|dat|instr|abl|loc|inf|ger|ppr|pp|aor|fut|pot|pres|pron|grd|part|neg|sg|pl|abs|adj|adv|nt|f|m|n|"
        r"indecl|trs|intrs?|med|pass|act|caus|person|thing|object|preceding|following|double|of|for|c|w|with|and|or|&|also|"
        r"only|usually|often|mostly|sometimes|rarely|foll|both|as|in|freq|to|by|the|a|either|sing|absolute|absolutely|used|"
        r"always)")
GOVERNMENT = re.compile(rf"\(?(?:{CASE}|-˚|˚-|\?|\+)(?:[\s.,;/=+?-]+(?:{CASE}|-˚|˚-))*[\s.?]*\)?", re.I)
NAMED_CASE = re.compile(r"\b(?:nom|voc|acc|gen|dat|instr|abl|loc|inf|ger|ppr|pron|adj|adv|nt|neg|trs|intrs?|med|pass|act|caus|"
                        r"abs|absolute|absolutely|double)\b|-˚|˚-", re.I)
PALI = "āīūŋñṇṭḍḷṃṅâîûêô˚ḥṛṣśạ"
EMBEDDING = set("""the a an of this that these those his her their its certain kind kinds sort sorts term terms word words called for to by from as with at in into on or and every each one two three
four five six seven eight nine ten first second third fourth fifth some any all other such no not lesser great old high former whole under name so-called wandering belonging relating referring named
living common ordinary young""".split())
ABBREVIATION = re.compile(r"\b(?:[qs]\. ?v|vv?\. ?l)\b\.?|\b(?:cp|cf|opp|Opp|Cp|ll|Bdhgh|Bdhgh's|Dhpāla|Kern|Kern's|BSk|Sk|Prk|"
                          r"Ved|Vedic|Mrs|Rh|trsl|translates|translation|MSS|SS|BB|Cy|T|C|foll|prec|ibid|ib|id|spelling|"
                          r"reading|spelt|v\.l|Morris|Trenckner|Neumann|Childers|Oldenberg|Geiger|Index)\b\.?")


# where a definition turns to the forms or the compounds of the word
FORMS_BEGIN = (r"(?:(?<=[\s,;(-])|^)(?:(?:aor|ger|grd|ppr|p\. ?pres|fut|pret|praet|imper|inf|cond|pot|pp|prohib?|Caus|Pass|Med|"
               r"Desid|Intens|Pot|Imper|Fut|Aor|Der|der|fr)\.(?=\s|$)"
               r"|(?:aor|ger|grd|ppr|Caus|fr)$|(?:[123](?:st|nd|rd)\.? )?(?:sg|pl|plur|sing|nom|gen|acc|loc|instr|dat|"
               r"abl)\.(?=\s\S|$)|(?:only |usually |mostly |often )?(?:in|as) (?:redupl|cpds?|combn?|pl|nt|adj|adv)\b\.?$"
               r"|(?:s\.|see|see also) (?:cpds?|below|above|under|next|prec|foll|there|Rhys|etc)\b|with (?:the )?(?:acc|loc|"
               r"gen|instr|abl|dat|inf|ger)\b\.?)")


def _spans(text: str) -> list[tuple[int, int]]:
    """The outermost brackets of a text."""
    out, index = [], 0
    while index < len(text):
        if text[index] in "([":
            end = closing_any(text, index)
            if end < 0:
                break
            out.append((index, end))
            index = end
        else:
            index += 1
    return out


# Pali words without a mark on any letter: some shapes that English does not have, and the others one by one
SHAPE = re.compile(r"kkh|ggh|cch|jjh|ddh(?!is)|bbh|tth(?!e)|(?<!sa)pph|(?:eyya|[aeo]ti|[aeiu]nti|issati|[aeiou]tta|[aeiou]ssa|"
                   r"enti|esu|ehi|ento|anto|issanti|uppa)$|^(?:anu|abhi|pati|pari|dus|sam)[a-z]*(?:ti|ena|assa|[aio]n[aio])$")
ENGLISH = set("spaghetti graffiti yeti pianti anti panti".split())
UNMARKED = set("""ajjato akakkasa akevala akittayi alinda antimagandhina anicca apakka ariyamagga ariye asippa asippin asmase assosi bahala balesu bhadante bhataka bhavaloko caleti careyya cariya
chinnasassara cirassa colakena dasika devakula devaputta deyyadhamma dhammapajjota dhammavicaya dhamme dhammo dubba duccara duddamaya duddaso duggamana ekacce ekapala ghorassara
idam-atthika itiha janapade janiya japeya javate jigucchita jinitabba jotita kakudharukkha kamalin kamato kamena kappabindu katakicca kathesi kese khamatha khela khulu kittaka kodhena
kolikagadrabha kuhali kuthanto labbhiya laddheyya laddhabba lobho majjhanha makaci manujinda manussaloko manussinda mohasama nagarassa nakkhattena namassanto nappahosi narinda navant
nevasa ninnagata nipatayo odhisunka opiya paccanto padumapattehi pakkhasankanta pariyanta petavisaya petayoni phalika-maya pucchitabba rukkhassa ruhirena rusaka sabbakilesehi sabbasaha sadde
saddhammassa sahagatena sakutuka sallahukavuttin sallahukena sallena samantato sampannodaka sampassanto samucchissatha samudaya sannisajja sarasara sassasamaya sassu-sasure sassudeva sassura
sattame sattisimbalivana sayanakalaha semhena sikkhe sikkhema sippi-sambuka sirissa sitthatelaka sucara sudivasena sundaracetasa surinda susambuddha susassa susukhuma sutivasena tadahe tasattu
telapajjota tena thapi tibbo tippala vacanena vanatimira viceyya visaye vuta yojanasatika yutta tassa yassa kassa idha hoti nama pana saha kena yena katvā gato pathe magge kamme kusale
gaha rasa mukha loke kule vane jale thale nagare gehe ghare puttassa rajju sutta citta vedana sanna""".split())


def foreign(word: str, known: Callable[[str], bool]) -> bool:
    """Whether a word of a definition is Pali or Sanskrit."""
    if re.search(f"[{PALI}]", word):
        return True
    return word.islower() and word not in HOMOGRAPHS and (known(word) or word in UNMARKED or bool(SHAPE.search(word)) and word not in ENGLISH)


def quotes(inner: str, known: Callable[[str], bool]) -> bool:
    """A bracket that quotes, compares or refers and so is not part of the meaning."""
    if re.search(rf"[{{}}«»⟨⟩^=~≈*√]|{REF}|\d{{2,}},|˚", inner) or ABBREVIATION.search(inner) or re.match(r"\s*(?:see|or|viz|e\. ?g|thus|so|sic|as)\b", inner):
        return True
    words = re.findall(rf"[{LETTER}'˚-]+", inner)
    return any(foreign(word, known) for word in words) or bool(re.search(r"\b[a-z]+ \d+$", inner))


def _stranger(text: str, known: Callable[[str], bool]) -> int:
    """Where the first Pali word stands that no English word introduces, or -1."""
    before = ""
    for found in re.finditer(rf"[˚-]*[{LETTER}'’˚]+(?:-[{LETTER}'’˚]+)*-?|[\d.,;:()\[\]\"&/?!—=+]", text):
        token = found.group(0)
        if not re.search(f"[{LETTER}]", token):
            before = "" if token in ",;:.()\"&/—=+" else before if token in "?!" else "one"
            continue
        parts = [part for part in token.split("-") if part]
        if any(foreign(part, known) for part in parts):
            english_part = any(not foreign(part, known) and len(part) > 2 for part in parts)
            if not (before in EMBEDDING or english_part or token[0].isupper()) or "˚" in token:
                return found.start()
            before = "" if before in ("of", "in", "with", "to", "by", "from", "as", "and", "or", "at", "on", "into", "for") and not english_part and _quotation(text[found.end():], known) else before
            continue
        before = token.lower()
    return -1


def _quotation(rest: str, known: Callable[[str], bool]) -> bool:
    return bool((next_word := re.match(rf"\s([{LETTER}'˚-]+)", rest)) and foreign(next_word.group(1), known))


def tidy(text: str, known: Callable[[str], bool]) -> tuple[str, list[str], list[str]]:
    """(meaning, what goes with it grammatically, what was left out)."""
    grammar, dropped = [], []
    text = re.sub(r"[‹›]", "", text)
    text = re.sub(r"\{([a-z ,'-]+)\}", lambda m: m.group(1) if not any(known(word) for word in m.group(1).split()) else m.group(0), text)
    while True:                                          # brackets
        for start, end in _spans(text):
            inner = text[start + 1:end - 1].strip()
            if GOVERNMENT.fullmatch(inner) and NAMED_CASE.search(inner):
                grammar.append(inner)
            elif quotes(inner, known):
                dropped.append(text[start:end])
            else:
                continue
            text = (text[:start].rstrip() + " " + text[end:].lstrip()).strip()
            text = re.sub(r"\s+([,;:.)\]])", r"\1", text)
            break
        else:
            break
    cut = len(text)
    text = re.sub(r"[\s,;(]*(?:\bacc\.?\sto\s|\bthus\s)?(?:\bC\.|\bCy\.?|\bBdhgh\.?|\bDhpāla|\bC\.\sexplains?)(?:\s(?:on|at|to|"
                  r"in|as))?[\s.]*$", "", text)
    text = re.sub(r"(?:,?\s*(?:as\s)?|;\s*)\b(?:nt|m|f|n|adj|adv)\.(?:\s(?:as\s(?:an?\s)?)?(?:adv|n|adj|"
                  r"subst)\.)?:?\s+(?=[\"a-z])(?!pl\.|sg\.|of\b|as\b)", "; ", text).lstrip("; ")
    text = re.sub(r"\bfr\.\s(?=(?:the|a|which|something|moral|all|one|his|this|these|life|sin|rebirth|earth|evil|desire)\b)", "from ", text)
    signs = re.search(FORMS_BEGIN + "|" + rf"[{{}}«»⟨⟩^~≈*√]|{REF}|\bv\. ?l\b|\bcp\.|\b[Oo]pp\.|\bq\. ?v\b|\bs\. ?v\b", text)
    if signs:
        cut = signs.start()
    stranger = _stranger(text[:cut], known)
    if stranger >= 0:
        cut = stranger
    if (equal := re.search(r"\s?=\s?", text[:cut])) and (not text[equal.end():equal.end() + 1].isalpha() or equal.end() >= cut):
        cut = equal.start()
    if cut < len(text):
        depth, back = 0, 0
        for index, sign in enumerate(text[:cut]):
            depth += (sign in "([") - (sign in ")]")
            if sign in ",;:." and depth <= 0 and not re.search(r"\b(?:i|e|N|Ep|lit|fig|esp|c|w|orig|viz|freq)$", text[:index]):
                back = index
        if (before := re.search(r"[\s,]+(?:only\s|also\s|usually\s|esp\.\s)?(?:in|as|with)\s(?:the\s|cpds?\.\s|phrase\s)?$", text[:cut])) and before.start() > back and not re.search(r"\b(?:be|is|are|being|used|kind|and|or|of|the)$", text[:before.start()]):
            back = before.start()
        dropped.append(text[back:].strip(" ,;:."))
        text = text[:back]
    text = _spell(text)
    return text, grammar, dropped


AIMS = set("railed grumble grumbled roar throw horrified angry arrived arrive look looking laugh laughing hold sniff smelled "
           "wonder aim aiming aimed displeased rejoice doubt hatred swearing glance gaze point get home present someone".split())


def _trim(text: str) -> str:
    """Leave out the sense numbers inside a text and the words that led to a reference: "only at", "enumerated at"."""
    text = re.sub(r"^\s*1\s(?=[a-z(])|^\s*\(?[1-9][.)]\s*(?=[a-z(\"])", "", text)
    text = re.sub(r"[\s,;:.]*(?:\bviz\.?|\bi\. ?e\.?)?[\s,:]*(?<![\w-])\(?1[.)]\s+(?=[a-z(\"])", ": ", text)
    text = re.sub(r"[\s,;:.]*(?<![\w-])\(?[2-9][.)]\s+(?=[a-z(\"])", "; ", text)
    while True:
        shorter = re.sub(r"[\s,;:.(]+(?:(?:only|as|usually|mostly|in|with|1st|2nd)\s)?(?:neg|caus|decl|expl|compar|superl|scil|"
                         r"only in composition)$", "", text)
        shorter = re.sub(r"[\s,;:.(]+(?:only|mostly|usually|often|also|viz|e\. ?g|i\. ?e|is|a|an|are|where|when|as|and|or|nom|"
                         r"further|thus|used|as used|read|(?:in |a )?verse|meaning|others|etc\. at|enumerated|described)$", "", shorter)
        if re.search(r"\b(?:oneself only|rich and|look and|or else|such as)$", text):
            shorter = text
        if (found := re.search(r"(\S+)\sat$", shorter)) and found.group(1).lower() not in AIMS:
            shorter = shorter[:-3]
        if shorter == text:
            return text
        text = shorter


def _spell(text: str) -> str:
    text = _trim(text)
    text = re.sub(r"\bi\. ?e\.?", "i.e.", text)
    text = re.sub(r"\be\. ?g\.", "e.g.", text)
    text = re.sub(r"\bN\. of\b", "name of", text)
    text = re.sub(r"\bEp\.? of\b", "epithet of", text)
    text = re.sub(r"\besp\.(?= )", "especially", text)
    text = re.sub(r"\borig\.(?= )", "originally", text)
    text = re.sub(r"\bfreq\.(?= )", "frequently", text)
    for short, full in (("cert", "certain"), ("appl", "applied"), ("diff", "different"), ("spec", "special"), ("var", "various"), ("intrs", "(intransitive)"), ("trs", "(transitive)")):
        text = re.sub(rf"(?<!\()\b{short}\.(?= [a-z])", full, text)
    text = re.sub(r"\s*(?<![=<>])=\s*(?=[\"'a-z])", ", ", text)
    text = re.sub(r"\s+([,;:.)\]])", r"\1", re.sub(r"\s+", " ", text))
    for one, two in ("()", "[]"):
        while text.count(two) > text.count(one):
            place = text.index(two)
            text = text[:place] + text[place + 1:]
        while text.count(one) > text.count(two):
            text = text[:text.rindex(one)]
    if text.count('"') % 2:
        text = text + '"' if text.count('"') == 1 and text.startswith('"') else text.replace('"', "") if text.count('"') == 1 else text
    if re.search(r"[,;:]\s?see(?: also)?$", text) and not re.search(r"\b(?:look|behold|regard|perceive|observe|notice|consider|view)\b", text):
        text = re.sub(r"[,;:]\s?see(?: also)?$", "", text)
    return text.strip(" ,;.:=&+-")


# leftovers that are no meaning
EMPTY = re.compile(r"(?:(?:only|as|usually|mostly|in|with|add|our|no|1st|2nd)\s(?:neg|intrs?|trs|pl|sg|caus|pass|cpds?|combin|"
                   r"phrases?|refs?)|caus|pass|act|med|cond|fold|prob|pret|praet|intrs|infin|fig|lit|var|abstr|abstr\. ?der|"
                   r"kinds|plur|coll|subj|pres\. ?ind|obl\. cases adverbially|decl|instr|compar|superl|expl|scil|only|the|in|"
                   r"or|and|most|most freq|called|neg|fem|at|viz|i\. ?e|der|abs|do|etc|trs|ime|sp|uss|ord|grd|nt|gh|ch|ppr|pl|"
                   r"th|ag|def|loc|vol|pte|sg|an|cf|id|sq|sqq|meaning|the same|same|resp|esp|opp|foll|(?:1st|2nd|3rd)\s\w+|"
                   r"\d+(?:\s\S+)?(?:\sat)?"
                   r"|(?:DA|SA|MA|AA|VbhA|KhA|DhA|DhsA|PvA|VvA|SnA|KvA|ThA|J|Miln|Vism|Vin|Dhtp|Dhtm|Nd|Ps|Pug|Pv|Vv|Th|Sdhp|"
                   r"Sn|Dh|It|Ud|Kh|Kv|Dhs|Tikp|Bu|Cp|Pgdp|BSk|MSS|Prakrit|Sanskrit|Pali|Ed|Cpds|Cases|Forms|"
                   r"Otherwise)(?:\s\w{1,6})?)\.?")


def clean(text: str) -> bool:
    """Whether a tidied meaning can be shown."""
    if EMPTY.fullmatch(text.strip(" .,;:()")) or re.match(r"\d+(?:st|nd|rd|th)?\.?\s(?!years|days)|(?:in )?\d \w+$|the \d+ \S+ \S+$", text):
        return False
    if not re.search("[a-z]{2}", text) or re.search(rf"[{{}}‹›«»⟨⟩^~≈*√˚]|{REF}|=$|^=", text):
        return False
    if re.search(r"\d", text) and re.search(r"\d+(?:\s*(?:,|and|&|$|\))|\s\d)", text) or re.search(r"\b[A-Z]\.? ?\d", text):
        return False
    return text.count("(") == text.count(")") and text.count('"') % 2 == 0 and not ABBREVIATION.search(re.sub(r"\([^()]*\)", "", text))
