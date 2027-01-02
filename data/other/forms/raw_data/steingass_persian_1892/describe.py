"""Short meanings and readable article text."""
from __future__ import annotations

import re
from collections import Counter

from parse import ITEM, closing, plain

LIMIT = 80                                              # characters of a short meaning
LONG_ASIDE = 34                                         # a longer bracket is cut short or left out

# brackets that speak of the word and not of its meaning
REFERENCE = re.compile(
    r"\((?:=|(?:for |from )?(?:[PATHGSZMEL]|Ar|Gr|Fr|It|Heb|Syr|Pehl|Pers|Prakr)\.?,? ?(?:\{|$|\))|\{[pgh]:|\?\)|m\.? ?c\b|met\b|in comp|in P\.|in Zand|also\b|or \{|[Ss]ee\b|[Cc]f\b|comp\. \{|comp\. |opp(?:osed|\.)|q\. ?v|qq\."
    r"|(?:pl|sing|fem|f|masc|dim|du|dual|imp|imper|caus|pass|part|pret|prohib|ag|v\. ?n|vulg|corr|abbrev\w*|contract\w*|inf)\b\.?[ ,]*(?:of\b|for\b|from\b|\{|\)|pl|in)|for (?:[PATHGS]\. )?\{|from (?:[PATHGS]\. )?\{"
    r"|prob(?:ably|\.) |perhaps (?:mis|for|from|related)|doubtful|this (?:meaning|word|sense|unsupp)|th(?:is|ese) unsupp|unsupported|not supported|mis(?:reading|print)|construed|with \{i|called \{|pronounced|written|spelt"
    r"|lit\b|so called|whence|hence \{|which see|Meninski|Vullers|Johnson|ut supra|adv\.\)|subst\.\)|adj\.\)|noun\)|the (?:same|pre|fol|last|next)|plur)"
)
# meanings that only point to another word: "= {p:…} q.v.", "see under …", "pl. of {i:…}"
POINTER = re.compile(
    r"^(?:=|(?:for|from|see|[Ss]ee under|under|cf\.?|[Cc]omp\.|[Aa]lso|[Oo]r|[Aa]nd|for P\.|for A\.|vulg\.(?: for)?|corr\.(?: of| for)?|(?:poet\. |vulg\. |m\.c\. )?for|(?:also )?(?:called|written|spelt|pronounced)|pl\.|fem\.|dim\.|imp\.)"
    r"(?: (?:of|the|under|for|P\.|A\.|and|or))* ?(?:\{|(?:pre|fol)\w+ing\b|above|below)|q\. ?v|qq\. ?v|(?:pl|fem|dim|imp|caus)\. of\b|[Ss]ee\b|[Tt]he same\b(?! \w)|[Tt]he same meanings?\b|[Ii]d(?:em)?\b\.?$"
    r"|(?:[Pp]robably |[Pp]erhaps |[Bb]y Imālah )?(?:[Ff]or |[Oo]ther forms|[Aa]nother (?:reading|form|spelling)|(?:Ar(?:abic|\.)|P(?:ersian|\.)) form|(?:[Aa]n? )?(?:[Cc]orrupt\w*|[Mm]is\w+|[Cc]ontract\w*|[Aa]bbreviat\w*|[Cc]orr\.)(?: form)?)"
    r"(?: \([^()]*\))? ?(?:of|for)? ?(?:[AP]\. )?(?:\{|the (?:pre|fol)\w+ing\b))"
)
EMPTY_ARTICLE = re.compile(r"^[^A-Za-z{}]*(?:(?:and|or|for|to|see|imp\. of|pl\. of) ?)*(?:[AP]\. ?)?[—.]*$")      # "and —": the meaning stands in the next article
LABEL = re.compile(                                     # before a meaning: "(met.)", "in comp.,", "hence", "in P. {p:قضات},"
    r"^(?:(?:in )?(?:P|Pers)\. \{p:[^{}]*\}(?:,|$|(?= [A-Z]))|\((?:met|m\. ?c|in comp(?:os)?|fig|hence|lit|in P|in A|also|sometimes|used in comp|as a noun|adv|subst|adj|generally in comp)\b\.?,?\)|(?:met|fig|m\.c|hence|also|and|or|lit|in comp|whence|i\.e|namely|viz)\b\.?,?(?= \S))\s*", re.I
)
TRAIL = re.compile(                                     # after a meaning: "&c.", "q.v.", "see {p:…}"
    r"[\s,;.(]*(?:,? &c\.?|\bq\. ?v\.?|\bqq\. ?v\.?|(?:[Ss]ee|[Cc]f\.?|[Cc]omp\.|=|also|called|pl\.|fem\.) ?(?:also |under |called |A\. |P\. )?\{[ip]:.*)$"
)

LOOSE = re.compile(r"(?:(?<!\b[Ll]ike), (?:as|e\.g|and|also)|; (?:and|also|or|as)):?$")       # at the end of a meaning whose examples follow: "drinking, as:"
EXAMPLE = re.compile(r"(?:^|,\s|\s(?=as in |in such phrases as ))(?:in such phrases )?(?:as|e\.g\.)(?: in)?:?\s(?=\{i:)")             # "like, resembling, as {i:mard-āsā}, Manly"
CALLED = re.compile(r"(?:^|,)[^,]*\b(?:is|are|and|generally|commonly|usually|sometimes|hence)$")   # before "called {i:…}": ", of which four are"


def _aside(text: str) -> str:
    """What is left of a bracket in a short meaning: nothing of a reference, the beginning of a long explanation."""
    if REFERENCE.match(text) or re.match(r"\((?:Lat|G)\. .*m\. ?c\.\)", text):
        return ""
    text = re.sub(r"[,;] m\. ?c\.(?: from .*)?\)$", ")", text)                            # "(of a play, m.c. from Fr. or E.)"
    inside = re.sub(r"[\s;,]*(?:see|cf\.|opp\. to|=|q\. ?v\.?|m\. ?c\.?)\s*(?:\{.*|under.*|$)", "", text[1:-1]) if re.search(r"\{p:|q\. ?v|=", text) else text[1:-1]
    words = plain(inside)
    if len(words) > LONG_ASIDE:
        words = re.split(r"\s*[;:]\s*", words)[0]
        words = re.split(r",\s(?=(?:so|and|or|which|who|as|the|a|an|i\.e|because|from|in|used)\b)", words)[0] if len(words) > LONG_ASIDE else words
    return f"({words.strip(' ,;:')})" if len(words) <= LONG_ASIDE and re.search(r"\w", words) and not re.search(r"[\u0600-\u06ff]", words) else ""


def without_references(text: str) -> str:
    """The meaning without the brackets that are no part of it."""
    out, i = [], 0
    while i < len(text):
        if text[i] in "([":
            end = closing(text, i)
            if end is None:                                             # never closed: up to the next meaning
                end = next((m.start() for m in re.finditer(";", text) if m.start() > i), len(text)) if REFERENCE.match(text[i:]) else i + 1
                i = end
                continue
            words = _aside(text[i:end]) if text[i] == "(" else ""
            if not words and out and out[-1].endswith(" "):
                out[-1] = out[-1].rstrip()
            out.append(words)
            i = end
        elif text[i] in ")]":
            i += 1
        else:
            out.append(text[i])
            i += 1
    text = re.sub(r"\s+([,;:.])", r"\1", re.sub(r"\s+", " ", "".join(out)))
    text = re.sub(r",? q\. ?v\.(?:,? p\. ?\d+)?(?: (?:above|below))?(?=,| [a-z(])", "", text)          # "the lover of {i:hārū}, q.v., according to"
    return re.sub(r"([,;])(?:\s*[,;])+", r"\1", text).strip(" ,;")


def depths(text: str) -> list[int]:
    level, out = 0, []
    for ch in text:
        level += (ch in "([") - (ch in ")]" and level > 0)
        out.append(level)
    return out


def senses(marked: str) -> list[str]:
    """The meanings one by one, without references and labels; "" where a reference stands in place of one."""
    text = LOOSE.sub("", without_references(marked).strip(" ,.:—"))
    level, parts, start = depths(text), [], 0
    for i, ch in enumerate(text):
        if ch == ";" and not level[i]:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    out, examples = [], False
    for part in parts:
        part = part.strip(" ,.:—")
        before = ""
        while part != before:
            before, part = part, LABEL.sub("", part).strip(" ,.:")
        if examples and part.startswith("{i:"):                         # one more example
            part = ""
        level = depths(part)
        if example := next((m for m in EXAMPLE.finditer(part) if not level[m.start()]), None):
            part = part[:example.start()].strip(" ,.:")
        examples = bool(example) or examples and not part
        if not part or POINTER.match(part):
            out.append("")
            continue
        before, whole = "", part
        while part != before:
            before, part = part, TRAIL.sub("", part).strip(" ,:").rstrip("( ")
        if part != whole and (loose := CALLED.search(part)) and re.match(r"[\s,]*called \{", whole[len(part):]):
            part = part[:loose.start()] if loose.start() or out else whole
        part = re.sub(r"\{[pgh]:[^{}]*\}\s*(?=\{i:)", "", part)
        if ITEM.search(part) and not re.search(r"[A-Za-z]{2}", ITEM.sub("", part)) and not re.search(r"^\{i:[A-Z][a-z]+ [a-z]+\}$", part):
            out.append("")                                              # only a word in another script
            continue
        words = plain(part)
        words = words if ABBREVIATED.search(words) else re.sub(r"(?<=[^\W\d_])\.$", "", words)
        if re.search(r"\w", words):
            out.append(words)
    return out


# ------------------------------------------------------------------------------------------ small letters

PROPER = set("""
    adam allah arab arabian arabic abraham aleppo alexander alexandria april armenia armenian august babylon bagdad basrah bible
    buddha byzantine cairo caliph christ christian christians christianity coran cæsar damascus december dervish egypt egyptian english
    euphrates europe european europeans february friday friday's french galen german god god's gospel greece greek greeks hebrew
    hercules hindū hindūs hindoo hindoos iblis india indian indians indus isaac ishmael ispahan jacob january jerusalem jesus jew jewish jews job
    john jonah joseph july june jupiter kaʻbah khurāsān korān latin magi march mars mary mecca medina mercury messiah michael
    monday moses mount muhammad muhammadan muhammadans muslim muslims negroes nile noah november october persia persian persians
    pharaoh pleiades portuguese pythagoras qurʼān ramaẓān roman rome russia russian satan saturday saturn september shiraz sind socrates
    solomon spain sunday syria syriac tartar tartars tartary thursday tigris transoxania tuesday turk turkey turkish turks turkistān
    venus virgo wednesday yaman zoroaster
    abrahams absharan adrianople alexandrian algiers amalek amalekites ancona ancyra andromachus anthony antwerp aqababa arbela archimedes
    askelon aslan astrakhan athens atropa averrhoa baalbak bacchus bangalore barmecides baroach bavaria beelzebub belgium belgrade benares
    bencoolen beor bethlehem bordeaux brazilian brindisi bulgaria buxar cadiz cain cainan canara cannabis caramania carlsruh carmel carthage
    castile cephalonia cerigo ceuta charles charlottenbourg chassepot chios chislehurst circassian clysma constantine copt cordia cordova corfu
    daphne delphinium dinah dioscorides elah emmaus enzeli esau esdras euclid eugenia ferrara finland florence foggia fontainbleau galata
    galenus galerie gallipoli gaza genoa george germany golconda golgotha goliah greenwich grenada gualior hambalites harran heber hebron hermes
    hippocrates holland hormuzd hungary iconium innsbruck ionia istaḵẖr jaffa jehovah jellasore jeremiah jericho jobab joshua judah judea
    judith kalmuks kedar keturah khorasmia kuranic lamech laodicea lausanne lazarus linz locmanic lohrasp london lydda lyons macedonia
    madagascar malabar malaga malathia mangalore manichean marseilles matthew maurice memphis mephistopheles mexico midian mingrelia
    mingrelians moka mont mosaical muharrams munich navarino nazareth negropont nestorians nestorius nicomachus nicomedia patna paul pera
    phœnicia pirabazar pliny poland pontic portugal potsdam rachel rehoboam rhamnus rimini rubus sabeans sadducees sakis salah saltzburg salvia
    samaria samaritans sarah sardinia scio scutari sebaste sebastopol simon sinope skyros sofala spa spaniard statice suez superga susanna
    tadmor tangiers tartarian tekoa tenedos turkomania tyrol uriah usback venetia venice versailles vincennes westphalia william yembo
    zacharias zante zipporah""".split())


class Case:
    """Which words keep their capital: those the dictionary also writes with one inside a sentence."""

    def __init__(self, texts):
        self.lower, self.upper = Counter(), Counter()
        for text in texts:
            for word in re.findall(r"(?:(?<=[a-z] )|(?<=[a-z], ))([^\W\d_]+)", text):
                (self.upper if word[:1].isupper() else self.lower)[word.casefold()] += 1

    def keeps(self, word: str) -> bool:
        key = word.casefold()
        if word in ("I", "O") or key in PROPER or len(word) > 1 and word.isupper():
            return True
        if re.search("[^a-zæœéèêâç]", key) and not self.lower[key]:                     # Lār and Farīdūn
            return True
        return self.upper[key] > self.lower[key]

    def __call__(self, meaning: str) -> str:
        match = re.match(r"([\"'(]*)([^\W\d_]+)", meaning)
        if not match or not match.group(2)[:1].isupper() or self.keeps(match.group(2)) or re.match(r"[A-Z]\.", meaning[match.start(2):]):
            return meaning
        at = match.start(2)
        meaning = meaning[:at] + meaning[at].lower() + meaning[at + 1:]
        if match.group(1).endswith("(") and (after := re.match(r"\([^()]*\) ([A-Z])(?=[a-z])", meaning)):       # "(Clearing the brain) Snuff"
            word = re.match(r"\w+", meaning[after.start(1):]).group()
            meaning = meaning if self.keeps(word) else meaning[:after.start(1)] + after.group(1).lower() + meaning[after.end(1):]
        return meaning


# ---------------------------------------------------------------------------------------------- length

UNFINISHED = re.compile(                                # words that a meaning cannot stop at: "deficient in, or void of"
    r"(?:^|\s)(?:and|or|either|of|in|to|for|with|by|from|on|at|the|an?|upon|into|as|than|which|who|whose|that|is|are|viz\.?|e\.g\.?|i\.e\.?|&|not|being|if|when|where|whether)$", re.I
)
ABBREVIATED = re.compile(r"\b(?:[A-Z]\.\s?[A-Z]|&c|A\.H|yds?|lbs?|oz|ft|No|St|Engl|m\.c|i\.e|viz)\.$")
LIST = re.compile(r"\bviz\.|(?<=[\w,] )(?:(?:consisting|composed) of|containing|comprising|including|such as)\b|,\sand\s[^,]*$")


def finished(words: str) -> bool:
    return not UNFINISHED.search(words.rstrip(" ;,"))


def last_of_row(gloss: str, commas: list[int], cut: int, limit: int) -> int:
    """The end of a row whose last member follows the comma ``cut``: "wish, or attempt to injure"."""
    end = next((c for c in commas if c > cut), len(gloss))
    return end if re.match(r",\s(?:and|or|&c\.)\s", gloss[cut:]) and end <= limit * 1.5 and finished(gloss[:end]) else cut


def shortened(gloss: str, limit: int = LIMIT) -> str:
    """The beginning of one long meaning: a row of synonyms may end after any of them, a longer explanation keeps half
    as much again and ends with a sentence or at a comma."""
    level = depths(gloss)
    commas = [m.start() for m in re.finditer(r",\s", gloss) if level[m.start()] == 0]
    items = [gloss[a:b] for a, b in zip([0, *commas], [*commas, len(gloss)])]
    if len(items) > 4 and all(len(x.strip(" ,").split()) <= 4 for x in items[:-1]) and not LIST.search(gloss):
        fitting = [c for c in commas if c <= limit]
        cut = next((c for c in reversed(fitting) if finished(gloss[:c])), max(fitting, default=commas[-1]))
        return gloss[:last_of_row(gloss, commas, cut, limit)]
    sentence = next((m.start() for m in re.finditer(r"(?:(?<=[a-z]{4})|(?<=\w\))|(?<=\?\)))\.\s(?=[A-Z])", gloss) if level[m.start()] == 0 and m.start() > 24), None)
    if sentence:
        return shortened(gloss[:sentence], limit)
    fitting = [c for c in commas if 24 < c <= limit * 1.25 and finished(gloss[:c])]
    if len(gloss) <= limit * 1.5 or not fitting:
        return gloss
    return gloss[:last_of_row(gloss, commas, fitting[-1], limit)]


def repeated(senses: list[str]) -> set[int]:
    """The senses that say nothing beyond the ones before them."""
    said, out = set(), set()
    for i, words in enumerate(senses):
        synonyms = {re.sub(r"^(?:an?|the|to)\s", "", s.strip()) for s in re.split(r",\s(?![^()]*\))", words.casefold()) if s.strip()}
        if synonyms <= said:
            out.add(i)
        said |= synonyms
    return out


ALPHABET = re.compile(r"\b[Tt]he ([\w-]+(?: and last)? letter of the [\w-]+(?: and [\w-]+)? alphabet)")


def short_meaning(marked: str, case: Case, limit: int = LIMIT) -> str:
    """The first meanings that fit in ``limit`` characters, never less than one; "" if the text only points to other words."""
    if letter := ALPHABET.search(marked):
        return "the " + letter.group(1)
    found = [] if EMPTY_ARTICLE.search(marked) else [case(words) for words in senses(marked) if words]
    again = repeated(found)
    out: list[str] = []
    for i, words in enumerate(found):
        if i in again:
            continue
        if out and len("; ".join([*out, words])) > limit:
            break
        out.append(words)
    gloss = "; ".join(out)
    if len(out) == 1 and len(gloss) > limit:
        gloss = shortened(gloss, limit)
    gloss = re.sub(r"[.,](\"\)?)(?=;|$)", r"\1", gloss)
    gloss = re.sub(r"\bopp\. to\b", "opposed to", gloss.replace("in opp. to", "as opposed to"))
    return gloss.replace('"', "") if gloss.count('"') % 2 or re.fullmatch('"[^"]*"', gloss) else gloss


# --------------------------------------------------------------------------------------- full article

def markdown(marked: str) -> str:
    """Article text for the entry page: words in roman letters in italics, other scripts as they are."""
    from script import plain_script

    text = re.sub(r"([\\*_`<>#\[\]])", r"\\\1", marked.replace("⟧", ""))
    text = re.sub(r"\{i:([^{}]*)\}", lambda m: f"*{m.group(1).strip()}*" if m.group(1).strip() else "", text)
    text = re.sub(r"\{p:([^{}]*)\}", lambda m: plain_script(m.group(1)), text)
    text = re.sub(r"\{[gh]:([^{}]*)\}", r"\1", text)
    return re.sub(r"\s+", " ", re.sub(r"\*\*", "* *", text)).strip()
