"""Which word of the dictionary is a word made from?

The book sets words under others for two reasons: because they are made from them (കുളിപ്പിക്ക under കുളിക്ക, കൈവിരൽ under
കൈ), or only because the alphabet brings them there (പ്രതാപം under പ്രജാഗരം).  Only the first is worth recording.  So a word
hangs on the longest word above it, within its article, that it begins with or contains; where there is none, on the word
above it if its class says so (``VN.``, ``CV.``, ``denV.``, ``part.``) and it shares most of its letters.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from labels import LANGUAGES, LOANS
from words import translit

HEADS = {"ദുഷ്": "ദുർ", "നിര്": "നിർ", "നിസ്": "നിർ", "നിഃ": "നിർ", "പൂ:": "പൂ", "രാജ": "രാജൻ", "ദേവ": "ദേവൻ", "സ്വ": "സ്വം", "വെൾ": "വെൺ",
         "പരി": "620:2:0", "സൽ": "1031:1:1"}             # groups that the book names otherwise than the headword, or that have several headwords
VOWELS = "aāiīuūeēoōr̥"
FOREIGN = {code for code, name in LANGUAGES.items() if name in LOANS}
SOFT = [("mp", "pp"), ("nt", "tt"), ("ṇṭ", "ṭṭ"), ("ñc", "cc"), ("nṟ", "ṟṟ"), ("ṅk", "kk"), ("ṅṅ", "kk"), ("mm", "mp"), ("ṟ", "ṟṟ"), ("ṭ", "ṭṭ"), ("t", "tt")]


ENDINGS = set("""
i a u e ē n m an am al il ar ār ān ā āḷ ata atvam ta tvam ma āyma yma um ṭu tu ti tam itam ita iti ika ikam ikan akan akam yam yan iyan iyam anam aṇam avān avati vān vati imān
aka kan kam ki cci tti atti icci ini iṇi ālu dhi vu avu ivu pu ppu ippu appu ppan ttan ttam ṭṭam ccal ical iccal ica icca cca ca ppam kku kkam
ka uka yuka vuka kka ikka ppikka ippikka appikka uvikka pikka kikka kkikka ccikka ttikka ṭṭikka ṭikka tikka kkuka ukkuka ttuka ṭṭuka ṟṟuka ṟuka ṅṅuka
ppeṭuka appeṭuka ippeṭuka peṭuka eṭuka ppeṭukka appeṭukka peṭukka ppaṭuka āka ākuka ākkuka yāka yākkuka īkarikka īkaraṇam īkāram
kkāran akkāran ukāran kāran kkāratti akkāratti ukāratti kāratti kkār akkār ukār kkāri akkāri kāri ukāri āran āri āḷan āḷi yāḷi yāḷan āṭi āṭṭam āṭuka
ppāṭu appāṭu pāṭu kkēṭu akkēṭu kēṭu ttanam attanam tanam ttaram attaram taram kaḷ ukaḷ ṅṅaḷ anmār mār āvu tāvu ātē ē yē ō yum āyi yāyi ēyam īyam īyan aṇīyam anīyam avyam
""".split())


def letters(native: str) -> str:
    """The word in Latin letters, with one letter for the doubled ones after r and in Sanskrit clusters (കർമ്മം, മദ്ധ്യം)."""
    text = translit(native).replace("ʰ", "h").replace("ṁ", "m").replace(" ", "").replace("-", "")
    return re.sub(r"t(?=th)|d(?=dh)", "", re.sub(r"r([a-zṭḍṇśṣ])\1", r"r\1", text))


@lru_cache(maxsize=None)
def stems(native: str, sanskrit: bool = False) -> list[tuple[str, str]]:
    """What a longer word can begin with: the stem, and what has to follow it (a regular expression)."""
    word = letters(native)
    out = [(word, "")]
    vowel, long = f"[{VOWELS}]", "[āīūēōy]|ai|au"
    joint = "[aāōē]|" + "|".join(e + "$" for e in sorted(ENDINGS) if e[0] in "iīuūy")            # കാലാനലം, പുണ്യോദയം, സുഖിക്ക
    if word.endswith("kka"):
        out.append((word[:-3], ""))
        if len(word) < 7:
            out += [(word[:-3] + c, "") for c in ("cc", "pp", "tt", "nn")]
    elif word.endswith("uka"):
        out += [(word[:-3], ""), (re.sub(r"(.)\1$", r"\1", word[:-3]), vowel)]
        for a, b in SOFT:
            if word[:-3].endswith(a):
                out.append((word[:-3 - len(a)] + b, ""))
    elif word.endswith("ka"):
        out.append((word[:-2], ""))
    elif re.search("assu$", word):
        out += [(word[:-4] + "ō", ""), (word[:-4] + "aḥ", ""), (word[:-4] + "aḣ", ""), (word[:-4] + "as", ""), (word[:-4] + "aś", "")]
    elif re.search("[iu]ssu$", word):
        out += [(word[:-3] + c, "") for c in ("r", "ṣ", "ḥ", "ḣ", "s")]
    elif sanskrit and re.search("kku$", word):
        out += [(word[:-3] + c, "[^aeiouāēīōūkgr]|[gr]") for c in "kgṅc"]
    elif sanskrit and re.search("ttu$", word):
        out += [(word[:-3] + c, "") for c in ("d", "t", "j", "c", "n", "l")]
    elif re.search("[āēō]vu$", word):
        out += [(word[:-2], ""), (word[:-3], f"{vowel}|[a-zṭḍṇśṣñṅ]")] if word.endswith("āvu") else [(word[:-2], "")]
    if re.search("(?:am|an|ar)$", word):
        out.append((word[:-2], joint))
    elif word.endswith("u"):
        out.append((word[:-1], vowel))
        for a, b in SOFT:
            if word[:-1].endswith(a):
                out.append((word[:-1 - len(a)] + b, vowel))
    elif word.endswith("yi"):                      # നായി, but നായ്ക്കുട്ടി
        out.append((word[:-1], ""))
    elif re.search("[aieo]$", word):
        out.append((word[:-1], long + "|i(?:kka|ppikka|ppu|ta[mn]|ya[mn]|ni)?$" if word.endswith("a") else long))
    elif re.search("[lḷ]$", word):
        out.append((word[:-1] + {"l": "ṟ", "ḷ": "ṭ"}[word[-1]], ""))
        out.append((word[:-1] + {"l": "n", "ḷ": "ṇ"}[word[-1]], ""))
    return [(stem, then) for stem, then in out if stem]


OWN = re.compile(r"(?<![A-Za-z])(?:VN|V\. ?N|CV|C\. V|[Dd]en\.? ?V|[Ff]req\.? ?V|a\. v|v\. a|n\. v|v\. n|v\. t|v\. i|part|p\. p|Inf|adv|adj|abstr|fut|Cond|Neg|neg|Imp|pl|fem|f|m|hon|2nd|2d|II?I?|intens)(?![A-Za-z])")


# What the words of a group begin with, where the sounds change at the joint.
JOINTS = {"ദുർ": "dur dū duṣ duś dus duḥ duḣ", "ദുഷ്": "dur dū duṣ duś dus duḥ duḣ", "നിർ": "nir nī niś niṣ nis niḥ niḣ", "നിര്": "nir nī niś niṣ nis niḥ niḣ",
          "നിസ്": "nir nī niś niṣ nis niḥ niḣ", "നിഃ": "nir nī niś niṣ nis niḥ niḣ", "സം": "sam saṁ saṅ sañ san saṇ", "സൽ": "sat sad saj sac san sal saṟ sab",
          "പ്രതി": "prati praty pratī", "വി": "vi vy vī", "സു": "su sv sū", "സഹ": "sah", "മഹാ": "mah", "സ്വ": "sv", "പ്ര": "pr", "ദേവ": "dēv", "രാജ": "rāj", "ദ്വി": "dv",
          "പെരു": "peru pēr", "ചെം": "cem cen ceṅ ceñ cev ceṇ", "വെൾ": "veḷ veṇ veṅ veñ veṭ", "മുൻ": "mun muṅ mum muñ", "തൻ": "tan tam taṅ tañ taṉ", "തൽ": "tal tad tat tac taj tan",
          "പരം": "par", "മു": "mu mū", "മൂ": "mū mu", "പൂ": "pū", "പൂ:": "pū", "കൈ": "kai kay kaṅ", "മേൽ": "mēl mēn mēṅ mēm mēṟ mēñ", "മലം": "mal", "മരം": "mar", "മുതു": "mut mūt",
          "എൻ": "en eṅ em eñ", "ഷഷ്": "ṣaṣ ṣaḷ ṣaḍ ṣaṭ ṣaṇ ṣō", "പരാ": "parā", "പരി": "pari pary parī", "നി": "ni ny nī", "സ": "sa sā sē sō", "ഒറ്റാള്": "oṟṟ", "നാഗം": "nāg"}


def rests(word: str, other) -> list[str]:
    """What is left of ``word`` behind the word ``other``, for each way in which it can begin with that."""
    sanskrit = bool({"S", "Tdbh"} & set(other.par.languages))
    return [word[len(stem):] for form in other.forms for stem, then in stems(form.native, sanskrit) if len(stem) < len(word) and word.startswith(stem) and re.match(then, word[len(stem):])]


def contains(word: str, native: str) -> bool:
    return any(len(stem) > 2 and re.search(re.escape(stem) + (f"(?:{then})" if then else ""), word[2:]) for stem, then in stems(native))


def ends(word: str, native: str) -> bool:
    """Is ``native`` the last member of the word: ചിറ്റെൾ, കാട്ടീന്ത?"""
    name = letters(native)
    return len(name) > 1 and len(word) > len(name) + 2 and (word.endswith(name) or name[-1] in "ua" and len(name) > 3 and word[:-1].endswith(name[:-1]) and word[-1] in VOWELS)


def same(a: str, b: str) -> int:
    """With how many letters both words begin."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def share(word: str, native: str) -> float:
    """How much of the stem of ``native`` the word begins with."""
    alike = str.maketrans("āīūēōṅñṇm", "aiueonnnn")
    stem = re.sub("(?<=.)(?:kka|uka|(?<=[^k])ka|am|an|ar|(?<=[^aeiouāēīōū])[aeiu])$", "", letters(native)).translate(alike)
    return same(word.translate(alike), stem) / len(stem)


def verbal(name: str) -> set[str]:
    """What the causative and the verbal noun of a verb begin with: പിട for പിടെക്ക (പിടച്ചൽ), ഒടി for ഒടിയുക (ഒടിവു), and
    തട്ടുകേടു for തട്ടുകെടുക, ഒരുമ്പാടു for ഒരുമ്പെടുക."""
    stem = re.sub("(?:kka|uka|(?<=[^ki])ka)$", "", name)
    if stem == name:
        return set()
    out = {stem, re.sub("(?<=[aeiou])y$", "", stem)}
    if name.endswith("ekka"):
        out.add(stem[:-1] + "a")
    if re.search("[pk]eṭuka$", name):
        out.add(name[:-5] + ("a" if name[-6] == "p" else "ē") + "ṭu")
    return out


class Parents:
    """The word from which each word of a ``book.Book`` is made."""

    def __init__(self, book):
        self.book = book
        self.words = [w for w in book.words if w.forms]
        self.at = {(w.page, w.entry, w.paragraph): w for w in self.words if not w.run}
        self.passing = {(w.page, w.entry, w.paragraph, w.run): w for w in self.words if w.run}
        self.known = {letters(form.native) for w in self.words for form in w.forms}
        self.articles, self.heads = defaultdict(list), defaultdict(list)
        self.mains, self.places = [], {}             # the main words, and how many of them stand before each word
        for w in self.words:
            self.places[w] = len(self.mains)
            if not w.step and not w.run:
                self.mains.append(w)
            if not w.run:
                self.articles[w.page, w.entry].append(w)
            if not w.step and not w.run:
                for form in w.forms:
                    self.heads[form.native].append(w)

    @staticmethod
    def above(word):
        """The word under which the book prints this one, among those that have a row."""
        word = word.up
        while word and not word.forms:
            word = word.up
        return word

    def member(self, rest: str) -> bool:
        """Is that a word of its own: the second member of a compound?"""
        tries = {rest, re.sub(r"^[aiu]", "", rest), re.sub(r"^(?:a|u|i)?(.)\1", r"\1", rest), re.sub(r"^[yv](?=[aāiīuūeēoō])", "", rest),
                 re.sub(r"^(?:a|u)?ṅ(?=k)|^(?:a|u)?ñ(?=c)|^(?:a|u)?n(?=t)|^(?:a|u)?m(?=p)|^(?:a|u)?ṇ(?=ṭ)", "", rest),
                 {"ā": "a", "ī": "i", "ū": "u", "ē": "i", "ō": "u"}.get(rest[0], rest[0]) + rest[1:]}
        return any(len(t) > 3 and t in self.known for t in tries)

    def group(self, word):
        """The headword of ``(പരം): പരപക്ഷം``: of several, the last one before the word."""
        name = HEADS.get(word.group, word.group)
        found = [self.at[tuple(map(int, name.split(":")))]] if ":" in name else self.heads.get(name, [])
        before = [head for head in found if (head.page, head.entry) <= (word.page, word.entry)]
        return before[-1] if before else found[0] if found else None

    def parent(self, word):
        """The word from which ``word`` is made and how that is known."""
        fixed = self.book.decision(word, f"parent {word.run}" if word.run else "parent")
        if fixed == "none":
            return None, "decided by hand"
        if fixed:
            place = tuple(int(part) for part in fixed.split(":") if part != "run")           # 50:1:1, or 50:1:0:run:1 for a word explained in passing
            return self.passing[place] if len(place) == 4 else self.at[place], "decided by hand"
        found, how = self._parent(word)
        nearer = self.base(word, found) if found and word.step and not word.run else None
        if nearer:
            return nearer, "the verb or noun before it"
        doubt = re.search(r"(?:\?|: )([DS]) ([\d.]+)$", how)                         # both words only begin alike
        if not doubt:
            return found, how
        native, alike = doubt.group(1) == "D" and not FOREIGN & set(word.par.languages), float(doubt.group(2))
        if native and alike >= 0.5 or not how.startswith("?") and alike >= 0.6:
            return found, "begins like the word above it"
        return None, "not made from the word above it"

    def _parent(self, word):
        text, top, best = letters(word.native), self.above(word), None
        if word.group:
            head, joints = self.group(word), JOINTS.get(word.group, letters(word.group)).split()
            if head and text.startswith(tuple(joints)):
                best = head, "group", min(len(j) for j in joints)
        elif not word.step:
            return None, "a main word"
        article = self.articles[word.page, word.entry]
        shared = max((same(text, letters(form.native)) for form in top.forms), default=0) if top and word.step else 0
        here = self.at.get((word.page, word.entry, word.paragraph)) if word.run else None          # a word explained in passing: first the word beside it
        near = [w for w in dict.fromkeys((here, top, top and self.above(top), *article[:1])) if w and w is not word and w.native != word.native] if word.step else []
        for other in near:
            size = max((len(text) - len(rest) for rest in rests(text, other)), default=0)
            if size > 1 and (not best or size > best[2]):
                best = other, "begins with the word above it", size
        good = best and any(self.member(rest) for rest in rests(text, best[0]))
        for other in article[:article.index(here or word)] if word.step and (here or word) in article else []:
            if other in near or other.native == word.native or best and other is best[0]:
                continue
            for rest in sorted(set(rests(text, other))):
                size = len(text) - len(rest)
                if not best and size <= shared:                 # വിഭൂഷിതം stands under വിഭൂഷണം: it is not made from വിഭു
                    continue
                if size < (best[2] + 2 if best else 4) or good and not rest in ENDINGS:
                    continue
                if other.native.endswith("ക") and re.match("[ua]?(?:kk|k)ār", rest):         # സാക്ഷിക്കാരൻ is made from സാക്ഷി, not from സാക്ഷിക്ക
                    continue
                whole = text[:size] in {letters(form.native) for form in other.forms}
                if self.member(rest) or not best and size > (3 if whole else 4) and len(rest) > 4 or rest in ENDINGS and (len(rest) > 2 or OWN.search(word.par.prefix) or not best and size > 4):
                    best, good = (other, "begins with a word before it", size), self.member(rest)
        if best:
            return best[0], best[1]
        if not near:
            return None, "nothing above it"
        own = "S" in word.par.languages or not word.par.languages and "S" in near[0].par.languages
        most = max(share(text, form.native) for form in near[0].forms)
        if OWN.search(word.par.prefix) and most >= 0.6:
            return near[0], "a form of the word above it"
        if word.run:
            for other in near:
                if any(ends(text, form.native) for form in other.forms):
                    return other, "ends with the word above it"
        above = letters(near[0].native)
        for other in self.before(word) if own or most < 0.8 else []:            # നായ്ക്കുട്ടി stands under നായീച്ച: both are made from നായ്
            if other in near or other.native == word.native or re.search("(?:ക|ാവു|^പ്ര)$", other.native) or not rests(above, other):
                continue
            for rest in rests(text, other):
                size = len(text) - len(rest)
                if size + (2 if rest[0] == "a" else 1) >= same(text, above) and (not best or size > best[1]) and (self.member(rest) or not own and size > 2 and len(rest) > 4):
                    best = other, size
        if best:
            return best[0], "begins like the word above it"
        for other in [*near, *self.before(word)]:
            if any(ends(text, form.native) for form in other.forms):
                return other, "ends with the word above it"
        for other in near:
            if any(contains(text, form.native) for form in other.forms):
                return other, "contains the word above it"
        return near[0], ("a form of the word above it: " if OWN.search(word.par.prefix) else "?") + ("S" if own else "D") + f" {most:.1f}"

    def base(self, word, found):
        """The verb of a causative or a verbal noun (``CV.``, ``VN.``) and the noun of a verb (``denV.``), if the article has one
        nearer than ``found``: ആഗ്രഹിപ്പിക്ക is made from ആഗ്രഹിക്ക, not from ആഗ്രഹം.  A verb that fits as well as a noun goes before it:
        ഒടിവു 'breach' is made from ഒടിയുക 'to break', not from ഒടി 'groin'."""
        verb = re.match(r"VN|CV|C\. ?V|V\. ?C|2nd\.? ?C", word.par.prefix)
        if not verb and not re.match(r"[Dd]en\.? ?V", word.par.prefix):
            return None
        short = str.maketrans("āīū", "aiu")
        text, article = letters(word.native).translate(short), self.articles[word.page, word.entry]
        size, best = max(same(text, letters(form.native).translate(short)) for form in found.forms), None
        if verb and not found.native.endswith("ക"):
            size = 2 if "C" in verb[0] else min(size, *(len(re.sub("ppu$", "", letters(form.native))) for form in found.forms)) - 1
        for other in article[:article.index(word)]:
            for form in other.forms if other is not found else []:
                name = letters(form.native).translate(short)
                for stem in verbal(name) if verb else {re.sub("(?:an)?am$", "", name)} - {name}:
                    if len(stem) > max(size, 2) and text.startswith(stem) and (verb or not re.search("(?:ik|it|tv)am$", name)):
                        size, best = len(stem) - 1, other                         # of two that fit as well, the nearer one
        return best

    def before(self, word) -> list:
        """The last main words before this one, the nearest first."""
        place = self.places[word]
        return self.mains[max(0, place - 15):place][::-1]
