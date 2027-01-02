#!/usr/bin/env python3
"""Link Jambu's Munda words to etyma through the cognate sets of Stampe 1985 and Pinnow 1959.

``sets.tsv`` says which etymon each set stands for.  A word is linked when a set cites it: the same
language, the same word in spelling-neutral form, and a meaning in common.  Words of the Kherwarian
languages, which are close to each other, may also match a word that a set cites from another
Kherwarian language.  Similar sound alone never links a word.

    uv run python data/other/forms/raw_data/munda_etyma_1985/link.py <a finished build's cldf folder> <its form-identities.csv>

This writes the links into the sidecars of the words' sources (data/other/forms/etymologies/), and the
head rows of the entries of data/other/params/20261231-munda-etyma.csv.  Its own sidecar rows start
their note with "munda_etyma_1985:"; it replaces those and leaves all other rows as they are.
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT)]
import read_sets  # noqa: E402
from etymology_assignments import AssignmentRow, SidecarResolver, read_assignments, sidecar_for_source, with_versions, write_assignments  # noqa: E402

csv.field_size_limit(2**31 - 1)
RAW = HERE.parent
ENTRIES = ROOT / "data/other/params/20261231-munda-etyma.csv"
HEADS = ROOT / "data/other/forms/20261231-munda-etyma.csv"
KHERWARIAN_ENTRIES = ROOT / "data/other/params/20260828-munda-proto-kherwarian.csv"
MARK = "munda_etyma_1985: "
KHERWARIAN = {"sa", "mu", "ho", "Mahali", "Birhor", "kw", "Asuri", "Turi", "Koda", "Kodaku", "Birjia",
              "KolBangladesh", "PreMu"}
MUNDA = KHERWARIAN | {"so", "go", "gu", "re", "gt", "kh", "ju", "ko"}

# ------------------------------------------------------------------------------- words

SPELLINGS = [("ɔ", "o"), ("ɛ", "e"), ("ə", "a"), ("ɑ", "a"), ("ʌ", "a"), ("ɪ", "i"), ("ʊ", "u"), ("ɨ", "i"),
             ("æ", "e"), ("ɖ", "ḍ"), ("ʈ", "ṭ"), ("ɽ", "ṛ"), ("ɳ", "ṇ"), ("ɲ", "ñ"), ("ɟ", "j"), ("dʒ", "j"),
             ("dʑ", "j"), ("tʃ", "c"), ("tɕ", "c"), ("ʃ", "s"), ("ɡ", "g"), ("ʰ", "h"), ("ʱ", "h"), ("ʸ", ""),
             ("y", "i"), ("w", "v"), ("ʋ", "v"), ("v", "u"), ("ᵑ", "ŋ"), ("ᵐ", "m"), ("ⁿ", "n"), ("ᶯ", "ṇ")]
LOOSER = [("ḍ", "d"), ("ṭ", "t"), ("ṛ", "r"), ("ṇ", "n"), ("ñ", "n"), ("ŋ", "n"), ("ḷ", "l"), ("h", "")]
VOICELESS = {"b": "p", "d": "t", "ḍ": "ṭ", "j": "c", "g": "k"}
ASCII_SOURCES = {"DSGO", "DSGT", "DSKH", "DHED"}   # their words still stand in the archive's ASCII letters


def bare(form: str, loose: bool = False) -> str:
    """A word without what the sources write differently: length, accents, glottal closure, final voicing."""
    form = re.sub(r"\s+\([^)]*\)", "", form)          # "(C-F)", "(i.e. naʔ)"
    form = unicodedata.normalize("NFD", form.lower())
    form = re.sub(r"[ʔˀ'’ʼ`ːˈˌ:.\-=() ?!*\[\]˺ˑ–+_\"/~]", "", form)
    form = re.sub(r"n\u0303", "ñ", form)
    form = "".join(c for c in form if not unicodedata.combining(c) or c == "\u0323")
    form = unicodedata.normalize("NFC", form)
    for old, new in SPELLINGS + (LOOSER if loose else []):
        form = form.replace(old, new)
    if loose:
        form = re.sub(r"(.)\1+", r"\1", form)
    return form[:-1] + VOICELESS.get(form[-1], form[-1]) if form else ""


def keys(language: str, form: str, loose: bool = False) -> set[str]:
    """The bare forms under which a word is looked up; a Sora noun also without its suffix -ən or -n."""
    forms = {form}
    if language == "so":
        forms.add(re.sub(r"\s*\(C-F\)$", "", form))
        forms |= {re.sub(r"-[əɑa]?n$", "", f) for f in forms} | {re.sub(r"(?<=\w{3})ən$", "", f) for f in forms}
    found = {bare(f, loose) for f in forms}
    if loose:   # a loosened word of one or two letters fits too much
        found = {f if len(f) > 2 else "=" + re.sub(r"(.)\1+", r"\1", bare(g)) for g in forms for f in [bare(g, True)]}
    return found - {"", "="}


STOP = set("""to the a an of or and in on be by with for from as at is are was it its one ones sb sth something
 someone somebody somewhere tr itr intr trans vt vi vtr adj adv n v vb etc into out up down off over so that this these
 those which who whom what when where how than then there here not no do does done don make made making used use using
 get gets got have has had go goes come lit cf eg ie esp also very more most much many all any other active middle
 causative reflexive transitive intransitive suffix prefix verb noun mark marker form particle he she they we you i
 his her him them their my your me us our thou thee thy thine mine see id ex possible example especially usually
 sci""".split())
WEAK = set("""kind sort type species name small big little large great long short certain particular person thing people man
 woman part place time like as old new young white black red""".split())
GRAMMAR = set("""st nd rd th first second third person persons singular plural dual sg sing pl du inclusive exclusive
 incl excl including addressee addressed familiar informal formal honorific pronoun pron proform pro form masculine
 feminine neuter fam subject object possessive possessiv marker suffix affix prefix particle emphatic reflexive two
 three or more both all to the a an of be and in not""".split())
PRONOUNS = {"i": "I", "me": "I", "my": "I", "mine": "I", "we": "WE", "us": "WE", "our": "WE", "you": "YOU",
            "thou": "YOU", "thee": "YOU", "thy": "YOU", "thine": "YOU", "your": "YOU", "ye": "YOU", "he": "HE", "she": "HE", "him": "HE",
            "his": "HE", "her": "HE", "they": "THEY", "them": "THEY", "their": "THEY", "this": "THIS",
            "these": "THIS", "that": "THAT", "those": "THAT", "who": "WHO", "whom": "WHO", "what": "WHAT",
            "which": "WHAT", "here": "HERE", "there": "THERE"}
SAME = {"men": "man", "women": "woman", "feet": "foot", "teeth": "tooth", "children": "child", "lice": "louse",
        "mice": "mouse", "geese": "goose", "oxen": "ox", "leaves": "leaf", "wives": "wife", "knives": "knife",
        "ate": "eat", "eaten": "eat", "bitten": "bite", "broken": "break", "burnt": "burn", "stolen": "steal",
        "sat": "sit", "slept": "sleep", "dead": "die", "death": "die", "cooked": "cook", "ripe": "ripen",
        "theft": "steal", "thief": "steal", "speech": "speak", "spoken": "speak", "fried": "fry", "cries": "cry",
        "cried": "cry", "dried": "dry", "tied": "tie", "paddy": "rice", "hailstone": "hail", "ploughing": "plough",
        "plow": "plough", "plowing": "plough", "grey": "gray", "rotten": "rot", "heard": "hear", "gone": "go",
        "went": "go", "came": "come", "drunken": "drunk", "intoxicated": "drunk", "faeces": "feces", "colour": "color"}
# words that dictionaries use for the same thing; a word may stand in several lines
SYNONYMS = """belly stomach abdomen gut guts intestine intestines bowel bowels entrails
one single alone only
friend companion comrade mate
fingernail toenail nail claw talon
burn roast bake parch fry grill toast
hot heat warm burn boil
up above upper top over upward on
down below under beneath low lower downward
arm hand palm
leg foot
man person people human male husband being boy
woman female wife lady girl
child son daughter boy girl offspring baby infant kid young
young youth youthful
old aged elder ancient mature
turtle tortoise
sharp blade edge sharpen
cow bullock ox bull cattle
hail snow ice frost
feces excrement dung defecate shit stool
leopard tiger panther
inside below in into within
skin husk bark peel hide leather shell rind chaff
powder flour husk bran chaff
bed cot bedstead charpoy couch
forest hill mountain jungle grove wood
front first forehead ahead before early advance previous former earlier forward
family clan sept tribe lineage
other another different
brain mind
wood firewood fuel timber log fire
middle half center centre
meat flesh
hear listen heed obey
hen chicken fowl cock rooster poultry
walk go move leave depart
take bring fetch carry get
long length tall high
small little short few tiny
sweep broom
laugh smile
throat neck nape
sound noise voice shout
smoke tobacco
strength force power strong able
cloud sky heaven cloudy
chest breast bosom
rain water
wind air breeze
house room hut home build
catch grab seize hold grasp
leak drip drop
good well nice beautiful fine lovely
arrive reach
hunt prey game
sun day today daytime
shame ashamed shy blush modesty shyness bashful
sweat perspire perspiration
dirt dirty filth
speak say tell talk language word story matter
brother sibling
sister sibling
sand dust
meet welcome encounter
shrimp prawn
drunk drunkard intoxicated
night evening dark darkness dusk twilight
look see watch gaze
bitter astringent raw
give distribute share serve divide
gazelle antelope deer chevrotain chousingha
path way road street
roof thatch
quiet silent
insect beetle
wet moist soak damp
greet hello salute greeting
rat mouse
illness sickness ill sick disease pain fever ache suffering hurt
weep cry
earth ground soil land
flower blossom bloom
swallow drink
crush grind pound
porridge gruel
frog toad
heart liver
bag sack
thread string rope cord
kill die
begin start
mushroom toadstool
excrement rubbish dunghill
stand rise arise
root stem trunk
sky god sun
chameleon lizard
ripen egg
banyan banian
spit spittle saliva
urine urinate
beard moustache mustache
grass straw
"""


def stem(word: str) -> str:
    word = SAME.get(word, word)
    for ending, new in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            rest = word[: -len(ending)] + new
            if len(rest) > 3 and rest[-1] == rest[-2] and rest[-1] not in "lsez":
                rest = rest[:-1]
            return SAME.get(rest, rest).rstrip("e") if len(rest) > 3 else SAME.get(rest, rest)
    return word.rstrip("e") if len(word) > 3 else word


GROUPS = defaultdict(set)
for _number, _line in enumerate(SYNONYMS.split("\n")):
    for _word in _line.split():
        GROUPS[stem(_word)].add(_number)


def meaning(gloss: str) -> tuple[frozenset, frozenset]:
    """The content words of a gloss: those that say something, and all of them with "big", "man" or "kind" too."""
    text = re.sub(r"\{sci\.name\}|%\S+", " ", gloss.lower())[:110].replace("1st", "first").replace("2nd", "second").replace("3rd", "third")
    tokens = [w for w in re.findall(r"[a-z]+", text) if len(w) > 1 or w == "i"]
    rest = [w for w in tokens if w not in GRAMMAR]
    if all(w in PRONOUNS for w in rest):       # "we two (inclusive)", "second person singular"
        found = {PRONOUNS[w] for w in rest}
        number = {"pl": "plural", "du": "dual"}
        number = {number.get(w, w) for w in tokens} & {"plural", "dual"}
        if not found and number | ({"person", "singular", "sg"} & set(tokens)):
            found = {("WE" if number else "I") if "first" in tokens else "YOU" if "second" in tokens else
                     "THEY" if "third" in tokens else ""} - {""}
        if "WE" in found or len(found & {"I", "YOU", "HE", "THEY"}) > 1 and "I" in found:
            found = {"WE"}
        elif "YOU" in found:
            found = {"YOU"}
        elif found == {"THEY"}:
            found |= number
        if found:
            return frozenset(found), frozenset(found)
    words = {stem(w) for w in tokens if w not in STOP}
    strong = words - {stem(w) for w in WEAK}
    if not words and len(tokens) <= 4:
        words = {stem(w) for w in tokens if w not in ("to", "the", "a", "an", "of", "be")}
    return frozenset(strong), frozenset(words | strong)


def shared(a: tuple, b: tuple) -> float:
    """How well two meanings agree, from 0 to 1; a synonym counts a little less than the same word."""
    left, right = (a[0], b[0]) if a[0] and b[0] else (a[1], b[1])
    if not left or not right:
        return 0
    points = 0.0
    for word in left:
        if word in right:
            points += 1
        elif GROUPS.get(word) and any(GROUPS[word] & GROUPS.get(w, set()) for w in right):
            points += 0.6
    return points / (len(left) * len(right)) ** 0.5


# ------------------------------------------------------------------------------- evidence


def load_sets() -> list[dict]:
    with (HERE / "sets.tsv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    words = {str(s["set"]): s["words"] for s in read_sets.read_sets()}
    for row in rows:
        row["numbers"] = [n for n in row["Numbers"].split() if n[0] in "VK"]
        row["deep"] = row["Proto_Munda"].strip("-")
        row["kherwarian"] = [i.strip("()") for i in row["Proto_Kherwarian"].split()]
        row["parented"] = [i for i in row["Proto_Kherwarian"].split() if not i.startswith("(")]
        row["words"] = words.get(row["Set"], [])
        row["leave"] = [(a, bare(b, True)) for a, _, b in
                        (x.strip().partition(":") for x in row["Leave_Out"].split(";") if x.strip())]
    return rows


def left_out(row: dict, language: str, form: str) -> bool:
    return any(l == language and (not f or f in keys(language, form, True) | {bare(form, True)}) for l, f in row["leave"])


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def kherwarian_names() -> dict[str, tuple[set[str], str]]:
    """The spellings of each Proto-Kherwarian entry in bare form, and its meaning."""
    names = {}
    for path in (KHERWARIAN_ENTRIES, ENTRIES):
        with path.open(encoding="utf-8") as handle:
            for entry, language, name, gloss, *_ in csv.reader(handle):
                if language == "PKher":
                    names[entry] = spellings(name), gloss
    return names


def spellings(name: str) -> set[str]:
    parts = [name, *re.split(r"\s*[~/]\s*", name)]
    return {bare(x, True) for p in parts for x in (re.sub(r"\(([^)]*)\)", r"\1", p), re.sub(r"\([^)]*\)", "", p))} - {""}


def close(a: str, b: str) -> bool:
    """At most one letter apart, or two in words of six letters and more."""
    if abs(len(a) - len(b)) > 2:
        return False
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1] <= (2 if min(len(a), len(b)) >= 6 else 1 if max(len(a), len(b)) >= 3 else 0)


def ipa(form: str) -> str:
    """Pinnow, Munda and in part Rau write j for y and ɟ for j."""
    return form.replace("j", "y").replace("ɟ", "j")


def rau_words() -> list[tuple[str, str, str]]:
    """The words that Rau 2019 cites, as (language, etymon, form).

    Where Jambu has the whole dictionary that Rau cites, its entry took the place of his excerpt; links.tsv says which.
    """
    with (RAW / "munda_batch_2026/links.tsv").open(encoding="utf-8") as handle:
        moved = {r["Entry_Key"]: r for r in csv.DictReader(handle, delimiter="\t") if r["Route"] == "rau"}
    found = []
    for path in sorted((ROOT / "data/other/forms").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            found += [(row[0], moved[row[10]]["Parameter_ID"], moved[row[10]]["Rau_Form"])
                      for row in csv.reader(handle) if len(row) > 10 and row[10] in moved]
    with (ROOT / "data/munda/forms.csv").open(encoding="utf-8") as handle:
        found += [tuple(row[:3]) for row in csv.reader(handle)]
    return list(dict.fromkeys(found))


def gather(sets: list[dict]) -> tuple[list[tuple], dict[str, tuple]]:
    """Every cited word as (language, form, gloss, etymon, set, where), and Pinnow's words by Entry_Key.

    ``where`` is "S" for Stampe's file, a set number such as "V6" for Pinnow, "M" for Munda 1968, "R" for Rau 2019.
    """
    names = kherwarian_names()
    pinnow = defaultdict(list)
    for row in read_csv(RAW / "20260828-pinnow-munda-audit.csv"):
        if row["Pinnow_Set"]:
            pinnow[row["Pinnow_Set"]].append(row)

    def node(row: dict, language: str, form: str) -> str:
        if language in KHERWARIAN:
            form = bare(form, True)
            exact = [e for e in row["kherwarian"] if form in names[e][0]]
            near = exact or [e for e in row["kherwarian"] if any(close(form, n) for n in names[e][0])]
            if near:
                return near[0]
        return row["deep"]

    places = defaultdict(list)
    for row in sets:
        for number in row["numbers"]:
            places[number].append(row)
    pinnow_set = {}         # Entry_Key -> set and etymon

    cited = []
    for row in sets:
        for language, form, gloss in row["words"]:
            if language != "PKher" and not left_out(row, language, form):
                cited.append((language, form, gloss, node(row, language, form), row, "S"))
        for number in row["numbers"]:
            for word in pinnow[number]:
                language, form = word["Language_ID"], ipa(word["Final_Form"])
                if left_out(row, language, form) or left_out(row, language, word["Final_Form"]):
                    continue
                # Stampe divides a few of Pinnow's sets: the word goes where he puts it
                if len(places[number]) > 1 and not any(
                        l == language and bare(f, True) == bare(form, True) for l, f, _ in row["words"]):
                    continue
                cited.append((language, form, word["Raw_Gloss"], node(row, language, form), row, number))
                if word["Entry_Key"]:       # a record that was not installed has none
                    pinnow_set[word["Entry_Key"]] = cited[-1]
    children = {e: row for row in sets for e in row["kherwarian"]}
    for word in read_csv(RAW / "20260828-munda-proto-kherwarian-audit.csv"):
        if word["Parameter_ID"]:
            cited.append((word["Language_ID"], ipa(word["Final_Form"]), word["Final_Gloss"], word["Parameter_ID"],
                          children.get(word["Parameter_ID"]), "M"))
    below = defaultdict(list)
    for row in sets:
        if row["deep"]:
            below[row["deep"]] += row["parented"]
    rau_names = {}
    with (ROOT / "data/munda/params.csv").open(encoding="utf-8") as handle:
        for entry, name, _, gloss, *_ in csv.reader(handle):
            rau_names[entry] = gloss
    for language, etymon, form in rau_words():
        if language not in MUNDA or "(" in form or (etymon, form) == ("m34", "rimil"):
            continue        # rimil stands under Rau's *rimil (m117) too
        target = etymon
        if language in KHERWARIAN:
            target = next((e for e in below[etymon] if any(close(bare(form, True), n) for n in names[e][0])), etymon)
        for spelling in dict.fromkeys((form, ipa(form))):
            cited.append((language, spelling, rau_names[etymon], target, None, "R"))
    return [c for c in cited if c[3] and bare(c[1])], {k: c for k, c in pinnow_set.items() if c[3]}


# ------------------------------------------------------------------------------- matching


def parents(sets: list[dict]) -> dict[str, str]:
    """Proto-Kherwarian entry -> Proto-Munda level entry."""
    result = {}
    for row in sets:
        for entry in row["parented"] if row["deep"] else ():
            if result.setdefault(entry, row["deep"]) != row["deep"]:
                raise ValueError(f"{entry}: {result[entry]} and {row['deep']}")
    return result


def match(words: list[dict], cited: list[tuple], pinnow_set: dict[str, tuple], above: dict[str, str]) -> dict[str, tuple]:
    """Word ID -> (etymon, how, cited word, agreement of the meanings), or -> (None, 'several', candidates, ...).

    A word needs ID, Key, Language_ID, Form, Gloss and Source.
    """
    exact, loose, sister = defaultdict(list), defaultdict(list), defaultdict(list)
    for c in cited:
        c = (*c, meaning(c[2]))
        for key in keys(c[0], c[1]):
            exact[c[0], key].append(c)
            if c[0] in KHERWARIAN:
                sister[key].append(c)
        for key in keys(c[0], c[1], True):
            loose[c[0], key].append(c)
    result = {}
    with (HERE / "not_linked.tsv").open(encoding="utf-8") as handle:
        refused = {(r["Language"], r["Form"], r["Gloss"]) for r in csv.DictReader(handle, delimiter="\t")}
    for word in words:
        if (word["Language_ID"], word["Form"], word["Gloss"][:30].strip()) in refused:
            continue
        if word["Key"] in pinnow_set:
            result[word["ID"]] = pinnow_set[word["Key"]][3], "Pinnow's set", pinnow_set[word["Key"]], 1
            continue
        language, form, sense = word["Language_ID"], word["Form"], meaning(word["Gloss"])
        if word["Source"].split("[")[0] in ASCII_SOURCES:
            form = read_sets.house(form)
        same, loosely = sorted(keys(language, form)), sorted(keys(language, form, True))
        steps = [("same word", [c for k in same for c in exact.get((language, k), ())]),
                 ("same word, loosely", [c for k in loosely for c in loose.get((language, k), ())])]
        if language in KHERWARIAN:
            steps.append(("sister language", [c for k in same for c in sister.get(k, ())]))
        for how, found in steps:
            scored = {}
            for c in found:
                score = shared(sense, c[6])
                if score > scored.get(c[3], (0, None))[0]:
                    scored[c[3]] = score, c
            for entry in list(scored):       # a Proto-Kherwarian entry stands for the etymon above it
                if above.get(entry) in scored:
                    scored.pop(above[entry])
            if not scored:
                continue
            ranked = sorted(scored.items(), key=lambda x: -x[1][0])
            if len(ranked) > 1 and ranked[0][1][0] < 1.2 * ranked[1][1][0]:
                result[word["ID"]] = None, "several", [c for _, (_, c) in ranked], ranked[0][1][0]
            else:
                result[word["ID"]] = ranked[0][0], how, ranked[0][1][1], ranked[0][1][0]
            break
    return result


# ------------------------------------------------------------------------------- writing


def citation(cited: tuple, kherwarian: dict[str, str]) -> str:
    """Where the set stands that a word was matched with."""
    etymon, row, where = cited[3:6]
    if where == "S":
        return f"stampe1985etyma[p. {row['Page']}, set {row['Set']}]"
    if where == "M":
        return kherwarian[etymon]
    return "rau" if where == "R" else f"pinnow1959versuch[set {where}]"


def set_citation(row: dict) -> str:
    """The set itself: Stampe's, or one of Pinnow's that Stampe does not name."""
    return f"stampe1985etyma[p. {row['Page']}, set {row['Set']}]" if row["Page"] else f"pinnow1959versuch[set {row['Set']}]"


def linked_by_importer() -> set[str]:
    """The Entry_Keys of the Munda words whose source file names their etymon."""
    keys = set()
    for path in (ROOT / "data/other/forms").glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as handle:
            keys |= {row[10] for row in csv.reader(handle) if len(row) > 10 and row[0] in MUNDA and row[1]}
    return keys


def head_rows() -> list[list[str]]:
    """One row for each entry above Proto-Kherwarian, which gives it the mark that its head is a cited word."""
    with ENTRIES.open(encoding="utf-8", newline="") as handle:
        return [[language, entry, head, gloss, "", "", "", source, "", "", entry, "", "", "", "not-reconstructed"]
                for entry, language, head, gloss, source in csv.reader(handle) if language == "PMu"]


def main() -> None:
    build, registry = Path(sys.argv[1]), Path(sys.argv[2])
    with HEADS.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(head_rows())
    sets = load_sets()
    cited, pinnow_set = gather(sets)
    above = parents(sets)

    present = read_assignments()
    others = [r for r in present if not r["Notes"].startswith(MARK)]
    own = {r["Form_ID"] for r in present if r["Notes"].startswith(MARK)}
    parented = {e["Child_ID"] for e in read_csv(build / "edges.csv") if e["Rank"] == "1"} - own
    keyed = {r["Form_ID"]: r["Source_Key"] for r in read_csv(registry) if r["Status"] == "active" and r["Source_Key"]}
    words = [dict(w, Key=keyed.get(w["ID"], "")) for w in read_csv(build / "forms.csv")
             if w["Language_ID"] in MUNDA and w["ID"] not in parented and w["Status"] != "entry"
             and "loanword" not in w["Tags"].split()]
    by_importer = linked_by_importer()
    words = [w for w in words if w["Key"] not in by_importer]
    found = match(words, cited, pinnow_set, above)

    with KHERWARIAN_ENTRIES.open(encoding="utf-8", newline="") as handle:
        kherwarian = {entry: source for entry, _, _, _, source in csv.reader(handle)}
    entry_ids = {r["Legacy_ID"]: r["Form_ID"] for r in read_csv(registry)
                 if r["Status"] == "active" and r["Legacy_ID"] in kherwarian}
    files = SidecarResolver([]).entry_keys

    def link(child: str, etymon: str, source: str, note: str, stem: str) -> AssignmentRow:
        return AssignmentRow(Form_ID=child, Etymon_ID=etymon, Kind="reflex", Rank="1", Status="accepted", Source=source,
                             Notes=MARK + note, Pos="", path=sidecar_for_source(stem))

    rows = []
    for word in words:
        etymon, how, evidence, _ = found.get(word["ID"], (None,) * 4)
        if etymon:
            note = "one of the set's words" if how == "Pinnow's set" else "the set cites {} {} ‘{}’".format(*evidence)
            rows.append(link(word["ID"], etymon, citation(evidence, kherwarian),
                             f"{word['Language_ID']} {word['Form']}: {note}", files[word["Key"]]))
    for row in sets:
        for entry in row["parented"] if row["deep"] else ():
            rows.append(link(entry_ids[entry], row["deep"], set_citation(row), f"{entry} is the Proto-Kherwarian form of the set",
                             KHERWARIAN_ENTRIES.stem))
    write_assignments(others + with_versions({r["Form_ID"]: r for r in rows}.values(), present))
    print(f"{len(words):,} words without an etymon; {sum(1 for v in found.values() if v[0]):,} linked, "
          f"{sum(1 for v in found.values() if not v[0])} fit several etyma; {len(above)} Proto-Kherwarian entries placed")
    print(Counter(v[1] for v in found.values()).most_common())


if __name__ == "__main__":
    main()
