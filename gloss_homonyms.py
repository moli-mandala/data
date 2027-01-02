"""Tell the meanings of an English gloss apart: 'fly' the insect from 'fly' through the air.

``concepts.py`` links a gloss to Concepticon by its spelling alone, so every word glossed 'fly' got
the meaning FLY (MOVE THROUGH AIR), the insects too. ``gloss_homonyms.tsv`` lists the English words
for which that goes wrong, with their meanings and the words that give each meaning away when they
stand in the same gloss. A word of the database gets the first meaning that one of these settles:

1. its own gloss: 'to fly' is a verb and 'a fly' a noun, and 'fly, mosquito' contains a word that
   goes with the insect;
2. its family: the meaning of its relatives, the nearest first;
3. its tags: a word that its source calls a noun is the insect (its relatives then get a second
   look). They describe the word and not its gloss, so they come after its family;
4. its source: the meaning of the same gloss elsewhere in the same source;
5. its form: the meaning of the words that look like it;
6. the usual meaning of the English word, where the table marks one.

What none of them settles keeps the link that the spelling gives.

The columns of the table: ``Word`` is the English word as it stands in a gloss, without 'to' or an
article ('mould, mold' are two spellings of one). ``Concept_ID`` holds the Concepticon number that a
word with this meaning gets; numbers after it are close meanings that may stay instead. It is empty
where Concepticon has no such meaning, and then the word gets no link. ``POS`` holds n, v and a for
noun, verb and other. ``Default`` marks the usual meaning, one for each part of speech at most.
``Clues`` are the beginnings of words; one that ends in $ is the whole word.

``python gloss_homonyms.py`` prints how each English word was settled, and how often steps 2 to 5
are right about the words that need no help.
"""

import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

TABLE = Path(__file__).with_name("gloss_homonyms.tsv")
STEPS = ("own gloss", "family", "tags", "source", "form", "default")

Sense = namedtuple("Sense", "ids name pos default clues")
Mention = namedtuple("Mention", "id word lang form gloss tags source marker")

CATEGORY = {"n": "noun", "v": "verb", "a": "adjective"}
POS_TAGS = {
    "v": {"verb", "tr", "intr", "caus", "pret", "past", "pres", "3sg", "1sg", "2sg", "impv", "inf", "ptcp", "aor"},
    "n": {"noun", "m", "f", "n", "mf", "nt", "neut", "masc", "fem"},
    "a": {"adj", "adv", "postp"},
}
TENSES = {"pret", "past", "ptcp", "aor"}
# A word for 'light' or 'fast' is a verb in these languages, so the tags of their verbs allow an English adjective, too.
STATES = {"Kuki-Chin-form-I", "Kuki-Chin-form-II", "Kuki-Chin-form-III", "Kuki-Chin-invariant"}

_BRACKETS = re.compile(r"\([^()]*\)|\[[^][]*\]|\{[^{}]*\}")
_SEPARATORS = re.compile(r"[;,/:]| or ")


def read_senses(path=TABLE):
    """Return {word: [Sense, ...]}; two spellings of a word share one list."""
    senses = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            clues = [c[:-1] + " " if c.endswith("$") else c for c in row["Clues"].split(", ") if c]
            sense = Sense(
                tuple(row["Concept_ID"].split()),
                row["Meaning"],
                row["POS"],
                row["Default"] == "*",
                tuple(" " + c for c in clues),
            )
            senses.setdefault(row["Word"], []).append(sense)
    return {word: group for words, group in senses.items() for word in words.split(", ")}


def pieces(gloss):
    """Split a gloss into its senses: [(text without brackets, 'to' or article), marker), ...]."""
    text = re.sub(r"<[^>]+>", "", gloss.lower())
    while (bare := _BRACKETS.sub(" ", text)) != text:
        text = bare
    out = []
    for part in _SEPARATORS.split(text):
        part = re.sub(r"^\d+[.)]\s*", "", " ".join(part.split()).strip(" .'‘’\"“”?*!-–"))
        marker = ""
        if part.startswith("to "):
            marker, part = "v", part[3:]
        elif article := re.match(r"(?:an?|the) ", part):
            marker, part = "n", part[article.end() :]
        if part:
            out.append((part, marker))
    return out


def plain(text):
    """The words of a text between single spaces, for looking up clues."""
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def by_clue(senses, text):
    """The one of the senses with the most clues in the text, or None."""
    hits = [sum(map(text.count, sense.clues)) for sense in senses]
    best = max(hits)
    return senses[hits.index(best)] if best and hits.count(best) == 1 else None


def by_tags(senses, tags):
    """The senses that fit the part of speech in the tags; all of them where that says nothing."""
    tags = set(tags.split())
    kinds = [pos for pos, names in POS_TAGS.items() if tags & names]
    allowed = {"v", "a"} if kinds == ["v"] and tags & STATES else set(kinds)
    fitting = [sense for sense in senses if allowed & set(sense.pos)] if len(kinds) == 1 else []
    return fitting or senses


def by_own_gloss(senses, mention):
    """Return (the senses that 'to' or an article allow, the one that the gloss itself settles)."""
    fitting = [sense for sense in senses if not mention.marker or mention.marker in sense.pos]
    if len(fitting) < 2:
        # 'to comb' is a verb and the table has none: nothing to choose from
        return fitting, fitting[0] if fitting else None
    text = plain(mention.gloss) + plain(" ".join(TENSES & set(mention.tags.split())))
    return fitting, by_clue(fitting, text) or by_clue(by_tags(fitting, mention.tags), text)


def winner(votes, fitting, least, share):
    """The sense with that share of the votes for the fitting senses, if there are enough votes."""
    votes = [(votes[sense], sense) for sense in fitting if votes.get(sense, 0) > 0]
    total = sum(n for n, _ in votes)
    if votes and total >= least:
        most, sense = max(votes, key=lambda vote: vote[0])
        if most / total >= share:
            return sense
    return None


_LETTERS = str.maketrans(
    {
        **dict(zip("ʰʱŋɲɳʈɖɽʃʂʒʑɕəɔɛɪʊɑɐwʋβɦɣχðθæʌɨɯuyɟ", "hhnnntdrsszzsaoeiuaavvvhgxdteaiuujj")),
        "ː": "",
        "ˑ": "",
    }
)


def letter_pairs(form):
    """Pairs of neighbouring letters, without accents, length or doubling."""
    text = unicodedata.normalize("NFD", form.lower().translate(_LETTERS))
    text = "".join(c for c in text if c.isalpha() and not unicodedata.combining(c))
    text = "^" + re.sub(r"(.)\1+", r"\1", text) + "$"
    return frozenset(text[i : i + 2] for i in range(len(text) - 1))


class Settler:
    """Settles the meaning of every word whose gloss has one English word of the table."""

    def __init__(self, senses, mentions, ancestors, gloss_of, clade_of):
        self.senses, self.mentions = senses, mentions
        self.ancestors, self.gloss_of = ancestors, gloss_of
        self.clades = [clade_of.get(m.lang, "") for m in mentions]
        self.pairs = [letter_pairs(m.form) for m in mentions]
        self.fitting, self.sense, self.step = [], {}, {}
        for i, mention in enumerate(mentions):
            fitting, sense = by_own_gloss(senses, mention)
            self.fitting.append(fitting)
            if sense:
                self.sense[i], self.step[i] = sense, "own gloss"
        self.older = {}

    def older_word(self, form):
        """The sense that the gloss of an older word points to."""
        if form not in self.older:
            self.older[form] = by_clue(self.senses, plain(self.gloss_of.get(form, "")))
        return self.older[form]

    def count_families(self):
        """Count the meanings below each word, from the words that needed no relatives themselves."""
        self.descendants = defaultdict(Counter)
        for i, sense in self.sense.items():
            if self.step[i] != "family":
                for form in (self.mentions[i].id, *self.ancestors(self.mentions[i].id)):
                    self.descendants[form][sense] += 1

    def by_family(self, i, fitting, without=None):
        """The nearest ancestor whose descendants mostly have one meaning tells it."""
        me = self.mentions[i].id
        # 'bow' the weapon comes from 'to bend': an older word of another kind says nothing
        same_kind = by_tags(fitting, self.mentions[i].tags)
        for form in (me, *self.ancestors(me)):
            votes = Counter(self.descendants.get(form, ()))
            if without:
                votes[without] -= 1
            if form != me and self.older_word(form) in same_kind:
                votes[self.older_word(form)] += 2
            if sense := winner(votes, fitting, 1, 0.7):
                return sense
        return None

    def by_tag(self, i, fitting):
        """The one meaning that the part of speech leaves, or None."""
        left = by_tags(fitting, self.mentions[i].tags)
        return left[0] if len(left) == 1 else None

    def count_glosses(self):
        self.same_gloss = defaultdict(Counter)
        for i, sense in self.sense.items():
            self.same_gloss[self.mentions[i].source, plain(self.mentions[i].gloss)][sense] += 1

    def by_source(self, i, fitting, without=None):
        votes = Counter(self.same_gloss[self.mentions[i].source, plain(self.mentions[i].gloss)])
        if without:
            votes[without] -= 1
        return winner(votes, fitting, 3, 0.8)

    def index_forms(self):
        self.with_pair = defaultdict(list)
        for i in sorted(self.sense):
            for pair in self.pairs[i]:
                self.with_pair[pair].append(i)

    def by_form(self, i, fitting, test=False):
        """Similar forms vote, the more alike the more weight; one of the same branch counts more."""
        me, shared, votes = self.mentions[i], Counter(), Counter()
        for pair in sorted(self.pairs[i]):
            shared.update(self.with_pair.get(pair, ()))
        for j, n in sorted(shared.items()):
            other = self.mentions[j]
            if other.id == me.id:
                continue
            if test and (self.step[j] != "own gloss" or (other.lang, other.form) == (me.lang, me.form)):
                continue
            alike = 2 * n / (len(self.pairs[i]) + len(self.pairs[j]))
            if alike >= 0.55:
                votes[self.sense[j]] += alike**3 * (1.5 if self.clades[i] == self.clades[j] else 1)
        return winner(votes, fitting, 0.5, 0.75)

    def run(self):
        def settle(step, find):
            open_ones = [i for i, fitting in enumerate(self.fitting) if fitting and i not in self.sense]
            found = {i: find(i, self.fitting[i]) for i in open_ones}
            for i, sense in found.items():
                if sense:
                    self.sense[i], self.step[i] = sense, step

        self.count_families()
        settle("family", self.by_family)
        settle("tags", self.by_tag)
        self.fitting = [by_tags(left, mention.tags) for left, mention in zip(self.fitting, self.mentions)]
        self.count_families()
        settle("family", self.by_family)
        self.count_glosses()
        settle("source", self.by_source)
        self.index_forms()
        settle("form", self.by_form)

        def usual(_, fitting):
            defaults = [sense for sense in fitting if sense.default]
            return defaults[0] if len(defaults) == 1 else None

        settle("default", usual)
        return self

    def test(self):
        """Let steps 2 to 5 find what is already known: {step: [right, tried]}."""
        score = {step: [0, 0] for step in STEPS[1:5]}
        for i, sense in self.sense.items():
            # where the part of speech leaves one meaning, act as if it were unknown
            fitting = self.fitting[i] if len(self.fitting[i]) > 1 else self.senses
            if self.step[i] == "own gloss":
                guesses = {
                    "family": self.by_family(i, fitting, sense),
                    "tags": self.by_tag(i, self.senses),
                    "form": self.by_form(i, fitting, test=True),
                }
            elif self.step[i] == "family":
                # the same gloss has the same clues, so only a family can test this step
                guesses = {"source": self.by_source(i, fitting, sense)}
            else:
                continue
            for step, guess in guesses.items():
                if guess:
                    score[step][0] += guess == sense
                    score[step][1] += 1
        return score


def settle(cldf="cldf", table=TABLE):
    """Return {English word: Settler} for the tables in the folder ``cldf``."""
    cldf = Path(cldf)
    senses = read_senses(table)
    any_word = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, senses), key=len, reverse=True)) + r")\b")
    parents = defaultdict(list)
    with open(cldf / "edges.csv", encoding="utf-8", newline="") as f:
        for edge in csv.DictReader(f):
            if edge["Kind"] != "component":
                parents[edge["Child_ID"]].append(edge["Parent_ID"])
    older = {parent for group in parents.values() for parent in group}
    with open(cldf / "languages.csv", encoding="utf-8", newline="") as f:
        clade_of = {row["ID"]: row["Clade"] for row in csv.DictReader(f)}

    mentions, gloss_of = defaultdict(list), {}
    with open(cldf / "forms.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            gloss = row["Gloss"]
            if row["ID"] in older:
                gloss_of[row["ID"]] = gloss
            if not any_word.search(gloss.lower()):
                continue
            source = re.split(r"[;\[]", row["Source"], maxsplit=1)[0]
            for word, marker in dict.fromkeys(pieces(gloss)):
                if word in senses:
                    mentions[word].append(
                        Mention(row["ID"], word, row["Language_ID"], row["Form"], gloss, row["Tags"], source, marker)
                    )

    known = {}

    def ancestors(form):
        """Older words of a word, the nearest first."""
        if form not in known:
            seen, queue = {form: None}, [form]
            while queue and len(seen) <= 12:
                for parent in parents.get(queue.pop(0), ()):
                    if parent not in seen:
                        seen[parent] = None
                        queue.append(parent)
            known[form] = tuple(seen)[1:]
        return known[form]

    # two spellings of one word are settled together
    groups = defaultdict(list)
    for word in senses:
        groups[id(senses[word])].append(word)
    settlers = {}
    for words in groups.values():
        together = [mention for word in words for mention in mentions[word]]
        settler = Settler(senses[words[0]], together, ancestors, gloss_of, clade_of).run()
        settlers[", ".join(words)] = settler
    return settlers


def settled_meanings(cldf="cldf", table=TABLE):
    """Return {form ID: {English word: [Sense, ...]}} without the words that stay undecided."""
    meanings, undecided = defaultdict(lambda: defaultdict(list)), set()
    for settler in settle(cldf, table).values():
        for i, mention in enumerate(settler.mentions):
            if i in settler.sense:
                meanings[mention.id][mention.word].append(settler.sense[i])
            else:
                undecided.add((mention.id, mention.word))
    for form, word in undecided:
        meanings[form].pop(word, None)
    return {form: dict(words) for form, words in meanings.items() if words}


def main():
    steps, score = Counter(), {step: [0, 0] for step in STEPS[1:5]}
    for word, settler in settle(*sys.argv[1:]).items():
        found = Counter(settler.step.values())
        steps.update(found)
        steps["not settled"] += len(settler.mentions) - len(settler.sense)
        for step, (right, tried) in settler.test().items():
            score[step][0] += right
            score[step][1] += tried
        meanings = Counter(sense.name for sense in settler.sense.values())
        print(
            f"{word}: {len(settler.mentions)} | "
            + ", ".join(f"{step} {found[step]}" for step in STEPS if found[step])
            + " | "
            + ", ".join(f"{name} {n}" for name, n in meanings.most_common())
        )
    print("\n" + ", ".join(f"{step} {n}" for step, n in steps.items()))
    for step, (right, tried) in score.items():
        print(f"{step}: right about {right} of {tried} words that need no help ({right / tried:.1%})")


if __name__ == "__main__":
    main()
