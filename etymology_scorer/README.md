# Which old word does a word go back to?

This program proposes an origin for a word that has none yet, and says how likely it is. It compares the word's form
and meaning with all words of Jambu whose origin is known. Claude has used it since December 2026 to find origins for
the words of new dictionaries. It reads the tables in `cldf/` and changes nothing in them.

## Set-up

    uv sync --group scorer
    uv run python large_tables.py unpack
    uv run --group scorer python -m etymology_scorer setup H Or

`setup` fetches a small language model (23 MB) that compares meanings. It reads the tables, which takes a minute or
two and 2 GB of memory. For each language named, here Hindi and Odia, it also works out what all old words would have
become by the chain of sound changes in [`sound_changes/`](../sound_changes/README.md), some four minutes each. All
this is kept in `.cache/etymology-scorer/`, which Git ignores. After a rebuild only what has changed is worked out
again. Without `setup` the other commands do the same when they need it.

## Use

    uv run --group scorer python -m etymology_scorer score words.csv answers.csv

`words.csv` has the columns `Language_ID`, `Form` and `Gloss`. `Form` is in Jambu's spelling (*kʰ*, *ŋ*, *ṛ*, *ā*,
*ã*) and `Gloss` in English. A verb is known by a gloss that begins with "to", or by the word `verb` in a column
`Tags`. If a word is in Jambu already, its `ID` keeps it from voting for itself. Other columns are left as they are.
`answers.csv` adds these:

| column | what it says |
|---|---|
| `P` | how likely the proposed origin is |
| `Etymon_ID`, `Headword`, `Meaning` | the origin: an entry of Turner's, a set of Jambu's own, or the Sanskrit, Persian … word that other languages have taken |
| `Kind`, `Sounds` | whether the word looks `inherited` or `borrowed` by its sounds, and which ones say so; `mixed` if there are signs of both, `open` if there are none |
| `Others` | the next best origins with their `P` |
| `Evidence` | the words that speak most for the proposal |
| `Open_Words` | words that look and mean the same and have no origin either |

## How it works

1. **Form.** Each word is spelled with one letter for each sound, whatever its source distinguishes (`sounds.py`), and
   its endings are taken off (`endings.py`). Known words that agree with it then, with or without the length of vowels
   and the endings, have a vote.
2. **Meaning.** A vote counts as much as the two meanings are alike for the language model (`meanings.py`). From a
   likeness of 0.9 on it counts in full, at 0.7 a sixth.
3. **Language.** Words of the same language count most, then those of neighbours.
4. **The old words** vote themselves if the word equals their headword, or the form that the chain of sound changes of
   its language gives for them (`expected.py`).
5. **P** is the share of all votes that one origin has. It falls if a word without an origin fits better than every
   word that has this one: then the two probably belong together somewhere else.

`loans.py` judges by the sounds alone whether a word is a learned loan. Inherited words have lost or changed the
single consonants between vowels, the aspirates and most groups of consonants, and words that were taken from Sanskrit
later keep them: *nagar* 'town' beside *nayar*, both from *nagará*.

## How good it is

`uv run --group scorer python -m etymology_scorer accuracy` hides words whose origin is known and scores them again.
It takes three minutes, and the first time half an hour more for the expected forms of its eight languages. These are
its results on a trial build of the tables of 2 January 2027, 250 words of each kind for each language.

Some of the words have an origin in Jambu:

- *known from a book*: a word that Turner lists. His own words of that language with the same origin have no vote, but
  those of other dictionaries of the language do. That is the usual case for a new dictionary.
- *new to the language*: the same word, but no word of its language that has the same origin has a vote. Only other
  languages and the old words speak for it.
- *learned word*: taken from a Sanskrit word that Turner lacks, and scored as new to its language.

| a word with an origin | words | right entry first | right entry listed |
| --- | --- | --- | --- |
| known from a book | 2,000 | 90% | 93% |
| new to the language | 2,000 | 71% | 80% |
| learned word | 1,500 | 68% | 78% |

So much of what gets a certain `P` is right:

| P | known from a book: words | right | new to the language: words | right | learned word: words | right |
| --- | --- | --- | --- | --- | --- | --- |
| 0.90 and more | 1,218 | 99% | 731 | 97% | 565 | 95% |
| 0.75 to 0.90 | 285 | 98% | 283 | 97% | 187 | 85% |
| 0.50 to 0.75 | 213 | 91% | 270 | 83% | 267 | 71% |
| 0.25 to 0.50 | 92 | 64% | 189 | 58% | 128 | 62% |
| below 0.25 | 192 | 31% | 527 | 19% | 353 | 18% |

Other words have none, so that every answer is wrong. For *entry taken away*, Turner's entry and the ten on each side
of it may not be named, as if he lacked the word. For *loan from elsewhere*, a Persian, Arabic, English, Portuguese or
Turkish word is scored as if only Turner's entries were known.

| a word without one | words | wrong answer with P from 0.9 | wrong answer with P from 0.75 | wrong answer with P from 0.5 |
| --- | --- | --- | --- | --- |
| entry taken away | 2,000 | 2% | 6% | 10% |
| loan from elsewhere | 715 | 1% | 3% | 4% |

The languages differ with the number of their dictionaries. Gujarati has only Turner's words, and for Punjabi and
Gujarati no learned words are linked yet:

| right entry first | H | P | N | B | Or | A | G | M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| known from a book | 97% | 94% | 95% | 88% | 94% | 85% | 72% | 91% |
| new to the language | 82% | 73% | 62% | 83% | 72% | 60% | 72% | 64% |
| learned word | 57% | – | 82% | 66% | 75% | 54% | – | 76% |

An answer counts as right if it is an entry formed from the right one, too, or another entry where Turner lists the
same word. Many links of other dictionaries are Claude's own work, some of it with this program. Without them the
results hardly change for the words of Turner's: in a smaller sample 93% instead of 95% were right for *known from a
book*, and 69% instead of 70% for *new to the language*.

`loans.py` decides about half of the words. This is how often it agrees with what three dictionaries print themselves:

| loan or inherited | words | decided | as the dictionary says |
| --- | --- | --- | --- |
| turner1931 | 6,227 | 2,994 | 95% |
| sen1971bengali | 4,749 | 2,600 | 90% |
| molesworth1857 | 9,069 | 4,896 | 96% |

## What it does not do

- It knows only what the last build of the tables knows. Words that a source has gained since then do not vote.
- `P` holds for words whose origin Jambu has. If it lacks the origin, the best wrong answer can still look good.
- Homonyms with a similar meaning, and the numbered parts of one entry of Turner's, are easily mixed up.
- It does not see that a word is a compound, or formed from another word of its own language. It proposes the origin
  of the whole as if it were inherited unchanged.
- For a learned Sanskrit word it often names the base, *vivēka* for *vivekī* rather than *vivēkin*.
- A proposal is no decision. Claude has accepted those with `P` from 0.75 on, read those from 0.3 to 0.75 one by one,
  and left the rest open. Accepted links go into the sidecars in `data/other/forms/etymologies/`, as `AGENTS.md` says.
