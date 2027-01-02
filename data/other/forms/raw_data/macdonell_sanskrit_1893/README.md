# Macdonell, *A Sanskrit-English Dictionary* (1893)

Arthur Anthony Macdonell, *A Sanskrit-English Dictionary, Being a Practical Handbook with Transliteration, Accentuation, and
Etymological Analysis Throughout* (London: Longmans, Green, and Co., 1893; xii + 384 pp.). Citation key `macdonell1893`.

## Source and scope

- **Text:** the digital edition of the Cologne Digital Sanskrit Dictionaries, version 2020,
  <https://www.sanskrit-lexicon.uni-koeln.de/scans/MDScan/2020/web/index.php>. Copyright © 2014 The Sanskrit Library and
  Thomas Malten, licence [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The archive `mdtxt.zip`
  (SHA-256 `b4d827ec761dcbe229a75ee85f8882dc22b0965c3e3bafe8d99ec8a7ec152ccb`) is not redistributed. Without it (`--zip` or
  `$MACDONELL_ZIP`) the importer stops and says so.
- **Second text:** Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/macdonell/>, typed independently from the photographic reprint of 1929. It is used
  with permission via the SARVA project, to check the first and to fill its gaps.
- **Included:** the whole dictionary, pp. 1–384, with the addenda and corrigenda.
- **Excluded:** the preface and the list of abbreviations (pp. v–xii). They were read for the signs, labels and punctuation.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: writes everything below that is not made by hand |
| `source.py` | reads Cologne's articles and repairs them |
| `words.py`, `spelling.py` | cut an article into words; the two spellings, Nāgarī and transliteration |
| `verbs.py`, `verbal.py`, `prefix.py`, `forms.py` | cut the article of a verb into its combinations, causatives and participles, write out their forms and fill in their meanings |
| `meaning.py`, `gloss.py` | grammar, references, derivation and meaning of a word |
| `lexicon.py` | the list of all words, each participle once |
| `remarks.py` | what the book says of a word besides its meaning |
| `rows.py`, `links.py`, `idioms.py` | the rows, their links, and the examples of use |
| `corrections.csv` | 6,193 repairs of Cologne's text (`Find` → `Replace`, with the reason) |
| `additions.csv` | 25 articles that Cologne lacks, from DSAL's text or the book's own addenda |
| `joins.csv` | 2,357 places where a part is joined to another member than the punctuation says (`mw`: the word is in Monier-Williams's dictionary; `read`: decided by reading; `article`: the word has an article of its own) |
| `meanings.csv`, `gaps.csv` | by hand: 746 meanings that the rules get wrong (`-`: no word, `∅`: no meaning, `=X`: the meaning of X), and 511 smaller repairs |
| `forms.csv`, `returns.csv`, `remarks.csv`, `idioms.csv` | by hand: 102 forms of verbs, 96 idioms after which the headword goes on, 240 remarks and 32 idioms in better wording |
| `links.csv`, `roots.csv` | the origin of 58,711 words, and of 181 roots that only Turner's list of roots has |
| `citations.csv` | the words for which the book names a Vedic text |
| `audit.jsonl.gz` | every article: its rows, the words that have none and why, and the idioms that were not taken |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample and the verdicts on it, counts and checksums |

## Articles → audit → rows

Cologne's text has 20,749 articles. Five stand there twice, 16 are instructions of the addenda ("read …", "add …"), which
`corrections.csv` carries out, and one (3235) is struck out by the addenda. 25 are added. That makes 20,752.

| | rows |
|---|---:|
| words that the book prints in thick type, headwords and everything after them | 53,349 |
| verbs: 992 roots with their combinations, causatives, participles and so on | 7,475 |
| | **60,824** |

A participle that has an article of its own and also stands in the article of its verb is one row. No row have 583 forms
without a meaning in the book, 93 inflected forms that only name their verb (*ábhār*, *varāte*), 49 words that are given in
another place or are two words, and five roots without a meaning. 105 articles have no row of their own for these reasons, or
because their word is another article's.

## Modelling

- **`Entry_Key`** is `macdonell:<word without accents>-<n>`, with `n` counting the words of that spelling in the order of the
  book. It is always there, also if the word has no homonym: `macdonell:aṃśa-1`. `Source` gives the page and the headword of the
  article, `macdonell1893[p. 1, s.v. aṃśa]`.
- **`Form`** is the transliteration of the book with its accents and without its hyphens. Only what is no word by itself keeps
  one (*a-*, *dus-*, *-añc*). Where the book leaves open whether a vowel is long (ā̆), the row has the long one and a note.
- **Verbs** are rows of the root, as in the book (*kṣip*). A root with preverbs is joined as the book would print it
  (*ud* + *hṛ* = *uddhṛ*), and so are its causatives (*utkṣepaya*) and participles. Verbs of an adverb that the book prints as two
  words are treated like *puras-kṛ*: *tiraskṛ*, *tirodhā*, *tirobhū*, *purodhā*, *dhikkṛ*. Present stems, and the participles
  that have no meaning of their own, stand in `Notes`. A second form that the book gives beside the first (*rajaya, rañjaya*;
  *grasitá, grasta*) is a row of its own with the same meaning, a `Variant_Of_Key` and the remark "another form of …"; such
  rows are counted after all other words of their spelling, so that they move no key.
- **Parts of a word in an article** follow the rules of the preface (p. viii): a colon adds the part to the word before it, a
  semicolon puts it in place of the last member of the headword, a comma does what the sign before it did, and letters without a
  hyphen replace as many at the end.
- **`Gloss`**: numbered only where the book separates homonymous uses by word class. "id.", "=", "N." and dashes are filled in,
  abbreviations and titles of texts written out. Labels that stand side by side share one bracket: "(feminine plural)". The case
  that a word governs is given in the book by its letters, "grieve, in, for (lc.)"; the preposition stands in a bracket then,
  "to grieve (in, for)", and where a case stood between two prepositions, "…" keeps its place: "to turn from … to". Pronoun forms
  have their English equivalent. Where the book names a second gender form in the middle of an article, both forms have the meaning
  (*oṣadhi*, *oṣadhī*). 491 rows have no gloss: abstract nouns in *-tā* and *-tva* for which the book gives only the word class,
  feminines, and 96 roots that it explains only in their combinations.
- **`Native`** is the Nāgarī that the book prints beside 20,789 words.
- **`Etymology`** is the book's own division of the word and what it says of the origin: `vaiśad-ya [viśada]`.
- **`Notes`** hold what the book says of a form besides its meaning: present stems, other spellings and accents ("often spelt
  śyāla"), the case and number of an inflected form, "weak base of …".
- **`Tags`**: word class and gender, the form of a verb, and the signs for where a word occurs: V. (`Vedic`), RV., AV., VS., TS.,
  ŚB., S. (`Early-Vedic`), E. (`Epic`), C. (`Classical`), P. (`Medieval`), and an asterisk (`lex`: known only from native grammarians and
  lexicographers).
- **Dates.** `citations.csv` has the 1,352 words for which the book names one of five Vedic texts. `data/texts/sigla.csv` leads to
  the texts and their dates.

## Links

The book does not name cognates, so the origins were worked out. `links.csv` says for each who stands behind it, and the column
`Link_Source` carries that into the tables.

| `Link_Source` | | words |
|---|---|---:|
| `macdonell1893` | the book says it itself: a derivation in brackets, "abstract noun of", a participle or causative under its root, a feminine or a word in *-tā*, *-tva* printed behind its base | 11,182 |
| `macdonell1893;claude-opus-5-6` | the book divides the word, and Claude found which of its words the parts are | 30,187 |
| `monier-williams1899;claude-opus-5-6` | the root or the members are those that Monier-Williams's dictionary names (Cologne's digital text) | 8,044 |
| `CDIAL[number];claude-opus-5-6` | the word is the one that Turner has under this number, as a headword or inside the entry | 8,384 |
| `dbia[…]`, `dedr[…]` and others `;claude-opus-5-6` | the word is a source word that another work has given Jambu and Turner lacks | 30 |
| `claude-opus-5-6` | from the words alone | 884 |

- **Same word as Turner's** (`Parameter_ID`): 8,416 words. Spelling and meaning were compared, with Monier-Williams's homonyms as a
  bridge where the two books word a meaning differently. Turner lists verbs by their present tense, so a root was found
  through its present stems. All pairs whose meanings share no English word were read, 1,765 of them twice; some 200 were different words.
- **Roots** that Turner only names as roots (√): 181, in the etymology sidecar, because his roots have no number that could be written
  into the forms file.
- **Formed words** (`Derivation_Parent_Keys`): 26,716 from one word, 22,988 compounds of two or more. Where several words of the
  book are spelt alike, the meaning decided. Words whose meaning shares no word with that of their parts were read.
- **Other spellings** of a word (`Variant_Of_Key`), second forms of verbs and participles, feminines in *-ī* and weak bases: 591.
- **No link:** 1,932 words that Turner lacks and the book does not divide, or whose parts are no words of the book.

## Repairs of Cologne's text

The two typings were compared word by word, first the letters, then accents, hyphens and punctuation. Where they differ the book
was not at hand; the alphabetical order, the Nāgarī, the meaning and Monier-Williams decided which one is right.

- 5,222 repairs follow DSAL's text: 2,454 of letters, words and some passages that Cologne skips or repeats, 2,768 of accents, hyphens,
  commas and other signs.
- 535 typing slips were found otherwise: by the rarest letters, by English words that occur in no other dictionary, by comparing the
  Nāgarī of the headwords with their transliteration, and by testing whether the compounds of an article stand in alphabetical order.
- Some 90 concern names. The book tells *ś, ṇ, ṭ, ḍ, j, c* from *s, n, t, d, g, k* by italics alone, and where both typings lost them
  (*Asoka*, *Parganya*) no comparison of the two shows it. Comparing every name in the explanations with the book's own headwords did.
- 199 repairs only make the text readable for the importer, such as a missing full stop after an abbreviation.
- 28 carry out the addenda, and 20 mend slips of the book itself. Others were left and are linked as they are meant: *dhāráya* 'cause
  to run' (for *dhāváya*), *svarasaṃsvāravat* (for *-saṃskāra-*), *adharmaṇa* and *adharmika* 'debtor' (for *adhama-*),
  *pampāpārāvāra* 'ocean of milk'.

## How the rows were checked

Random samples of 60 rows (three), each repaired and clean in the end, passed over faults that the following lists still showed, so the
lists are named here for the next dictionary of this kind. Each one was made for all rows and read, and the faults became tests:

- the parts of every compound in the order of the alphabet (17 wrongly joined words), and the members of one or two letters;
- words of the meanings that no other dictionary in Jambu uses, and remarks sorted by their first word;
- rows without a meaning, and meanings that are only a remark ("often spelt …", "= …");
- brackets, labels and short forms counted per article;
- the first words of all infinitives ("to it is said"), and senses of verbs without "to";
- rare pairs of small words, and senses that begin or end with one ("to turn from to", "regarding"), which showed some 45 verbs
  in which a case had been cut out without a trace;
- how each of some 500 dashes, the book's sign for a repeated word, had been filled in ("having place or scope" for "having no place or
  scope");
- rare sequences of punctuation.

## Transcription

`conversion/macdonell-sanskrit.txt` writes the words as Turner's are written in Jambu. Every form tokenizes without `�`.

| Macdonell | Jambu |
|---|---|
| e, o | ē, ō |
| kh, gh, ch … | kʰ, gʰ, cʰ … |
| ṛ, ṝ, ḷ | r̩, r̩̄, l̩ |
| ṅ | ŋ |
| ṃ, m̐ | ṁ |
| ḥ | ḣ |
| á, à | the Vedic accents, kept |

The book's own *c*, *ch*, *ś*, *ṣ* and *ṛ* are Cologne's spelling; the print has italic letters for some of them.

## Seeded audit

`sample.csv` (seed `macdonell-sanskrit-2027-01-02, third sample`): 20 headwords, 20 words from inside an article and 20 verbs, read field
by field against both texts, with the verdicts in `sample-review.csv`.

## Limits

- The printed page was not compared. DSAL's text was typed from the same plates by other people, so an error that both texts
  share is unlikely, but not excluded.
- The tables made by hand and the links are the work of Claude (Opus 5.6), and no person has checked them. In the last random sample of 130
  links one was wrong and two doubtful.
- 1,447 idioms and examples are not taken, because they cannot be understood without the article around them. The audit lists them.
- A compound that the book prints as a word may have been formed in the language of a commentary. The links say from which words it is
  made, not when.

## Commands

```bash
uv run python data/other/forms/raw_data/macdonell_sanskrit_1893/import_source.py --zip mdtxt.zip            # dry run
uv run python data/other/forms/raw_data/macdonell_sanskrit_1893/import_source.py --zip mdtxt.zip --install
uv run python -m pytest -q tests/test_macdonell_1893.py
```

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and release will bring up to date.
