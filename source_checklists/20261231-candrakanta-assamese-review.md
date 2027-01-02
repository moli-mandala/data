# *Candrakānta Abhidhāna*, the Assamese dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/candrakanta_assamese_1987/README.md); this is the review.

| | |
|---|---|
| Source | *Candrakānta Abhidhāna: A Comprehensive Dictionary of the Assamese Language*, 3rd edition, ed. Maheswar Neog and Upendranath Goswami, Guwahati 1987; the digital edition of Digital Dictionaries of South Asia (DSAL), 922 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed. DSAL's rights line is "Copyright 1962 by Assam Sahitya Sabha", and no reproduction without its permission |
| Citation key | `candrakanta1987` |
| Installed | `data/other/forms/20261231-candrakanta-assamese.csv` (36,873 rows) and `.yaml`, `append_order` 168; its etymology sidecar (240 links) and entry texts (26,625) |
| Package | `data/other/forms/raw_data/candrakanta_assamese_1987/` |
| Profile | `conversion/candrakanta.txt` |
| Tests | `tests/test_candrakanta_assamese_1987.py` |

## From articles to rows

DSAL has 26,619 entries. Seven were typed twice, two only go on with the article before them, and 49
articles stood inside another one, which leaves 26,659 articles. 34 of them name a letter of the alphabet and have
no row. The others give 26,625 rows for headwords, 7,467 for words in bold inside an article, 1,481 for other
spellings, 802 for feminine and masculine forms and 498 for other words with the same meaning. The audit has
every entry with its text, repairs, words, rows and the links considered.

| rows | |
|---|---:|
| under a CDIAL entry | 3,124 |
| borrowed from a CDIAL headword | 2,740 |
| in the sidecar: 69 words that CDIAL has under several entries, and 100 loans from a word of a modern language | 169 |
| other spellings and forms of another row | 2,805 |
| derived from another word | 7,379 |
| marked as loanwords, without a link | 5,232 |
| without a link or a loan mark | 15,424 |

## Decisions to review

- **The edition.** DSAL calls the text the second edition of 1962. Its page count and its mention of
  Bangladesh, Meghalaya and Arunachal Pradesh show that it is the third, of 1987.
- **Translations.** 6,632 meanings have no English in the book and were translated by Claude Opus 5.6. The note on
  each word says so. No speaker of Assamese has checked them.
- **CDIAL's placing comes first.** Where CDIAL prints the same Assamese word with the same meaning (2,675
  words), its entry is taken over. In 392 of these the two books explain the word so differently that the
  match was decided by hand.
- **The bracket's Sanskrit word.** 2,698 words have a bracket whose Sanskrit word is a headword of CDIAL. They
  are inherited (447) if their consonants show the changes of the spoken language, and otherwise loans (2,251).
- **Learned words adapted in speech** (*yantra* > *yatan*, *ratna* > *ratan*) are loans, although the book often
  gives them like inherited words. The signs are those of Kakati (1941). Where CDIAL lists such a word as
  inherited, CDIAL is followed.
- **Decisions by hand.** 479 words got an entry by hand, 234 were called loans, most of them from the Sanskrit
  word in the bracket, and 146 have no link although a rule found one. `editorial.csv` gives the reason for each.
- **Loans without a link.** Most are Sanskrit words that are no headwords of CDIAL, or come from Arabic,
  Persian and English. They have the tags `loanword` and `loan:<Language>`.
- **ৱ and ব.** DSAL types ব for both. 2,329 headwords and 3,548 other words were decided one by one, from the
  alphabetical order and from other Assamese texts. 21 words stay open, and their notes say so.
- **1,169 repairs** of single passages and 1,451 of English and Latin words. There are no page images, so none of
  them could be compared with the book.
- **Old Assamese.** The 1,660 words with the label পু. অ. are filed under Old Assamese (`OA`).
- **Entry texts.** Every article is there in full, because most definitions are only in Assamese. That is 9.9 MB
  of text, about 1.1 MB compressed.

## Languages and dialects

No new language and no new dialect. The book gives no places.

## Dates

The quotations name their texts in 207 ways, which come down to 93 signs in `data/texts/sigla.csv`. 60 signs name a
text. 51 of the texts are new in `data/texts/texts.csv`, 35 of them with a date from Barua (1964) or Hem Barua
(1965). One was there already, the chronicle of the kings of Darrang that Sen quotes; its date is now that of Barua
(1964), the later half of the eighteenth century. 2,196 words have at least one such quotation, 1,867 of them from a
dated text.

## Quality

- Twenty-seven random samples, 600 articles, were read against DSAL's text. They showed fifteen errors, and each
  kind of error was searched for in the whole book and corrected before the next draw. The last three samples, 60
  articles, have none. The third of them was drawn after the last change (`sample-review.csv`).
- The headwords were checked against the alphabetical order, and all words against other Assamese dictionaries and
  texts.
- The translations were compared with the Assamese twice more after they were made, which corrected 70 of them.
- The book's English was compared with its Assamese definitions by counting which words go together, and each
  English word's neighbours with the meanings of Jambu's other sources. This found about 170 places where a
  mistyped word is another English word ("trend" for "tread", "or" for "of").
- Neighbouring articles, derived words and their headwords, and headwords and their own examples were compared
  with each other. English parts of the book that reached no row were looked for, and so were words that stand
  in the text without their bold type. On pages 851 to 884, where all bold type is lost, 22 phrases and derived
  words got it back, because their meanings had gone to the headword.
- All links between words whose meanings share no word were read, and so were the Assamese words of CDIAL that no
  link reached.
- The importer refuses a repair whose text it cannot find, a key that is used twice, and a line of a table made by
  hand that has no effect.

## Build and tests

All stages of `make all` were run on main at `ccb948df` with this source. The tables were compared row by row
with those of a build of the same main without it. That second build stopped before the last slow step, so the
derivations of older words were not compared.

Main then got its rebuilt tables (pull request 75). The import was run again on them, which changed the links of
six words. A new build on main at `8731951d`, up to `align.py`, has all rows and links again.

- **Words and links.** `forms.csv` grows from 1,602,718 to 1,639,591 rows and `edges.csv` from 863,787 to
  880,117. All new rows are from this source, and no row or link of another source changes. Every link leads to
  the word and has the relation that the installed files say, and `errors.txt` is empty. Jambu goes from 3,765 to
  40,638 Assamese words, Old Assamese included.
- **Meanings.** 10,782 of the new rows are linked to a concept, and four concepts are new (GIBBON, TAPIR,
  ROCKING CHAIR, MULTITUDE). 13 words of other sources change a concept, because `concepts.py` decides by similar
  words what an ambiguous English word such as 'bark' or 'live' stands for.
- **Dates.** 2,244 of the new rows are tied to a text and 1,988 of them to a dated one; the spellings of a word share
  its texts. 58 words of Sen's Bengali dictionary get another date, that of the chronicle of the kings of Darrang.
- **Sound changes.** 3,601 of the new rows get a derivation from an older form.
- **Tests.** The whole suite passes on the tables of the full build (4,670 tests). On the committed tables of
  `ccb948df` five tests failed that failed on that main too. They pass on the tables that main has now.

## Not done here

- The compiled tables in `cldf/` are left to the next full build, as in the other pull requests that add
  a source, and so are the generated checklist, `source_checklists/manifest.json` and `cldf/references.csv`. Only
  the hand-edited `sources.bib` is changed.
- The browser database was not refreshed (gate 13).
