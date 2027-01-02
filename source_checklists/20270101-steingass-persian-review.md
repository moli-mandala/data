# Steingass's Persian dictionary (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and websites. Details are in the
[package README](../data/other/forms/raw_data/steingass_persian_1892/README.md); this is the review.

| | |
|---|---|
| Source | F. Steingass, *A Comprehensive Persian-English Dictionary*, London 1892; the digital edition of the Digital South Asia Library (DSAL), 1,539 pages copied on 2027-01-01 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `steingass1892`, which older files already cite for single source words of loans |
| Installed | `data/other/forms/20270101-steingass-persian.csv` (91,844 rows) with its `.yaml`, `append_order` 220; entry texts (22,762) |
| Package | `data/other/forms/raw_data/steingass_persian_1892/` |
| Profile | `conversion/steingass-persian.txt`, new |
| Tests | `tests/test_steingass_1892.py` |

## From articles to rows

DSAL's 69,888 articles give 82,160 words, 9,143 other spellings and words of the same article and meaning, and 541
forms that an article names: 91,844 rows. Every article is in the audit with its words and its corrections. The 21,529
phrases of several words stay in the text of their article.

| rows | |
|---|---:|
| borrowed from another word of the book | 133 |
| other spellings and forms of another word | 9,432 |
| formed from one word of the book | 7,320 |
| made of two or more words of the book | 16,935 |
| without a link, marked as foreign | 30,576 |
| without a link, no origin given | 27,448 |

## Decisions to review

- **The whole dictionary is in.** It was wanted as the source of Persian and Arabic loans, and most of its words may
  never be one. A selection would have to be made again for every language, and a loan can only be given to the right
  one of several like-spelled words if all of them are there. The rows are 4% of Jambu's.
- **One language, `Pers`.** Words that the book marks as Arabic are rows of Persian too, with the tag `loan:Arabic`,
  because the book lists what Persian writers used. Arabic words that other sources bring as Arabic (`Ar`) stay there.
- **Compounds are linked by this project.** The book does not say what *pīl-pāya* 'pillar' is made of. The parts are
  looked up by rule; 11,200 compounds with a part that several words spell alike were read, and 1,095 have their parts
  by hand. About one compound in 75 may still lead to a wrong word. `Link_Source` is `claude-opus-5-6` in these 18,991
  rows, and empty in the 14,829 whose link the book makes itself.
- **"(S. *X*)" is no loan.** The book names a Sanskrit cognate with it. It stays as a remark on the origin.
- **One word or two.** An article often holds several words that are spelled alike. They are rows of their own where
  the book marks them by a remark on their origin ("(pl. of *ḥadīs̤*)"), and 84 where it gives no sign: *bāshā* is
  'being', 'pasha' and 'hawk'.
- **Corrections.** 1,887 spellings of headwords and 706 places of the text differ from DSAL's text. Each has its line in
  a table. 207 of the places are misprints of the book itself, such as "month" for "mouth"; the others are typing
  errors of DSAL. Slips of the book that hide nothing are kept.

## Languages and dialects

No new language or dialect.

## Quality

- The Persian and the roman spelling of every headword were compared with each other by program, and the 1,025,000
  words of the text with the machine-read text of four scans. Differences were read, and settled on the page images or
  by the order of the alphabet where the scans disagree.
- Four random samples of 40 articles had 1, 4, 1 and 0 material errors (`sample-review.csv` has the last one). After
  each error all words of its kind were read. Two random samples of 150 compounds had 5 and 2 with a wrong part.
- Whole classes of rows were read, because samples miss rare errors: all loans inside the dictionary, the 855 articles
  that say only "= X", compounds with short, rare or ambiguous parts, meanings by their shape, and the rarest letters.
- The importer refuses a correction whose text it does not find exactly once, a repeated key and a relation that points
  nowhere. A test finds decisions without an effect.

## Build and tests

- **Full build.** `make all` ran in a separate clone on main at 72fd4998, with and without this dictionary, and the two
  results were compared row by row. All 91,844 rows arrive with every link: 133 borrowed, 9,432 variants, 7,320 formed
  from one word and 34,430 to the parts of compounds. No older word, meaning or link is changed, added or lost, and
  `errors.txt` is empty.
- **Concepts.** An ambiguous English meaning is settled by similar words of all sources, so 15 older words get another
  concept or none. For the better: Persian *ālūdan* 'to stain' is no longer SPOT, and Hindi *śukoh* 'dignity, train' no
  longer TRAIN. For the worse: Brahui *rāstīko* 'right' is CORRECT now, and two Parji words for 'bark' are BARKING.
- **Size.** The tables grow by 3.8% in rows. The large files in Git LFS grow by 11.7 MB for each rebuild, from 331 to
  342 MB, and the largest plain table, `cldf/edges.csv`, from 77.9 to about 81 MB.
- **Tests.** `tests/test_steingass_1892.py` has 24 tests, which pass before and after a rebuild. On the trial build the
  repository's whole suite passes: 7,180 passed, 30 skipped.
- `source_meta.py` and `profile_policy.py check` report no error. The importer, run a second time, writes the same
  files; a test repeats this.

## Not done here

- **Loans in other dictionaries.** Words that Platts and others mark as Persian or Arabic get their links to these rows
  in a pull request of their own, so that the dictionary can be reviewed alone.
- The compiled tables in `cldf/` are left to the next rebuild. Of `cldf/`, only the hand-edited `sources.bib` is
  changed.
- The browser database was not refreshed (gate 13); that belongs to the rebuild too.
