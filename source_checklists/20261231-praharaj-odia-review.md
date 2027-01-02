# Praharaj's Odia dictionary (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/praharaj_odia_1931/README.md); this is the review.

| | |
|---|---|
| Source | Gopal Chandra Praharaj, *Purnnachandra Ordia Bhashakosha*, seven volumes, Cuttack 1931–1940; the digital edition of the Digital South Asia Library (DSAL), 9,272 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `praharaj1931` |
| Installed | `data/other/forms/20261231-praharaj-odia.csv` (164,393 rows) and `.yaml`, `append_order` 173; its etymology sidecar (2,169 links) |
| Package | `data/other/forms/raw_data/praharaj_odia_1931/` |
| Profile | `conversion/cdial.txt`, as for CDIAL's own Odia words |
| Tests | `tests/test_praharaj_odia_1931.py` |

## From entries to rows

The 148,261 entries hold 155,389 words, because one entry can hold several. Each of them has a row, and so has each of the
9,004 further spellings and forms that an entry lists. The audit has every entry with its words, its rows and its repairs.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 5,901 |
| borrowed from a CDIAL headword | 7,622 |
| borrowed from another word inside a CDIAL entry (sidecar) | 2,169 |
| other spellings and forms of another row | 32,149 |
| derived from another word of the book | 1,017 |
| marked as loanwords, without a link | 63,130 |
| without a link or a loan mark | 52,405 |

## Decisions to review

- **Turner's placing decides.** His Odia words largely come from this book. Where CDIAL has the same word with the same
  meaning (3,511 rows), his entry and his "→" for loans stand.
- **Praharaj's source words are often guesses.** He names one for native words too, and not in Turner's spelling. 11,398
  rows are linked because the word that he names is a headword of CDIAL's, or a word inside an entry, and sound and meaning
  fit. 424 fit another entry clearly better, and 1,376 were decided by reading. These 1,800 name Claude Opus 5.6 as their
  source (`Link_Source`, or `Source` in the sidecar). A source word that Turner lacks or that does not fit only stands in
  `Etymology`.
- **Loan or inherited.** What the book marks as Sanskrit is borrowed from the Sanskrit word itself, but for 77 words that
  Turner lists as inherited in the same form. In the other words the sounds decide. Rustic words are mostly mispronounced
  Sanskrit and count as borrowed unless their sounds say otherwise.
- **Namesakes.** Turner often lists only one of two Sanskrit words that are spelled alike (*aguru* 'aloe wood', not *aguru*
  'not heavy'). 890 loans whose meaning is far from his were read, and every loan whose source word has a double was compared
  with the double. 98 led to the wrong one.
- **Two rows for the same word.** CDIAL's own Odia rows stay, so a word can stand twice under its entry, once from each
  book. Other sources do the same.
- **DSAL's entries are not the printed articles.** It repeats an article for each spelling that the book prints in
  brackets, 12,290 times. Such a row is a variant of the first spelling (10,898 rows), or another word with the same
  meaning, and then `Notes` has "= …" (1,783).
- **"See X"** makes a word a variant of X only if it is another spelling or form of it. Otherwise it takes the meaning of X.
  About 3,000 of 29,000 references lead to a spelling that several words share; the sense number, the word class, the mark
  and the source word choose between them.
- **Meanings** are the book's own English, without numbers, references and the names of sources. 599 words that it defines
  in Odia only have a translation, and `Notes` says so. Where the book only calls a word a form of another one ("the
  causative form of *Dābibā*"), the remark stands in `Notes` and the meaning is made from that word: 'to cause to press
  down'. 357 rows have no meaning, nearly all because they only refer to a word that has no entry.
- **Repairs** stand in tables with the reason for each: 2,989 headwords, 1,354 pronunciations, 2,244 places in the English,
  and 5,693 misspelled, divided or glued English words wherever they occur. They rest on the scans, on the romanised headword
  and on Sanskrit dictionaries. A misprint of the book itself is corrected only where the alphabetical order, the romanisation
  or the source word shows it.
- **Left out** are the synonyms in Bengali, Hindi and other languages, which are no Odia words, the definitions in Odia and
  the quotations. `citations.csv.gz` has the 176 works that 14,212 words are quoted from.

## Languages and dialects

No new language. 133 words that the book gives to Bhatri stand under that language, and 109 that it gives to Laria under
Chhattisgarhi. 33 dialects are new in `cldf/dialects.csv`, with coordinates from GeoNames. *Garhjat*, the former hill
states, has no point.

## Quality

- Five random rounds, 101 entries together, were compared with the page images. Two entries had an error that matters, and
  each was repaired together with all others of its kind. The last round has none (`sample-review.csv`).
- Of 70 links drawn at random none was wrong.
- The Odia and the roman headword were compared by program in every entry. The 15,293 that disagree were settled one by one or
  by rules that were read through.
- The whole English text was compared with the machine text of the scans. Words that no other dictionary of Jambu has, words
  divided at a line end and words that differ from a commoner one by a letter were read.
- Whole classes of rows were read: meanings made only of a remark, of function words or of one or two letters, references that
  several words could answer, words that share an entry, loans far from Turner's meaning, and source words with a part that no
  Sanskrit dictionary has.
- The importer refuses a table row whose entry or text it does not find.

## Build and tests

All stages of `make all` were run on main at `48197683` with and without this source, and the tables compared row by row.
Those without it are, byte for byte, the tables that main has since #113 (`b72122b4`).

- **Words and links.** `forms.csv` grows from 1,940,276 to 2,104,669 rows and `edges.csv` from 1,116,447 to 1,165,305.
  All 164,393 new words and 48,858 new links are this source's; no word, link or address of another source changes.
  Every link arrives with the relation it should have: 32,149 variants, 9,791 borrowed, 5,901 inherited and 1,017
  derived. Odia grows from 7,653 to 171,804 words.
- **Meanings.** 51,016 of the new words are linked to a concept, and ten concepts are new. `concepts.py` judges an ambiguous
  gloss by similar words of all sources, and so 102 words of other sources change. Most changes are for the better or
  make no difference: Juang *acha-kuri* 'well, lit. having done well' loses the concept WELL (of water), and 'a young, small
  fish' gets YOUNG. Some are for the worse: the Middle Persian verbs for 'to let pass, lead' go to the metal.
- **Sound changes.** 8,811 derivations are new. Those of 29 older Odia words come out differently, 13 of them closer to the
  word and 9 farther from it, because `derive.py` tells verbs from nouns by the meanings of all words of the language under
  an entry.
- **Dates.** 15,234 words get a date from the works that quote them or the word that they are a spelling of.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **A second run** of the importer on the new tables gives the same files.
- **Sizes.** `forms.csv` grows from 371 to 410 MB and `form-identities.csv` from 388 to 426 MB, both in Git LFS.
  `form-id-aliases.csv` does not grow.
- **Site.** The builder of the site's database (jambu at `5e02ca8`) takes all the words, in four minutes. Packed, it comes to
  167 MB (154 without this source), of which a visit reads 0.18 MB at the start, and the finished site grows from 898 to
  932 MB. In a local copy the page of the source, the Odia page and the pages of single words show what the tables have.

The whole test suite passes on these tables: 5,760 tests, 97 of them this source's. 30 are skipped that need a book or a
setting that the repository does not have.

`make check-sources` passes, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The live site's database was not refreshed (gate 13); that belongs to the rebuild too.
- 52,122 rows have a stated origin and no link: words from Persian, Arabic and English, Sanskrit words that CDIAL does not
  have as headwords, compounds, and native words whose named source word does not fit. `origins.csv.gz` has them for later
  work.
