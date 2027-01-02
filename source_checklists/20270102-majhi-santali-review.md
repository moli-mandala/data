# Lasa Majhi's Santali–Odia dictionary (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and for scanned books, and the one for links that a
source does not give itself. Details are in the [package README](../data/other/forms/raw_data/majhi_santali_2018/README.md); this is
the review.

| | |
|---|---|
| Source | Lasa Majhi, *Santali Odia Abhidhan*, edited by Chaitanya Prasad Majhi, 1995; second edition, Special Development Council, Mayurbhanj, and Planning and Convergence Department, Government of Odisha, Bhubaneswar, November 2018; the scan at archive.org, `in.gov.tribals.74230`, downloaded on 2026-12-31 |
| Permission | CC BY 4.0, as [Global Voices reported](https://globalvoices.org/2019/10/19/the-indian-state-of-odisha-publishes-online-dictionaries-in-21-indigenous-languages/) on 2019-10-19 for the state's dictionaries in 21 languages. The page at archive.org names no licence |
| Citation key | `majhi2018santali` |
| Installed | `data/other/forms/20270102-majhi-santali.csv` (19,245 rows) and `.yaml`, `append_order` 231; its etymology sidecar (7,488 links); `data/other/params/20270102-majhi-santali-loan-donors.csv` (114 English words that some of them lead to); 542 links in the sidecar of Campbell's dictionary, `20261231-campbell-santali.csv` |
| Package | `data/other/forms/raw_data/majhi_santali_2018/` |
| Profile | `conversion/majhi-santali.txt`, new |
| Tests | `tests/test_lasa_abhidhan_1995.py`, with additions to `tests/test_sound_profiles.py`, `tests/test_cldf.py` and `tests/test_munda_batch_2026.py` |

## From entries to rows

The dictionary pages hold 18,391 entries on 417 pages. 18,376 give at least one row and 15 repeat another entry, which cites both
pages. This makes 19,245 rows: 18,409 words and 836 further spellings, which hang on their word. Page 307 is not in the scan, so the
words between *māṇḍiāw* and *māsul* are missing. The 1,313 sentences and phrases under the entries are kept in `examples.csv` and
give no rows.

| | words |
|---|---:|
| inherited, a Munda set | 1,146 |
| borrowed, an entry of Turner (CDIAL) | 4,226 |
| borrowed, one of Jambu's own cognate sets | 57 |
| borrowed, a source word that Turner lacks | 2,059 |
| **with an origin** | **7,488** |
| of these uncertain | 125 |
| without an origin | 10,921 |

## Decisions to review

- **The form is the Odia spelling**, letter by letter, and the sound profile gives it Jambu's letters. What the book's own signs
  stand for is not explained in this printing. It was settled by comparing 3,588 headwords with Campbell's dictionary of 1899; the
  package README has the counts for every letter.
- **Sounds that the spelling leaves open stay open.** A plain ଦ୍ ଜ୍ ବ୍ at the end of a word is often a checked consonant in
  Campbell, and ଡ inside a word often his *ṛ*. The rows keep the printed letter.
- **ଳ has two values.** It is *ṛ* in Santali words and *ḷ* in 212 entries, which are loans. The column `lateral` of `entries.csv`
  says which.
- **Misprints.** 69 headwords are corrected, and the remark of each gives the printed letters. Other spellings that look wrong stay,
  with a remark.
- **The English meanings are Jambu's.** The book explains the words in Odia only. That explanation is in the note of each row. 33
  words have a doubtful meaning and the tag `uncertain`.
- **Links are Jambu's own**, except those of the words that the book itself marks as English. 125 are uncertain (`Status`), each
  with the reason in its note. The name of the version of Claude that made them stands in `Source`.
- **Loans lead to the word that was borrowed in the end**, mostly Turner's entry, as in the other Munda sources. Which neighbour
  passed a word on is mostly open.
- **Words of Campbell's dictionary (1899) took an origin over**: 542 that had none. 1,120 of his open words were compared with this
  book, each link was read twice, and the second reading dropped three that belong to another sense of the word and led five to a
  better source word. 18 of these links are uncertain, each with the reason. `campbell-words.csv` has the pairs.
- **Left without a link** are compounds and phrases whose parts are plain, interjections, calls, sound words, and words that may as
  well be native.

## Languages and dialects

No new language or dialect. The introduction calls the compiler a speaker of Santali but does not say where he lived, and he also
took words from other dictionaries. So the rows have no dialect.

## Quality

- The pages were read from their images. Two copies of a reading program, each trained on one half of the pages, then read the other
  half, and every difference was settled on the page. That corrected some 650 headwords and 610 Odia words; a second round found 23
  more headwords.
- Some 14,000 proposals of an origin were read one by one. The links were then compared with each other and with those of the other
  sources (list in the package README). Two random samples of 25 links each showed no wrong one. After that, the 934 links whose
  meaning shares no word with the older word were read once more: five led to a wrong word and are corrected, and three are marked
  as uncertain now. That reading had passed words whose meaning only later sources had brought under an entry of Turner's, such as
  *tār* 'wire' under 'ford'. So the 779 links to Turner whose meaning no form in his own entry has were read again, and 20 links
  that Bodding's remarks in volume 5 of his *Santal Dictionary* (R to Y) speak against were looked up: 14 links lead to a better
  word now, one is out, and four more are uncertain. Last, 211 links that a neighbouring entry of Turner's fits as well were read:
  18 lead to the neighbour now.
- A seeded sample of 20 rows was compared with the page images (`sample-review.csv`): 0 of 20 rows with a material error.

**Errors that may be left.** In some 200 entries the print leaves a letter open, mostly ଡ or ଡ଼ and a faint halant. Of the words
without a link, perhaps one in twenty has a source that was not found.

## Build and tests

A complete trial build (`make all`, 2 January 2027) of main at `4e5890cb` with this source ended without an error and with an empty
`errors.txt`. Row by row against a build of the same state without it:

- `forms.csv` grew from 2,570,994 to 2,590,353 rows: the 19,245 words of this book and the 114 records of English words. No older
  row is gone, and none changed its form, its meaning or its origin.
- `edges.csv` grew by 8,272 rows: the 7,436 links that the sidecar had then and the 836 further spellings. None was removed.
- 37 older words stand under another concept than before, because the meanings of this book are counted too: 21 for the better (13
  words for 'light'), three alike, and 13 for the worse (eight words for 'fat', three Nepali words for 'dull', two for 'court').
- The concept of each meaning of this book was read. 73 meanings that led to a wrong one were worded anew.

In eleven of the twelve parts of the test suite on those tables 7,501 tests passed, 27 were skipped and three failed, none of them
because of this source: `test_git_has_the_pieces_and_ignores_the_tables` fails on every trial build whose tables are not committed,
`test_compiled_burushaski_cdial_claims_are_comparisons_not_borrowings` was mended by #157, and `test_compiled_words` of Biddulph's
vocabularies fails because of the newer rules for Nuristani words (#168 changes that test).

A second complete build, of main at `45f238bd` (with #143 and #157), this source and the origins of Campbell's words, ended in the
same way. Its tables have 2,594,525 words and 1,771,498 links. All 19,245 words, the 7,479 origins that they had then and the 836
further spellings arrived, and so did the origins of Campbell's words. 40 origins of this book and six of Campbell's words were
corrected after it, one was taken out and ten were added; all older words to which they lead now stand in its tables.

On those tables the twelfth part of the test suite passed (418 tests, 3 skipped), and so did the 356 tests of the files that the
changes after the first build touch: those of this source, of the other Munda sources, of Jambu's own cognate sets, of loans,
concepts and sound profiles.

## Not done here

- The compiled tables in `cldf/` are left to the next full build, and so are the generated checklist,
  `source_checklists/manifest.json` and `cldf/references.csv`. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed (gate 13).
