# Raverty's Pashto dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/raverty_pashto_1867/README.md); this is the review.

| | |
|---|---|
| Source | Henry George Raverty, *A Dictionary of the Puk'hto, Pus'hto, or Language of the Afghans*, second edition, London 1867; the digital edition of the Digital South Asia Library (DSAL), 1,166 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `raverty1867` |
| Installed | `data/other/forms/20261231-raverty-pashto.csv` (15,325 rows) and `.yaml`, `append_order` 167; its etymology sidecar (360 links) and entry texts (2,526) |
| Package | `data/other/forms/raw_data/raverty_pashto_1867/` |
| Profile | `conversion/raverty-pashto.txt`, new |
| Tests | `tests/test_raverty_pashto_1867.py` |

## From paragraphs to rows

10,653 printed paragraphs give 10,584 rows for headwords, 2,866 for words derived from them, 1,159 for
other spellings and dialect forms, 361 for irregular forms and 355 for other words that an entry names.
Three paragraphs go on from the one before, and 66 are not about a word. The audit has every paragraph
with its repairs, its rows, the 19,940 regular plurals, feminines and verb forms that need no row, and the
little text that is not used.

| rows | |
|---|---:|
| inherited, under a Proto-Iranian root | 290 |
| borrowed, linked to an Indo-Aryan headword | 52 |
| other spellings and forms of another row | 1,794 |
| derived from another word of the dictionary | 3,561 |
| marked as loanwords, without a link | 4,035 |
| without a link or a loan mark | 5,593 |

## Decisions to review

- **Links are Jambu's.** Raverty names foreign words but no roots. A word stands under a Proto-Iranian root
  if Cheung quotes the same Pashto word with the same meaning there (305 links), and it is borrowed from a
  CDIAL headword if Turner's entry names the Pashto word as a loan (39) or if Raverty names the Sanskrit
  word (16). `links.csv` has the words of the book for each one. 18 words have a second, rival link.
- **Turner against Raverty.** 29 of the loans that Turner names have no mark in Raverty. They are tagged
  `loanword loan:Indo-Aryan`.
- **HI is no loan mark.** Raverty puts it before words "found in Urdu as well as in Pushto, and probably
  taken from the latter". 77 rows say so in `Etymology`. They have a loan tag only if another remark
  gives one (four rows).
- **S is his "Sanskrit".** Many of the 352 words are Hindi or Panjabi; the tag keeps his label.
- **Remarks on one meaning.** A remark that belongs to one of several meanings, or that only compares, is
  in `Etymology` and gives no loan tag.
- **Variants.** 75 headwords that the book calls a corruption or contraction of another one are variants of
  it, and so are by-forms of the other gender with the same meaning.
- **Derived headwords.** For 378 verbs, participles, abstract nouns and diminutives with an article of
  their own, the word that they are made from was chosen by hand.
- **Repairs.** 591 places of DSAL's text were corrected: 477 on the page image, 72 from the rest of the
  entry, and 42 slips of the book that keep a program from reading the entry. Other misprints are kept.
- **DSAL's better text.** At 15 places DSAL's text differs from both scans at archive.org and is the better
  one, so it was apparently typed from a corrected impression. It is kept there.

## Languages and dialects

No new language. Two dialects are new in `cldf/dialects.csv`, after Raverty's labels: `raverty-western`
(502 rows) and `raverty-eastern` (442). Their points on the map, Kandahar and Peshawar, are approximate.
His nine declensions are nine new tags, `Pashto-noun-class-1` to `-9`; the app needs them in
`src/lib/tags.ts` too.

## Quality

- Three random samples of the finished rows, 60, 40 and 40, were compared with the page images. None has a
  material error. The third was drawn after the last change of the data (`sample-review.csv`).
- 62 random paragraphs were compared with everything made of them, and no word was missing.
- The spelling of all 20,627 displayed Pashto words was compared with their romanisation by program, and
  the 25,800 labels of gender, declension, word class and dialect with the machine-read text of two scans.
  Doubtful places were read on the page image.
- All 1,806 remarks on origin were read, and so were whole classes of rows: irregular forms, synonyms,
  homographs, words without a meaning and paragraphs with unused text.
- The importer refuses a repair whose text it does not find as often as expected, a decision without an
  effect, a repeated key and a relation that points nowhere.

## Build and tests

A full build (every stage of `make all`, with the real files of Git LFS) ends without an error. Its
tables were compared row by row with those of a build of main at `d59b549a`:

- **Words and links.** `forms.csv` grows from 1,219,234 to 1,234,559 rows and `edges.csv` from 543,577
  to 549,294. All of the new rows are from this source, and no row or link of another source changes.
  Pashto grows from 4,152 to 19,477 rows. All 360 links of the sidecar arrive, and so do all variants and
  derived words. Every old address still leads to the same word.
- **Meanings.** 8,391 of the new rows are linked to a concept; nine concepts are new. No word of another
  source gains or loses a link.
- **Sound changes and alignments** stay as they are; Jambu computes none for Iranian words.
- **A second run** of the importer on the new tables gives the same files.
- **In the app.** Its database was built from these tables, and entries, the page of the language and that
  of the source were looked at in a local copy.

The whole suite on these tables has 4,015 tests. 175 fail or stop with an error, and exactly the same 175
do so on the tables of main. The 72 tests of this source pass. On the committed tables, as in the automatic
check of a pull request, the same 187 tests fail as on main at `3957aeba`, and two of the 72 are skipped
until the tables contain the source.

`make check-sources` passes, and `profile_policy.py check` reports the 34 violations that main has.

## Not done here

- The compiled tables in `cldf/` are left to the next release build. Only the hand-edited `dialects.csv`
  and `sources.bib` are changed.
- The browser database was not refreshed (gate 13); that belongs to the release build too.
