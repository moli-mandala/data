# Thalho's dictionary of Lari, 2019 (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed. This is the fourth batch of sources for the comparison with
Kholosi; the last one is in `20270101-sindhi-dialect-books.md`.

## Source

| Source | Key | Stem | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Thalho 2019, *Lāṛī Lafẓan jī Motyan Mālhā* (A Necklace of Pearls: Words of Lari), pp. 25–144 | `thalho2019` | `20270101-thalho-lari` | `thalho_lari_2019` | 1,047 | 1,068 |

Sambara Publication in Hyderabad printed it in August 2019, and the author keeps the rights. The scan is on
[archive.org](https://archive.org/details/san_0844). Words and meanings are kept, the meanings as a short English
rendering. The Sindhi explanations, the scan and the typed pages stay out of the repository.

It is Thalho's second dictionary. The first, *Akhar Paṭī* of 2014, comes with pull request 130 (`thalho2014`). Some 190 words
stand in both with the same meaning; they stay two rows, as two sources.

## How the rows were checked

- **Two readings.** All 120 pages were typed by eye from the page images. Then each headword was set beside its image
  again, with the first line of its explanation and a second time enlarged, because the letters for *k* and
  *kʰ* of this typeface look alike when small. The second reading corrected three words (*ocito*, *kūko*, *ṭʰaṭʰolī*), two names
  and two meanings. It added one meaning, two names, and a second page for five words.
- **A random sample.** 20 rows, drawn with a fixed seed, agree with the print (`thalho-lari-sample.json`).
- **What is not in.** `left-out.tsv` lists 422 entries: 411 names of clans, rivers, creeks, canals, places and people, ten words
  that the book does not explain or whose meaning is not clear, and one misprint of a word that is in.

## Transcription decisions to review

- **Short vowels.** The book shows them only here and there. The others come from Mewaram's dictionary of 1910, from
  Thalho's first book and from Turner. Where none has the word, the vowel is a guess and the note says so: 154 rows.
- **The Jats.** Nine headwords are theirs by the book's own mark, and nine more forms come from the example sentences under
  them. Pronouns without that mark (*mī jo* 'my', *tõĩ* 'you', *āniyā̃* 'I am') stand under Lari, although they look alike.
- **Kharo and the boatmen.** What the people of Kharo Chhan or the boatmen say is Lari, and the note names them. The coast
  and Rehri, a village of Karachi, have dialects of their own, because Thalho's first book sets them apart too.

## Etymology

The book gives no origins, but for a few remarks. All links were assigned here, in `links.csv`:

| | Rows |
|---|---:|
| Inherited, linked to an entry | 434 |
| Loans | 194 |
| Second forms, which take the origin of their main form | 21 |
| Open | 419 |
| Of these links uncertain | 99 |

- **Lenders.** Arabic 93, Persian 51, Hindi 21, Sanskrit 16, English 7, Portuguese 2, and a neighbouring language that cannot
  be named 4. 146 of the loans have a source word that Jambu does not have as an entry; they name the lender and the word
  but have no link.
- **How they were found.** Each word was looked up by form and meaning in Mewaram, in Thalho's first book and in Turner, and
  the open ones were compared with the linked words of every Indo-Aryan language in Jambu. The loans cite Platts or
  Steingass.
- **A check against other dictionaries.** The linked words were set beside the origins that McGregor and Platts give for the
  same word. 62 agree and 6 differ. In those six the word is another one or a section of the same entry. Of the
  loans 63 agree and 8 differed; one of them was wrong here (*ainak* 'spectacles' is Persian, not Arabic).
- **Who made them.** The 16th column, `Link_Source`, names the works that support a link and then Claude's version,
  `claude-opus-5-6`. It is empty where there is no link.

## Not resolved

- **419 words without an origin**, 130 of them with guessed vowels. Most are names of fish, grasses, parts of a boat and
  expressions of the house that neither Turner nor the dictionaries have.
- **Words that several languages share and Turner lacks** go to Jambu's own cognate sets, as with the earlier books.

## Languages and dialects

- **No new language.**
- **New dialects:** the coast of Sindh and Rehri (Sindhi), and the coast of Sindh (Jatki). The pull request with Thalho's first
  book brings the same three rows, word for word.

## Build and tests

A complete build of `main` at 618cb69c with this dictionary was compared row by row with a build without it.

- `cldf/forms.csv` grows from 2,382,603 to 2,383,671 rows, by the 1,068 rows of this dictionary. No other word is gone or changed.
- `cldf/edges.csv` grows by 503 links, all of this dictionary: 434 inherited words, 48 loans whose source word has an entry, and 21 second forms.
- Languages stay at 632, and dialects grow from 2,778 to 2,781.
- 564 links between words and meanings are new, all of this dictionary.
- The whole test suite passed on `main` at ab0da28b with this dictionary: 7,163 tests, 40 skipped.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run as a whole. Its checklists would name the rebuild, which waits. The file is registered
  there.
