# Five vocabularies of Balochi: Dames 1881 and 1922, Barker and Mengal 1969, Mumtaz Ahmad 1985, Collett 1986 (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/balochi_dsal/README.md) has the full titles, explains the files and the model of
the rows, and says who stands behind a link; this is the review.

| | |
|---|---|
| Source | the digital editions of Digital Dictionaries of South Asia (DSAL), copied on 2027-01-01 and 02: 2,769 entries of Barker, 2,085 of Mumtaz Ahmad, 2,452 of Collett, 5,696 of Dames's two books |
| Second text | scans of Dames's books at archive.org (`dli.csl.7738`, `textbookofbaloch00damerich`): 256 entries and the explanations of 386 words that DSAL's text lacks |
| Permission | via the SARVA project. Neither the pages nor the scans are redistributed |
| Citation keys | `barker1969baluchi`, `mumtaz1985baluchi`, `collett1986baluchi`, `dames1881balochi`, `dames1922balochi` |
| Installed | `data/other/forms/20270102-balochi-dsal.csv` (12,568 rows) and `.yaml`, `append_order` 250 |
| Package | `data/other/forms/raw_data/balochi_dsal/` |
| Profiles | `conversion/barker-baluchi.txt`, `collett-baluchi.txt`, `dames-baluchi.txt`, new |
| Tests | `tests/test_balochi_dsal.py` |

## Why these books

Jambu had 686 Balochi words: from a survey of Sindh, a book on the villages north-east of Karachi, a list of basic words, and the
forms that Cheung cites. Balochi is the Iranian neighbour of Sindhi, Brahui and Siraiki and has both lent to them and borrowed from them.
Each of the five vocabularies is small; together they have the eastern, the western and the Makrani speech side by side.

## From entries to rows

| rows | |
|---|---:|
| loans, linked to the word of the source language | 3,871 |
| formed from one other word | 1,540 |
| phrases and compounds, linked to their members | 2,739 |
| other forms of a word of the same book and dialect | 563 |
| without a link | 3,855 |

## Decisions to review

- **One source file for five books.** Dames's books are two editions of one vocabulary, and the same people would use all five
  together, so one importer reads them and one file has the rows. Each book keeps its citation key, its letters and its rows.
- **The same word in several books** has a row in each, because the books differ in dialect, form and meaning. They are not
  linked to each other: a link between them would name one book's word the main form. `same_words.csv` has the 1,849 words.
- **The two editions of Dames have one row** for a word that stands in both, with both in `Source`. Where they differ, the later
  edition has the form and the meaning, and the older one's differing form is a row of its own.
- **Loans.** Dames names a language for 1,376 of his words. For the others, and for all of the other books, Claude decided
  whether a word is a loan, by the sounds that the README lists. Words that could be either inherited or Persian have no link
  (*kār* 'work', *darmān* 'medicine').
- **Source words.** A loan leads to the word in the dictionary from which a speaker of Balochi would know it: Persian and Arabic
  words to Steingass, Sindhi to Mewaram, Siraiki to Jukes, Panjabi to Singh, Hindi, Urdu and English ones to McGregor.
- **Dialects of Mumtaz Ahmad's words.** His preface calls the glossary Rakhshani. 227 words have sounds of the eastern dialect;
  they are given to it, and a note says that this was worked out.
- **Spellings.** Balochi *e* and *o* are always long, so all books get *ē* and *ō*; Dames's *kh, gh, th, dh* in italics are
  fricatives and stand as *x, ɣ, θ, ð*.
- **Loans inside compounds.** In a phrase the noun is the loan and has its own row; the phrase leads to its members.
- **Changes to shared files.** `cldf/dialects.csv` gets Rakhshani, Kechi, Panjguri and Makrani and a place for Eastern Hill Balochi;
  `profile_policy.py` two exceptions for the letters of these books.

## Quality

- **Typed text.** About 190 slips of DSAL's typing and a few misprints are corrected in tables with the old and the new reading. They were
  found by comparing the two editions of Dames word by word, Mumtaz Ahmad's transcription with his Arabic spelling, the alphabetical order
  of each book, and the letters, words and brackets that occur only once. 106 doubtful spellings of Dames were read in the scans.
- **Sample.** 20 rows of each book, drawn by a seeded hash, were read field by field beside the text: none of 80 was wrong in the last
  sample. Three samples before it had shown four kinds of fault, which were then looked for in all rows.
- **Links.** Every pair of a loan and its source, a formed word and its base, a compound and its members was read. Lists of pairs whose
  meanings share no word, of bases with a homonym and of origins that one book passed to another showed faults that reading alone had missed.
- **Tests** run made-up entries through each reader, check words of the books one by one, and compare the rows with the audit, the tables and
  the built database.
- The importer stops at a correction whose text it can't find, a line for a word that doesn't exist, a repeated key, a circle of links
  and a link that leads nowhere.

## Build and tests

- **Full build.** `make all` ran in two separate checkouts of main at 45f238bd with Macdonell's dictionary, with and without these books, and
  the two results were compared row by row. All 12,568 rows arrive with every link: 3,871 loans, 1,540 formed words, 2,739 phrases and
  compounds with 5,529 parts, and 563 other forms of a word. No older word or link is changed, added or lost, and `errors.txt` is empty in
  both.
- **Concepts.** An ambiguous English meaning is settled by similar words of all sources, so four older words get another concept: Siraiki
  *navz* 'the pulse' is PULSE and no longer LENTILS, Persian *surf* 'lead' LEAD (CHEMICAL ELEMENT) and no longer LEAD (GUIDE), Assamese
  *ṭəllã* 'fat' FAT (OBESE) and no longer FAT (ORGANIC SUBSTANCE), and Kachchhi *vāl* 'yard' has none.
- **Size.** `cldf/forms.csv` grows from 498 to 500 MB and `cldf/edges.csv` from 102.3 to 103.2 MB.
- **Tests.** `tests/test_balochi_dsal.py` has 75 tests. Two of them read the built tables and wait for the rebuild; all 75 pass on the trial
  build. The whole suite was run on the tables of the trial build too; the pull request has the result.
- `source_meta.py` and `profile_policy.py check` report no error. The importer, run a second time, writes the same files; a test repeats this
  where DSAL's pages are present.

## Not done here

- The compiled tables in `cldf/` and the generated checklists are left to the next rebuild, and so is the browser database (gate 13).
- 3,855 words have no link. Most are inherited Iranian words, which could go under Jambu's Proto-Iranian and Proto-Indo-Iranian entries.
- The Arabic script of Barker and Dames, which DSAL's text has lost, was not restored.
- Barker, Mumtaz Ahmad and Collett were not compared with a printed page: no open scan was found.
