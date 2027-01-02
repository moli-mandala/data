# Two books on northern Sindhi, 1993 and 1995 (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed. This is the fifth batch of sources for the comparison with
Kholosi; the last one is in `20270101-thalho-lari-review.md`.

## Sources

| Source | Key | Stem | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Prem 1995, *Utrādī Bolī* (The Language of the North), pp. 31–133 | `prem1995utradi` | `20270102-prem-utradi` | `prem_utradi_1995` | 610 | 616 |
| Memon Abdul Majid Sindhi 1993, *Śikārpur jī Bolī* (The Language of Shikarpur), pp. 22–102 | `memon1993shikarpur` | `20270102-memon-shikarpur` | `memon_shikarpur_1993` | 406 | 409 |

The Sindhi Language Authority in Hyderabad printed both, and they are in copyright. The scans are on archive.org,
[Prem](https://archive.org/details/san_0345) and [Memon](https://archive.org/details/san_0347). Words and meanings are
kept, the meanings as a short English rendering. The Sindhi explanations, the verses, the scans and the typed pages stay
out of the repository.

Prem repeats many of Memon's tables and explains some 80 of the same words. They stay two rows, as two sources, and have
the same origin in both.

## How the rows were checked

- **Two readings.** All was typed by eye from the page images and set beside them again, the glossaries enlarged. In Prem
  the second reading changed 41 readings, mostly short vowels that Memon or Mewaram shows, and 12 meanings; in Memon it
  changed nine rows of the tables and added two.
- **Each word on its page.** archive.org's machine-read text of both scans was searched for every printed word. It showed two
  rows of Memon on the wrong page, which are corrected. The other words that it lacks are its own misreadings.
- **Random samples.** 20 rows of each book, drawn with a fixed seed, were compared with the print a last time
  (`prem-utradi-sample.json`, `memon-shikarpur-sample.json`). 39 agreed. One of Memon's had the wrong page and too narrow a
  meaning (*ehā* 'this, that'); it and the two rows beside it are corrected.
- **What is not in.** `left-out.tsv` of each package: three entries of Prem's glossary, one of them a misprint and two whose
  meaning is not clear, and 13 lines of examples and names in Memon.

## Transcription decisions to review

- **Short vowels.** The books show them now and then, Memon more often. The others come from Mewaram's dictionary of 1910,
  from the other of the two books and from Turner. Where none has the word, the vowel is a guess and the note says so:
  59 rows of Prem and 14 of Memon.
- **The *r* after a retroflex.** Prem says on p. 31 that the north keeps it (*puṭr* 'son', *manḍr* 'spell') but spells most
  of these words without it. The reading has the *r*, and `Printed` shows the spelling of the book.
- **Words with Arabic letters** are read as they are said in Shikarpur, by Memon's p. 39: *x, ɣ, f* and *q* stay, and the
  different letters for *s* and *z* fall together.
- **Words without a meaning.** Prem lists words that Sindhi shares with Balochi and Brahui (pp. 91–95) without saying what
  they mean. The meanings are those of the same words in Mewaram.
- **Where a word is said.** The general words of the north stand under Upper Sind, those of Shikarpur under the town. The
  note names Jacobabad and Larkana.

## Etymology

The books give few origins, mostly of loans. All links were assigned here, in `links.csv`:

| | Prem | Memon |
|---|---:|---:|
| Inherited, linked to an entry | 290 | 263 |
| Loans | 118 | 69 |
| Second forms, which take the origin of their main form | 6 | 3 |
| Open | 202 | 74 |
| Of these links uncertain | 35 | 25 |

- **Lenders.** Arabic 55, Persian 36, Hindi 22, Sanskrit 22, Siraiki 6, English 5, Panjabi 2, Balochi 2, Portuguese 1, and a
  neighbouring language that cannot be named 6. In Prem's lists 30 words of Balochi and Brahui are loans from Sindhi. 107 of
  the loans have a source word that Jambu does not have as an entry; they name the lender and the word but have no link.
- **How they were found.** Each word was looked up by form and meaning in Mewaram, in the other books on the dialects of Sindhi
  and in Turner, and the open ones were compared with the linked words of every Indo-Aryan language in Jambu. The loans
  cite Platts, McGregor or Steingass.
- **A check against other dictionaries.** The linked words were set beside the origins that McGregor and Platts give for a word
  of the same form and meaning. 49 agree and five differ: four of the five are other words, and for *jite* 'where' Platts
  thinks of *yāvat*. Of the loans 30 agree. *qaiðī* 'prisoner' differs in name only: Persian made it from an Arabic word.
- **Who made them.** The 16th column, `Link_Source`, names the works that support a link and then Claude's version,
  `claude-opus-5-6`. It is empty where there is no link.

## Not resolved

- **276 words without an origin**, 50 of them with guessed vowels. Most are expressions of the house and the field that
  neither Turner nor the dictionaries have.
- **Some of the commonest little words** are among them, because no entry fits their sounds: *kʰaū̃* 'from', *ker* 'who?',
  *kāᶑe* 'whither?' and its kind. *kaᶑe* 'when?' waits for Jambu's own set j40, which takes its words from a list.
- **Words that several languages share and Turner lacks** go to Jambu's own cognate sets, as with the earlier books.

## Languages and dialects

- **No new language.**
- **One new dialect:** Shikarpur (Sindhi). The survey of 1980 has a list from one Hindu speaker of the town, which stays a
  dialect of its own.
- **One new sound profile,** `conversion/northern-sindhi.txt`, for both books: that of Thalho's dictionary of Lari with the
  letter *ð* added.

## The importers

`sindh_batch_2026/typed_book.py` reads a book that was typed into `words.tsv`, `left-out.tsv` and `links.csv`. Until now the
importers of four older books each had a copy of it (`junejo_lari_dictionary_2008`, `raknai_river_2007`,
`junejo_prem_thar_1994`, `thalho_lari_2019`). They use it now, and their files came out the same, byte for byte.
