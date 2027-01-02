# Two books on northern Sindhi and four articles with words of its neighbours, 1993–2022 (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed. This is the fifth batch of sources for the comparison with
Kholosi; the last one is in `20270101-thalho-lari-review.md`.

## Sources

| Source | Key | Stem | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Prem 1995, *Utrādī Bolī* (The Language of the North), pp. 31–133 | `prem1995utradi` | `20270102-prem-utradi` | `prem_utradi_1995` | 610 | 616 |
| Memon Abdul Majid Sindhi 1993, *Śikārpur jī Bolī* (The Language of Shikarpur), pp. 22–102 | `memon1993shikarpur` | `20270102-memon-shikarpur` | `memon_shikarpur_1993` | 406 | 409 |
| Meghwar 2022, “Comparative Study of Sindhi, Dhatki, and other Native & Neighbouring Languages”, pp. 130–162 | `meghwar2022dhatki` | `20270102-meghwar-dhatki` | `meghwar_dhatki_2022` | 262 | 262 |
| Meghwar 2008, “Ḍhāṭkī bolī” (The Dhatki Language) | `meghwar2008dhatki` | `20270102-meghwar-dhatki-2008` | `meghwar_dhatki_2008` | 77 | 77 |
| Piyasi 1995, “Shāh jī Tharī luġāt” (Shah's Thari Vocabulary), pp. 73–99 | `piyasi1995thar` | `20270102-piyasi-thar` | `piyasi_thar_1995` | 281 | 281 |
| Allana 2001, nine sentences in an essay on the Gujars | `allana2001gujar` | `20270102-allana-sentences` | `allana_gujar_2001` | 115 | 115 |

The Sindhi Language Authority in Hyderabad printed both books, and they are in copyright. The scans are on archive.org,
[Prem](https://archive.org/details/san_0345) and [Memon](https://archive.org/details/san_0347). Meghwar's articles are in
the Authority's journal *Sindhi Boli*, that of 2022
[under CC BY-NC 4.0](https://journal.sindhila.org/index.php/boli-journal/article/view/42), that of 2008 as
[typed text](https://library.sindhila.org/book/32/read/1086) in its library. Piyasi's essay is in the same journal
([scan](https://archive.org/details/san_0210)), and Allana's was read in a
[reprint of 2007](https://archive.org/details/1_20210107). Words and meanings are kept, the meanings as a short English
rendering. The Sindhi explanations, the verses, the scans and the typed pages stay out of the repository.

Three of the six repeat another source:

- Prem repeats many of Memon's tables and explains some 80 of the same words. They stay two rows, as two sources, and have
  the same origin in both.
- Meghwar 2022 reprints the list of two hundred meanings and most words of Thari and Parkari from Junejo and Prem's book on
  Thar of 1994, which Jambu has. They are left out. The 77 Dhatki words that correct that list are in, and each note names
  the word it corrects. The list stays as it was printed in 1994.
- Of Meghwar 2008 only the words that the article of 2022 lacks are in.

## How the rows were checked

- **Two readings.** The books, Piyasi's and Allana's pages were typed by eye from the page images and set beside them again,
  the glossaries enlarged. In Prem the second reading changed 41 readings, mostly short vowels that Memon or Mewaram shows, and
  12 meanings; in Memon it changed nine rows of the tables and added two. A third reading of Allana changed nothing. In the
  end every typed word of Piyasi was put back into its sentence and the 54 sentences compared with the print; that changed
  three rows and no spelling.
- **Each word on its page.** archive.org's machine-read text of the two books was searched for every printed word. It showed
  two rows of Memon on the wrong page, which are corrected. The other words that it lacks are its own misreadings. The
  words of Meghwar 2022 were looked for in the text of the PDF, page by page, and those of 2008 in the web page. All
  are there but one, a word that p. 159 prints with another letter; its note says so.
- **Random samples.** 20 rows of each of the other five sources, drawn with a fixed seed, were compared with the print a last time (the
  `…-sample.json` of each package). 99 of the 100 agreed. One of Memon's had the wrong page and too narrow a meaning (*ehā*
  'this, that'); it and the two rows beside it are corrected.
- **What is not in.** `left-out.tsv` of each package: three entries of Prem's glossary, one of them a misprint and two whose
  meaning is not clear; 13 lines of examples and names in Memon; 14 and 13 lines of repeated words, verses and examples in
  Meghwar; six lines in Piyasi, above all the verses and the words of the verse; seven in Allana, among them the column on
  Gojri, which repeats the one on Jadgali.

## Transcription decisions to review

- **Short vowels.** The sources show them now and then. The others come from Mewaram's dictionary of 1910, from the other
  lists of the same language and from Turner. Where none has the word, the vowel is a guess and the note says so: 59 rows
  of Prem, 14 of Memon, 10 and 2 of Meghwar.
- **The *r* after a retroflex.** Prem says on p. 31 that the north keeps it (*puṭr* 'son', *manḍr* 'spell') but spells most
  of these words without it. The reading has the *r*, and `Printed` shows the spelling of the book.
- **Words with Arabic letters** are read as they are said in Shikarpur, by Memon's p. 39: *x, ɣ, f* and *q* stay, and the
  different letters for *s* and *z* fall together.
- **Words without a meaning.** Prem lists words that Sindhi shares with Balochi and Brahui (pp. 91–95) without saying what
  they mean. The meanings are those of the same words in Mewaram.
- **The *ḷ* of Dhatki and Marwari** has no letter in the Sindhi script; Meghwar writes it with ر, ڙ or ل, Piyasi with ڙ.
  The reading has *ḷ*, and the note says what is printed. ئہ at the end of a word is *ɛ*.
- **Words in sentences.** Allana gives nine sentences in each of four varieties, Piyasi 54 in three dialects of Thar. Each
  different word of a variety is one row, and its note quotes the sentences. Postpositions that are written together with a
  pronoun stay with it.
- **Where a word is said.** The general words of the north stand under Upper Sind, those of Shikarpur under the town. The
  note names Jacobabad and Larkana. Allana does not say where the Jadgali of the essay is spoken. Where Piyasi names no
  dialect, or speaks of Thari in general, the word stands under Thari, and its note says so.

## Etymology

The sources give few origins, mostly of loans. All links were assigned here, in `links.csv`:

| | Prem | Memon | Meghwar 2022 | Meghwar 2008 | Piyasi | Allana |
|---|---:|---:|---:|---:|---:|---:|
| Inherited, linked to an entry | 290 | 263 | 217 | 66 | 200 | 107 |
| Loans | 118 | 69 | 14 | 6 | 57 | 4 |
| Second forms, which take the origin of their main form | 6 | 3 | 0 | 0 | 0 | 0 |
| Open | 202 | 74 | 31 | 5 | 24 | 4 |
| Of these links uncertain | 35 | 25 | 13 | 7 | 39 | 12 |

- **Lenders.** Arabic 89, Persian 57, Sanskrit 41, Sindhi 32, Hindi 24, English 8, Siraiki 6, Panjabi 2, Balochi 2,
  Portuguese 1, and a neighbouring language that cannot be named 6. 30 of the loans from Sindhi are words of Balochi and
  Brahui in Prem's lists. 159 of the loans have a source word that Jambu does not have as an entry; they name the lender and
  the word but have no link.
- **How they were found.** Each word was looked up by form and meaning in Mewaram, in the other sources on the dialects of
  Sindhi, in the lists of Dhatki, Marwari, Kachchhi and Parkari and in Turner, and the open ones were compared with the linked
  words of every Indo-Aryan language in Jambu. The loans cite Platts, McGregor or Steingass.
- **A check against other dictionaries.** The linked words were set beside the origins that McGregor and Platts give for a word
  of the same form and meaning. 159 agree and six differ: five of the six are other words, and for *jite* 'where' Platts
  thinks of *yāvat*. Of the loans of the two books 30 agree, and of Piyasi's 19. *qaiðī* 'prisoner' differs in name only:
  Persian made it from an Arabic word.
- **Who made them.** The 16th column, `Link_Source`, names the works that support a link and then Claude's version,
  `claude-opus-5-6`. It is empty where there is no link.

## Not resolved

- **340 words without an origin**, 56 of them with guessed vowels. Most are expressions of the house and the field that
  neither Turner nor the dictionaries have.
- **Some of the commonest little words** are among them, because no entry fits their sounds: *kʰaū̃* 'from', *ker* 'who?',
  *kāᶑe* 'whither?' and its kind, and in Thar *ro* 'of' and *ī* 'even'. *kaᶑe* 'when?' waits for Jambu's own set j40, which
  takes its words from a list.
- **Words that several languages share and Turner lacks** go to Jambu's own cognate sets, as with the earlier books.

## Languages and dialects

- **No new language.**
- **Two new dialects:** Shikarpur (Sindhi), and the Jadgali of Allana's sentences, without a place. The survey of 1980 has a
  list from one Hindu speaker of Shikarpur, which stays a dialect of its own.
- **One new sound profile,** `conversion/northern-sindhi.txt`, for both books: that of Thalho's dictionary of Lari with the
  letter *ð* added. The four articles use the profile of the book on Thar.

## The importers

`sindh_batch_2026/typed_book.py` reads a source that was typed into `words.tsv`, `left-out.tsv` and `links.csv`. Until now the
importers of four older books each had a copy of it (`junejo_lari_dictionary_2008`, `raknai_river_2007`,
`junejo_prem_thar_1994`, `thalho_lari_2019`). They use it now, and their files came out the same, byte for byte.

## Build and tests

A complete build of `main` at 75aef947 with Thalho's dictionary of Lari (the batch before this one) and these six sources was
compared row by row with builds that lack them.

- `cldf/forms.csv` grows by 1,760 rows, those of the six sources, to 2,542,659. No other word is gone or changed.
- `cldf/edges.csv` grows by 1,261 links, all of these sources: 1,143 inherited words, 109 loans whose source word has an entry,
  and 9 second forms.
- No language is new, and two dialects are.
- 1,206 links between words and meanings are new, for 1,075 of the 1,760 words.
- The whole test suite passed on the same state: 7,483 tests, 40 skipped, none failed.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run as a whole. Its checklists would name the rebuild, which waits. The files are
  registered there.
