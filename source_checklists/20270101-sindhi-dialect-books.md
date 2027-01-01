# Three books on the dialects of Sindhi (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed for all three. They are the third batch of sources for the
comparison with Kholosi; the first two are in `20261231-sindh-batch.md` and `20270101-sindh-second-batch.md`.

## Sources

| Source | Key | Stem | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Junejo and Prem 1994, *Thar jī Bolī* (the language of Thar) | `junejoprem1994thar` | `20270101-junejo-prem-thar` | `junejo_prem_thar_1994` | 1,425 | 1,404 |
| Raknai 2007, *Sindhī Bolīa jo Daryāhī Lahjo* (the Sindhi of the river) | `raknai2007` | `20270101-raknai-river` | `raknai_river_2007` | 818 | 849 |
| Junejo 2008, *Lāṛī aĩ Kachchhī*, the dictionary of Lari, pp. 32–61 | `junejo2008dictionary` | `20270101-junejo-lari-dictionary` | `junejo_lari_dictionary_2008` | 647 | 653 |

The Sindhi Language Authority in Hyderabad published all three and has them free on its sites, without a licence. Words
and meanings are kept, the meanings as a short English rendering. The Sindhi explanations, the scans and the typed texts
stay out of the repository.

- **The year of *Thar jī Bolī*.** The catalogues of the Authority and of archive.org say 1995. The title page and the
  preface say January 1994.
- **Junejo's other chapters** (pp. 12–31) list words of Lasi, Thari, Kachchhi and Upper Sindhi. They are not in this
  package; `WANTED_SOURCES.md` has them as in progress.

## How the rows were checked

- **Lari.** All 647 words were typed from the page images, then compared with the Authority's typed text of the book.
  461 words of the dictionary agreed in every sign. The others were looked up on the page again, and 166 were corrected, mostly
  where an *i* sign of the coarse scan looks like an *a* of the next line.
- **The river.** The words come from the Authority's typed text. Each chapter was read a second time beside the table.
- **Thar.** All was read by eye from the page images. In the table of basic words the four columns check each other, and
  the lists of Dhatki, Marwari and Sindhi of the IAL Trust check three of them. A misprint is corrected only where such a
  neighbour proves the word, and the note quotes the print.
- **Random samples.** 20 rows of each book, drawn with a fixed seed, agree with the print (`*-sample.json`).
- **What is not in.** `left-out.tsv` lists 37 cells and words of Thar and 106 of the river, each with the reason. In Lari
  the tools of the blacksmith (p. 60) have no meanings and are out.

## Transcription decisions to review

- **Short vowels.** The books show them only here and there. The others come from the book itself, Mewaram's dictionary of
  1910, Turner, and for Thar the lists of the same languages in Jambu. Where none has the word, the vowel is a guess and
  the note says so: 181 rows of the river, 71 of Thar. Lari has *a* there, as its README says.
- **ḷ in Thar.** Dhatki, Marwari and Gujarati have an *ḷ* that the Sindhi letters cannot write. It is written *ḷ* where the
  language has it, and the note names the letter of the book.
- **Names of fish and plants** of the river are in only where Mewaram or the FAO's field guide (Bianchi 1985) explains them.
- **Thari under Dhatki.** The book counts Thari as Sindhi, and its words are mostly Sindhi. It stands under Dhatki because
  the older word lists of Thar do.

## Etymology

The books give no origins, but for a few remarks. All links were assigned here, in `links.csv` of each package:

| | Thar | The river | Lari |
|---|---:|---:|---:|
| Inherited, linked to an entry | 979 | 300 | 155 |
| Loans | 142 | 55 | 26 |
| Second forms, which take the origin of their main form | 8 | 31 | 7 |
| Open | 275 | 463 | 465 |
| Of these links uncertain | 71 | 48 | 49 |

- **Lenders.** Thar: Persian 68, Sanskrit 44, Arabic 17, Hindi 10, and one each from Panjabi, Sindhi and English. The
  river: Persian 22, Arabic 11, Hindi 8, English 5, a neighbouring language that cannot be named 4, Panjabi 2, and one each
  from Portuguese, Sanskrit and Balochi. Lari: Arabic 15, Sanskrit 6, Persian 3, Gujarati 1, a neighbouring language 1.
- **How they were found.** Each word was looked up by form and meaning in Turner and in Mewaram. The open words were then
  compared with the linked words of every Indo-Aryan language in Jambu, and with the origins that McGregor's Hindi and
  Platts's Urdu dictionary give. Each link names a word of Turner's, or of the dictionary that supports it, which shows it.
- **Who made them.** The 16th column, `Link_Source`, names the works that support a link and then Claude's version,
  `claude-opus-5-6`. For a second form it names the book. It is empty for the 115 loans whose source word Jambu does not
  have, because there is no link then; the reason in the tenth column cites the dictionary.
- **A check against the two dictionaries.** The linked words of all sources of Sindh were set beside the origins that
  McGregor and Platts give for the same word. 2,307 agree. 137 differ, in 84 kinds; all were read, and one link was
  wrong (*cāləṇ* 'to walk' below). In the others the word is another one, or the section named here fits better.

### Links of the older sources that were added or corrected

The same comparisons found 89 origins for words of the first two batches. `raw_data/sindh_batch_2026/later-links.csv` lists
them, with what stood there before. 76 words had no origin, among them Aer *eru* 'snake' (995, Gujarati *ɛru*), Kachchhi
*buḍhapo* 'old age' (9271) and 16 answers of the Wadiyari list. These 13 had another one:

| Word | Before | Now | Why |
|---|---|---|---|
| Kachchhi *khij* 'anger', *khijaṇũ* 'to be angry' | 3884 | 3695 | Sindhi *khijaṇu* 'to fret' stands there |
| Kachchhi *jəlṇu*, *jilṇũ* 'to hold' and six of its forms | 5351 | 5351-2 | the section of Kachchhi *jalṇū* |
| Kachchhi *ḍhəkṇo* 'lid' | 5574-2 | 5574 | the section of Sindhi *ḍhakkaṇī* |
| Sindhi *khāiṇ* 'to eat' | 3865 | 3865-3 | the section of Sindhi *khāiṇu* |
| Odki *cāləṇ* 'to walk' | 4715 | 4721 | long *ā*, as Marwari *cālṇo* |

## Not resolved

- **1,203 words without an origin.** Many are expressions of two or three words, names of fish, grasses and parts of a boat,
  which neither Turner nor the dictionaries have.
- **Words that several languages share and Turner lacks.** 465 open words of these and other sources, in 49 families
  such as *popaṭ* 'parrot', *ḍācī* 'she-camel' and *kāñjaṇ* 'beam of a water-wheel', are collected for Jambu's own
  cognate sets.
- **Older lists in the book on Thar.** Its Dhatki words of pp. 70–71 are Raichand Harijan's (1975), its Lasi words of pp. 31–35
  N. A. Baloch's and Samo's. None of the three was found online.

## Languages and dialects

- **No new language.**
- **New dialects:** the boatmen of the Indus (Sindhi), Sodhki and Thari (Dhatki), and the Marwari and the Gujarati of
  Thar. The row of Thari is the one that the pull request with Brohi's book on Sibi brings, word for word.

## Build and tests

A complete build with the first two batches and these three books, on `main` at 0b444344, was compared row by row with the
build for the second batch.

- `cldf/forms.csv` grows from 1,951,921 to 1,954,827 rows, by the 2,906 rows of the three books. No other word is gone. 73
  older words changed, all of the first two batches or of the Wadiyari list, and only in what they say of their origin.
- `cldf/edges.csv` grows from 1,126,522 to 1,128,178 rows. 1,588 of the new links belong to the three books and 81 to the
  older sources. The other eight later origins are loans whose source word has no entry. The 13 links that are gone are
  the corrected ones.
- Languages stay at 627, and dialects grow from 2,665 to 2,670.
- In `cldf/derivations.csv` 23 older words of Sindhi and Gujarati get another derivation from the same origin.
- Five older words get another concept, because their English meaning has more than one: Wagdi *kʰoṭ* 'lie' is
  now a falsehood, which is right, and four words for 'dull' (Pali *jaḷa*, Telugu *jaḍa*, Assamese *bʰā̃karī*, Indo-Aryan
  *jáḷʰu*) move between blunt, slow and stupid.
- The whole test suite on the built tables: 5,758 tests passed, 30 were skipped because a book or a download is not on the
  computer, and two failed. One wants every cited work in `cldf/references.csv`, which `make_refs.py` writes and the build
  does not; it passes after that. The other compares the checklists in `source_checklists/` with the tables, and the
  rebuild that puts these words into the tables writes them anew.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run as a whole. Its checklists would name the rebuild, which waits. All three files are
  registered there.
