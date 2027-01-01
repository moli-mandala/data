# Bhaduri 1931, A Mundari-English Dictionary

Manindra Bhusan Bhaduri, *A Mundari-English Dictionary*, Calcutta University Press, 1931. 229 pages, of which pp. 196–229 are addenda with an alphabet of their own, and two pages of errata without a number. The scan is <https://archive.org/details/dli.calcutta.10338> (600 dpi, black and white; page *p* of the book is page *p* + 16 of the PDF). A book of 1931 is in the public domain in the United States since 1 January 2027. Elsewhere it depends on the year of the author's death, which is not known here.

The author was a lawyer at Khunti. His book grew out of a list of about 600 words that S. C. Roy had collected while he learned the language. Nabendu Bhusan Mukherjee, Suleman Purti and P. C. Bagchi read the proofs. Rau 2019 cites the book as `BMED`, and so does Jambu.

## How it was read

The text layer of the scan has the letters but no long mark and no dot, so Claude read the page images and wrote the book down entry by entry. After that

- every page was compared with the text layer, to find skipped lines and wrong letters, and four pages were read against the image a second time;
- headwords that stand out of the alphabet and rare groups of letters were looked up on enlarged images;
- a program counted the dots and the long marks of all 6,710 headwords in the image. 5,870 agreed with the table, and the other 840 were looked at one by one. Nine headwords had lacked a dot or had a mark too many;
- the 2,100 or so words of Mundari, Hindi, Bengali and other languages inside the meanings were compared with the image too. Two lacked a dot.

`records.csv` is the result, with one line for each printed entry. An italic *n* of the book is `ⁿ` in it, and ` | ` separates headwords that a brace joins. Three small tables hold what was decided by hand:

| Table | Lines | What it has |
|---|---:|---|
| `corrections.csv` | 138 | 96 corrections from the book's own errata, and 42 further misprints |
| `readings.csv` | 103 | entries that the rules would read wrongly. 22 of them give two unrelated words under one spelling, such as *jāl* ‘net; to lick’ |
| `words.csv` | 79 | headwords that a brace joins with the first one although they are another word |

## What is installed

6,691 rows from 6,140 entries.

| Entries | Result |
|---:|---|
| 6,096 | installed. 504 further spellings or forms belong to the first headword, 68 further headwords are words of their own, and 23 rows are the second meaning of an entry with two unrelated words |
| 43 | say the same of the same word as another entry, so one row cites both pages |
| 1 | has no meaning: *Urui* (p. 229) only refers to *Rui*, which the book does not have |

- **References.** Where an entry says only “see” and another word, its row has the meaning of that word, and a note says so (49 rows).
- **Synonyms, examples and literal meanings** are notes (“Synonym: churin.”, “Literally ‘to make a big mouth’.”).
- **Remarks on other languages.** 1,657 rows have them, 883 with Hindi. “(H.)” becomes “Also in Hindi.”, and a word becomes “Compare Bengali mukh karā.” The preface calls such words comparisons, and Roy's introduction says that some of them name the source of a borrowed word. Bhaduri's `B.` is Birhor and not Bengali (`Beng.`), and his `S.` is Santali.
- **Forms.** “Reciprocal form of” and the like become a link to the base and a tag. `M.` and `F.` after a word become the tags `m` and `f`. 20 words that he calls a corruption of an English one have the tag `loanword`.

## Munda etyma

Rau 2019 cites this dictionary 97 times under his Proto-Munda etyma, and `data/munda/forms.csv` had an excerpt for each. For 93 of them the full entries take their place (94 entries, with 12 further spellings) and carry the link (`../munda_batch_2026/links.tsv`). Four excerpts stay:

- *rimil* ‘cloud’, which Rau cites under two etyma. The full entry has one of them;
- *nawã* ‘new’ and *rukhaɽ* ‘husked rice’, which Rau himself puts in brackets and which are loans here;
- *pa:rom* ‘cross’, see below.

`../munda_etyma_1985/link.py` links another 498 words, because a cognate set of Stampe's or Pinnow's cites them or the same word of a sister language. 157 words that it passes over were linked by hand to the same etyma; the note of each names the word of the set. 14 of these are marked as uncertain.

## Loans

2,162 words are linked as borrowed, 135 of them as uncertain, in `../../etymologies/20261231-bhaduri-mundari.csv`.

| Words | The link leads to |
|---:|---|
| 1,523 | 1,167 entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages* |
| 369 | 329 source words that Jambu did not have, in `../../../params/20261231-bhaduri-loan-donors.csv`, with the page in Platts's Urdu dictionary (293), McGregor's Hindi dictionary (27) or, for an English word, in this book (9) |
| 270 | source words that other lists had brought in already, and six new ones in `20261231-munda-loan-donors.csv` beside theirs |

The links are Jambu's own, also where Bhaduri compares a Hindi or Sanskrit word, and the note of each says which of the two it is. A program proposed them by sound and meaning. Claude read the proposals, and then also the 2,443 words for which there was none; about 190 loans were only found that way, because Jambu had lacked the Persian, Arabic, English or Sanskrit word behind them.

- A link names the entry from which the word comes in the end, and not the language that gave it to Mundari.
- Without a link are words that may as well be native (*gāṛā* ‘river’, *dāru* ‘tree’, words for relatives), sound imitations, and compounds.
- *pārom* ‘across, to cross’ is an uncertain loan of Sanskrit *pāram* ‘to the other side’, and Rau's etymon \*pəˀt ‘cross’ is its second origin. The set does not explain the *-m*, and Bhaduri has *sutām* ‘thread’ beside Sanskrit *sūtram* in the same way.

## The text

Forms keep Bhaduri's spelling, in small letters; `conversion/bhaduri-mundari.txt` turns it into Jambu's. His plain *a* is the vowel of English *call* and his *ā* that of *father*. The italic *n* makes the vowel before it nasal and is a tilde in the rows; *ñ* is the same sign except before *ch* and *j*, between two vowels and in *tuiñ* ‘to shoot’. The stroke after a vowel or after *b* and *d* marks the checked sounds.

His spelling varies, also within one entry (*Singi-sātub'* beside *sāṭub'*), and stays as it is printed. Misprints stay too, unless `corrections.csv` names them.

## Rebuild

```sh
make ingest SOURCE=20261231-bhaduri-mundari
```

The importer reads only the four tables beside it. `bhaduri-audit.jsonl` says for every entry what became of it, and `bhaduri-sample.json` has 20 rows that were compared with the pages (`bhaduri-sample-review.csv`).
