# Bodding 1936, A Santal Dictionary, volume 5 (R to Y)

P. O. Bodding, *A Santal Dictionary*, vol. 5, Oslo: Det Norske Videnskaps-Akademi, 1936, 701 pages. The scan is <https://archive.org/details/in.ernet.dli.2015.31960> (page *p* of the book is page *p* + 8 of the scan).

The Norwegian missionary Paul Olaf Bodding lived among the Santals of the Santal Parganas for 44 years. His dictionary, five volumes of 1929 to 1936, is the largest one of a Munda language. Only the last volume, with the words from R to Y, is open online. The first four (A to P) are on the list of [wanted sources](../../../../../WANTED_SOURCES.md). Rau 2019 cites this volume as `BSDV5`, and so does Jambu.

**Rights.** Bodding died in 1938, so the book is in the public domain in India and wherever copyright ends 70 years after an author's death. In the United States it may be protected until the end of 2031. This package therefore has the words, their grammar, a short meaning and the remarks on use and origin, and neither the example sentences nor the long descriptions of customs, tools and plants.

## How it was read

The text layer of the scan has good English but no accents in the Santali words. Claude Opus 5.6 trained a small line reader, first made for Campbell's dictionary, on five pages of this book and read all pages with it. On lines that it had not seen it got 1.1% of the letters wrong. After that

- the headwords were checked against the strict alphabet of the book, its own cross-references, the words that it doubles (*riḍić riḍić*), its example sentences and Campbell's dictionary of 1899. Every doubtful one, about 1,300, was looked at on the page, and about 450 were corrected;
- all 6,000 meanings were read once, and some 1,000 were corrected or shortened;
- all Hindi, Bengali, Persian, Arabic and Munda words that Bodding names were looked up in the dictionaries that Jambu has. All 567 that were not found as spelt were compared with the page;
- two samples of 60 rows, drawn at random from the finished table, were compared with the pages. All meanings were right. Three headwords were wrong, and because two of these had been corrected by hand, all 475 such corrections were compared with the pages once more. The sample of 20 rows in `bodding-sample-review.csv` was right throughout.

## The table

`records.csv` has one line for each of the 8,036 entries.

| Column | Content |
|---|---|
| *Record*, *Page* | page of the book and number of the entry on it |
| *Headwords* | the word, with its other forms after ` \| ` |
| *Grammar* | the label of the book: `adv. v. a. m.` |
| *Meaning* | Bodding's definition, in his words where it is short |
| *Meaning_From* | the entry to which he refers for the meaning: “the same as *rabać ribić*”. `campbell1899santali:…` is a word of Campbell's dictionary, which stands in for the four volumes that are missing |
| *Variant_Of* | the word of which this is another form |
| *Parents* | the words of which a phrase, a compound or a doubled word is made, or from which it is formed |
| *Unnamed_Parts* | those of them that Bodding does not name. Claude Opus 5.6 found them by spelling and meaning |
| *Tags* | the grammar in Jambu's tags |
| *Note* | remarks on use, pronunciation and related words, in few words |
| *Origin* | Bodding's remarks on the origin, in few words, with his abbreviations written out |

- **Definitions.** Left out are “q. v.”, “to be, do” before an adjective, and everything after the definition itself, such as the way in which a tool is made. Where a word has several uses with a label of their own, their meanings are joined by a semicolon, and the tags name all word classes.
- **Words that only refer to another one** have the meaning of that word: 2,075 entries, 130 of them with Campbell's meaning. 18 entries are explained only in another volume and stay without a row.
- **Tags.** `loanword` marks words for which Bodding names a Hindi, Bengali, Persian, Arabic, “Desi” or English word without “cf.”. He does not say in so many words that they are borrowed. `onomatopoeia` also stands where he says “possibly onomat.”. “Desi” is his name for the Indo-Aryan speech of the neighbours.
- **Campbell.** Bodding often says that he has not heard a word or a meaning that Campbell gives. The notes say so, in the form “Campbell 1899 gives “…”; not used so in Bodding's area”, which is the Santal Parganas. Campbell worked in Manbhum.
- **Misprints.** Plain misprints in the English are corrected. In the words of other languages the print is kept, as in *ṭolā pāṛū* or *ṣalāh*.

## What is installed

8,359 rows of Santali.

- **Variants.** 2,055 rows are other forms of another row: 344 stand in the same entry, and for 1,711 entries Bodding says that the word is the same.
- **Phrases, compounds and formed words.** 1,285 rows name the words that they are made of. 395 of them have a word of Campbell's dictionary among these. In 243 rows Bodding does not name one of the words, and their `Link_Source` says that Claude found it. These rows have no origin of their own.
- **Repeated words.** Three phrases are explained under each of their words in the same way, so they are one row.
- **Etyma.** Rau 2019 cites two words of this volume for his Proto-Munda etyma, *roco* ‘to pinch off’ and *tiṅgi* ‘to put fuel on the fire’. They carry that link (`../munda_batch_2026/links.tsv`), and the excerpts that `data/munda/forms.csv` had for them are gone.

## Origins

Bodding says something on the origin of 1,932 words, and for 1,230 of these he names a source word in another language. 2,171 words have a link of their own in `../../etymologies/20270102-bodding-santal-5.csv`, and 754 other forms and 792 phrases follow one of them.

| Words | The link leads to |
|---:|---|
| 333 | a Munda etymon of Stampe, Pinnow, Munda 1968 or Rau |
| 1,303 | 665 entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages*, or sections of one |
| 474 | a source word that Turner does not have: 316 in Hindi, most of them of Persian or Arabic origin, 74 in Bengali, 34 in Odia, and others |
| 47 | an English word. Eleven that Jambu did not have are in `../../../params/20270102-bodding-loan-donors.csv` |
| 14 | one of Jambu's own cognate sets |

- **Bodding's own word comes first.** Where he names a source word, the link leads to it, or to the entry of Turner that has it. The note says whether he names the word or only compares it. In two cases another entry fits better, and the note says so.
- **Equal words have one origin.** The same word in Jambu's other lists of Santali, Mundari and Ho leads to the same entry. 714 words of Campbell's dictionary that had no origin got that of Bodding's word (`../shared_origins_2027`).
- **The source of a link** is the page of this book where Bodding names the source word himself, and the cognate set where that cites the word. Where Claude looked the word up in Turner or another dictionary, that work and `claude-opus-5-6` stand there too.
- **Uncertain** are 234 loans and 14 Munda words. For *suṅgạ* ‘sting, awn’ Bodding names Bengali *shuṅga*, while Munda 1968 has it as Proto-Kherwarian, so it has both origins.
- **Without an origin** are 2,846 words. Many imitate a sound or a manner of moving, and some are named after a call, such as the birds *sugi cẹ̃ṛẹ̃* and *toyo họḍgọr potam*. Others look borrowed, but no source word was found.

## The text

`conversion/bodding-santali.txt` turns Bodding's letters into Jambu's. He writes *ḱ ć t́ ṕ* for the checked consonants, *ń* and *ṅ* for the nasals, *ẹ* and *ọ* for the open vowels, and *ạ* for the vowel that is now *ə*. A tilde marks nasal vowels. Headwords are in small letters here, because nearly every one begins with a capital in the book. Bodding does not mark open *e* and *o* in endings, postpositions and pronouns (preface, p. V).

## Rebuild

```sh
make ingest SOURCE=20270102-bodding-santal-5
```

The importer reads the table beside it and the keys of Campbell's words. `bodding-audit.jsonl` says for every entry what became of it, and `bodding-sample.json` has the 20 rows that were compared with the pages.
