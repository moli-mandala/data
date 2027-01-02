# Campbell 1899, A Santali-English Dictionary

Andrew Campbell, *A Santali-English Dictionary*, Pokhuria, Manbhum: Santal Mission Press, 1899. The dictionary fills pp. 1–676, and pp. 677–707 are a supplement with an alphabet of its own. The book is in the public domain. Two copies are scanned:

| Copy | Scan |
|---|---|
| Cornell University | <https://archive.org/details/cu31924096339464>, 300 dpi, grey |
| Harvard University | <https://archive.org/details/asantalienglish00campgoog>, 600 dpi, black and white |

Rau 2019 cites the book as `CSED`, and so does Jambu. The companion volume, *An English-Santali Dictionary* (1905), is `CDES`; it is not part of this package.

## How it was read

The text of both scans on archive.org lacks the accents of the Santali words, so the pages were read again. A reading model was trained on lines of the book itself and read every line in both scans. On lines that it had not seen it got 0.2 to 0.3% of the letters wrong. After that

- every entry of unusual form was looked at on the page, as was every headword that stands out of the alphabet or that one scan alone supports;
- the meanings were compared with the text of both scans on archive.org, and all 1,012 differences were settled on the page;
- the headwords were compared with the words in Campbell's own examples, and Latin plant and animal names with lists of names;
- the finished rows were searched for unclosed brackets, stray points and capitals, letters that Santali does not have and rare clusters of consonants.

`records.csv` is the result, with one line for each printed entry. It keeps the reading as it was, and `corrections.csv` has the 505 cells that were put right by hand. The two copies differ in print in one place, the entry *ghalok̓* on p. 187, where the Harvard copy has “A visit, exclusive of the first, a ‘re-visit.’” The text of the Cornell copy is used.

## What is installed

24,198 rows from 19,497 entries.

| Entries | Result |
|---:|---|
| 18,901 | installed, with 5,232 further spellings or forms that a brace joins to the first |
| 190 | say the same of the same word as another entry, so one row cites both pages |
| 331 | only refer to an entry that lists the word already |
| 58 | only refer to a word that has several entries; the row gives all their meanings |
| 16 | only refer to a word that the book does not have |
| 1 | has no meaning in print (*Pahar*, p. 468) |

- **References.** Where an entry says only “Cf.” and another word, its row has the meaning of that word, and a note says so (773 rows). It is linked as a variant, a derivative or a reciprocal only where the two words show it.
- **Forms.** “Reciprocal form of” and the like become a link to the base and a tag. A verb that ends in *-ok̓* beside its base is a derivative and not a variant. `M.` and `F.` after a word become the tags `m` and `f`.
- **Loans.** Campbell says on purpose nothing of the origin of words, but 49 rows are “cor. of the English” and the like and have the tag `loanword`. The links to Turner's dictionary are Jambu's own, see below.
- **Etyma.** Rau 2019 cites 35 words from this dictionary under his Proto-Munda etyma. 33 of them carry that link (`../munda_batch_2026/links.tsv`), and the excerpts that `data/munda/forms.csv` had for them are gone. Two stay there: *pe̠ṛen* ‘burn’ is not on p. 500 or anywhere near its place in the alphabet, and *par* means ‘relief, escape, refuge, across’ here, which looks like Hindi *pār* and not like Rau's ‘cross’. Rau gives two of the 33, *dereń* ‘horn’ and *dap̓* ‘cover’, the siglum `CDSE` and pages of what must be another list (171 and 20 instead of 128 and 120). `../munda_etyma_1985/link.py` links another 579 words, because a cognate set of Stampe's cites them.
- **Not taken over.** Example sentences, and the compounds that are explained in the small type of the examples.

## Loans from Indo-Aryan

Santali has taken many words from Hindi, Bihari, Bengali and Oriya. 1,783 of Campbell's are linked as borrowed to 1,352 entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages*, in `../../etymologies/20261231-campbell-santali.csv`. The book does not say this. A program proposed the links: it undid the changes that loans undergo in Santali (*o* for the short *a* of Bengali, *ạ* beside *i* and *u*, *-ao* and *-ạu* in verbs) and looked for an Indo-Aryan word of the same sound and meaning that Jambu already has under one of Turner's entries. All 2,400 proposals were read one by one. Then every link was compared with all the words that Turner himself has, once with those of the neighbouring languages and once with all of them; 44 links went to a better entry and 48 were taken out.

- A link names the entry from which the word comes in the end, and not the language that gave it to Santali.
- Without a link are words that may as well be native (*kaḍa* ‘buffalo’, *gaḍa* ‘pit’), sound imitations, compounds, and words that fit two entries equally well.
- Also without a link are loans that Turner does not have, among them all from Persian, Arabic and English.

714 more words took over the origin that the same word has in the last volume of Bodding's dictionary (1936), 651 of them as loans, some of these from Persian, Arabic and English. Claude compared the 854 pairs (`../shared_origins_2027/words.csv`).

## The text

Forms keep Campbell's spelling, in small letters; `conversion/campbell-santali.txt` turns it into Jambu's. He writes *ạ* for the vowel that is now *ə*, *k̓ t̓ p̓ c̓* for the checked consonants, *ń* and *ṅ* for the nasals and *ch* for the aspirate of *c*. His accents vary, also within one entry, and stay as they are printed.

Misprints stay too, in Santali and in English (“drowzy”, “to be fall”, *Boyle* for the botanist Royle). Put right are only a small word that is printed twice, letters that did not print, a gap inside a word (*K uĩ*), one *T.* for *F.* (*Jhạlki*, p. 263), and a comma whose tail is missing, so that it looks like a point before a small letter. Points at the end of a meaning are dropped, as is “q. v.”

## Rebuild

```sh
make ingest SOURCE=20261231-campbell-santali
```

The importer reads only the two tables beside it. `campbell-audit.jsonl` says for every entry what became of it, and `campbell-sample.json` has 20 rows that were compared with the pages (`campbell-sample-review.csv`).
