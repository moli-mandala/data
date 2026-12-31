# Nagaraja 1999, Korku vocabulary

K. S. Nagaraja, *Korku Language: Grammar, Texts, and Vocabulary* (ILCAA, Tokyo University of Foreign Studies, 1999), vocabulary on pp. 288–346 and a comparison with Mundari on pp. 347–354.

The printed book is not online, so `sealang.tsv` is SEAlang's digital copy (<http://sealang.net/munda/dictionary/search.pl?caller=database&include=nagaraja1999korku>, retrieved 2026-12-31, HTML SHA-256 `8bfd4edbfd6b340bdc7c06f9edb1106b94907167e314863a245d26c0600a6bfe`). The page states no separate reuse licence, and the book is in copyright; only the words and their meanings are installed. **Slips in the digital copy cannot be told from slips in the book.** The importer corrects the evident ones, such as a full stop read as a comma, and lists them.

## What is installed

2,493 rows from 2,425 records. The 54 records of the second list that repeat a word of the first are merged into it, and the row cites both pages. Forms joined by a slash or a tilde are variants of each other, unless they are different words (`SYNONYMS` in the importer). Optional letters in brackets give the longer form and the shorter form as a variant.

The comparisons with Mundari go into `Etymology`. For some words the copy says that there is a Mundari correspondence but does not give it, and the row says so. `Ch` is an aspirated stop: the book's *aphya* 'three' and *phul* 'flower' are *apʰija* and *pʰul* in Stahl 2021.

```sh
uv run python data/other/forms/raw_data/korku_nagaraja_1999/import_source.py --install
```
