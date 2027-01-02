# Two older word lists of Kusunda

- **Hodgson 1857.** Brian H. Hodgson, “Comparative Vocabulary of the Languages of the broken Tribes of Népál”,
  *Journal of the Asiatic Society of Bengal* 26, no. 5, pp. 317–332. Kusunda is the eighth of its eleven languages
  (pp. 327–332). It is the oldest record of the language. [Scan](https://archive.org/details/journalofasiatic2689asia);
  the table was printed again in Hodgson's *Miscellaneous Essays* (1880). In the public domain.
- **Rosetta list.** The Rosetta Project, “Kusunda Swadesh List”, 2010,
  [560 lines](https://archive.org/details/rosettaproject_kgg_swadesh-1) of the shape “meaning: form” under the licence CC BY 3.0. It puts
  several lists together without naming them. Two copies of Hodgson's words can be made out; the others are in phonetic
  letters of the twentieth century. `rosetta-kgg.txt` is the list as it was downloaded on 2027-01-01.

`words.tsv` has a line for each word, `left_out.tsv` one for each line that gave none. Correct a reading there and run

    python3 data/other/forms/raw_data/kusunda_lists_2027/import_source.py --install

The script writes the CSV, `kusunda-lists-audit.jsonl`, `kusunda-lists-manifest.json` with the checksums and
`kusunda-lists-sample.json` with 20 rows drawn at random. It needs neither the network nor the scan.

## What is in

| | Hodgson | Rosetta |
|---|---:|---:|
| words | 250 | 324 |
| led to another word | 174 | 244 |
| of these uncertain | 38 | 35 |

A cell of Hodgson's with several words gives several rows, and each names the others. Equal words for two meanings of
the same kind (‘now’ and ‘today’) are one row. Left out are

- 18 cells of Hodgson's with the word “Caret”, which says that none was given, among them the numerals from six up,
- the conjugation of ‘to beat’ on pp. 331–332, 15 lines of sentences,
- 214 lines of the Rosetta list that repeat Hodgson (*čyaːči* for his *chyáchi*, *pindzaːŋ* for *pinjáng*), some with slips.

## Reading and spelling

Hodgson's column was typed from the page images and compared with the machine-read texts of both printings; the
differences were looked up in the images. Some words are surely misheard, or answer another question than the one asked: *gharáu* stands for
‘thin’ and is ‘hot’ in the later sources. They stand as printed.

`conversion/kusunda-hodgson.txt` turns the spelling into Jambu's. Hodgson writes long vowels with an accent, *ch* for *c*, *ng* for *ŋ*, and
*gn* for *ŋ* as well, but *ghígna* ‘two’ has *gn* (Watters has *dziŋa*). An apostrophe after a
consonant seems to mark the end of a syllable and is dropped. The Rosetta list
(`conversion/kusunda-rosetta.txt`) has *aː* for *ā*, *ts* for *ʦ*, *dz* for *ʣ* and *š* for *ś*.

In both lists many words for parts of the body and for relatives begin with *t-* or *ch-*, ‘my’: Hodgson's *chining* ‘eye’ and
*chipi* ‘head’ are the later *inəŋ* and *ipi*. The meaning is the one of the table, without ‘my’.

## Origins

The links are in [`../kusunda_links_2026/links.csv`](../kusunda_links_2026/README.md), with a note where they are uncertain. A word
leads to the ground form of Aaley and Bodt where there is one, otherwise to the same word in Watters, a compound to
its parts, and a loan to Turner's Nepali word. Words that agree only between the two lists, or within one, are
related by `Kind` and `Of` in `words.tsv`.
