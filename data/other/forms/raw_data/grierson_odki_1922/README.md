# Linguistic Survey of India XI: the Odki of Kutch

George Abraham Grierson, *Linguistic Survey of India*, vol. XI, *Gipsy Languages* (Calcutta, 1922), the column “Ōḍkī (Cutch)” of the list of 241 words and sentences, pp. 178, 182, 186, 190, 194, 198, 202, 206 and 210. The book is in the public domain. Scan: <https://archive.org/details/in.ernet.dli.2015.76303> (PDF page = printed page + 15 up to p. 190, + 13 from p. 194).

`list.tsv` has all 241 prompts as printed, read twice from the page images. `sentence-words.tsv` has words taken out of the sentences 220–241 and the postpositions.

Not installed, with the reason in `grierson-odki-audit.jsonl`: prompts that repeat another one (“mine” after “of me”), the cases of “daughter” and “good man”, which end like those of “father”, comparisons, compound tenses and whole sentences. The chapter on Odki (pp. 31–46), with texts from five districts, is not installed either.

- Forms that the book prints in brackets have a note (`hisṇā` ‘horse’ beside `gōṛā`).
- The word for saddle is `kā̃ṭhā` in sentence 227 and `kā̃thā` in 226. The first is installed; it is the one that Marathi and Gujarati support.
- The Survey writes no implosives here, although the neighbouring lists have them (`ḍōn` ‘two’).
- Grierson calls the language mixed, with a strong Marathi element: genitive `-chā`, past `gēlā` ‘went’. A word that it shares with Marathi therefore says little about its other neighbours.

The spelling follows the profile `grierson-lsi`. The source key `grierson1922lsi11` is shared with the Survey's Kanjari, Sikalgari and Sansi lists, whose settings are in `20260925-grierson-kanjari.yaml`.

`links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20261231-grierson-odki
```
