# Baloch 1990: Jatki, the speech of the Jats in Sindh

Nabi Bakhsh Khan Baloch (ڊاڪٽر نبي بخش خان بلوچ), سنڌي ٻولي ۽ ادب جي تاريخ [*History of the Sindhi language and literature*], 3rd edition, Jamshoro: Pakistan Study Centre, University of Sindh, 1990. Scan: <https://archive.org/details/san2020-95>; the number in its address is the printed page plus 34. The section on Jatki is on pp. 39–46.

Jatki is spoken by the Mir Jats, whose home is the plain between Sibi and Jacobabad; some live in the districts of Khairpur, Hyderabad and Thatta. Baloch sees in it a dialect of old Sindhi that has kept older sounds. An old *s* between vowels is *z* or *δ*, where Sindhi has *h*: *ɗaz* “ten”, *vīz* “twenty”, *sazō* “hare”. Glottolog has no entry for it. It is not the Jatki of Jhang and Shahpur (`jhang`), and not the language of Jukes's *Dictionary of the Jatki or Western Panjábi Language*, which is Saraiki.

| | Records | Installed |
|---|---:|---:|
| `words.tsv`: words that the section names | 106 | 105 |
| `sentences.tsv`: short sentences, mostly the forms of “to come” | 23 | 15 |
| **Rows**, with 11 second forms | | **131** |

- Of each sentence at most one word is installed, the one that `words.tsv` does not have. The column `Not_Installed` says why a line is left out.
- One word is not legible: the first letter of the word for “she-camel” on p. 41 has not printed.
- Eight words are not Jatki. Baloch names them beside it, from the Sindhi of Kohistan and of Lar and from Dhatki.
- Baloch gives no English. The meaning comes from the Sindhi word that he sets beside each one; the notes have it.
- He lists what differs from Sindhi, so the share of words that this list has in common with Sindhi says nothing about the distance between the two.

## Reading the print

`Printed` is the word in Sindhi letters with the vowel signs that the print has, and `Reading` is the same in Latin letters. *ɓ ɗ ɠ* are the implosives ٻ ڏ ڳ, *δ* is ذ and *z* is ز. A small ۲ under ي marks ē and a short stroke under it ī; the book does not explain the stroke. `^` stands for the small sign over a letter that no vowel follows, and is left out of the installed native form. Where the print lacks a vowel sign, the note says which vowel is not certain.

Every word was read at least twice from the page images at six- to eightfold enlargement. Baloch's later book on the same dialect, *Jataki Boli* (Hyderabad: Sindhi Language Authority, 2003), prints most of the words again. It was used to tell ڪ (*k*) from ک (*kʰ*) and for the meaning of *māz* “meat”, where the book of 1990 has “man”; its own words are not installed here. That “man” may still be right as another word, because the Jats of the coast say *māz* for it (Thalho, *Akhar Paṭī*, 2014, p. 157). The profile is `baloch-jatki`; it writes ᶑ for *ɗ*, because ڏ is retroflex, and ð for *δ*.

`links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20261231-baloch-jatki
```
