# Junejo 2008: a dictionary of Lari words

Abdul Jabbar Junejo (ڊاڪٽر عبدالجبار جوڻيجو), لاڙي ۽ ڪڇي (سنڌيءَ جا ٻه محاورا) [*Lari and Kachchhi: two dialects of Sindhi*], Hyderabad: Sindhi Language Authority, 2008. The Authority has a scan of it at <https://sindhilanguagelibrary.com/books/info/78> and the whole text, typed, at <https://library.sindhila.org/book/25>; the dictionary (چونڊ لغت, “selected vocabulary”) is chapter 925 there and its appendix chapter 926.

Lari is the Sindhi of Lar, the south of Sindh between Hyderabad and the sea. The dictionary, pp. 32–59, explains words of Lar that other Sindhis may not know, among them many expressions of two or three words. The appendix, pp. 60–61, adds the names that herdsmen give to buffaloes, the diseases of buffaloes, and the parts of the churn.

| | Records | Rows |
|---|---:|---:|
| Dictionary, pp. 32–59 | 616 | 623 |
| Appendix, pp. 60–61 | 31 | 30 |
| **Total** | **647** | **653** |

- Seven entries give a second pronunciation (*urkʰur*, also *urkur*). It is a second form of the word, with a row of its own.
- One name of the appendix (*samāṛo*, p. 61) repeats a word of the dictionary (p. 47) and has no row of its own.
- The book lists on p. 60 what a blacksmith works with and what a blacksmith makes. These names have no meanings there and are left out, and so is a pet name for buffaloes (مليران).
- The book's other chapters have lists of Lari, Upper Sindhi, Lasi, Thari and Kachchhi forms, which are not in this package.
- The Sindhi explanations stay out of Jambu. `Meaning` is a short English rendering of each.

## Reading the print

`Printed` has the word in Sindhi letters with the vowel signs, and `Reading` the same in Latin letters. The scan is coarse (150 dots to the inch), so some of the small signs have gone or run into the line below. All words were first typed from the page images and then compared with the Authority's typed text. In the dictionary 461 of them agreed in every sign; the others were looked up on the page again. 166 words were corrected in this way, mostly where an *i* sign looks in the scan like an *a* of the next line, and only once does the page have a sign that the typed text lacks (*ulahaṇ*, p. 33).

- Where the book gives no vowel sign, the reading has the vowel of Mewaram's Sindhi dictionary of 1910 if the word is there, and otherwise *a*.
- Final short vowels are written only where the book has them. Standard Sindhi would have one in every word.
- Sindhi writes every nasal before a stop with ن. The importer gives it the place of that stop (*ŋg, ñj, ṇḍ, mb*) and writes ʰ for the h of ڙه, له, نه and مه.
- Infinitives end in *-aṇ* or, in 13 entries, *-aṇi*; standard Sindhi has *-aṇu*. In two of them the book has the sign of the ending one letter too late (*jʰimaṇ*, *maroṭaṇ*).

## Origins

The book has no etymologies. `links.csv` holds those that were added for Jambu: each word was looked up in Mewaram's dictionary and in Turner's *Comparative Dictionary*, by form and by meaning. 155 words have an entry of Turner's, and 26 are loans, most of them from Arabic and Persian. A `?` marks the 49 that are not certain. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it. It is empty for a loan whose source word Jambu does not have, since there is no link; the reason in the tenth column cites the dictionary. Expressions of several words and words without a clear counterpart have no origin.

```sh
make ingest SOURCE=20270101-junejo-lari-dictionary
```
