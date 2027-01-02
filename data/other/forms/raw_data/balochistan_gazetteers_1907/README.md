# Gazetteers of Baluchistan 1907: the words of farmers and herdsmen

The British government of Baluchistan described each of its districts in a volume of the *Baluchistan District Gazetteer Series*. Four of them, all of 1907, list the words that farmers, herdsmen and revenue officers used there. The books are out of copyright.

| Volume | Compiled by | Scan | Scan page |
|---|---|---|---|
| II, Loralai (Allahabad: Pioneer Press) | Jamiat Rai | <https://archive.org/details/in.ernet.dli.2015.279670> | printed page + 17 up to p. 369, + 15 from p. 375 on |
| III, Sibi (Bombay: Times Press) | A. McConaghey and Jamiat Rai | <https://archive.org/details/in.ernet.dli.2015.279672> | + 23 |
| VI, Sarawan, Kachhi and Jhalawan (Bombay: Times Press) | begun by R. Hughes-Buller, finished under C. F. Minchin | <https://archive.org/details/in.ernet.dli.2015.22668> | + 22 |
| VIII, Las Bela (Allahabad: Pioneer Press) | begun by R. Hughes-Buller, finished with Jamiat Rai | <https://archive.org/details/in.ernet.dli.2015.279673> | + 15 |

## What is here

| Variety | Language in Jambu | Pages | Words |
|---|---|---|---:|
| Lasi | Lasi | VIII 211–215, and in the text of pp. 64–170 | 421 |
| Jatki of Sibi | Siraiki | III 321–369 | 368 |
| Jatki of Kachhi | Siraiki | VI 243–258 | 275 |
| Jatki of Nasirabad | Sindhi | III 333–369 | 122 |
| Khetrani | Khetrani | II 71, 357–400 | 263 |
| Pashto of Loralai, Bori, Duki, Sanjawi and Musa Khel | Pashto | II 71, 357–400 | 653 |
| Pashto of Sibi, Kohlu, Sangan, Shahrig, Harnai and Kowas | Pashto | III 321–369 | 706 |
| Waneci | Waneci | II 71, 357–400, III 338–369 | 61 |
| Brahui | Brahui | VI 243–258 | 180 |
| Balochi | Balochi | VI 243–258 | 11 |

The two sums for Pashto count a word once for each place that the books name. A word that two volumes or two places share, with the same spelling and meaning, is one row with all its pages and dialects: 2,901 entries became 2,703 rows. `words.tsv` has one line for each.

- **Jatki** was the name for the speech of the Jats, whatever it was. That of Sibi and Kachhi is of the Siraiki kind. In the lists of Sibi the book marks some words as those of Nasirabad, and they are Sindhi: *har wahnro* ‘ploughing’ and *lábáro* ‘harvesting’, where Sibi has *hal wahnra* and *láb*.
- **Waneci.** Volume III says at the end of its list (p. 369): “The terms marked with T are those used by the Makhiáni and Wanéchi of the Shahrig tahsil who speak the Tarino dialect of Pashtu.” Volume II (p. 71) has a short list of everyday words of the “Wanéchi”.
- **Khetrani** is the language of the Khetrans of Barkhan, which volume II (pp. 70–71) counts to Lahnda and finds close to the Jatki of Dera Ghazi Khan.
- Where a book names a people or a small place beside a word, such as the Isot or Thal, the note says so.

## How the books spell

The form is the printed word without its capital. The two sound profiles, `gazetteers-indo-aryan` and `gazetteers-pashto`, read it.

- An acute marks a long vowel (*páni* ‘water’), but it is often left out. Where a list prints a word twice, once without an accent, a space or a hyphen, the second is a row of its own and a form of the first (*Nali* and *Náli* ‘drill’).
- **t, d, r** stand for the dental and the retroflex sounds alike. Only *ṇ* has a spelling of its own, *nr*.
- **kh, gh** are two sounds each, *kʰ*, *gʰ* and *x*, *ɣ*, and the books do not say which. The profiles read *kʰ*, *gʰ* in Lasi, Jatki and Khetrani, and *x*, *ɣ* in Pashto, Waneci, Balochi and Brahui. Loans with the other sound, such as Jatki *kharíf* ‘autumn harvest’, have a line of their own there.
- *ts* and *t̲s* are *ʦ*; *ae* at the end of a Pashto word is *ay*.

## What is left out

Words that only the running text of volumes II, III and VI has, and names of places, peoples, clans and landholders. Plants are in, with the Latin name that the book gives.

## Origins

The books give none. Those here were assigned for Jambu and are in two tables, whose columns `../sindhi_books_2027/sindhi_books.py` and `../sindh_batch_2026/sindh_sources.py` explain:

- `links.csv` names an entry of Jambu: one of Turner's *Comparative Dictionary* for an inherited word of an Indo-Aryan language, a Proto-Iranian one for Pashto and Waneci, and one of the *Dravidian Etymological Dictionary* for Brahui. `Same_Word` is the word of a sister language that shows it. Loans from Indo-Aryan have the entry of the word that was borrowed.
- `loans.csv` has the loans whose source word is a row of another source, most of them Persian and Arabic words of Steingass, or a Siraiki, Sindhi or Hindi word of Jukes, Singh, Mewaram or Platts, or a Pashto word of these books.

| | Inherited | Loans | Forms of another word | Made from one | Open |
|---|---:|---:|---:|---:|---:|
| Lasi | 228 | 71 | 4 | 5 | 113 |
| Jatki of Sibi and Kachhi | 270 | 112 | 25 | 13 | 172 |
| Jatki of Nasirabad | 53 | 13 | 2 | 1 | 53 |
| Khetrani | 140 | 38 | 4 | 3 | 78 |
| Pashto | 94 | 351 | 28 | 20 | 560 |
| Waneci | 5 | 10 | 0 | 0 | 46 |
| Brahui | 10 | 98 | 4 | 12 | 56 |
| Balochi | 0 | 6 | 0 | 0 | 5 |

224 rows are marked `uncertain`.

```sh
make ingest SOURCE=20270102-balochistan-gazetteers
```
