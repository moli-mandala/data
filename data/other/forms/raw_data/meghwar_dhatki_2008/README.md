# Meghwar 2008: words and verb forms of Dhatki

Phulo Mal Meghwar (ڦلو مل ميگهواڙ), “Ḍhāṭkī bolī” (‘The Dhatki language’, in Sindhi), *Sindhi Boli*, the research journal of the Sindhi Language Authority, September 2008. Read in the typed text of the Authority's online library: <https://library.sindhila.org/book/32/read/1086>. It has no page numbers, so the rows cite the part of the article.

The article asks whether Dhatki is a language of its own, and goes through what Grierson, Bherumal Advani, Raichand Harijan, N. A. Baloch, and Junejo and Prem have written about it. Meghwar, who speaks Dhatki, corrects their examples, and these corrections and the sentences given beside them are the source of the 77 rows. The first number of a row's key is the part of the article:

| Part | What it has | Rows |
|---:|---|---:|
| 1 | the land of Dhat: two phrases | 3 |
| 2 | Grierson's first sample, a Marwari verse: the Dhatki words for those of the verse | 12 |
| 3 | his second sample: the first sentence of the parable in Dhatki | 10 |
| 4 | his third sample: a verse on Mumal in Dhatki | 13 |
| 5 | his remarks on sounds and forms: word lists and sentences against them | 29 |
| 6 | a table of his forms and the right ones | 5 |
| 7 | the remarks of Baloch | 5 |

Phuloo Sundar Meghwar, whose article of 2022 is in `meghwar_dhatki_2022`, is probably the same author. Words that stand there in the same form and sense are not installed a second time. `left-out.tsv` lists them, and everything else that is not in, with the reason.

## Readings

`Printed` has the word as the web page spells it, `Reading` the same in Latin letters. The rules are those of the article of 2022:

- ئہ at the end of a word is *ɛ*, and every nasal before a stop, written ن, gets the place of that stop in the import.
- Dhatki has an *ḷ* that the Sindhi script has no letter for. The article writes it with ڙ, and says in a footnote to two words of a verse (هَڙ and هَڙُوئو) that this ڙ is a sound of its own. *aveḷā* ‘late’ and *ᶑukāḷ* ‘famine’ are written with ڙ as well and go back to words with a single *l*, so they are read in the same way, and their notes say so.
- Short vowels that the page does not show come from the other lists of Dhatki and from Turner. Where neither has the word, `Vowels` says `guessed`, and so does the note of the row (2 rows).

The page is typed and has slips, such as مانجهانجي for مانهانجي ‘my’ and words that are cut in two (اوجا ڪا). One of them may be پنَتي ‘share’, read *pantī* like Gujarati *pā̃tī*.

## Origins

The article has no etymologies. `links.csv` holds those that were added for Jambu: each word was looked up by form and meaning in the other lists of Dhatki, Marwari, Kachchhi and Sindhi and in Turner's *Comparative Dictionary*, and the loans in Platts. 66 words have an entry, and 6 are loans. A `?` marks the 7 that are not certain, and 5 words are open. One find is *turūs* ‘colocynth’, which continues Sanskrit *trapusa*, the name of the same fruit (Turner 5993), like Sindhi *ṭūhu*. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it.

```sh
make ingest SOURCE=20270102-meghwar-dhatki-2008
```
