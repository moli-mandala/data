# Thalho 2019: a dictionary of Lari

Mansoor Thalho (منصور ٿلهو), لاڙي لفظن جي موتين مالها (لغت) [*A Necklace of Pearls: Words of Lari*; the book calls itself “Lari Lafzan Ji Motin Malha (Dictionary)”], Hyderabad: Sambara Publication, August 2019. Scan: <https://archive.org/details/san_0844> (PDF page = printed page + 3). The book is in copyright, so only its words and a short English rendering of their meanings are here, not the scan or the Sindhi explanations.

It is the second dictionary of Thalho, who comes from the coast, after *Akhar Paṭī* of 2014 (`thalho2014`), and explains in standard Sindhi what people say in Lar, the south of Sindh: fishermen, boatmen, herdsmen, peasants and women at home. Many entries have an example sentence. The dictionary is on pp. 25–144; prefaces come before it. Some 190 of the words stand in *Akhar Paṭī* with the same meaning.

| Said by | Words | In Jambu |
|---|---:|---|
| nobody in particular, or “Lar” | 950 | Sindhi, dialect Lari |
| boatmen and fishermen | 79 | Sindhi, dialect Lari; the note says who |
| people of Kharo Chhan, in the delta of the Indus | 8 | the same |
| people of the coast | 13 | Sindhi, dialect Coast of Sindh |
| people of Rehri, a fishing village of Karachi | 8 | Sindhi, dialect Rehri |
| Jats | 18 | Jatki, dialect Coast of Sindh |

A few words have more than one of them, so the column adds up to more than the 1,068 rows.

- **The Jats.** Nine headwords are theirs, among them *año* ‘I’, *ɓājʰaṭ* ‘stool’, *ɓez* ‘sit!’, *ṭʰāpur* ‘silence’ and *śāṛo* ‘what’. Their example sentences hold nine more forms, which the book does not explain, such as *āñū̃* ‘I’, *atū̃* ‘you’, *āū̃* ‘you are’, *ɠinī* ‘having taken’ and *hajar* ‘now’. These are in as words of their own, and the note names the headword whose sentence has them. On p. 21 a preface remarks that the speech of the Jats differs from that of Kharo.
- **Forms from sentences.** In the same way some pronouns and forms of ‘to be’ in Lari are in (*mijī*, *pājo*, *tojā*, *āiyā*), because dictionaries of Sindhi lack them.

## What is left out

`left-out.tsv` lists 422 entries: 411 are names of clans, rivers, creeks, canals, villages, towns, districts, men and women, ten are words that the book does not explain or whose meaning is not clear, and one is a misprint of a word that is in.

## Readings

`Printed` has the word as the book spells it, `Reading` the same in Latin letters. All was typed by eye from the page images. Then every headword of every page was set beside its image a second time. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

- The book shows a short vowel now and then. The others come from Mewaram's dictionary of 1910, from Thalho's first book and from Turner. Where none of them has the word, `Vowels` says `guessed`, and so does the note of the row (154 rows).
- Final short vowels are written only where the book has them. Standard Sindhi would have one in every word.
- Sindhi writes every nasal before a stop with ن. The importer gives it the place of that stop (*ŋg, ñj, ṇḍ, mb*) and writes ʰ for the h of ڙھ, لھ, نھ and مھ.
- Words with Arabic letters are read as they are spoken: ص as *s*, ح as *h*, ض and ظ as *z*, without ع; only ق stays *q*.
- Seven headwords are misprinted or stand among the words of another letter, and the note says so.
- Where the book has a word twice with the same meaning, it is one row with both pages (`Page`). A second form that the book gives beside a word is a row of its own, `Variant_Of` that word.

The book remarks that some people of Lar say *n* for *ṇ* (p. 38), that the people of the coast and of Lar drop *h* (p. 56) and that the people of Lar also say *kʰ* for *k* (p. 82).

## Origins

The book has no etymologies, but for a few remarks on words of other languages that sound alike. `links.csv` holds those that were added for Jambu: each word was looked up in Mewaram's dictionary, in Thalho's first book and in Turner's *Comparative Dictionary*, by form and by meaning, and the loans in the dictionaries of Platts, McGregor and Steingass. 434 words have an entry of Turner's, and 194 are loans, most of them from Arabic and Persian. A `?` marks the 99 that are not certain. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it. It is empty for a loan whose source word Jambu does not have, since there is no link; the reason in the tenth column cites the dictionary. Names of fish, grasses and parts of a boat mostly have no origin.

```sh
make ingest SOURCE=20270101-thalho-lari
```
