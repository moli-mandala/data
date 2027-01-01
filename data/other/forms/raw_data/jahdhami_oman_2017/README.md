# Al Jahdhami 2017: the rest of the Zadjali list

Said Al Jahdhami, “Zadjali: The Dying Language”, *International Journal of Language and Linguistics* 4(3), 2017, pp. 49–54, <https://ijllnet.thebrpi.org/journals/Vol_4_No_3_September_2017/6.pdf>. Zadjali is the Jadgali of Oman.

The article has the 100-word list of Swadesh in Zadjali, Balochi and Sindhi as spoken in Muscat (table 1, pp. 51–53). Jambu's older file `20220913-zadjali.csv` has 65 rows from it, all of them words with a known origin at the time. This package has the whole Zadjali column in `words.tsv` and installs the 34 words that were missing, among them “tongue”, “who”, “what” and “this”. The older file is not changed. *sʊmmesʊ* stands in the article twice, for “sleep” and “lie (down)”, and has one row there.

The Balochi and the Sindhi column are not installed. Several of the Sindhi answers are other words than the ones asked for (*lakin* “but” for “round”, *bɔ:n* for “bone”).

The new rows use the key `zadjali` like the older ones and cite the page. They follow the profile `jahdhami-oman`. The older rows were converted by hand and write ē where the article has *e*; the new ones write e, because the article marks no length there.

Zadjali has taken many words from Balochi, and most of the missing words are such loans. `links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20261231-jahdhami-oman
```
