# Kholosi: one list from seven sources

`../../20220913-kholosi.csv` holds one row for each word of Kholosi (the Indo-Aryan language of Kholos and Gotav in
southern Iran), whichever of the sources give it. Until December 2026 the same file had 1,135 rows, one for each line
of the dictionary and of its fieldwork files, so that a word stood there up to six times, and whole sentences and
endings stood among the words.

| Citation key | Source | What is in |
|---|---|---|
| `kholosi` | Arora and Etebari, *Kholosi Dictionary* (2021), and the fieldwork files behind it | all, except a text of 17 lines that has no translation |
| `living-kholosi2026` | Arora, *Kholosi Living Dictionary*, snapshot of 23 October 2026 | all 564 entries |
| `anonby2016kholosi` | Anonby and Mohebbi Bahmani 2016, the first description | the 77 words that others quote from it; the article was not at hand |
| `nourzaei2020iranica` | Nourzaei and others, "Kholosi", *Encyclopædia Iranica* | the 6 words that are new against the article of 2016 |
| `arora2021numerals` | Arora's numerals in Chan's *Numeral Systems of the World's Languages* | all 30 |
| `nourzaei2022kholosi` | Nourzaei, two glossed stories in the WOWA corpus | the words and forms that the others lack, and examples |
| `nourzaei2024kholosi` | Nourzaei, "Kholosi", in *Post-predicate elements in the Western Asian Transition Zone* | the words and forms that are not from the two stories |

The old package, [`kholosi_2021/`](../kholosi_2021/), stays: it has the files of the dictionary and shows how they
were read.

## Files

| File | |
|---|---|
| `words.csv` | the reviewed list: every word, its variants and the 221 Persian, Larestani, Arabic, English, Balochi and Turkish words that it was borrowed from. **Correct a word here.** |
| `sentences.csv` | the example sentences and the words under which they stand |
| `records.csv` | every record of every source and what became of it |
| `living-dictionary.csv` | the entries of the Living Dictionary; `export_snapshot.py` makes it from the public snapshot |
| `nourzaei-2022.csv`, `anonby-2016.csv`, `numerals-2021.csv` | the texts and tables of the smaller sources |
| `import_source.py` | writes the installed files: `--check` compares, `--install` writes the list, its examples and the redirects, `--link` writes the etymology sidecar |

`make ingest SOURCE=20220913-kholosi` runs `--install`. The importer stops if a record of a source is missing from
`records.csv` or counted twice, if a key, tag or citation is unknown, or if a word has two kinds of origin.
`Origin_By` says who names the origin: `kholosi` for the dictionary or its files, `Jambu` where Claude proposed it.
`Linked_To` holds links to words of other sources by their permanent ID. Run `--link` after a build that has given
new words their IDs. The build refuses a link to a word that has no origin itself.

## How the list was made

- **Main form.** The Living Dictionary's form and pronunciation, because it is the newest and has a pronunciation for
  nearly every word. Other forms of the same word are variants, with their own citations, unless they differ only in
  notation (ô for ā, sh for š, w for v).
- **Notation.** The spelling is that of the dictionary: č ǰ š x ġ đ, ʰ for aspiration, ṛ ṇ. The sound profile
  `conversion/kholosi-source.txt` turns it into the spelling of Jambu.
- **Speakers.** The Living Dictionary comes from one speaker, the fieldwork files from others, and Nourzaei's stories
  from two more. They are no dialects, so they are only named in the citations.
- **Endings** that the old list kept as rows now stand under the word that shows them. Suffixes that the sources list
  as entries stay.
- **Sentences** are examples under the words they show. Four sentences of the fieldwork have no translation in the
  source; the ones in square brackets are Claude's. In Nourzaei's translations the working notes were cut and
  misprints corrected; `nourzaei-2022.csv` has them as they are in the source.
- **Permanent addresses.** A row that was merged into another redirects to it (`../../../form_aliases/20261231-kholosi.csv`).

## Origins

Of the 657 words, 180 are linked to Turner's entry as the dictionary says and 73 as Claude proposes. 208 are loans,
most of them from Persian, 121 are made of other words, and 75 are open. 75 origins are marked `uncertain`. The
donor of a loan is a row of its own, unless Jambu has the word already with an origin (7 loans, `Linked_To`).

These are the least certain: *engelen* 'to go out' and *āngālen* 'to take off' (7478, 7484: the *ni-k* of Sindhi
*nikiraṇu*, *nikāraṇu* must have been turned round to *in-k*), *vezāren* 'to cultivate' (11383), *too* 'above' (1765),
*kām* 'thing, work' (2892), *mek-* (10157), *pʰan-* (9363), *ben* 'other' (6680), *keđa* (11225), *len* (11004),
*por-* 'to look for' (9078, whose *ph* has lost its breath), *sokkom* 'everything' and *sekmē* 'every' (made with *kām*), and
*pʰeč* 'tail' (the dictionary's 8151 *píccha-* or 8249 *púccha-*). *vazil* 'morning' follows the dictionary's own
comparison with Sindhi *vaḍo velo* 'early morning', literally 'the great time'.

Sindhi *ʄ*, which comes from an old *j* or *dy*, is *d* in Kholosi (a law proposed by Aryaman Arora): *dem* 'tongue',
*ad* 'today', *dātro* 'groom', *dānen* 'to know', *daroto* 'old'. Where Sindhi has a plain *j*, Kholosi has it too (*jo*
'who'). *sejen* 'to swell' is the one exception. So *jolo* 'spider' and *jiro* 'food', which the dictionary compares with
Sanskrit *jālá-* and *\*jīrayati*, are taken as loans from Persian *jūlāh* 'spider' and *jīra* 'daily allowance'.

An old *gh* became *x* at the beginning of a word: *xāz* 'grass' (4471), *xān* 'smell' (4531) and probably *xaten* 'to hit;
to emit' (4457). Like *bh* and *dh* (*pʰav* 'younger brother', *tʰiv* 'girl') it lost its voice, and *kh* is *x* in Kholosi.
It is *g* only in *gohro* 'horse' (4516), where the breath moved on to the *r*.

The notes and reasons cite these works:

- Baloch 1990: Nabi Bakhsh Khan Baloch, *Sindhī bolī ʾain adab jī tārīx* (History of the Sindhi language and literature),
  3rd ed., Jamshoro: Pakistan Study Centre, University of Sindh,
  [pp. 39–46](https://archive.org/details/san2020-95/page/n75/mode/1up). Baloch 2003: his *Jataki boli*, Hyderabad: Sindhi
  Language Authority ([scan](https://sindhilanguagelibrary.com/books/info/38?lang=sd)). Both are on Jatki, the speech of
  the Mir Jats in Sindh, which shares more with Kholosi than the other languages that were compared.
- Brohi 1992: Dad Muhammad Brohi, *Sibi ji boli*, Sindhi Language Authority
  ([scan](https://sindhilanguagelibrary.com/books/info/203?lang=sd)).
- Grierson 1919: George A. Grierson, *Linguistic Survey of India* VIII, 1, on Khetrani. Jukes 1900: Andrew Jukes,
  *Dictionary of the Jatki or Western Panjábi Language*. Singh 1895: Maya Singh, *The Panjabi Dictionary*.
- Kamioka and Yamada 1979: *Lārestāni Studies 1: Lari Basic Vocabulary* (Tokyo), in Jambu as `kamioka-yamada1979lari`.
- Mewaram 1910: Parmanand Mewaram, *A Sindhi–English Dictionary*
  ([DSAL](https://dsal.uchicago.edu/dictionaries/mewaram/)).
- Steingass 1892: Francis Steingass, *A Comprehensive Persian–English Dictionary*
  ([DSAL](https://dsal.uchicago.edu/dictionaries/steingass/)).

## Not in

The Persian words of Nourzaei's stories, names, endings, and forms that are inflected or unclear are listed in
`records.csv` with the result `left out` (609 records). The article of 2016, Nourzaei's article of 2023 and her chapter in *Language
Diversity in Iran* (2024) were not at hand; see [`WANTED_SOURCES.md`](../../../../../WANTED_SOURCES.md).
