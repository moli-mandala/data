# SIL's word lists of seven languages of Nepal in the report on tones (Hale and Pike 1970)

Hale, Austin, and Kenneth L. Pike (eds.). 1970. *Tone Systems of Tibeto-Burman Languages of Nepal*, Part II:
*Lexical Lists and Comparative Studies*. Occasional Papers of the Wolfenden Society on Tibeto-Burman
Linguistics III, edited by F. K. Lehman. Urbana: Department of Linguistics, University of Illinois. Final report
of a contract of the US Office of Education with the Summer Institute of Linguistics, ERIC ED 046 002.
[Scan](https://archive.org/details/micro_IA41153125_0127)

Pages 27 to 130 list words of seven languages for the same 1,007 English headings, in fourteen sections: a
Swadesh list of 100 words, then body parts, animals, plants and so on. Before them stand three papers of
comparison, by Pittman, Jessie Glover and Warren Glover (pp. 1–26). Jambu uses the lists as a source for research.
The scan is not in this repository.

| List | Jambu's language and village | By | Words | In the book of 1973 too | Rows here |
|---|---|---|---|---|---|
| Gurung | Gurung, Ghachok | Glover | 1,008 | 737 | 271 |
| Tamang | Western Tamang, Sahugaon | Taylor and Everitt | 857 | | 856 |
| Thakali | Thakali, Tukche | Hari | 1,026 | 895 | 131 |
| Chepang | Chepang, Maiserang | Caughley | 568 | 240 | 327 |
| Newari | Newar, Kathmandu | Hale | 1,090 | 252 | 838 |
| Sunwar | Sunwar, Sabra | Bieri and Schulze | 874 | 75 | 799 |
| Sherpa | Solu-Khumbu Sherpa, around Phaphlu | Schoettelndreyer | 859 | 492 | 366 |

The report names no villages. The linguists are those of SIL's book of 1973, and the two speakers that the report
names, Deu Bahadur Gurung and Karna Bahadur Tamang, are the same too, so the villages are taken from that book.

## Words that the book of 1973 has too

The same linguists gave a longer list to the [book of 1973](../hale_1973/README.md) three years later. 2,691
words of the report are the same there: they stand under the same heading, and both spellings come out alike in
Jambu's. They get no second row. The row of the book cites both works, and its origin stands in the book's
package. The importer of `hale_1973` reads `words.csv` for that, so it has to run again when this table changes.

All other words have their own row, also where they differ from the book's word only in a vowel or a tone. The two
works write the tones of Tamang in different ways, so no Tamang word counts as the same. The Sunwar and Newari
lists were spelled in another way by 1973, and only few of their words come out alike.

## The tables

- `cells.csv`: the lists as printed, a line for each heading and a column for each language. Three more lines hold
  the last words of lists that run past the last heading.
- `words.csv`: 6,282 words, with page, spelling, meaning, word class and remarks. Meanings and word classes are
  worded as in the book of 1973 where it has the heading. 42 verbs and nouns of the Tamang and Sunwar
  Swadesh lists are printed with the word for 'he' or 'that' before them, which is taken off.
- `left_out.csv`: one word, the Sunwar for 'cat', typed a second time beside "whiskers".
- `links.csv`: the origins.
- `old-forms.csv`: 140 old forms that Pittman and Glover propose for Tamang, Gurung and Thakali (pp. 14–22).
  They are not in the source file.
- `audit.csv`: a line for each word, with what became of it.

The lists were read from the page images. The machine reading that comes with the scan then served as a check: of
6,994 pieces of text 4,818 were the same at once and 1,279 more agreed when looked for one by one. The other 897
were gone through, and one reading turned out to be wrong. After that, the words that are close to the book's word
under the same heading, but not the same, were gone through too, and some 125 lines of the book were looked up in its
page images.

Seven words are misprinted, such as Chepang `krul` for `krut` 'arm', and are corrected with a remark. Two that may
be misprints are kept with a remark: Sunwar `daha` 'seed' and Newari `ghait` 'burning place'. Six words are hard
to read in the scan, and their remarks say so.

Some lists run one line off for a stretch. There the remark names the heading beside which the word is printed:

| | From | Words |
|---|---|---|
| Sunwar, Animals | "rat" (50) to the end | 47 |
| Thakali, Food and Clothing | "corn flour" (25) to the end | 37 |
| Thakali, Role and Social Structure | "blacksmith" (63) to the end | 12 |
| Tamang, Plants | "pumpkin" (52) and "gourd" (53) | 2 |
| Thakali, Attributes of space | the last | 1 |

## Spelling

`Form` keeps the spelling of the report. Each linguist has their own, and a table for each in `conversion/`
(`pike-gurung.txt` and so on) turns it into Jambu's. They explain it in Part II, pp. 9–13 (Gurung, Tamang and
Thakali), Part III, pp. 132–134 (Gurung), 164 (Tamang) and 292–294 (Thakali), and Part IV, pp. 128 (Chepang) and
135–151 (Newari). For Sunwar, Part IV only names a separate phonemic summary (p. 293), which was not at hand, and
for Sherpa no key was found. The Sherpa signs answer to those of 1973, which are explained there.

| In the report | In Jambu |
|---|---|
| the low vowel: `a` in Gurung, Tamang and Sunwar, `aa` in Thakali, Chepang and Sherpa, `a:` in Newari | `ā` |
| the mid central vowel: `a` in Thakali, Chepang, Sherpa and Newari, `a:` in Sunwar | `a` |
| a long vowel: written twice, `aa` `ee` `ii`; in Newari `yy` and `ww` for i and u | `āː` (Newari also `aː`), `ē`, `ī` |
| `h` after a vowel in Gurung, Tamang and Thakali: breathy or lax voice | `a̤` |
| a nasal vowel: a capital letter in Gurung, `;` after it in Sunwar, `n'`, `n:` or `n,` after it in Newari, `N` in Sherpa | `ã` |
| `q` after a vowel in Gurung: the accent of the syllable | `á` |
| the end of a word in Tamang: `q`, `g`, `'`, and with a colon `:q`, `:g`, `:'` | `˥`, `˧`, `˩`, `˥˩`, `˧˩`, `˩˩` |
| `q` at the end of a word in Sherpa | `˥` |
| `'` before a word or its part in Thakali, Sherpa, Sunwar and Newari | `ˈ` |
| `"` before a word in Sunwar | `ˈˈ` |
| `=` before a word in Sunwar | not written |
| `T`, `D` | `ṭ`, `ḍ` |
| `L`, `R` in Thakali | `ɬ`, `r̥` |
| `ts`, `dz` or `z`, `sh` in Sunwar | `c`, `j`, `ś` |
| `ts`, `tsh`, `dz`, `z`, `ae`, `ao` in Sherpa | `ʦ`, `ʦʰ`, `ʣ`, `ś`, `ɛ`, `ɔ` |
| `y`, `w` as vowels in Newari, `ay'`, `ay:` | `i`, `u`, `ɛ̄`, `ǣ` |
| `?` and the point between syllables in Chepang | `ʔ`, not written |

In Tamang `g` after a vowel or a consonant is the sign of the middle tone. Where `ng` is one sound, most places
have a line under it. Five words are without the line and end in `n` with the sign of the tone, such as
`bhaasang` 'speech' from Nepali *bhāṣaṇ*; the table has a rule for each of them.

Nothing in the report explains the three signs before Sunwar words, but their places do in part. `'` stands before
a short vowel or a diphthong (381 of 385 times), `"` and `=` before a long vowel or a diphthong (125 of 127 and 45 of
47 times). Where the book of 1973 has the same word, it writes its `'`, a high pitch, in half of the words with `'`, in
15 of 36 with `"`, in none of seven with `=` and in 7 of 191 with no sign. So `'` and `"` look like the high pitch of short
and long syllables, and `=` like the low pitch of long ones.

## Origins

`links.csv` has 1,056 of the 3,588 words: 817 are loans, and 239 are made of a loan and a native word. Nearly all
come from Nepali and lead to the word in Turner's Nepali dictionary of 1931, or in the list of 1973 where Turner
lacks it. What counts as borrowed and what as made of both is told in the README of the book of 1973. 112 origins are
marked as uncertain. Eight loans whose source word Jambu does not have carry the mark alone.

| | Rows | Loans | Made with a loan |
|---|---|---|---|
| Gurung | 271 | 86 | 37 |
| Sunwar | 799 | 233 | 48 |
| Newari | 838 | 218 | 76 |
| Tamang | 856 | 191 | 48 |
| Thakali | 131 | 30 | 12 |
| Chepang | 327 | 44 | 14 |
| Sherpa | 366 | 15 | 4 |

48 of the Newari loans are old ones from Middle Indo-Aryan that did not come through Nepali, such as `sykha` 'chain'
from *śr̥ṅkhala* and `wa:` 'fence' from *vāṭa*. They lead to Turner's entry itself.

The report marks 224 words as Nepali, seven as English and one as Tibetan, and 142 of these 232 stand in the book of
1973 too. Eight of the words marked as Nepali have no origin here, because no Nepali word was found for them:
Chepang `dhar.kun` 'post', `blaang` 'door' and `saay?` 'bead', Thakali `syaangi` 'knife', `pahp` 'injury' and `chal`
'paint', and Sherpa `kazye` 'loud' and 'high pitch', which looks like Tibetan *skad che* 'a loud voice'. In
[Caughley's dictionary of 2000](../caughley_2000/README.md) `blaŋh` 'plank, door' and `sayʔ` 'seed, bead' are native Chepang words.

The origins were worked out by Claude Opus 5.6. 629 were read and decided one by one. The other 427 words stand
beside nearly the same word with the same meaning in the book of 1973, and have its origin, except for 17 where
another one fits better.

## Running it

```
uv run python data/other/forms/raw_data/pike_1970/import_source.py --install
uv run python data/other/forms/raw_data/hale_1973/import_source.py --install
```

They need no scan. `sample.csv` holds 49 rows, seven of each language, drawn with the seed 1970. All were
compared with the page images on 2 January 2027, the word and the heading, and agree with them.
