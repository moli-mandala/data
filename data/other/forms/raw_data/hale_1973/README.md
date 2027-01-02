# SIL's word lists of thirteen languages of Nepal (Hale 1973)

Hale, Austin (ed.). 1973. *Clause, Sentence, and Discourse Patterns in Selected Languages of Nepal*,
Part IV: *Word Lists*. Norman: Summer Institute of Linguistics of the University of Oklahoma; printed by
University Press, Tribhuvan University, Kathmandu. SIL Publications in Linguistics and Related Fields 40.
314 pp. ISBN 0-88312-046-1.
[SIL's record](https://www.sil.org/resources/archives/8633) ·
[scan](https://archive.org/details/micro_IA41153137_0731)

The book gives the words of thirteen languages for the same 1,820 English headings, in sections by
subject (I is a modified Swadesh list, pp. 46–59; II to XIII follow, pp. 60–312). Jambu uses it as a
source for research, under the same terms as SIL's other word lists. The scan is not in this repository.

| List | Jambu's language and village | By (p. 1) |
|---|---|---|
| Nepali | Nepali; after Bandhu, Dahal, Holzhausen and Hale 1971, no dialect named | Chudamani Bandhu, Maria Hari |
| Gurung | Gurung, Ghachok | Deu Bahadur Gurung, Warren and Jessie Glover |
| Tamang | Western Tamang, Sahugaon | Karna Bahadur Tamang, Doreen Taylor, Fay Everitt |
| Thakali | Thakali, Tukche | Narendra Garchan, Nila Gauchan, Maria Hari |
| Magar | Eastern Magar, Yanchok, with some words of Arakhala | Krishna Bahadur Thapa Magar, Gary and Barbara Shepherd |
| Kham | Parbate Kham, Taka and Sera | Hasta Ram Buhda, David and Nancy Watters |
| Kaike | Kaike, "a village in Dolpa District" | Tagla Tsering Buhda, James F. Fisher |
| Jirel | Jirel, Jiri | Olak Bahadur Jirel, Esther Strahm, Anita Maibaum |
| Sherpa | Solu-Khumbu Sherpa, around Phaphlu | Ang Nyima Lama, Burkhard and Heiderose Schoettelndreyer |
| Sunwar | Sunwar, Sabra | Gyen Singh Sunwar, Dora Bieri, Marlene Schulze |
| Khaling | Khaling, Khastap | Sapta Man Khaling, Sueyoshi and Ingrid Toba |
| Newari | Newar, Kathmandu | Thakurlal Manandhar, Margrit and Austin Hale |
| Chepang | Chepang, Maiserang | Bhobikan Chepang, Ross and Kathleen Caughley |

The book calls its Magar just Magar. Glottolog and SIL's own bibliography count the Shepherds' work as
Eastern Magar, and so does Jambu. Words of Arakhala were put in where Yanchok had only the Nepali word
(p. 18), and the book does not say which ones they are.

## The tables

- `cells.csv`: the lists as printed, a line for each heading and a column for each language. Two signs
  could not be typed as they stand: `~` is the book's tick below a nasal vowel, `+` after a vowel of
  Kaike its plus sign below.
- `notes.csv`: the 926 footnotes, and the words that carry the number of each. Some 46 of them have no
  mark in the lists.
- `words.csv`: 21,580 words, with page, spelling, meaning, word class and remarks. Three things are the
  importer's work and not the book's: a meaning takes in what the footnote says of it ("wear out" for
  matter and for hardware); `noun` and `verb` come from the sections, which the book divides in this way;
  and 211 words that the book gives twice with the same meaning are one row that cites both places.
- `left_out.csv`: 13 places that give no word: eight where the word of the neighbouring language was typed
  again by mistake (the Khaling "āsik bi-ne" under Sunwar), two words with a letter lost in the film, one
  with an x for another letter, and two that are no words.
- `audit.csv`: a line for each word, with what became of it.

The lists were read from the page images. A machine reading of the same pages then served as a check, and
every difference was looked up again. A third comparison was made with the copy that STEDT typed from the
same book ([Lexibank](https://doi.org/10.5281/zenodo.13143140), 10,933 records). That copy has only about
half of the words, writes the Newari verbs as infinitives and has an error in about every fiftieth word, so
nothing was taken from it.

What looks like a slip of the book was kept as printed where nothing but the look of the word shows it: Gurung
`āhrobāq` 'count', Tamang `unppā`, Nepali `khet` for khel 'play'. Under 'buffalo calf' the Magar list has its word
for 'hoof'. The Nepali list often mixes up gh and dh, and bh and m (`argha candra` 'half moon' for ardha, `bhut`
'heart' for muṭu). "In this edition we lack the verbs of Kaike, Jirel, and Sherpa" (p. 1).

## Corrections after the report of 1970

Earlier and shorter lists of seven of these languages, by the same linguists, stand in SIL's report on tones of
1970 ([its package](../pike_1970/README.md)). 2,686 words are the same in both and cite both. A comparison
in January 2027 also showed slips of this book. They are mended in `words.csv`, with a remark that tells what is
printed; `cells.csv` keeps the print.

- 24 misprints, such as Gurung `reql phuqbā:` for `teql phuqbā:` 'greasy', Chepang `?i?` for `ti?` 'rain' and Sherpa
  `hyaksang` for `kyaksang` 'rectum'.
- The ticks of `č`, `čh` and `ǰ` were put in by hand and are often missing in the Sherpa list: 42 words have theirs
  from the report. 114 Sherpa words still have a plain `c`, `ch` or `j`. The report confirms 82 of them and lacks the
  others. The Jirel list may have the same gaps, and nothing checks it.
- The Thakali words of VII.A.21–29 stand one line off: `suti` 'cotton' is printed beside "thread", and `Rup` 'thread'
  beside "needle". The slip is older than the book. The report has a heading "blanket" before "cloth", and its
  Thakali list, which runs one line off from "corn flour" on, has `kampel` 'blanket' beside "cloth". The book dropped the
  heading and kept the word where it stood.
- The Tamang words `'cākku` and `'churā` 'knife' are printed beside "kodali", a hoe, the next heading.
- 19 Tamang verbs of list I have `the` before them, which means 'he' (XIII.B.12) and is no part of the verb.

## Spelling

All lists write `ā` for the low vowel and `a` for the mid central one, so the macron is no mark of length.
`T` and `D` are retroflex, and a tick below a vowel makes it nasal. `Form` keeps this spelling. A table for
each language in `conversion/` (`hale-gurung.txt` and so on) turns it into Jambu's:

| In the book | In Jambu |
|---|---|
| `:` length | a macron on e, i, o and u (`ē`), but `aː` and `āː` |
| `h` after a vowel in Gurung, Tamang, Thakali and Kham: breathy or lax voice | `a̤` |
| `q` after a vowel in Gurung: the accent of the syllable | `á` |
| `q` at the end of a word in Jirel and Sherpa: high pitch (tone 1) | `˥` |
| `'` before a word or its part: falling pitch in Tamang, moving pitch in Thakali, the first pitch pattern in Kham, pitch that does not fall in Jirel, rising pitch in Sherpa, high pitch in Sunwar and Khaling | `ˈ` |
| `c`, `ch`, `j` in Jirel and Sherpa, beside the palatal `cy`, `č` and so on | `ʦ`, `ʦʰ`, `ʣ` |
| plus sign below a vowel of Kaike: only one of the two spellings of the original list, Roman and Devanagari, has an h or visarga there | `a(h)` |
| `+` after a part of a word in Jirel: its pitch is changed by an ending that is not spoken | `-` |
| `ū`, `ō`, `āe` in Khaling: front vowels | `ü`, `ö`, `æ` |
| `ae`, `āe` in Newari | `ɛ̄`, `ǣ` |
| `?` in Chepang | `ʔ` |

Verbs stand in the form that the book gives (p. 32): mostly the infinitive, but the gerundive in Gurung
(`-bā`), the present in Tamang (`-pā`) and the past in Newari (`-a`, `-la`, `-ta`). Newari nouns whose
last consonant shows only before an ending have it in brackets, `la(kh)` 'water'. A consonant in brackets
after a Tamang verb stands in the notes.

## Origins

`links.csv` holds them, with the word of a dictionary that shows each one and who says so.

**Nepali.** 2,013 of 2,138 words: 1,024 come down from an entry in Turner's *Comparative Dictionary of the
Indo-Aryan Languages*, mostly by way of the same word in his Nepali dictionary of 1931, and four belong to
Jambu's own cognate sets; 326 are loans, as Turner or the comparison with other languages shows them; 659 are
phrases or are formed from other words. 125 fit nothing so far.

**The other twelve.** 3,669 words are loans, nearly all from Nepali, and 937 are made of a Nepali and a
native word. Each leads to the Nepali word in Turner's dictionary, or in this book where Turner lacks it. A few
lead to Platts's Urdu dictionary or to an English word, and 14 loans whose source word stands in none of these
have only the mark. The book itself marks four words as Nepali, and the report of 1970 marks 135 of the words that
both have.

| | Words | Loans | Made with a Nepali word |
|---|---|---|---|
| Magar | 1,759 | 551 (31%) | 173 |
| Gurung | 1,978 | 540 (27%) | 170 |
| Sunwar | 1,626 | 397 (24%) | 73 |
| Jirel | 1,050 | 239 (23%) | 49 |
| Khaling | 1,814 | 370 (20%) | 55 |
| Kham | 1,971 | 389 (20%) | 83 |
| Newari | 2,024 | 401 (20%) | 120 |
| Kaike | 850 | 164 (19%) | 15 |
| Tamang | 1,818 | 265 (15%) | 92 |
| Thakali | 1,806 | 213 (12%) | 60 |
| Chepang | 1,596 | 101 (6%) | 43 |
| Sherpa | 939 | 39 (4%) | 4 |

A comparison with the Nepali word under the same heading finds fewer than two thirds of them. Every word still
open was therefore also compared with all Nepali words of a similar meaning in Turner, with the loans that the
other languages have under the heading, and with the endings that loan verbs take, and in the end all 14,958
open words were read once more. Each proposal was read and decided one by one.

A verb taken from Nepali shows by its ending or by a light verb after it, and such words count as borrowed
as a whole:

| | |
|---|---|
| Gurung | `-di-` before the ending, or `lābā` 'do', `tābāq` 'become' |
| Tamang | `-ti-`, or `lā-pā`, `tā-pā`, `sehng-pā` |
| Thakali | the verb in `-w`, with `'la-la` 'do' or `'ta-la` 'become' |
| Magar | `-Di-`, `-Dis-`, or `jāT-ke`, `chān-ke` |
| Kham | `-i-`, `-ay-`, or `jay-nyā`, `dā-nyā`, `tā-nyā` |
| Sunwar | `-e-`, or `'pā-cā`, `'pāyk-cā`, `dum-cā` |
| Khaling | `-ey` with `mū-ne` 'do' or `'chu-ne` 'become' |
| Newari | `-ae` with `yāta` 'do' or `jula` 'become' |
| Chepang | `-ā.sā`, or `jāngh.sā` |
| Jirel | `khit-` 'do' |

They do so also where the language's own "not" stands before that verb, as in Magar `yāt ma-jāT-ke`
'careless', literally 'not remembering'. Newari nouns with `-mha` 'person' count as borrowed too, such as
`alsi-mha` 'lazy'. A Nepali word with another verb of the language, such as 'give', 'take' or 'strike', is made
of both.

Newari also has old loans from Middle Indo-Aryan that did not come through Nepali. Many have `l` for an old
t or ṭ that stood between vowels: `gha(l)` 'jar' from ghaṭa, `ghā(l)` 'wound' from ghāta, `wā(l)` 'fence'
from vāṭa; and an old s between vowels shows in the stem: `ghāa̩`, `ghās-` 'grass' from ghāsa. 67 of them are
linked with Turner's entry itself.

Words that only resemble Nepali ones were left without a link: words for 'mother' and 'father', words that
imitate a sound, and words that Nepali may have taken from its neighbours, such as Newari `jhyā(l)` 'window'
and `ka:si` 'flat roof'.

The Chepang words were compared once more with [Caughley's dictionary of 2000](../caughley_2000/README.md). Seven more
loans come from there, such as `gode?` 'heel' from Nepali *goṛo* 'foot'. Five words that had seemed borrowed are native
there: `hāl.kāy.sā` 'to insult' is `hal-` 'evil, especially of speech' with `kay-` 'to quarrel'.

The origins were worked out by Claude Opus 5.6.

## Running it

```
uv run python data/other/forms/raw_data/hale_1973/import_source.py --install
```

It needs no scan. `sample.csv` holds 65 rows, five of each language, drawn with the seed 1973. All were
compared with the page images in January 2027 and agree with them.
