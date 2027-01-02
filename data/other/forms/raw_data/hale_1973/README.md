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
  and 210 words that the book gives twice with the same meaning are one row that cites both places.
- `left_out.csv`: 13 places that give no word: eight where the word of the neighbouring language was typed
  again by mistake (the Khaling "āsik bi-ne" under Sunwar), two words with a letter lost in the film, one
  with an x for another letter, and two that are no words.
- `audit.csv`: a line for each word, with what became of it.

The lists were read from the page images. A machine reading of the same pages then served as a check, and
every difference was looked up again. A third comparison was made with the copy that STEDT typed from the
same book ([Lexibank](https://doi.org/10.5281/zenodo.13143140), 10,933 records). That copy has only about
half of the words, writes the Newari verbs as infinitives and has an error in about every fiftieth word, so
nothing was taken from it.

What looks like a slip of the book was kept as printed: Gurung `āhrobāq` 'count', Tamang `unppā`, Gurung
`mik` for `mih` 'eye', Nepali `khet` for khel 'play'. The Nepali list often mixes up gh and dh, and bh and m
(`argha candra` 'half moon' for ardha, `bhut` 'heart' for muṭu). "In this edition we lack the verbs of
Kaike, Jirel, and Sherpa" (p. 1).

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

**Nepali.** 1,970 of 2,138 words: 1,018 come down from an entry in Turner's *Comparative Dictionary of the
Indo-Aryan Languages*, mostly by way of the same word in his Nepali dictionary of 1931; 320 are loans, as
Turner marks them; 632 are phrases or are formed from other words. 168 fit nothing so far.

**The other twelve.** 2,857 words are loans, nearly all from Nepali, and 513 are made of a Nepali and a
native word. Each leads to the Nepali word in Turner's dictionary, or in this book where Turner lacks it.
Only four of them are marked as Nepali by the book. They were found in two passes: every word was compared
with the Nepali word under the same heading, and every word still open with all Nepali words of a similar
meaning in Turner. Each proposal was read and decided one by one.

The share of loans differs much: about a quarter of the words in Magar and Gurung (23 and 22%), a seventh to
a fifth in Jirel, Sunwar, Khaling, Kaike, Newari and Kham, a tenth in Tamang and Thakali, and one in
twenty-five in Chepang and Sherpa.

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

Newari also has old loans from Middle Indo-Aryan that did not come through Nepali. Many have `l` for an old
t or ṭ that stood between vowels: `gha(l)` 'jar' from ghaṭa, `ghā(l)` 'wound' from ghāta, `wā(l)` 'fence'
from vāṭa. 28 of them are linked with Turner's entry.

Words that only resemble Nepali ones were left without a link: words for 'mother' and 'father', words that
imitate a sound, and words that Nepali may have taken from its neighbours, such as Newari `jhyā(l)` 'window'
and `ka:si` 'flat roof'.

The origins were worked out by Claude Opus 5.6.

## Running it

```
uv run python data/other/forms/raw_data/hale_1973/import_source.py --install
```

It needs no scan. `sample.csv` holds 65 rows, five of each language, drawn with the seed 1973.
