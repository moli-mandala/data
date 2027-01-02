# Swadesh Word List of the IAL Trust

IAL Trust, Karachi, *Swadesh Word List*, <https://www.ialtrust.org/swadeshlanguagelist/>, read on 2026-12-31: a table of 207 English words in several languages of Pakistan, each in its own script and in phonetic letters. The page calls itself “very much a work-in-progress” and gives no guarantee that wrong entries have not crept in. It names no speakers, places or dates, and no licence; only words and meanings are kept here.

| Column of the page | Language in Jambu | Answers | Rows |
|---|---|---:|---:|
| Balochi Southern | Balochi, dialect Southern Balochi | 205 | 219 |
| Punjabi | Punjabi | 207 | 252 |
| Saraiki | Siraiki | 200 | 234 |
| Marwari Northern | Marwari, dialect Northern Marwari (Pakistan) | 207 | 270 |
| Sindhi | Sindhi | 207 | 232 |
| Dhatki | Dhatki | 204 | 288 |
| Kachhi Koli | Kachi Koli | 207 | 247 |
| Marwari Southern | Marwari, dialect Southern Marwari (Pakistan) | 207 | 256 |
| Oadki | Odki | 207 | 245 |
| Parkari | Parkari Koli | 206 | 251 |
| Thradri Koli | Wadiyara Koli, dialect Tharadari Koli | 207 | 233 |
| Aer | Aer | 85 | 93 |
| **All** | | **2,349** | **2,820** |

Not installed: the columns for English and Urdu, Hazaragi with its 21 words, and 135 questions without an answer, 122 of them in Aer.

`words.tsv` has the columns as they stand on the page. `readings.tsv` has the 413 cells that are not read straight from it, with a remark where the reading is a choice: all of Kachi Koli, the second half of Siraiki, and 110 others.

## Letters and phonetic spelling

The letters and the phonetic spelling come from two hands, so each checks the other. Apart from the cells in `readings.tsv` the consonants and the nasal vowels of the two agree.

- **Slips.** Where one of the two has a slip, the other decides: *ḍ* typed as dental `ɗ`, *ṇ* as `n`, a word for ‘to do’ beside the letters for ‘to rot’. The remark says so in 17 cells.
- **Two different words.** In a few cells the letters hold one word and the phonetic spelling another (Balochi ‘root’: *rūtag* and *jaṛ*). Both are installed.
- **Words in letters only.** They are transliterated. An unwritten short vowel is read *a*, and the other short vowels only where a sign gives them. This holds for Siraiki from no. 121 on and for all of Kachi Koli. Kachi Koli was compared with the list in the survey of 1980 (`grainger1980sind`) and with the Tharadari and Parkari columns; its و is read *o*, وُ *u*, and its infinitives end in *-vũ*.
- **Question marks.** Six cells have “؟؟” beside the answer; the note repeats that.
- **Two answers in the wrong column.** Nos. 123 ‘to tell a lie’ and 130 of Parkari stand in the column of Dhatki.
- **Aer** has phonetic spelling only. Twelve verbs are given in a sentence, such as `u kʰɑt̪o hoɛ` ‘he is eating’; the participle is installed and the sentence stands in the note. Small rings below and above vowels are not explained on the page and stand only in `Phonemic`.

The profile `ial-swadesh` turns the phonetic spelling into Jambu's letters. `ɑ i u` are the long vowels and `ə ɪ ʊ` the short ones, so a length mark on `ə` (three words) has no meaning and is left out. `x` in the two Marwari columns is the sound that stands there for an old *s*. Some columns do not show what they do not write: Punjabi has no breath in *bh dh gh* (*ɡoɽɑ* ‘horse’), because the language has a tone instead.

## Regions

The page says nothing about places. “Northern” and “Southern” Marwari are the two kinds that Ethnologue names in Pakistan: the northern one in the south of Punjab and the north of Sindh, the southern one between Tando Muhammad Khan and Nawabshah. Their coordinates, and those of Southern Balochi and Aer, are representative points.

## Origins

`links.csv` holds them: the entry of Turner's *Comparative Dictionary* with the word that shows the link, or the lender and the reason for a loan. Of the 2,820 rows 2,056 are inherited, 400 are loans, 38 are second forms and 326 stay open; 65 links are marked uncertain.

```sh
make ingest SOURCE=20270101-ial-swadesh
```
