# Grainger and Grainger 1980: a survey of the languages of Sindh

Peter J. Grainger and Nita C. Grainger, *A preliminary survey of the languages of Sind, Pakistan*, with a Data Supplement (typescript, August 1980). Scan: <https://archive.org/details/a-preliminary-survey-of-the-languages-of-sind-pakistan>, 140 PDF pages; the supplement is on pp. 57–140.

Section A of the supplement asks 122 questions for everyday words in 22 lists. It was typed from the page images into `words.tsv` and compared with them a second time letter by letter. The scan and the survey's text are not in this repository.

| Cells | |
|---|---:|
| with an answer | 2,681 |
| of the Urdu list, a control | 122 |
| without a word (“?” or a remark) | 1 |
| installed | 2,558 |
| **Rows** | **2,350** |

There are fewer rows than cells because a word that several places of a language share is one row with all their dialect tags.

## The lists

| List | Language | Where the speakers were met |
|---|---|---|
| 1 | Urdu | not installed |
| 2 | Sindhi | Hyderabad, checked by a student from Dadu; after `/` a Hindu speaker from Shikarpur |
| 3 | Siraiki | Chang, near Shikarpur |
| 4 | Dhatki (`thar`) | Chache ji Veri, near Mithi |
| 5 | Dhatki (`thar`) | near Mirpur Khas, from Kariya, Jodhpur |
| 6 | Marwari of the Meghwar | Phuladiyon, Sanghar; from Jaisalmer |
| 7 | Marwari of the Bhil | near Mirpur Khas |
| 8 | Marwari of the Bhil | Shikarpur, from Jodhpur |
| 9 | Gujarati | Hyderabad |
| 10 | Kachi Koli | Navazabad Farm, Hyderabad |
| 11 | Parkari Koli | Nagar Parkar |
| 12 | Parkari Koli | Kunri; after `/` Mirpur Khas |
| 13 | Wadiyara Koli | Rattnabad, Mirpur Khas |
| 14 | Tharadari Koli, filed under Wadiyara Koli | Jindal Shah, Umarkot |
| 15, 16, 17 | Odki | Dadu; Shikarpur; Pithoro |
| 18 | Bagri | Shikarpur |
| 19 | Vaghri | near Tando Adam |
| 20 | Sansi | Haji Gul Mohammed, near Shikarpur |
| 21 | Balochi (Makrani) | Kunri |
| 22 | Brahui | Shikarpur, from Noshke |

The words of the unwritten languages were asked in Sindhi or Urdu, with gestures, so a list can hold a Sindhi word where the language has another one. The survey rates the accuracy of its lists on a scale from 1 (poor) to 5 (excellent); the lowest got 2 or 3. The coordinates in `cldf/dialects.csv` are those of the towns, not of the settlements.

## Transcription

The survey writes IPA with `ʌ ɪ ʊ` for the short vowels and `a i u` for the long ones, and marks length with a colon only in Balochi and Brahui. The two profiles `grainger-sind` and `grainger-sind-length` follow this. The printed form stays in `Original`.

The survey says that its `ɗ` in lists 5 to 8 is probably the retroflex `ᶑ`. It stays `ɗ` here.

## What is done with the answers

- Item 56 is headed “sand”, like item 55. All its answers are words for stone, so its gloss is “stone”.
- Verbs were asked as “he drinks”. The row has the main verb, the gloss “to drink” and the whole answer in its note. In Siraiki and Sansi the main verb is a participle.
- `/` separates the two places of lists 2 and 12, elsewhere two pronunciations. Second pronunciations and forms with a sound that can drop (`[ ]`) are variants.
- For “we” the survey asked for a word with and one without the hearer. In four lists it doubts which of the two words is which, and their notes say so.
- A meaning that the survey doubts has the tag `uncertain`.

The survey remarks on some questions (pp. 18–19): “hair” was asked by pointing to the head, so some answers begin with a word for head; answers to “woman” can mean “wife” and those to “baby” “child”; *dhur* under “sand” is probably fine dust; *ugh-* under “to stand” is probably “to get up”; “and” was very hard to ask for.

Sections B to H (phrases and sentences) are not installed.

`links.csv` holds the origins: for an inherited word the entry of Turner's *Comparative Dictionary*, in Brahui that of the *Dravidian Etymological Dictionary* (`d…`) and in Balochi that of Cheung's *Etymological Dictionary of the Iranian Verb*; for a loan the lender.

```sh
make ingest SOURCE=20261231-grainger-sind
```
