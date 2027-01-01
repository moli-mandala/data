# Neela 1977: the Halai Bhatia dialect of Kachchhi

Neela J., *Descriptive analysis of Halai Bhatia (a sub-dialect of Kacchi)*, PhD thesis, University of Bombay, 1977 (supervisor S. N. Gajendragadkar). Scan: <https://archive.org/details/20240512_20240512_1426> (also Shodhganga 10603/532178). PDF page = printed page + 1. The dialect is that of the Halai Bhatia community of Jamnagar in Gujarat.

`words.tsv` has the word list, pp. 312–434, typed from the page images: 3,118 entries. The columns up to `Remark` are as printed, except that misprints are corrected and named in `Remark` (the typescript has “feather” for *father*). The columns after it say how an entry is read. `grammar.tsv` has pronouns, postpositions and forms of “to be” from the chapters on grammar, pp. 261–300.

| Entries of the word list | |
|---|---:|
| printed | 3,118 |
| left out: the bare stem of a verb whose infinitive has an entry too | 388 |
| left out: names of people, gods and places | 8 |
| read | 2,722 |

- An entry such as *selo* “easy/silk sari” has two words of one form. They are two rows.
- The thesis has 111 phrases (pp. 435–440) and 1,281 sentences (pp. 441–495). They are not installed. The sentences settled two places where the tables contradict themselves; the notes name them (*ə̃yyã* “I am”).
- The scan is a typescript with signs added by hand. Every meaning was compared with the text layer of the scan, and the alphabetical order of the list was tested to find misread letters.

## Transcription

The profile is `neela-halai`. `ə` is short a and `a` is long ā. `i` and `u` stand for the old short and long vowels alike, so a short `i` in these words is no evidence of a short vowel. `ɨ` is a short central vowel where other Kachchhi has i, and `u̇` the same for u, which is rare.

The thesis hears the implosives ɓ and ᶑ “sometimes” and does not write them. `ṛ r ḷ` become `y` before a nasal and `ṛ` (*kər-* “do”, *kəyṇũ* “to do”).

This dialect has taken in many Gujarati words, and through them many learned Sanskrit and English ones. A word that it shares with Gujarati says little about Kachchhi. Where the sounds show it (*ḷ* for the *r* or *ṛ* of Kachchhi, a voiceless stop after a nasal), the word is marked as a loan from Gujarati.

`links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20261231-neela-halai
```
