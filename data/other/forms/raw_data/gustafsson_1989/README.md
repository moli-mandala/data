# Gustafsson's Adiwasi Oriya–Telugu–English dictionary (1989)

Gustafsson, Uwe. 1989. *An Adiwasi Oriya–Telugu–English Dictionary*. CIIL Dictionary Series 6.
Mysore: Central Institute of Indian Languages. lvi, 1048 pp.
[SIL's record](https://www.sil.org/resources/archives/37224) ·
[scan](https://archive.org/details/dli.language.0087), the only copy found.

The book gives the Oriya dialect of Araku Valley in Visakhapatnam District, Andhra Pradesh: the
common language of the tribal groups there, with more than 100,000 speakers in the state in 1986.
The words were collected from 1970 on, mainly with Golori Ram, and with Golori Balaram, Killo Pratap
and Pangi Rogunath. Y. B. Gangadhara Rao wrote the Telugu meanings, Edna Johnson edited the English
ones. Jambu's language is `AdivasiOriya`, and the place is the dialect `beine_oar`, which Beine's
survey of Gondi already has for its one Adivasi Oriya list.

Jambu uses the book as a source for research, under the same terms as SIL's other word lists. The
scan is not in this repository.

## What was taken

| | |
|---|---|
| entries of the dictionary part (pp. 1–531) | 9,024 |
| phrases printed inside an entry with a meaning of their own | 93 |
| words of the English index whose page the scan lacks | 170 |
| words that only the appendices have (numerals, months, kinship, clans) | 30 |
| left out, because the book's errata delete them: the first of two words `cita` (p. 182) and of two words `zumorbar` (p. 198) | 2 |

- `entries.csv`: one line for each of them, in the order of the book. The number counts the entries
  on a page; a number with `s` is a phrase under that entry, `b` the second word of an entry that
  holds two (`oisi` and `oibai`, p. 85; `nala`, p. 280), `i` a word from the index, `a` one from the
  appendices. The last column keeps what the machine had read for the meaning.
- `errata.csv`: 91 changes that the book's own list of errata (pp. 1036–1048) makes, each with the
  printed reading. Corrections of punctuation and of the Telugu text are not listed.
- `links.csv`: the origins, see below.
- `audit.csv`: for each entry its leaf in the scan, whether it is a row, the errata and the link.
- `sample.csv`: the random sample that was compared with the page images.

The example sentences were not taken, nor the Telugu meanings. The introduction says what the book
leaves out: most names of plants and animals, many causatives in `-ai` and adverbs with `soŋge`.

## Pages

Leaf 52 of the scan is page 1. Leaves 103, 114, 160 and 265 show a page a second time. Ten pages are
missing: 14, 51, 89, 295, 309, 337, 369 and 521–523. Their words were taken from the English index
(pp. 533–1005), which gives Oriya word, class and English meaning; 170 words could be placed on
these pages by the alphabet, and their notes say so. Words that the index has on such a page but with
a doubtful spelling or meaning were left out (`obicarini` 'adulteress', `puṭa` 'bush').

## How it was read

Every headword is printed twice, in Telugu script and in Roman letters. Both were read by machine
(Tesseract) and compared; where they differed the page image decided, in 942 places. The class is
printed twice as well, in Telugu and English (120 decided on the image). The meanings were read by
machine in several passes and corrected against the image in some 1,390 places. Then:

- each English word of the index was looked up in the meanings of its Oriya words, which brought out
  lost meanings and lost entries;
- all numbered meanings, all words that no English meaning in Jambu has, and all readings of low
  confidence were looked at on the page;
- of a random sample of 40 rows one had a stray word, after which all such readings were checked
  again; a second sample of 40 (`sample.csv`) agreed with the page images except for one missing "a".

Plain misprints of the English were put right (`a heard of cattle`, `tooth brush`), and the
abbreviations s.o., s.t., o.s. and s.w. are written out. About 590 headwords are not in the book's
index and rest on the two readings of the page alone.

## Spelling

`Form` is the book's Roman spelling. `c` and `z` are affricates, `ŋ` the velar nasal, and there are
no aspirates; `i` and `u` before a vowel are [j] and [w]. `conversion/gustafsson-adiwasi.txt` leaves
the letters as they are. Loans from English and Telugu are spelled as they are pronounced.

Verbs are cited in `-bar`. The notes carry the book's references ("see"), its remark that a word is
rare, and two variants of words that have no entry. The other 64 variants lead to their main word.

## Origins

`links.csv` has 8,009 links:

- 1,386 inherited words. 1,377 lead to an entry of Turner's *Comparative Dictionary of the
  Indo-Aryan Languages*; `Same_Word` names the form that shows it best, where possible an Oriya one.
  Nine lead to one of Jambu's own cognate sets, such as `ḍeŋga` 'tall' (j20). The source file has no
  place for those, so they stand in `data/other/forms/etymologies/20270101-gustafsson-adiwasi.csv`.
- 1,633 loans. 669 are Sanskrit words, 633 come from Telugu (by the words of Gwynn's dictionary,
  1991), 180 from English, 87 from Persian, Arabic and Hindi, 48 from a Dravidian language that
  cannot be named, and 16 from Oriya, Portuguese, Gutob, Tamil,
  Marathi and, for `beḍa` 'irrigated field', perhaps a Munda language. Where Turner lacks a
  Sanskrit word, the loan leads to the word of Praharaj's Oriya dictionary (1931–40). Twelve loans
  are phrases made of other loans, and two name the language only.
- 5,002 words and phrases made of others, mostly of the book itself, such as `ak debar` 'to give a
  shout'. In 206 of them a part has no entry in the book and leads to Turner, Gwynn or Praharaj.

270 links are marked uncertain. 1,242 words are open, 200 of them phrases.

120 source words that neither Turner nor an older source of Jambu has (`loan-desia-en-…`: English,
and a few Persian and Arabic words with their page in Platts) are in
`data/other/params/20270101-adivasi-odia-loan-donors.csv`.

The book names no origins. All of them were worked out by Claude Opus 5.6, and each link says so
(`claude-opus-5-6`), after the article of Turner (`CDIAL`) or of Burrow and Emeneau (`dedr`) that it
leads to.

On 2 January 2027 the words that had been open were compared with the linked words of all languages
in a complete build, and then put beside the open words that several languages share. That gave 165 of
them an origin and 97 loans their source word. Reading the phrases beside their parts showed 28 that
had led to another word of the same spelling, such as `koṛe dos` 'thirty', which has `dos` 'ten' and
not `dos` 'a taboo'.

## Running it

```
uv run python data/other/forms/raw_data/gustafsson_1989/import_source.py --install
```

It needs neither the scan nor the network. `sample.csv` holds 40 rows drawn with the seed 1990.
