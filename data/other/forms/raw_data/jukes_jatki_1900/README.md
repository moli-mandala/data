# Jukes, *Dictionary of the Jatki or Western Panjábi Language* (1900)

A. Jukes, *Dictionary of the Jatki or Western Panjábi Language* (Lahore: Religious Book and Tract
Society; London: Kegan Paul, Trench, Trübner, 1900): the largest early dictionary of Saraiki, written by
a doctor of the Church Missionary Society at Dera Ghazi Khan with Munshi Muhammad Hasan. It takes in
E. O'Brien's glossary of Multani (about 1,800 words), words of the Shahpur district sent by J. Wilson, and
words from Maya Singh's Punjabi dictionary. Turner's *Comparative Dictionary* quotes it as "Ju." or
"Jukes". Citation key `jukes1900jatki`.

## Source and scope

- The text was read from the page images of a scan on archive.org; address and SHA-1 are in
  `import_source.py`. The book is in the **public domain**.
- Every headword was read by eye in both scripts. The text layer of the scan garbles the native words and
  loses the dots and accents of the roman ones. The meanings are three readings of the page by different
  programs, combined and then corrected by eye.
- The vowel signs of the native words were read a second time, and so were the dots below the roman
  letters (*ṭ ḍ ṇ ṛ*), the native words quoted inside the meanings, and the labels.
- **Included:** pp. 1–344, the whole dictionary: 12,164 entries.
- **Left out:** 24 headings with the names of the letters, and 33 words of a list on the date palm
  (pp. 238–239, in the native script only) that stand elsewhere in the book too.
- Jukes leaves out words that Platts's Urdu dictionary (1884) has with the same meaning. A word common to
  both languages may therefore be missing, and "See U." in an entry points to Platts.

| file | content |
|---|---|
| `records.csv` | the dictionary as a table, one line for each printed headword; the input of the importer |
| `places.csv` | the 9 places that Jukes names, with the dialect that stands for each |
| `corrections.csv` | 346 misprints corrected, as printed and as read, with the reason |
| `audit.csv` | what became of each record, with the basis of each link and the candidates that were not linked |

`Record` is the page, the column and the place of the headword in the column: `p42:c2:e17`. `:v2` is the
second word of a heading that prints two. `Text` is the entry **as printed**, with its misprints, and
`Gloss`, `Notes`, `Tags` and the other columns hold what was taken from it. `Reading` is `eye` where
an entry was looked at once more by itself, and `native only` for the two words that stand only in the list
on the date palm. Their roman spelling is the editors'.
`Principal_Parts` has the present, past and future of the verbs as the programs read them. That column is
unchecked and is not used.

## Records → rows

| audit status | records |
|---|---:|
| `installed` | 12,164 |
| `repeats_entry` (the list on the date palm) | 33 |
| `letter_heading` | 24 |

12,475 rows. An entry is one row, except the 292 whose meanings belong to different words in Turner: *Karṛá*
'1. the common teal 2. hard' is two rows, and the second has the key `…:s2`.

- `Entry_Key` is `jukes1900jatki:<record>`, and `Source` gives page, column and entry.
- `Gloss` is the definition only. "Imp. of *Áwaṇṛ*. To come." becomes 'come!', with the grammar in
  `Notes`. A causal, passive or diminutive without a meaning of its own has 'causal of ‘to break’', and an
  entry that only says "See *x*" has the meaning of *x* (`Gloss_From`, 230 entries). 16 entries refer to
  Platts or to a word that the book lacks and have no meaning.
- `Native` is the word as printed, with two changes made by the importer: a final aspirate is written ھ
  where the print has ھہ (بٹھہ *baṭh*), and a final ہ after a vowel is not doubled. 1,991 rows have no native
  spelling, because the book prints compounds and phrases in roman letters only.
- `Notes` holds usage, inflected forms, synonyms and remarks on single meanings. `Etymology` has the
  statements of the book, most of them "cf." with an Urdu word.
- `Tags` are the word classes that Jukes labels. Where the meanings of an entry belong to different
  classes, `Notes` says which. 23 words that he calls English, Arabic, Persian or Urdu are tagged as loans.

## Dialects

The language of every row is Saraiki (`srk`). Jukes marks words of Shahpur (1,428 rows), the Salt Range
(179) and Hazara (35), and a few of Multan, Dera Ghazi Khan, Dera Ismail Khan, Muzaffargarh, Bahawalpur and
Jhang. A row has the tag of a place only if all its meanings are marked with one. If only some are, `Notes`
says which ("sense 2: Shahpur"). Unmarked words are those of the south, where Jukes worked.

## Links

Jukes left the etymology "for future workers". The links to Turner are the editors'.

| link | rows |
|---|---:|
| inherited, `Parameter_ID` | 3,724 |
| borrowed, `Borrowed_From_Key` `id:<CDIAL number>` | 115 |
| another form of an entry, `Variant_Of_Key` | 715 |
| derived from an entry (causal, passive, noun, diminutive), `Derivation_Parent_Keys` | 518 |
| Turner has the same word under two numbers (`ambiguous`) | 65 |
| Turner has only another word of the same form (`candidates_not_accepted`) | 4 |
| nothing found in Turner (`unmatched`) | 7,334 |

A row has one origin: a variant or a derived word points to its main word, and the main word to Turner.
Each word was compared with Turner's Lahnda, Punjabi and Sindhi words, then with the words of the other
Indo-Aryan languages in the compiled tables, and last with learned spellings of his headwords. A link needs
the same word and a meaning that fits. `CDIAL_Basis` and `Link_Basis` say how the word was found:

| basis | entries |
|---|---:|
| `Lahnda word in Turner`: same form and same wording of the meaning | 1,608 |
| `similar form in Turner, meanings compared`: read by hand | 607 |
| `same form in Turner, meanings compared`: read by hand | 342 |
| `Lahnda word in Turner, spelt otherwise` | 332 |
| `read in Turner's entry`: another form of the word that Turner cites | 263 |
| `Punjabi word in Turner` | 205 |
| `Sindhi word in Turner` | 132 |
| `Punjabi word in Turner, spelt otherwise` | 85 |
| `learned form of Turner's headword` | 63 |
| `Sindhi word in Turner, spelt otherwise` | 55 |
| `cited by Turner from this book` | 42 |

- Turner marks 321 words as taken from Jukes. All but one are linked to the entry where he has them; the
  last, *lêvaṇ* 'to take', is not a headword of the book.
- **Loans.** A word is borrowed if it keeps a sound that the inherited words of the entry have lost or
  changed, as in the survey lists of this repository: *roɠ* 'sickness' keeps *g*, *patāl* 'abyss' keeps *t*.
  Kept clusters such as *tr*, *dr* and *gr* are no such sign, because Lahnda keeps them. 14 words begin with
  *b* or *ḅ* where Turner's headword and the inherited Lahnda words have *v*. Five have the shape of the
  Hindi word, a long vowel before one consonant: *náchá* 'dancer' beside *nachaṇṛ* 'to dance', which has *cc*
  in Turner. For 41 words it is Turner who says that the word comes from another modern language: 29 times of
  the Lahnda word, such as *rasoī* 'food (of Hindus)', and 12 times of the same word in Panjabi or Sindhi,
  such as *chīṭ* 'chintz' from Hindi. `Loan_Sign` gives the reason.
- Turner gives "L. *katr* 'cutting of a rib'" (2858). The book has "cutting nib of a pen" (p. 218).

## Transcription

`Form` keeps the spelling of Jukes in small letters, and `conversion/jukes-jatki.txt` converts it. He
writes long vowels with an acute, the implosives as *ḅ j̄ ḍ̣ ḡ* or *ġ* (ٻ ڄ ڋ ڳ), the retroflex nasal as
*ṇṛ*, and a nasal vowel as vowel + *ṇ*. Before a consonant his *ṇ* is the nasal of that consonant.

- The two scripts sometimes disagree in the print, for instance *Charí* beside چڑی. Each is kept as it is.
- A dot that did not print in the ending *-aṇṛ* of the infinitives is restored without a remark. Other
  restored dots are in `corrections.csv`.

## Corrections

`corrections.csv` lists the misprints corrected in headwords (91), native words (5) and in the English text
(250), 125 of them scientific names of plants and animals. Spellings of the time (*chesnut, artizan*) and
names that were in use (*Plantago isphagula, Terminalia belerica*) stay. Two of the corrected names are
guesses: "Baslums Sarama" is read as *Barbus sarana*, a carp, and "Maerones tingors" as *Macrones tengara*,
a catfish.

## Seeded audit

`sample.csv` (seed in the manifest, 20 rows, verdicts in `sample-review.csv`): **0/20 material errors**
against the page images. Before that draw, 105 other random entries had been compared with the page. Their
words, meanings and links were right, and the few slips in cross-references and plant names were then
searched for in the whole book and corrected.

## Commands

```bash
python -I data/other/forms/raw_data/jukes_jatki_1900/import_source.py            # dry run
python -I data/other/forms/raw_data/jukes_jatki_1900/import_source.py --install
uv run pytest -q tests/test_jukes_jatki.py
```

The scripts that helped to read the scan and to find the links are not in the repository; their results
are `records.csv` and `corrections.csv`.
