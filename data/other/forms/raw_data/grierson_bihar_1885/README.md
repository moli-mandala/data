# Grierson, *Bihar Peasant Life* (1885)

George A. Grierson, *Bihār Peasant Life, being a Discursive Catalogue of the Surroundings of the People
of that Province* (Calcutta: Bengal Secretariat Press; London: Trübner, 1885): the words that the
people of Bihar use for their tools, houses, crops, food, clothes, dues and customs, each with a
description and the districts where it was noted. Turner took most of the Bihari words of his
*Comparative Dictionary* from it. Citation key `grierson1885bihar`.

## Source and scope

- The text was read from the page images of one copy (Cornell University Library) on archive.org;
  address and SHA-1 are in `import_source.py`. The book is in the **public domain**.
- The book prints a word in Devanagari and beside it in roman letters without diacritics, so *ṭ* and
  *t* or a long and a short final vowel look alike there. The text layer of the scan has the roman
  words only. All Devanagari words were therefore read on the page and compared with the roman ones.
- Every reference of the book's index (about 12,500) was compared with the words of the section that
  it names. That brought up 176 words that the first reading had missed.
- **Included:** pp. 1–431, the appendix (pp. i–xvii), and the addenda and corrections printed before
  p. 1. Pages 70, 158, 170, 277–286, 312, 410 and 427 have only verses, proverbs or tables.
- **Left out:** words inside proverbs, verses and oaths, and repeated mentions of a word in the same
  passage. The index and the plates have no further words. The second edition (Patna 1926) was not
  compared.

| file | content |
|---|---|
| `records.csv` | the words as a table, one line for each mention of a word with a meaning; the input of the importer |
| `places.csv` | the 33 places named beside the words, and the dialect that stands for each |
| `corrections.csv` | 88 misprinted words, as printed and as read; 83 are in the book's own list of corrections |
| `audit.csv` | what became of each record, with the basis of each link and the candidates that were not linked |

`Record` is the section and the place of the word in it: `226.4` is the fourth word of § 226, and `A2.1`
the first of no. 2 of the appendix. `Leaf` is the leaf of the scan. `Reading` is `read` for a word that
agrees with the roman one, `eye` for a doubtful word that was looked at once more by itself, and `index`
for one that the index brought up. `Roman_OCR` is the roman word as the text layer has it, uncorrected.
It is only there to find the place on the page and is blank in the 398 lines where it is unusable.

## Records → rows

| audit status | records |
|---|---:|
| `installed` | 14,258 |
| `merged_into_first_mention` | 742 |

A row is a word with one meaning. A word that the book describes at several places in the same way has
one row, which cites each of them, and a word with several meanings has a row for each. There are 10,347
different words.

- `Entry_Key` is `grierson1885bihar:<record>` of the first mention. `Source` gives page and section.
- `Native` is the word as printed, with Grierson's signs (see below). Three words are printed in roman
  letters only.
- `Gloss` is the book's description, shortened to a definition. It keeps the book's names of plants, in
  small letters, with their misspellings corrected: *Achyranthus, cæsalpina, crotolaria, cucumis
  utilatissimus, eleocarpus, eleusine ægyptica, hibiscus cannabensis, lepidum, nicotiana tobacum,
  pencillaria, phantago, piper betel, spinacea, spondia* and *boerhaavia* are now *achyranthes,
  caesalpinia, crotalaria, cucumis utilissimus, elaeocarpus, eleusine aegyptiaca, hibiscus cannabinus,
  lepidium, nicotiana tabacum, penicillaria, plantago, piper betle, spinacia, spondias* and
  *boerhavia*. *Panicum frumentosum* and *paspalum frumentaceum* stay as printed.
- `Notes` says where a word is *not* used, if the book does, and where print and transliteration differ.
- The book does not give the word class, so the rows have no grammatical tags.

## Places

The language of every row is Bihari (`Bi`). Grierson names districts and not languages, and Maithili,
Magahi and Bhojpuri were not inferred from them. (Turner files the words of Tirhut and Bhagalpur under
Maithili.) A place says that the word was **noted** there, not that it is unknown elsewhere.

- Each place is a `dialect:` tag. *Tirhut* and its quarters, *North* and *South Bihar* and the other
  directions are places of their own, with the extent that the introduction gives them (`places.csv`).
- 8,279 rows have places. A row has none if one of its mentions names no place, because the book then
  gives the word as a general one.
- Five sections are alphabetical lists (§§ 1073–1075, 1183, 1272), where a word stands in its own entry
  and again where another entry refers to it ("*x*,—see *y*"). A mention without a place beside one
  with places in the same list is such a reference and does not count. All 373 were looked at.
- `X` in `Localities` stands for "elsewhere", after other words that belong to certain places, and `!SE`
  for "not in the south-east".

## Links

Grierson gives no etymologies. The links to Turner's *Comparative Dictionary* are the editors'.

| link | rows |
|---|---:|
| inherited, `Parameter_ID` | 5,417 |
| borrowed, `Borrowed_From_Key` `id:<CDIAL number>` | 286 |
| Turner has the same word under two numbers (`ambiguous`) | 35 |
| Turner has only other words of the same or a similar form (`candidates_not_accepted`) | 1,694 |
| nothing similar in Turner (`unmatched`) | 6,826 |

Each word was compared with Turner's Bihari, Maithili, Bhojpuri and Magahi words, then with the words of
the other Indo-Aryan languages in the compiled tables, and last with learned spellings of his headwords.
A link needs the same word and a meaning that fits. Proposals whose meanings differ in their wording were
read one by one, and so were all links to words of other languages. At the end the words without a link were
compared with the linked words of the book itself, so that a word is not linked in one section and open in
another. `CDIAL_Basis` and `Link_Basis` say how the word was found:

| basis | rows |
|---|---:|
| `Bihari word in Turner` | 3,452 |
| `Bihari word in Turner, spelt otherwise` | 780 |
| `same word of another language in Turner` | 705 |
| `word of another language in Turner, spelt otherwise` | 505 |
| `learned form of Turner's headword` | 170 |
| `read in Turner's entry` | 91 |

- **Loans.** A word is borrowed if it keeps a sound that the inherited words of the entry have lost or
  changed, as in the survey lists of this repository: *baisākh* the month keeps *kh*, *debī* keeps *b* for
  *v*. `Loan_Sign` names the sound. For 116 rows it is Turner who says that the word comes from another modern
  language, for instance *gaddī* 'pad' and *pakkā* 'lined with masonry' from Panjabi through Hindi, and for 15
  his Nepali dictionary calls the same word a loan from Sanskrit.
- **Ambiguous.** Turner sometimes has the same Bihari word under two numbers, for example *dūbh* 'kind of
  grass' under 6203 and 6501, or *sasurār* 'father-in-law's house' under 12754 and 12755. Such words are not
  linked, and the audit has both numbers.
- A phrase is linked only if Turner cites the phrase itself.
- Turner respells some of Grierson's words (*kerā* is the book's केड़ा, *basār* its बसाड़). The rows keep
  the book's spelling.

## Script and transcription

`Form` is the Devanagari word in the letters of Turner's dictionary, made by the importer, and is read
with the profile `conversion/cdial.txt`. Grierson uses some signs of his own:

- `॰` after a consonant marks a vowel that is hardly heard. It is left out of `Form`, except where *h*
  follows and the two letters would read as an aspirate: there Turner's raised vowel stands (कक॰हा *kakᵃhā*
  'comb').
- `ऽ` stands for his sign after the last consonant of a word whose final *a* is heard. Everywhere else a
  final consonant has no vowel in `Form`.
- Short *e* and *o* (ॆ ॊ ऎ) are *ĕ* and *ŏ*. He also has signs for a short *ai* and *au*, which Unicode lacks;
  they are written ै and ौ.
- घ and ध, and ब and व, can hardly be told apart in this print. The roman word decides.

## Seeded audit

`sample.csv` (seed in the manifest, 20 records, verdicts in `sample-review.csv`): **0/20 material errors**
against the page images. Before that draw another 100 random records had been compared with the page,
also without an error, and the 553 words whose place on the page the computer had not found.

## Commands

```bash
python -I data/other/forms/raw_data/grierson_bihar_1885/import_source.py            # dry run
python -I data/other/forms/raw_data/grierson_bihar_1885/import_source.py --install
uv run pytest -q tests/test_bihar_peasant_life.py
```

The scripts that helped to read the scan and to find the links are not in the repository; their results
are `records.csv` and `corrections.csv`.
