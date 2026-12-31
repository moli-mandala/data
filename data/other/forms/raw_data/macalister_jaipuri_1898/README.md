# Macalister 1898: the dialects of Jaipur State

George Macalister, *A Dictionary of the Dialects Spoken in the State of Jeypore* (Allahabad Mission Press, 1898), the vocabulary that belongs to his *Specimens of the Dialects Spoken in the State of Jeypore*. Its 32 pages have 1,905 entries: a word in Devanagari, a dialect label, sometimes a gender, and an English meaning. There are no etymologies.

The text is in the public domain. It was read from the digital edition of the Digital South Asia Library, University of Chicago (<https://dsal.uchicago.edu/dictionaries/macalister/>), whose pages were saved on 2026-12-31. The library offers that edition under CC BY-NC-ND 2.0; it is used here with permission via the SARVA project. The library's pages and page images are not in this repository.

| Entries | |
|---|---:|
| in the print | 1,905 |
| installed | 1,904 |
| held, because the headword is blotted (p. 6, entry 44) | 1 |
| with two words that are written alike, so two rows | 11 |
| **Rows** | **1,915** |

## Files

| File | What it is |
|---|---|
| `extract.py` | cuts the saved pages into `entries.tsv` and checks them against their checksums |
| `entries.tsv` | DSAL's text of every entry, unchanged |
| `corrections.csv` | what DSAL mistyped or the print misspells, what is read instead, and why |
| `readings.csv` | the 101 entries that no pattern reads safely, read by hand |
| `compounds.csv` | words made of two parts, which changes how they are spoken |
| `link_candidates.csv` | CDIAL entries that may hold the same word, written by `find_links.py` |
| `links.csv` | the ones that were accepted, with the word that shows it, and for a loan the lender and the reason |
| `import_source.py`, `roman.py` | write the installed files and the three below |
| `audit.csv` | one line for each printed entry: text, corrections, reading, rows, link, other candidates |
| `sample.csv`, `manifest.json` | the last random sample of 40 rows; counts and checksums |

```sh
make ingest SOURCE=20261231-macalister-jaipuri
```

This needs no network and no saved pages. An `Entry_Key` is the printed page and the place on it (`macalister1898:p13:e39`); it stays the same when a reading is corrected.

## DSAL's text against the print

Every headword was compared with the page images. 92 of the 1,905 were wrong, about 1 in 20, and 91 of these could be corrected:

- झ is typed भ्क in all 24 headwords that have it.
- 34 conjuncts, nearly all with य, have lost their virama: the ligature ऱ्य in 18 of its 19 headwords (कोकरयो for कोकऱ्यो), ड़्य in all six, द्य in seven of eleven.
- Two headwords (p. 3, entry 26; p. 6, entry 44) are lost, and the page repeats the one before them. The first is हुगाडो in the print. The second is कांवांकुतां and one more syllable that cannot be read, so it stays out.
- The rest are single letters and vowel signs, such as सब for सग.

DSAL's roman spelling is generated from its Devanagari and is not used. The English was compared with an OCR of all page images in both directions. Apart from a few single letters, it has one word missing (p. 10, entry 42) and one dialect label too many (p. 10, entry 11). Spelling mistakes of the print, such as “Twiching”, are corrected and listed as well.

## Dialects

Macalister marks the dialects by region, and leaves the speech of Jaipur itself unmarked. Grierson used the same book for the *Linguistic Survey of India* and says where each dialect is spoken and what it belongs to. His classification decides the language here. He counts the four dialects in the east of the state as Braj.

| Label | Dialect | Language | Rows | LSI |
|---|---|---|---:|---|
| none | Jaipur | Dhundari | 1,514 | IX.2 |
| Torá. | Torawati | Dhundari | 28 | IX.2, p. 173 |
| Chaur. | Chaurasi | Dhundari | 25 | IX.2, p. 183 |
| Nágar. | Nagarchal | Dhundari | 25 | IX.2, p. 191 |
| Rájá. | Rajawati | Dhundari | 19 | IX.2, p. 195 |
| Káth. | Kathaira | Dhundari | 9 | IX.2, p. 178 |
| Shekh. | Shekhawati | Shekhawati | 113 | IX.2, pp. 130–131 |
| Bigho. | Bighota | Mewati | 31 | IX.2, p. 44 |
| Khair. | Khairari | Mewari | 18 | IX.2, p. 85 |
| Dáng. | Dangi | Braj | 92 | IX.1, pp. 329–330 |
| k. m. | Kalimal | Braj | 30 | IX.1, p. 362 |
| Dúng. | Dungarwara | Braj | 9 | IX.1, p. 362 |
| D. B. | Dangbhang | Braj | 2 | IX.1, p. 352 |

The book gives no coordinates. Each dialect is placed at a main town of its region (quality C); `cldf/dialects.csv` names the town.

## Spelling

`Native` has the printed word, and `Form` its transcription by `roman.py`. Not every inherent vowel is spoken in Rajasthani, and Macalister leaves out the silent ones when he writes a word in roman letters (*rúnkan* for रूंकण, *chálko* for चालको). The rule is the usual one for Hindi and Rajasthani. It was tried on the Mewari dictionary (`nirmaan2018mewari`), which prints a pronunciation beside the Devanagari: it gives the right consonants and vowels for 5,887 of 6,164 words (96%), and 186 of the other 277 differ only in where a short *a* is spoken. Length, nasalisation and aspiration were left out of that comparison, and so was the difference between *ḍ* and *ṛ*, which that dictionary does not always write. The audit has a second transcription with every written vowel (`Letters`).

## Reading the entries

- **Joined words.** Where a brace joins several words with one meaning, each is a row of its own, as at DSAL. The book does not call them forms of one word, so they are not linked to each other.
- **“vide”.** The row takes the meaning of the word that it refers to. It is a variant of that word (35 rows), unless the two are synonyms (`SYNONYMS` in the importer) or belong to two languages here.
- **Examples** are usage texts of the row (43), and remarks are notes.
- **Word class.** Beside the printed labels, “to …” marks a verb in *-bo* or *-bā*, and “a …” or “the …” a noun.
- **`uncertain`** marks four rows whose meaning is not printed as such: *pailāko* and *banū* refer to a word that the book does not have, *kẽt* is only said to equal कहे, and the meaning of *raltʰal* is printed “Abese”. It also marks *dinyar*, which is only probably a loan (see below).

## Links to CDIAL

Macalister names no older words, so all 149 links are Jambu's own. `find_links.py` lists a CDIAL entry when Jambu already has the same word under it, in a language that Turner quotes or in a Rajasthani survey list: the same consonants, the same first vowel, and a word in common between the two meanings. That gave 338 candidates for 262 rows, and each was read by hand. 144 were accepted. Five more links (p. 3, entry 7; p. 6, entry 41; p. 12, entry 16; p. 22, entry 8; p. 28, entry 48) are the same word with a differently worded meaning, another vowel, or a *y* that the search takes for a consonant. A row that fits two entries, or none closely, has no link, and the audit lists its candidates. `links.csv` quotes the word that supports each link as Jambu has it. 331 more words were linked afterwards, in the etymology sidecar; see the [review](../../../../../source_checklists/20261231-origins-review.md).

### Loans

Of the 149 words, 141 are inherited and eight are loans. CDIAL often lists a loan among the inherited words without saying so, and Jambu's survey lists do the same. So each link was checked against Turner's full article and against his Nepali dictionary (1931), which marks loans. A word counts as a loan when he calls the same word of another language one, in either book, and the sounds of the Jaipuri word agree. In the inherited words of this book, for example, a single *n* between vowels is *ṇ*, and a *k* there is lost.

- From Sanskrit: *jambū* ‘a jackal’, *daldar* and *daladdar* ‘misfortune, uselessness, poverty’, *nandī* ‘a river’, *bīnā* ‘without’, *minakʰ* ‘a man, a person’, *saglo* ‘all’.
- Probably from Prakrit: *dinyar* ‘the sun’.

These rows have no `Parameter_ID`. `Borrowed_From_Key` names the entry, and the tags are `loanword` and `loan:Sanskrit` or `loan:Prakrit`. `links.csv` gives the reason for each.

Three words stay inherited although Turner takes the same word for a loan in another language, because their sounds are regular in Jaipuri:

- *kū̃ṭ* ‘corner’ (3898): the Punjabi word is from Hindi. In Punjabi an old *ṇṭ* becomes *ṇḍ*, but Jaipuri has *ṭ* after a nasal vowel, as in *jā̃ṭ*.
- *sablo* ‘all’ (13276): Old Marwari *saba* is from Hindi. Marwari keeps an old *v*, but Jaipuri has *b* for it.
- *ā̃tʰbo* ‘to set’ (976): the Punjabi word is probably from the central languages, where Turner lists it as inherited (H. *athānā*).

## Reviews

Claude compared the text with the page images, made the readings, chose the links and did the reviews below.

- A random sample of 40 rows (seed 20261231) was compared with the page images. One was wrong: *goḍyā̃* (p. 10, entry 11) had the dialect label that the print gives only to the word above it. All 91 groups of joined words were then checked, which also turned up the missing word in entry 42.
- A fresh sample of 40 (seed 1898, `sample.csv`) had no error.
- The tests search all meanings for left-over labels, brackets and punctuation. That found one stray comma (p. 1, entry 39).
