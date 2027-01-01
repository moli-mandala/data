# The IAL Trust's word lists and Zubair's Wadiyari list (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed for both parts. This is the second batch of sources
for the comparison with Kholosi; the first one is in `20261231-sindh-batch.md`.

## Sources

| Source | Key | Stem | Package | Records | Rows |
|---|---|---|---|---:|---:|
| IAL Trust, Karachi, *Swadesh Word List*, web page read on 2026-12-31 | `ial2026swadesh` | `20270101-ial-swadesh` | `ial_swadesh_2026` | 2,484 | 2,820 |
| Zubair 2016, *A Phonological Description of Wadiyari*, MA thesis, Payap University, Appendix A | `zubair` | `20230306-wadiyara` | `wadiyara.py` with `wadiyara_wordlist.csv` and `wadiyara_origins.csv` | 1,654 | 2,639 |

Neither names a licence. Only words and meanings are kept. Jambu has had Zubair's list since 2023; new are the
word classes, the origins and the repairs named below.

### The IAL Trust's lists

The page has 207 meanings in 15 columns. Twelve are in, 2,349 answers. Out are English, Urdu, Hazaragi with its
21 words, and 135 questions without an answer, 122 of them in Aer. The package's README names the
languages with their numbers, and what was done where the letters and the phonetic spelling differ.

### Zubair's list

The list was read from the thesis's PDF a second time, with a script of its own, before it was noticed that Jambu
has it. The two readings agree in all 4,853 answers of the three speakers. What changed in the older file:

- **Seven cells with two words** (nos. 0446, 0653, 0829, 0831, 0841, 0860, 0928) are two rows each.
- **Two words that had been cut** at a comma, which is a mark of stress there: *śaśõdrū̃* 'mouse' (1187) and
  *pʰaṭpʰaṭyū̃* 'motor bike' (1635). The addresses of the false halves lead to the whole words
  (`data/other/form_aliases/20270101-zubair.csv`).
- **The letter ƒ** of the thesis is its sign for the implosive ʄ and had become *f* in 14 words (*pĩfro* 'cage', now
  *pĩʄro*).
- **Words of one spelling and different origin** had been one word: *ɓīz* 'seed' and 'new moon', *hattar*
  'seventeen' and 'seventy', *kʰāṭū̃* 'thorn' and 'sour', and 17 more. The origin now tells them apart, and the
  second of each pair has an address of its own.
- **The question marks** that the import of 2023 had put beside words stay. They show as the tag `uncertain`.

## How the rows were checked

- **Against the page.** 20 random answers of the IAL Trust's lists agree with the page. The two spellings of an
  answer, by two hands, were compared sign by sign; `readings.tsv` has the 413 cells where this left a choice.
- **Words beside words.** The links of the same meaning and sound were compared across both files and the nine
  of the first batch. 193 links of these two changed, and 23 of the first batch.
- **Turner's words.** The word that shows a link was looked up for every link of all eleven files: it stands in
  the very section that the link names. In about 400 links the showing word had been one of another new list; it is now
  one of Turner's.
- **Sounds that show a loan.** As in the first batch, all words with a sound that their language has lost in
  inherited words were read once more.

## Transcription decisions to review

- **IAL Trust.** `ɑ i u` are long and `ə ɪ ʊ` short. Kachi Koli, and Siraiki from no. 121 on, stand on the page in
  letters only, so an unwritten short vowel is read *a*. `x` in Marwari stays *x*.
- **Siraiki** has the implosive marks of its letters, Punjabi has no breath in *bh dh gh*, as on the page.
- **Aer** gives twelve verbs in a sentence; the participle is the word, and the sentence stands in the note.

## Etymology

The sources give no origins. All links were assigned here, in tables that the importers read:

| | IAL Trust | Zubair |
|---|---:|---:|
| Inherited, linked to an entry | 2,045 | 1,280 |
| Loans | 399 | 387 |
| Second forms, which take the origin of their main form | 38 | – |
| Open | 338 | 972 |
| Of these links uncertain | 57 | 52 |

- **Lenders.** IAL Trust: Persian 217, Sanskrit 72, Arabic 49, Hindi 31, a neighbouring Indo-Aryan language that
  cannot be named 20, English 5, Sindhi 5. Zubair: Arabic 115, Persian 108, Sanskrit 52, Hindi 35, a neighbouring
  language 28, English 21, Sindhi 21, Portuguese 5, Gujarati 1, Panjabi 1.
- **Sounds of Wadiyara Koli.** Old *s* is *h* or nothing (*ś* before *i* and *e*), *c* is *s*, *ch* is *s* or *ś*, *k* and *kh*
  are *c* and *ś* before front vowels, and *ḷ* stands for a single old *l*. A kept *s*, *c*, *ch* or *l* shows a loan
  there, and likewise in the other Koli languages.
- **Numerals.** 23 to 27, 29 and 30 come from Sindhi; 4 and 40 from a neighbouring language with a kept *c*.

### Older links of Zubair's words that changed

146 rows had a link since 2023. 110 are as they were. These are not:

| No. | Word | Before | Now | Why |
|---|---|---|---|---|
| 0002, 0014 | *ɗāṛo* 'sun, day' | 6333 | 6333-2 | the section of Lahnda *dihāṛā* |
| 0004 | *tāruṛyā̃* 'star' | 5798 | 5798-4 | the section of Gujarati *tārɔ* |
| 0017 | *kālī* 'yesterday' | 3104 | 3104-2 | the section of Gujarati *kāl* |
| 0046 | *kā̃ṭā*, *kā̃ṭo*, *kʰāṭū̃* 'thorn' | 2668 | 2668-2 | the section of Hindi *kā̃ṭā* |
| 0056, 0966 | *lākṛū̃* 'stick, wood' | 10875 | 10875-2 | the section of Gujarati *lākṛũ* |
| 0082 | *ukāṛvū̃* 'to boil' | 1716 | 1716-3 | the section of the causative |
| 0010 | *gāzvū̃* 'to thunder' | 4048 | 4046 | Gujarati *gājvũ* |
| 0048 | *pādṛū̃* 'leaf' | 7733 | 7918 | Gujarati *pā̃dṛũ* |
| 0051 | *ɓīz* 'seed' | 9250 | 9261 | has *j*, so *bījya* |
| 0076 | *rā̃dal* 'cooked rice' | 10641 | 10616 | Gujarati *rā̃dhvũ* 'to cook' |
| 0077, 1004 | *upaṛvū̃*, *hupaṛvū̃* 'to winnow' | 1916 | 1827 | Gujarati *upaṇvũ* |
| 0093 | *śeḍaī*, *śeḷo* 'porcupine' | 12348 | 12766-4 | Gujarati *seḍhī*, Sindhi *seṛho*; *śeḷo* is uncertain |
| 0410 | *kʰāṭū̃* 'sour' | 2668 | 3777 | it stood under 'thorn' |
| 1366 | *ɓīz* 'new moon' | 9250 | 6680-2 | the second day of the month |
| 0030 | *samū̃ḍ* 'sea' | 13236 | loan | Sanskrit *samudra* |
| 0037 | *hem* 'gold' | 14163 | loan | Sanskrit *hēman* |
| 0042 | *jā̃gal* 'forest' | 5177 | loan | Hindi *jaṅgal*: keeps *j*, which is *z* |
| 0055 | *pālakʰ* 'spinach' | 8126 | loan | Hindi *pālak* or Sindhi *pālaka*: keeps *l* |
| 0066 | *adrakʰ* 'ginger' | 1341 | loan | Hindi *adrak* |
| 0072 | *sāryū̃* 'paddy rice' | 4749 | loan, 12415 | Sindhi *sāryū̃* 'rice in the husk': keeps *s* |
| 0045 | *soḍā̃*, *soḍū̃* 'bark' | 12622 | open | no *ḍ* there; compare Gujarati *choḍũ* |
| 0058 | *ᶑoko*, *ᶑuko* 'sugarcane' | 5566 | open | |
| 0097 | *kaiṛvū̃* 'to bite' | 2854 | open | |
| 0098, 1182 | *manāṛī*, *malāṛī* 'cat, kitten' | 10082 | open | a pet name with *m – n/l – ṛ*, not *mārjāra* |

Of the 57 lines in the sidecar of this file 15 changed: 'spider web' 5219 to 5213; *māgrī*, *magrī* 'crocodile' (9692)
are learned words and *magarmac* comes from Hindi; *macʰī*, *maccʰī* 'fish' (9758) keep *ch* and are loans beside the
inherited *massī*; *moḍ*, *moṛ* 'crest' 10247 to 10144; *tāroṛyū̃* 'star' 5798 to 5798-4; *ɓāl* 'hair' (11572) comes from
Hindi; *ṭʰār* 'mist' 5894 to 13765; *zīvṛo*, *zīvṛā* 'insect' 5239 to 5239-2; *kāsbo* 'turtle' 2619 to 2619-2.

### Links of the first batch that changed

Three causatives stand in the section of the causative now, and 20 words in the section of the word that they
match best, such as Kachchhi *məchli* 'fish' (9758-3, Hindi *machlī*) and *savaṛo* 'right' (13173-3, Gujarati *savḷũ*).
No number of inherited words or loans changed.

## Not resolved

- **1,310 words without an origin**, many of them compounds and everyday words that Turner lacks (*khe* 'to', *jo* 'of',
  'when', 'sunshine').
- **Whose words.** The IAL Trust's page names no speaker, place or date. Words that all its columns share are often
  Persian or Urdu.
- **Jeffery 1999.** The *Sindh Survey Month*, 125 words of 34 groups of Sindh, which Zubair describes, was found nowhere
  online. It is no. 25 of `WANTED_SOURCES.md`.

## Languages and dialects

- **New language:** Aer (Glottocode aerr1238).
- **New dialects:** Southern Balochi, and Northern and Southern Marwari of Pakistan. The page names no places, so their
  coordinates are representative points.
- Zubair's three speakers come from Dolatpur and Mori near Mirpur Khas, so his words have that dialect, which the
  survey of 1980 brought in.

## Build and tests

A complete build of both batches together, on `main` at 0b444344, was compared row by row with the tables of `main`
(version 49).

- `cldf/forms.csv` grows from 1,940,276 to 1,951,921 rows: the 8,808 words of the first batch, 2,820 of the IAL Trust, and
  20 of Zubair's that had shared a row with a word of the same spelling. The three false halves of *śaśõdrū̃* and
  *pʰaṭpʰaṭyū̃* are gone, and their addresses lead to the whole words. No other word of any source is gone or changed.
- `cldf/edges.csv` grows from 1,116,447 to 1,126,522 rows. All 45 links that are gone are Zubair's. Of his 2,317 words
  in the tables 1,207 have a link now, 180 had one before.
- Languages grow from 619 to 627 and dialects from 2,635 to 2,665, both batches together.
- In `cldf/derivations.csv` 41 older words of Sindhi, Punjabi, Siraiki and four other languages get another derivation from the same
  origin, as in the first batch.
- Four older words get another concept, because their English meaning has more than one: Brahui *drogʰ taḍing* 'lie'
  is now a falsehood, which is right, and *rāst* 'right' the side instead of 'correct', which is not certain; Mewari *raṇo*
  'to live' is now to dwell, and Sindhi *lābāro* 'harvest' the season.
- The whole test suite on the built tables: 5,739 tests passed, 30 were skipped because a book or a download is not on the
  computer, and one failed, the test that compares the checklists in `source_checklists/` with the tables. The rebuild
  that puts these words into the tables writes them anew. On the tables of `main` only the one of Zubair's list and
  the manifest had changed, and both are written anew here.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run as a whole. Its checklists would name the rebuild, which waits. Both files are
  registered there.
