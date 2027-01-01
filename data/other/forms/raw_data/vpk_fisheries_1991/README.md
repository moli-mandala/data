# Donappa 1991: Telugu words of fishing, village by village

Thoomati Donappa (editor), *Māṇḍalika Vṛttipadakōśam (A Telugu Dialect Dictionary of Occupational Vocabularies)*, volume III, *Fisheries* (Hyderabad: Telugu University, 1991, publication 115). It is the third volume of the series whose first volume, on farming, DEDR quotes as VPK. That one is in [`vpk_agriculture_1974/`](../vpk_agriculture_1974/README.md), and its rules hold here too. This file says what is different.

The words come from 131 fishing villages and towns: 54 on the coast, 41 in Telangana and 36 in Rayalaseema. Each word is printed with the numbers of the villages where it was heard. The book has one alphabet on 398 pages: fishes, crabs, turtles and birds, nets and their parts, hooks and traps, boats and rafts, wind, tide and stars, fish trade, and the festivals and goddesses of the fishermen. It does not say when the words were collected.

| Entries | |
|---|---:|
| headwords, and numbered senses with villages of their own | 9,279 |
| sub-entries: compounds that an entry lists without an article of their own | 982 |
| kinds that an article names in passing | 52 |
| spellings that an entry only lists | 1,995 |
| **Rows** | **12,308** |
| words without a meaning in the source, and lost headwords (see below), not installed | 18 |

## Files

| File | What it is |
|---|---|
| `entries.csv` | the reviewed table: one line for each entry, in Telugu script, with its villages, spellings, references and an English meaning |
| `places.csv` | the 131 villages with the printed numbers and names, coordinates and where these come from |
| `compounds.csv` | the 3,302 main entries that end in another entry of the volume, with their parts |
| `links.csv`, `link_candidates.csv` | the links to DEDR and DBIA with the word that supports each, and all that were considered |
| `loans.csv` | 264 borrowed words: 226 with their donor in Turner's dictionary, and 38 from Tamil with their entry in DEDR |
| `not_installed.csv` | the 18 words that are not installed, and why |
| `import_source.py` | sets volume 1's importer to this volume, through [`vpk_series.py`](../vpk_series.py), and writes the installed file and the three below |
| `audit.csv` | one line for each row: scan page, reading, meaning and its origin, relation, villages, link, other candidates, remarks |
| `sample.csv`, `manifest.json` | a random sample of 40 rows; counts and checksums |

```sh
make ingest SOURCE=20270101-donappa-vpk-fisheries
```

This needs no network. An `Entry_Key` is the printed page, column and line where the word stands (`VPK3-Telugu:158-1-32`), with `-s2` for a sense, `-k3` for a kind and `-v1` for a listed spelling. It stays the same when a reading is corrected.

## What is not here

The book is in copyright and states no licence. This package has its words, places, cross-references and origins. It does not have the Telugu definitions, the text of the pages or the page images. The meanings are short English translations of the definitions, made for Jambu. To see the original of a row, take its `Scan` from the audit: `n179` is <https://archive.org/details/mandalika-vritti-padakosam-fisheries/page/n179>.

## How it was read

Only one scan is known, `mandalika-vritti-padakosam-fisheries` on archive.org (485 pages), and it has no usable text.

- It was read twice with the Telugu text recogniser of volume 1 (`loay/pg-ocr-telugu-v1`, Apache-2.0), trained further on proofread lines of the series. The second reading used line images that had been cut and cleaned in another way, so that the two do not make the same mistakes. On lines that the model had not seen, 0.3% of the letters were wrong.
- Where the two differed, a list of known words and the grammar of the entries decided, and the doubtful lines were looked at in the page image. About 1,150 of the 33,820 lines were typed, added or taken out by hand.
- Twelve columns have lost letters at one edge of the scan (one on each of pp. 195–198, 211–214 and 291–294). Their headwords, spellings, references and village numbers were compared with the image and typed by hand where a letter was lost.

`Reading` in the audit says how a headword or spelling was confirmed: `twice` where both readings have it, `seen` by eye.

## Reading the entries

- **`జ. రూ.`** (*janya rūpālu*, 'derived forms') opens a list of compounds under a word, such as 106 kinds of catfish under *jella*. 982 of them have no article. They are installed as “a kind of catfish” and the like, with the word that lists them as parent and the tag `compound`. The lists often spell a compound otherwise than its own article does, so each listed compound was compared with the articles.
- **Fish names.** A fish that the source only calls one of a group is “a kind of trevally” or “a fish of the kavala kind” here. English names of groups are used only where the words, the plates or the Latin names of their members make them plain, and no fish is identified beyond what the source says. Latin names stand in brackets where an entry or the caption of its plate prints one, in the book's spelling.
- **Brown's dictionary.** Five articles quote it in English (“Br. 31”). These words have no villages.
- **A word that the source refers to itself** (16 times, as in “*maṭṭiṭēki*: see *maṭṭiṭēki*”) has the meaning of the like word beside it, with a note and the tag `uncertain`.
- **Village numbers that do not exist** (such as `కో. 57`, where the coast has 54) are printed in 37 entries, and in seven the numbers stand without a region. They are in the remarks and give no tag.
- **References.** 1,125 entries have no definition and take the meaning of the word that they refer to.

## Spelling

`Native` is the printed spelling and `Form` its transcription by volume 1's `telugu.py`. Two signs are new: the half nasal `ఁ` makes the vowel before it nasal (153-2-42 *cuvvadā̃vera*), and a hyphen keeps *g* and *h* apart in *bakiŋg-hām* 'Buckingham', since *gh* would be read as the aspirate. Plain misprints that the order of the alphabet and the other entries show are put right, and the remarks give what the page prints.

## Villages

The front matter lists the villages with their taluk and district. 115 were found in GeoNames. 16 are placed at the nearest town that could be identified (quality C). Nine were visited for volume 1 too and keep the dialect of that volume. The informants, whom the book names with their age and caste, are not recorded here.

## Compounds

Nearly half of the book's words are compounds of a word that is an entry itself: *pulasavala* is a net (*vala*) for hilsa (*pulasa*). Here they lead to their parts and have no etymon of their own. `compounds.csv` names for 3,302 main entries the entry that is their last word, and for 804 of them also the first. A part was accepted where the meaning of the compound has the meaning of the part, or where the form leaves no doubt, and all pairs were read with both meanings side by side. In 46 compounds the first part is no entry of the volume, or an entry with another meaning, and its DEDR or CDIAL number stands in its place: *teracāpa* 'sail' has DEDR 3244, *tera* 'curtain', because the volume's own *tera* is the wave. Volume 1 does this only for the sub-entries.

## Links

The book has almost no etymologies (43 origins and languages are printed, and they stand in `Etymology`), so the links are Jambu's own. A search listed the entries of DEDR, DBIA and Turner with a word of the same shape and a related meaning in Telugu, in another Dravidian language, in Sanskrit, Hindi, Marathi or Oriya. The candidates were read one by one. 889 links to DEDR and DBIA and 226 loans from Turner's entries were accepted, where the form is the same but for the usual changes and the meanings clearly belong together. `links.csv` quotes the word that supports each. Of the 4,889 main rows that are neither a compound nor another spelling, 1,153 lead to an etymon; through their parts and headwords, 6,324 of all 12,308 rows do.

**Tamil words.** Tada and Pulinjeri Kuppam lie at the Tamil border, and the source marks some words of Ramachandrapuram as Tamil. Many words that were heard only there are Tamil in form: *kāt* 'wind' (Tamil *kāṟṟu*, spoken *kāttu*), *kavuru* 'rope' (*kayiṟu*), *viḍiñjiveḷḷi* 'morning star' (*veḷḷi*), *naṇḍu* 'crab' (*naṇṭu*). 36 such rows, and the sailors' *kacʰcām* 'south wind' (*kaccāṉ*), are recorded as borrowed from the DEDR entry of the Tamil word and not as inherited words of that entry.

Some common words of the book are left open, because no etymon fits well enough, *kasa* 'bark dye' and *pīta* 'crab' among them. These links were kept in spite of a doubt:

| | | |
|---|---|---|
| *ōṭu* 'current' | d1041 | |
| *ūpu* 'wave' | d731 | |
| *kommu* 'pole' | d2115 | |
| *avaram* 'stern' | d163 | CDIAL 805 *ávara* 'hinder' is the other possibility |
| *bocce* 'turtle shell' | d4332 | |
| *pulasa* 'hilsa' | CDIAL 1594 | its *p-* is unexplained |
| *raŋgu*, a fish | CDIAL 10560 | |
| *aŋke*, *aŋkara* 'hook' | CDIAL 100 | |
| *lākuḍu* 'post' | CDIAL 10875 | through Marathi *lākūḍ* |
| *oḍḍīlu*, people who fish | CDIAL 2549 | |
| *ṭēki* 'ray', with its 120 compounds | d3249 | as a loan of Tamil *tirukkai* 'ray'; the book pairs Tamil *candratiriki* with Telugu *candraṭēki* |
| *candava* 'pomfret' | CDIAL 4662 | *candraka* 'moon-shaped circle'; Sen derives Bengali *cāndā*, a fish, from the same word |

## Gaps

- Six headwords are lost, five at the cut edge of pp. 211 and 213 and one in a gap of the print on p. 206. `not_installed.csv` has what is left of them.
- Twelve words have neither a definition nor a reference that leads to one. They are in the same file.
- The village numbers of seven entries run into the cut edge, and one more lacks a digit in the print. The remarks say so, and a lost digit is never guessed.
- The 179 figures are not included.

## Reviews

Claude read the scan, translated the definitions, chose the links and did the reviews below.

- **Headwords.** All were compared with the order of the alphabet, and letters below the line, which the scan often loses, with the two possible readings (*kaṭu* or *kaṭṭu*). The 308 headwords on which the two readings differ were looked at one by one, and so were the listed spellings that only one reading has. In a random sample of 192 headwords there was one error.
- **Village numbers.** Both readings take a dash for a full stop, a 4 with a broken stroke for a 1, and drop a broken 9. Each of these was searched for in the whole volume by its shape: about 80 dashes, 33 fours and the lost nines were put right. In a random sample of 432 numbers there was no error.
- **References.** The word that an entry refers to was compared with the entry found there. About 50 of 265 that had been matched only by likeness had led to a wrong one.
- **Meanings.** The groups of entries that share a meaning although their definitions differ were read again, and so were the meanings that a model for comparing sentences of two languages (LaBSE) finds least like their definition, all uses of “perhaps”, and all English names of fishes.
- **Links.** All were read once more from top to bottom, and words of the same shape beside a linked word were compared with it. Five links had led to entries that have no word of Telugu or of a language outside the southern branch; two of these words are Tamil, one belongs to another entry, and two links were dropped.
- **Senses.** A spelling that only refers to a main word of several senses belongs to the sense that its villages share. 18 had landed on the first sense and were moved to a later one.
- **Compounds.** All compounds with two parts were read with the meanings of both. A part that is spelled like an entry but means something else was replaced in 14 of them.
- **Sample.** 61 rows drawn at random, the 40 of `sample.csv` among them, were compared with the page images: word, spellings, villages, references and meaning. One was wrong, *daṇḍentāḍu* 205-1-23, a spelling under the wrong sense of its main word. This is what led to the check of the senses above.
