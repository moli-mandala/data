# Krishnamurti 1974: Telugu words of farming, village by village

Bhadriraju Krishnamurti (editor and compiler) and Thoomati Donappa (assistant editor), *Māṇḍalika Vṛttipadakōśam (A Telugu Dialect Dictionary of Occupational Vocabularies)*, volume I, *Agriculture* (Hyderabad: Andhra Pradesh Sahitya Akademi, 1962; second edition 1974). DEDR quotes the book as VPK. It is the first volume of a series on the vocabularies of the Telugu trades.

The words were collected on the spot between 20 October 1958 and the end of February 1959, in 121 villages that lie 30 to 50 miles apart: 51 on the coast, 28 in Rayalaseema and 42 in Telangana. Each word is printed with the numbers of the villages where it was heard. The editor estimates that seven of ten words are in no earlier dictionary.

The dictionary has 13 chapters on 323 pages: land and soils, tenure, water, tillage, manure and small tools, the cart, the growing crop, plants and trees, crop diseases, harvest, crops, cattle, and festivals, stars, weather and measures.

| Entries | |
|---|---:|
| headwords, and numbered senses with villages of their own | 6,766 |
| sub-entries: compounds and phrases printed under their headword with a hyphen | 2,491 |
| kinds that an entry names in a list | 164 |
| spellings that an entry only lists | 2,750 |
| **Rows** | **12,171** |
| words of the four pages that no scan has (see below), not installed | 151 |

## Files

| File | What it is |
|---|---|
| `entries.csv` | the reviewed table: one line for each entry, in Telugu script, with its villages, spellings, references and an English meaning |
| `places.csv` | the 121 villages and three regions with the printed numbers and names, coordinates and where these come from |
| `links.csv`, `link_candidates.csv` | the links to DEDR and DBIA with the word that supports each, and all that were considered |
| `compounds.csv` | the 2,852 entries that are compounds of known words, with these words |
| `loans.csv` | 394 borrowed words: the donor word as the editor or the entry names it, its entry in Jambu, or both |
| `errata.csv` | the volume's own list of 44 corrections, all of them carried out in `entries.csv` |
| `missing_pages.csv` | what the printed index has for the missing pages |
| `import_source.py`, `telugu.py` | write the installed file and the three below |
| `audit.csv` | one line for each row: scan page, reading, meaning and its origin, relation, villages, link, other candidates, remarks |
| `sample.csv`, `manifest.json` | a random sample of 40 rows; counts and checksums |

```sh
make ingest SOURCE=20261231-krishnamurti-vpk-agriculture
```

This needs no network. An `Entry_Key` is the printed page, column and line where the word stands (`VPK-Telugu:058-2-06`), with a letter for the second word of a line, `-s2` for a sense, `-k3` for a kind and `-v1` for a listed spelling. It stays the same when a reading is corrected.

## What is not here

The book is in copyright and states no licence. This package has its words, places, cross-references and origins. It does not have the Telugu definitions, the text of the pages or the page images. The meanings are short English translations of the definitions, made for Jambu. To see the original of a row, take its `Scan` from the audit: `n189` is <https://archive.org/details/in.ernet.dli.2015.388892/page/n189>.

## How it was read

There are two separate scans of the second edition on archive.org: `in.ernet.dli.2015.388892` (Digital Library of India, 535 pages) and `MandalikaVrittipadakosamVolIAgriculture` (600 dpi, black and white). Neither has a usable text.

- Both were read line by line with a Telugu text recogniser (`loay/pg-ocr-telugu-v1`, Apache-2.0), trained further on proofread lines of this book. On lines that it had not seen, 1.2% of the letters were wrong.
- The two readings, a list of known words and the grammar of the entries decided between the candidates for each letter. Where they left a doubt, the line was looked at in the page image: about 1,600 lines were typed again by hand.
- The volume ends with an index of about 8,900 words. 7,851 of the 9,421 entries are confirmed by it. The others were looked at one by one, as were the listed spellings, whose thin strokes the scans often break.
- The village numbers were read twice, by the recogniser and by a separate reader for digits. The two differed in 302 of 62,835 digits, and each was looked at.

`Reading` in the audit says how a headword or spelling was confirmed: `index` by the printed index, `seen` by eye.

## Reading the entries

- **Spellings.** The editor made the main variants entries of their own and cites the lesser ones only at the headword: `ఉ.` for another pronunciation (tag `sound-variant`), `రూ.` for another form (`alternate`). The villages of a cited spelling are counted with the headword, so its row has none. A trailing hyphen stands for the bracketed second word or the second part of the headword: *būḍida(tegulu)*, *būḍide-*. 13 of these spellings are printed so weakly that the reading is not certain; they have a note and the tag `uncertain`, and `~` in `entries.csv`.
- **`చూ.` 'see'.** A word that only refers to another takes its meaning. It is a variant of it if the other entry lists it, and otherwise a synonym with the note “syn.”.
- **Sub-entries** have their headword as parent and the tag `compound`, and their other part too if it is known. The source gives most of them a region and no village numbers. A sub-entry that is another spelling of an entry elsewhere points to that entry instead of its headword.
- **Senses.** Numbered senses are rows of their own, unless they share one list of villages.
- **Plurals.** The ending `(లు)`, which stands in brackets after about 110 headwords, is left out. A plural that the book spells out is in the note (“pl.”).
- **The source's question mark** before a meaning is kept as a note and the tag `uncertain`; where it doubts only a part, such as a plant's Latin name, the meaning has “perhaps”. Before 10 synonyms and 17 references it became “syn. perhaps” and “see perhaps”; in `entries.csv` such a key ends in `?`.
- **Village numbers that do not exist** (such as `రా. 47`, where Rayalaseema has 28) are printed 16 times. They are in the remarks and give no tag.
- **A village that is not named** does not mean that the word is unknown there; the editor says so.

## Spelling

`Native` is the printed spelling, written solid as in the index, and `Form` its transcription by `telugu.py`. The book writes the vowels [æ] and [ǣ] of the dialects with a bar under *e* and *ē*: `గే̱దె` is *gǣde*. `Native` keeps the bar as U+0331. A hyphen in `Form` keeps two vowels apart that meet where words are joined (*uppara-inām*). Where the page and the index spell a headword differently, the page stands, except for broken letters and three plain misprints (133-1-14 *aḍapa*, 288-2-28 *suñcu*, 320-1-25 *ārdum*), which the remarks name. The index marks the words whose *c* and *j* are palatal before *a*, *o* and *u* with a star; this is not carried over yet.

## Villages

The front matter lists the villages with their taluk and district, and the word maps show where they are. 74 were found in GeoNames (quality B). 47 are placed by the word maps, to within a few kilometres (C); 36 of these have no name, because the pages with their lines of the list (52 and 54 of the front matter) are missing from both scans. Words that the source gives a region without numbers have the tag of the region, at the mean of its villages. The informants, whom the book names, are not recorded here.

## Compounds

2,852 entries are compounds of known words: *kārumabbu* 'rain cloud' is *kāru* 'black' and *mabbu* 'cloud'. They lead to their parts and have no etymon of their own. A part is the entry that the volume has for it. Where it has none, or only a namesake, the number of the part's etymon in DEDR, DBIA or Turner stands in its place (`id:d1278`), or the address of the word in another dictionary (`platts1884:p0315:e015`, `gwynn1991:p210:e17`); 1,651 compounds have such a part. A part was accepted where the meaning of the compound has the meaning of the part, or where the form leaves no doubt, and every pair was read with the meanings side by side. 2,320 more sub-entries lead to the headword that they are printed under, and their other part is open.

## Links

The book has almost no etymologies, so the links are Jambu's own. A search listed the DEDR and DBIA entries with a word of the same shape and a related meaning, and the candidates were read one by one. 970 links were accepted, where the form is the same but for the usual changes and the meanings clearly belong together. `links.csv` quotes the word that supports each. A link holds for a main entry; its spellings and compounds lead to it. Through the links, their headwords, parts and donors 8,626 of the 12,171 rows lead to an etymon or a donor that Jambu has. Of the 148 Telugu words that DEDR itself quotes from this book, 144 stand under an entry that has links from here. The others are *āradoṇḍa*, a sub-entry here, *neriyu*, which is not in the volume, and *āmaḍa-kāya* and *amaḍa-kāya*, for DEDR a bitter cucumber and here a weed with blue flowers.

**Who says so.** The last column of `links.csv`, `loans.csv` and `compounds.csv` names the source of each link, and it goes into the sixteenth column of the installed row (`Link_Source`). `dedr[entry 48];claude-opus-5-6` means that Claude Opus 5.6 worked the link out and DEDR's entry 48 supports it. 66 words that DEDR quotes from this book have DEDR alone. A loan names the dictionary that has the borrowed word, such as `platts1884[p. 482, entry 29]` for Hindi *ḥauẓ* 'tank'. Where the entry or the editor's introduction gives the origin, the book stands first (`VPK-Telugu[introduction, p. 114]`). `claude-opus-5-6` alone means that no published work supports the link, as for the parts of a compound, and for a borrowed word that Jambu knows only from a book on a third language that borrowed it too.

**Loans.** The editor lists about 180 loanwords in the introduction (pp. 112–115), and some entries print an origin (`< Hind. inām`). `Etymology` has the statement, with the tag `loanword` and, where the lender is named without a doubt, `loan:<Language>`. 333 loans lead to an entry of the donor: 232 to Turner's dictionary, 81 to Platts's Urdu, Molesworth's Marathi, Kittel's Kannada and other dictionaries, 18 to the Hindi and English words that Jambu keeps for the loans of other sources (`data/other/params`), and two to the DEDR entry of a southern word (*aḍa*, a dish cooked as an offering, and *kukki*, a cart basket for manure).

1,834 of the 3,294 rows that are neither a compound nor another spelling have no origin at all.

**Doubts.** These links were kept in spite of a doubt:

| | | |
|---|---|---|
| *kāsara* 'balloon vine' (245-1-09) | d1429 | |
| *perugu* 'to stack millet stalks on a cart' (211-1-40) | d4446 | |
| *mogi* 'sprout of a grain' (147-1-22) | d4893 | *mogga* 'bud' |
| *maḍama* 'part left unploughed in a ploughing strip' (073-2-10) | d4649 | 'heel' |
| *soṇṭe* 'middle part of a straw stack' (217-2-15) | d2840 | Kannada *soṇṭa* 'hip, waist' |
| *rāṭa* 'upright post in a cattle shed' (282-2-16) | d211 | *rāḍu* 'post, pillar' |
| *pāyala* 'purslane' (251-1-05) | d3824 | Tamil *pacaḷai*, *vayalai* 'purslane' |
| *tamme*, *timme* 'part of a tether that goes round the neck' (285-1-18, 064-1-38) | d3086 | 'ear lobe' |
| *nāmu*, a rice disease in which the leaf turns white (193-2-09) | CDIAL 7067 | *nāman* 'name', in Telugu *nāmamu* also a white mark on the forehead |

## Gaps

- Pages 148, 187, 188 and 267 are missing from both scans, and so are pages 52 and 54 of the front matter. `missing_pages.csv` has the 149 words that the index gives for them, and two entries that begin or end there.
- Pages 8, 78, 94, 161, 173, 178 and 289 are cut off at one edge in both scans, by one letter up to a third of a column, and pages 110 and 138 have a torn spot at the edge. What is left is installed, with a note and the tag `uncertain` where a part of the meaning is lost. The village numbers of 27 entries there are incomplete and those of 24 are lost, which the remarks say. A digit that is cut off is never guessed.
- The figures are not included.

## Reviews

Claude read the scans, translated the definitions, chose the links and did the reviews below.

- **Is everything there?** Each word of the printed index was looked for among the entries. The 204 that had no counterpart were read one by one: eight compounds had been lost in the reading and are in now, seven words belong to the missing pages, and the others are in the book in another spelling or had been misread in the index.
- **Headwords.** The body and the index can share a misreading, because both are set in the same type. So the headwords were also compared with the alphabetical order of their chapter and of the index. That found eleven wrong ones. A letter below the line that the scan had cut off (*mettu* read for *meṭṭu*) was searched for in all 8,910 headword lines.
- **Villages.** The lists in the lines typed by hand were compared with both scans, which corrected four of them. Some losses are alike in both scans, so they were searched for in the whole volume: short last lines that had not been read (ten lists completed) and a dash between two numbers read as a full stop, which loses the villages in between (eleven lists corrected). A last comparison of all four readings, two of each scan, showed two wrong digits, a missing one and a line that had lost its first half.
- **Question marks.** The recogniser read the source's “?” as a digit or dropped it, in 54 places in both scans. All were searched for by their shape, and the entry of each of the 397 on the pages with entries was compared. The doubt had been missing in about 40.
- **References.** About 1,500 words have no definition and only refer to another, so a misread reference gives a wrong meaning. All that led into another chapter, to a word of unlike meaning or to nothing were read again.
- **Meanings.** They were read against the Telugu in several ways: all groups of entries with one meaning and different definitions (199), words that were translated in an unusual way, meanings much shorter than their definition, and the 840 that LaBSE, a model for comparing sentences of two languages, finds least like their definition. This changed about 550 meanings.
- **Samples.** Eight random samples, 319 entries in all, were compared with the page images: word, spellings, villages, references and meaning. Every error of a sample was then searched for in the whole volume. The last three samples had 2, 2 and 0 errors in 40 entries each.
- **Links.** Each link was read with its candidates by eye.
- **Second look (January 2027).** The words of volumes 1, 3 and 15 that were still without an origin were compared with the dictionaries that had come into Jambu since, and all links were checked once more. The [review record](../../../../../source_checklists/20261231-krishnamurti-vpk-agriculture-review.md) says how.
- **The volume's own corrections.** All 44 are in the table.
