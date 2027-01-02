# Radhakrishna 1997: Telugu words of the arts and handicrafts, village by village

Budaraju Radhakrishna (editor), *Māṇḍalika Vṛttipadakōśam (A Dialect Dictionary of Handicrafts)*, volume 15, *Kaḷalu* 'arts' (Hyderabad: Potti Sreeramulu Telugu University, 1997, ISBN 81-86073-30-2). It belongs to the series whose first volume, on farming, DEDR quotes as VPK. That one is in [`vpk_agriculture_1974/`](../vpk_agriculture_1974/README.md), and its rules hold here too. The volume on fishing, [`vpk_fisheries_1991/`](../vpk_fisheries_1991/README.md), added the lists of compounds. This file says what is different.

The words come from 70 towns and villages: 42 on the coast, 15 in Telangana and 13 in Rayalaseema. They were collected from 3 January 1982 to 14 October 1984. Each word is printed with the numbers of the places where it was heard. The book has three parts, each with an alphabet of its own:

| Part | Pages | Entries |
|---|---|---:|
| I. Sculpture in stone, painting, music, drama: images, paints, tablas and vinas, leather puppets, make-up | 1–88 | 2,602 |
| II. Basketry, lace and needlework | 115–129 | 381 |
| III. Toys, dolls and other objects of wood, metal, horn, paper and clay | 143–252 | 3,351 |

Figures stand on the pages between the parts.

| Rows | |
|---|---:|
| headwords (5,697), and numbered senses with places of their own | 6,334 |
| spellings that an entry only lists | 265 |
| **Rows** | **6,599** |
| lost headwords and a word without a meaning (see below), not installed | 17 |

## Files

| File | What it is |
|---|---|
| `entries.csv` | the reviewed table: one line for each entry, in Telugu script, with its places, spellings, references and an English meaning |
| `places.csv` | the 70 places with the printed numbers and names, coordinates and where these come from, and the three regions |
| `compounds.csv` | the 3,133 entries that are compounds, with their parts |
| `links.csv`, `link_candidates.csv` | the links to DEDR and DBIA with the word that supports each, and all that were considered |
| `loans.csv` | 1,586 borrowed words and compounds with a borrowed part: the donor word as text, its entry in Jambu, or both |
| `not_installed.csv` | the 17 words that are not installed, and why |
| `import_source.py` | sets volume 1's importer to this volume, through [`vpk_series.py`](../vpk_series.py), and writes the installed file and the three below |
| `audit.csv` | one line for each row: scan page, reading, meaning and its origin, relation, places, link, other candidates, remarks |
| `sample.csv`, `manifest.json` | a random sample of 40 rows; counts and checksums |

```sh
make ingest SOURCE=20270101-radhakrishna-vpk-arts
```

This needs no network. An `Entry_Key` is the printed page, column and line where the word stands (`VPK15-Telugu:084-2-18`), with `-s2` for a sense and `-v1` for a listed spelling. It stays the same when a reading is corrected.

## What is not here

The book is in copyright and states no licence. This package has its words, places, cross-references and origins. It does not have the Telugu definitions, the text of the pages or the page images. The meanings are short English translations of the definitions, made for Jambu. To see the original of a row, take its `Scan` from the audit: `n101` is <https://archive.org/details/in.ernet.dli.2015.394946/page/n101>.

## How it was read

Two copies on archive.org, `in.ernet.dli.2015.394946` (318 pages) and `mandalikavruttip021236mbp`, are the same scan, and neither has a usable text.

- It was read twice with the Telugu text recogniser of volume 1 (`loay/pg-ocr-telugu-v1`, Apache-2.0), trained further on proofread lines of the series. The second reading used line images that had been cut and cleaned in another way. On lines that the model had not seen, 0.1% of the letters were wrong.
- Where the two differed, a list of known words and the grammar of the entries decided, and the doubtful lines were looked at in the page image.
- **Bold type.** The headwords are in a bold type in which this scan does not keep some letters apart: *na* and *va*, *sa* and *pa*, *nu* and *ma*, *ṭha* and *ra*. Both readings then make the same mistake. The order of the alphabet, the references to the same word in plain type, and a model of Telugu spelling trained on other texts showed where a letter did not fit. 465 headwords were corrected, and 545 other places in the text.

`Reading` in the audit says how a headword or spelling was confirmed: `twice` where both readings have it, `seen` by eye.

## Reading the entries

- **Lists of places.** This volume writes every number out, without dashes. It often prints a place twice, and the numbers are not always in order. The comma is sometimes missing: Telangana has 15 places, so `44` is 4, 4 there and `58` is 5, 8. The remarks give the 21 cases. Ten lists have a number that no place has and that cannot be divided; it is in the remarks and gives no tag.
- **Lists behind a spelling or a synonym.** In seven entries a spelling or a synonym has a list of its own. Its places were added to those of the entry (149-1-18, 151-1-23, 151-2-07, 158-1-17, 209-1-12, 213-2-16, 052-2-04).
- **A list without its region.** 033-2-16 has `(.31)`. Only the coast has 31 places, so it is read as the coast's.
- **Whole regions.** Five entries name a region and no number. Their tag is the region's, as in volume 1.
- **Synonyms without an entry.** 298 entries name a word that the volume has no entry for. It stands in the note (“syn. …”), since the book says nothing else about it.
- **References.** 103 entries have no definition and take the meaning of the word that they refer to.
- **Foreign words.** For 90 entries the book prints the foreign word itself, mostly English (*aibrō*: “Engl. eyebrow”). It stands in `Etymology` as printed.

## Spelling

`Native` is the printed spelling and `Form` its transcription by volume 1's `telugu.py`. Plain misprints that the order of the alphabet and the other entries show are put right, and the remarks give what the page prints.

## Places

The front matter lists the places with their taluk and district. 23 were visited for volumes 1 or 3 too and keep their dialect. 61 were found in GeoNames and three in Wikipedia. Six are placed at the nearest town that could be identified, the seat of their mandal or district (quality C): Cheedipudi, Budithi, Kattubadivaripalem, D. C. Palli, Pedda Chedugupadu and Anupuram. The book gives Budithi under Vizianagaram; the village known for its brass work lies in Srikakulam district.

The foreword says that the field workers went to 202 villages. The book lists 70, and no entry has a number beyond them. The informants, whom the book names with their age and caste, are not recorded here.

## Compounds

3,133 entries are compounds: *vaŋkāyaraŋgu* 'violet' is the colour (*raŋgu*) of the brinjal (*vaŋkāya*), and *rāgirēku* a sheet (*rēku*) of copper (*rāgi*). They lead to their parts and have no etymon of their own. A part is the entry that the volume has for it. Where it has none, or only a namesake, the number of the part's etymon in DEDR, DBIA or Turner stands in its place (`id:d1148`), or the address of a borrowed word in another dictionary; 1,400 compounds have such a part, and 528 of them have no other. A part was accepted where the meaning of the compound has the meaning of the part, or where the form leaves no doubt, and every pair was read with the meanings side by side.

70 compounds have a borrowed part that is no entry of the volume. Their `Etymology` names it as “with Engl. lace (Jambu, Claude Opus 5.6)”. They are not tagged as loans, because the word as a whole was made in Telugu. 33 of them lead to the borrowed word too; the others contain one that Jambu does not have.

## Links

The book prints no etymologies except the 90 foreign words, so all links are Jambu's own. A search listed the entries of DEDR, DBIA and Turner with a word of the same shape and a related meaning in Telugu, in another Dravidian language, in Sanskrit, Hindi, Marathi or Oriya. The candidates were read one by one. 1,187 links to DEDR and DBIA were accepted, where the form is the same but for the usual changes and the meanings clearly belong together. `links.csv` quotes the word that supports each. Through them, their headwords, parts and donors 5,164 of the 6,599 rows lead to an etymon or a donor that Jambu has. The last column of `links.csv`, `loans.csv` and `compounds.csv`, and the sixteenth of the installed row, name who made each link, in the way that [volume 1's notes](../vpk_agriculture_1974/README.md#links) explain.

**Loans.** Craftsmen's Telugu has many English and Hindustani words. 836 loans lead to an entry of the donor: 499 to Turner's dictionary, 199 to the Hindi and English words that Jambu keeps for the loans of other sources (`data/other/params`), 133 to Platts's dictionary of Urdu and seven others, and five to the DEDR entry of a southern word (*yāḷi*, the lion's head of a vina, *vēlu*, the spear of Subrahmanya, *koḍupu* 'drumstick', and *bāḍiśa* 'adze', twice). 1,120 name the donor in `Etymology`, 370 of them beside such an entry. What does not come from the book ends in “(Jambu, Claude Opus 5.6)”.

549 of the 3,191 rows that are neither a compound nor another spelling have no origin at all.

**Doubts.** These links were kept in spite of a doubt:

| | | |
|---|---|---|
| *addeka* 'bead necklace' | d95 | DEDR has Telugu *aḍḍigalu* 'ornament worn round the neck' |
| *tēma* 'dampness' | d2539 | *cemma*, *temma* 'moisture' |
| *suvva* 'iron needle', 'thin silver rod' | d2600 | *cuvva* 'twig' |
| *koṇḍi* 'bent handle' | d2151 | 'hook, catch' |
| *bēḍa* 'eighth of a rupee' | d4444 | as in Gwynn's dictionary |
| *sēva* 'natural colour of the wood' | d2802 | *cēva* 'heartwood, strength' |
| *kōḷḷu* 'legs of beds and chairs' | d2200 | as *kōḍu* 'leg of a cot' in the volume on baskets |

51 donors are marked “perhaps”. The least certain are Engl. *alizarin* for *aljēri* 'alum', *condemn* for *kaṇḍem* 'spoiling of figures that fall down', *polish* for *pyāles*, *cabasa* for *kipās*, a shaken coconut shell, and Hindi *jānamāz* for *jālīmā* 'prayer cloth'. *sarvīsu*, *saratsa*, *sarals*, *sirals* and *sarēṣgam* (eight entries), all words for gum or glue, may all be Hindi *sarēs*.

## Gaps

- **Pages 61 and 71** are missing from the scan, which has page 73 twice instead of the second. They had some 60 entries.
- **Page 33** has lost the right half of its first column. 16 headwords are gone; `not_installed.csv` has what the entries say about them.
- *kaṇḍem* (157-2-29) refers to itself in its first sense, which therefore has no meaning.
- Fourteen rows have no place, because the list is missing, cannot be read or has only a number that no place has.
- The figures (pp. 89–114, 130–142 and after p. 252) are not included.

## Reviews

Claude read the scan, translated the definitions, chose the links and did the reviews below.

- **Headwords.** All were compared with the order of the alphabet in their part, and with every reference to them. Each was also scored by the model of Telugu spelling with its doubtful letters exchanged.
- **Places.** Every number that only one reading has, every list that is out of order and every digit whose shape is doubtful was compared with the page. In a random sample of 160 lists there was no error.
- **References.** References that had been matched by likeness were compared with the entry found there, and so were the 450 that lead to no entry. Labels that the print runs together with the next word or sets behind a comma had hidden nine spellings and references.
- **Meanings.** The groups of entries that share a meaning although their definitions differ were read again, and so were the meanings that a model for comparing sentences of two languages (LaBSE) finds least like their definition.
- **Links.** 250 links were read once more beside the article that they lead to, and each origin number was compared by program with the letters that it stands for. The senses of one word were compared, and the 666 words that were still open were compared with the linked words of the same shape.
- **Compounds.** All were read with the meanings of their parts. In a random sample of 170 there was one error.
- **Second look (January 2027).** All words without an origin were compared with the dictionaries that had come into Jambu since, and all links were checked once more, together with those of volumes 1 and 3. The [review of volume 1](../../../../../source_checklists/20261231-krishnamurti-vpk-agriculture-review.md) says how.
- **Sample.** 93 rows drawn at random, the 40 of `sample.csv` among them, were compared with the page images: word, spellings, places, references and meaning. One meaning was wrong (201-2-15 *parimāṇam* 'measure, weight' had 'size'), and the synonyms without an entry were missing from the notes. Both are put right.
