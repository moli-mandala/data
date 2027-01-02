# Dakshinamurthi 1992: Telugu words of basket-making and related crafts, village by village

Poranki Dakshinamurthi (editor and compiler), *Māṇḍalika Vṛttipadakōśam (A Dialect Dictionary of Occupational Vocabularies): Mēdara - sambandhita vṛttulu / Basket Weaving and Other Occupations* (Hyderabad: Telugu University, February 1992, publication 124). It belongs to the series whose first volume, on farming, DEDR quotes as VPK. That one is in [`vpk_agriculture_1974/`](../vpk_agriculture_1974/README.md), and its rules hold here too. The volume on fishing, [`vpk_fisheries_1991/`](../vpk_fisheries_1991/README.md), added the lists of compounds. This file says what is different.

**The number of the volume.** The book prints none. The Library of Congress counts it as volume 6 ([LCCN sa64001943](https://id.loc.gov/resources/instances/4058834.html)), and the citation key `VPK6-Telugu` follows that.

The words come from 73 towns and villages: 31 on the coast, 31 in Telangana and 11 in Rayalaseema. Each word is printed with the numbers of the places where it was heard. The book describes the work of the Mēdari, who make baskets, winnowing fans, screens, cots and houses of bamboo, and the work with date-palm leaves, sedge, palmyra leaves, coir, leaf ribs, cane and bast fibre. Its 5,956 entries stand in one alphabet on pp. 1–286; drawings follow.

| Rows | |
|---|---:|
| headwords (4,717), and numbered senses with places of their own | 5,956 |
| spellings that an entry only lists | 1,866 |
| **Rows** | **7,822** |
| faded headwords (see below), not installed | 5 |

## Files

| File | What it is |
|---|---|
| `entries.csv` | the reviewed table: one line for each entry, in Telugu script, with its places, spellings, references and an English meaning |
| `places.csv` | the 73 places with the printed numbers and names, coordinates and where these come from, and the three regions |
| `compounds.csv` | the 3,542 entries that are compounds, with their parts |
| `links.csv`, `link_candidates.csv` | the links to DEDR and DBIA with the word that supports each, and all that were considered |
| `loans.csv` | 389 borrowed words and compounds with a borrowed part: the donor word as text, its entry in Jambu, or both |
| `not_installed.csv` | the five words that are not installed, and why |
| `import_source.py` | sets volume 1's importer to this volume, through [`vpk_series.py`](../vpk_series.py), and writes the installed file and the three below |
| `audit.csv` | one line for each row: scan page, reading, meaning and its origin, relation, places, link, other candidates, remarks |
| `sample.csv`, `manifest.json` | a random sample of 40 rows; counts and checksums |

```sh
make ingest SOURCE=20270102-dakshinamurthi-vpk-baskets
```

This needs no network. An `Entry_Key` is the printed page, column and line where the word stands (`VPK6-Telugu:264-2-35-s1`), with `-s2` for a sense and `-v1` for a listed spelling. It stays the same when a reading is corrected.

## What is not here

The book is in copyright and states no licence. This package has its words, places, cross-references and origins. It does not have the Telugu definitions, the text of the pages or the page images. The meanings are short English translations of the definitions, made for Jambu. To see the original of a row, take its `Scan` from the audit: `n36` is <https://archive.org/details/in.ernet.dli.2015.492081/page/n36>.

## How it was read

The only scan that was found, `in.ernet.dli.2015.492081` (361 pages), is in plain black and white and has no usable text.

- It was read twice with the Telugu text recogniser of volume 1 (`loay/pg-ocr-telugu-v1`, Apache-2.0), trained further on proofread lines of the series. The second reading used line images that had been cut and cleaned in another way.
- Where the two differed, a list of known words and the grammar of the entries decided, and the doubtful lines were looked at in the page image. 366 headwords were corrected, and some 1,200 other places in the text.
- **Entries that repeat each other.** An entry that refers to another (“see X (3)”) also repeats the words of its definition, and X lists it as a synonym. So the references, the definitions and the lists of synonyms correct each other. They also restored most of the text in the columns where the print is faded (pp. 19, 33, 36, 37, 40, 67, 131, 178, 179, 182, 183, 187, 190, 195 and 198).
- **Look-alike letters in the spellings.** Both readings had a wrong letter in 69 of the 1,870 spellings that the entries list. The recogniser's second choices, set beside the headword and the usual changes of sound, showed them.
- **Village numbers.** About one digit in a hundred was wrong in both readings. A small network that was trained on the digits of this book found them. Some 160 dashes of ranges such as `2-5` are lost in the scan; the distance between the digits shows them.

`Reading` in the audit says how a headword or spelling was confirmed: `twice` where both readings have it, `seen` by eye.

## Reading the entries

- **The vowel æ.** Like volume 1, the book writes [æ] and [ǣ] with a bar under *e* and *ē*: `జే̱పు` is *jǣpu* 'basket put over hens'. `Native` keeps the bar as U+0331. 106 rows have the vowel. The book is not consistent, so one word can stand with the bar on one page and without it on another; the rows follow the page.
- **Numbers that no place has.** Thirteen lists have one, such as Rayalaseema 16 (there are 11). It is in the remarks and gives no tag.
- **Numbers that cannot be read.** In 22 entries one number or more is lost. The others stand.
- **Numbers without their region.** In four lists the letter of the region is missing before some numbers. These are in the remarks and give no tag.
- **Entries without places.** 50 rows have none: in 31 cases the print names no village, and in the others the numbers are lost or belong to no place.
- **Whole regions.** Thirteen entries name all three regions and no number. Their tags are those of the regions, as in volume 1.
- **Senses that share a list.** Where two numbered senses have one list of places after the second, they are one row with both meanings.
- **References.** 401 entries have no definition and take the meaning of the word that they refer to.
- **Synonyms without an entry.** Eight entries name a word that the volume has no entry for. It stands in the note (“syn. …”).
- **Origins in the book.** For 448 entries the book prints an origin: English (100), Hindustani (77), Sanskrit (28), and for the others the Telugu words that the headword is made of (*aḍugu + īne*). They stand in `Etymology` as printed, with the sounds transcribed. An origin that the book prints before the first sense belongs to all senses.
- **Misprints.** Ten plain misprints that the order of the alphabet and the other entries show are put right. The remarks give what the page prints.

## Spelling

`Native` is the printed spelling and `Form` its transcription by volume 1's `telugu.py`. In some words this volume writes *k* and *t* where the others have *g* and *d* (*seka* 'heat', *suta* 'tip', *mokam* 'mouth of a fish trap', from Sanskrit *mukha*). These stand as printed.

## Places

The front matter lists the places with their taluk and district. 39 were visited for volumes 1, 3 or 15 too and keep their dialect; 34 are new. Five places are marked quality C: Kullayipalli, Angadipeta, Jella and Gotapur stand at the nearest town that could be identified, and Ramnagar is taken to be the quarter of Hyderabad. The informants, whom the book names with their age and caste, are not recorded here.

## Compounds

3,542 entries are compounds: *kommukarra* is the bamboo rod (*karra*) of the front edge (*kommu*) of a winnowing fan. They lead to their parts and have no etymon of their own. A part is the entry that the volume has for it. Where it has none, or only a namesake, the number of the part's etymon in DEDR, DBIA or Turner stands in its place (`id:d1148`); 1,212 compounds have such a number. A part was accepted where the meaning of the compound has the meaning of the part, or where the form leaves no doubt, and every pair was read with the meanings side by side.

92 entries have a borrowed part that the book does not name. Their `Etymology` names it as “with Hind. agarbattī (Jambu, Claude Opus 5.6)”. They are not tagged as loans, because the word as a whole was made in Telugu. 77 of them lead to the borrowed word too, and so do 27 compounds whose borrowed part the book names itself (“< Hind. tarājū”): it stands in the dictionaries of Platts (`platts1884:p0315:e015`) or McGregor, in the lists of donors (`id:loan-munda-dana`), or in Turner. Two lead to the entry *kirāsu* 'cross' of the volume. The other 13 contain words such as Engl. *paper* and *quality*, which Jambu does not have.

## Links

The etymologies in the book are only those 448, so most links are Jambu's own. A search listed the entries of DEDR, DBIA and Turner with a word of the same shape and a related meaning in Telugu, in another Dravidian language, in Sanskrit, Hindi, Marathi or Oriya. The candidates were read one by one. 1,049 links to DEDR and DBIA were accepted, where the form is the same but for the usual changes and the meanings clearly belong together. At the end the meaning of every link was compared with the text of its article once more. That took out two namesakes: *balla* 'wooden board', which other dictionaries have under DEDR 3995 although that article is about the spleen alone, and *nakku* 'ploughshare' under 'to hide, crouch' (3620). Each word was also compared with the words of the same form and meaning in the other Telugu sources (Gwynn's dictionary, DEDR, and volumes 1, 3 and 15), and where the origins differed, both were read again. `links.csv` quotes the word that supports each link. Through the links, their headwords, parts and donors 6,695 of the 7,822 rows lead to an etymon or a donor that Jambu has.

**Who says so.** The last column of `links.csv`, `loans.csv` and `compounds.csv` names the source of each link, and it goes into the sixteenth column of the installed row (`Link_Source`). `dedr[entry 48];claude-opus-5-6` means that Claude Opus 5.6 worked the link out and DEDR's entry 48 supports it. A loan names the dictionary that has the borrowed word, such as `platts1884[p. 482, entry 29]` for Hindi *ḥauẓ* 'tank'. `claude-opus-5-6` alone means that no published work supports the link, as for the parts of a compound, and for a borrowed word that Jambu knows only from a book on a third language that borrowed it too (English *table* in word lists of Munda languages). Where the book prints the origin itself, `VPK6-Telugu[p. 1]` stands first. What Jambu adds as text in `Etymology` ends in “(Jambu, Claude Opus 5.6)”.

**Loans.** 261 loans lead to an entry of the donor: 190 to Turner's dictionary, 38 to words in Platts's and McGregor's dictionaries and three others, 31 to the Hindi, English and Portuguese words that Jambu keeps for the loans of other sources (`data/other/params`), and two to the DEDR entry of a southern word (*ēti* 'winnowing fan' and *bombu* 'bamboo pole').

691 of the 2,085 rows that are neither a compound nor another spelling have no origin at all. Among them are common words of the craft, such as *pēḍu* 'strip of bamboo', *gaccam* 'step of the weave' and *maṇḍa* 'twig'.

**Doubts.** These links were kept in spite of a doubt:

| | | |
|---|---|---|
| *maṭṭu* 'bottom of a basket' | d4660 | DEDR has Telugu *maṭṭu* 'limit, bound, measure' |
| *peṇḍe*, *peṇḍem* 'raised band woven round a basket' | d4399 | *peṇḍemu* 'anklet' |
| *moṇḍe* 'thick back of a knife', *moṇḍem* 'grip' | d5114 | *moṇḍemu* 'headless trunk, stump' |
| *kōḍu* 'leg of a cot' | d2200 | *kōḍu* 'rivulet, branch of a river'; other languages have 'horn', 'branch' and 'log' |
| *mērava* 'agreed share of the crop' | dbia303 | *mēra* 'boundary, limit' |
| *mogi* 'bamboo shoot' | d4893 | *mogga* 'bud' |
| *rēka* 'palm-leaf bucket' | d5173 | *rēku* 'petal' |
| *atuku* 'strips cut off as waste' | d145 | *atuku* 'to join; joint, patch' |
| *peŋku* 'bound part round a winnowing fan' | d4385 | *peṅku* 'tile, broken piece of pot' |
| *buṣi*, *būṣi* 'white powder on a young bamboo' | d4357 | *bū̃ju* 'mould, mildew' |
| *toṭṭela* 'tower-like dome hung before the goddess's temple' | d3486 | *toṭla* 'cradle' |

25 rows have a donor marked “perhaps”. The least certain are Skt. *sādhana* for *sādanam*, a good kind of bamboo, Skt. *āyudha* for *vāyidam* 'sharpness', Hind. *jhā̃p* for *jǣmpu* 'basket put over hens' and Hind. *sarrāf* for *sarābulu* 'blacksmiths'.

## Gaps

- **Faded headwords.** One headword on p. 37, two on p. 179 and two on p. 182 cannot be read. `not_installed.csv` has what the entries say about them.
- **Page 280** has lost about two lines at the foot of each column. In the first the headword *sāsānamveduru* was restored from its twin. In the second the last villages of the first sense of *sibbi* 'strainer lid' (280-2-37) and some synonyms of the second are gone.
- The left edge cuts the first letters of headwords on pp. 17, 46, 99, 145, 177 and 193. The references, the order of the alphabet and the definitions gave them back.
- The drawings (pp. 288–325) are not included.

## Reviews

Claude read the scan, translated the definitions, chose the links and did the reviews below.

- **Headwords.** All were compared with the order of the alphabet, and with every reference to them. 724 were also compared with their own spellings.
- **Meanings.** All entries with the same Telugu definition have the same English meaning, and entries with the same meaning but different definitions were read again. In two random samples of 36 entries all meanings and village numbers were right.
- **Links.** 125 links were read once more beside the article that they lead to, and none was wrong. All loans were read beside their donors. Each origin number was compared with the letters that it stands for, and the 1,121 words that were still open were compared with the linked words of the same shape. At the end every word without an origin was set beside the linked words of all sources that are spelled like it or like one of its spellings; that gave five origins, such as *ṭirri* 'fish basket' (d3262). The second look at volumes 1, 3 and 15 in January 2027 gave 39 more rows an origin. The [review of volume 1](../../../../../source_checklists/20261231-krishnamurti-vpk-agriculture-review.md#second-look-2027-01-02) describes it.
- **Compounds.** All were read with the meanings of their parts. In a random sample of 170 one part was wrong, one was missing and two were a namesake. The same mistakes were then searched for everywhere.
- **Sample.** The entries of the 40 rows of `sample.csv` were compared with the page images: word, spellings, places, references and meaning. The headwords, places, references and meanings were right. Three spellings had a wrong letter and one was missing. After that all 1,870 listed spellings were checked as described above.
