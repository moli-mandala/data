# Languages of Sindh and Kutch (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed for the nine files below. This is one
review for the whole batch, in the way of `20261231-munda-batch.md`. Each package has its own README,
per-record audit, manifest and seeded sample. The purpose of the batch is a comparison with Kholosi.

## Sources

| Source | Key | Stem `20261231-…` | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Neela 1977, thesis on the Kachchhi of the Halai Bhatia, Jamnagar | `neela1977halai` | `neela-halai` | `neela_halai_1977` | 3,152 | 2,807 |
| Grainger and Grainger 1980, survey of the languages of Sindh, 22 lists | `grainger1980sind` | `grainger-sind` | `grainger_sind_1980` | 2,681 | 2,350 |
| Rohra 1966, thesis on the Kachchhi of Mandvi | `rohra1966kachi` | `rohra-kachi` | `rohra_kachi_1966` | 2,174 | 1,414 |
| *Linguistic Survey of India* VIII.1, 1919: Sindhi, Lasi, Lari, Kachchhi, Khetrani | `grierson1919lsi8` | `grierson-sindhi` | `grierson_sindhi_1919` | 1,803 | 1,243 |
| *Memoni Living Dictionary*, snapshot of 2026-12-31 | `living-memoni2026` | `memoni-living` | `memoni_living_2026` | 505 | 486 |
| *Linguistic Survey of India* XI, 1922: the Odki of Kutch | `grierson1922lsi11` | `grierson-odki` | `grierson_odki_1922` | 293 | 236 |
| Baloch 1990, *History of the Sindhi language and literature*: the Jatki of Sindh | `baloch1990sindhi` | `baloch-jatki` | `baloch_jatki_1990` | 129 | 131 |
| Amin and Ali 2021, Lasi beside standard Sindhi | `amin2021lasi` | `amin-lasi` | `amin_lasi_2021` | 114 | 107 |
| Al Jahdhami 2017, the rest of his Zadjali list | `zadjali` | `jahdhami-oman` | `jahdhami_oman_2017` | 100 | 34 |
| **All** | | | | **10,951** | **8,808** |

Rows by language: Kachchhi 4,308, Sindhi 574, Khetrani 497, Odki 487, Memoni 486, Lasi 357, Marwari 288,
Parkari Koli 233, Wadiyara Koli 212, Dhatki 199, Balochi 137, Kachi Koli 129, Vaghri 128, Gujarati 125,
Brahui 125, Siraiki 123, Sansi 123, Jatki of Sindh 122, Bagri 121, Zadjali 34.

### Licences

| Source | Terms |
|---|---|
| *Linguistic Survey of India* VIII.1 and XI | Public domain. |
| Amin and Ali 2021 | CC BY. |
| Memoni Living Dictionary | No Creative Commons licence. Reuse rests on the permission that this repository recorded on 2026-09-27. |
| Neela 1977; Rohra 1966 | Theses, read from archive.org. The uploader of Neela's scan marks it CC BY-NC-SA 4.0. Words and meanings only; the scans and the theses' sentences are not kept. |
| Grainger and Grainger 1980 | Typescript without a statement of rights, read from archive.org. Words and meanings only. |
| Al Jahdhami 2017 | Free to read on the journal's site. Words and meanings only. |
| Baloch 1990 | In copyright, read from archive.org. Words and meanings only. |

## What became of the 10,951 records

| Result | Records |
|---|---:|
| Read | 8,775 |
| Form of a verb that the list has in another entry, or a compound tense | 1,017 |
| In Jambu already: the Survey's volume I, part 2 (439), and the older Zadjali file (66) | 505 |
| Case or number of a noun that is installed in its basic form | 252 |
| The same word as another entry of the source | 126 |
| Urdu list of the survey of 1980, a control | 122 |
| Sentence of the Linguistic Survey; its new words are taken from `sentence-words.tsv` | 110 |
| Comparison, “better than he” | 20 |
| Name of a person, a god or a place | 20 |
| No meaning, no answer or not legible | 4 |

The number of rows differs from that of the records read, because some entries hold two words or two
spellings, and because a word that several places of one language share is one row.

The rows carry notes (710), a dialect tag (7,143), variant links (123), a native spelling (116), a
separate phonemic form (85), two or more citations (44) and the tag `uncertain` (278).

## How the rows were checked

- **Against the print.** Every list was typed from page images and compared with them a second time. Where
  a scan has a text layer, it served to look for gaps and misread meanings; no form comes from it.
- **Seeded samples.** The 20 rows of each package's sample were compared with the print, 180 in all. One had
  a wrong word class. Later corrections drew a new sample from Neela's thesis; its 20 rows agree with the
  print as well.
- **Meanings beside origins.** 6,573 linked words of a trial build were compared with the meaning of their
  entry. For 3,320 no word of the meanings agreed. About 1,490 of these could not be explained by a synonym
  and were read one by one; some 20 links or meanings were wrong.
- **Words beside words.** The links were compared across the nine sources (the same form and meaning under
  two origins) and with the words that Turner himself lists for the same language or its neighbours, among
  them his 140 Khetrani and 939 Kachchhi words. 195 links changed. Samples had shown none of these errors.
- **Sounds that show a loan.** Lists of all words with a sound that their language has lost in inherited words
  (see below) changed 184 more links, 118 of them to Gujarati. The entries stay nearly always the same; what
  changed is that the word is now a loan. This was done after the builds described below.
- **Screens of all rows.** The tests look for open brackets, letters outside each sound profile, languages,
  dialects and tags that are not registered, and words that one source has twice.

## Transcription decisions to review

Each file has an explicit sound profile. Nine are new, and the Odki and Khetrani lists use `grierson-lsi`.
A specialist may want to look at these choices:

- **Implosives in the survey of 1980.** It says that its `ɗ` in the Dhatki and Marwari lists is probably `ᶑ`.
  It stays `ɗ`, as printed.
- **Doubled letters in Grierson.** `bb jj ḍḍ gg` are the implosives ɓ ʄ ᶑ ɠ in Sindhi and Lasi, as he explains,
  and long consonants in Khetrani and Kachchhi.
- **The two theses.** `ə` is short a and `a` long ā. Neela's `i` and `u` stand for short and long vowels alike
  and are written *i* and *u*; Rohra's are long, because he has `ɪ ʊ` for the short ones.
- **Memoni.** `th` stays as it is, because it stands for t, tʰ and ṭʰ alike. Long vowels follow the spelling
  (`aa ee oo`), which often leaves the length out.
- **Lasi of 2021.** A plain `t` or `d` stays plain, although the article mostly means the retroflex sound.
- **Jatki.** `δ` (ذ) is written ð and `ɗ` (ڏ) ᶑ. Vowels without a sign in the print are named in the notes.

## Etymology

The sources give no origins. All links were assigned here:

| | Words |
|---|---:|
| Inherited, linked to an entry | 5,805 |
| Loans | 1,664 |
| Second forms, which take the origin of their main form | 123 |
| Open | 1,216 |

- **Evidence.** `links.csv` in each package names the word that shows the link, mostly Turner's own word of the
  same or a neighbouring language. Where an entry has sections, the link goes to the section of that word, and a
  word of one shape stands under the same section in every list. Only a Kachchhi word that Turner has too follows
  him where he has it elsewhere (*camṛi* 'skin' 4701-3, in the other languages 4701-2). In
  Brahui the entries are those of DEDR, in Balochi those of Cheung's dictionary of Iranian verbs.
- **Loan or inherited.** Where Turner lists the same word of the language as inherited, it is inherited here
  too, unless its form speaks for a loan: a kept *s*, *d*, *t*, *n* or *m* between vowels, a final long *-ā*.
  `tr` is kept in Kachchhi, Khetrani and Siraiki and does not show a loan there.
- **Gujarati words in Kachchhi.** Kachchhi has *r* or *ṛ* for an old *l* between vowels and a voiced stop after a
  nasal, as Sindhi has. So *ḷ*, a kept *l* (*pʰal* 'fruit') and a kept voiceless stop (*kā̃ṭo* 'balance') show
  words that came from Gujarati or Hindi. 118 words are marked as Gujarati by these signs. Others that have no such
  sign still stand as inherited.
- **Marwari and the Koli languages** have *h* or *x* for old *s*, so *s* shows a loan there.
- **Lenders.** Sanskrit 525, Persian 445, Arabic 321, Gujarati 118, English 99, Hindi 79, a neighbouring
  Indo-Aryan language that cannot be named 25, Balochi 22, Portuguese 18, Sindhi 6, Marwari 3, Marathi 2, Munda 1. Arabic words that
  came through Persian are labelled Arabic.
- **Source words.** 778 loans hang on the entry of their source word. The others have the tags and the reason,
  because Jambu has no entry of their source word. Persian and Arabic words are not hung on the Hindi words that
  Jambu uses as lenders for Munda, Shina or Dameli, since nothing shows that they came through Hindi.
- **Uncertain** links have the tag `uncertain`; 278 rows have it, some of them for an uncertain reading.

Choices that somebody else might make differently:

- Words for 'seed' with *j* (Kachchhi *bijj*) stand under 9261 *bījya*, those without it under 9250 *bī́ja*.
- *dar* 'door' is the Persian word outside the far Northwest.
- Kachchhi *dhɨrj-* 'to fear' stands with Sindhi *ḍrijaṇu* (6373), although Turner has Kachchhi *dhrajṇū* under
  6863.
- The present of 'to be' without *h* (Kachchhi *ay*, Memoni *aiy*) stands with Sindhi *āh-* (1031), the past with
  *v-* under 9416 *bhávati*.
- Vaghri *keri* 'mango' is a loan from Munda, and the caper bush (2805) is named as the second possibility. This
  is Aryaman's decision of 2026-12-31 for the word in other languages.

## Not resolved

- **1,216 words without an origin.** Many are words that Turner lacks: *kadā* 'when', *keru* 'who', the genitive
  *jo*, *khe* 'to'. Others are compounds and local words.
- **The second origin of *keri*.** It needs a row in the etymology sidecar, which can only name a permanent ID,
  so it waits for the next rebuild of the tables.
- **A misnumbered entry of Turner.** Sindhi *jjē̃bhū* 'wasp' belongs to 5565 *\*ḍēhmu* 'hornet'. The digital text
  prints that number as 5065, so `data/cdial/cdial.csv` has its eight words under an entry for 'mark of
  punctuation'. The word stays open and that file is not changed here.
- **An older row.** Khetrani *jʰoṛ* 'cloud' from another list (`20220913-khetrani.csv`) stands under 5239
  *jīvá* 'living'. It probably belongs to 5329, like Lahnda *jhaṛ* 'large cloud'.
- **Jatki.** Baloch lists what differs from Sindhi, so his words do not measure how close the two are. One word
  is not legible.

## Languages and dialects

- **Seven new languages:** Lasi, Memoni, Kachi Koli, Parkari Koli, Vaghri, Odki and the Jatki of Sindh. All but
  the last have a Glottocode. Lari stays a dialect of Sindhi.
- **27 new dialects:** 23 for the places of the survey of 1980, and one each for the Halai Bhatia of Jamnagar,
  Mandvi, the Od of Kutch and the Sindhi of Kohistan, which Baloch names beside Jatki. Coordinates are those of
  the towns.
- **Sansi** had the clade “Other”. The build turns every link from outside the Indo-Aryan clades to an
  Indo-Aryan entry into a loan, and so a trial build showed 109 inherited Sansi words as loans. Glottolog puts
  Sansi with Eastern Panjabi, so its clade is now Punjabic. Kanjari, Bote and Lahul Lohar still have “Other”.

## Build and tests

Two complete builds were compared: `main` at 52e70949 without the batch, and the batch at 992f893e merged with the
same `main`.

- `cldf/forms.csv` grows from 1,888,405 to 1,897,213 rows. The 8,808 new rows are exactly those of this batch. No
  older row is gone, and none has changed.
- `cldf/edges.csv` grows from 1,074,911 to 1,081,608 rows, and none is removed. Languages grow from 617 to 624 and
  dialects from 2,512 to 2,539.
- In `cldf/derivations.csv` 21 older Gujarati, Sindhi and Siraiki words get another derivation (such as Gujarati
  *lahevũ* under 10948). Their origin is the same, but the step that looks for the ending of a word picks another
  one. The likely reason is that it counts how often an ending occurs in a language, which was not followed up. The
  alignments of the same words change with them.
- The inherited Sansi words of the survey arrive as inherited, which needed the clade `Punjabic` (see above).

The whole test suite ran on the tables of the second build, in 12 parts: 5,313 tests passed, 30 were skipped, and 3
failed. Of the three,

- `test_reference_metadata_is_complete` found `grainger1980sind` without the institution that a report needs. No
  institution issued it, so it is now a typescript (`@misc`). The test passes since.
- `test_every_used_reference_has_provenance` passes on the same tables once `make_refs.py`, a later step of
  `make all`, has run.
- `test_every_installed_ingestion_unit_has_a_fresh_checklist_copy` waits for `audit_source_ingestions.py`, the last
  step of `make all` (see below).

After the merge with `main` at 41133c10 and the last corrections of origins the 58 tests of this batch, those of the dialects, the coordinates, the sound
profiles, the source checklists and the meanings, and the two on references pass with the committed tables.
`source_meta.py` and `profile_policy.py check` find nothing. The new rules for shown meanings (`gloss_policy.py`)
leave all 8,808 meanings as they are.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run. Its checklists would name the whole rebuild, which waits. The nine
  files are registered there.
