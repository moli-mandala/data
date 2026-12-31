# Munda batch (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed for the nineteen files below. This is one review for
the whole batch, in the way of `20261025-iranic-extension.md`. Each package has its own README,
per-record audit, manifest and seeded sample.

## Sources

| Source | Keys | Stem `20261231-…` | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Donegan and Stampe 2004, *Munda Lexical Archive* | `DSSO` `DSGU` `DSKO` `DSJU` `DSRE` | `donegan-stampe-sora`, `-gutob`, `-korku`, `-juang`, `-remo` | `munda_lexical_archive_2004` | 23,260 | 14,726 |
| Living Dictionaries, snapshots of 2026-12-31 | `living-<name>2026` | `gutob-living`, `gta-living`, `ho-living`, `sora-living`, `remo-living`, `santali-living`, `korku-living` | `munda_living_2026` | 29,832 | 19,454 |
| Peterson 2009, *A Kharia-English Lexicon* | `PKED` | `peterson-kharia` | `peterson_kharia_2009` | 6,755 | 7,290 |
| Kobayashi, Murmu and Osada 2003, survey of Kherwarian dialects | `kobayashi2003kherwarian` | `kobayashi-kherwarian` | `kherwarian_kobayashi_2003` | 3,300 | 3,517 |
| *Linguistic Survey of India: Special Studies, Orissa*, 2002, eleven word lists | one for each list, such as `suresh2002bhumij` | `orissa-munda` | `orissa_munda_2002` | 2,750 | 2,826 |
| Nagaraja 1999, *Korku Language* | `nagaraja1999korku` | `nagaraja-korku` | `korku_nagaraja_1999` | 2,425 | 2,493 |
| Mahapatra, *Gta' Word List*, manuscript (*a* to *ɖ*) | `mahapatra-gta-ms` | `mahapatra-gta` | `gta_mahapatra_ms` | 1,345 | 1,304 |
| Minegishi and Murmu 2001, *Santali Basic Lexicon* | `minegishi2001santali` | `minegishi-santali` | `santali_minegishi_murmu_2001` | 1,266 | 1,262 |
| Osada 1991, Father Ponette's Turi vocabulary | `osada1991turi` | `osada-turi` | `turi_osada_1991` | 515 | 525 |
| **All** | | | | **71,448** | **53,397** |

Rows by language: Gutob 10,303, Gtaʔ 7,846, Sora 7,558, Kharia 7,540, Korku 5,458, Ho 4,079,
Santali 3,405, Remo 2,606, Juang 2,160, Mundari 1,653, Turi 525, Gorum 264.

### Licences

| Source | Terms |
|---|---|
| Munda Lexical Archive | The archive's own terms, which allow reuse under the same terms (`LICENSE` in the package). |
| Living Dictionaries | No Creative Commons licence. Reuse rests on the permission that this repository recorded on 2026-09-27. |
| Minegishi and Murmu 2001 | CC BY 4.0. |
| Peterson 2009 | “All rights reserved”. The installed rows hold words and meanings; neither the PDF nor its text is kept, and the audit has only checksums of the definitions. |
| Osada 1991; Kobayashi et al. 2003 | In copyright and free to read. Words and meanings only; the PDFs are not kept. |
| Nagaraja 1999 | In copyright. Read from SEAlang's digital copy, which states no licence of its own. |
| Mahapatra | Unpublished manuscript. Read from SEAlang's digital copy, which states no licence of its own. |
| Orissa survey 2002 | A publication of the Government of India without an explicit licence. The scan is not kept. |

## What became of the 71,448 records

| Result | Records |
|---|---:|
| Read as an entry of its own | 48,688 |
| Repeats another entry of the same source in form and meaning; the row cites both | 3,639 |
| Copy of a compound under another of its headwords (archive) | 5,559 |
| Juang and Remo forms that Jambu has from Pinnow 1960 and Bhattacharya 1968 (archive) | 3,307 |
| Copied from Bhattacharya 1968 (Remo Living Dictionary) | 2,798 |
| Example sentence or clause | 4,915 |
| No meaning given, or only a heading, affix or comment | 1,643 |
| Cross-reference, which adds a variant where the target lacks it (Peterson) | 809 |
| No usable form, or no answer printed | 90 |

The rows carry notes (10,372), statements on origin or cognates (5,510), the tag `loanword` (4,285),
two or more citations (3,627), variant links (4,584), a dialect tag (15,342), a separate phonemic
form (5,066), a native spelling (1,330), the headword that a phrase belongs to (1,359) and the tag
`uncertain` (1,211).

## How the rows were checked

- **Against the print.** All 3,300 cells of Kobayashi et al. were compared by eye with the printed
  tables, and every Kharia entry with the text of the lexicon. Osada, Minegishi and Murmu and the
  Orissa lists were keyed from the printed pages and then compared with SEAlang's copies; the package
  READMEs say how often the copies differ.
- **Seeded samples.** Every package keeps the 20 records of its own seeded sample. Beyond these, four
  fresh samples were read with their source records: 380 rows (seed 31122026), about 290 rows of the
  archive (seeds 20270101 and 20270102), 280 rows of the archive, Kharia and the Living Dictionaries
  (seed 20270103) and 120 rows of the six smaller sources (seed 20270104). The first two found
  systematic errors, which were repaired in the importers: second senses printed after the compounds
  of the first, doubts that belong to one item of a list, and remarks that are only forms. The last
  two, 400 rows, had no wrong form or meaning.
- **Screens of all rows.** Whole-file searches for unbalanced brackets, letters outside each sound
  profile, glosses that are only a grammar label, and source words left inside an English gloss.
  These found rare damage that samples miss, such as Kharia *main susray*, whose gloss read “conj”
  instead of “honor”.

## Transcription decisions to review

Each file has an explicit sound profile: fourteen new ones in `conversion/`, all registered in
`profile_policy.py`. A Munda specialist may want to look at these choices:

- **Orissa survey, `ch`.** Kept as printed, because several lists also write it for plain *c*.
- **Archive, Gutob `Y`; Sora `+` and `U`.** Shown as *y*, *ɨ* and *u*. The evidence for the other
  letters is in the package README; for these three it is thin.
- **Plain *h* after a glottal stop or *ṛ*.** Gtaʔ *bhaˀ*, Santali *ṛh* and four Turi words are read
  as two sounds, not as aspirates.
- **Kobayashi et al.** Stress marks are dropped. The raised vowel after a final glottal stop is the
  release that the authors describe, and it stays a raised letter.
- **Gtaʔ Living Dictionary.** 935 entries come from a transcriber who writes *j* for the affricate that
  the rest of the dictionary writes *dʒ*. They get a phonemic form with *dʒ*.

## Etymology

Links repeat what a source says; none was inferred from similarity. 302 rows point to an etymon that
Jambu already has. The links of 116 records rest on Rau 2019, who cites them under his Proto-Munda
etyma. 126 Turi rows rest on Osada's own references: 37 through a Pinnow set that Rau lists, and 89
to a Proto-Kherwarian form of Munda 1968. All are in `munda_batch_2026/links.tsv`.

The 116 excerpts that Jambu had for Rau's records in `data/munda/forms.csv` are removed, since the
full entries replace them. Eight stay, because their record could not be found or could be linked to
only one of two etyma: Kharia under m10, m13, m76, m93 and m115, Gutob m115, Korku m66, Juang m91.

In the compiled table the 116 excerpts were 119 words. 31 of them keep their public ID, because form
and meaning did not change. The IDs of the other 88 redirect to the full entries through
`data/other/form_aliases/20261231-munda.csv`. Such excerpts never had a source key, so
`source_key_aliases.py` now also takes a retired word by its public ID.

Statements on borrowing keep the certainty of the source. Peterson's `<` reads “Probably borrowed;
compare …”, and a doubtful one “Perhaps …” without the tag `loanword`. No borrowing edge is written.

## Not resolved

- Nagaraja and Mahapatra could only be read from SEAlang's copies, so slips there cannot be told from
  slips in the originals. Mahapatra's copy stops at the letter *ɖ*.
- 248 of the 1,304 Mahapatra rows are tagged `uncertain`, because the copy queries them.
- The archive does not explain the witness letters of its Sora file, nor `H` in its Remo file.
- Misspelt English in the Living Dictionaries is kept as it stands there.

## Languages and dialects

No new language was needed. 31 dialects are new in `cldf/dialects.csv`: one for each list of the
Orissa survey (11), the villages of Kobayashi et al. (11; one of the twelve is a dialect that Jambu
already had), Nawni for the Turi list, and the dialect labels of the Living Dictionaries (6) and of
the archive's Juang file (2). The `Location` column names the place as the source does. No source gives
coordinates, so none are entered.

## Build and tests

- **Full build.** `make all` ended without an entry in `errors.txt`. The compiled table grows from
  1,041,285 to 1,094,563 rows. A comparison of every field with main's table shows that all 53,397
  rows arrive with their form, meaning, citation, notes, tags and links. The one difference is that
  20 notes that were only a grammar label became tags. Nothing else changes, apart from what pull
  requests 18 and 19 changed before a rebuild of `cldf/`.
- **Redirects.** They were added after that build, by running its redirect step on its own tables. All
  88 lead to an active word.
- **Tests on the built tables.** 3,621 tests, of which 176 fail. The same 176 fail on main at `cfbb9cbc`,
  where two more fail until `cldf/` is rebuilt. The 77 new tests pass.
- **Profiles and settings.** `source_meta.py` passes, and `profile_policy.py check` reports the 34
  violations in 8 older profiles that it reports on main.
- **Browser database.** A trial build in a scratch folder succeeded. It has 187.6 MB, and 69.1 MB when
  packed as the app packs it. Release v40 has 180.7 MB and 66.6 MB; the app's packing script refuses
  70 MB or more.

## Gates not run

- The compiled tables in `cldf/` are not committed, as in pull requests 18 and 19.
- The browser database was not refreshed or inspected, because that is done on request.
- `audit_source_ingestions.py` was not run. Its checklists have been out of date on main since
  2026-09-27, and a run rewrites a 62 MB archive.
