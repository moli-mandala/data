# Munda etyma (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed for David Stampe's "Munda Etyma" (`stampe1985etyma`),
which links Munda words that Jambu already has. The package README,
`data/other/forms/raw_data/munda_etyma_1985/README.md`, describes the file, the table of decisions
and the matching rules. This review gives the result, the checks, and the older data that changed.

## Result

| | |
|---|---:|
| Cognate sets read | 1,184 of Stampe, and 84 of Pinnow that Stampe does not name |
| New entries | 260 headed by a cited word, and 2 Proto-Kherwarian forms |
| Words that got an etymon | 13,820 |
| Proto-Kherwarian entries that got an older entry above them | 232 of 920 |

Words that have an etymon, directly or as a variant or derivative of a word that has one:

| Language | Words | Before | Now |
|---|---:|---:|---:|
| Kharia | 14,483 | 370 | 1,803 |
| Gtaʔ | 11,366 | 111 | 404 |
| Gutob | 11,068 | 188 | 662 |
| Sora | 10,127 | 265 | 1,376 |
| Ho | 9,637 | 169 | 2,152 |
| Korku | 8,929 | 161 | 940 |
| Santali | 8,284 | 1,156 | 3,318 |
| Gorum | 8,137 | 107 | 368 |
| Koda | 7,727 | 0 | 587 |
| Remo | 7,178 | 146 | 656 |
| Mundari | 6,630 | 253 | 2,560 |
| Birhor | 4,822 | 79 | 923 |
| Juang | 4,606 | 122 | 305 |
| Korwa | 4,524 | 93 | 648 |
| Mahali | 3,435 | 17 | 523 |
| Asuri | 3,194 | 1 | 367 |
| Kodaku | 2,388 | 0 | 314 |
| Turi | 1,487 | 129 | 285 |
| Pre-Mundari, Kol, Birjia | 1,483 | 970 | 1,068 |
| **All** | **129,505** | **4,337** | **19,259** |

The words of the file itself are not installed. They are quoted from works that Jambu has or should
read directly, and the file calls its format “shaky”.

## Decisions to review

- **Entries without a reconstruction.** Jambu had no parent for 307 sets that reach beyond Kherwarian.
  They now stand under 260 entries whose head is a cited word, as DEDR's entries do. The tag
  `not-reconstructed` marks them, and `align.py` skips them, because an alignment with a cousin says
  nothing about sound change. The Kharia word is the head wherever there is one.
- **Sets that are left out.** 131 sets have no etymon. For most, `sets.tsv` names an Indo-Aryan source
  or a sound word, or says that forms or meanings have little in common. These are judgements, and a
  Munda specialist may decide some of them otherwise.
- **Words of sister languages.** A Santali word may be linked because a set cites the same Mundari
  word. This is limited to the Kherwarian languages, to the same form and to a common meaning. It gives
  3,102 of the links.
- **Loans.** Words with the tag `loanword` are never linked.

## How the links were checked

- **Sets.** For each of the 440 sets with an etymon at the Proto-Munda level, words and meanings were
  read by hand, and 129 sets have a list of words that do not belong. The numbers and pages in
  `sets.tsv` agree with the file for every set; for set 1184 the file has `V???`, and its words are those
  of Pinnow's V42.
- **Entries.** The 260 heads and meanings were read one by one.
- **Links.** Two random samples, 330 of an early version and 220 of a late one (seed 20270105), were
  read with their evidence. So were all of the about 600 kinds of loose matches, the 350 links with the
  weakest agreement in meaning, and 403 short words that match a sister language. This found nine wrong
  links. Eight words are now refused in `not_linked.tsv`, and a rule excludes the ninth. The late
  sample had no wrong one.
- **Built tables.** Every link and every entry of the package is in the compiled tables with its
  citation. Apart from the corrections below, no word, meaning, tag or link differs from the build of
  the Munda batch before it.

## Older data that changes

- **Pinnow 1959: 58 words.** Three of Rau's cross-references are misprints. V315 is ‘hard’ and not
  ‘chicken’ (V314), V190 is ‘sweep’ and not ‘wipe’ (V189), and K508 is ‘we’, not a bamboo joint. 37 words had
  a wrong etymon because of them.
- **Munda 1968: 2 words.** *liwɛd*, *liud* ‘elastic’ stood under *\*lakuɟ*, which also means ‘elastic’.
  SEAlang's copy lacks their reconstruction, and Stampe has it.
- **Linguistic Survey of India: 222 words.** The list “Gadabā” was filed under the Dravidian Gadaba. It is
  Munda, and it is two lists. Volume iv (pp. 230 and 243–271) prints the words of Bastar, and after them
  in brackets those of Vizagapatam, whose dialect it calls “quite different”. The comparative
  vocabulary runs both together. The first are Gutob (156 rows). The second agree with Gorum in 62 of 72
  words, and in the numerals in *-gi* (67 rows). One row had both words for ‘three’ and is now two.
  All 222 keep their public IDs.

## Changes to the build and to older tests

- `align.py` skips Munda entries with the tag `not-reconstructed`: their head is a cousin of the other
  words and not their ancestor.
- The importers of Pinnow 1959 and Munda 1968 no longer overwrite their sound profiles, which have been
  edited by hand since.
- `verify_manual_surveys.py` and `test_kharia_living.py` expected that the Ho, Bhumij and Dhurwa surveys and
  the Living Tongues Kharia dictionary have no etyma. They now accept a link that a sidecar gives, and
  still fail on any other. `test_manual_survey_etymologies.py` passes over sidecar rows for words that
  the committed tables do not have yet.

## Not resolved

- 1 word fits two etyma equally well and has no link.
- Stampe marks five sets with `##`, as to be split or doubtful. `sets.tsv` repeats this and leaves out
  the words that do not belong; two of the five have no etymon at the Proto-Munda level.
- The Gorum, Kharia, Gtaʔ and Ho files of the Munda Lexical Archive still stand in its ASCII letters
  in Jambu. The matching reads them, but the display is unchanged.
- The Linguistic Survey's importer would now also accept the lists of 42 varieties whose languages
  Jambu has gained since it ran (6,938 words, such as Khasi, Nicobarese, Mon and Burmese). They are not
  added here.

## Build and tests

- **Build.** `make forms`, `concepts.py`, `align.py`, `sound_changes/derive.py` and `make_refs.py` ran in a
  separate checkout. The word table goes from 1,094,563 to 1,094,826 rows: the 260 entries with a cited
  head, the 2 Proto-Kherwarian forms, and 1 word from the Survey's divided row. `errors.txt` is empty.
- **After the other pull requests of 31 December.** The word tables were built once more on main at `d59b549a`
  and have 1,219,497 rows. The 132,051 rows of the Munda languages and all their links are the same as in the
  build above. `link.py`, run on these tables, writes the same links.
- **IDs of new words.** 3,629 links name words of the Munda batch by the IDs that a build gives them, because the
  committed registry does not have these words yet. Such an ID depends on the place of the row in its
  source file. If a file of that batch gains or loses rows before the next rebuild registers its words,
  `link.py` has to write the links again.
- **Tests on the new tables.** 176 of 3,635 fail, and all of them fail on main too.
- **Tests on the committed tables**, as in the automatic check. 180 fail: the 178 that fail on main, and two that
  need a rebuild. `test_grammar_gate_is_evidence_based_and_only_verified_tagless_units_are_empty` looks for the
  sources of the Munda batch, and `test_every_form_language_and_dialect_tag_is_registered` finds the old
  tag of the Survey's “Gadabā” in the committed words. Both pass on the new tables.
- **Settings.** `make check-sources` passes. `profile_policy.py check` lists 34 violations in 8 profiles, all
  of them older.
- **Site.** A trial database works in the app at commit 62680abd; the pages of three entries were looked at. It
  has 187.78 MB, and packed 69.14 MB (69.11 MB with the Munda batch alone, 66.60 MB in release v40).
- **Not done.** The compiled `cldf/` tables are not committed, the browser database is not refreshed, and
  `audit_source_ingestions.py` was not run.
