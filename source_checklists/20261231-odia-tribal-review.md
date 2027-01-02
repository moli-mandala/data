# The Odisha government's dictionaries of its tribal languages (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and for links that a source does
not give itself. Details are in the
[package README](../data/other/forms/raw_data/odia_tribal_2018/README.md); this is the review.

| | |
|---|---|
| Source | Twenty Odia dictionaries of tribal languages, Special Development Councils and Planning and Convergence Department, Government of Odisha, Bhubaneswar 2018 and 2019; the PDFs at archive.org, `in.gov.tribals.74050` to `74076`, downloaded on 2026-12-31 |
| Permission | CC BY 4.0, as [Creative Commons reported](https://creativecommons.org/2019/11/12/government-releases-dictionaries-cc-by/) on 2019-11-12. The pages at archive.org name no licence |
| Citation keys | one for each volume: `hikaka2018kuvi`, `naik2018kui`, `madkami2018koya`, `tappo2018kisan`, `juanga2018juang`, `naik2018khadia`, `muduli2018didayi`, `bandia2018ho`, `gond2018gondi`, `majhi2018bonda`, `bariha2018binjhal`, `naik2018bhuyan`, `jagat2018bhunjia`, `sardar2018bhumij`, `muduli2018gadaba`, `gamango2018saora`, `panda2019desia`, `oram2018sadri`, `kispatta2018oraon`, `munda2018munda` |
| Installed | `data/other/forms/20261231-odia-tribal.csv` (42,484 rows) and `.yaml`, `append_order` 180; its etymology sidecar (21,460 links) and 160 source words in `data/other/params/20261231-odia-tribal-loan-donors.csv` |
| Package | `data/other/forms/raw_data/odia_tribal_2018/` |
| Profiles | `conversion/odia-tribal.txt`, `conversion/odia-tribal-sounds.txt` |
| Tests | `tests/test_odia_tribal_2018.py`, with additions to `tests/test_sound_profiles.py` |

## From entries to rows

The twenty books have 42,418 entries. 39,109 give at least one row, 2,751 repeat a word of their volume with the same
meaning and only add a page, and 558 give none. An entry with several words gives a row for each, which makes 42,484 rows.
No row is a variant or a derivative of another one, because the books do not say how the words of an entry belong together.

| entries without a row | |
|---|---:|
| a sentence, a heading or a remark | 335 |
| Gondi: no word of the sentence answers to the Odia word | 121 |
| the meaning of the Odia word is not known | 59 |
| the word beside it belongs to another Odia word | 25 |
| no word is printed | 18 |

The volumes and their counts are in the package README. The audit has every entry with its rows or the reason.

| | five Indo-Aryan volumes | six Dravidian volumes | nine Munda volumes |
|---|---:|---:|---:|
| words | 10,163 | 12,554 | 19,767 |
| inherited, an entry of Turner (CDIAL); three words for 'where' are formed from his *ká* | 4,417 | | |
| inherited, a Prakrit word that Turner lacks | 3 | | |
| inherited, an entry of DEDR | | 3,209 | |
| inherited, a Munda set | | | 2,616 |
| borrowed, an entry of Turner | 1,089 | 2,911 | 3,855 |
| borrowed, one of the sets of loans in DBIA and DEDR's appendix | | 9 | |
| borrowed, an entry of DEDR | 42 | 3 | |
| borrowed, a source word that Turner lacks | 863 | 736 | 1,708 |
| **with an origin** | **6,414** | **6,868** | **8,179** |
| of these uncertain | 42 | 96 | 218 |

The links of the nine Munda volumes came on 2 January 2027, in one piece of work with those of the ten Munda
[courses](20270101-odia-tribal-courses-review.md) of the series.

## Decisions to review

- **The form is the spelling.** Odia letters do not show the glottal stop, the unreleased final stops, open and close vowels
  or, in most volumes, the length of *a*. Nothing was added from other sources, also where it is plain what is meant.
- **Two values for ଅ and ଆ.** In the Indo-Aryan volumes and in Gondi they are *a* and *ā* as in Odia, in the other volumes *ɔ*
  and *a*. Comparing them with the other sources of each language gave this. In Kharia, Koya and Kurukh it is a close case: there
  ଅ answers to *o* or *ɔ* in only a quarter to two fifths of the words. Each profile is a file of its own, so a
  volume can be moved to the other one in the YAML.
- **Final ଂ is *ŋ*, ଃ is *ḣ*, ’ is *ʔ*** in the volumes of the second profile. ଃ is the doubtful one: it stands for a glottal stop
  in about two of five words that other sources have too, and for nothing in most of the others.
- **The meanings are translations.** The books have none in English. Claude translated some 10,000 Odia headwords from the
  word, the example sentence and the neighbouring entries. No speaker of Odia or of the languages has checked them. The Odia
  headword stands in the note of each row.
- **The Gondi words are picked from sentences**, because this book prints none beside the headword. The note says so, and which ending
  was taken off.
- **Misprints.** 61 words have the spelling of the entry's own sentence instead of the printed one, which the note keeps. Where the
  Odia headword is the wrong one, mostly by a misprint (59 rows), the meaning is that of the word that was meant, and the note
  says so.
- **Gadaba is Gutob.** The preface names the Machhkund area and the words are Munda.
- **Links are Jambu's own.** They were found by sound and meaning, and each note says so. A word of learned shape in an
  Indo-Aryan volume is a loan from Sanskrit, one with the regular changes is inherited. In the Dravidian volumes
  every word that leads to an Indo-Aryan entry is a loan. Three words for 'where' lead to the pronoun *ká* as `derived`, as in Singh's
  Panjabi dictionary.
- **Munda words.** A word of a Munda set (Pinnow, Stampe, Munda, Rau, Jambu's own reconstructions) is inherited, every other one with an
  origin is a loan. Equal words lead to one source word, the one that the other volumes or the older Munda lists already have. Words for
  relatives that only look Indo-Aryan, such as Gutob *buyāṁ* 'brother', have no link, and no word of a southern language stands
  under a set that only the northern ones support.
- **Dravidian words in the Indo-Aryan volumes** (42) are loans from an entry of DEDR, such as Desia *muṭlā* 'hammer' (4932).
- **356 links are uncertain** (`Status`), where the sound or the meaning is not quite that of the entry: 218 in the Munda volumes, and
  138 in the others, half of them in Kuvi, Kui and Kurukh.
- **160 new source words**, 95 English and 65 Persian, Arabic, Indo-Aryan or Portuguese. The English ones name the volumes that have
  borrowed them, the others their page in Platts or Praharaj.
- **Left without a link:** phrases, compounds, words that imitate a sound, and words that Turner, DEDR and the Munda sets do not have.

## Languages and dialects

- New language: Bhunjia (`Bhunjia`, Glottolog bhun1242, Halbic).
- New dialects: 19, one for each other volume (`odisha2018-…`), at the town of the block or area that its preface names.
- Kisan and Oraon are dialects of Kurukh, Bhumij and Munda of Mundari, Bhuyan of Odia, Binjhal of Binjhwari, Desia of Adivasi Oriya.

## Quality

- The text comes from the files and not from OCR. 15 volumes have a font of their own, which a converter turns into Unicode, and five
  have drawings of letters, each of which was read by eye. Every printed line of the word lists was looked for in the records.
- Volumes with the same list of Odia headwords were aligned with each other. This showed errors of the parsers, misprinted
  headwords and wrong homonyms.
- All 3,330 different pairs of headword and meaning that have an example sentence were read beside it. After that, 300 random rows had
  one wrong meaning. Six comparisons that look for the causes of such errors then showed some 90 more, all corrected. The package README
  has a table of them.
- Every link was read. Comparing each with the next best entry of Turner or DEDR, and with the numbered sections of its own entry,
  showed 36 wrong ones and 126 that belonged in another section. Comparing the words without an origin with the linked ones gave
  274 links more.
- The Munda words went through the same comparisons and some more, all listed in the package README. A random sample of 170 links showed no
  error, but a list of those whose meaning shares no word with that of the word compared showed about two dozen. Comparing the open
  words by their consonants alone, as the last step, still gave 148 links that the comparisons with vowels had missed.
- Five seeded samples of 20 rows were compared with the page images. An early one had two wrong meanings, which led to the reading of all
  pairs. The other four have no error, among them the last one, which was drawn with a new seed after all corrections
  (`sample-review.csv`): 0 of 20 rows with a material error.

**Errors that may be left.** A meaning can be the wrong one of two senses, or that of a misprinted headword, where neither the
sentence nor the neighbours show it, above all in the school lessons, which have no sentences. 165 rows give two meanings because
both fit. Some words are misprinted in the book and only it has them; they stand as printed, and the package README names
the plainest cases. The Gondi words may have kept an ending.

## Build and tests

- **Full build.** `make all` on main at `0b444344` with this source ended without an error, `errors.txt` is empty and the
  manual survey check passes. The tables were compared row by row with main's: no word of main is lost, and none of
  its rows changes.

  | table | main | with this source |
  |---|---:|---:|
  | `cldf/forms.csv` (42,484 words and 155 source words) | 1,940,276 | 1,982,915 |
  | `cldf/edges.csv` | 1,116,447 | 1,129,701 |
  | `cldf/form_concepts.csv` | 1,164,706 | 1,193,963 |
  | `cldf/alignments.csv` | 3,307,120 | 3,345,068 |
  | `cldf/derivations.csv` | 347,588 | 350,385 |
  | `cldf/dialects.csv` | 2,635 | 2,654 |
  | `cldf/languages.csv` | 619 | 620 |

- **Links.** All 13,254 links of the sidecar at that time arrived, and no word has two. 28 came later with the language courses of this series
  (`20270101-odia-tribal-courses`), which have the same words, and 6 were changed.
- **What moves in other sources.** The meaning table settles an ambiguous English word by similar words of all sources, so
  76 links between an older word and a concept changed, mostly for the better (*kite* is the toy, *watch* the one on the
  wrist). 24 older words for 'cold' went to the illness, because Binjhal *juḍ* and Bhunjia *juiṛ* have that meaning too;
  a clue word in `gloss_homonyms.tsv` ends that, and by itself changes none of main's words. The sound laws derive 14 older Odia
  words anew.
- **Wordings.** Reading what each English meaning of this source was matched with showed 36 that led to another word
  ("fell" to the felling of trees, "pulse" to lentils). 242 rows got a clearer wording after the build; no word, link or
  address changed with them.
- **Tests.** The source's own 26 tests pass on main's committed tables and on the built ones. The whole suite (5,725 tests) ran on the built tables: one test failed, which wants a point on the map for every language that has a dialect with one. Koya and Sadri had none, so they now have that of their dialect of 2018, marked as approximate (`Quality` C); all others passed or were skipped because a scan is not at hand.
- **Origins of the Munda words.** With their 8,178 links a complete trial build of main at `75aef947` (2 January 2027, 2,539,836 forms)
  ended without an error and with an empty `errors.txt`. All 22,605 lines of the sidecar arrived with the etymon, kind and rank that they
  have here, and no word has two first links. The source's tests pass on the committed tables and on the built ones. In the whole suite on
  the built tables 7,443 tests passed, 30 were skipped and four failed, none of them because of this source: three notice links of data
  pull request 141 (`test_burushaski_comparisons.py`, `test_slash_alternates.py`, `test_kalasha.py`; repaired in the open pull requests 151
  and 146), and the fourth says that `cldf/edges.csv` with its 1,731,575 links is above 90 MB (pull request 154 stores it in pieces).

## Not done here

- The compiled tables in `cldf/` are left to the next full build, as in the other pull requests that add a source, and so are the
  generated checklist, `source_checklists/manifest.json` and `cldf/references.csv`. Only the hand-edited `sources.bib`,
  `languages.csv` and `dialects.csv` are changed.
- The browser database was not refreshed (gate 13).
- The Santali dictionary of the same series (`in.gov.tribals.74230`) is a scan without text and comes by itself.
