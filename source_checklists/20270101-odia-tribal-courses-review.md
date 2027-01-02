# The word lists of the Odisha government's language courses (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for survey word lists and the one for links that a source does
not give itself. Details are in the
[package README](../data/other/forms/raw_data/odia_tribal_courses_2018/README.md); this is the review.

| | |
|---|---|
| Source | *Sarala (Tribhasi) Bhasha Sikshyana Pustika*, twenty-one courses in tribal languages for field staff and teachers, Special Development Councils and Planning and Convergence Department, Government of Odisha, Bhubaneswar, November 2018; the PDFs at archive.org, `in.gov.tribals.74099` to `74121` without 74108 and 74119, downloaded on 2027-01-01 |
| Permission | CC BY 4.0, as [Global Voices reported](https://globalvoices.org/2019/10/19/the-indian-state-of-odisha-publishes-online-dictionaries-in-21-indigenous-languages/) on 2019-10-19 for the "bi-lingual dictionaries and trilingual proficiency modules". The pages at archive.org name no licence |
| Citation keys | one for each course: `amanatya2018bhatricourse`, `gamango2018saoracourse`, `murmu2018santalicourse`, `oram2018sadricourse`, `oram2018oraoncourse`, `munda2018mundacourse`, `wadaka2018kuvicourse`, `digal2018kuicourse`, `madakami2018koyacourse`, `tappo2018kisancourse`, `naik2018khadiacourse`, `juanga2018juangcourse`, `bandia2018hocourse`, `gond2018gondicourse`, `muduli2018gadabacourse`, `muduli2018didayicourse`, `kirsani2018bondacourse`, `jagat2018bhunjiacourse`, `sardar2018bhumijcourse`, `bariha2018binjhalcourse`, `naik2018bhuyancourse` |
| Installed | `data/other/forms/20270101-odia-tribal-courses.csv` (8,929 rows) and `.yaml`, `append_order` 230; its etymology sidecar (4,998 links) |
| Package | `data/other/forms/raw_data/odia_tribal_courses_2018/` |
| Profiles | `conversion/olchiki-santali.txt` (new), `conversion/odia-tribal.txt`, `conversion/odia-tribal-sounds.txt` |
| Tests | `tests/test_odia_tribal_courses_2018.py`, with additions to `tests/test_sound_profiles.py` |

## From cells to rows

All courses translate one list of 364 words, and seven more words stand in single books. This gives 7,643 cells. 7,565 give at least
one row, 77 repeat a word of their course with the same meaning and only add a page or an Odia word, and one gives none, because it names
another plant than its line. A cell with several words gives a row for each, which makes 8,929 rows. No row is a variant or a derivative
of another one, because the books do not say how the words of a cell belong together. The audit has every cell with its
rows. The number of the item is part of each `Entry_Key` and the same in all courses.

| | five Indo-Aryan courses | six Dravidian courses | ten Munda courses |
|---|---:|---:|---:|
| words | 2,006 | 2,599 | 4,324 |
| inherited, an entry of Turner (CDIAL) | 1,207 | | |
| inherited, an entry of DEDR, or its and DBIA's sets for 'axe' and 'sun' | | 1,065 | |
| inherited, a Munda set | | | 1,060 |
| borrowed, an entry of Turner | 121 | 545 | 775 |
| borrowed, an entry of DEDR | 15 | 1 | |
| borrowed, a source word that Turner lacks | 22 | 26 | 161 |
| **with an origin** | **1,365** | **1,637** | **1,996** |
| of these uncertain | 8 | 7 | 61 |

The links of the ten courses in Munda languages came on 2 January 2027, in one piece of work with those of the nine Munda
[dictionaries](20261231-odia-tribal-review.md) of the series.

## Decisions to review

- **The form is the spelling**, as in the dictionaries of the same series, and the same two profiles turn it into Jambu's letters. Bhatri, which
  has no dictionary, is written by the one for the Indo-Aryan volumes: ଅ is *a* and ଆ *ā*.
- **Santali has a profile of its own**, because this book is in Ol Chiki. ᱜ ᱡ ᱫ ᱵ at the end of a syllable are the checked consonants, and ᱚ is *ɔ*.
- **The meanings follow the books' own English**, read beside the Odia. Where the printed English is wrong or hard to understand (eight of
  371 lines), the meaning is that of the Odia, and the note of each row says what is printed.
- **Cells that name something else.** The Oraon course gives its words for 'buttocks' and 'anus' beside 'trunk of the body', so they
  have these meanings. Binjhal *kʰojab* stands beside 'to dig' but is the word for 'to seek' in the same course; the row keeps the printed meaning, and the
  note says that it may be a misprint.
- **Letters in an impossible order** (some 50), such as a vowel sign typed before its consonant or a nasal sign behind a closed one, were put right.
  `words/` keeps the cell as printed.
- **Left out:** the other forms in the tables of cases and tenses, and the 370 sentences of each course, which are in `sentences.csv.gz`.
- **Links are Jambu's own**, found and judged as in the dictionaries. 76 are uncertain (`Status`), 61 of them in the Munda courses.

## Languages and dialects

- No new language. New dialects: Bhatri of Nabarangpur (`odisha2018-bhatri`) and Santali of Mayurbhanj (`odisha2018-santali`). The
  other 19 courses share the dialects of the dictionaries, because their prefaces name the same areas.

## Quality

- The text comes from the files and not from OCR. The rows were matched with the common list by their English and Odia words, and each line of
  the list was read across the 21 courses.
- The Santali letters were compared with the drawings in the font and the words with the other Santali sources in Jambu. None of the 419 words
  showed a wrong letter.
- Every link was read, those to DEDR twice. 790 words with an origin stand in the dictionary of their language too; 778 had the same origin there, and
  the other 12 were settled. This gave 28 new links of the dictionaries and changed 6.
- A seeded sample of 20 rows was compared with the page images (`sample-review.csv`): 0 of 20 rows with a material error.

**Errors that may be left.** A word may be the book's slip for its neighbour in the list, where no other source shows it. In Kharia, Koya and Kurukh
ଅ is *ɔ* by the profile, although it often stands for *a* there.

## Build and tests

A complete trial build (`make all`, 1 January 2027) of main's tables with the twenty dictionaries and these courses ended without an error
and with an empty `errors.txt`. Row by row against a build of the same state without the courses:

- `forms.csv` has 8,929 rows more, all of them words of the courses. No older row is gone. 270 older rows changed, and all 270 belong to
  the twenty dictionaries: 242 have the clearer English wording that was written after the earlier build, and 28 have gained an origin.
- `edges.csv` has the 3,002 links of this package and the 34 corrected links of the dictionaries, and lost only the six that they replace.
- 33 older words whose wording is unchanged stand under another concept than before, each of them for the better: 26 words for 'cold'
  went from the illness back to COLD, five words for the weapon to BOW, and two to FALL and SPRING (OF WATER).
- The concept of each of the courses' 365 meanings was read. None landed under a wrong one; trees, months and pronouns such as
  "I myself" have none.

A second complete build, of these courses on main as it was after the merge of the dictionaries (`3c4f1bdf`, 2,388,626 forms), ended in
the same way. All 8,929 words of the courses and all 42,484 of the dictionaries are in it under the permanent addresses that were computed
beforehand, with the meaning, language and native spelling of the source files, and all 3,002 and 13,282 links arrived with the kind they
have here; the two sources have no other links. On those tables the whole test suite passes (7,034 tests passed, 30 were skipped, none
failed).

With the 1,994 links of the courses' Munda words a third complete build, of main at `75aef947` (2 January 2027), ended in the same way. All
4,996 lines of the sidecar arrived, and no word has two first links. In the whole suite on those tables 7,443 tests passed, 30 were skipped
and four failed; none of the four comes from this source (the review of the dictionaries, `20261231-odia-tribal-review.md`, says what
they are).

## Not done here

- The compiled tables in `cldf/` are left to the next full build, and so are the generated checklist, `source_checklists/manifest.json` and
  `cldf/references.csv`. Only the hand-edited `sources.bib` and `dialects.csv` are changed.
- The browser database was not refreshed (gate 13).
