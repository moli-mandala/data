# Platts's Urdu dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological
sources. Details are in the [package README](../data/other/forms/raw_data/platts_urdu_1884/README.md); this is the
review.

| | |
|---|---|
| Source | John T. Platts, *A Dictionary of Urdū, Classical Hindī, and English*, London 1884; the digital edition of the Digital South Asia Library (DSAL), 1,254 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `platts1884`, which older files already cite for single source words of loans |
| Installed | `data/other/forms/20261231-platts-urdu.csv` (70,247 rows) and `20261231-platts-urdu-persoarabic.csv` (27,965) with their `.yaml`, `append_order` 178 and 179; two etymology sidecars (1,771 and 457 links) and entry texts (44,827) |
| Package | `data/other/forms/raw_data/platts_urdu_1884/` |
| Profiles | `conversion/platts-urdu.txt` and `conversion/platts-urdu-persoarabic.txt`, new |
| Tests | `tests/test_platts_urdu_1884.py` |

## From articles to rows

DSAL's 56,282 articles give 56,285 headwords, 9,634 other spellings of them, 27,850 compounds and phrases with a
word class, and 4,443 other forms of these: 98,212 rows. Every article is in the audit with its rows, its
corrections and the reason for its link or for the lack of one. The 9,072 phrases without a word class stay in the
text of their article, and 1,667 compounds that are printed twice, or are headwords too, have one row.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 6,973 |
| borrowed, linked to a CDIAL entry | 4,841 |
| borrowed, linked to another source word, mostly a Persian or Arabic one | 519 |
| other spellings and forms of another row | 25,959 |
| formed from other words of the dictionary | 42,316 |
| without a link, marked as a loan | 12,197 |
| without a link or a loan mark | 5,407 |

## Decisions to review

- **Links are Jambu's.** Platts names a Sanskrit or Persian equivalent and no number. A word stands under a CDIAL
  entry if Turner prints the same Hindi word with the same meaning there, or if the cited Sanskrit word is his
  headword. The meanings must share a word. 2,398 links, or the lack of one, were decided by reading;
  `links_by_hand.csv` has the reason for each.
- **H is no sign of an inherited word.** Platts puts it before every word that Hindi has taken in. Whether a word
  came down from Sanskrit or is a learned loan was decided by its sounds, with the repository's own sound changes,
  and then by reading. The origins of 16,300 Hindi words were compared with McGregor's Hindi dictionary (1993), which
  is a second opinion here and no source of text.
- **A word is a loan if either book calls it one.** Turner's text goes first for Indian words, and Platts's bracket
  for Persian and Arabic ones.
- **One word or two.** "= X" in Platts can mean a second spelling or a synonym. Spellings that differ by a regular
  change of sound are variants of X; others keep their own entry with the note "= X". 464 pairs were decided by hand.
- **Words formed from others.** For 3,745 words the book does not name the word they come from: *lambāʼī* 'length'
  hangs on *lambā* 'long' by its form and meaning alone. Each pair was read.
- **Sources without an origin.** A Persian or Arabic source word that has no origin in Jambu is a parent only for
  words that hang on no other word of the book.
- ***kairī* 'unripe mango'** has the two origins that were chosen for this word in the other dictionaries: first a
  Munda word, as a possibility, and second *karīra* 'caper bush', which is Platts's own.
- **Corrections.** 2,279 places of the text, 732 English words, 1,766 spellings of headwords and 145 language letters
  differ from DSAL's text. Each has its line in a table. Most are typing errors of DSAL; some are misprints of the
  book that hide a word. Slips of the book that hide nothing are kept.
- **Another printing.** The public scan shows another printing than the one that DSAL typed. Before about page 175
  some origins are worded otherwise there, and DSAL's wording is kept.

## Languages and dialects

No new language or dialect. All rows are `H`, the language that Jambu calls Hindi, as CDIAL does for its Hindi and
Urdu words. Platts's remarks "dialec.", "prov." and "Braj" give the tag `dialectal`, because he names no place.

## Quality

- Five random samples of 40 articles were compared with the digital text, the third and fourth also with the page
  images. They had 2, 2, 1, 0 and 0 material errors (`sample-review.csv` has the last one). Every error was corrected
  together with all others of its kind.
- The three spellings of every headword were compared with each other by program, and the doubtful ones on the page
  image; 32,600 language letters were compared with the page images by program.
- Whole classes of rows were read, because samples miss rare errors: 444 links whose CDIAL headword has a double
  of the same spelling, all Hindi words that the rules called loans, 11,600 references from one word to another, 1,300
  compounds that spell their headword in another way, and short meanings by their shape.
- The importer refuses a correction whose text it does not find as often as expected, a decision without an effect, a
  repeated key and a relation that points nowhere.

## Build and tests

- **Full build.** `make all` ran in a separate clone on main at 0b444344 and was compared with main's tables row by
  row. All 98,212 words arrive, with the IDs that the importer reckons with and with every link: 7,059 inherited,
  5,401 borrowed, 25,941 variants, 41,911 formed from one word and 710 parts of compounds. No older word, meaning or
  link is changed, added or lost, and `errors.txt` is empty. Since then 69 more words hang on another
  word of the dictionary (*zīć* 'astronomical table' on *zěh* 'bow-string'); nothing else changed.
- **Concepts.** An ambiguous English meaning is settled by similar words of all sources, so 101 older words get another
  concept or none. Most of them for the better: *bet* 'cane' is RATTAN now, and no longer WALKING STICK or SUGAR CANE.
  About ten get a worse one: 'mortar' of four Tamang and Thakali lists is now the building material, 'right' of seven
  lists (Hajong, Mannan, Miji and others) means 'correct', and Sinhala *nāḷiya* 'the pulse' stands under LENTILS.
- **Tests.** `tests/test_platts_urdu_1884.py` has 626 tests. Two read the compiled tables and wait for the rebuild. On the
  trial build these two pass as well, and so does the repository's whole suite: 6,294 passed, 30 skipped.
- `source_meta.py`, `form_corrections.py`, `etymology_assignments.py check` and `profile_policy.py check` report no
  error. The importer, run a second time, writes the same files; a test repeats this with the links that are recorded
  in the audit.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Of `cldf/`, only the hand-edited `sources.bib` is
  changed.
- The browser database was not refreshed (gate 13); that belongs to the rebuild too.
