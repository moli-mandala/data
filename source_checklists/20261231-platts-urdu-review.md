# Platts's Urdu dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological
sources. Details are in the [package README](../data/other/forms/raw_data/platts_urdu_1884/README.md); this is the
review.

| | |
|---|---|
| Source | John T. Platts, *A Dictionary of Urdū, Classical Hindī, and English*, London 1884; the digital edition of the Digital South Asia Library (DSAL), 1,254 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `platts1884`, which older files already cite for single source words of loans |
| Installed | `data/other/forms/20261231-platts-urdu.csv` (70,247 rows) and `20261231-platts-urdu-persoarabic.csv` (27,965) with their `.yaml`, `append_order` 178 and 179; two etymology sidecars (1,983 and 457 links) and entry texts (44,827) |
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
| inherited, under a CDIAL entry | 7,640 |
| inherited, in one of Jambu's older sets of its own | 5 |
| borrowed, linked to a CDIAL entry | 5,351 |
| borrowed, linked to another source word, mostly a Persian or Arabic one | 587 |
| other spellings and forms of another row | 26,040 |
| formed from other words of the dictionary | 42,598 |
| without a link, marked as a loan | 12,703 |
| without a link or a loan mark | 3,288 |

These are the numbers after the second reading, which is described below.

## Decisions to review

- **Links are Jambu's.** Platts names a Sanskrit or Persian equivalent and no number. A word stands under a CDIAL
  entry if Turner prints the same Hindi word with the same meaning there, or if the cited Sanskrit word is his
  headword. The meanings must share a word. 4,255 links, or the lack of one, were decided by reading;
  `links_by_hand.csv` has the reason for each.
- **H is no sign of an inherited word.** Platts puts it before every word that Hindi has taken in. Whether a word
  came down from Sanskrit or is a learned loan was decided by its sounds, with the repository's own sound changes,
  and then by reading. The origins of 16,300 Hindi words were compared with McGregor's Hindi dictionary (1993), which
  is a second opinion here and no source of text.
- **A word is a loan if either book calls it one.** Turner's text goes first for Indian words, and Platts's bracket
  for Persian and Arabic ones.
- **One word or two.** "= X" in Platts can mean a second spelling or a synonym. Spellings that differ by a regular
  change of sound are variants of X; others keep their own entry with the note "= X". 472 pairs were decided by hand.
- **Words formed from others.** For 4,168 words the book does not name the word they come from: *lambāʼī* 'length'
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
- **Tests.** `tests/test_platts_urdu_1884.py` has 634 tests. Two read the compiled tables and wait for the rebuild. On the
  trial build these two pass as well, and so does the repository's whole suite: 6,294 passed, 30 skipped.
- `source_meta.py`, `form_corrections.py`, `etymology_assignments.py check` and `profile_policy.py check` report no
  error. The importer, run a second time, writes the same files; a test repeats this with the links that are recorded
  in the audit.

## Second reading (2 January 2027)

The Hindi words that the first import had left without a link were read again: with Turner's full text, with the origin
that McGregor names, with the words of the same form and meaning in Jambu's other languages, and with Steingass's Persian
dictionary. The 2,846 words for which none of these had an answer were then read one by one. Some 2,600 new lines in the
tables made by hand hold the decisions, each with its reason. Some 200 other ideas were weighed and dropped as too weak,
such as *pannā* 'emerald' under *parṇá* 'leaf'.

- **Result.** 1,616 headwords have an origin that had none: 615 are inherited from an entry of CDIAL and five from a set
  that Jambu has beside it, 275 are borrowed, 614 are formed from other words of the book, and 107 are other spellings of
  a word. 603 more are marked as loans, though Jambu does not have their source word. No row was added or taken out, so
  no word changes its address.
- **Compounds and second forms.** The first import hung every compound on the word under which the book prints it, and
  every second form on the main one, also where Turner has the word in an entry of its own. A program compared them
  with his headwords; 306 compounds and 39 second forms were found right on reading and have that link now, such as
  *ćau-pās* 'on all sides' (4647), *indra-dhanush* 'rainbow' (1577) and *rusnā* 'to take offence' (10794). A compound
  that Turner only reconstructs got none.
- **Sanskrit words in another spelling.** The first import had missed *ćhatra* 'umbrella', *ćakshu* 'eye', *panćan* 'five'
  and some 90 others, because Turner writes *chattra*, *cákṣus* and *páñca*.
- **Mistakes of the first import.** Setting the words of other languages beside Platts's showed six, mended now: *hūṅ*
  'am' stood under the pronoun *ahám* 'I', *pohnā* 'to make bread' under another *pohnā*, 'to place in or on'
  (8792), *khārwā* 'sailor' under the coarse cloth *khāruʼā*, and *pallā* 'edge of a cloth' under a measure of weight;
  *mai* 'in; I' had no meaning; and *haṭh* 'violence' had been left without an origin, because Turner's 13947 is a water
  plant of the same spelling.
- **Who made a link** stands in the new column `Link_Source` and in `Source` of the sidecars: Turner where he prints the
  Hindi word, nobody where Platts says it himself, and otherwise `claude-opus-5-6` after the work that supports the
  link. 11,744 rows name somebody. The links of the first import were sorted in the same way.
- **Words of other dictionaries.** Platts's open words make families with words of other languages, and most of these
  families are sets of Jambu's own now (data PR 149). 22 belong to an older entry of Turner's. Their words in other
  dictionaries got that link in the files of these dictionaries, with eight words *lor* 'tear' (11136): 161 rows in 44
  files, each with its reason. Four links of other dictionaries were mended on the way: McGregor's *kheṛī* 'steel' hung
  on *kheṛī* 'afterbirth' and his *karkarā* 'crane' on a plant (2817), Kachchhi *pickari* 'syringe' on a verb 'to press'
  (8149) and not on its own family (j239), and Saraiki *bhūhaṛ* 'drizzle' had no origin.
- **A last look at the new links.** Two random samples of 80 words together, the 420 links whose form is furthest from
  the other words of their entry, and the 97 whose meaning shares no word with theirs were read once more, and 37 lines
  were mended. *maćiyāw* 'honey' had stood under the fly and not under *mākṣiká* 'honey' (9989), and *amī* 'nectar' came
  from Prakrit, as Turner says. 21 links that McGregor gives with a "perhaps" have the status `uncertain`.
- **The fox.** Hindi *lokṛī* and *lūkṭī* had stood under Turner's *lōpāka* (11140), whose *k* would be lost. Bundeli,
  Rajasthani, Sindhi, Kutchi, Tharu and Halbi have the word, too, so it is a set of Jambu's own now: j283, 24 words, with
  the ancestor *\*lōkkaḍa* (`data/cognate-sets/20270102-platts-families.csv`).
- **Left to other sets.** *loṛh* 'wish', *kat* 'where?' and *khuḍḍī* 'pit' have no link here, because the sets j478, j372
  and j370, which are on their way, explain them better.
- **Build and tests.** `make all` ran twice in a separate clone, the second time with this whole change on main at
  45f238bd: no error, and `errors.txt` is empty. All 398 links that the change adds to the etymology files and to the
  sets stand in the tables, and each of their 388 words has one first origin. The repository's whole suite ran on the
  tables of the first build (main at 48033a01): 7,921 passed, 30 were skipped and five failed. Two of the five are mended
  here: *khaṅkhaṛ* 'dried up' stood under CDIAL 2587 and in the set j182, and McGregor's test did not know the links that
  the etymology file adds to his words. Three do not come from this change: the tables of a trial build are not in git,
  Biddulph's Kati *uns* 'I' has another link since data PR 151, and McGregor's importer, which runs only where his pages
  are at hand, writes 2245 for Turner's addendum 14327 as soon as the tables join the two. On the tables of the second
  build, the tests of 21 files that read these links were run again. Two failed: that of McGregor's importer, for the same
  reason, and one that compared a list of addresses which this change wrote after the clone was made.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Of `cldf/`, only the hand-edited `sources.bib` is
  changed.
- The browser database was not refreshed (gate 13); that belongs to the rebuild too.
