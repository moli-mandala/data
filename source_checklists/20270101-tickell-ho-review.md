# Tickell's Ho vocabulary (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries and scanned books.
Details are in the [package README](../data/other/forms/raw_data/tickell_ho_1840/README.md);
this is the review.

| | |
|---|---|
| Source | S. R. Tickell, “Vocabulary of the Ho language”, *Journal of the Asiatic Society of Bengal* 9, no. 107 (1840), pp. 1063–1090; read from the scan `biostor-293061` on archive.org. The pronouns and two nouns come from his “Grammatical construction of the Ho language” in no. 106, pp. 997–1007 (`biostor-293057`) |
| Licence | the author died in 1875, so in the public domain |
| Citation key | `tickell1840ho`, new |
| Installed | `data/other/forms/20270101-tickell-ho.csv` (1,119 rows) and `.yaml`, `append_order` 194; its etymology sidecar (490 rows); `data/other/params/20270101-tickell-loan-donors.csv` (2 source words) |
| Package | `data/other/forms/raw_data/tickell_ho_1840/` |
| Profile | `conversion/tickell-ho.txt`, new |
| Tests | `tests/test_tickell_ho_1840.py`, and `tests/test_munda_batch_2026.py` with the other Munda sources |

## From entries to rows

The two papers have 1,140 entries: 1,039 are installed, 63 only repeat a word that stands under another meaning, 33 are
names of places, rivers and persons, and five refer to another entry. The audit has every entry with its text, its status
and its rows.

| rows | |
|---|---:|
| linked to a Munda etymon of Stampe, Pinnow, Rau or `data/reconstructions/` | 373 |
| borrowed from a CDIAL headword | 107 |
| borrowed from a source word that CDIAL lacks | 10 |
| other spellings of another row | 30 |
| made of other words of the vocabulary | 205 |
| without a link | 394 |

## Decisions to review

- **Spelling.** Tickell writes as an Englishman hears, and `conversion/tickell-ho.txt` turns that into Jambu's letters by
  his own key (p. 997): *oo* is `ū`, *ee* `ī`, *ȳ* `ai`, and *u* is the vowel of “sun”, so `a`. Two equal consonants show a short
  vowel and are written once. He does not mark *ḍ*, *ṭ*, *ṇ* or checked vowels, and they are not added.
- **Words stand as he prints them.** Only twelve misprints are corrected, and the note of each gives the printed form.
- **Meanings in today's English.** `readings.csv` has the present name for 1840's “gower” (gaur) or “peepul” (pipal), and for
  birds that are called otherwise now. The old wording stays in `records.csv`.
- **Origins.** A program proposed them by sound and meaning, and Claude read every proposal and every link beside the word it
  leads to. 21 links are uncertain, ten of them loans. The book marks eleven words as Oriya; the other 106 loans are
  Jambu's own, and the note of each says so. Each link names the version of Claude that made it, after the work that it
  rests on.
- **Words left open on purpose** may as well be native, or look borrowed but have no source word that fits. `kiriŋ` 'to buy' is
  one: it resembles Sanskrit *krīṇā́ti*, but Santali, Mundari and most of their relatives have it, and it is open there too.
- **Without an entry.** Some words have the same form and meaning in other Munda languages, but no entry to stand under,
  such as `asi` 'to ask for' (Ho, Koda, Korku), `konda` 'dumb' (Ho, Remo, Juang) and `surpaŋ` 'wasp' (Ho, Sora).

## Languages and dialects

No new language or dialect. Tickell's Ho is that of the Kolhan in Singhbhum, which is also that of the Ho lists that
Jambu has.

## Quality

- Claude read the page images and wrote the vocabulary down. That was compared with the text layer of the scan, and then
  every page was read a second time beside its image, which showed four errors.
- 20 rows drawn at random were compared with the pages, and all are right.
- Every row was read once more with the form that the sound profile gives it.

## Build and tests

All steps of `make all` were run with the real files of Git LFS, on main at `3c4f1bdf` with the four parts of the pull
request that this source came in with (Burrows's Ho vocabulary, the shared origins, Ramamurti's Sora dictionary and
Tickell's Ho vocabulary), and end without an error. The tables of main alone were built too, and compared row by row.
`forms.csv` grows from 2,379,697 to 2,395,456 rows and `edges.csv` from 1,447,954 to 1,462,079.

- **Words and links.** All 1,119 words and the two source words of this source are there, all 490 links of its sidecar
  arrive, and the 30 other spellings lead to their main words. It changes no word, link or meaning of another source.
- **Tests.** On the new tables all 7,048 tests pass, and 30 are skipped.

`source_meta.py` and `etymology_assignments.py check` pass, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/`, the generated checklist of this source and `cldf/references.csv` are left to the next
  rebuild. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed.
- The dialogues on pp. 1080–1090 and the paradigms of the grammar were not read for further words.
