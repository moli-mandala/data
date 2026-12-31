# Gwynn's Telugu dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/gwynn_telugu_1991/README.md); this is the review.

| | |
|---|---|
| Source | J. P. L. Gwynn, assisted by J. Venkateswara Sastry, *A Telugu-English Dictionary*, Delhi 1991; the digital edition of Digital Dictionaries of South Asia (DSAL), 574 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `gwynn1991` |
| Installed | `data/other/forms/20261231-gwynn-telugu.csv` (30,669 rows) and `.yaml`, `append_order` 169; its etymology sidecar (611 links) and entry texts (5,162) |
| Package | `data/other/forms/raw_data/gwynn_telugu_1991/` |
| Profile | `conversion/gwynn-telugu.txt` |
| Tests | `tests/test_gwynn_telugu_1991.py` |

## From articles to rows

DSAL has 27,674 headings. Two of them repeat the running head of a page, and one article stood inside
the article before it, which leaves 27,673 articles. They give 27,602 rows for the word that an article is
about, 964 for other words with the same meaning in a heading, 2,067 for other spellings and 36 for
inflected forms. The audit has every article with its text, repairs, rows and links, and the words
considered for a link.

| rows | |
|---|---:|
| under an entry of DEDR | 4,728 |
| under an entry of DBIA, or of DEDR's appendix of loans | 408 |
| under several of these entries (sidecar) | 217 |
| borrowed from an Indo-Aryan headword (141 of them in the sidecar) | 3,647 |
| other spellings and forms of another row | 3,299 |
| derived from another word | 20 |
| without a link | 18,350 |

## Decisions to review

- **All links are Jambu's own**, made by Claude, and no person has checked them. Gwynn names the lending
  language of 38 rows and says of 21 words what they are made from. Everything else comes from comparing his
  words with those of DEDR, DBIA and CDIAL.
- **Dravidian entries.** A word goes under the entry where Burrow and Emeneau print the same Telugu word
  with a meaning in common (3,024 words). 2,329 more were placed by hand, each with its reason in
  `editorial.csv`: 321 where the two books word the same meaning differently, 13 where only one of several
  entries fits, 712 where the entry has the word in another spelling or form, 1,066 formed from another
  word of the dictionary that has the entry (`gaTTipaDu` 'to become hard' from `gaTTi`), and 217 that belong
  under several entries. 317 words with the same form and another meaning are not linked.
- **Derived words.** They have a link of their own to the entry of their base word, as in DEDR, which lists
  such derivatives as words of the entry. Where the base word has several entries, the derived word gets
  the one whose sense it continues. Compounds with another full word stay without a link.
- **Two words in one heading.** Gwynn puts synonyms side by side (`garbhawati, garbhiNi` 'pregnant woman').
  As variants they would all take over the origin of the first word. All headings were read, and 975 words in
  892 of them have a row and an origin of their own. Spellings of one word stay variants.
- **DEDR before DBIA.** Where both have the word, DEDR counts, because it is the later book (`gavva`
  'cowrie', d1342).
- **Loans from Indo-Aryan.** 3,659 pairs were read. In 1,361 the two definitions have no word in common, and
  the link rests on the form and on knowing the word (`aŋkam` 'digit, act of a play', aṅká 'hook'). 379
  lookalikes were left out. A link names the word from which the loan ultimately comes, not the language
  that passed it on. In 384 pairs the word has changed its shape (`rakkasi` 'demon', rākṣasī), and
  `loans.csv` then names a word of another language under the same entry that has this shape.
- **Not linked:** words of Persian, Arabic or English origin, verbs made from Sanskrit nouns, and most
  compounds. So 18,350 rows without a link do not mean 18,350 words without an origin.
- **`same as Y`.** The word takes the meaning of `Y`, with a note that says so. It is a variant of `Y`
  only if it is the same word in another spelling.
- **Transcription.** Vocalic r is `r̩`, as in CDIAL's Sanskrit, while the profiles of DEDR and KEED write
  `ṛ`. Gwynn's `EE`, an open vowel that Telugu script does not show, is `ǣ`.
- **Register.** "class." and "literary" have the tag `formal`, the nearest that Jambu has, and the exact word
  stands in the notes.
- **921 repairs.** Each was decided on the image of the printed page. 330 of them correct the book
  itself. `corrections.csv` lists them all.

## Languages and dialects

No new language and no new dialect. "dial." names no place in this book and is the tag `dialectal` (421
rows).

## Quality

- Six random samples, 164 articles, were read field by field against the images of the printed pages. They
  showed two faults: a printed dash that DSAL types as two hyphens, and a headword whose Telugu script in
  DSAL repeats a misprint of the book's roman spelling. Both were searched for in the whole book and
  corrected. The last sample, 30 articles, has none (`sample-review.csv`).
- Ninety links drawn at random, 45 Dravidian and 45 Indo-Aryan, were read once more in the end. All of them
  are right.
- The English text of all 1,148 columns was aligned with a machine reading of the page images, and so
  were the headwords and the Telugu words in the examples. Every difference that could be a fault of
  DSAL's text was looked at on the page.
- The Telugu script was compared with the roman spelling of every form. The alphabetical order was
  checked, and every cross-reference leads to an article or is decided by hand.
- All 3,659 pairs with Indo-Aryan words were read, and so were the 1,630 links to DEDR and DBIA that rest on
  the fewest shared words (six were wrong), and the words that agree with them in form but not in meaning.
- The loans were compared with those of the Kannada dictionary KEED, which prints its Sanskrit sources:
  2,599 words of both books go to the same headword, and the 19 others are different words spelled alike.
- The importer refuses a repair whose text it cannot find exactly once, two repairs that overlap, a key
  that is used twice, and a line of `editorial.csv` that has no effect. The tests follow every row and
  every link into the compiled tables.

## Build and tests

- **Full build** (`make all`) on main at 72fc524b with this source, compared with main's tables row by row:
  30,669 words, 12,572 links and 5,162 texts are new, and all of them belong to this source. No word, link,
  address or permanent ID of another source changes. Telugu grows from 9,583 to 40,252 words. `errors.txt`
  is empty.
- **Links to meanings:** 12,037 of the new rows are linked to a concept. For 570 words of other sources these
  links change, because `concepts.py` looks up one spelling for all meanings that differ only in capitals,
  and a new source can change which. 'Get up' now gives WAKE UP and no longer STAND UP (204 words).
- **Test suite** on the build: 4,016 tests pass and 30 are skipped. The four failures are main's own, with
  the same messages, and data PR 47 has repaired them since.
- The generated checklist, `source_checklists/manifest.json` and `cldf/references.csv` are left to the
  rebuild.
- A second run of the importer on the new tables gives the same files.

## Not done here

- The compiled tables in `cldf/` are left to the next full build, as in the other pull requests that add
  a source. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed (gate 13).
