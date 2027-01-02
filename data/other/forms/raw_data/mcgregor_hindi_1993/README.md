# McGregor, *The Oxford Hindi-English Dictionary* (1993)

R. S. McGregor, *The Oxford Hindi-English Dictionary* (Oxford and Delhi: Oxford University Press, 1993;
xx + 1083 pp.). Citation key `mcgregor`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/mcgregor/>, 1,083 pages copied on 31 December 2026. DSAL states
  that all rights are reserved; the text is used with permission via the SARVA project. The pages are not
  redistributed: `pages.tar.xz`, SHA-256
  `ea8857bd094127b7b4f09693ec4eefe09825f9ddc214951c561e51a6406d49ef`. Without that file (`--pages` or
  `$MCGREGOR_HINDI_PAGES`) the importer stops and says so.
- **Print:** DSAL has page images of the front matter only. They were read for the signs, labels and
  abbreviations (pp. x–xx). The repairs of the text rest on the dictionary itself and not on its printed pages.
- **Included:** the whole dictionary as DSAL has it, 34,975 articles.
- **Excluded:** the front matter.
- **Missing at DSAL:** pages 192, 817 and 1068, some twenty articles on page 1045 (from *stabdh* to *sthagan*,
  *strī* among them), and single words that other articles refer to, such as *dīkhnā*, *kabhī* and *skūl*.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: writes everything below that is not made by hand |
| `source.py`, `parse.py`, `labels.py` | cut the pages into articles, an article into words and meanings, and turn labels into tags, dialects and remarks |
| `lexicon.py`, `roman.py`, `latin.py`, `agree.py` | the headwords in both spellings, the transliteration of words printed in Devanagari only, and the comparison of the two |
| `phrase.py`, `supply.py`, `ring.py`, `twins.py` | write out `~` and `˚X`, put back a headword that DSAL lost, and join what the book prints in two places |
| `refer.py`, `meaning.py`, `gloss.py` | cross-references, meanings, and the wording of the English |
| `origin.py`, `cdial.py`, `chosen.py` | read the etymologies, look their words up in Turner's dictionary, and read the decisions on them |
| `rows.py` | rows, tags and links |
| `corrections.csv` | by hand: 725 repairs of DSAL's text (`Find` → `Replace`, with the reason) |
| `slips.csv` | by hand: 988 typing slips, 813 of them in Hindi, 92 in Sanskrit and 83 in English words |
| `headwords.csv` | by hand: 545 headwords whose Devanagari and transliteration disagree, with the evidence for the right one |
| `phrases.csv` | by hand: 286 phrases that the rules would write out wrongly |
| `bases.csv` | by hand: the Hindi word meant by the etymology of 680 words |
| `etyma.csv` | by hand: the entry of Turner's meant by the etymology of 633 words, or none |
| `audit.jsonl.gz` | every article: what became of it and of each word in it, and where its etymology leads or why it leads nowhere |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample and the verdicts on it, counts and checksums |

## Articles → audit → rows

| | in the book | what became of them |
|---|---:|---|
| articles | 34,975 | 34,972 have a row; three (359:15, 715:20, 859:28) only name two other headwords |
| words inside them | 28,066 | 26,618 have a row of their own |
| | | 782 are examples of use (entry texts) |
| | | 329 have an article too, and 242 stand under another word of the phrase as well: one row each |
| | | 84 only repeat the headword, 10 are treated in another article, and one (455:20) is lost in DSAL's text |

| row | `Entry_Key` ends in | rows |
|---|---|---:|
| the word that an article is about | `:e<n>` | 34,972 |
| a phrase, compound or derivative inside an article | `:s<n>` | 26,618 |
| another wording of one of these (`~ करना, or देना`) | `:s<n>+<m>` | 1,582 |
| the same word in a second language | `:oaw`, `:h` … | 552 |
| | | **63,724** |

## Modelling

- `Entry_Key` is `mcgregor:p<page>:e<number on that page>`. `Source` gives the page and the headword,
  `mcgregor[p. 398, s.v. ¹jholā]`.
- **Languages.** Words labelled Brbh. (Braj literature), Av. (Awadhi literature) and E.H. (early Hindi
  literature) are rows of Braj, Old Awadhi and Old Hindi. With two such labels, or with one beside a
  label for a region, a word has a row in each language. A label that stands before a single meaning only is
  part of that meaning, "(2) (Braj) …".
- **Regions.** W., E., N. and Panj. (one region, p. xii), Raj., Bihar., S. and S.H. are the seven varieties
  `mcgregor-h-…` in `cldf/dialects.csv`. The book gives no places for them.
- `Form` is McGregor's transliteration. A hyphen that the Devanagari lacks marks a prefix, and stands as a
  raised dot (`a·sār`), which the sound profile drops. Phrases, compounds and derivatives are printed in
  Devanagari only; their transliteration follows that of the headword and of the words that they contain.
- `Gloss` has the numbers of the meanings, `(1) …; (2) …`, with abbreviations written out. A general
  meaning before the numbers stays in front of them. Where the book only refers to another word (`= X`,
  `id.`, `see X`), the gloss is the meaning of that word, and of its senses only those of the word class that
  the reference is given for: *sugandhi* f. = *sugandh* means 'fragrance; aroma' and not 'sweet-smelling'.
  526 rows have no gloss, mostly because the book itself gives only a word class.
- `Notes` has the postposition that a phrase asks for ("with ko (को)"), remarks on use, "Urdu rather than
  Hindi", and "Cited from Platts" or from the *Hindī śabd-sāgar*, McGregor's sign that a word is not current
  in the standard language.
- `Tags` come from the printed labels: word class, gender, `dialectal`, `colloquial` and so on. Slang,
  euphemistic, ironic and humorous words (58) have that label in `Notes`, because Jambu has no tags for them.
  A label that belongs to a single meaning stands in the gloss.
- `Etymology` is the printed bracket. An etymology that belongs to one meaning has its number, "(3) …".
- `Phonemic` has the pronunciation that McGregor adds to 76 rows.

## Links

A row has one kind of link. McGregor says that "most of the source-words and constructs cited are to be found in
Turner" (p. xi), and the raised numbers after them are Turner's numbers for homonyms.

| in the book | in Jambu | words | linked |
|---|---|---:|---:|
| `[X-]`, `[f. X-]`: an Old Indo-Aryan word | inherited from Turner's entry (`Parameter_ID`) | 5,077 | 4,864 |
| `[cf. X-]`, `[conn. X-]` | the same, but only if Turner has the Hindi word there | 1,789 | 658 |
| `[ad. X-]`: adapted from it | borrowed (`Borrowed_From_Key`), with `loan:Sanskrit` | 715 | 442 |
| `[S.]`: a Sanskrit loan | the same | 10,474 | 3,524 |
| `[cf. H. X]`, `[H. X + H. Y]` | formed from these headwords (`Derivation_Parent_Keys`) | 5,669 | 5,616 |
| `= X` without a bracket, if X is the same word in another spelling | `Variant_Of_Key`, tag `alternate` | | 3,034 |
| `[P. X]`, `[A. X]`, `[Engl. X]` … | the tags `loanword loan:<language>`, no link | | |
| `[conn. H. X]`, `[?? …]` | in the etymology only | | |

(Words with rows in two languages are counted once.) A phrase, compound or derivative inside an article is
derived from its headword, and from both words if it stands under both.

- **No such headword.** Turner lacks two thirds of the Sanskrit loans, and 600 of the other words. Such a word
  has its etymology and no link. The audit gives the reason for every word.
- **Homonyms.** Where several headwords fit, `bases.csv` and `etyma.csv` say which one is meant. The meaning
  decided. If a loan has the meanings of two of Turner's homonyms, it has the link of its first meaning.
- **Words that only sound alike.** The meanings of 1,717 words were found to have no English word in common with
  the entry that their spelling led to. All were read, and 134 of them have no link now: *aj* 'unborn' is not
  *ajá* 'goat'. Suffixes and prefixes have no link to Turner.
- **Another form of the word.** For 203 words Turner's headword has another ending or prefix than McGregor's
  etymon (*aṅguṣṭhiya-*: 138 *aṅguṣṭhya*).
- **Two words that name each other** (*papītā* [f. H. *papaiyā*], *papaiyā* = *papītā*): the one with an
  etymology keeps its link (four pairs).
- A question mark before an etymology stays in `Etymology`, and the word is linked.

## Repairs of DSAL's text

DSAL's text was typed by hand. The slips were found by comparison: Devanagari against transliteration letter by
letter; rare Hindi words against McGregor's headwords, Platts's dictionary and word counts of modern Hindi;
Sanskrit words against all words that Turner prints; and English words against the meanings of all other sources in
Jambu. Reading every article whose parts did not add up found the rest.

- **Lost or doubled signs** (`corrections.csv`): brackets, `=`, `~`, full stops after abbreviations, word classes,
  and articles that were cut in two or run together.
- **The headword of a phrase.** Some 2,700 phrases have lost their `~`: *करना* under *ख़ुशामद* is *ख़ुशामद करना*.
  `supply.py` puts the headword back by the word classes, and `phrases.csv` holds the exceptions.
- **The verb of a phrase.** In some 55 phrases DSAL has *uṭhānā* 'to raise' for *uṭhnā* 'to rise' or the like. The
  meaning showed it, or the same phrase in Platts's dictionary.
- **Headwords.** Where the two spellings disagree, the alphabetical order of the articles shows that the
  transliteration is nearly always right. For 65 headwords the order fits neither spelling; there the meaning or
  the etymology decided.
- **References** that are spelt like their own headword, or that lack the number of a homonym, were set right
  where the meaning shows which word is meant.

## Transcription

`conversion/mcgregor-hindi.txt`, after pp. xi and xx of the book. Every form tokenizes without `�`.

| McGregor | Jambu | |
|---|---|---|
| aṁ, āṁ, iṁ … | ã, ā̃, ĩ … | a nasal vowel |
| ă | a | the weak *a* of *ācăman* |
| â, ê, î, ô, û | ā, ē, ī, ō, ū | two vowels joined in a compound |
| ě | ɛ | *kěh* |
| r̥ | r̩ | |
| ü | u | *kamaümr*: the *u* is a syllable of its own |
| kh, ṛh … | kʰ, ṛʰ … | |
| nh, mh, lh | nʰ, mʰ, lʰ | as in the profile of Turner's words; in about half of them the letters belong to two syllables (*kanhār*) |
| ṅ | ŋ | |
| ḵẖ, ḡ, q, z, ẓ, f | x, ɣ, q, z, z, f | |
| ḥ, ṃ | ḣ, ṁ | |
| ʿ, ʾ | the same | |

## Seeded audit

`sample.csv` (seed `mcgregor-hindi-2026-12-31-r1`: 20 headwords and 20 words from inside an article), read field
by field against DSAL's text, with the verdicts in `sample-review.csv`: **0/40 material errors**. Earlier rounds,
200 words in all, had none either. Most errors were found in other ways, by reading all rows of one kind:
meanings that begin with a sign or a label, rows without a word class, phrases with one word, meanings taken from
another article, and every link that a change of the rules touched.

Edge cases checked: the first and last pages, articles cut in two or run together, homonyms with raised
numbers, references to a single meaning or to a phrase, words with a general meaning before the numbers,
combining forms, prefixes and suffixes, and words with two languages.

## Limits

- DSAL has no images of the dictionary's pages, so nothing could be compared with the print. A slip that gives
  another good word may be left, above all in the 13,852 compounds printed in Devanagari only.
- The decisions in the tables made by hand are Claude's work, and no person has checked them.
- Some 70 references name a word that DSAL's text lacks or that could not be found. They stand in the notes
  ("the same as …").
- A word without a link is not thereby a word without an origin. Turner's dictionary leaves out most learned
  words; 6,013 of them lead to Macdonell's Sanskrit dictionary since 2 January 2027, through the etymology sidecar
  ([review](../../../../../source_checklists/20270102-learned-words-review.md)). Most Persian, Arabic and English source words have no link.
- `tests/test_mcgregor_1993.py` checks the reading on short articles in the style of the book, because the
  pages are not in the repository. Where they are (`$MCGREGOR_HINDI_PAGES`), it also runs the importer and compares
  the result with the installed files.

## Commands

```bash
uv run python data/other/forms/raw_data/mcgregor_hindi_1993/import_source.py --pages pages.tar.xz            # dry run
uv run python data/other/forms/raw_data/mcgregor_hindi_1993/import_source.py --pages pages.tar.xz --install
uv run python -m pytest -q tests/test_mcgregor_1993.py
```

The importer reads Turner's headwords and Hindi words from `data/cdial/` and merged entries from
`cldf/merges.csv`, and nothing from the compiled tables.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and release will
bring up to date.
