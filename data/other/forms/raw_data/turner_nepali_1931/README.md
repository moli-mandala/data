# Turner, *A Comparative and Etymological Dictionary of the Nepali Language* (1931)

Ralph Lilley Turner, *A Comparative and Etymological Dictionary of the Nepali Language*, with
indexes of all words quoted from other Indo-Aryan languages compiled by Dorothy Rivers Turner
(London: Kegan Paul, Trench, Trübner, 1931; xxiii + 932 pp.). Citation key `turner1931`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/turner/>, 654 pages copied on 31 December 2026 and used
  with permission via the SARVA project. The pages are not redistributed: `pages.tar.xz`, SHA-256
  `5b2807e3070dbf9c427742efb0ce23a3e07e52f5a587d242dc2e8c99d37885d0`. Without that file
  (`--pages` or `$TURNER_NEPALI_PAGES`) the importer stops and says so.
- **Print:** repairs were read from a scan of the first Indian reprint (New Delhi: Allied Publishers,
  1980), <https://archive.org/details/pydw-a-comparative-and-etymological-dictionary-of-the-n>.
- **Included:** all 26,504 articles, that is the dictionary (DSAL pages 1–644) and its Addenda (pages
  645–654). DSAL has worked in the printed corrigenda, except for one article that they insert,
  `karsimlā`; it is added from the scan, which makes 26,505.
- **Excluded:** the introduction, the list of abbreviations and the indexes of words from other
  languages. Eight headings are no words (a letter, six remarks on spelling, an empty heading) and
  stay in the audit only.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, writes everything below that is not made by hand |
| `extract.py`, `parse.py` | cut the pages into articles and an article into its parts |
| `headwords.py`, `model.py` | resolve cross-references, complete shortened spellings, word the texts |
| `origin.py`, `match.py`, `link.py` | what a bracket claims, what CDIAL has, and which parent follows |
| `rows.py`, `outputs.py`, `devanagari.py` | rows, audit, sample, manifest, the `Native` column |
| `corrections.csv` | by hand: 1,641 repairs of DSAL's text (`find` → `replace`, with their kind) |
| `print.csv` | by hand: what DSAL left out, namely 313 question marks before headwords, 250 page numbers, one spelling in Devanagari and one article |
| `editorial.csv` | by hand: 735 decisions on single articles, each with its reason |
| `audit.jsonl.gz` | every article: DSAL's text, its repairs, status, rows, link, and the links considered and left out |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample, the verdicts on it, counts and checksums |

`match.py` contains nothing particular to Nepali and can serve other dictionaries.

## Articles → audit → rows

| article | audit status | articles | rows |
|---|---|---:|---:|
| with a meaning of its own | `entry` | 19,191 | 20,109 |
| `X, v. Y` | `variant` | 5,699 | 5,805 |
| `X = Y q.v.` | `equals` | 595 | 599 |
| `X, in Z q.v.` (X occurs only in the phrase Z) | `phrase` | 570 | 578 |
| `X, emph. of Y`, `X, 3rd sg. past of Y` | `grammatical form` | 166 | 177 |
| `X, v. Y` that keeps a row of its own | `own row` | 37 | 37 |
| in the Addenda, on a word of the dictionary | `addendum` | 239 | 0 |
| no word | `left out: …` | 8 | 0 |
| | | **26,505** | **27,305** |

There are more rows than articles because an article can print other spellings (`:variant:<n>`, 797
rows), inflected forms (`:inflection:<n>`, 136 rows) or refer to two words at once (`:homonym:<n>`,
114 rows). Of the 37 cross-references with a row of their own, 16 name a word that has no article, 11
stand in CDIAL under another entry than the word they name (`gayo` 'went' beside `jānu` 'to go'), and
in 10 pairs one word is Nepali and the other a loan (`tār`, v. `tāṛ`, which is Hindi). The text of the
239 articles in the Addenda joins the row of the word they supplement; the Addenda have one new word,
`allo`.

## Modelling

- `Language_ID` is `N`. Turner's labels W., E. and Darj. are the dialects `turner-n-western`,
  `turner-n-eastern` and `turner-n-darjeeling`; Tarai is CDIAL's `cdial-N-tarai`.
- `Entry_Key` is `turner1931:p<DSAL page>:e<number on that page>`. `Source` gives the printed page
  and the headword, `turner1931[p. 298, s.v. thun²]`. The two page numbers differ for 250 articles:
  DSAL files an article that runs over a page break on the page where it ends, and its page 584 also
  holds printed page 585.
- `Form` is the printed romanisation. Spellings printed in part are completed: `adhikāri, l. -ī` gives
  `adhikārī`.
- `Native` is written from the checked roman headword (`devanagari.py`). Turner romanises letter by
  letter, and DSAL's own Devanagari has more typing errors. Only headwords have it.
- `Gloss` holds the meanings, joined with `; `, with Turner's abbreviations written out. A
  cross-reference takes the meaning of its target, and `(in Z) …` marks the meaning of a phrase. 23
  rows have none, because the word they refer to is missing from the book.
- `Etymology` holds Turner's square bracket in full, and that of the Addenda after it. No part of it
  goes into the meaning.
- `Notes` holds remarks on the form: `= X`, `oblique <i>-a</i>`, uses without a tag of their own.
- `Tags` come from printed labels only: word class, `formal` for l. (learned), `colloquial` for pop.,
  `archaic` for old and obsol., `uncertain` for a printed question mark. `loanword` stands on every
  borrowed word, and `loan:<Language>` names the lender that the bracket or a decision by hand gives.
- Inflected forms printed as whole words (`obl. thuna`) are variant rows with the tags of the form.
  Bare endings (`obl. -a`) stay in `Notes`.
- Phrases, examples and remarks on use go to the entry texts (`usage`, 5,084), literal translations
  too (`literal-gloss`, 62).

## Links

The first of these that applies decides (`link.py`):

1. CDIAL prints the same Nepali word with a compatible meaning. Its parent is taken over, because CDIAL
   is Turner's later judgement (4,605 words).
2. The bracket opens with the Sanskrit or reconstructed word that the Nepali word continues, and CDIAL
   has one such headword (156 words).
3. The bracket calls the word a loan. The parent is the lender's own word if CDIAL prints it, or else
   the Sanskrit word behind it (1,912 words). Loans from Persian, Arabic, English and other languages
   outside CDIAL have tags only, and so have words that Turner only compares ("lw., cf. Tib. …").
4. The bracket derives the word from other Nepali words (`der. X`, `cmpd. X and Y`, `metath. for X`).
   These are `Derivation_Parent_Keys`.

A word is borrowed if either book says so. CDIAL lists many loans among the inherited words without a
remark, so the 1931 bracket decides there (`kero` 'plantain', "lw. EH. or Bi."). Other loans only CDIAL
marks ("N. cā̃d ← H."), and its compiled table does not show it. Where CDIAL takes a loan back
("wrongly ← Sk."), the word is inherited: `jwālo`, `juwān` and `seu`.

`editorial.csv` overrides the first three: 397 words get a parent chosen by hand, 45 get none, and 31
are called loans by the end of the bracket or by CDIAL's text. It was filled by reading every link whose
two meanings share no word, every Nepali word of CDIAL that no link reached, and every remark in CDIAL's
text beside a Nepali word (`←`, `→`, "lw.", "ND …", "rather").

Never linked, but listed in the audit: 930 claims with "perh.", "prob." or "?", comparisons ("cf.",
"v."), and words that Turner only sets side by side.

| link of the row | rows |
|---|---:|
| under a CDIAL entry (`Parameter_ID`) | 4,405 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 1,824 |
| in the etymology sidecar | 391 |
| variant of another row (`Variant_Of_Key`) | 7,068 |
| derived from one word, or from several (`Derivation_Parent_Keys`) | 3,135 + 832 |
| none | 9,650 |

The sidecar `data/other/forms/etymologies/20261231-turner-nepali.csv` holds 493 links that the source
file cannot express: a parent that is a word of a modern language, a word that CDIAL lists under
several entries, or a loan from a numbered section of an entry. Its IDs follow from the order of the
rows, so run the importer again after any change to the rows.

After them stand 1,534 links that were added to 1,366 of the words without one; see the
[review](../../../../../source_checklists/20261231-origins-review.md). Links for 1,025 learned Sanskrit words
followed on 2 January 2027 ([review](../../../../../source_checklists/20270102-learned-words-review.md)). The importer keeps all of them.

A word that CDIAL lists has two rows under the same entry, one from each book, as with every other
source.

## Repairs of DSAL's text

| kind | repairs | example |
|---|---:|---|
| lost ñ | 467 | `paca` for `pañca`; DSAL drops the letter nearly everywhere |
| letters | 349 | letters missing, swapped or with the wrong mark, mostly in cited words |
| line end | 285 | `house- building`, where the printed line ends |
| headword | 252 | the bold headword disagrees with the page |
| typing slip | 117 | "to window" for "to winnow" |
| typography | 91 | brackets, italics, raised letters |
| misprint in the book | 33 | |
| lost space | 26 | two words run together |
| lost words | 21 | a passage skipped between two similar words |

They were found by comparing the roman headword with the Devanagari, by aligning every page with the
machine-read text of two scans, and by reading lists of rare letters, words and abbreviations. The
image of the page decided each time.

## Transcription

`conversion/cdial.txt`, the profile of CDIAL's own Nepali words, so that both books show a word in the
same way. Every installed form tokenizes without `�`.

## Seeded audit

`sample.csv` (seed `turner-nepali-r8`, 20 articles, drawn after the last change to the importer, the
repairs and the decisions by hand) with the verdicts in `sample-review.csv`: **0/20 material errors**.
Eight earlier rounds, 264 articles, found four, each fixed before the next draw: a meaning cut at a
Nepali word inside it, a verb's causative read as its origin, a stray remark in a meaning, and only one
parent for `der. X and Y` (`manifest.json`, `seeded_sample_history`). One of the rounds was read against
the printed page.

Edge cases checked: the first and last pages, the Addenda, articles across a page break, long lists of
phrases, rare symbols, articles with two brackets, every meaning printed after a phrase, and the eight
headings left out.

## Limits

- The brackets were compared with two machine-read scans and spot-checked, not proofread letter by
  letter.
- Raised letters that DSAL typed on the line inside italics (`zonu` for `zonᵘ`) cannot be told apart
  and stay as they are.
- `tests/test_turner_nepali_1931.py` checks the parsing on short pieces of text, because the pages
  are not in the repository.

## Commands

```bash
uv run python data/other/forms/raw_data/turner_nepali_1931/import_source.py --pages pages.tar.xz            # dry run
uv run python data/other/forms/raw_data/turner_nepali_1931/import_source.py --pages pages.tar.xz --install
uv run python -m pytest -q tests/test_turner_nepali_1931.py
```

The importer reads `cldf/forms.csv` and `cldf/edges.csv` and needs the real files, not Git LFS
pointers. It uses CDIAL's words only, so its result does not change when its own rows are in there.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and
release will bring up to date.
