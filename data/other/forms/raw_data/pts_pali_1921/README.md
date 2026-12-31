# The Pali Text Society's Pali–English Dictionary (1921–25)

T. W. Rhys Davids and William Stede, *The Pali Text Society's Pali–English Dictionary* (Chipstead:
Pali Text Society, 1921–1925). Citation key `rhysdavids1921`.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/pali/>, 733 pages copied on 31 December 2026 and used with
  permission via the SARVA project. The pages are not redistributed: `pages.tar.xz`, SHA-256
  `f61682edcdc24f947b348e2b0f7f0fbe5d603070302399ff4ccfef0472f98b11`. Without that file (`--pages` or
  `$PTS_PALI_PAGES`) the importer stops and says so.
- **Licence:** the Pali Text Society put the dictionary under CC BY-NC 3.0 on 10 May 2013,
  <https://palitextsociety.org/copyright-information/>.
- **Print:** repairs were read from a scan of the first edition,
  <https://archive.org/details/palitextsocietys00pali>. The list of the texts cited is from there too,
  because DSAL does not have it.
- **Included:** all 16,280 articles of DSAL's text, which has the book's Additions and Corrections
  worked in.
- **Excluded:** the preface, the lists of abbreviations and the afterword. 511 articles are no words of
  their own and stay in the audit only (see the table below).

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, writes everything below that is not made by hand |
| `extract.py`, `markup.py` | cut the pages into articles; make one line of marked text of each, with its references set apart |
| `heading.py`, `pointers.py` | the words of a heading and their classes; articles that only refer to another one |
| `body.py`, `gloss.py`, `labels.py` | meanings, phrases and forms inside an article; clean meanings; "3rd pl. aor." and the like |
| `model.py` | the index of all headwords, and how one article hangs on another |
| `origin.py`, `link.py` | what a square bracket claims, and which parent follows. `link.py` uses `match.py` of the package of [Turner's Nepali dictionary](../turner_nepali_1931/), which looks words up in CDIAL, so a change there can change links here |
| `rows.py`, `citations.py`, `outputs.py` | rows and entry texts, the passages cited, audit, sample and manifest |
| `corrections.csv` | by hand: 507 repairs of the text (`find` → `replace`, with their kind) |
| `editorial.csv` | by hand: 8,544 decisions on 6,509 articles |
| `texts.csv` | by hand: the 75 signs of the texts that the book cites |
| `citations.csv.gz` | the passages cited, one per line |
| `audit.jsonl.gz` | every article: its text, repairs, status, rows, remarks left out of the rows, link, and claims considered and rejected |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample, the verdicts on it, counts and checksums |

## Articles → audit → rows

| article | audit status | articles | rows |
|---|---|---:|---:|
| a word with a meaning | `own` | 14,604 | 18,369 |
| a word that the book leaves without a meaning | `own, no meaning` | 26 | 27 |
| `X see Y`, "is spelling for Y" | `variant` | 590 | 620 |
| "aor. of Y", "Caus. of Y" | `inflected` | 264 | 286 |
| `X = Y`, where X is Y with an ending | `derived` | 165 | 187 |
| `X = Y`, another word with the same meaning | `equal` | 120 | 134 |
| a reading that the book itself doubts or rejects | `left out: …` | 253 | 0 |
| a reference to an article that has the word already | `left out: …` | 233 | 0 |
| a letter, an affix, a sound, a root quoted from grammarians, a word that occurs only negated | `left out: …` | 25 | 0 |
| | | **16,280** | **19,623** |

There are more rows than articles because a heading can print several spellings (`:variant:<n>`, 691
rows) and an article names forms and derived words that have no article of their own (`:inflection:<n>`,
3,163 rows). Many common verbs stand in the book only in that way: *vaḍḍheti* under *vaḍḍhati*,
*manasikaroti* under *mano*.

## Modelling

- `Language_ID` is `Pa`.
- `Entry_Key` is `rhysdavids1921:p<DSAL page>:e<number on that page>`. `Source` gives the page and the
  headword, `rhysdavids1921[p. 90, s.v. assa³]`, and `pp. 336–339` for an article that fills several
  pages. The pages are DSAL's, which run from 1 to 733; the first edition begins again at 1 in each of
  its parts. DSAL files an article that runs over a page break on the page where it ends, so the page of
  the first article on a page can be one too high (30 of the first 90).
- `Form` is the printed spelling. Shortened spellings are written out (`Apakāra & ˚ka` gives *apakāraka*),
  and `˚` is a hyphen: *-gāmin* occurs only at the end of compounds.
- `Gloss` holds the meanings, joined with `; `, without references, Pali quotations and grammar, and with
  abbreviations written out. Figurative and literal senses begin with `(fig.)` and `(lit.)`. 317 rows
  have none: the book gives none for the word, and most are passives and causatives, where the meaning
  of the simple verb would be wrong.
- `Etymology` holds the square bracket of the article in full.
- `Notes` say what a form is ("aorist of *X*") and hold remarks on grammar ("with accusative").
- `Tags` come from printed labels: word class, gender, tense, case. A noun that is printed without a
  gender has none here; where CDIAL gives one, it is masculine in 92% of the cases. `uncertain` stands on
  words that the book calls doubtful and on two loans.
- The entry texts (`usage`, 3,145 with 11,770 lines) hold the compounds and phrases that the book
  explains inside an article. `*-divasa*` under *ajja* stands for *ajja-divasa*, and `*udar-*` under *aggi*
  for *udar-aggi*. Compounds are not rows, except for some verbs and words with forms of their own.

## Links

The first of these that applies decides (`link.py`):

1. CDIAL prints the same Pali word with a compatible meaning. Its parent is taken over (4,707 articles).
2. The bracket names the Vedic or Sanskrit word that the Pali word continues, and CDIAL has one such
   headword with a compatible meaning (154).
3. The bracket forms the word from other Pali words ("adhi + gama", "fr. *X*", "abstr. of *X*"). These
   are `Derivation_Parent_Keys` (5,210).

A form that hangs on another word stands under an entry of its own where CDIAL prints that very form
there: *vaḍḍheti* 'to increase' under 11382, *vaḍḍhati* under 11376. There are 91 of these, all read by
hand, because an aorist can look like a noun (*nivatti*). Where CDIAL lists a word under several entries,
the others are second choices in the etymology sidecar.

`editorial.csv` decides 3,595 further articles, 604 of them by a CDIAL entry and 55 by "none". The other
2,936 are formed from Pali words. In some 1,000 of these the bracket names the words, but not so that a
rule could find them. In about 1,930 the book gives only a root ("fr. ava + man"), the Sanskrit word ("Sk.
dūṣaka") or no origin at all; Claude chose the verb with that prefix and root, or the word from which it is
plainly formed. The bracket in `Etymology` shows which case it is, because it always has the book's own
words.

Never linked, but listed in the audit: claims with "?", "perhaps" or "probably", alternatives ("either …
or"), numbered etymologies, and roots that no Pali word shows. 1,291 articles have no link, and 868 hang
on the word to which they refer.

| link of the row | rows |
|---|---:|
| under a CDIAL entry (`Parameter_ID`) | 5,461 |
| under several CDIAL entries (etymology sidecar, 172 links) | 85 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 7 |
| form or spelling of another row (`Variant_Of_Key`) | 3,937 |
| derived from one word, or a compound of several (`Derivation_Parent_Keys`) | 5,193 + 3,649 |
| none | 1,291 |

The IDs in `data/other/forms/etymologies/20261231-pts-pali.csv` follow from the order of the rows, so run
the importer again after any change to the rows. A word that CDIAL lists has two rows under the same
entry, one from each book, as with every other source.

## Decisions by hand

`editorial.csv` has the columns `page`, `entry`, `headword`, `field` and `value`. Fields that end in a word
(`gloss lajjitā`) belong to that form of the article, the others to the headword. The importer stops if a
decision has no effect or names a CDIAL number that is no main entry.

| field | value | decisions |
|---|---|---:|
| `link` | a CDIAL number, `borrowed N`, `borrowed? N` (doubtful); several joined by `\|`, the first preferred; `formed 5.5 90.2` with the articles it is formed from (`5.5:agghāpeti` is a form in article 5.5); `parts`: use rule 3; `none` | 3,652 |
| `gloss` | the meaning; empty for none | 2,138 |
| `relation` | what the article is: `own`, `own, no meaning`, `variant 95.21`, `inflected 506.14 grd.`, `equal …`, `derived …`, `left out: …` | 948 |
| `phrase …` | a new meaning for the line of that phrase in the entry text, or with `*…*` before it a new line; empty drops the line | 775 |
| `labels` | forms inside the article, `word: label = meaning`, joined by ` \| `; `word:` alone drops one | 287 |
| `add` | further lines of the entry text, joined by ` \| ` | 369 |
| `tags` | the word classes | 184 |
| `usage …` | what an abbreviation in the phrases stands for | 152 |
| `forms` | the spellings in the heading, joined by `\|` | 39 |

## Repairs of the text

| kind | repairs | example |
|---|---:|---|
| `keying` | 213 | "ohariot with" for "(chariot with"; in 69 of them p stands for the þ of a Gothic, Old English or Avestan word: "hliup" for "hliuþ" |
| `misprint` of the book | 123 | "limbs or ports" for "limbs or parts" |
| `hyphen` | 96 | "confessionformula", where the printed line ends after "confession-" |
| `bracket` | 68 | "(" typed for "[", or one that is missing |
| `short form` | 7 | a heading or an abbreviation written so that the importer can read it: "as companion" for "as compⁿ" |

They were found by comparing all headwords with the scan, by checking brackets, order and spelling, and by
reading all meanings. The printed page decided. About half of the odd English spellings turned out to be
misprints of the book. Its older spellings (*wel-come*, *pallanquin*) stay.

## Passages cited

`citations.csv.gz` has 118,792 lines with the columns `Entry_Key`, `Siglum`, `Locator` and `Role`. The
volume is written out for each number: `Vin iii.14, 78` gives `iii.14` and `iii.78`. `Role` is empty where
the passage has the word itself (68,879), `compound` where it has a compound or phrase with it (41,473),
`comparison` where it is about another word or a Sanskrit text (8,406), and `form` for the words that the
book marks with an asterisk (34): no text has \*pura 'before', only *purato* and the like, so such a word gets
no date. The *Jātaka* is cited by volume and page, so its verses cannot be told from its prose. If a heading prints two forms, the first has the
passages. Articles that are left out have none.

`texts.csv` gives title, language, kind and edition of the text behind each of the 75 signs. `Listed` is
`no` for the 21 signs that the book's own list lacks. `data/texts/sigla.csv` leads from the signs to the
dates of the texts.

## Transcription

`conversion/pts-pali.txt` turns the book's spelling into that of CDIAL's Pali words: *e* and *o* are long
except before two consonants (*ēka*, but *ettha*), aspirates have ʰ, `n` before *k* and *g* is ŋ, and the
niggahīta, printed ŋ, is ṁ. Every installed form is converted without `�`.

## Seeded audit

`sample.csv` (seed `pts-pali-r15`, 20 articles, drawn after the last change to the rules and read against
the source text) with the verdicts in `sample-review.csv`: **0/20 material errors**, and none in the ten
articles after them. Fourteen earlier rounds, 560 articles, found 13, each fixed with its whole class
before the next draw. `manifest.json` lists them (`seeded_sample_history`).

Because a sample shows a missing sense only by chance, a script also compared the English words of every
article with those of its rows, and the 2,550 places where they differed were read. That completed or
corrected some 140 meanings and freed 31 headwords from the meaning of a compound inside their article.
In the entry texts some 200 lines had lost their headword or carried the meaning of a neighbouring word;
after their correction 100 lines drawn at random had no wrong meaning.

Edge cases read in full: articles over several pages, headings that name two words, homonyms, affixes,
all articles that only refer to another one, words whose meaning shares nothing with that of their CDIAL
parent, all forms that are named only within a sentence, all rows without a meaning, and the articles
left out.

## Limits

- The text was compared with the scan by headword and wherever something looked wrong, not proofread letter
  by letter. Slips in references and in the Sanskrit, Greek and other words that the brackets compare are the
  likeliest to remain.
- Forms that the book prints in plain type after "aor.", "pp." and the like stay in the audit, and so do
  most phrases in plain type.
- A few feminines in short -a, a few misplaced references to homonyms and some 45 volume numbers that do
  not exist are the book's own and are kept.
- `tests/test_pts_pali_1921.py` checks the parsing on short pieces of text, because the pages are not in
  the repository.

## Commands

```bash
uv run python data/other/forms/raw_data/pts_pali_1921/import_source.py --pages pages.tar.xz            # dry run
uv run python data/other/forms/raw_data/pts_pali_1921/import_source.py --pages pages.tar.xz --install
uv run python -m pytest -q tests/test_pts_pali_1921.py
```

The importer reads `cldf/forms.csv` and `cldf/edges.csv` and needs the real files, not Git LFS pointers. It
uses CDIAL's words only, so its result does not change when its own rows are in there. If CDIAL's table gains
Pali words, links here can change. The committed tables and those built from main at `ccb948df`, which have two
more, give the same rows. Links that are added to the etymology sidecar later, for words that have none from
here, stay there when the importer runs again.

Deferred: the compiled tables in `cldf/` and the browser database, which the next rebuild and release bring
up to date.
