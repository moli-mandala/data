# *Tamil Lexicon* (University of Madras, 1924–1936, Supplement 1939)

*Tamil Lexicon*, published under the authority of the University of Madras, six volumes (Madras, 1924–1936;
3,928 pages) and a Supplement (1938–1939; 423 pages). Citation key `madras-tamil-lexicon`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/tamil-lex/>, 4,352 pages copied on 31 December 2026 and used with
  permission via the SARVA project. The pages are not redistributed: `pages.tar.xz`, SHA-256
  `54c73e04665d731f8ed0c4b304dd657c04bb97565023ee325959e8af980cad04`. Without that file (`--pages` or
  `$TAMIL_LEXICON_PAGES`) the importer stops and says so.
- **Print:** doubtful places were read from the scans of the first edition at archive.org that `manifest.json`
  lists. They cover volumes I.1, II, III.2, IV and VI and the Supplement. No scan was found of I.2, I.3, III.1,
  III.3–5 and V.
- **Included:** all 104,614 articles of the main work (DSAL pages 1–3928, which are the printed pages) and all
  13,190 of the Supplement (DSAL pages 3929–4351, its pages 1–423).
- **Excluded:** the Tamil definitions and the quotations. Jambu's meanings are English, and DSAL's edition may
  not be passed on in another form. The names of the Tamil texts that the quotations come from are kept, in
  `citations.csv.gz`. Letters of the alphabet and syllables (318 articles) and signs for numbers (6) are in the
  audit only. The front matter (preface, plan, abbreviations) was used to read the articles.
- **Completeness:** the prefaces print 104,405 and 13,357 words. The counts of single parts differ by a few
  words, and by more for III.5, VI.2 and the Supplement (`manifest.json` has them all). Twelve pages of the parts
  with the largest differences were compared with the scans headword by headword; no word is missing. The
  differences lie in the book's own counts.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, writes everything below that is not made by hand |
| `extract.py`, `tamil.py` | cut the pages into articles; Tamil script, romanisation and alphabetical order |
| `parse.py`, `origin.py` | an article's word class, origin, cognates and meanings; what the note on the origin claims |
| `book.py`, `senses.py` | all articles with their repairs; "id.", "See X" and the final meanings |
| `english.py`, `wording.py` | abbreviations written out; the text of `Etymology` |
| `dravidian.py`, `link.py` | which entry of DEDR a word belongs to, and which parent it gets otherwise |
| `citations.py` | which Tamil texts an article cites |
| `rows.py`, `outputs.py` | rows, audit, sample, manifest |
| `headwords.csv` | by hand: 1,282 headwords whose two spellings disagree in DSAL's text, and the right one |
| `corrections.csv` | by hand: 1,365 repairs inside articles (`find` → `replace`, with their kind) |
| `references.csv` | by hand: 339 references ("See X") and the article they mean |
| `homonyms.csv` | by hand: 1,639 choices between words spelled alike, for the parts of compounds |
| `dedr.csv`, `loans.csv` | by hand: 504 decisions on DEDR entries, 383 on Turner's headwords |
| `editorial.csv` | by hand: 43 meanings, notes or origins worded anew, each with its reason |
| `works.txt`, `more-signs.txt`, `commentaries.txt` | the book's list of cited texts, other spellings of its abbreviations, and the names of commentaries |
| `capitals.txt` | names that keep their capital letter at the start of a meaning |
| `audit.jsonl.gz` | every article: status, link, the links considered and left out, repairs (without DSAL's text) |
| `citations.csv.gz` | every text cited for a word: `Entry_Key`, the book's abbreviation, the place |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample, the verdicts on it, counts and checksums |

`import_source.py` also loads `match.py` from the package `turner_nepali_1931`, which finds Turner's headword for
a Sanskrit word.

## Articles → audit → rows

| article | articles | rows |
|---|---:|---:|
| a word | 117,480 | 117,480 |
| a letter of the alphabet or a syllable | 318 | 0 |
| a sign for a number | 6 | 0 |
| | **117,804** | **117,480** |

Every article is one row, with all its meanings. An article of the Supplement is a row of its own, also where it
adds a meaning to a word of the main work, because the Supplement numbers its homonyms anew and does not say which
word of the main work it means. 18,978 articles take a meaning, or all of them, from the word they refer to.

## Modelling

- `Language_ID` is `Tamil`. Labels for places and communities are dialects: `Loc.` (local) is the tag `dialectal`;
  `(J.)` or Jaffna, *Nā.* (Nāñcil-nāṭu), *Pond.*, *Tinn.*, *Madr.*, *Brāh.* and others are 23 dialects, of which 16
  are new in `cldf/dialects.csv`. 4,705 rows have one.
- `Entry_Key` is `tamil-lexicon:p<DSAL page>:e<number on that page>`. `Source` gives the printed page, with the
  headword only where the book numbers homonyms: `madras-tamil-lexicon[p. 1177, s.v. kōṭaram²]`,
  `madras-tamil-lexicon[Supplement p. 1, s.v. a¹]`. DSAL files an article that runs over a page break on the page
  where it ends.
- `Form` is the book's romanisation with its hyphens, `Native` the Tamil script without the endings. Verbs are
  given as their root, as in the book. Where the verbal noun is not simply root and ending, `Notes` names it.
- `Gloss` holds the English meanings, numbered `(1) …; (2) …` as in the book, with its abbreviations written out
  (`l. tr.` is 'large tree') and small first letters. A label that holds for all meanings is a tag; one that holds
  for a single meaning stands before it, `(2) (local) …`. A word that is only referred to another ("See X") has
  the meaning of X, and `Notes` names X. Two rows have no meaning, because the book gives none.
- `Etymology` words the book's note on the origin and names the cognates it lists. It is empty where the links
  already say everything. `…` stands for the member of a compound that the book leaves to the reader.
- `Tags`: the word class, `tr` and `intr`, the class of the verb (the book's 4 is Tamil class 2, 5 is class 3, and
  11 is class 6), `loanword` and `loan:<Language>` for a word that is borrowed as a whole, and the book's labels:
  `colloquial`, `modern`, `vulgar`, `archaic`, `argot`.
- Literal meanings are entry texts (`literal-gloss`, 284).

## Links

The first of these that applies decides (`dravidian.py`, `link.py`):

1. **DEDR has the word.** DEDR took its Tamil words and most of their meanings from the *Lexicon*, so a word is
   recognised by its form and the wording of its meaning. DEDR often divides one article over several entries; the
   article then goes to the entry of its first meaning, and the audit names the others. 75 words belong to DEDR's
   appendix, the words borrowed from Indo-Aryan.
2. **The *Lexicon* calls it a form of another word** (*corr.*, *dial. var.*), or only says "See X" and X is spelled
   nearly alike: a variant of X. "See X" also stands for synonyms, which are not linked.
3. **The *Lexicon* derives it from words of its own:** it hangs on them. A compound hangs on all its members if
   the article of each is known, and otherwise on the first.
4. **The *Lexicon* derives it as a whole from a foreign word:** a loan. It is linked to the Sanskrit word if that
   is a headword of Turner's *Comparative Dictionary* (CDIAL) or stands inside one of its entries, with a meaning
   that fits. Loans from other languages have tags only.

The book marks a certain origin with `<`. Origins with *prob.*, *perh.* or *cf.* are worded in `Etymology` and
listed in the audit; they are no links (11,204 articles).

| link of the row | rows |
|---|---:|
| under an entry of DEDR (`Parameter_ID`) | 10,967 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 7,692 |
| variant of another row (`Variant_Of_Key`) | 3,975 |
| derived from one word (`Derivation_Parent_Keys`) | 16,006 |
| compound of several words (`Derivation_Parent_Keys`) | 46,248 |
| a loan without a link | 16,192 |
| none | 16,400 |

**Which homonym.** The book seldom says which of several words spelled alike a compound contains. The choice goes
by shared meanings, and `homonyms.csv` names the word where that does not decide or was wrong. For a Sanskrit
member the word is sought that the *Lexicon* itself derives from it (*kāla-* is *kālam*, *tulā-* is *tulai*).
These choices are the weakest part of the links. The 589 made by meaning alone and the 1,350 pairs in which a
compound and its Sanskrit member share no meaning were all read; 48 and about 95 of them were wrong and are
corrected.

**"id."** means the origin of the word before. In a row of compounds it can also mean only the first member of the
one before, or an earlier word than that. `book.py` tells these apart by the form of the headword; 54 cases were
settled by hand (kind `id.` in `corrections.csv`).

## Texts cited

`citations.csv.gz` has 84,836 lines: 825 texts, cited for 62,308 words. A citation of a commentary is kept apart
from the text itself, since *Aṭiyārkkunallār* on the *Cilappatikāram* is some 700 years younger than the poem.
The dates of the texts are in `data/texts/`; the abbreviations of this book have to be listed there
(`sigla.csv`, source `madras-tamil-lexicon`) before the tables are rebuilt.

## Repairs of DSAL's text

| kind | repairs | example |
|---|---:|---|
| headword | 1,282 | `aṭuppu-k-kari` beside அடுப்புக்காரி |
| letters | 617 | "Measure cf weight" |
| romanised word in a meaning | 152 | `ottōḻicai` for `ottāḻicai` |
| typography | 120 | italics and brackets |
| punctuation | 111 | a stop that hides a new meaning |
| divided word | 67 | சம்புபட் சம், where the printed line ends |
| numbering | 66 | a lost or doubled number of a meaning |
| "id." | 54 | see above |
| space | 41 | "Ad herent" |
| order, remarks left out | 74 | words that belong elsewhere in the article |
| others | 63 | references, units, lost words, word classes |

Every headword stands twice in the text, in Tamil script and in romanisation; where they disagree, the alphabetical
order, the other words of the article or the scan decided. The misprints of the meanings were found by reading
lists of rare words and by comparing them with the Tamil definition. DSAL always types the raised numeral ¹⁰ as ¹
and lacks 53 homonym numbers, which are restored (`book.py`). Some of the repairs are misprints of the book itself;
where there is no scan they cannot be told from DSAL's. Odd spellings that a scan confirms are kept, and the review
lists them.

## Transcription

The profile is `dedr`: DEDR writes Tamil as the *Lexicon* does. Hyphens between the parts of a word are kept.
