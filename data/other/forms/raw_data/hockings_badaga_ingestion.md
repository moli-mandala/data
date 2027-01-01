# Hockings & Pilot-Raichoor 1992 Badaga ingestion

## Scope and source identity

The source is Paul Hockings and Christiane Pilot-Raichoor, *A
Badaga-English Dictionary* (Mouton de Gruyter, 1992), DOI
[10.1515/9783110846058](https://doi.org/10.1515/9783110846058). The source PDF
is copyrighted and is not redistributed. Jambu contains extracted lexical
facts plus exact scan locators.

The dictionary/glossary, PDF, and OCR-heavy checklist addenda apply. The
ingested scope is the Badaga-English dictionary and incorporated gazetteer,
printed pp. 1-621 (PDF pp. 21-643). PDF pp. 443-444 are two inserted blank scan
leaves between printed pp. 422-423 and are excluded from pagination. Printed
p. 1 is a title and p. 2 is blank; lexical articles begin on printed p. 3.

Explicit exclusions are the front matter, blank leaves, English-Badaga reverse
glossary (a duplicate lookup index rather than independent attestations),
appendices, references, and publisher advertisement. A much expanded later
edition is described publicly, but no complete inspectable copy was available
and it is not silently combined with the supplied 1992 edition.

## Reproducible extraction

`hockings_badaga.py` renders the included pages at 300 dpi with pypdfium2 and
runs `tesseract -l script/Latin --psm 3 tsv`. Page JSON, including word
coordinates and confidence, is cached under
`.cache/ocr/hockings-badaga/pages/`. Extraction uses the printed two-column
geometry: dictionary heads begin at the outer head indentation and continuation
lines at a distinct inset. Every audit article retains PDF page, printed page,
column, vertical position, raw OCR, raw head, confidence, parsed fields, source
citation, DEDR tokens, and a stable `p…:c…:y…` source key.

Reproduction command (with the PDF path adjusted locally):

```sh
uv run python data/other/forms/raw_data/hockings_badaga.py \
  "$JAMBU_HOCKINGS_BADAGA_PDF" --workers 4 --install
```

The audit keeps the raw OCR of every article, so the parser can be run again without the PDF:

```sh
uv run python data/other/forms/raw_data/hockings_badaga.py --from-audit
```

This rewrites the audit, the word list and the fingerprints of the review decisions, and leaves the
raw text as it is.

The supplied hidden OCR layer was evaluated as an alternate representation.
It preserves reading order imperfectly, fuses columns on some pages, and loses
contrastive retroflex dots. A 20-entry, scan-backed calibration is checked in
at `20260818-hockings-badaga-calibration.csv`: the structural parser passed
20/20, the embedded layer differed from the scan on 9 heads, and the fresh pass
differed on 4. The four fresh-OCR errors were corrected in the durable overlay;
all 20 final calibration results pass.

## Transcription and editorial policy

The source distinguishes five short and five long vowels, marks length with a
colon, and uses Dravidianist underdots for retroflex consonants. Original OCR
forms are preserved in CLDF `Original`; the source-specific sound profile
changes only vowel-length colons to display macrons. Unambiguous OCR glyph
substitutions such as cedilla `ļ` for printed `ḷ` are mechanical.

The underdots confuse the OCR: it reads one of the letters of a dotted pair without its dot, or a
single dotted letter as two or three. `DOTTED_LETTERS` states what each group stands for, found by
comparing the heads with each other and with DEDR: `ṭt`, `tṭ`, `ṭtṭ` are `ṭṭ`; `ḍd`, `qd`, `ġd` are
a single `ḍ`; `ṇn` is a single `ṇ` and `ṇnṇ` is `ṇṇ`; `ḷl`, `ḷlḷ` are `ḷḷ`; `ṇd` and `ṇt` are `ṇḍ`
and `ṇṭ`. A plain `t/d/n/l` is not guessed to be retroflex when the dot has disappeared, except in
the three words of the gazetteer that occur hundreds of times (`Beṭṭu` "mountain", `-haṭṭi`
"hamlet", `Haḷḷa` "stream"). In running text `f` stands for a dotted `t` as well.

`20260818-hockings-badaga-readings.csv` holds what no rule can repair: English words that the OCR
ran together or misread (without an entry key), heads and passages of single articles, and 71 DEDR
numbers. The numbers were found by comparing all 10,029 citations with the words of the entry that
they name and of the entries one digit away: *tavuḍu* "bran" is cited as 3111 in one place and read
as 311 in the other. A number is corrected only where the right entry has the same word or the same
meaning, or where the same part of a compound is cited dozens of times with the right number.

The 20 visually reviewed articles lose the review marker after an accepted or
corrected overlay decision. The remaining articles are installed only
under the checklist's standing provisional-OCR policy: every emitted row has
the typed `uncertain` tag and its audit row has
`Review_State=needs_transcription_review`. The manifest in
`data/ocr-postcorrection.json` exposes the exact PDF crop for each stable key at
`/dev/ocr`; stale overlay decisions are rejected by an audit fingerprint.

Slash-separated forms are emitted as source-attested alternates with stable
variant relationships. The dictionary prints such a word once under each of its forms (`akki/hakki`,
`hakki/akki`) and refers from one form to the other with "cf. above" and "idem."; it is installed
once, with the other forms as its alternates, and the audit names for each repeated article the row
that holds its word (`repeats …`). Two articles are taken for one word when each names the head of
the other and meaning and word class agree; homographs stay apart. Keys that disappeared for this
reason are in `data/other/form_aliases/20261231-hockings-badaga.csv`.

The brackets of an article are divided: its analysis (`< ede+haṭṭi, ‘middle+hamlet’`) and the words
of other languages that it compares are the etymology, references to books and to other Badaga words
are notes, and scientific names and explanations stay in the meaning. Example sentences and proverbs
are left out. No fuzzy or form-similarity etymological links are created.

## Language, dialect, and graph decisions

All rows use the existing canonical `Badaga` language record (Glottocode
`bada1257`). The authors state that forms were collected throughout the
Nilgiris and may belong to any Badaga dialect, while the book does not
systematically identify which one. Consequently no per-entry dialect tag or
new dialect registry row is inferred. Terms such as *Gauda* in gazetteer prose
are social/community descriptions, not safe entry-level dialect assignments.

All DEDR numbers of an article stand in its etymology. What they say depends on the article:

- A simple word descends from the entry cited. A second number after "or" or a slash, and the second
  number of 31 articles that were read one by one (`TWO_ORIGINS`), is an alternative origin.
- The numbers of a compound or phrase belong to its parts (*maduve ma:ḍu* "to marry": 4694 *maduve*
  "wedding", 4797 *ma:ḍu* "to make"), so it is derived from them and is no reflex of either.
- The name of a place or person is not linked: the analysis says what the name is made of, not that
  the name descends from these words.

Articles without an explicit valid DEDR citation remain first-class unlinked lexical entries.

## Articles that the OCR ran together

The page segmentation reads page 58 across its two columns, breaks some heads over two lines and
puts some last lines of a column after a later article. 106 articles had therefore been swallowed by
the one before them. `20260818-hockings-badaga-missed-heads.csv` names their lines; for page 58 and
a few other places it also holds the text in its printed order. They have keys of their own
(`p…:c…:y…:part:N`), and the raw text of the article before them no longer contains theirs. Six of
them are remarks on a sound (`-v- in the vicinity of a front vowel …`) and not words.

## Extraction accounting

- Raw dictionary articles: 10,099 (9,993 as separated by the OCR)
- Words installed: 8,695, with 1,551 alternate forms (10,246 rows)
- Articles that repeat a word under another of its forms: 1,387
- Remarks that are no words: 6
- Corrupt/excluded lexical articles: 0
- Words with one DEDR entry as origin: 2,655; with two possible ones: 37
- Compounds and phrases derived from two or more entries: 1,202; words derived from one: 467
- Names, which are not linked: 2,325
- Visually accepted/corrected articles: 20 (16 accepted, 4 corrected)
- Remaining typed transcription-review queue: all others

Until 2026-12-31 the word list had one row for each cited DEDR number and for each article
(16,706 rows). The counts in the structural report of 2026-09-25 describe that state.

## User-directed audit waiver (2026-09-26 recording)

After the complete structural inventory, the user explicitly declined the
requested additional distributed page-image audit: “noo need to audit that”.
That audit is waived, not passed. No further original-PDF acquisition or image
review is scheduled. The existing 20-article calibration remains the only
image-backed acceptance evidence; all other articles retain their
typed transcription-review state and uncertainty tags. This direction changes
neither source transcriptions nor the recorded structural counts.

The source-wide structural report and page-indexed review queue remain as
evidence and optional future review aids. Complete pipeline, compiled graph,
identity, reference-output and browser verification are not newly claimed;
builds remain deferred under the user's explicit no-build instruction.
