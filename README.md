# moli-mandala/data

The CUJ Asur dictionary draft adds **2,106 Asuri source rows**, including native
spelling, 185 explicit variant links and one two-component compound. See the
[source package](data/other/forms/raw_data/cuj_asur_2020/README.md) for extraction,
transcription, exclusions and audit evidence. Source-local checks pass; full
compiled integration and browser QA are still pending.


![Status](https://github.com/moli-mandala/data/actions/workflows/python-app.yml/badge.svg)

This is a CLDF database for the Jambu application, containing historical linguistic data for many languages of South Asia. It also contains the underlying raw data and scripts used to produce/update the CLDF database.

Sources we want but don't have yet, including the ones that need a library scan, are listed in
[`WANTED_SOURCES.md`](WANTED_SOURCES.md).

Peterson et al. (2024), Appendix 1, adds 246 Odisha Turi forms to the source
inputs, extending a language with only 23 rows in the pre-ingest compiled data.
The [source package](data/other/forms/raw_data/peterson_turi_2024/README.md)
records the pinned publisher edition, 275-record audit, transcription decisions,
12 passing focused tests, and outstanding full-build/browser gates.

Zoller (2023), *Linguistic data I–III* (pp. 519–1035), contributes 17,754 resolved
attestations in 328 languages after separating its West Pahari varieties. The importer decodes the PDF's TeX phonetic fonts,
preserves heterogeneous source transcriptions, and audits all 4,377 source records.
See the [source package](data/other/forms/raw_data/zoller_2023/README.md) and
[validation review](source_checklists/20260913-zoller-review.md) for scope, exclusions,
language decisions and reproducible extraction.

## How it works

Nair (2013), complete Kani chapter pp. 32–33, adds 36 Kanikkaran source rows with
all 42 source units/66 printed witnesses accounted for. The source preserves
doubled-vowel and diacritic notation without inferred IPA. Independent sampling,
the corrected suffix control, guarded installation and eight focused checks pass;
full compiled integration remains pending. See the
[source package](data/other/forms/raw_data/nair_kani_2013/README.md) and
[handoff checklist](source_checklists/20260927-nair-kani-source-stage.md).

Before doing things, install the locked environment with `uv sync --dev` (Python 3.12, see `pyproject.toml`).

To recreate the CLDF database from raw data, just run `make parse` in root. To verify the output is valid CLDF, run `uv run pytest` in root folder. GitHub runs the tests of a pull request in four parts side by side; `uv run pytest --part 2/4` runs the second of them alone.

### CLDF structure

The final CLDF database is in `cldf/`. It includes the following:

- `forms.csv`: Lemmata.
- `languages.csv`: Base languages and their metadata (coordinates, Glottolog ID).
- `dialects.csv`: Dialect-tag metadata and the source lect IDs normalized to each base language.
- `tags.csv`: The other tags of the forms, with the name and group that the site shows for each.
- `parameters.csv`: Entries, including headwords and etymological notes.
- `sources.bib`: References in BibTeX format.

The structure is more formally defined in `cldf/Wordlist-metadata.json`.

Source prose may additionally be supplied in the optional `cldf/entry-texts.csv` sidecar with
columns `Form_ID, Position, Kind, Format, Content, Source`. `Position` orders blocks on an entry;
`Kind` is a semantic label such as `etymology`, `comparison`, or `usage`; `Format` is `text`,
`markdown`, or trusted `html`; and `Source` uses the same CLDF citation syntax as forms. The web
database materializes legacy `Etymology` values into this shape when no explicit blocks exist.
Raw sidecars in `data/other/entry_texts/` may additionally use `Entry_Key` with a blank
`Form_ID`. The build resolves that key against emitted forms before producing the standard
six-column sidecar; missing, ambiguous, or conflicting targets fail rather than losing prose.

Source-attributed comparisons between dictionary articles live in the optional
`cldf/comparisons.csv` sidecar. Its columns are `ID, Entry_ID, Compared_Entry_ID, Relation,
Direction, Confidence, Source, Evidence`. `Entry_ID` is the article that prints the claim;
`Direction` is therefore source-relative (`entry-from-compared`, `compared-from-entry`, or
`undetermined`). `Confidence` describes the certainty of the printed wording, not confidence in
resolving an ID. These rows are scholarly comparisons, not accepted ancestry edges.
Reproducibly extracted rows are stored in `data/cross-family-comparisons.csv`; curated editorial
comparisons live separately in `data/manual-cross-family-comparisons.csv`, and `make_cldf.py`
validates and combines both files into the compiled sidecar.

`cldf/attestations.csv` says from when a word is on record. It has a row for each word that its
dictionary cites from a text: `Form_ID, From, To, Earliest_Text_ID, Text_IDs`. `Text_IDs` lists the texts,
the earliest first and those without a known date last. `From` and `To` are years, negative before the
common era. They are the smallest `From` and the smallest `To` of the word's dated texts, so the word is on
record by `To` at the latest. Both are blank if none of its texts has a date. This is the earliest text
that a dictionary *cites*, which is not always the first one that has the word. `cldf/texts.csv` describes
the texts, with the source of each date, the tags that stand for a text, and the number of words cited from
it. `attestations.py` writes both files. The dates and the dictionaries' abbreviations are kept in
[`data/texts/`](data/texts/README.md).

### Raw data

**Raw data is organised under `data/`**. The script `make_cldf.py` builds the CLDF database in `cldf/` from the raw data. Raw data is all stored in CSV in order to be easy to edit and parse.

Run the complete data build with `make all`. It executes `make_cldf.py`, `link_refs.py`,
`unify_cldf.py`, `assign_form_ids.py`, `attestations.py`, `concepts.py`, `make_refs.py` and some smaller steps.

Two folders are not part of this build. [`sound_laws/`](sound_laws/README.md) holds ordered sound laws without
exceptions, which the site runs on every old word, with the reasons for the words that do not follow them.
[`sound_changes/`](sound_changes/README.md) is research: chains of sound changes for 151 lects, with the scripts that
score them and align words with their ancestors sound by sound.

The same build can be started on GitHub, without a checkout: *Run workflow* on the page of
[Rebuild the tables](https://github.com/moli-mandala/data/actions/workflows/rebuild-tables.yml). It offers the
rebuilt tables as a pull request that says what changed. Each rebuild makes the repository 50 to 70 MB larger for
good, so merge all sources that belong together first.

GitHub refuses files above 100 MB. So the repository has its three largest tables, `cldf/forms.csv`, `cldf/edges.csv`
and `data/form-identities.csv`, cut into pieces in folders with the same names. After a clone or a pull, `uv run python
large_tables.py unpack` joins them to the tables that everything here reads; builds and tests do it by themselves.
`make all` cuts the new tables at its end. Or do that with `uv run python large_tables.py pack`, and
`git diff cldf/forms` then shows which words have changed. Git ignores the joined tables, so after a build that has
stopped `git checkout` does not bring back those of the commit, but `uv run python large_tables.py restore` does.

GitHub also keeps every version of every file for good, and asks for less than 5 GB in a repository. Of a new version
of a text Git stores only the lines that differ, but it stores a compressed file whole. So audits that importers write
as `.gz` are gzip files without compression (`compresslevel=0`). `tests/test_github_limits.py` checks that, and the size
of every file.

Attested forms receive persistent opaque IDs in `assign_form_ids.py`. The committed
`data/form-identities.csv` registry keeps those IDs stable across input reordering, etymological
reassignment, and transcription-profile changes. `cldf/old-addresses.csv` leads from the addresses that the
site had before August 2026, and from IDs that another word has absorbed, to the words of today. Two more
tables, `cldf/form-source-keys.csv` and `cldf/form-id-aliases.csv`, lead from each row of the latest build to
its key in the source and to its ID. They are not in the repository, because the registry has the same and
GitHub refuses files above 100 MB: every build and every run of the tests writes them (`form_source_keys.py`).
A word whose source spelling is corrected keeps its ID if
`data/form-respellings.csv` lists the ID with the new spelling. If the correction also gives the word
another language or meaning, the columns `Language_ID` and `Gloss` name the new one; empty, they say that it
stays. Manual etymology links are stored next to the source they annotate,
one `data/other/forms/etymologies/<source>.csv` per lexical source (dictionary-entry children go
to `data/<dictionary>/etymologies.csv`), and applied against persistent form IDs. See
`etymology_assignments.py`.

Words that belong together and have no entry in Turner's dictionary or in the DEDR get a set of Jambu's own, such
as `j17` *dagaḍ* 'stone'. [`data/cognate-sets/`](data/cognate-sets/README.md) has the sets with their permanent
numbers, and says when words get one and how the version of Claude that worked something out is named as its source.

Corrections to single words of the lexical sources are in `data/other/form-corrections.csv`, which
`make_cldf.py` applies while it reads them (`form_corrections.py`), so the source files stay as
their importers write them. Most rows undo a link between two synonyms that a source prints side by
side, such as Kalasha *deh* 'village' beside *grom*: only *grom* comes from *grā́ma-*. The
build stops if a corrected entry has another form by now, and `make check-sources` also reports
entries that no longer exist.

`data/dedr/form-respellings.csv` is the list of respelled words for DEDR, whose words have no keys of their own. The
ID of a row that was no word of its own, such as a repeated record or a piece of a meaning, leads on to the word that
a file in `data/other/form_aliases/` names, by its source key or, in the column `Target_ID`, by its ID.
`data/other/form-respellings.csv` does the same for surveys that give one word for many villages: its columns
`Source` and `Answer` name the village and item where the corrected word stands, and its number within the cell. Equal
words of several villages that did not change are told apart by the item that they cite. When two words become one,
the links of both lead to it, and a link that both had is kept once.

Some sources print a second stem or an inflected form behind the word: DEDR's Tamil *tin (tiṉp-,
tiṉṟ-)* 'to eat'. With `forms: stems_in_notes: true` in its settings, such a bracket moves from the
word to its notes (`second_stems.py`), so that Form is one word that can be compared and aligned.
Optional sounds as in *vār(u)* stay. Eight Dravidian sources use this. `notes: munda_archive:
true` spells out the coded remarks of the Munda Lexical Archive (`munda_archive_notes.py`).

Rows of one language that are spelled alike become one word if they have the same etymon number.
Most survey lists have no numbers, and there one village can answer two questions alike because one
word has both senses (*kal* 'yesterday', 'tomorrow') or because two words sound alike (*ŋa* 'five',
'I'). `one_word.py` tells them apart by the English: the groups of meanings that one word often has
stand in `one_word_senses.txt`, one group a line, and all other answers are words of their own. A
source can settle the matter in its settings: `identity: dedupe_by_entry_key: true` keeps each of
its records, `dedupe_by_meaning: true` folds a word that it lists several times with one meaning,
and `one_word_except:` says that a glossary by English words repeats one word under each of its
senses, except the homonyms listed there. Word lists say `dedupe_by_meaning: village`: a word that
one place gives several times with one meaning, as in the stories of a grammar or in a survey that
prints it with each group of similar words, is one entry with all its references, while the cells of
a paradigm ("he went", "they went") stay apart.

A survey cell often holds two answers: two words for one thing ("sin / dɑryɑb" 'river') or the two forms of
a verb that one prompt asks for ("khɑ, khɑjo" under "eat!, he ate"). With `forms: slash_alternates: true` or
`comma_alternates: true` each answer is a word of its own, and with `gloss: parallel: true` the meanings in the
prompt go to the answers in their order (also in a list without these settings, whose cells a comma divides
by default). The first answer keeps the address of the cell, `Original` keeps the
whole cell for all of them, and a later answer with the same meaning is a variant of the first only if the two
can be spellings of one word (`alternates.py`), so that a synonym does not get the origin of its neighbour.
`slash_alternates: whole` is for the principal parts of a verb, which belong together however different they are.

Some surveys bracket the parts of a word that they left out when they compared the villages. With `forms:
bracketed_parts: affixes` a hyphen joins such an ending or prefix to its word (Kokborok "kha (mɔ)" 'to tie' is
*kʰa-mɔ*); with `words` a bracket that stands apart holds a word of its own (Koch "piʃa (tiri)" 'daughter').

The meaning column keeps what the importer wrote. While the tables are written, `gloss_policy.py`
takes joined letters apart (`ﬁre`), says a repeated sense once, drops quotation marks that enclose
the whole meaning as well as commas and semicolons that nothing follows ("before,", "; moat"), and
writes `N. of` out as "name of".

For raw data files that list lemmata, the columns are:
1. Language ID
2. Param ID (entry)
3. Lemma (normalised)
4. Gloss
5. Native script form
6. Phonemic form (in IPA)
7. Notes/comments
8. References

References use CLDF source locators when a citation points to a particular page, column, entry, or
item: `source-id[p. 42]` or `source-id[p. 42, col. 2]`. Multiple citations are separated with `;`.
Keep source location, raw OCR, parser-review flags, alternate-form labels, and other reproducible
parse metadata in the reference locator, audit output, relation columns, or tags as appropriate.
The Notes column is reserved for genuine editorial information that is not represented elsewhere.
`form_note_policy.py` enforces that boundary for legacy and batch importers whose local source
rows still retain audit prose in column 7: structured leading tokens are promoted to `Tags`, exact
page/item IDs remain in `Source`, and the residual provenance is omitted from compiled CLDF and
the browser database. The checked-in source/audit artifacts remain the reproducibility record.

For raw data files that list parameters (entries), the columns are:
1. Param ID
2. Language of the headword (e.g. "Indo-Aryan", "Proto-Dravidian")
3. Form
4. Gloss
5. References

Etymological notes for *all* params (as written up/collated by us) are stored in `data/etymologies.csv`. The columns are just the Param ID and Markdown-formatted notes.

Cross-dictionary loan relationships accepted by Jambu's editors are curated in
`data/borrowings.csv`. `Borrower_ID` is the borrowed entry and `Source_ID` is its source etymon;
`unify_cldf.py` writes these to the ancestry graph. This is deliberately stricter than printed
cross-family comparisons, which remain in `data/cross-family-comparisons.csv` even when the source
hedges or leaves direction unresolved.

Two works collect the loanwords of the Dravidian languages in numbered sets of their own: Emeneau
and Burrow's *Dravidian Borrowings from Indo-Aryan* (`dbiaN`, with `a` or `b` where an article has
two parts) and the appendix of DEDR, which supplements it (`daN`). `data/dravidian-loan-sets.csv`
holds one decision for each of these 404 sets, read from its printed article. In a `loan` set every
word is borrowed from `Donor_ID`, a CDIAL entry or, where CDIAL lacks the word, an entry in
`data/other/params/20261231-dravidian-loan-donors.csv`; `Uncertain` repeats the source's own doubt.
An `open` set, whose source leaves the donor or the direction unsettled, stays a blank
Proto-Dravidian entry with at most a comparison. `dravidian_loans.py` applies the table at the end
of `assign_form_ids.py`: it links the words to the donor as `borrowed`, redirects the set there, and
moves the article's text to the donor's page. The same step turns any other link that would make a
Dravidian word inherited from Indo-Aryan into a loan. Some articles name two related donors, such as
Sanskrit *kīrti-* 'fame' and *kīrtana-* 'telling': the set has the first, and the words that continue
the other (Tamil *kīrttaṉam*) have `borrowed` rows of their own in `data/dbia/etymologies.csv`, which
come before the set. A single loanword in an otherwise Dravidian
DEDR entry is a `borrowed` row in the etymology sidecar of its source; where CDIAL lacks the word
that DEDR names as its donor, that donor is in the same donor file. If DEDR only calls the loan
probable ("prob. < IA"), the row's `Status` is `uncertain` instead of `accepted`: the word is linked
all the same, and it gets the tag `uncertain`.

Some lists only mark a word as a loan from Indo-Aryan and do not name the source word: DravLex, Ali
and Kobayashi's Brahui vocabulary and several tables of numerals. Where Turner has the source word,
a `borrowed` row in the list's etymology sidecar links the word to it, and the note says how the
list marks the word. The other marked words keep the tag `loanword` and no link. Most of them came
through Persian, Arabic, Balochi or English, or are compounds.

The Munda lists of December 2026 have their loans in the same place. The note of each says whether the
list marks the word itself. Source words that CDIAL lacks, most of them Persian, Arabic or English, are
entries in `data/other/params/20261231-munda-loan-donors.csv`, and for the books of Bhaduri (Mundari),
Burrows (Ho), Ramamurti (Sora) and Tickell (Ho) in `20261231-bhaduri-loan-donors.csv`,
`20261231-burrows-loan-donors.csv`, `20270101-ramamurti-loan-donors.csv` and `20270101-tickell-loan-donors.csv`
beside it, unless Jambu had them already. Telugu loans in Sora lead to the Telugu word.

Most lists of Dravidian words name no origins at all: SIL's surveys, the census reports, Grierson's
survey, the dictionaries of Badaga, Toda and Kota. Their words without an etymon were compared with
Turner's own words and with the loans that DEDR, Emeneau and Burrow, and KEED already link. Where
spelling and meaning agree with one of these better than with any Dravidian entry, a `borrowed` row in
the list's etymology sidecar links the word, for example Gondi *abar* 'sky' to *abhrá* (CDIAL 549).
Its note begins with "No origin in the source", or says what the source does give: some words of the
Badaga dictionary carry the number of a DBIA article, some of the Toda dictionary a Sanskrit word.
An oblique stem that the Toda dictionary lists by itself is linked like its noun.
Each pair of spelling and meaning was read, but the link is Jambu's own judgment. It names the entry
from which the word ultimately comes, not the language that passed it on. Words of Persian, Arabic or
Portuguese origin that came through Hindi or Bengali lead to the Hindi or Bengali word, and their note
begins with "Came through": Gondi *hapta* 'week' to *haftā*. Compounds, words of English origin, and
words that may as well be Dravidian have no such row. Neither have loans whose source word is not an
entry and has no link of its own, because `assign_form_ids.py` refuses a link to such a word.

Burushaski--Indo-Aryan links are migrated under that stricter policy by
`burushaski_comparisons.py`. A Burushaski attestation whose legacy ancestry path reaches a numeric
CDIAL article is rehomed beneath a stable Proto-Burushaski grouping node, whose `Form` and `Original`
are blank. So are those of the groups of Berger's words, except where Aryaman has accepted one of
Jambu's own forms (`data/reconstructions/burushaski.csv`). `burushaski_cognates.py` puts such a form at
the head of its entry during the build, and also makes an entry for a word that Berger derives from
another one if its form was accepted. That entry is `derived` from the entry of its base. A word that
only Hunza and Nager have gets an entry of Proto-Hunza-Nager (`PHN`) in the same way.
The PBr--CDIAL link is emitted only in `cldf/comparisons.csv` as `related`
with undetermined direction. Exact Berger page locators and etymology snippets are retained;
CDIAL cross-reference chains cite both the article that prints the Burushaski item and the terminal
comparison endpoint. Backstrom contributes lexical attestations, but its legacy Jambu targets are
explicitly marked as editorial links rather than claims made by the wordlist source.
Where Turner or that survey has a word of Berger's in another spelling or under another number (Turner's *gūr*
and Berger's *gur* 'wheat'), `data/burushaski-same-words.csv` names the two, and the quoted word joins the entry of
Berger's word and brings its comparison along. Words of the survey that are plain loans from Urdu lead to the Urdu word.

The earlier compiled migration snapshot accounts for 654 direct Burushaski claim attestations in 418 PBr grouping
sets and 426 source-attributed comparisons: 431 attestations from the cleaned Berger OCR ingest, 39 from the
hand-entered Berger tranche, 162 from Backstrom, and 22 printed by CDIAL. The complete decision log
is `data/burushaski-indo-aryan-comparisons-audit.csv`; the deterministic, source-stratified checked
sample is `data/burushaski-indo-aryan-comparisons-sample.csv`.
These are historical build counts, from before the new reading of Berger's dictionary.

Berger's Burushaski--German dictionary (1998, printed pp. 9--486) was read again in December 2026.
The reading is one table, `data/other/forms/raw_data/berger_reading_2026/reading.csv`: 10,359
headwords and expressions, 2,136 second forms, 1,957 Yasin forms and 163 irregular plurals, with
English meanings, dialect labels, plurals and Berger's remarks on origin. 2,835 fixed expressions, such as
*bar ét-* 'to speak', were added in January 2027. To correct a word, change
it there and run `import_source.py --install` in the same folder. That also writes the redirects of
2,810 former entries and the 1,198 sets of `data/burushaski_cognates.csv` in which a Hunza or Nager
word stands beside its Yasin form. The rows of August and September 2026, which were made by program
and had German words, halves of divided words and machine translations among them, stay on record in
`data/other/forms/raw_data/berger_2026/`; `berger_cleanup.py` no longer installs them.

The words of the other Burushaski sources (Yoshioka, Backstrom's survey, Zoller, Liljegren's Hindu Kush
lists, the Linguistic Survey, Hayward, Biddulph, Zarubin, Lorimer, Sunny, Munshi and Bashir) lead to the word of Berger's that they
are, or are formed from, and compounds and loanwords to their parts and foreign sources. Where Berger lacks a word, they lead to another source that has it,
mostly Lorimer's Yasin vocabulary. Three reviewed tables hold this, `words.tsv`, `second-look.tsv` and `loans.tsv` in
`data/other/forms/raw_data/burushaski_links_2026/`; its README says how they were made, and `build_links.py --install` there
writes the links.

Nuristani is a branch beside Indo-Aryan and Iranian. A Nuristani word is therefore either inherited, and
then stands under a Proto-Indo-Iranian form, or a loan, and then has a `borrowed` link to the word it was
borrowed from, mostly an Indo-Aryan entry; it is never a `reflex` of an Indo-Aryan one (Aryaman's decision,
2027-01-01). Turner lists words of both kinds under his headwords, and the sources on Nuristani are matched
with his numbers. `data/nuristani_origins.csv` says for each of those entries which of its Nuristani words
are which, with the source of that reading, and `nuristani_origins.py` applies it at the end of
`assign_form_ids.py`, after durable IDs and curated assignments.

| Column | Content |
|---|---|
| `Entry_ID` | The Indo-Aryan entry. A row without one names loans that no entry covers. |
| `Origin` | `inherited`; `borrowed` from the entry, or from the word in `Etymon_ID`; `loanword`, when Jambu lacks the word it comes from; `unknown`. |
| `Status` | `uncertain` marks the likelier of two readings: the words get the tag `uncertain` and keep the other reading as a second proposal. |
| `Etymon_ID` | The Proto-Indo-Iranian form, or the two parts of a compound with `;` between them. |
| `Words` | The words that the row is about: IDs of single words, languages (`Kt`), or `others` for all that no other row of the entry names. |
| `Source` | Who says so. A reading that Claude worked out has the version of Claude after the work it rests on. |

To change the origin of a word, change its row, or add one with its ID in `Words`. `Headword`, `Meaning`
and `Etymon_Form` only help the reader. A new word under an entry that has a row follows `others`, and so do
the parts of a compound (`component`) and the base of a derived word (`derived`). A link that is `borrowed`
in the source's own files stays as it is. A word under an entry without a row stays there as a `reflex` with
the tag `etymology-group`, which the site shows as “Grouped with”, and `uv run python nuristani_origins.py`
lists such entries in the built tables.

Where a source gives a Proto-Nuristani form of the same origin, the inherited word stands under that form
and the form under the Proto-Indo-Iranian one. An inherited word that Turner lists keeps his number in its
citation (Waigali *niź* ‘to wash’ has `CDIAL[7185]`), and where his headword does not go back to the same old
form itself, `cldf/comparisons.csv` leads from his entry to it. The
correspondences of Strand's and NurED's old forms with Turner's entries stay in
`data/nuristani_cognates.csv`, `data/nuristani_borrowings.csv` and `data/nuristani_cdial_groups.csv`, whose
names say nothing on the origin. `data/strand_piir.csv` rewrites the Proto-Indo-Iranian forms of Strand's
lexicon in Jambu's notation. The forms that Jambu lacked, and how the words were sorted, are described in
[`data/other/params/raw_data/nuristani_piir_2027/`](data/other/params/raw_data/nuristani_piir_2027/README.md).

Finally, some sources have unusual orthographies that we need to convert to the Sāmapriya-n system. The profiles used by the `segments` library to do so are stored as `conversions/*.txt`; these give substitution rules for orthographic normalisation.

**House transcription policy (2026-09-19).** Every profile writes the house transcription
that `conversion/cdial.txt` produces for Turner, and `profile_policy.py` enforces it
(`uv run python profile_policy.py check`, also run by `tests/test_sound_profiles.py`;
`fix` rewrites the profiles and adds a `Vː`/`Cː` rule for every length bigram that occurs in the
sources routed through a profile). Vowels follow Turner's phonemic system: the house pairs are
a/ā, i/ī, u/ū, so a source's IPA `ʌ` (and, in Indo-Aryan and Dravidian survey IPA, `ə`) is `a`,
`ɪ` is `i`, `ʊ` is `u`, and the vowel the source writes as long — plain `a`/`i`/`u` in the
SIL-style transcriptions that reserve `ʌ`/`ɪ`/`ʊ` for the short series, `aː`/`ɑ` elsewhere — is
`ā`/`ī`/`ū`. Which convention each source follows is a per-profile decision recorded in
`profile_policy.py` (`LONG_A`, `LONG_I`, `LONG_U`, `SCHWA`), derived from every source's
vowel inventory and reviewed by hand; `ə` stays `ə` where Turner writes it (Dardic, Nuristani,
Kashmiri, Burushaski, Romani) and where it is a phoneme (Tibeto-Burman, Munda, Kusunda, Nihali,
scholarly Dravidian). `e ɛ o ɔ æ ɨ` keep their quality (no more `ɛ`→`e`, `ɔ`→`o`); a long
consonant is doubled. Consonants use the Indological letters (`tʃ dʒ ʃ ʒ ʂ ʈ ɖ ɳ ɽ ɭ ɲ ŋ` →
`c j ś ź ṣ ṭ ḍ ṇ ṛ ḷ ñ ŋ`, `ʱ`/`Ch` → `Cʰ`, IPA `j` → `y` where the source writes the affricate
as `dʒ`, `w`/`ʋ` → `v`, `ṃ` → `ṁ`, `ṅ` → `ŋ`); the Marathi sources that contrast dental c/j with
palatal č/ǰ (SDML, Ghatage) write the dental pair as the house `ʦ`/`ʣ`. `t d n` are the dental
letters, so the dental sign of `t̪ d̪ n̪` is not written; where a source contrasts these with alveolar
or retroflex consonants that it writes `t d n`, the profile gives those as `ṯ ḏ ṉ` or `ṭ ḍ ṇ`.
Symbols with no house counterpart (`ɐ ɑ ɤ ɯ ø ʔ ʕ`, breathy `̤`, half-length `ˑ`, tone and stress marks) stay as the
profile author chose; DEDR's `è`, Emeneau's Toda `ü` and the Chhattisgarhi/Magahi `ɔ`/`æ`
(= Hindi au/ai) are explicit exemptions. `Original`/`Phonemic` always keep the source's own
spelling, and form IDs are fingerprinted on `Original`, so a profile change never re-mints an ID.

#### One spelling for the reconstructions of each family

The books write the same reconstructed sound in different letters. `reconstruction_spelling.py` rewrites `Form` of
the reconstructions in one standard for each family, after `assign_form_ids.py`; `Original` has the spelling of the
book. Aryaman Arora accepted these standards on 31 December 2026. A rule joins signs that stand for one sound; two
books that reconstruct different sounds keep different forms.

- **Proto-Dravidian** as in Krishnamurti 2003: single and double voiceless stops (`k : kk`), one `c`, `ṯ`, `ẓ`, `y`, `ñ`,
  a nasal as it sounds before a stop (`ŋk ñc ṇṭ`), no accents. Starostin, whose forms are here through Merriam and
  Fuls's database, has weak and strong stops (`g : k`), more sibilants (`s ś z ź ć`), `k̂`, `ɣ`, two alveolar stops and
  accents; his Proto-Dravidian forms are rewritten in this system. Where an entry has a form of both, 267 of
  406 then agree (`*agál-` is `*akal-`). Letters that he uses for a class of sounds (`K T P C S U I L R N`) stay. In
  the forms of the branches (Proto-South-Dravidian and so on), which are his alone, only the letters change:
  `ǯ j ń r_ d_ t_` are `j y ñ ṟ ḏ ṯ`.
- **Proto-Indo-Iranian** as in Lubotsky and Wiktionary, with `r̩` for the syllabic *r*.
- **Old Indo-Aryan** roots like all other Old Indo-Aryan words: `r̩`, `ŋ`, aspirates with `ʰ`.
- **Proto-Iranian** as in Novák's ESIJa, with `w y` as in Proto-Indo-Iranian. Cheung's `s z` are `ś ź` where they continue
  the old palatals, which Old Persian and ESIJa keep apart from `s z`; his roots end in a hyphen.
- **Proto-Nuristani** as in Strand, in the letters of all other words (`ʦ ʣ ṇṭ nt ŋk`).
- **Proto-Kherwarian** in the letters of all other words (`ṭ ḍ ṛ ṇ ñ j g v`).

`uv run python reconstruction_spelling.py --list` prints every form that a rule changes, on tables that are not
respelled yet.

#### DEDR

The DEDR and related parsing scripts are all in `data/dedr/`. Originally, Suresh supplied a SQL database scraped from the online version (`data/dedr/dedr_new_entry_oct2013_edited.sql`) which was converted into a CSV at (`data/dedr/dedr.csv`). **These are now deprecated**.

The current CSV format of the DEDR is generated using `data/dedr/parse.py`, which scrapes the website and caches it in `data/dedr/dedr.pickle`, and then divides the entry into language spans (e.g. *Tam. word 'meaning', word2 'meaning2'...* is one span) and parses each span into forms and associated references and glosses using complicated regexes. The output is at `data/dedr/dedr_new.csv`.

The website's mark-up is irregular, so `parser_utils.py` first repairs bold and italic runs,
brackets, line-end hyphens, length marks and glottal stops. `remarks.py` then sorts what the book
prints around a word: references, informants, usage and grammar go to Notes (entry numbers as
links), an origin such as "(< Te.)" to Etymology, and a question mark before a word or a remark
"or with 277" becomes the tag `uncertain`. The label of a bracketed plural or case belongs to that
form and is no tag of the word, and an informant whose dialect is known gives the word to that
dialect. A word without a printed meaning shares that of the word after it, as the book means it,
but a derived form (feminine, causative, plural action, adjective) takes the meaning of its base
and says so in its notes; "X = Y" takes the meaning of Y. An origin between the last word of a list
and the meaning ("püs̱y, üly (< Badaga huli) id.") is that of the last word only. A slash inside a
phrase stands for one of its words: "bala key/gey" is *bala key* and *bala gey*.

Slips in single articles are corrected in `data/dedr/markup-repairs.csv` (`Entry`, `Old`, `New`,
`Reason`; the length mark is written `·`). The import stops if a row does not match its article. The
table also restores the lines that the website lacks: the second printed line of about 60 short
articles, and the entries 1119, 3993, 4055 and 4453. They come from the SQL copy of 2013 named
above, which has no appendix, no entry 372 and no italics, and from the printed book
(<https://archive.org/details/bmshri.dravidianetymolo0000tbur_x1f5>; page *p* is image *p* + 45).
Its word index lists every word by language and entry, which checks the language labels: the text
of the book itself prints "Ta." over Telugu *vrālu* (5495). The website sets some letters in a font
of its own, so `restore_letters` in `abbrevs.py` writes θ for its `Q`, ɛ for `E`, δ for `D`, γ for
`G` and z̡ for `ζ`. `python data/dedr/audit.py --seed N --count 20` prints random articles beside
the rows that they gave. After a change of the page text run `data/cross_family.py --install` and
then `data.dedr.entry_texts --install`.

DEDR article prose is preserved separately from that reflex inventory. Run
`python -m data.dedr.entry_texts` for a dry run or add `--install` to regenerate
`data/other/entry_texts/20260819-dedr.csv`, `data/dedr/entry-references.csv`, and the
per-article audit/sample/manifest beside the importer. The extractor retains same-family and
otherwise unresolved comparisons plus editorial/source notes, but excludes ordinary reflex runs
and claims already represented in the structured cross-family table. Printed `DED`, `DED(S)`,
`DED(N)`, `DED(S, N)`, `DEDS`, and `DEN` numbers become locators on the entry's `dedr` citation.
Four repeated website article numbers are retained in the audit as excluded duplicate source
records rather than attaching the wrong second article to the canonical entry.

DEDR's Sanskrit/Indo-Aryan comparison lemmata are not reflexes and are excluded from that output.
`data/cross_family.py` instead parses their article-level CDIAL links, source wording, direction,
and confidence into `data/cross-family-comparisons.csv`; run it without `--install` for an offline
dry run under `tmp/cross-family-comparisons/`. The full installed/unresolved/excluded decision log
and fixed reviewed sample are checked in alongside the table.

The helper file `data/dedr/abbrevs.py` includes information about what each language tag and reference abbreviation corresponds to in the CLDF (e.g. Mal. = Malayalam).

Headwords for entries are stored in `data/dedr/params.csv`. The legacy curated Proto-Dravidian
reconstructions are housed in `data/dedr/pdr.csv`. Merriam and Fuls's CC-BY-4.0 *Dravidian
Database* v1.0 reconstruction table is installed separately at
`data/other/forms/20260718-merriam-dravidian-db.csv`, with its seven asserted reconstruction
levels represented as distinct proto-language IDs. Its reproducible importer, complete record
audit, manifest, and seeded sample are under `data/other/forms/raw_data/`. Integer records that
collapse a DEDR `N`/`NA` pair and records pointing to absent DEDR slots remain audited but
unlinked rather than being assigned heuristically. The records from Krishnamurti 2003 keep his notation in
the audit (`n. ‘fear’ SD I, Te.`); the importer installs the meaning and the word class, and notes the
branch where he reconstructs the form for one branch only (128 of the forms that the table calls
Proto-Dravidian). `--from-audit` installs again without the download.

The compiled DEDR entry header follows a fixed evidence hierarchy in `unify_cldf.py`: take the form
that Aryaman accepted for this entry in `data/reconstructions/dravidian.csv`, either one of Jambu's own
or one of the published ones; otherwise retain the
curated Krishnamurti/Pfeiffer head when present; otherwise use the first source-ordered Merriam
row explicitly classified as Proto-Dravidian; otherwise use the first surviving DEDR reflex as a
display-only head tagged `not-reconstructed`. The last form is deliberately left unstarred and is
not asserted as Proto-Dravidian. `cldf/pdr-headword-audit.csv` records the selected tier, source
form, and citation, also for the one number that has neither a Proto-Dravidian form nor a word (92).

Most entries of that last tier have a reconstruction for one branch of the family. Once all links are made,
`branch_headwords.py` puts it at the head in place of the cited word, with the branch (Proto-South Dravidian I and so
on) as the language of the entry; the word stays in the list below it. A form can only head words of its own branch, so
the cited word stays where the entry also has an inherited word from elsewhere, and the audit names the languages that
the form leaves out. `uv run python branch_headwords.py --list` prints each decision. Where Aryaman accepted a form of
Jambu's own for a branch, no published one is considered. Aryaman Arora accepted these headwords on 31 December 2026.

#### CDIAL

The CDIAL directory is `data/cdial/` and is basically identically structured to the DEDR directory. Cache at `data/cdial/cdial.pickle`, parse script is `data/cdial/parse.py`, helper info in `data/cdial/abbrevs.py`, and params are at `data/cdial/params.csv`.
The digitised text writes `˅` for the upper of two marks on one letter: over ā and ī it is Turner's breve (long or short, stored as two forms), over õ his circumflex. `restore_stacked_marks` in `parse.py` restores them.
It also types his ʊ as `v` (Ḍ. *svt* 'seven' is *sʊt* in the book) and has "n/a" for ε with a macron and an accent;
`parse.py` restores both. Two entries have the number of another one there: *\*ḍēhmu* 'hornet' is 5565 in the book, and
*śṓṣa* 'drying up' 12643. `MISNUMBERED` gives them their numbers back. Those that Jambu had made up for them, 5065-2 and
12642-2, lead there through `data/editorial-changes.csv`, and source files may go on naming them.

Turner prints a meaning once for a run of words, and he names many words only to explain others. `parse.py` has
four helpers for this:

- `mentions.py` finds the words that are only named ("with *ṭ* after *kuṭṭáti*", "cf. Pers. *angišt*"). They stay
  in the note of the word they explain and get no row.
- `meanings.py` decides which words a printed meaning covers. Where only reading tells, `meaning-scopes.csv` lists
  the meaning and its words: at 4516 'foal' belongs to WPah. *ghoṛu* alone and not to the words for 'horse' around it.
  `*` stands for all words of that language, and `Passed_On` says whether the languages after it take the meaning too.
- `shortened.py` writes out the forms that Turner shortens with `°`.
- `corrections.py` reads `text-corrections.csv`, the places that no rule reads rightly, each with its reason: slips of
  the digital text, such as a lost quotation mark, and what Turner corrects in his Addenda. A printed text that does
  not occur exactly once in its entry stops the parse.

Many entries have several numbered headwords, and the paragraphs of their words begin with the same numbers. A group
behind a dash in such a paragraph hangs on the numbered headword too, unless its own heading names another stem.

Turner marks a loan with an arrow ("Md. *īṭ* 'tile' ← Ind."). The parser keeps the arrow in the word's note
but links the word as inherited, because the arrow often belongs to another word in the same bracket. The
words that it does apply to were read one by one and are `borrowed` rows in `data/cdial/etymologies.csv`,
quoting Turner; `Status=uncertain` marks those that he questions ("← H.?", "prob. ← Sk.").

An arrow that points the other way lists the loans that other languages took from a word ("H. *makkhan* m.
(→ N. *makkhan*)"). `data/cdial/loan_lists.py` takes these lists out of the text, and `parse.py` stores each
word in them once, with the lending language in its section label (`2:H →`, or `2:H →?` where Turner doubts the
loan). `unify_cldf.py` hangs it on the word whose note prints the list, or on the headword.
`data/cdial/loan-lists.csv` says how to read the lists that no rule can read, for example where a bracket or a
full stop is missing, or where the lending word is Persian and the arrow no concern of the entry (`↛`).

Survey word lists (SIL's and similar ones) give no origins, so their words were linked to CDIAL by meaning and
shape, and learned loans such as Hindi *nadī* 'river' were filed as inherited. A survey word is `borrowed` from
its CDIAL entry when it keeps a sound that the inherited words of that entry have lost or changed: a single stop
between vowels (*nadī* beside Pk. *ṇaī*, H. *naī*), an unassimilated cluster (*sarp* beside *sāp*), or *kh* for
*ṣ* (*barkhā*). The note of each row in the source's sidecar names that sound. The sound laws settle some
words that this leaves open: *āgin* 'fire' is regular from Pali *aggini* and stays `reflex`, and Bengali *mukh*
is a loan beside the inherited *mu*. They do not decide 51 words, such as Hajong *muk* 'mouth' (CDIAL 10158,
10174). These are `borrowed` for now, with `Status=uncertain`, which gives the word the tag `uncertain`;
their notes begin "Marked as a loan from Sanskrit for now, not settled" and say what is open.

Likewise, cited Dravidian comparison forms are excluded from `cdial.csv` and parsed into the same
article-comparison table. Old DED/DEDS numbers are resolved through current DEDR footers; ambiguous
legacy numbers require an explicit reviewed row in `data/cross-family-comparison-overrides.csv`.

#### Where Jambu differs from Turner and the DEDR

Nearly all sets of the two dictionaries stand here as they are printed. In January 2027 Claude read 272 entries with all
their words, 150 of them picked at random, and proposed 59 changes. Aryaman Arora accepted 58 of them on 1 January 2027,
and with them these rules:

- One word in several stems is one entry, and the stems are its numbered parts: *gava*, the stem of *gṓ* 'cow' in
  compounds (4093), is a part of 4255 now. The old number stays.
- A word that a dictionary lists under two entries has one home, chosen by its sounds, then by its meaning, then by the
  preference of the dictionary. The other entry is its second possibility. Where all three are silent, a noun goes to
  the noun and a verb to the verb, then a word to the entry that does not point to the other one, then to an attested
  form before a reconstructed one, and last to the entry with more words.
- Words formed from one root stay together. Only a part whose sounds or meaning point to another origin gets a set of
  Jambu's own, such as j477 for 'dwarf, short' with *a*, which stood under *\*kʰuṭṭa* 'defective'.
- Where the DEDR divides one form by its meanings, its sets stay: Tamil *katir* is 'ray' in 1193, 'ear of grain' in 1194
  and 'spindle' in 1195, although two dictionaries have it as one word.

The changes are in five places, each with its reason and the version of Claude that proposed it:

- `data/editorial-changes.csv` joins what stands twice: two entries that are one set, and the two rows of a word that is
  printed under two entries. Each row leads one address to another one. `editorial_changes.py` moves what hangs on it
  when everything else is linked. The address that goes stays in `cldf/forms.csv` with a `Redirect`. A row without `Into`
  gives an entry another meaning. In the same month Claude read all 2,782 pairs of words that are spelled alike under two
  entries of Turner: 1,857 more words have one home since then, 14 doubtful ones still stand twice, and the other pairs are
  two words or a compound. `Reason` says why the other entry of a word comes second, and the site shows it there.
- `data/cognate-sets/moved-words.csv` has the words that move to another entry. It counts before the links that their
  sources give, whose files stay as they are. An origin of the source that stays possible has a second row there.
- `data/cognate-sets/20270102-trial.csv` has the new sets, and `20270102-trial-words.csv` their words.
- `data/cdial/etymologies.csv` makes a stem a part of an entry, and also the new set j479 a part of 8785.
- The heads of DEDR entries are in `data/reconstructions/dravidian.csv`.

#### Dictionary of Gāndhārī

`data/other/forms/raw_data/gandhari_org.py` snapshots the Sanskrit-bearing articles exposed by
the public Gandhari.org dictionary API. The pinned 2026-08-05 snapshot contains 5,807 articles:
1,512 unique, accent-normalized Sanskrit → CDIAL head matches are installed in
`data/other/forms/20260805-gandhari-org.csv`; 371 ambiguous matches, 3,923 unmatched articles, and
one article without a parsed Sanskrit etymon remain in the checked-in
`data/other/forms/raw_data/20260805-gandhari-org-audit.csv`. Article JSON is cached under
`tmp/gandhari-org-cache/`, so refreshes and interrupted downloads are resumable and the pinned
snapshot can be rebuilt offline.

Installed rows represent dictionary lemmata, not full paradigms. The importer maps the article's
part of speech, gender, and pronominal subtype to canonical tags and cites the stable article ID,
homograph number when present, and lemma. Gandhari.org supplies no printed page/column metadata
for these records. Declined/conjugated forms and corpus attestations are retained in the audit but
intentionally excluded from Jambu's Notes/reference display. Reuse terms were not stated on the
source site when the snapshot was taken.

The importer compares spellings only, so it leaves out homonyms, every word with Sanskrit *e* or *o*
(Turner writes ē and ō), and words that he has under another form, such as *gauḥ* under *gṓ*.
`data/other/forms/raw_data/gandhari_by_meaning.py` adds 1,057 of them from the same snapshot in
`data/other/forms/20270101-gandhari-by-meaning.csv`. The table
`data/other/forms/raw_data/20270101-gandhari-by-meaning-choices.csv` names the CDIAL entry of each,
chosen by meaning, and the Pali or Gandhari word that Turner cites there himself (665 words);
153 more articles stay out, each with the reason. Participles, gerundives, passives and causatives
stand under their verb, as in Turner.

#### Kullui dictionary

`data/other/forms/raw_data/kullui_org.py` snapshots the public JSON API used by
`kullui.org`. The live database (version 3.1.0 when ingested) is newer and richer than the July
2023 PDF export, so it is the canonical input. Every article is retained, including
unetymologised entries; explicitly identified Old Indo-Aryan and Sanskrit protoforms are linked
only when they have one exact, accent-normalized CDIAL head match. Article JSON is cached under
`tmp/kullui-org-cache/`, and all match outcomes are written to `tmp/kullui-org-audit.csv`.

#### Nuristani Etymological Dictionary (NurED)

`data/other/forms/raw_data/nured_org.py` snapshots the live CC-BY-SA-4.0 NurED MediaWiki by stable
page ID and exact revision ID. The 2026-08-18 snapshot inventories all 875 namespace-0 pages,
excludes 770 hard redirects, and audits all 105 nonredirect pages. Its target scope is the 22
Proto-Nuristani and 25 Middle Indo-Aryan loanword articles; the remaining 58 pages are site or
reference material. The importer parses the Nuristani section's 255 explicit `Form` templates into
263 source-keyed reflex rows in `data/other/forms/20260818-nured-org.csv`. These rows attach to a
corresponding Proto-Nuristani entry rather than directly to CDIAL. A Middle Indo-Aryan article uses
an existing compatible PNur borrowing sibling when one is available; otherwise it creates a stable
`nured-<page ID>` PNur reconstruction and records that reconstruction's borrowing from CDIAL.
Eighteen PNur entries are generated in this snapshot, sixteen of them as CDIAL borrowing siblings.
The two PNur articles that previously had no target now receive stable generated PNur entries.

Only each article's Commentary section and its referenced footnotes are installed in
`data/other/entry_texts/20260818-nured-org.csv`, always on the PNur target; the lexical and source
sections are not dumped into entry text. Raw wikitext, sanitized rendered HTML, checksums,
categories, revision dates, target routing, template counts, and every exclusion remain in
`data/other/forms/raw_data/20260818-nured-org-audit.csv`. Reviewed exceptional dictionary targets
live in the small `20260818-nured-org-targets.csv` overlay. Source spellings pass through the
lossless `conversion/nured.txt` profile, and source dialect labels are registered in
`cldf/dialects.csv`. A weekly GitHub Actions refresh opens a review PR when revisions change;
`--offline --install` reproduces forms, PNur parameters, borrowings, commentary, and audit outputs
from the checked-in snapshot without network access.

#### Mayrhofer's KEWA

`data/other/forms/raw_data/kewa.py` snapshots the 2021 version-1.0 web image edition of Manfred
Mayrhofer's *Kurzgefasstes etymologisches Wörterbuch des Altindischen*. The index supplies 9,587
stable article IDs, exact volume/page locators, reviewed Sanskrit headwords, and one tightly
cropped image per article; the article bodies themselves are image-only. The importer pins the
index checksum, caches and verifies every image under ignored `tmp/kewa-cache/`, and runs
Tesseract 5 with the `script/Latin` model, page-segmentation mode 6, and a fixed 300-dpi hint.

Every article, image checksum, raw OCR result, head match, and exclusion is retained in
`data/other/forms/raw_data/20260818-kewa-audit.csv`. KEWA contributes no invented attestation,
language, transcription, sound-profile mapping, or graph edge: conservatively matched Sanskrit
articles become source-attributed blocks in `data/other/entry_texts/20260818-kewa.csv`. Each block
contains the exact cropped source scan and links to its stable article anchor. OCR is audit-only:
no OCR text enters the database, affects a match, or appears to readers. Accent-sensitive exact
matches take precedence; accent-neutral matches must be unique; where main-dictionary senses
collide, only a sole accented index match can win and all other cases remain unresolved. Matching
a KEWA article never marks the independently transcribed CDIAL headword as OCR-derived. The site
states that scanning was done with the author's permission but gives no explicit reuse licence.

#### Linguistic Survey of India comparative vocabulary

`data/other/forms/raw_data/grierson_lsi.py` imports the CC-BY-4.0 Lexibank v1.0
retrostandardization of Grierson's 1928 *Linguistic Survey of India: Comparative Vocabulary*
into `data/other/forms/20260813-grierson-lsi.csv`. Historical source varieties are retained as
`LSI-` aliases in `cldf/dialects.csv`, normalized onto existing Jambu parent languages during the
build, and tagged with their exact LSI lect label. The current mapping admits 28,553 forms from
154 varieties; unmatched comparative controls and distinct languages with no existing parent are
documented in `data/other/forms/raw_data/20260813-grierson-lsi-audit.csv` rather than forced into
an inappropriate language. The Survey's "Gadabā" is not the Dravidian Gadaba: the volume runs a
Gutob list from Bastar and a Gorum list from Vizagapatam together, and the importer separates them
as volume iv prints them. Forms are unetymologised, carry immutable upstream keys, and cite the
printed page range plus upstream form and concept IDs. Upstream Glottolog-derived coordinates are
retained as dialect metadata with an explicit warning that they are not historical survey sites.
The build converts the upstream CLTS segmentation to Jambu house transcription for the displayed
form, preserves that segmentation as `Phonemic`, and retains Grierson's normalized spelling as
`Original`.

#### Toda dictionary

`data/other/forms/raw_data/bhaskararao_toda.py` reads the 7,560 articles of Bhaskararao and
Kobayashi's 2025 *Toda Dictionary* into `data/other/forms/20260813-bhaskararao-toda.csv` (8,181
rows). The repository PDF appears image-only to ordinary PDF libraries, but contains a Unicode text
layer outside its visible crop box. The importer uses Ghostscript's `txtwrite` XML output and page
coordinates to recover that layer without OCR, retain Toda's underlines, ogoneks, retroflex dots,
and vowel length, and discard the duplicated adjacent page outside the crop box. The audit,
`raw_data/20260813-bhaskararao-toda-audit.csv`, keeps the text of every article, so
`bhaskararao_toda.py --from-audit` makes the word list again without the PDF. Two heads of corrupt
replacement glyphs remain audit-only.

The text layer puts many marks on a later letter (`kiɫy-̣` for *kiɫ̣y-*), runs whole lines together,
and has lost the bar of *s̱* in some heads. Rules repair most of it; what had to be read by hand is
in `raw_data/20260813-bhaskararao-toda-readings.csv`, which changes marks and spaces but no letter.

- 735 articles only name a form that another article prints ("S of keːɫ̣-": the second stem). They
  have no row of their own; `data/other/form_aliases/20261231-bhaskararao-toda.csv` leads their old
  addresses to the row of that form. An article that names a form printed nowhere else ("obl. of
  mirxm", "see kwïḷ-") is a variant of its word and takes the word's meaning.
- A compound prints only the last part of its second stem (`tok oːx- (oːy-)`), so the importer
  restores the rest (*tok oːy-*).
- Example sentences and remarks ("cf.", "obl.", another work's spelling) are notes; origins and
  comparisons ("< Badaga irupu", "Skt. dharma-") are the entry etymology. "<" with the name of a
  language, or words that say the same, give the tag `loanword`, with `uncertain` where the
  dictionary doubts it.
- An article with one DEDR number descends from that entry. What several numbers stand for is in
  `raw_data/20260813-bhaskararao-toda-origins.csv`: the parts of a compound (*nalpoθ* 'forty':
  'four' and 'ten'), two possible origins, two older words that the dictionary joins in one article,
  or a number of another word, such as that of 'milk' for *poːs̱* 'come!'.

#### Marati of Kasargod survey vocabulary

`data/other/forms/raw_data/ghatage_survey.py` extracts the vocabulary on printed pages 136--168
of Ghatage's 1970 *Marati of Kasargod* into
`data/other/forms/20260817-ghatage-marati-kasargod.csv`. The importer uses the rendered scan and
the Tesseract Latin-script model because the public mirror's text layer loses both column structure
and phonetic characters. It audits all 1,244 detected or manually recovered lexical records and
emits 1,271 installed rows after splitting printed variants. Every installed row has an exact
printed-page/entry locator, a stable source key, and an `ocr-review` tag; no OCR head is silently
represented as human-verified.

The 129 source-image-verified corrections and recoveries are stored in
`data/other/forms/raw_data/20260817-ghatage-marati-kasargod-corrections.csv`; the remaining 1,115
records are structurally accepted but retain explicit transcription uncertainty in
`data/other/forms/raw_data/20260817-ghatage-marati-kasargod-audit.csv`. One corrupt alternate form
is audit-only while its readable main form remains installed. A deterministic 20-record seed-1970
sample is recorded in `data/other/forms/raw_data/20260817-ghatage-marati-kasargod-sample.csv`; all
20 final readings pass source-image review after 14 original OCR readings required material
correction. The dedicated `conversion/ghatage.txt` profile preserves the source's central and open
vowels, vowel length, retroflexes, palatals, and nasals rather than routing it through the generic
Marathi profile. Scan provenance, page alignment, and the reconstructed-PDF digest are documented
in `data/other/forms/raw_data/ghatage_survey_sources.md`.

#### Southworth's Dravidian element in Marathi

`data/other/forms/raw_data/southworth_marathi.py` ingests printed/PDF pp. 9--10 of Franklin
Southworth's 2005 paper: Table 1's 25 Marathi words of proposed Dravidian origin and Table 2's 23
comparative distribution records. The installed form file contains 25 Marathi rows plus five
separately printed Old Marathi forms. Every form is linked as a borrowing to the source's explicit
DEDR ID; `phaḷ` remains tagged uncertain because Southworth marks its origin controversial.

The PDF's legacy-font text layer corrupts the linguistic symbols, so the pages were rendered at
400 dpi, OCRed with Tesseract 5 (`eng`, PSM 6), and fully checked against the source images. Raw
OCR, exact distribution marks, source-image corrections, stable page/table keys, and the two
citation anomalies are retained in
`data/other/forms/raw_data/20260818-southworth2005m-audit.csv`. Printed Table 2 item 20 cites
Turner 5634 for `taḍāga` 'pool'; because that entry is actually `*taḍapphaḍ` 'agitate', the unique
headword-and-gloss match is installed on 5635 with a typed correction note. Item 17's printed
3276--3278 range is attached only to matching 3277--3278; conflicting 3276 remains audit-visible.
forms for the column languages. Seven Table 2A items also print both a Table 1 DEDR source and a
Turner/CDIAL target; `data/cross_family.py` exposes exactly those checked pairs as
Southworth-attributed cross-family comparisons. Six are explicit high-confidence loan claims;
`phaḷ`/CDIAL 9051 remains low-confidence because the paper marks its Dravidian origin
controversial. Rows lacking either printed endpoint remain prose/audit evidence rather than
inferred links. Southworth's `@` variable adjective ending is preserved, while the dedicated
sound profile applies only the paper's explicit vowel-length rules. The final counts, exclusions,
transcription decisions, validation, and representative browser entries are recorded in
`data/other/forms/raw_data/20260818-southworth2005m-ingestion.md`.

#### Emeneau's new Brahui etymologies

`data/other/forms/raw_data/emeneau_brahui_1997.py` is the first page-agent pilot for an
unstructured comparative article. Emeneau's eight printed pages (440--447) were rendered and
assigned one at a time to `gpt-5.6-luna` under the checked extraction contract in
`data/other/forms/raw_data/emeneau_brahui_1997_prompt.md`. The checked-in page JSON contains 76
raw claim records: pages 440 and 447 correctly contribute zero, while lexical attestations,
DEDR/CDIAL assignments, rejections, reassignments, sound changes, and unresolved comparisons are
typed separately on pages 441--446.

Agent output is evidence, not installation authority. The importer applies an image-checked
reconciliation layer that records 18 corrections, including `bāšt`, `taṛifing`, and `cīkap-`,
canonicalizes target IDs, and deduplicates cross-page discussion. It emits 19 rich form rows and
35 source-attributed entry-text blocks. Accepted claims receive rank-1 edges; tentative analyses
for `pužža`, `kūžing`, `pisfing`, `šupping`, and `dūī` remain unlinked forms with rank-2/rank-3
hypotheses. The overlay also reassigns Brahui `(h)ullī` from DEDR 500 to 701, links `dū` as a
probable northwestern Indo-Aryan borrowing from CDIAL 6586, and models Gadaba `cīkap-` as a loan
from the existing Telugu `cīk-` reflex. The homonymous `taṛifing` 'turn sour (milk)' remains
unetymologized.

Emeneau's underlined `gh` is preserved in `Original` and converted to display `ɣ` by
`conversion/emeneau-brahui.txt`. The publisher PDF is not redistributed; its SHA-256, rights note,
page counts, per-page record counts, audit, deterministic 20-record sample, and all reconciliation
decisions are recorded in the source manifest and audit beside the importer.

#### Burrow and Emeneau's Dravidian Etymological Notes, part I

`data/other/forms/raw_data/burrow_emeneau_1972_den1.py` extends the page-agent experiment to a
substantially denser unstructured source: all 22 printed pages (397--418) of Burrow and Emeneau's
1972 *Dravidian Etymological Notes*, part I. Each rendered page was assigned in isolation to
`gpt-5.6-luna` under `burrow_emeneau_1972_den1_prompt.md`. Pages 397--398 correctly yield no
lexical records; page 399 preserves the bibliography/lexicon boundary and begins with 20 numbered
segments in its lower-right column. The complete raw layer contains 1,154 numbered page segments
and 1,324 nested form candidates across the DED and DEDS sections.

This larger trial draws a sharper boundary between structural extraction and diplomatic
transcription. Luna reliably recovers entry boundaries, operations, link targets, form grouping,
and uncertainty, but often drops length, retroflexion, or other dense Dravidianist diacritics.
The importer therefore publishes only 709 active/corrected forms whose language, old-entry
resolution, and transcription are independently corroborated by the later DEDR. It maps 467 old
entry groups to current DEDR targets and records every later split rather than choosing a branch
by number alone. Of those forms, 286 carry unambiguous registered dialect IDs (including Thiyya,
Gondi locality codes, and Onti/Mudu/Tappu Koraga); bibliographic sigla and mixed-dialect labels
remain at the base-language level. Representative reconciliations include old 435 `iḷusan` to
d512, old 694 `talay-ēru` to d811, old 2127 `jicoṇa` to d800, and old 3722 `boḷi` to d4556.

The 2,478-row audit accounts for every numbered segment and every nested form. It keeps 304
uncorroborated transcriptions, 153 comparison-only forms, 88 queried forms, 43 deletions, ten
loans, six unresolved split targets, and one combined variant field audit-only; two exact source
duplicates are collapsed. Page-agent running prose is likewise retained in JSON and audit rather
than published as a diplomatic entry-text block. Those explicit exclusions are the principal
result of the pilot: page-wise cheap-agent extraction is viable for structure, but requires a
second transcription/reconciliation pass before uncrosschecked forms or prose can enter Jambu.
The publisher PDF is not redistributed; its digest, rights note, source scope, corrections,
exclusions, and deterministic sample are recorded in the manifest beside the importer.

#### Burrow and Emeneau's Dravidian Etymological Notes, part II

`data/other/forms/raw_data/burrow_emeneau_1972_den2.py` continues the page-isolated Luna pilot
with all 17 printed article pages (475--491) of part II. The five lexical pages contribute 119
page-local numbered segments and 448 split form candidates; the twelve Dravidian and English
index pages are retained as explicitly non-lexical JSON with no form rows. The scan's labels such
as `S21` are plain-text encodings of printed S²1 (part-II new entry 1), not historical DEDS 21.
The importer therefore resolves the S² sequence by conservative current-DEDR language, form, and
gloss corroboration rather than by the old-number map used for part I.

That reconciliation installs 159 DEDR-corroborated forms (161 compiled citation attestations),
including Tamil `accu` under d49,
Kota `koyk` under d2121, Tulu `sūri` under d2728, Kui `tōṛa (tōṛi-)` under d3523, and Kodagu
`pu·ḷï` 'mist' under d4375. The last case is an important guardrail: the page agent's unmarked
`puḷi` is an exact homonym of a 'sour' form in d4322, but the source gloss plus the fuller DEDR
transcription recover the correct entry. Thirty-nine installed rows use unambiguous registered
dialect IDs.

The 567-row audit also keeps 46 structurally extracted but transcription-unreconciled DEDS forms,
25 DEDS forms without a current language/form target, and 66 queried, comparative, deleted,
loan, or otherwise non-reflex candidates out of the reflex table. All 152 active DBIA
addition/correction candidates are preserved but deferred to a separate loan-entry reconciliation;
the structural pilot does not disguise them as inherited DEDR reflexes. Page-agent running prose
remains raw/audit evidence pending diplomatic image review. The publisher PDF is not redistributed;
its SHA-256, rights note, page scopes, agent corrections, exclusions, and deterministic sample live
beside the importer.

#### Brahui texts glossary

`data/other/forms/raw_data/ali_kobayashi_brahui.py` extracts all 3,483 entries in the glossary
to Ali and Kobayashi's 2024 *Brahui Texts* (minor revision, 2025) into
`data/other/forms/20260813-ali-kobayashi-brahui.csv`. The importer reads the PDF's two-column
Unicode text layer without OCR, using bold spans to separate headwords from grammatical labels
and definitions. It retains the source transcription in `Phonemic`, printed page locators,
loan-language labels, and the three entries explicitly marked Rakhshān.

`data/other/forms/raw_data/20260813-ali-kobayashi-brahui-audit.csv` keeps every definition as
printed, and `--from-audit` reads the glossary again without the PDF:

- The label of the word class (`n.`, `vt.`) is a tag and not part of the meaning.
- Interlinear labels are written out: *bas* `come.PST.3SG (bann-ing)` means 'to come' and is the
  third person singular past of *bann-ing*, a variant of that verb. *de-as* `day-IDF` is 'day',
  indefinite.
- A bracket that names another spelling (*ame* `that (hamo)`) makes the word a variant of that one
  if it has an article of its own, and is a `cf.` note otherwise. Between homonyms the shared
  meaning decides. `OTHER_ROOT` lists the references to a word of another root (*et* 'give!' to
  *tin-ing*), `CORRECTED` the few definitions that the text layer cut or that name a second form.
- Homonyms stay apart (`identity.dedupe_by_entry_key`): *nan* is 'night' and 'we', *sī* is
  'butter' and '30'.

#### Thari thesis vocabulary

`data/other/forms/raw_data/thari.py` builds a review queue for Bhawnani's 1979 Thari vocabulary
after the previously hand-reviewed entry *gā̃* 'village'. It uses the ABBYY word coordinates
from the standalone vocabulary PDF for row segmentation and checks them against the duplicate
pages embedded in the annexures. The embedded text is **not** accepted as a transcription: on
held-out printed p. 200 it badly corrupts ordinary letters, while fresh Tesseract OCR still has
a 32.6% base-character error rate and drops contrastive diacritics. A source-specific,
form-only Tesseract experiment lowers base-character error to 10.3%, but cannot emit the full
transcription alphabet. Fine-tuning the Kraken CATMuS-Print Tiny model on 196 reviewed form
crops reaches 78.5% full-Unicode character accuracy and 50.0% exact-word accuracy on 14 held-out
forms from printed p. 200. This is a useful improvement but does not yet meet the bar for
ingestion. Consequently the script marks the 2,583 continuation rows `needs_review`
in `data/other/forms/raw_data/20260817-thari-audit.csv` and refuses `--install`. The exact
held-out comparisons are recorded in
`data/other/forms/raw_data/20260817-thari-calibration.csv`; training details and the comparison
with the Old Punjabi OCR pipeline are in
`data/other/forms/raw_data/20260817-thari-kraken.md`.

#### Nihali lexicons

Six sources give the Nihali words. Four of them, Mundlay, Nagaraja, Bhattacharya and Konow, come from the
reviewed spreadsheet *The Nihali database*, which `data/other/forms/raw_data/nihali_database.py` installs from a
snapshot pinned by Drive modification time and SHA-256: 4,087 form variants from 3,976 lexical records (Mundlay
1,707, Nagaraja 1,783, Bhattacharya 407, Konow 190). Varghese Kumar's survey list (2015) and Mohan's *Nihali
Dictionary* (2018, `raw_data/isolates_2026/`) have importers of their own.

- **Forms.** Nagaraja's optional vowel length (`ga(ː)ra`) is installed as two forms, the long reading first and
  the short one as its `:short` variant, as CDIAL's `ā̆` is. Where a source lists two words with a slash, the build
  makes two variants of them. Sixteen forms that the spreadsheet or its source garbled are corrected in
  `data/other/form-corrections.csv`, each with its reason. Mundlay, Nagaraja and Bhattacharya share the `nihali`
  sound profile; Konow follows the Linguistic Survey's romanisation (`ch` = c, `chh` = cʰ) and has its own
  `nihali-konow` profile.
- **Origins.** [`nihali_links_2026/words.tsv`](data/other/forms/raw_data/nihali_links_2026/README.md) has one line
  for each of the 3,222 words of all six sources with their 5,196 records: 1,429 loans from Korku, Marathi, Hindi
  and other languages, 336 uncertain ones, 162 phrases of which one part is borrowed, and 1,295 words of unknown
  origin. `build_links.py` beside it writes the links and the few donor words that no source in Jambu has.
- **What is left out.** The Contact, Roots, and Dravidian tabs are analysis sidecars rather than independent
  attestations; all 59 excluded rows remain in the audit, and twelve Dravidian analyses are merged into their
  matching Nagaraja records.

The import of the spreadsheet preserves 3,104 older immutable keys. The older Mundlay OCR and Wiktionary snapshot
audits remain for provenance, but `raw_data/nihali.py` is a superseded reconstruction tool and no longer writes
canonical outputs by default. The canonical audit and key map are
`data/other/forms/raw_data/20260817-nihali-database-audit.csv` and
`data/other/forms/raw_data/20260817-nihali-database-key-map.csv`.

#### Kalkoti (Hultman 2023)

`data/other/forms/raw_data/hultman_kalkoti_2023.py` installs every Kalkoti form in David Hultman's
open-access BA thesis *Topics in the grammar of Kalkoti* (Stockholm University, supervised by
Henrik Liljegren). It is the fullest description of Kalkoti that exists: 65 pages built on eleven
datasets recorded from four speakers between 2006 and 2023, and the first systematic account of the
language's tone system. Like Knobloch's Sauji sketch it is a grammar rather than a dictionary, so
its lexicon lives in numbered tables, interlinear examples and citations in running prose.

The PDF is XeTeX output with a real text layer, so no OCR is involved, but two properties of that
layer drive the extraction. **The text layer contains no space characters at all**: word boundaries
exist only as horizontal gaps, so words are recovered by measuring the gap between glyphs against
the font size rather than by splitting on whitespace. And, as in the Liljegren ingest, characters
are read in content-stream order rather than sorted by position, because sorting detaches the
combining tone accents from their vowel. Each table is declared with its page, band, column
x-ranges and printed line count, and a table that does not yield exactly that many lines raises.
The 877-record extraction is committed as `20260825-hultman-kalkoti-extract.psv`; `--pdf FILE`
verifies the checksums, asserts that a fresh extraction reproduces the snapshot byte for byte, and
checks that every prose citation is still on the page it cites.

925 raw records become 497 installed rows. Twenty-one tables, all 129 numbered interlinear
sub-examples, the phonological illustrations of examples (2)–(4) and the prose citations are
installed; the Palula, Gawri, Pashto and Urdu comparanda are kept as `Etymology` prose rather than
as forms, and Table 1 (datasets), Tables 2 and 8 (phoneme inventories), Table 18 (bare inflectional
suffixes) and Tables 22 and 27 (sentences the numbered examples already carry) are excluded.
Repeated citations fold on tone-free shape plus gloss, so `driṣ` 'see' is one row carrying all its
locators. **Every interlinear row cites the dataset item it was recorded in** — `p. 22, example 5a,
U23a-28` — so a reader can trace any form back to its speaker and session; the four consultants and
eleven datasets stay provenance rather than becoming dialects.

Tables 2 and 8 print each phoneme beside its orthographic spelling in angle brackets, so the
thesis's phonemic and phonetic citations are rewritten into the same practical orthography its
tables use, with the IPA retained in `Phonemic`. The rewrite reproduces the thesis's own spellings
where both appear (`/měːɕ/` → `meéš`, `/tʰæ̌ːl/` → `thää́l`, `[ʈɒŋgʊɾ]` → `ṭangur`), treats a long
nasal vowel as the allophone of /Vːn/ that the thesis says it is (`[pæ̃ːs]` → `pääns`), and drops
glottalization and devoicing as phonetic detail. Glosses are split with the thesis's own
Abbreviations page as the label vocabulary, so no label is left unmapped; a word the thesis glosses
by category alone — the copula, the negator, the pronouns — is given the meaning that category
states, with a note recording that. Hultman makes no reconstruction and cites no CDIAL number, so
every row is installed unlinked, and the donor languages of Tables 4, 5 and 13 are recorded as
prose plus a `loanword` tag rather than as graph edges.

Both Kalkoti sources share `conversion/kalkoti.txt`; see the Liljegren section below for how it
writes tone. Hultman's `ràat` 'night' beside `raat` 'blood' is the minimal pair that makes carrying
tone into the transcription necessary rather than decorative.

#### Kalkoti (Liljegren 2013)

`data/other/forms/raw_data/liljegren_kalkoti_2013.py` re-extracts Henrik Liljegren's open-access
article *Notes on Kalkoti: A Shina Language with Strong Kohistani Influences* (Linguistic Discovery
11(1): 129–160; doi `10.1349/PS1.1537-0852.A.423`). It supersedes the hand-typed 2022 snapshot at
the same installed path, `data/other/forms/20220913-kalkoti.csv`, and keeps the `kalkoti` citation
key, so every form ID, alias and hand-assigned CDIAL etymology survives the change. Kalkoti has no
dictionary; this article and two survey wordlists are the whole published record, and the article
is a sketch, so its lexicon sits in twenty numbered tables, seventeen interlinear examples, and
phonetic citations in running prose.

The PDF carries an Acrobat text layer, so no OCR is involved. Two properties of the typesetting
drive the extraction. First, every lexical table is a fixed grid: `GRIDS` records each table's
page, vertical band, column x-ranges and printed row count, and a table that does not yield exactly
that many rows raises, so a missed page break or column cannot pass silently. Second, characters
are read in **content-stream order rather than sorted by position**: Kalkoti tone is written with
combining grave and acute accents that Acrobat emits on their own baseline, drawn over the vowel
*after* the one they belong to, so any positional sort moves the tone onto the wrong mora. The
319-record extraction is committed as `20260825-liljegren-kalkoti-extract.psv`; `--pdf FILE`
verifies the file against its SHA-256 and SHA-512, asserts that a fresh extraction reproduces the
snapshot byte for byte, and checks that every prose citation is still on the page it cites. The PDF
is not redistributed.

365 raw records become 276 installed rows. Only the Kalkoti column is installed: the Palula, Gawri,
Sawi and Kohistani Shina comparanda are secondary citations of Baart (1997, 1999a), Buddruss
(1967), Liljegren (2008) and Schmidt & Kohistani (2008), which Jambu ingests from those works
directly, and they are kept verbatim in the audit's `Raw_Context`. Also excluded are the phoneme
inventories of Tables 7 and 10, the comparative tense/aspect Tables 15 and 21–24, and example (9),
which is Biori Palula. Repeated citations of one lexeme fold on form plus gloss, so `pitri`
'father's brother' is one row carrying its kinship-table, cluster-table and footnote-15 locators
together with its printed IPA, while `raat` 'blood' and `raat` 'night' stay apart.

The article prints Tables 8, 11 and 12 and the phonetic prose in IPA and everything else in the
broad transcription customary among Shina scholars. Because Tables 7 and 10 state the
correspondence between the two notations explicitly, the IPA is rewritten into that same broad
transcription and the printed IPA is kept in `Phonemic`; the rewrite reproduces the article's own
spellings where both appear (`/eːʂ/` → `eeṣ`, `/treːr/` → `treer`, `/drɑːm/` → `draam`). A
parenthesised `(ʔ)` is the prosodic glottal element of melodies 3 and 4 and is dropped; every other
parenthesised segment is a consonant some speakers drop and is kept.
`conversion/kalkoti.txt` then converts that broad transcription to house transcription,
and reproduces the 2022 hand-typed spellings exactly (`bään` → `bǣn`, `pheep` → `pʰēp`, `ic̣ii` →
`iʦ̣ī`).

**Tone is carried into the transcription.** `conversion/kalkoti.txt` extends the
convention `conversion/liljegren.txt` already uses for Palula accent: an acute on the first mora is
a falling contour (`šáak` → `śā̂k`) and an acute on the second a rising one (`taár` → `tā̌r`).
Kalkoti additionally has a marked low tone, written with a grave; Hultman (2023, p. 17) states that
it is a property of the whole syllable with no /V̀V/ versus /VV̀/ contrast, so both writings give a
single grave (`ḍä̀är` → `ḍǣ̀r`, `šaàk` → `śā̀k`), and grave plus acute is the low-rising contour
(`ɡòór` → `gō̌̀r`). Tone also appears on short vowels (`bä̀kaál` → `bæ̀kā̌l`). Only some of the
article's tables mark tone, so citations are folded on their tone-free shape and the row keeps the
marked spelling: `taár` in Table 13 and `taar` in Table 9 are one row, written `taár`. The tone
class itself is also kept as a typed note (`Liljegren analyses this word as carrying a high tone`).
Without this, minimal pairs such as Hultman's `ràat` 'night' beside `raat` 'blood' would collapse.

Grammatical labels become canonical tags: the pronoun paradigms of Tables 4 and 14 carry person,
case and deixis, the aspect pairs of Table 2 split into two rows apiece, and the two verb classes
the article names after Palula's are recorded as `Kalkoti-verb-class-L`, `-T` and `-suppletive`.
Interlinear glosses are split into a lexical definition and tags, with the polar-question clitic
`=ää` left off the headword and kept as `interr`. Table 13's eight printed Turner (1966) numbers
are linked directly; every other CDIAL link is an editorial decision carried over from the 2022
snapshot through `20260825-liljegren-kalkoti-etymology.csv`, which maps all 135 of them onto the
new `Entry_Key` values and fails the build if re-extraction drops one. Four comparanda in other
languages that the 2022 file used to anchor Jambu's own etyma `e34`–`e36` are carried through
verbatim and stay on the preservation profile. Re-extraction also corrects three readings the
article disproves: `im` is 'snow', not 'belly', and 'dust' and 'bone' have short vowels.

#### Sauji (Knobloch 2020)

`data/other/forms/raw_data/knobloch_sauji_2020.py` installs every glossed Sauji form in Nina
Knobloch's open-access MA thesis *A grammar sketch of Sauji* (Stockholm University; DiVA
`diva2:1440556`). The thesis is one of only four substantial descriptions of this Shina language of
Sau in Kunar, Afghanistan, and it is a grammar sketch rather than a dictionary, so its lexicon is
spread across numbered tables, interlinear examples and italicised citations in running prose.

The PDF carries a genuine LaTeX text layer, so no OCR is involved. The importer reads pdfplumber
word boxes and keys on the structure the thesis actually uses: object-language material is italic
and glosses are roman, each interlinear gloss sits at exactly its word's `x0`, and every table has
fixed column positions. Thirteen regions are extracted — Tables 2, 4, 6, 7, 8, 9, 10, 11 and the
Sauji column of Table 14, the syllable-structure examples in (1), all interlinear examples
including the three appendix texts, the italic-plus-quoted-gloss citations in prose, and a small
checked-in table of prose citations whose gloss precedes the form. The 906-record extraction is
committed as `20260825-knobloch-sauji-extract.psv`; `--pdf FILE` verifies the file against the
SHA-256 and SHA-512 published in the DiVA record and asserts that a fresh extraction reproduces
that snapshot exactly. The PDF itself is not redistributed.

926 raw records become 573 installed rows. Repeated attestations of one lexeme are folded on form
plus gloss, so `aw` 'and' is a single row carrying all 24 of its locators, while homographs such as
*si* 'bridge', 'together' and 'together with' stay apart. Interlinear glosses are split into a
lexical definition and canonical tags (`house-obl` becomes gloss *house* with `noun obl`), the
author's own hedges become `uncertain` rather than invented definitions, and the four verb and
three noun inflection classes the thesis assigns are recorded as `Sauji-verb-class-*` and
`Sauji-noun-class-*`. The thesis makes no etymological claim about individual words, so every row
is installed unlinked; the donor languages named in section 5.2.3 are kept as prose plus a
`loanword` tag rather than as graph edges. Forms Knobloch reproduces from Buddruss (1967) carry his
own citation alongside hers.

`conversion/knobloch-sauji.txt` reads both notations the thesis prints — broad IPA in the phonology
tables (retained in `Phonemic`) and the simplified Indo-Aryanist transcription everywhere else —
because the two never disagree about a grapheme. Source-side slips are repaired with the reason in
the audit: an unclosed gloss quote on p. 13, quotes printed around the form rather than the gloss
in the same table, ASCII colons for length, and one IPA script-g.

#### Zargari (Rezai Baghbidi 2003)

`data/other/forms/raw_data/rezai_baghbidi_zargari_2003.py` installs the Zargari lexical material in
Hassan Rezai Baghbidi's *The Zargari language: An endangered European Romani in Iran* (Romani
Studies 5th ser. 13/2: 123–148), based on his own fieldwork in Zargar village in 2000–1. The
article is a grammatical sketch rather than a dictionary, so its lexicon lives in glossed examples
inside numbered sections plus a handful of glossed list and table blocks. The publisher PDF is not
redistributed; the importer requires it, verifies its SHA-256, and refuses to run without it.

Extraction reads the publisher's Type 1 text layer, not OCR — but decodes it by `/Differences`
glyph name rather than through the embedded `ToUnicode` map, which silently drops the first element
of the `T_h`, `f_i`, `f_l`, `f_f` and `f_f_i` ligatures ("The" reads as "he", "field" as "ield") and
mangles oldstyle figures, small capitals and the Indological `ṭ`/`ṣ` and composite accent glyphs.

Every single-quoted gloss span in a numbered section is a source record. All 575 of them, plus 42
records attached to a span (a printed plural, a gendered counterpart, a perfect stem, a listed
synonym) and 89 entries from the glossed list and table blocks, carry an explicit status in
`data/other/forms/raw_data/20260825-rezai-baghbidi-zargari-audit.csv`: 444 ingested, 68 repeated
mentions folded into an existing record, and 194 excluded as clause examples, phrase examples,
metalinguistic prose, donor forms, or Hindi/Sanskrit/Qorbati/Seliyeri comparanda. The 444 ingested
units become 522 installed rows once printed alternates are expanded into `Variant_Of_Key` rows.

The editorial line is that the article's own glossing decides what is lexical: every isolated
Zargari word it glosses is installed, and a multi-word item only when it is printed inside a
lexical list (tagged `multiword-expression`). Clause and phrase examples, and the paradigm tables
that print no glosses at all — case suffixes, personal endings, personal pronouns, demonstratives,
possessives, reflexives, the copula, and the mediopassive and Azari Turkish loan conjugations —
stay out of the installed CSV and remain accounted for in the audit. Syllable dots and the
non-phonemic glottal onset the author himself calls unnecessary are dropped from `Form` while
printed stress acutes are kept; optional parenthesised segments (`bax(t)`, `(ā)kātu`, `ām(m)ā`)
become explicit head plus alternate rows.

Zargari is its own base language (`Zarg`) with Glottocode `zarg1238`; Zargar village survives as
its `zargari` dialect tag, carrying the village's own printed coordinates (36° 03′ N, 50° 23′ E,
quality `A`). The article prints no CDIAL, DEDR or other etymon identifier, so every row
is installed unlinked; its Azari Turkish, Persian, Arabic, Greek, Armenian, Early Romani, Hindi and
Sanskrit comparisons are kept as `Etymology` prose plus a `loanword` tag, never as graph edges.
Because the sketch cites the same shape in several sections under genuinely different analyses —
*ruv* 'wolf' beside the imperative *ruv* 'cry!', the adverb/postposition pairs *opro*, *teli*,
*ānglo*, *ānvro*, *bāšu*, *pālo*, *anvri* and *sar*, and *kāšt* 'wood' beside *kāšt* 'tree' — its
immutable span keys take part in the compiled deduper's key so those homographs survive the build.

`conversion/zargari.txt` maps the article's Persianist/Romanist transcription onto house
conventions: `j` is the palatal glide and becomes `y`, `dž` the voiced palatal affricate and becomes
`j`, `č`/`čh` become `c`/`cʰ`, `š`/`ž` become `ś`/`ź`, `γ` becomes `ɣ`, and the aspirate digraphs
become superscripts.

#### Gondi dialect survey (Beine 1994 / Rama et al. 2017)

`data/other/forms/raw_data/gondi_beine.py` installs the complete 46 sites x 210 concepts IPA word
list that Rama, Çöltekin and Sofroniev digitized from David K. Beine's 1994 San Diego State
University master's thesis, *A sociolinguistic survey of the Gondi-speaking communities of central
India*. The source is the supplementary repository
[PhyloStar/Gondi-Dialect-Analysis](https://github.com/PhyloStar/Gondi-Dialect-Analysis), pinned at
release `v1.0` (commit `f24fc74`, DOI `10.5281/zenodo.1220088`, licensed "Other (Open)" on Zenodo);
the importer verifies the SHA-256 of each upstream file it reads and fails loudly on drift, so the
snapshot itself is not committed. It is not an OCR ingest: the release is born-digital TSV.

Of the 9,660 source cells, 158 are printed `-----` (no word elicited at that site) and stay in the
audit; the remaining 9,502 become 10,264 installed rows because 762 cells list two or three
responses. Those responses are emitted as independent rows with their own `Entry_Key`
(`beine:<site>:<concept>:<n>`) rather than as `Variant_Of_Key` chains, since Beine's alternates are
frequently distinct lexemes — *kʰarab* beside *beshile* for 'bad' — not spellings of one word. The
source prints no etymological identifier of any kind, so every row is installed unlinked. Because
the same site answers 299 unrelated prompts with the same shape (*puro* 'above'/'all' at grp, *pir*
'belly'/'rain' at rui), the citation key takes part in the compiled deduper's key so those
homographs survive the build.

All 46 sites are registered in `cldf/dialects.csv` beneath the existing `Gondi` base language, using
the digitizers' own geolocation of Beine's site descriptions from `maps/gondi.kml` (quality `B`; no
Glottocode, because the sites are not Glottolog languoids). Each `Location` carries the source's
full site description — with its historical district and state names, so Bastar is recorded under
Madhya Pradesh and Adilabad under Andhra Pradesh as Beine wrote them — plus the five-way Glottolog
subgrouping of table 1 of the paper (Northwest Gondi > Northern/Southern; Southeast Gondi > Hill
Maria, Muria, Bison Horn Maria). Those subgroups are recorded as prose rather than as clades so the
frontend clade files stay untouched.

`conversion/gondi-beine.txt` maps Beine's IPA onto Jambu's Dravidianist house transcription with
complete coverage of the 184 attested graphemes. The one linguistically consequential decision is
that the source marks dentality only sporadically: `t̪`/`d̪`/`n̪`/`s̪` alternate freely with plain
`t`/`d`/`n`/`s` within a single site and even inside one cognate set (*wort̪itor* beside *wortitur*
for 'eat'), and Gondi has no third coronal series, so both spellings render as the house dental
while `Original` and `Phonemic` keep the source's own diacritics. `w`/`ʋ`/`v` likewise collapse to
`v` and `j`/`y` to `y`; `ː` becomes a macron on a vowel and a doubled letter on a consonant; vowel
qualities (`ʌ`, `ə`, `ɛ`, `ɪ`, `ɔ`, `ʊ`, `ɨ`, `ɵ`, `ɤ`) are carried over unreinterpreted, as are
half-length `ˑ`, nasality, non-syllabic marks and printed parentheses.

Two parts of the release are deliberately **not** installed and remain in the audit
(`data/other/forms/raw_data/20260825-gondi-beine-audit.csv`, one row per source cell plus one per
expanded response): the LingPy-derived ASJP and SCA recodings, which are computed from the same
IPA; and Taraka Rama's `Cognate Class` judgments. The latter are Gondi-internal and scoped to a
single concept, so representing them in the graph would mean minting roughly 700 headword-less
Proto-Gondi grouping nodes on the Proto-Burushaski pattern. That is a schema decision rather than a
parsing one, so every class label is preserved per record and nothing here asserts an edge the
source does not print. The Nexus matrices, MrBayes consensus trees and autoencoder code are
analysis results rather than lexemes and are out of scope.

#### Bhatri dialect survey (Beine 2017, SIL ESR 2017-005)

`data/other/forms/raw_data/beine_bhatri.py` installs Appendix A of Dave Beine's *A Sociolinguistic
Survey of the Bhatri-speaking Communities of Central India* (SIL Electronic Survey Report 2017-005,
[archive 71330](https://www.sil.org/resources/archives/71330)) — the complete 12 sites x 210
concepts comparative word list on printed pages 10--33. The fieldwork is from February--November
1989 in Bastar District, Madhya Pradesh (now Chhattisgarh) and Koraput District, Orissa (now
Odisha); the report was published unrevised in 2017. The importer verifies the PDF's SHA-256 and
fails loudly if the uncommitted file is absent or has drifted.

This is not an OCR ingest: the 2017 PDF carries a positioned CharisSIL text layer. It is not a
table, though, and ordinary extraction garbles it — column x-positions shift on printed page 13,
and combining marks are emitted on their own y-band. Each line is rebuilt by bucketing every
character onto the nearest dominant baseline and concatenating in *content-stream* order, the only
order that keeps a mark next to its base, and is then split on the twelve fixed uppercase site
codes. All 2,520 cells were cross-checked against an independent extractor (`pypdf`); the single
disagreement is the source typo noted below.

Of the 2,520 printed cells, 74 print an en dash (no word elicited) and two Halbi cells print a
stray combining diaeresis and no word at all; all 76 stay in the audit as `missing`. The remaining
2,444 become 2,492 installed rows, because 48 cells print two responses separated by the source's
`ʔ` (*mutⁿ* ʔ *pise̠b* for 'urine', *bato* ʔ *ṛastṛa* for 'path'). Those are distinct lexemes, so
they are emitted as independent rows with their own `Entry_Key` (`beine-bhatri:<site>:<item>:<n>`)
rather than as `Variant_Of_Key` chains. The key is qualified with the work because Beine's Gondi
lists already own the bare `beine:` namespace. The survey prints no etymological identifier, so
every row is installed unlinked and the source contributes no graph edges. As in the Gondi lists,
the citation key takes part in the compiled deduper's key, so the 76 same-lect homophones elicited
under different prompts survive the build as separate records (OAR *nak* is both 'nose' `nāk` and
'nail' `nakh`; OAR *aṭ* answers 'arm', 'week' and 'eight').

All twelve lects are installed, not only the nine Bhatri points: the three lects the survey tested
intelligibility against are elicited field word lists from named localities exactly like the rest.
`Bhatri` (`bhat1265`, Halbic — not `bhat1263`, which is Bhateali) and `AdivasiOriya` (`adiv1239`,
Eastern) are new base languages; Halbi from Bhatpal is filed under the existing `hal` and Oriya
from Cuttack under `Or`. All twelve survey points are registered in `cldf/dialects.csv` with the
printed site description in `Location`, keeping Beine's 1989 district and state names. Five
localities resolve to an OpenStreetMap point in the district the source names (quality `B`); the
other seven fall back to the tahsil or district headquarters Beine himself names and are marked
quality `C`, with the reason recorded per site in `data/dialect-coordinate-decisions.csv`. Beine's
Halbi site and Fran Woods' Halbi dictionary both say "Bhatpal" but name different tahsils, so they
are kept as separate dialects and the discrepancy is recorded rather than silently merged. The
`Bhatri` base-language point is a centroid of its nine survey sites and is marked quality `C`.

`conversion/beine-bhatri.txt` maps what the report calls "a modified International Phonetic
Alphabet" onto Jambu's house transcription. No key is printed, so every value was established
distributionally across the 2,520 cells, against the Indo-Aryan etyma, and against rendered page
images: `ˑ` after `t d n r l` is retroflexion (*tˑondˑ* 'mouth' → *ṭonḍ*); `ⁿ` after `t d` is
dentality, marked only sporadically (*hat*, *hatⁿ* and *atⁿ* all appear for 'arm'), so both
spellings give the house dental while `Original` and `Phonemic` keep the source's diacritics; `̽`
is a nasal vowel; `̂` is aspiration on `h` and non-syllabicity on a vowel (*soîla* beside *soila*
'sleep'); and an under-bar marks a look-alike letter used as a vowel symbol, `e̠` → `ə`, `v̠` → `ʌ`,
`c̠` → `ɔ`. The under-tick is retroflex on `r` (*r̩* → `ṛ`) but obligatory on `ʃ` and `ʒ` (186/186
and 146/146), where it therefore carries no information, so `tʃ̩` → `c` and `dʒ̩` → `j` while the
four Oriya tatsamas printing `ʃ̩` alone give `ṣ`. `.̩` is a sporadic juncture mark, not a segment
(*bol.̩a* beside *bola* 'speak').

Two residues are deliberately left uninterpreted and their 23 rows are tagged `uncertain`: the
under-tick on a vowel (*e̩k* beside *ek* 'one'), which is kept verbatim, and `ɵ̩`, printed in
exactly two cells where 'flower' and 'fruit' require /pʰ/ and rendered `ɸ`. Three defects of the
2017 typesetting are repaired mechanically and recorded per record in the audit: `U+FFFD` in 24
cells is a dotless i whose ToUnicode entry is missing (the page renders *boı̽si* 'buffalo', *sı̽ɡ*
'horns'); printed page 11 labels one Cuttack Oriya row `OC` instead of `OCU`; and the English
prompts print `ɡ` for g, `ʏ` for y, `ɪ` for I and `ʡ` for `?`, with the parentheses of 'we (incl.)'
broken into stray combining marks.

Only Appendix A is installed. The report body, Appendix B (interlinearised narrative texts and
their comprehension questions), Appendix C (recorded-text-test score sheets) and the References are
running text or test results rather than elicited lexemes and are out of scope; the audit
(`data/other/forms/raw_data/20260825-beine-bhatri-audit.csv`) carries one row per printed cell plus
one per expanded response.

#### Romani etymological appendix (Boretzky & Igla 1994)

`data/other/forms/raw_data/boretzky_igla_1994.py` installs the appendix *Etymologien* of Norbert
Boretzky and Birgit Igla's *Wörterbuch Romani-Deutsch-Englisch für den südosteuropäischen Raum*
(Wiesbaden: Harrassowitz, 1994), printed pages 311--338. The appendix is four alphabetical word
lists — `Indische Etyma` (pp. 311--328), `Iranische Etyma` (pp. 329--331), `Armenische Etyma`
(pp. 331--332) and `Griechische Etyma` (pp. 333--338) — each entry giving a Romani headword, an
italic grammatical label, a German gloss and a bracketed etymological note. The A--Z dictionary
proper, the two reverse indexes and the *Variantengrammatik* are not ingested.

The scanned volume is copyrighted and is not redistributed; it carries no text layer. Two Tesseract
passes over 400 dpi renders were used only for navigation and for discrepancy discovery, and every
printed entry was then read off the page images, because the OCR does not distinguish the source's
`č`/`ć` or `ž`/`ź` and does not read its `ř` or `ə` at all. The resulting hand-collated
transcription is checked in as
`data/other/forms/raw_data/20260825-boretzky-igla-etymologies-extract.psv`, one row per printed
entry with the source German gloss and an editorial English gloss in separate columns; the importer
reads that file and fails loudly if it is absent.

1093 printed entries expand to 1259 audit rows and 1140 installed rows. A printed entry may bundle
several headwords, so comma-separated alternates become variant rows linked by `Variant_Of_Key`
while a bundled distinct lexeme (`salo m Schwager; sali f Schwägerin`) becomes its own row; 34
lexemes listed in two appendices at once are merged into a single row that keeps both page locators
and both etymological analyses; and the 85 `s. X` cross-reference lines are pointers to a full entry
elsewhere in the appendix, so they are accounted for in the audit rather than installed.

Every form belongs to European Romani (`eur`), which is what the appendix covers — it deliberately
includes "alte Etyma aus allen Dialekten" and cites each word in the shape it has as a main entry in
the dictionary. Entries printed with an explicit dialect-group label take that group's canonical base
language instead: `(Sinti)` → `RomSint`, `(Arli)` and `(Bug.)` → `RomBalk`, `(Urs)` → `RomVlax`,
`(Caló)` → the registered Spanish-Romani dialect of `eur`; Arli, Bugurdži and Ursari are added to
`cldf/dialects.csv` as quality-`C` approximations. The appendix's other parenthesised labels — `(Sa)`,
`(So)`, `(Thes)`, `(Rozw)`, `(Col)`, `(Finck)`, `(Ješ)`, `(Lípa)`, `(Bar)`, `(Paspati)`, `(Bischoff)`,
`(Heinschink)` — are bibliographic, not dialectal: p. 311 states that a source is named for words
absent from the authors' own dictionary, so each becomes a secondary CLDF citation with its own
`cldf/sources.bib` record.

`conversion/boretzky-romani.txt` follows the conventions the Zargari and CDIAL Romani profiles
already use (`č` → c, `čh` → cʰ, `dž` → j, `š` → ś, `ž` → ź, `j` → y) and adds the second affricate
series this source contrasts with them (`ć` → ʨ, `ćh` → ʨʰ, `dź` → ʥ), plus `c` → ʦ, `ř` and `ə`.
Bound forms keep their hyphens, so the profile is routed through
`PRESERVE_SOURCE_PROFILE_INPUT`.

The etymological brackets are scholarly prose and are preserved verbatim in `Etymology`, labelled by
the list they come from. Only the Indic list can produce a `Parameter_ID`: the Old Indo-Aryan form
the bracket cites is matched against CDIAL headwords under a normalisation that folds Vedic accents,
reconstruction asterisks, morpheme hyphens, homonym numbers and Turner's `ē`/`ō`, but never vowel
length, retroflexion or sibilant quality. A link is taken only when that match is unique and the
source is actually asserting the etymology, which needs care: Boretzky & Igla routinely name an
etymon in order to reject it (`ai. śīrṇa- ... paßt lautlich nicht`), reject one clause before
proposing another in the next (`... gehören ... nicht dazu; eher < pa. garahati < ai. garhati`), and
offer two etyma they do not choose between (`ai. kṣuri-/churī`, `< ai. dhāpayati ... oder < ai.
sthāpayati`). Rejection is therefore scoped to the semicolon-delimited clause, and a clause naming
more than one candidate links none of them. A headword that CDIAL's Addenda repeat (14363 *kárṇa-* for
2830) counts as one entry. For 162 items the cited form fits several headwords, only one with another
meaning (*lavana-* 'salt' beside *lávana* 'reaping') or none letter for letter (*bhrātā* for
*bhrā́tr̥*), or the book names the origin in two spellings or only by a Prakrit or Hindi word (Pk.
*nakka-* 'nose'); there the entry was chosen by reading, and
`data/other/forms/raw_data/20260825-boretzky-igla-etymologies-entries.csv` has the choices, with what
the book says and the Romani word that CDIAL itself has in 150 of these entries. Of 1140 rows, 517
carry a CDIAL link and the audit records the outcome for every other one: 555 with no OIA etymon cited,
1 ambiguous, 49 unmatched, 6 source-alternatives, 12 rejected by the source. The Iranian, Armenian and
Greek lists assert borrowing from donors Jambu does not carry as nodes, so those claims stay in prose
and the rows are installed unlinked.

Per-record provenance is in `data/other/forms/raw_data/20260825-boretzky-igla-etymologies-audit.csv`
(one row per emitted headword, with the raw printed fields, the cited etymon and its match status)
and a seeded 20-entry extract in the `-sample.csv` beside it; regression tests are in
`tests/test_boretzky_igla.py`.

#### Gilgit Shina riddle glossary (Buddruss 1996)

`data/other/forms/raw_data/buddruss_shina_1996.py` installs the complete analytical glossary
(pp. 40–50) of Georg Buddruss's “Shina-Rätsel,” in Dieter B. Kapp (ed.), *Nānāvidhaikatā:
Festschrift für Hermann Berger* (Wiesbaden: Harrassowitz, 1996), pp. 29–54. The 31-page Stanford
ILL scan (request 446828, supplied by Cornell/Olin) is copyrighted and is not redistributed; the
importer can verify its SHA-256 on demand. The embedded PDF text layer was useful for navigation
but systematically mis-maps several specialist characters, so the 296 analytical headword units
and their 15 additional headline alternates were collated manually against 300 dpi renders.

Every glossary headword is installed, including `wáaku`, which Buddruss explicitly calls an
unintelligible word in riddle 12 and which is therefore retained with an `uncertain` tag. Explicit
headline alternates become `Variant_Of_Key` rows, and the reciprocal `agúl = hagúl` references are
represented by making `hagúl` a variant of `agúl`. Feminine, plural, case, finite, and participial
examples remain prose rather than becoming forms. Excluded from the lexical table are the 58
running riddles and translations, the glossary preface, comparison-only non-Shina forms, the
bibliography, and the closing summary.

Turner/CDIAL links follow the source conservatively: only direct, unambiguous assignments are
linked. Competing numbers (`ai` “goat” with T. 145 and 887), questioned comparisons, IDs cited only
for a compound component, and rejected alternatives remain unlinked editorial prose. The decimal
T. 7934.2 on `phapaáo~` links to its integer CDIAL parent 7934. All forms use canonical Shina (`Sh`)
with the registered Gilgit dialect tag (`dialect:Sh:gil:Gilgit`).

`conversion/buddruss-shina.txt` preserves Buddruss's double-vowel quantity and tone system while
mapping it to house transcription: `aá` is rising, `áa` falling, and nasal marks are encoded in the
checked-in source layer with `~` immediately after the vowel sequence. The manifest, full audit,
and deterministic 25-row review sample are beside the importer.

#### Gilgit Shina glossary (Degener 2008)

`data/other/forms/raw_data/degener_shina_2008.py` installs the complete glossary (pp. 243–315) of
Almuth Degener's *Shina-Texte aus Gilgit (Nord-Pakistan): Sprichwörter und Materialien zum
Volksglauben, gesammelt von Mohammad Amin Zia* (Beiträge zur Indologie 41, Wiesbaden:
Harrassowitz, 2008), the reference lexicon to Mohammad Amin Zia's collection of 780-odd Gilgit
Shina proverbs and folk-belief texts. The two Stanford ILL scans that together cover the glossary
(requests 446831 and 447377) are not redistributed; the importer verifies their SHA-256s on demand.

The checked-in raw layer is `20260827-degener-shina-transcription.txt`, a complete
paragraph-by-paragraph verbatim transcription of the glossary produced by manual collation against
300 dpi renders with zoomed band verification (Tesseract was used only for per-page digit
cross-checks; every page passes that check). Headword paragraphs, indented attestation/inflection
sub-paragraphs, and page-break continuations are marked distinctly, and a deterministic 25-entry
sample from the fully reviewed census has 0/25 material errors. The one mechanical normalization is
documented in place: the italic font draws the haček of `ǰ` as a rounded arc, which one
transcription pass had recorded as a breve. Sixteen uncertain readings across fifteen headword
records (mostly Burushaski and Indus Kohistani comparanda, plus one inflected Shina form retained
only as audit prose) remain flagged `⟦…⟧` in the raw layer; the fifteen installed headword records
carry an `uncertain` tag.

All 1561 printed headword paragraphs are accounted for: 1521 install directly, 32 printed
cross-reference headwords resolve to a unique target and install as its variants, and 8
cross-references whose printed target is a homonym pair (or a two-target listing) stay audit-only.
Headline alternates (`maphéer, maféer`; `kháčo/ kháči th-`) become `Variant_Of_Key` rows; light-verb
constructions (`ẓan th-`, `bal b-`) are single headwords. English glosses were translated
editorially from Degener's German and live in `20260827-degener-shina-editorial.csv` alongside
per-entry resolutions; the raw German gloss is preserved on every row in `Notes`, and attestation
numbers and inflected forms remain audit prose, following the Buddruss Waigali/Wama precedent.

Degener's bracketed etymologies are linked conservatively: an entry links to CDIAL only when it
prints exactly one unhedged, stand-alone `T. N` claim, wherever it stands in the bracket
(`[Bur. oq, T. 2538]` links; `T. 145, 887`, `zu T. 6298`, `vgl. T. 5055`, and `T. 14154?` stay
prose), yielding 529 linked rows. A printed decimal sub-number such as `T. 11503.3` links to its
integer CDIAL parent with the printed form preserved in the etymology prose. Loan etymologies
(`← Ar.-Ur.`, `← Pers.-Ur.`, `← Tib.`) keep their arrow prose plus a `loanword` tag; Burushaski
and Indus Kohistani comparanda remain prose and are candidates for the Proto-Burushaski
comparison layer in a later pass.

All forms are canonical Shina (`Sh`) under the registered Gilgit dialect tag
(`dialect:Sh:gil:Gilgit`); Zia's collection and the informants remain provenance.
`conversion/degener-shina.txt` maps Berger's orthography as used by Degener onto house
conventions: doubled vowels become macrons, with the mora position of the acute mapped onto the
CDIAL-style accents (`aá` rising → `ā́`, `áa` falling → `ā̀` — a mapping that merits linguistic
review), the spacing nasalization tilde becomes the combining tilde, and the affricates map as
`ċ` → `ʦ`, `č`/`čh` → `c`/`cʰ`, `c̣`/`c̣h` → `ʦ̣`/`ʦ̣ʰ`, `ǰ` → `j`.

#### Iranian family (2026-10-25)

Iranian languages have first-class clades — `Old Iranian`, `Middle Iranian`, `SW Iranian`,
`NW Iranian`, `E. Iranian` and `Pamir` — mirrored in `../jambu-static/src/lib/clades.ts` and
`cladeTree.ts` (family `Iranian`; concept reflex rollups count it as Indo-Iranian). A
Proto-Iranian etymon layer `PIr` holds two independent dictionaries' reconstructions, which are
deliberately not merged: Cheung's verbal roots and Rastorgueva & Edel'man's ESIJa lemmata. The two
meet one level up, under Proto-Indo-Iranian parents (next section). No Iranian word is linked to
CDIAL directly; Sanskrit and IE comparanda are prose. Decisions and the batch plan:
`source_checklists/20261025-iranic-extension.md`. Base languages follow
Glottolog language-level languoids (glottolog-cldf v5.2); villages, script corpora (Manichaean,
Book Pahlavi, Buddhist/Christian Sogdian…) and stages (Old/Young Avestan, Old/Late Khotanese) are
dialect tags. Old and Middle Iranian forms keep their philological transliteration; modern forms
convert Iranist consonants to house symbols (`š→ś ž→ź č→c ǰ→j c→ʦ δ→ð ϑ→θ γ→ɣ x̌→χ w→v`).

| Source | Package | Installed | Not installed |
|---|---|---|---|
| Cheung, *Etymological Dictionary of the Iranian Verb* (2007) | `raw_data/cheung_ediv_2007/` | 701 PIr roots, 12,960 reflexes in 56 base languages, 3,817 prose blocks | paradigms, non-Iranian comparanda (audit) |
| Uesugi & Catt, *Old Avestan Dictionary* (2024, CC BY) | `raw_data/uesugi_oad_2024/` | 1,198 lemmata + 164 alternants; 171 root derivations; 1,177 prose blocks | attestations, Part II text (audit) |
| Kamioka & Yamada, *Lari Basic Vocabulary* (1979) | `raw_data/kamioka_lari_1979/` | 1,946 Lari forms for all 1,000 entries (OCR; unreviewed rows tagged `uncertain`) | 632 example sentences, indexes |
| Rastorgueva & Edel'man, *ESIJa* vols. 1–3 (2000–2007) | `raw_data/esija_2000/` | 587 PIr lemmata (English glosses are an editorial translation) | reflex citations: deferred, since the Russian-mode OCR garbles Latin forms |

Cheung's PDF uses custom glyph encodings, decoded from the embedded fonts (`glyphs.csv`). ESIJa
headwords were re-read from crops (Tesseract plus glyph geometry, or manual collation in
`manual-lemmas.csv`). Each package README records its counts, audit and review items.

#### Proto-Indo-Iranian parents of the Proto-Iranian layer (2026-12-31)

`data/other/params/20261231-piir-links.csv` joins the Iranian and the Indo-Aryan half. Where Cheung
or ESIJa names an Indo-Aryan cognate without reservation, the `PIr` entry and the CDIAL root or
headword descend from one Proto-Indo-Iranian (`Indo-ir`) etymon: 798 of the 1,288 `PIr` entries, under
651 etyma, of which 150 come from the Wiktionary layer (`20260827-wiktionary-piir`) and 501 are new.
A printed reconstruction is used wherever one was found (English Wiktionary with the works that it
credits, ESIJa's "Aryan" forms, Cheung, Fick 1890); the 27 forms made by Jambu say so in their entry
text. The other 490 entries stay without a parent: 338 have no Indo-Aryan cognate in the two
dictionaries, and 152 comparisons are listed as doubtful with the reason for each (5 of them are kept
as second proposals). Verbs and nouns of the Wiktionary layer that are formed from a new root point
to it with a `derived` link. The decisions are the tables in
`data/other/params/raw_data/piir_links_2026/`, and its `build.py` writes everything else.

#### Raverty's Pashto dictionary (1867)

`data/other/forms/20261231-raverty-pashto.csv` has 15,325 rows from the 10,584 headwords of H. G.
Raverty's *Dictionary of the Puk'hto, Pus'hto, or Language of the Afghans* (second edition). The text
is the digital edition of the Digital South Asia Library, used with permission via the SARVA project.
Its Pashto spelling was compared with the romanisation throughout, and 591 repairs, most of them read
on the page images, are listed in `corrections.csv`. Plurals, feminines and verb forms that follow a rule
have no row; the audit lists them. Phrases are entry texts. The labels W. and E. are the dialects
`raverty-western` and `raverty-eastern`, and his nine declensions the tags `Pashto-noun-class-1` to
`-9`. The letter in the margin that names a word's origin gives the loan tags, except HI (found in Urdu
as well as in Pashto). 342 words are linked: to the Proto-Iranian roots under which Cheung quotes them, to
the CDIAL entries in which Turner names them as loans, or to a Sanskrit word that Raverty names. Regenerate
with `make ingest SOURCE=20261231-raverty-pashto`. See the
[package notes](data/other/forms/raw_data/raverty_pashto_1867/README.md) and the
[review](source_checklists/20261231-raverty-pashto-review.md).

#### Molesworth's Marathi dictionary (1857)

`data/other/forms/20261231-molesworth-marathi.csv` has 83,349 rows from the 63,787 articles of J. T. Molesworth's
*Dictionary, Maráṭhí and English* (second edition), with other spellings, phrases and the words that are explained
inside another word's article. The text is the digital edition of the Digital South Asia Library, used with
permission via the SARVA project. Every headword and the whole English text were compared with scans of the book,
and the corrections are in tables beside the importer. The Devanagari is transcribed as Turner writes Marathi, with
the short *a* only where it is said and च and ज in the two sounds that Molesworth describes. The complete articles
are entry texts, and `Gloss` has a short meaning. His letters C, R, W and N. D. are the dialects
`molesworth-konkan`, `-rajapur`, `-wari` and `-north-desh`; S, (S), P, A, T and Port. give the loan tags, but H
(Hindustani) does not. 9,263 rows are linked to CDIAL, where Turner has the same Marathi word or, for learned words,
the Sanskrit headword; 3,399 of them are borrowed, because one of the two books says so. 10,907 name the Marathi words
that they are made from. Regenerate with `make ingest SOURCE=20261231-molesworth-marathi`. See the
[package notes](data/other/forms/raw_data/molesworth_marathi_1857/README.md) and the
[review](source_checklists/20261231-molesworth-marathi-review.md).

#### Tulpule and Feldhaus's Old Marathi dictionary (1999)

`data/other/forms/20260810-tulpule-old-marathi.csv` and `20270101-tulpule-old-marathi-rest.csv` have 20,966 rows from
the 19,907 articles of S. G. Tulpule and Anne Feldhaus's *A Dictionary of Old Marathi*: headwords, other spellings and
210 idioms. The first file held the words that an earlier importer could link to Turner; one importer writes both now.
The text is the digital edition of the Digital South Asia Library. Its rights are Anne Feldhaus's, and it is used with
permission via the SARVA project; the quotations are not in the repository. `Form` is the transliteration of the printed
book. The book names a Sanskrit, Prakrit or Kannada word for most headwords. Each was looked up in Turner, and a word
that he lacks in Macdonell's Sanskrit, Steingass's Persian or Kittel's Kannada dictionary: 6,169 words are inherited
from an entry, 3,994 borrowed, nearly all from Sanskrit, 6,327 formed from one word or several, 663 formed from other
words of the book, 908 other spellings of a word, 279 borrowed from words of other sources, and 37 belong to one of
Jambu's own cognate sets; 1,502 have no link. `Link_Source` says whether the book or Claude made a link. The texts that
the book cites give the words their dates. Regenerate with `make ingest SOURCE=20270101-tulpule-old-marathi-rest`. See
the [package notes](data/other/forms/raw_data/tulpule_1999/README.md) and the
[review](source_checklists/20270101-tulpule-old-marathi-rest-review.md).

#### DBIA

`data/dbia/citations.csv` holds every Dravidian citation of Emeneau and Burrow's *Dravidian
Borrowings from Indo-Aryan*, read from a scan of the book: one row for each language of an article, in
a short notation that `data/dbia/parse.py` explains. The importer writes `forms.csv` from it, with a
row for each word. To correct a word or a meaning, edit `citations.csv`, keep its `Source_Key`, and
run the importer. The article texts in `params.csv` still come from older OCR text (`dbia.txt`), and
`parse_audit.csv` records their extraction. The donor of each article is in
`data/dravidian-loan-sets.csv` (see the loan relationships above): the words of a settled set become
loans from that donor, and only a set left open there gets a row in `comparisons.csv`.

#### Munda

`data/other/forms/raw_data/pinnow_munda_1959.py` imports the structured SEAlang index of
Heinz-Jürgen Pinnow's *Versuch einer historischen Lautlehre der Kharia-Sprache* (1959).
The snapshot contains 3,340 stable HTML records across fourteen Munda language labels and uses
semantic fields for source IPA, gloss, language, and database ID; extraction therefore requires
no OCR. Top-level comma alternants produce 4,051 installed rows; the sole record explicitly
marked `MISSING` and one exactly repeated alternant remain audit-only. Historical `Bodo-Gadaba` and `Bondo` labels map to canonical
Gutob and Remo; Asuri, Birhor, and Turi are independently registered languages. The source gives
no locality or dialect field, so no site distinction is invented.

Pinnow's 553 source set labels are preserved on every record. Proto-Munda linkage is deliberately
narrower: this importer attaches a form to a Rau etymon only when Rau's 2019 table prints the same
Pinnow set number. Three numbers that Rau misprints (`V315` for `V314` 'fowl', `V190` for `V189`
'wipe', and `K508`) are corrected in `RAU_CORRECTIONS`. Duplicate Rau cross-references (`V3`,
`V278`) are disambiguated only where the source form or gloss uniquely selects a branch; three
mixed hill/forest alternants remain unlinked. Pinnow's other sets are linked through Stampe's
"Munda Etyma" (below). The
identity profile `conversion/pinnow-munda.txt` preserves the Unicode source transcription in both
display and `Phonemic`. The complete per-variant audit, deterministic 20-record review sample, and
manifest sit beside the importer; `--offline --install` rebuilds from that checked-in audit.

`data/other/forms/raw_data/munda_proto_kherwarian_1968.py` imports the born-digital
SEAlang index of Ram Dayal Munda's *Proto-Kherwarian Phonology* (1968). Its 2,768
semantic HTML records comprise 920 Proto-Kherwarian reconstructions, 923 reconstructed
pre-Mundari forms, and 925 Santali forms; splitting only source-level spaced-tilde
alternants yields 920 parameters and 2,919 form rows without OCR. Proto-Kherwarian and
Pre-Mundari are registered as historical/reconstructed Munda stages without invented
Glottocodes or coordinates.

Reflex alignment requires a shared source locator and gloss. Nine damaged locator
matches are recovered only where the exact gloss selects one reconstruction, and two
further shifted records have uniquely compatible forms and meanings recorded explicitly
in the audit. Five comparison records lack a reconstruction in SEAlang's copy and are
installed without a link; Stampe's "Munda Etyma" (below) has it for four of them. Slash alternatives and optional segments are preserved as printed; the
identity profile `conversion/munda-proto-kherwarian.txt` checks the complete Unicode
inventory. A full audit, deterministic 20-record sample, manifest, and offline rebuild are
checked in beside the importer.

`data/other/forms/raw_data/zide_sora_gorum_1982.py` imports the structured SEAlang
index of Arlene R. K. Zide's *A Reconstruction of Sora-Gorum Morphology* (1982).
The 1,750 records contain 953 Sora and 797 Juray entries in 1,011 stable comparison
groups; top-level comma and semicolon alternants yield 2,057 installed rows without
OCR. Juray is registered independently from Juang using Glottocode `jura1242` and a
quality-C modern Glottolog coordinate.

The indexed view exposes comparison forms but no protoforms. Its 739 two-lect groups
and 272 singletons are therefore preserved in `Cognateset`, while every row remains an
unlinked graph node: neither a Sora–Gorum reconstruction nor Proto-Munda ancestry is
invented. The identity profile `conversion/zide-sora-juray.txt`, complete audit,
deterministic 20-record review sample, manifest, and offline rebuild preserve and test
the source's Unicode transcription and stable identifiers.

`data/other/forms/raw_data/bhattacharya_bonda_1968.py` imports the born-digital
SEAlang index of Sudhibhushan Bhattacharya's *A Bonda Dictionary* (1968). All 2,881
records are accounted for: 2,716 Plains Bondo and 165 Hill Bondo records expand to
3,330 installed form rows, while one exactly repeated alternant is retained audit-only.
Both named varieties are registered as dialects of canonical Remo (`re`); the source
index supplies no locality, so no coordinates are invented.

The importer separates 550 explicit `ETY:` note segments from dictionary commentary without
promoting abbreviated comparisons into unsupported graph ancestry or borrowing edges.
Twenty-seven uniquely recoverable printed `see` references become source-internal
variant links. Eight absent, malformed, or ambiguous targets remain unlinked and
glossless, and one multiple-target reference receives only the targets' shared lexical
definition. Question mark is preserved as a transcription symbol; only three terminal
`(E?)` provenance/query markers are removed from `Form`, retained in the audit, and
tagged `uncertain`. The identity profile `conversion/bhattacharya-bonda.txt`, complete
audit, stratified 20-record review sample, manifest, and offline rebuild preserve these
decisions without OCR.

`data/other/forms/raw_data/bahl_korwa_1962.py` imports the born-digital SEAlang
index of Kali Charan Bahl's unpublished *Korwa Vocabulary* (1962). Of 1,792 stable
source records, one empty row remains audit-only; the 1,791 lexical records yield
1,830 installed Korwa forms after 39 comma-separated alternants are split. The index
labels every record simply Korwa, so forms use canonical `kw` without an invented
dialect or locality.

The full dictionary supersedes 57 hand-entered BAHL excerpts from Rau's Proto-Munda
dataset only where a unique normalized source form also has a compatible meaning.
Those source records retain their Proto-Munda parameter links and exact keyed locators;
the one two-form entry *goej, goeˀ* 'to die' yields two m51-linked variants. Ten Rau
citations whose form is absent or whose dictionary meaning conflicts remain as separate
legacy evidence. Explicit `Cf.`, component, Santali, and Hindi comparisons are preserved
as source etymology prose without new graph edges, while usage/editorial notes remain
notes and six queried records are tagged `uncertain`. The identity profile
`conversion/bahl-korwa.txt`, complete audit, stratified 20-record review sample,
manifest, and offline rebuild preserve these decisions without OCR.

`data/other/forms/raw_data/pinnow_juang_1960.py` imports the born-digital
SEAlang index of Heinz-Jürgen Pinnow's unpublished *Beiträge zur Kenntnis der
Juang-Sprache* (1960). Its 1,658 stable Juang records yield 1,818 installed
forms after comma-separated alternants are split; six exact within-record
repetitions remain audit-only. The source gives no dialect or locality field,
so every form uses canonical Juang (`ju`) without invented site metadata.

Sixty-six keyed records replace legacy PJDW excerpts only after a unique
normalized form and compatible meaning identify the source entry. They yield
72 linked variants; seven absent, conflicting, or source-glossless Rau claims
remain as separate legacy evidence. Hash-prefixed comparisons and explicit
`Cf.` prose are preserved as source etymology commentary, not promoted to new
graph edges. The 185 entries printed with no gloss or only `?` remain
intentionally glossless, while terminal `??` form markers are retained in the
audit, removed from display forms, and tagged `uncertain`. Two terminal Elwin/source
markers move to Notes so their internal commas cannot become false forms. The identity profile,
complete audit, deterministic 20-record review, manifest, and offline rebuild
make the no-OCR import reproducible.

The batch of 2026-12-31 adds the sources below, 53,397 rows in all. Each package in
`data/other/forms/raw_data/` has a README with the edition, licence, exclusions and rebuild
command, an audit with one line for every source record, and a 20-row sample that was compared
with the source. A word that a source lists twice with the same meaning is one row that cites
both places. The importers share `munda_batch_2026/common.py`.

| Package | Source | Languages | Rows |
|---|---|---|---:|
| `munda_lexical_archive_2004` | Donegan and Stampe 2004, *Munda Lexical Archive* | Sora, Korku, Gutob, Juang, Remo | 14,726 |
| `munda_living_2026` | Living Dictionaries, snapshots of 2026-12-31 | Gutob, Gtaʔ, Ho, Sora, Remo, Santali, Korku | 19,454 |
| `peterson_kharia_2009` | Peterson 2009, *A Kharia-English Lexicon* | Kharia | 7,290 |
| `kherwarian_kobayashi_2003` | Kobayashi, Murmu and Osada 2003 | Santali, Mundari, Ho (12 speakers) | 3,517 |
| `orissa_munda_2002` | *Linguistic Survey of India: Orissa*, 2002 | eleven word lists | 2,826 |
| `korku_nagaraja_1999` | Nagaraja 1999, *Korku Language* | Korku | 2,493 |
| `gta_mahapatra_ms` | Mahapatra, manuscript word list (a–ɖ) | Gtaʔ | 1,304 |
| `santali_minegishi_murmu_2001` | Minegishi and Murmu 2001, *Santali Basic Lexicon* | Santali | 1,262 |
| `turi_osada_1991` | Osada 1991, Father Ponette's Turi vocabulary | Turi | 525 |

Campbell's *Santali-English Dictionary* of 1899 (`campbell_santali_1899`) was added later on the same
day with the same code: 24,198 Santali rows from the 19,497 entries on its 707 pages. It was read by
OCR from two scans, and its package has the whole reading as a table beside the list of corrections.
1,783 of its words are linked as borrowed to an entry of Turner's CDIAL. Campbell says nothing of their
origin: these links are Jambu's own, each was read by eye, and the note of each says so.

Bhaduri's *Mundari-English Dictionary* of 1931 (`bhaduri_mundari_1931`) followed, also with the same
code: 6,691 Mundari rows from the 6,140 entries on its 229 pages, which Claude Opus 5.6 read from the page images.
2,162 of its words are linked as borrowed, 1,523 of them to a word of Turner's. Bhaduri compares many
words with Hindi, Bengali or Sanskrit without calling them loans, and again the links are Jambu's own.

The Ho vocabulary in Burrows's *Ho Grammar* of 1915 (`burrows_ho_1915`) is the third book read in this way:
1,904 rows from 1,860 entries on 35 pages. 324 of its words are linked as borrowed, 255 of them to a word of
Turner's. Burrows marks no loans, so these links are Jambu's own too.

Ramamurti's *Sora-English Dictionary* of 1938 (`ramamurti_sora_1938`) is the fourth: 12,378 Sora rows from its
308 pages, and 431 words of Gutob, Gorum and Remo that the author's son had collected and the book compares.
4,118 rows name the words that they are made of. 792 of the others stand under a Munda etymon, and 614 are
linked as borrowed, 353 of them to a word of Turner's and 133 to a Telugu word.

Tickell's *Vocabulary of the Ho language* of 1840 (`tickell_ho_1840`) is the fifth and the oldest: 1,119 rows from
1,140 entries, in an English spelling that `conversion/tickell-ho.txt` turns into Jambu's. 373 of its words stand
under a Munda etymon, and 117 are linked as borrowed, 107 of them to a word of Turner's.

Apart from these loans, a word is linked to an etymon only where a source names the connection, and
`munda_batch_2026/links.tsv` lists every such link with its evidence. 354 records are the very
words that Rau 2019 cites from Peterson, the archive, Campbell, Bhaduri and Ramamurti; they replace the
excerpts that `data/munda/forms.csv` had for them. 126 Turi rows follow Osada's references to Pinnow 1959 and
Munda 1968. The importers link nothing else; the next package does.

The Odisha government's dictionaries of 2018 add 19,767 words of eight Munda languages. They are
[a source of their own](#the-odisha-governments-dictionaries-of-its-tribal-languages-31-december-2026), and so is
[Lasa Majhi's Santali-Odia dictionary](#lasa-majhis-santali-odia-dictionary-2-january-2027) with 19,245 rows.

`data/other/forms/raw_data/munda_etyma_1985/` links Munda words to etyma, whatever source they come
from. It holds David Stampe's "Munda Etyma" (1985), a file that joins the cognate sets of Pinnow 1959
and Munda 1968, and `sets.tsv`, which says what each of its 1,184 sets stands for in Jambu: a
Proto-Munda form of Rau 2019, a Proto-Kherwarian form of Munda 1968, or an entry of
`data/other/params/20261231-munda-etyma.csv`. The file's own words are not installed. `link.py` links
a word when a set cites it: the same language, the same word apart from spelling, and a meaning in
common. A word of a Kherwarian language may also match the word that a set cites from another one.
Similar sound alone never links a word. 15,282 words have their etymon from this, and 232
Proto-Kherwarian entries an older one above them. 157 words of Bhaduri's dictionary and 174 of Burrows's
vocabulary that the program passed over were linked by hand to the same etyma, because the set's word
differs more in spelling or meaning; the note of each names that word. In the books of Ramamurti and Tickell
Claude read every match, so all their links name `claude-opus-5-6` as their source, after the set.

260 of the entries stand for sets without a reconstruction. As in DEDR, a cited word heads such an
entry (from Kharia, where the set has one) and the tag `not-reconstructed` says that it is not a
proto-form. Two more entries are Proto-Kherwarian forms that SEAlang's copy of Munda 1968 lacks. The
links stand in the etymology sidecars of the words' sources, and each cites its set. After a new Munda
source has been built, `link.py` finds its links too; the package README says how.

`data/reconstructions/` holds proto-forms that Jambu proposes itself, for sets that have none and where
Rau's form does not explain the words. `munda.csv` has one row for each, with the languages that follow
the sound laws and those that do not, and `munda-words.csv` the words that would hang on them. A word that
only Sora and Gorum, Gutob and Remo, or Kharia and Juang have gets an entry of that branch (`PSG`, `PGR`,
`PKJ`) in the same two files. Only a form that Aryaman has accepted (column `Decision`) reaches the tables, with the tag
`jambu-reconstruction` and the source `jambu2026munda`. It heads its entry, which shows what the form rests
on, and a published form stays below it as a variant. After a decision, run
`uv run python reconstructions.py install`. See the README there, also for the Dravidian, Burushaski
and Bodo-Garo forms.

- `data/munda/forms.csv`
- `data/munda/params.csv`

#### Others

- `data/others/forms/*.csv`: New lemmata extracted from various sources.
- `data/others/params/*.csv`: New entries.

### Approved Kalkoti donor supplement (2026-09-09)

The 43 donor heads approved in Kalkoti batch 17 are reproducibly emitted by
`data/other/params/raw_data/kalkoti_donors.py` from its source-attributed audit.
They support 68 analyses of 84 existing Kalkoti records in the curated assignment overlay,
including component and derived relations. This is a selected OPED/Platts/Hultman/editorial
supplement, not a complete dictionary import. Reviewed donor transcription is preserved with
NFC only; transmission qualifications, source variants and stable donor IDs remain in the audit.
See `source_checklists/20260909-kalkoti-donors.md` for scope, validation and outstanding global
suite failures. Browser refresh is separate and user-triggered.

### Shina and Brokskat donor-head supplement (2026-09-10)

`data/other/params/raw_data/sh_bro_donors.py` reproducibly emits 87 selected donor
heads and audits 29 reuses of the existing Shinaic supplement and seven words of
Berger's Burushaski dictionary, to which the Shina words lead directly. The checked audit
preserves Degener's exact comparisons, CDIAL's Domaaki weaving donor, selected
Platts/Rekhta senses and two pinned OPED entries. These curated donor heads do
not by themselves decide unresolved borrowing routes. The 838 approved numbered
Shina/Brokskat analyses are saved separately in the etymology overlay. See
`source_checklists/20260910-sh-bro-donors.md` for source scope, transcription,
stable identities, successful donor-specific checks and the qualified global test results.

### Approved Dameli donor supplement (2026-09-10)

`data/other/params/raw_data/dameli_donors.py` reproduces 33 selected donor heads
(18 Pashto, 15 Urdu) from the adjacent source-attributed audit. OPED's archived
XML, Platts, Perder's explicit donor tables and seven existing survey attestations
supply the evidence. A rich self-attestation file preserves available native text
and grammatical tags; an explicit preservation profile prevents double conversion.
Another 22 donor heads are reused, supporting 114 approved overlay rows for 106
Dameli records, including six co-wife compounds. This is selected donor coverage,
not a full dictionary import. Uncertain transmission remains qualified.
See `source_checklists/20260910-dameli-donors.md` for source scope, excluded variants,
stable IDs, audit and validation limits: corrected full build blocked by disk space,
global tests not clean, original survey-page checks outstanding. No browser DB refresh.

### Mewari-reference donor supplement (2026-09-11)

`data/other/params/raw_data/mewari_donors.py` reproduces 13 selected dictionary
heads and audits 9 existing-head reuses. Platts (1884), Monier-Williams (1899),
and one Hindi cabbage cell in the CSTT agriculture glossary supply the lexical
evidence. The adjacent audit preserves native text, original spellings, sense
exclusions, and explicit transcription choices. This follows the curated
parameter-head pattern used for Pashto donors; no new survey attestations or
dialects are fabricated. The authorized overlay adds 94 links for 88 records
from reference `mewari`, including borrowed Sanskrit saptāha. Ambiguous responses
remain unlinked. See `source_checklists/20260911-mewari-donors.md` for validation.

### Mewari regional families (2026-09-11)

`data/other/params/raw_data/mewari_families.py` reproduces seven user-reviewed
regional lexical-family heads from existing Mewari and Marwari records. The
adjacent audit preserves all members and stable IDs; `data/etymologies.csv`
explains each grouping. Batch 008 saves 157 links on 151 records. See
`source_checklists/20260911-mewari-families.md` for scope and data-only validation.
Builds and browser refreshes were excluded by user instruction.

### Mewari batch 009 heads (2026-09-11)

`data/other/params/raw_data/mewari_batch009_heads.py` reproduces three regional
family heads, one Sanskrit donor and one extracted borrowed component. Its
adjacent audit and `source_checklists/20260911-mewari-batch009-heads.md` preserve
provenance and data-only validation. Batch 009 saves 54 links on 44 survey records
and one component node; one survey record remains only partly analysed.
No build or browser refresh was run.


### Nirmaan Mewari dictionary (January 2018)

The new `nirmaan2018mewari` source is prepared in
`data/other/forms/20260911-nirmaan-mewari.csv`: 6,406 articles become 6,535 numbered-sense/
pronunciation rows and 484 source-asserted variant links. It is distinct from the existing
`mewari` survey. `raw_data/nirmaan_mewari.py` extracts pinned PDF font spans without OCR;
its audit retains raw text, IPA, Devanagari, senses and unresolved relations. A dedicated
IPA-to-house profile, Kapasan-area Mewari dialect, bibliography record, regression fixtures
and fresh seeded 20-entry visual audit accompany the source. Twenty-seven articles retain
unresolved variant/compound scope; no new etymologies are inferred. The all-rights-reserved
PDF is not bundled, and no redistribution licence has been established.

The user subsequently authorized a **local database rebuild**. Compilation and browser DB
staging succeeded; all 6,535 dictionary IDs and 484 variant links were verified, with no old
form IDs removed. The compressed artifact is 43.86 MB (cache version 31), and representative
source, entry, variant and dialect views passed browser QA. Broad test-suite exceptions
remain documented in the review; nothing was deployed.
See [the ingestion review](source_checklists/20260911-nirmaan-mewari-review.md) for counts,
transcription decisions, focused validation, pre-existing dialect-test failures, rights status,
unresolved cases and reproducible commands.

### Macalister's dictionary of the dialects of Jaipur State (1898)

`data/other/forms/20261231-macalister-jaipuri.csv` has 1,915 rows from the 1,905 entries of George
Macalister's *Dictionary of the Dialects Spoken in the State of Jeypore*. The text comes from the
Digital South Asia Library's edition, used with permission via the SARVA project. Every headword was
compared with the page images: 91 were mistyped and are corrected, and one is blotted in the print
and held. The dialect labels become 13 registered dialects under Dhundari, Shekhawati, Mewati,
Mewari and Braj, after the *Linguistic Survey of India*. The Devanagari spelling is kept in
`Native`; `Form` leaves out the inherent vowels that are not spoken. The source gives no
etymologies. 149 rows were linked to a CDIAL entry by hand, eight of them as loans, and the audit
lists the candidates that were not accepted. Regenerate with
`make ingest SOURCE=20261231-macalister-jaipuri`. The
[package notes](data/other/forms/raw_data/macalister_jaipuri_1898/README.md) describe the
corrections, the spelling rule, the links and the reviews.

## Seligmann and Seligmann's Vedda vocabulary (1911)

`data/other/forms/20260911-seligmann-vedda.csv` installs 502 lexical forms from all
185 numbered articles on pp. 424–450 of *The Veddas* (Cambridge, 1911), including
numbered subsenses and explicit supplementary attestations. The source package
`data/other/forms/raw_data/seligmann_vedda_1911/` pins the scan hash, preserves the
original page OCR, and stores an image-checked transcription. Reproduce a preview
with `python3 data/other/forms/raw_data/seligmann_vedda.py`; add `--install` to write
the canonical CSV and per-form JSONL audit, or `--sample 19110911` for the seeded
audit. This needs no network or PDF download once the checked package is present.

The dedicated sound profile preserves the source's broad field transcription,
including its occasional diacritics; there is no independent IPA or native-script
field. Vedda is registered separately (`vedd1240`, existing `Other` clade), with
11 source-locality dialects. Historical coordinates remain blank. The consultant
Wannaku of Uniche remains provenance. Forty-four forms carry an unresolved `T.`
label (the abbreviation key says Tamil, while locality lists also use `Tk.` for
Tamankaduwa); these are not silently remapped. One source-questioned spelling and
one disputed bee identification also carry typed uncertainty in the audit. The
comparative etymological commentary is preserved in the raw evidence, and the
importer makes no ancestry or borrowing assertions; 406 words lead to a Sinhala word, or
to the same Vedda word in another list, through the etymology file. Comparative-language
forms, narrative chapters, songs and the following Kaele-base appendix are outside
scope. See `source_checklists/20260911-seligmann-vedda-review.md` for validation.

## Two more word lists of isolates (Nihali and Vedda)

`data/other/forms/raw_data/isolates_2026/import_source.py` installs two lists from tables that were checked
against the page images: Mohan's *Nihali Dictionary* (2018, 897 words of Jamod) and the lexicon of de Silva's
*Vedda Language of Ceylon* (1972, 514 words). The
[package notes](data/other/forms/raw_data/isolates_2026/README.md) say what is in and how it was read.

## Parker's words of the Vedda and of Sinhalese hunters (1909)

`data/other/forms/raw_data/parker_ceylon_1909/import_source.py` installs the word table of Henry Parker's *Ancient
Ceylon*: 236 Vedda words, and 159 of the Kǣlē-bāsa or ‘jungle language’, in which Sinhalese hunters avoid the usual names
of animals (Sinhala, dialect `Kaele-basa`). 328 lead to a Sinhala word or to a Vedda word of another list. The
[package notes](data/other/forms/raw_data/parker_ceylon_1909/README.md) say how it was read and linked.

## Biddulph's Burushaski of Nager (1880)

`data/other/forms/raw_data/biddulph_nager_1880/import_source.py` installs 748 words from the Burushaski appendix of John
Biddulph's *Tribes of the Hindoo Koosh*, one of the oldest lists of the language. 661 lead to a word of Berger's, 58 to
another word of the list and 23 to Shina, Urdu or Persian. The [package notes](data/other/forms/raw_data/biddulph_nager_1880/README.md)
explain the English spelling (*u* is *a*, *oo* is *ū*) and the genders.

`data/other/forms/raw_data/biddulph_hindukush_1880/` installs the book's nine other vocabularies, 3,944 words of Shina (Gilgit),
Chilisso, Torwali, Kalami, Gowro, Gawar-Bati, Khowar, Kati and Yidgha. 3,437 have an origin or belong to another word of
their list: 1,893 lead to Turner's entries, 5 to Jambu's own sets, 189 to old Iranian or Nuristani forms and 533 to the
Persian, Arabic, Pashto or other word that they were borrowed from. The [package notes](data/other/forms/raw_data/biddulph_hindukush_1880/README.md) say what
*kh*, *gh* and *lh* stand for in each language.

## Hayward's words of Hunza–Nager, Yasin, Gilgit, Chitral, Wakhan and Shughnan (1871)

`data/other/forms/raw_data/hayward_1871/import_source.py` installs the word table in George W. Hayward's letters from Gilgit
and Yasin: 611 words of Burushaski in two columns, 337 of Shina, 274 of Khowar, and 89 each of Wakhi and Shughni. 1,320 of
the 1,400 have an origin or belong to another word: 541 of the Burushaski ones lead to words of Berger's and other newer
dictionaries, 345 words to Turner's entries, 63 to old Iranian forms and 170 to the Persian, Shina or other word that they
were borrowed from. The [package notes](data/other/forms/raw_data/hayward_1871/README.md) explain the spelling and say why
the two Burushaski columns do not tell the dialects apart.

## Lorimer's Burushaski of Yasin (1962)

`data/other/forms/raw_data/lorimer_yasin_1962/import_source.py` installs D. L. R. Lorimer's *Werchikwar–English Vocabulary*,
the largest source for the dialect of Yasin: 3,224 words and 441 further forms, typed from the page images and read a second
time against the book's English index. 1,923 are the same word as one of Berger's, 249 are formed from one, and 599 lead to a
Khowar, Persian or other foreign word. The [package notes](data/other/forms/raw_data/lorimer_yasin_1962/README.md) explain the
letters, the speakers and what “Cp. Kho.” means for a loan.

## Zarubin's Burushaski of Yasin (1927)

`data/other/forms/raw_data/zarubin_yasin_1927/import_source.py` installs the vocabulary of I. I. Zarubin's sketch of this dialect,
written down in 1915, twenty years before Lorimer's: 615 words and 30 further forms, typed from the page images, with the meanings
translated from Russian. 559 lead to a word of Berger's or Lorimer's and 24 to a Persian, Khowar or Pashto one. The
[package notes](data/other/forms/raw_data/zarubin_yasin_1927/README.md) explain the letters.

## Munshi's Burushaski of Srinagar (2019, 2006)

`data/other/forms/raw_data/munshi_srinagar_2019/import_source.py` installs 869 words of the Burushaski that some 300
people speak in Srinagar, from the examples, tables and texts of Sadaf Munshi's grammar (2019) and the loanwords in the
dissertation of 2006. 593 lead to a word of Berger's, 4 to one of Lorimer's, 111 to another word of the list, and 125 are loans from Urdu, English, Kashmiri
and Shina. Both works reserve all rights, so only facts about the words are in, without sentences; the
[package notes](data/other/forms/raw_data/munshi_srinagar_2019/README.md) say what is left out.

## Sunny's Burushaski of Yasin (2023)

`data/other/forms/raw_data/sunny_yasin_2023/import_source.py` installs the published part of Quwat K. Sunny's
lexicon, the letter B: 683 words of Yasin, typed from the page images. 221 lead to a word of Berger's, 25 to one of
Lorimer's, 258 to another word of the book, and 80 are loans, mostly from Khowar. The book reserves all rights, so only facts about the
words are in, without examples; the
[package notes](data/other/forms/raw_data/sunny_yasin_2023/README.md) say how it was read.

## Kusunda

Five sources give 2,573 Kusunda words: Watters's *Notes on Kusunda Grammar* (2006, 1,387 forms), Aaley's *Kusunda
Gipan* (2021, 161), the 250 meanings that Aaley and Bodt (2020) asked of two speakers (451), and two older lists,
Hodgson's table of 1857 (250), the first record of the language, and a list of the Rosetta Project (324). The common forms
that Aaley and Bodt reconstruct from the two speakers are 203 entries of Proto-Kusunda. The reviewed table
[`kusunda_links_2026/links.csv`](data/other/forms/raw_data/kusunda_links_2026/README.md) leads the words of the
other sources to these entries, to the parts of compounds, or to the Nepali words that Kusunda has borrowed.


### Western dialect survey vocabularies (2026-09-11)

Added the Davar/Dungar columns of *Linguistic Survey of India: Dadra and Nagar
Haveli* (2003), plus Ghatage's *Konkani of South Kanara* (1963) and *Kudali* (1965).
The three rich CSVs contain 816, 1,389, and 1,902 forms respectively, all unlinked
lexical attestations. Davar uses Bhili; Dungar introduces canonical Dungar Varli;
the Ghatage varieties use existing Konkani/Marathi with named dialect tags.
Source-defined homographs and every page/item locator survive through stable keys.

Varli was manually transcribed from eight comparative tables; comparison columns
and blank targets are explicitly audited. Ghatage uses pinned, deskewed 300-DPI
OCR with `ocr-review uncertain` on every unreviewed form; 50 Konkani and 133 Kudali
unresolved/nonlexical candidates remain audit-only. These are not fully proofread
transcriptions. Image audits and corrections are recorded separately from the
parser's zero-error structural sample. See
[`source_checklists/20260911-western-surveys-review.md`](source_checklists/20260911-western-surveys-review.md)
and [`ghatage_western/README.md`](data/other/forms/raw_data/ghatage_western/README.md)
for reproduction, reference/licence provenance, transcription decisions, and
outstanding OCR review. The browser database is refreshed only on request.

### Kharia Living Dictionary (2026-09-11)

`20260911-kharia-living.csv` imports all 452 upstream entries from the public
2026-08-20 Living Dictionaries SQLite snapshot, yielding 521 sense/variant rows.
`raw_data/kharia_living.py` pins the SQLite hash and emits a complete per-entry
audit, preserving upstream entry/sense IDs, native spelling, phonetic forms,
multilingual glosses and dialect evidence. Reuse permission was confirmed by the
user. This is distinct from Peterson's 2009 lexicon. Dhelki/Dudh labels map to
registered dialects beneath `kh`; unknown dialect coordinates remain blank.
The preservation profile retains source breves/glottalization rather than
inventing a phonological interpretation. Six entries lack pronunciation and
remain marked native-script attestations. Printed phonetic alternatives produce
68 variant links; no ancestry is inferred. See the source checklist review for
coverage, exclusions, audit decisions and validation status.

### Kholosi from seven sources (31 December 2026)

`data/other/forms/20220913-kholosi.csv` has one row for each word of Kholosi, the Indo-Aryan language of two villages in
southern Iran: 657 words with 183 variants, and 217 Persian, Larestani, Arabic, English, Balochi and Turkish words
that they were borrowed from. It replaces 1,135 rows that held each line of the *Kholosi Dictionary* and its fieldwork
files as a word, and adds the *Kholosi Living Dictionary*, Nourzaei's glossed stories and her chapter of 2024, the words quoted from
Anonby and Mohebbi Bahmani's first description, Arora's numerals in Chan's collection and the article in the
*Encyclopædia Iranica*. Sentences are examples under the words they show, and the old addresses redirect. 560 of the
words have an origin; `Origin_By` in `words.csv` says whether the dictionary names it or Claude proposes it.
Regenerate with `make ingest SOURCE=20220913-kholosi`. See the
[package notes](data/other/forms/raw_data/kholosi_2026/README.md).

### Nine sources on the languages of Sindh and Kutch (31 December 2026)

These lists were added to compare Kholosi with its possible relatives, 8,808 rows in all. Each package in
`data/other/forms/raw_data/` has a README with the edition, the licence, what was left out and the rebuild
command, an audit with one line for every source record, and a 20-row sample that was compared with the print.
All but the Memoni dictionary were typed from page images. The importers share
`sindh_batch_2026/sindh_sources.py`.

| Package | Source | Languages | Rows |
|---|---|---|---:|
| `neela_halai_1977` | Neela 1977, thesis on the speech of the Halai Bhatia | Kachchhi of Jamnagar | 2,807 |
| `grainger_sind_1980` | Grainger and Grainger 1980, survey of the languages of Sindh | Sindhi, Siraiki, Dhatki, Marwari, Gujarati, Kachi, Parkari and Wadiyara Koli, Odki, Bagri, Vaghri, Sansi, Balochi, Brahui | 2,350 |
| `rohra_kachi_1966` | Rohra 1966, *Descriptive analysis of Kachi* | Kachchhi of Mandvi | 1,414 |
| `grierson_sindhi_1919` | *Linguistic Survey of India* VIII.1 | Lasi, Sindhi (with Lari), Kachchhi, Khetrani | 1,243 |
| `memoni_living_2026` | *Memoni Living Dictionary*, snapshot of 2026-12-31 | Memoni | 486 |
| `grierson_odki_1922` | *Linguistic Survey of India* XI | Odki of Kutch | 236 |
| `baloch_jatki_1990` | Baloch 1990, *History of the Sindhi language and literature* | Jatki of Sindh | 131 |
| `amin_lasi_2021` | Amin and Ali 2021 | Lasi | 107 |
| `jahdhami_oman_2017` | Al Jahdhami 2017, the words that `20220913-zadjali.csv` lacks | Zadjali | 34 |

The sources give no origins. `links.csv` in each package holds those assigned here, each with the word of
Turner's *Comparative Dictionary* that shows it: 5,839 words are inherited and 1,678 are loans, mostly from
Sanskrit, Persian, Arabic and Gujarati. 1,168 words have no origin yet. The importers write the links into the rows, so a
correction belongs in `links.csv`, not in a sidecar. See the
[review](source_checklists/20261231-sindh-batch.md) for the method, the checks and what is open.

### The IAL Trust's word lists, and origins for the Wadiyari list (1 January 2027)

`ial_swadesh_2026` holds the *Swadesh Word List* of the IAL Trust in Karachi: 207 everyday meanings in Aer, Dhatki, Odki,
Sindhi, Siraiki, Punjabi, Southern Balochi, Kachi, Parkari and Tharadari Koli and two kinds of Marwari, 2,820 rows. Aer is
new in Jambu. The page gives each word in its own script and in phonetic letters, by two hands, so each checks the other;
`readings.tsv` lists the 413 cells that are not read straight from it. 2,056 words are inherited, 400 are loans and 326 have
no origin yet.

Zubair's list of Wadiyara Koli (2016; 1,650 meanings, three speakers) has been in Jambu since 2023, and 146 of its rows had an
origin. `raw_data/wadiyara_origins.csv` now holds the word class and the origin of each word: of 2,639 rows 1,296 are
inherited and 387 are loans. Words of one spelling but different origin, such as *ɓīz* 'seed' and *ɓīz* 'new moon', are
now words of their own. In both files the origins are read from a table by the importer, so a correction belongs there and
not in a sidecar; only the 57 older links of the Wadiyari sidecar stay where they were. See the
[review](source_checklists/20270101-sindh-second-batch.md).

### Three books on the dialects of Sindhi (1 January 2027)

All three are by the Sindhi Language Authority, and explain in Sindhi what people of one part of Sindh say.

| Package | Source | Records | Rows | Inherited | Loans |
|---|---|---:|---:|---:|---:|
| `junejo_prem_thar_1994` | Junejo and Prem 1994, *Thar jī Bolī*, the speech of Thar: Dhatki, with Thari, Sodhki, Parkari, Marwari, Gujarati and Sindhi beside it | 1,425 | 1,404 | 979 | 142 |
| `raknai_river_2007` | Raknai 2007, the words of the boatmen and fishermen of the Indus: boats and their parts, nets, winds, crops, cattle, fish | 818 | 849 | 300 | 55 |
| `junejo_lari_dictionary_2008` | the dictionary of Lari, the speech of the south, in Junejo's *Lāṛī aĩ Kachchhī* (2008) | 647 | 653 | 155 | 26 |

The words of Raknai come from the Authority's typed edition (library.sindhila.org), those of Thar from page images and
those of Lari from both. `words.tsv` in each package has the spelling, a reading in Latin letters and a short English meaning; the
Sindhi explanations stay out. Short vowels that neither the book nor a dictionary shows are a guess, and the note of the
word says so. `left-out.tsv` lists the words that are not in, with the reason.

The 16th column of these files, `Link_Source`, names the works that support an origin and the version of Claude that worked
it out. It is empty for a loan whose source word Jambu does not have, because there is no link then. The sources of the two
sections above came in without that column. 89 of their origins were added or corrected later; the rows of those that link
to an entry have it, and `raw_data/sindh_batch_2026/later-links.csv` lists all of them with what stood there before. See the
[review](source_checklists/20270101-sindhi-dialect-books.md).

### Four gazetteers of Balochistan (2 January 2027)

The *Baluchistan District Gazetteers* of 1907 list what farmers, herdsmen and revenue officers called their tools, crops, soils
and dues. `balochistan_gazetteers_1907` holds 2,703 of these words from the volumes on Las Bela, Kachhi, Sibi and Loralai: Lasi
(421), Jatki (592 of the Siraiki kind and 122 of the Sindhi kind), Khetrani (263), the Pashto of eleven places (1,053), Waneci
(61), Brahui (180) and Balochi (11). Besides the *Linguistic Survey of India*, hardly any source of that age has words of Lasi,
Khetrani or Waneci.

The words were typed from page images. The spelling is that of the offices of the time: many marks of long vowels are missing,
and *ṭ*, *ḍ*, *ṛ* are not told from *t*, *d*, *r*. The package notes say how *kh* and *gh* are read.

The books give no origins. Those assigned here are in `links.csv` and `loans.csv`, each with the word that shows it: 800 words
are inherited, 699 are loans, 121 are forms of another word or made from one, and 1,083, half of them Pashto, have no origin yet.
See the [package notes](data/other/forms/raw_data/balochistan_gazetteers_1907/README.md) and the
[review](source_checklists/20270102-balochistan-gazetteers-review.md).

### Thalho's dictionary of Gadap near Karachi (2 January 2027)

`thalho_gadap_2018` is *Gaḍāp jā Gul* (2018), a dictionary in Sindhi of what people say in Gadap, the hill country
north-east of Karachi. Speakers of Jadgali, Balochi and several kinds of Sindhi live there side by side, and the book says
who uses a word. It was added for the comparison with Kholosi, because little has been printed on Jadgali: 228 of its 992
rows are Jadgali (Zadjali in Jambu), 395 Sindhi, 341 Balochi and 28 Lasi.

Like the five books below it was typed from page images, read twice, and holds words and meanings only. The headwords of every
page were counted in its image as well, which showed 15 pages that both readings had passed over.

The book names an origin only for 21 words, which it calls Balochi. 374 words are inherited, 288 are loans, mostly from Persian
and Arabic, and 236 have no origin yet. `links.csv` names the entry of Jambu that a word goes back to, and `loans.csv` the word
of another source, such as Steingass's Persian dictionary, that it was borrowed from. A correction belongs there, not in a
sidecar. See the [package notes](data/other/forms/raw_data/thalho_gadap_2018/README.md) and the
[review](source_checklists/20270102-thalho-gadap-review.md).

### Five books in Sindhi on the speech of Sindh and Balochistan (1 January 2027)

These books describe Jatki, the Sindhi of Sibi and ten neighbouring varieties, and the words of Sindh's coast, in
Sindhi. They were added for the same comparison with Kholosi, 6,651 rows in all. Four were typed from page images and
read twice; the thesis of 2012 is typed text. Words and meanings only, because the books are in copyright. The importers
share `sindhi_books_2027/sindhi_books.py`.

| Package | Source | Languages | Rows |
|---|---|---|---:|
| `thalho_coast_2014` | Thalho 2014, *Akhar Paṭī* | Sindhi of the coast, Jatki, Kachchhi | 2,417 |
| `brohi_sibi_1992` | Brohi 1992, *Sibī jī Bolī* | Sindhi (Firaki, Jaghdali and others), Dhatki, Lasi, Kachchhi, Khetrani, Zadjali (the Jadgali of Makran), Memoni | 1,813 |
| `baloch_jatki_2003` | Baloch and Mirjat 2003, *Jatkī Bolī* | Jatki of Sindh | 1,399 |
| `brohi_balochistan_2012` | Brohi 2012, *Study of Sindhi Language and Literature in Balochistan* | Sindhi, Dhatki, Lasi, Kachchhi, Khetrani, Zadjali: twelve varieties side by side | 708 |
| `junejo_lari_2008` | Junejo 2008, *Lāṛī aĩ Kachchhī* | Kachchhi, Sindhi (Lari, Utradi, Vicholi), Lasi, Dhatki | 314 |

The books give no origins. `links.csv` in each package holds those assigned here, each with the word of Turner's
*Comparative Dictionary* that shows it, and `loans.csv` the loans whose source word is a word of another source, mostly of
Steingass's Persian dictionary. 3,659 words are inherited, 849 are loans, mostly from Arabic, Persian and Balochi, and 1,755
have no origin yet. The source files name `claude-opus-5-6` for each link, beside the work that supports it. A correction
belongs in those two tables, not in a sidecar. Three of the packages have a `grammar.md` with the sounds and the
forms. See the [review](source_checklists/20270101-sindhi-books.md) for the method, the checks and what is open.

### Thalho's dictionary of Lari (2 January 2027)

`thalho_lari_2019` holds Mansoor Thalho's *Lāṛī Lafẓan jī Motyan Mālhā* (2019), which explains in Sindhi what fishermen,
herdsmen, peasants and women at home say in Lar, the south of Sindh: 1,068 rows, 434 inherited and 194 loans. 18 of them are
words of the Jats of the coast (`jatki_sindh`). Their speech is the closest to Kholosi found so far, and the pronouns in
the example sentences are in for that reason. The words were typed from page images, without the explanations; the files
are like those of Junejo's dictionary of Lari. See the [review](source_checklists/20270101-thalho-lari-review.md).

### Two books on northern Sindhi, and words of Dhatki, Marwari and Jadgali (2 January 2027)

Two books of the Sindhi Language Authority, written in Sindhi, set the speech of the north against the standard, and four
articles in Sindhi have words of its neighbours:

| Package | Source | Rows |
|---|---|---:|
| `prem_utradi_1995` | Prem 1995, *Utrādī Bolī*, on the north from Khairpur to Jacobabad | 616 |
| `memon_shikarpur_1993` | Memon Abdul Majid Sindhi 1993, *Śikārpur jī Bolī*, on the town of Shikarpur | 409 |
| `meghwar_dhatki_2022` | Meghwar 2022, “Comparative Study of Sindhi, Dhatki …”, in *Sindhi Boli* 15 no. 2 | 262 |
| `meghwar_dhatki_2008` | Meghwar 2008, on the Dhatki language, in *Sindhi Boli*, September 2008 | 77 |
| `piyasi_thar_1995` | Piyasi 1995, 54 sentences in Dhatki, Marwari and Parkari, in *Sindhī Bolī* | 281 |
| `allana_gujar_2001` | Allana 2001, nine sentences in Jatki, Kohistani of Sindh, Lasi and Jadgali, in *Mihrāṇ* | 115 |

The books have a glossary and tables of pronouns, verb forms and sounds. They also name words of Lar, Kachchhi, Siraiki,
Balochi and Brahui, which are in under those languages. The north says *puṭr* 'son' and *ḍrāhaṇ* 'to demolish' where
standard Sindhi has lost the *r*, and *vīndum* 'I shall go' with *-m* for *-s*. 553 rows are inherited and 187 are loans.
Both books were typed from page images; some 80 words stand in both glossaries, so each helped to read the other. Their
importers and those of the four older books typed in the same way share `sindh_batch_2026/typed_book.py`.

The article of 2022 repeats much of Junejo and Prem's book on Thar (`junejo_prem_thar_1994`) and corrects 80 Dhatki words
of its list of two hundred meanings; the corrections and the new words are in, the repeated ones are not. The article of
2008, which has verb forms and sentences, is in with what that of 2022 lacks. Piyasi's sentences and Allana's nine have one
row for each word and variety, with the sentence in its note: *mẽ mānī kʰāī̃ so* 'I eat bread' in Jadgali, *tamī cevī pīṛ
se* 'what illness do you have?' in Parkari. 590 of these 735 rows are inherited and 81 are loans. See the
[review](source_checklists/20270102-northern-sindhi-books.md).

### Approved Malvi, Nimadi and Bagheli etymologies (2026-09-11)

All 757 reviewed proposals are saved in the etymology overlay: 3,777 links on
3,731 survey records. At the user's direction, 223 Perso-Arabic loan links
are nested under Persian/Arabic etymological heads with transmission left
unspecified. A nine-head dictionary supplement resolves the missing heads;
`data/other/params/raw_data/central_surveys_donors.py` reproduces its dated
CSV from the adjacent audit. Existing Hindi heads remain unchanged.
The isolated complete compilation preserves all approved records and links;
validation exceptions and the unaccepted held records are documented in
[the acceptance report](curation/etymology-lab/central-surveys-20260911/ACCEPTED.md)
and [source checklist](source_checklists/20260911-central-surveys-donors.md).
The subsequent user-requested shared CLDF/browser rebuild is staged locally as cache version 32. See [rebuild results](curation/etymology-lab/central-surveys-20260911/DB-REBUILD.md).

### SDML online lexical survey

The 2026-09-11 SDML snapshot adds 47,317 Marathi attestations across 269 populated
village sites (271 source rows) and 73 lexical columns. The importer is
`data/other/forms/raw_data/sdml.py`; its pinned CC BY-SA 4.0 export, audit, frequencies,
transcription policy and exclusions are in `data/other/forms/raw_data/sdml_2026/`.
All responses remain unetymologised. There are 33 excluded ambiguous tokens and 37
retained unusual-source-symbol forms flagged for review. See the source review for
build and test results.

### Bajjika and comparative Dravidian datasets (2026-09-11)

`data/other/forms/raw_data/ia_dravidian.py` imports the pinned Bajjika survey
(Regmi et al. 2014), Lindgren et al.'s Zenodo TSV (2023), and DravLex CLDF.
The installed files are `20260911-bajjika.csv` (1,208 alternatives from 1,050
site/concept cells), `20260911-lindgren.csv` (3,754 additional records), and
`20260911-dravlex.csv` (2,127 records). All 2,127 DravLex records republished by
Lindgren retain the second publication's IDs and citations without becoming
independent observations. Complete raw records, language mapping, hashes and
per-record audits are in `raw_data/ia_dravidian_2026/`.
Bajjika is extracted from positioned PDF tables without OCR; the Dravidian
sources retain original transcription and segmented IPA separately. Source
cognate sets and loan labels are preserved without guessed etymological parents.
See `source_checklists/20260911-ia-dravidian-review.md` for scope and validation.

### Telugu dialect dictionary of farming (*Māṇḍalika Vṛttipadakōśam* 1, 1974)

`data/other/forms/20261231-krishnamurti-vpk-agriculture.csv` has 12,171 rows from the 9,421 entries of
Bhadriraju Krishnamurti's dialect dictionary of Telugu farming words, which DEDR quotes as VPK. Each word
is tagged with the villages where it was heard in 1958 and 1959; the 121 survey points are new dialects in
`cldf/dialects.csv`. The text was read from two scans on archive.org with a Telugu recogniser trained on the
book, and checked against its index and the page images. The meanings are short English translations of the
Telugu definitions, made for Jambu. The book is in copyright, so the definitions and the page images are not
in this repository. 970 words are linked to DEDR and DBIA entries that were chosen by hand, 333 loans to their
donor, mostly in Turner's and Platts's dictionaries, and 2,852 compounds to the words they are made of. The sixteenth
column of each row names who made its link. Four pages are missing from both scans. Regenerate with
`make ingest SOURCE=20261231-krishnamurti-vpk-agriculture`. The
[package notes](data/other/forms/raw_data/vpk_agriculture_1974/README.md) describe the reading, the villages
and the links, and the [review record](source_checklists/20261231-krishnamurti-vpk-agriculture-review.md) has
the build and the checks.

### Telugu dialect dictionary of fishing (*Māṇḍalika Vṛttipadakōśam* 3, 1991)

`data/other/forms/20270101-donappa-vpk-fisheries.csv` has 12,308 rows from the 10,313 entries of Thoomati
Donappa's dialect dictionary of Telugu fishing words, the third volume of the same series: fishes, nets, traps, boats,
wind and tide. Each word is tagged with the fishing villages where it was heard; 122 of the 131 are new dialects. The
text was read twice from the only scan on archive.org and checked against the page images. Twelve columns of the scan
are cut off at an edge, and six headwords are lost. 4,337 compounds lead to the words they are made of, 934 words are
linked to DEDR and DBIA entries that were chosen by hand, and 314 loans to their donor, mostly in Turner's dictionary.
40 more words are loans from Tamil, most of them in villages at the Tamil border. As with the volume on farming, the
Telugu definitions and the page images are not in this repository. Regenerate with `make ingest
SOURCE=20270101-donappa-vpk-fisheries`. The [package notes](data/other/forms/raw_data/vpk_fisheries_1991/README.md)
describe the reading, the compounds and the links, and the [review
record](source_checklists/20270101-donappa-vpk-fisheries-review.md) has the build and the checks.

### Telugu dialect dictionary of the arts and handicrafts (*Māṇḍalika Vṛttipadakōśam* 15, 1997)

`data/other/forms/20270101-radhakrishna-vpk-arts.csv` has 6,599 rows from the 6,334 entries of Budaraju
Radhakrishna's dialect dictionary of arts and handicrafts, volume 15 of the same series: sculpture, painting, music,
drama, leather puppets, lace, and toys of wood, metal and clay. Each word is tagged with the places where it was heard
from 1982 to 1984; 47 of the 70 are new dialects. The text was read twice from the only scan on archive.org and
checked against the page images. Pages 61 and 71 are missing from the scan, and 16 headwords of page 33 are cut off.
3,133 compounds lead to the words they are made of, 1,187 words are linked to DEDR and DBIA entries that were chosen
by hand, and 836 loans to their donor, mostly in Turner's and Platts's dictionaries. 1,120 rows name the English,
Hindustani or Sanskrit word that they come from or contain. The Telugu definitions and the page images are not in this
repository. Regenerate with `make ingest SOURCE=20270101-radhakrishna-vpk-arts`. The [package
notes](data/other/forms/raw_data/vpk_arts_1997/README.md) describe the reading, the compounds and the links, and the
[review record](source_checklists/20270101-radhakrishna-vpk-arts-review.md) has the build and the checks.

### Telugu dialect dictionary of basket-making (*Māṇḍalika Vṛttipadakōśam* 6, 1992)

`data/other/forms/20270102-dakshinamurthi-vpk-baskets.csv` has 7,822 rows from the 5,956 entries of Poranki
Dakshinamurthi's dialect dictionary of basket-making and related crafts, another volume of the same series: bamboo and
how it is split, baskets, winnowing fans, sieves, screens, cots and mats, and work with date-palm leaves, sedge,
palmyra leaves, coir and cane. The book prints no volume number; the Library of Congress counts it as the sixth. Each
word is tagged with the places where it was heard; 34 of the 73 are new dialects. The text was read twice from the
only scan on archive.org and checked against the page images. Five headwords are too faded to read. 3,542 compounds
lead to the words they are made of, 1,049 words are linked to DEDR and DBIA entries that were chosen by hand, and 261
loans to their donor, mostly in Turner's and Platts's dictionaries. The sixteenth column of each row names who made
its link. The Telugu definitions and the page images are not in this repository. Regenerate with `make ingest
SOURCE=20270102-dakshinamurthi-vpk-baskets`. The [package notes](data/other/forms/raw_data/vpk_baskets_1992/README.md)
describe the reading, the compounds and the links, and the [review
record](source_checklists/20270102-dakshinamurthi-vpk-baskets-review.md) has the build and the checks.

### Census comparative lexicons, Danuwar and archived Tharu (2026-09-11)

`data/other/forms/raw_data/census_nepal.py --output /tmp/census-proposal --install`
reproduces six survey imports from the pinned `census_nepal_2026/` source cells.
With the original hashed downloads cached, `--extract` reconstructs PDF tables and
the Tharu XLSX using the bundled OOXML reader. The Census PDFs require structural
normalization; 148 image-containing cells have manually restored transcriptions.

The batch adds 20,403 records from Tamil Nadu, Uttar Pradesh, Bihar, three regional
Nepali lists, five Danuwar sites and eight Tharu lists. It reuses 761 exact existing
Kochila readings with supplemental citations. Source-local IDs, full per-cell
audits, exclusions, provisional dialect mappings and transcription uncertainties
are retained. The Census tables contain published gloss inconsistencies and some
unresolved word-wrap boundaries; affected records are explicitly review-flagged.
See `source_checklists/20260911-census-nepal-review.md` for scope and validation.

Since 1 January 2027 `raw_data/census_displaced.csv` names 1,109 cells of eight volumes of this group and the next whose
words stand on the line of another meaning, each with the meaning that it belongs to, read beside the other columns and
the other words of its own column. The Himachal Pradesh lists of Bhateali, Bilaspuri and Gaddi run one to three lines late
or early in their second half, and the Paniya words of Tamil Nadu follow the English alphabet where the table does not. The
questionnaire exists in two versions: Awadhi, Khariboli, Pratapgarhi and Rathodi in Uttar Pradesh and Maliyad in Tamil Nadu
answer the older one where the table prints the later ("to vomit" under "visit"). And single questions were misheard
("weep" for "wipe"). These words keep a note of the meaning printed on their line.

### Additional Census and Nepal surveys (2026-09-11)

`data/other/forms/raw_data/more_surveys.py` ingests the Indo-Aryan/Dravidian comparative
columns of LSI Jharkhand, Himachal Pradesh, Rajasthan I and West Bengal I, plus Mahato's
five-site Kisan survey: 18,318 raw installed readings from 17,092 target cells. Cached
positioned PDF cells, hashes, explicit readings, language maps and per-record audits live
in `data/other/forms/raw_data/more_surveys_2026/`. Mixed ASCII/IPA transcription uses
`conversion/more-ascii.txt` and `conversion/more-ipa.txt`; ambiguities are flagged.
The public Bote and Rajbanshi–Tajpuriya PDFs lack their wordlist appendices, and the Darai
PDF reproduces the already-ingested Danuwar appendix. These three are excluded with evidence,
not falsely represented as ingested. See `source_checklists/20260911-more-surveys-review.md`
for source coverage, omissions, editorial decisions and validation status.


### Rai and Kuegler's Danuwar vocabulary (1 January 2027)

`data/other/forms/raw_data/rai_kuegler_1975/import_source.py --install` writes SIL's vocabulary of
Danuwar from Makwanpur (Kirtipur 1975): 2,805 rows from 1,959 numbered entries. The book gives each
word twice, in Devanagari and in an English index in Roman letters; the two were compared entry by
entry, and the 81 differences are in `spellings.csv`. `links.csv` holds the origins, 1,369 inherited
words, 275 loans and 799 words and phrases made of others, each with the version of Claude that
found it. The loans follow the remarks in Turner's Nepali dictionary. Eighteen Hindi and Urdu source words that neither Turner nor an older
source of Jambu has are in `data/other/params/20270101-nepal-loan-donors.csv`. The book itself warns
that many words came through the Nepali words of the questionnaire.

### Gustafsson's Adivasi Oriya dictionary (1 January 2027)

`data/other/forms/raw_data/gustafsson_1989/import_source.py --install` writes the dictionary of the
Oriya of Araku Valley (CIIL and SIL, Mysore 1989): 9,315 words and phrases. The book prints each
headword in Telugu script and in Roman letters, so the scan was read twice and the two readings were
compared; the page image decided 942 differences. The 91 corrections that the book's own errata make
are in `errata.csv`. Ten pages are missing from the only scan, and 170 words that belong there come
from the English index. `links.csv` holds the origins: 1,386 inherited words, 1,633 loans, among them
633 from Telugu by the words of Gwynn's dictionary, and 5,002 words and phrases made of others, each
with the version of Claude that found it. 120 source words, nearly all English, are in
`data/other/params/20270101-adivasi-odia-loan-donors.csv`.

### SIL's word lists of thirteen languages of Nepal, 1973 (1 January 2027)

`data/other/forms/raw_data/hale_1973/import_source.py --install` writes the word lists that Austin Hale
edited for SIL (Norman 1973): 21,369 rows for 1,820 English headings in Nepali, Gurung, Tamang, Thakali,
Magar, Kham, Kaike, Jirel, Sherpa, Sunwar, Khaling, Newari and Chepang. Kaike, Sunwar and Khaling are new to
Jambu. `cells.csv` holds the lists as they were read from the page images, and `words.csv` the words made
from them. Each language has a spelling of its own and so a sound profile of its own. `links.csv` holds the
origins: 2,013 of the 2,138 Nepali words have one, and 4,604 words of the other languages were borrowed, nearly
all from Nepali, or made with such a word. The native words of the twelve languages have no old forms yet.

### Keller's word lists of Ladakh, 1986 (2 January 2027)

`data/other/forms/raw_data/keller_1986/import_source.py --install` writes the handwritten lists at the end of
Barb Keller's survey report on Ladakh: 1,329 words for 210 English ones in Purik, Balti, Ladakhi (Leh, Nubra
and Shamskat), Zanskari, Lhasa Tibetan and Amdo Tibetan. Zanskari and Amdo are new to Jambu. The pages were read
twice and compared with the Balti and Purik lists of the survey of Northern Pakistan, which asks for the same
words. `cells.csv` holds the lists as written, `notes.csv` the 25 words that stand in a wrong line, and
`links.csv` 15 loans and 56 words made of others. The Tibetan words themselves have no old forms yet.

### SIL's word lists of seven languages of Nepal, 1970 (2 January 2027)

`data/other/forms/raw_data/pike_1970/import_source.py --install` writes the word lists of SIL's report on tone
(Hale and Pike 1970, Part II): Gurung, Tamang, Thakali, Chepang, Newari, Sunwar and Sherpa for 1,007 English
headings. The same linguists gave longer lists to the book of 1973. 2,691 of the 6,282 words are the same there and
have no second row: the row of 1973 cites both works. So the importer of `hale_1973` has to run again when
`words.csv` of this package changes. The other words are 3,588 rows here. The report marks the four tones of
Tamang, which the book writes in another way. `links.csv` holds the 1,054 words that were borrowed, nearly all from
Nepali, or made with such a word, and `old-forms.csv` the 140 old forms that Pittman and Glover propose for Tamang,
Gurung and Thakali. Those are not in the source file.

### Angika, Majhi, Koraga and Orissa (2026-09-11)

The pinned `data/other/forms/raw_data/selected_surveys.py` importer installs four
selected sources with `--install`; without that option it stages a review proposal.
The `selected_surveys_2026/` package contains source URLs/hashes, cached extraction,
manual collation, per-record JSONL audits, explicit reading decisions, and repeatable
seeded/targeted crop renderers. Original PDFs and large images remain ignored inputs.

- Regmi (2017), Angika pp. 83–90: 1,050 cells, 1,076 forms, five Nepal sites;
  exclude two source missing-glyph cells and the English/Nepali controls.
- Chalise (2014), Majhi pp. 71–77: 1,050 cells, 1,055 forms, five sites;
  exclude one source missing-glyph cell and controls. Reuse canonical Majhi/Kunauri.
- Bhat (1971), Koraga pp. 88–118: 1,192 entries, 1,369 forms; reuse Onti, Tappu,
  Mudu, with four unspecified-lect forms. Exclude grammar examples and the Belari
  appendix. All 857 candidate short-i glyphs were inspected for plain i versus ɨ.
- LSI Orissa (2002), comparative vocabulary pp. 192–233: 5,065 cells, 5,713 forms,
  Standard Oriya/Sambalpuri/Bhatri/Desia/Relli; exclude 21 empty cells and one printed
  missing-glyph cell. The clear official 300 dpi scan replaces the compressed mirror
  as OCR input. Other chapters are outside this table ingest.

Installed files are `data/other/forms/20260911-selected-{angika,majhi,koraga,orissa}.csv`.
The four `conversion/selected-*.txt` profiles convert defensible correspondences;
ambiguous symbols remain visible in `Original` and are flagged. Comparisons remain
source prose, with no inferred ancestry or borrowing. Angika and Reli are new base
languages; survey sites are registered dialects, with no invented point coordinates.
Gondi and Kui are deliberately excluded from this batch.

All rows retain typed uncertainty. Angika/Majhi/Koraga passed 0/20 seeded checks.
Orissa remains a legacy OCR source: the latest independent sample found 3/20
character/noise errors (all corrected), with no row/lect/prompt misalignment. Its
unreviewed readings are not represented as clean manual transcription. See
`source_checklists/20260911-selected-surveys-review.md` for audit history, residual
limitations and full build/test evidence. Routine ingestion does not refresh the
browser database.

### KEED 2018 and Muduga centralized-vowel examples (2026-09-12)

The Kannada–English Etymological Dictionary (2018 second / first electronic edition, CC BY-NC 4.0) is imported from the canonical ILCAA PDF using glyph IDs and page/font structure, not OCR. Its 28,797 anchors yield 31,250 lexical units plus separately keyed printed variants, paradigms and donors. Native spelling, romanization and IPA remain distinct. Arsenault and Abraham’s Muduga author-preprint Tables 3–19 and glossed prose contribute 91 examples and 18 phonetic realizations (109 rows); the underlying 1,100-word field corpus is not included. The preprint was available as indexed text rather than a downloadable PDF.

Reproduce with `uv run python data/other/forms/raw_data/keed_2018.py --install` and `uv run python data/other/forms/raw_data/muduga_2022.py --install`. The sibling directories contain pinned evidence, complete coverage/record audits and reference/dialect maps. Installed files are `20260912-keed.csv` and `20260912-muduga.csv`. Only source-supported, validated DEDR/CDIAL links and explicit donor/variant/derivation relations are accepted; uncertain or unavailable references remain visible. See [the full review](source_checklists/20260912-keed-muduga-review.md) for transcription, exclusions, unresolved cases and validation.

KEED marks some 10,000 words as Sanskrit and 800 as Hindi, Marathi or Prakrit, mostly without naming the source word or a number. `data/other/forms/etymologies/20260912-keed.csv` links those whose source is an entry in Jambu, after each was compared with Turner's text by form and meaning. The link stands on the word itself (`borrowed`) or, where KEED prints the source word and the import made a row of it, on that row (`reflex`). Verbs in *-isu* are linked to the Sanskrit verb or, where Turner has only the noun, to the noun. A word that KEED derives from an Indo-Aryan word with a Kannada suffix (*kōpisu* 'to become angry') is linked to that word beside its link to the suffix, and another spelling to which KEED refers the reader (*āgasa* beside *ākāśa* 'sky') to the same entry as the main one. Words that DEDR's appendix or DBIA call loans, although KEED leaves their origin open or calls them Kannada, are linked as well, with the citation of that work. So are fourteen words without a stated origin that match an entry of Turner's in form and meaning, such as *gamana* 'movement'; their notes begin with "No origin in the source". The link is `uncertain` where KEED doubts the loan: a question mark at the source word, a Dravidian origin offered beside it, or the word called Kannada. Most other words that KEED marks as Sanskrit are learned formations that Turner does not list; they keep the tag `loanword` and no link.

Where KEED names the source word, the word has a row in its own language and the loan points to it (`Borrowed_From_Key`): Kannada *kʰaṭipiṭi* to Marathi *kʰaṭpaṭ*, and that to CDIAL 3771. A remark of one word in plain letters, with at most numbers after it ("Sk. nīca- T7540"), makes a row beside the loan. All others ("H. bacāvă", "H./M. ārtī < Sk. ārātrika-? T1315") are read by `loan_steps` in `keed_2018/parse.py`: the word named first is the source, and all loans from it share one row. `keed_2018/source-words.csv` has the entry of each of these words in Turner, DEDR's appendix or DBIA, with a note where KEED prints another number. A word without an entry points to the next one that KEED names, if that is of another language (Marathi *kʰātrī* to Arabic *xāṭir*). `uncertain` on a loan means that KEED doubts the loan itself, not the history of the Hindi or Marathi word behind it.

## Gwynn's Telugu dictionary (31 December 2026)

`data/other/forms/20261231-gwynn-telugu.csv` has the whole of J. P. L. Gwynn's *A Telugu-English
Dictionary* (1991), read from the digital edition of Digital Dictionaries of South Asia: 30,669 rows
from 27,673 articles, with the printed Telugu script. Examples, phrases and proverbs are in the entry
texts. 925 repairs of the digital text, each read from the images of the printed pages, are listed in
the package.

The book has hardly any etymologies, so the links are Jambu's own, worked out by Claude Opus 5.6, which each link
names as its source (`claude-opus-5-6`). 6,486 words stand under the entries of DEDR
and DBIA that have the word or the word from which it is formed, and 4,556 are linked as loans to an
Indo-Aryan headword of CDIAL. Verbs in *-incu* go to the Sanskrit verb or, where Turner has only the noun, to
the noun. 849 more are loans whose source Turner lacks, such as *kurcī* 'chair' (Arabic *kursī*) and *sipāyi*
'soldier' (Hindi-Urdu *sipāhī*). They go to the place where Jambu has the source word, most often a word that
KEED names for the same Kannada loan. `donors.csv` in the package lists them, and the 26 English source words that
Jambu did not have are entries in `data/other/params/20270101-telugu-loan-donors.csv`. 3,910 words, such as
*kaṣṭapaḍu* 'to toil', are derived from another word of the dictionary, and 7,916 compounds, such as
*cintapaṇḍu* 'ripe tamarind', have their words as parts. 3,641 rows are left without a link. Where a
heading has two words with one meaning (*garbʰavati, garbʰiṇi* 'pregnant woman'), each has its own row and
origin. The audit names the entries that were considered and left out.

Rebuild with `make ingest SOURCE=20261231-gwynn-telugu` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/gwynn_telugu_1991/README.md) and
[review](source_checklists/20261231-gwynn-telugu-review.md).

## The *Tamil Lexicon* (31 December 2026)

`data/other/forms/20261231-tamil-lexicon.csv` has the whole of the University of Madras's *Tamil Lexicon* (1924–1936) with
its Supplement of 1939: 117,480 rows from 117,804 articles. The text is the digital edition of Digital Dictionaries of South
Asia, used with permission via the SARVA project. In 1,282 headwords its Tamil and its roman spelling disagree, and 1,365
other places needed a repair; the package lists them all. The Tamil definitions and the quotations are left out, but
`citations.csv.gz` names the 825 texts that the book cites, word by word.

The links follow the Lexicon's own etymologies. 62,254 words are linked to the words that they are made of, 3,975 are
variants, and 23,914 are loans, of which 7,692 are linked to a headword of CDIAL. 10,967 words stand under an entry of DEDR,
which took most of its Tamil words from this book. What the Lexicon calls probable, or only compares, is in the etymology text
and the audit and is not linked. 16 dialects are new.

Regenerate with `make ingest SOURCE=20261231-tamil-lexicon` (needs DSAL's saved pages). See the
[package notes](data/other/forms/raw_data/tamil_lexicon_1936/README.md) and the
[review](source_checklists/20261231-tamil-lexicon-review.md).

## Turner's Nepali dictionary (31 December 2026)

`data/other/forms/20261231-turner-nepali.csv` has the whole of R. L. Turner's *Comparative and
Etymological Dictionary of the Nepali Language* (1931) with its Addenda, read from the digital
edition of Digital Dictionaries of South Asia: 27,305 rows from 26,505 articles. Turner's square
brackets are kept in full as etymologies, and phrases and examples are in the entry texts. The
digital text had many typing errors; 1,641 repairs, read from a scan of the book, are listed in the
package.

6,620 words are linked directly to an older or lending word. Where CDIAL prints the same Nepali word,
its placing is used, because CDIAL is Turner's later judgement. Otherwise the link follows what the
bracket says, and claims with "perhaps" or a question mark are only listed in the audit. A word is a
loan if either book calls it one. 3,967 more words are linked to the words they are formed from, and
1,361 were linked afterwards (see [Origins for the new dictionaries](#origins-for-the-dictionaries-added-on-31-december-2026)). The
W., E. and Darj. labels are three new dialects.

Rebuild with `make ingest SOURCE=20261231-turner-nepali` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/turner_nepali_1931/README.md) and
[review](source_checklists/20261231-turner-nepali-review.md).

## Platts's Urdu dictionary (31 December 2026)

`data/other/forms/20261231-platts-urdu.csv` and `20261231-platts-urdu-persoarabic.csv` have the whole of John T.
Platts's *Dictionary of Urdū, Classical Hindī, and English* (1884): 98,212 rows, of which 56,285 are headwords,
27,850 compounds and phrases to which the book gives a word class, and the rest other spellings. They are two files
because the book writes *sh* and *th* for two sounds each, which two sound profiles keep apart. The text is the
digital edition of the Digital South Asia Library, used with permission via the SARVA project. The roman, Devanagari
and Arabic spelling of every headword were compared with each other, and the doubtful ones with a scan of the book;
1,766 spellings and some 3,100 places of the text are corrected in tables beside the importer. `Gloss` has a short
meaning, and the complete articles are entry texts. The letters S, P, A, T, E and PORT. before a word give the loan
tags.

13,583 rows have an older origin. They stand under the CDIAL entry where Turner prints the same Hindi word, or are
borrowed from a Sanskrit headword of CDIAL or from a Persian or Arabic word in Jambu. 42,598 rows name the word of
this dictionary that they are formed from, and 26,040 are other forms of another word. 15,991 have no link, among
them many Persian and Arabic words and learned Sanskrit words that CDIAL lacks. `Link_Source` says whether Turner or
Claude made a link; it is empty where Platts says it himself.

Rebuild with `make ingest SOURCE=20261231-platts-urdu`. See the
[source package](data/other/forms/raw_data/platts_urdu_1884/README.md) and the
[review](source_checklists/20261231-platts-urdu-review.md).

## Steingass's Persian dictionary (1 January 2027)

`data/other/forms/20270101-steingass-persian.csv` has the whole of F. Steingass's *Comprehensive Persian-English
Dictionary* (1892): 91,844 rows from 69,888 articles. It is here as the source of Persian and Arabic loans in the
languages of South Asia, which mostly came through Persian. The text is the digital edition of the Digital South Asia
Library, used with permission via the SARVA project. The Persian and the roman spelling of every headword were compared
with each other, and all words with the machine-read text of four scans; 1,887 spellings and 706 places of the text are
corrected in tables beside the importer. `Gloss` has a short meaning; the complete articles, with 21,529 phrases, are
entry texts.

All words are Persian rows (`Pers`), also the 38,021 that the book marks as Arabic; they have the tag `loan:Arabic`.
24,255 rows name the words of this dictionary that they are formed from, 9,432 are other forms of another word, and 133
are words that Arabic or Turkish took from Persian. The parts of compounds were looked up by rule and partly by
reading (`Link_Source` `claude-opus-5-6`); about one compound in 75 may lead to a wrong word that is spelled alike.

The Persian and Arabic loans of the other dictionaries lead to these words: 31,047 in 26 dictionaries and word lists, from
Platts's Urdu to the lists from Sindh, and also 2,297 Persian and Arabic words that older sources had brought along as
origins. Each link is a line of `data/other/forms/raw_data/persian_arabic_loans_2027/links.tsv` and says who stands behind
it. The [README](data/other/forms/raw_data/persian_arabic_loans_2027/README.md) there has the rules, and what is still open.

To give another loan its source, name the key of the row, `steingass1892:p0949:e012`, in `Borrowed_From_Key`, or its `f_` ID
in an etymology sidecar.

Rebuild with `make ingest SOURCE=20270101-steingass-persian`. See the
[source package](data/other/forms/raw_data/steingass_persian_1892/README.md) and the
[review](source_checklists/20270101-steingass-persian-review.md).

## Singh's *Panjabi Dictionary* (31 December 2026)

`data/other/forms/20261231-singh-panjabi.csv` has the whole of Bhai Maya Singh's *The Panjabi
Dictionary* (Lahore 1895), read from the digital edition of Digital Dictionaries of South Asia: 36,084
rows from 28,874 entries, with roman and Gurmukhi spelling. The words that the book marks as Multani,
Pothohari or Kangra stand under Saraiki, Pothohari and Kangri. Compounds are rows formed from their
headword; phrases, proverbs and remarks on plants and customs are in the entry texts. Misprints of the
book and typing errors of the digital text were corrected from a scan and are listed in the package.

7,584 words are linked to CDIAL. Turner took most of his Panjabi words from this book, so a word is
linked where CDIAL prints the same word with a like meaning; the doubtful cases were read one by one.
Words that keep the sounds of Sanskrit, and words that Turner marks as loans, are loans here too. 16,340
rows have no link yet.

Rebuild with `make ingest SOURCE=20261231-singh-panjabi`. See the
[source package](data/other/forms/raw_data/singh_panjabi_1895/README.md) and
[review](source_checklists/20261231-singh-panjabi-review.md).

## Mewaram's *Sindhi–English Dictionary* (31 December 2026)

`data/other/forms/20261231-mewaram-sindhi.csv` has the whole of Parmanand Mewaram's *Sindhi–English Dictionary*
(Hyderabad, Sind 1910) with its Addenda: 30,796 rows from 17,139 articles. The text is the digital edition of Digital
Dictionaries of South Asia, used with permission via the SARVA project. It was compared with a scan of the book word by
word, and the package lists 5,446 corrections. The rows are the headwords, the words that an article explains inside it,
which are derived from the headword, and other spellings and forms. Phrases are in the entry texts. Where the book explains
two words of one spelling together, such as *piu* 'father' and *piu* 'sweetheart', each has a row of its own if CDIAL has one of
them or both.

The book leaves out many short vowels, mostly in the words inside an article. They are supplied from the headword, from
other articles, from Turner or by a small letter model, and 2,822 words where that is a guess are tagged `uncertain`. The short
*i* that the book writes into groups of consonants is kept (*iqirāru*, *bijulī*).

4,747 words are linked to CDIAL, where Turner has the same Sindhi word; 142 of them are loans, nearly all because he says
so. The book itself says little about origins, so Persian and Arabic words have no loan tag, and 12,672 rows have no link.
Upper Sind is a new dialect.

Regenerate with `make ingest SOURCE=20261231-mewaram-sindhi`. See the
[package notes](data/other/forms/raw_data/mewaram_sindhi_1910/README.md) and the
[review](source_checklists/20261231-mewaram-sindhi-review.md).

## Grierson's Kashmiri dictionary (31 December 2026)

`data/other/forms/20261231-grierson-kashmiri.csv` has the whole of George A. Grierson's *Dictionary of the
Kashmiri Language* (1916–1932) with its Addenda: 56,042 rows from 21,163 articles. The text is the digital
edition of the Digital South Asia Library, used with permission via the SARVA project. Besides the headwords
the rows are the compounds and phrases of each article (20,900), the case forms, feminines and participles
that the book prints (12,700), and other spellings (4,100). The romanisation and the Nāgarī of every word were
compared by program, and `corrections.csv` lists 522 repairs of the text.

Phrases and compounds are derived from their headword; spellings and forms are its variants. "The same as X"
gives a link where the two are spellings of one word, and otherwise a note. Words that Grierson also writes
in Persian letters are loans from Persian (3,790 rows). Turner took most of his Kashmiri words from this book:
2,488 entries are linked to the CDIAL entry in which he quotes them, and two more words were linked later. The package has
the works that each word is quoted from (26,281 references), and an audit of every article.

The profile for Turner's own Kashmiri words (`conversion/cdial.txt`) gained four letters and lost a mistyped
one, so that the two sources write the same word alike; 66 of his words changed their spelling.

Rebuild with `make ingest SOURCE=20261231-grierson-kashmiri`. See the
[source package](data/other/forms/raw_data/grierson_kashmiri_1932/README.md) and
[review](source_checklists/20261231-grierson-kashmiri-review.md).

## The Odisha government's dictionaries of its tribal languages (31 December 2026)

`data/other/forms/20261231-odia-tribal.csv` has twenty small dictionaries that the Government of Odisha printed in 2018 and
2019 for the first classes of primary school: 42,484 rows from 42,418 entries, 19,767 in Munda, 12,554 in Dravidian and
10,163 in Indo-Aryan languages. An entry has an Odia headword, the word of the language in Odia letters, and mostly a sentence
in both. Bhunjia is a new language in Jambu, and Koya had only 58 words before. "Gadaba" is Gutob here. The state has released
the books under CC BY 4.0.

The form is the book's spelling letter by letter and not a transcription of the sounds: Odia has no letters for the glottal
stop or the final consonants of Munda. Two profiles turn it into Jambu's letters, one for the Indo-Aryan volumes and Gondi, where
ଅ and ଆ are *a* and *ā*, and one for the others, where they stand for *ɔ* and *a*. The English meanings were made from the Odia
headwords, which stand in the note of each word. The Gondi volume prints no Gondi headword, so its words were picked out
of the Gondi sentences.

The books name no origins. 21,460 words, about half of them, have links of Jambu's own to Turner, DEDR, a Munda set or a source word.
155 source words that Jambu lacked, most of them English, Persian or Arabic, are in
`data/other/params/20261231-odia-tribal-loan-donors.csv`. The twenty-first book, a scanned Santali dictionary, is
[a source of its own](#lasa-majhis-santali-odia-dictionary-2-january-2027).

Rebuild with `make ingest SOURCE=20261231-odia-tribal`. See the
[source package](data/other/forms/raw_data/odia_tribal_2018/README.md) and
[review](source_checklists/20261231-odia-tribal-review.md).

## The Odisha government's language courses (1 January 2027)

`data/other/forms/20270101-odia-tribal-courses.csv` has the word lists of twenty-one small courses in tribal languages, which
the Government of Odisha printed in 2018 for its field staff and for teachers: 8,929 rows in 19 languages. All of them translate the
same 364 words into English, Odia and the language, so one line of the list can be compared across all of them. Santali, in Ol
Chiki letters, and Bhatri are among them, which the twenty dictionaries of the same series (above) lack.

The form is the book's spelling letter by letter, as in the dictionaries, and the English meanings follow the book's own. 4,996 words
have links of Jambu's own to Turner, DEDR, a Munda set or a source word. The package also keeps the 370 example sentences of each course.

Rebuild with `make ingest SOURCE=20270101-odia-tribal-courses`. See the
[source package](data/other/forms/raw_data/odia_tribal_courses_2018/README.md) and
[review](source_checklists/20270101-odia-tribal-courses-review.md).

## Lasa Majhi's Santali-Odia dictionary (2 January 2027)

`data/other/forms/20270102-majhi-santali.csv` has the largest book of the same series, and the only one that goes from the language to
Odia: Lasa Majhi's *Santali Odia Abhidhan* of 1995, in the printing of 2018. It gives 19,245 rows from 18,391 entries, which are 18,409 words
and 836 further spellings. The scan lacks page 307. The state has released the book under CC BY 4.0.

The book explains its words in Odia only. The English meanings were made from that, and the Odia stands in the note of each word. Claude
Opus 5.6 read the page images, and two reading programs and Campbell's dictionary of 1899 were the check. The form is the book's spelling
letter by letter. What its own signs stand for, such as ∞ for the checked *k*, was settled by comparing 3,588 words with Campbell's, and
`conversion/majhi-santali.txt` gives them Jambu's letters.

7,488 words have links of Jambu's own: 1,146 to a Munda set, 4,226 as loans to an entry of Turner's, 59 as loans to one of Jambu's own
cognate sets, and 2,057 as loans to another Odia, Hindi, Bengali, Persian, Arabic or English word. 125 of them are marked as uncertain.
English words that Jambu lacked, also 114, are in `data/other/params/20270102-majhi-santali-loan-donors.csv`. The package also keeps the
1,313 example sentences. 542 words of Campbell's dictionary that had no link have one now, most of them from the same word in this book.

Rebuild with `make ingest SOURCE=20270102-majhi-santali`. See the
[source package](data/other/forms/raw_data/majhi_santali_2018/README.md) and
[review](source_checklists/20270102-majhi-santali-review.md).

## Ho, Bhumij and Dhurwa survey integration (14 September 2026)

`20260914-sil-ho.csv`, `20260914-sil-bhumij.csv`, and `20260914-sil-dhurwa.csv`
add 2,900 Ho, 2,100 Bhumij and 809 Dhurwa records to shared lexical inputs.
They reuse canonical parents `ho`, `mu` and `Parji`, register 28 source sites,
and supply explicit conversion profiles and complete references. Frozen manual
ledgers and all exclusions are preserved. Ho item 93 is corrected to *tail*;
Bhumij source qualifiers and Udala's uncertain language label remain explicit.

Read-only verification on 21 September confirms all 5,809 records in the existing
shared CLDF, with stable keys/IDs and 46 correct source-defined variant edges.
Current source profiles reproduce every compiled display form; source transcription,
locators and dialect tags survive unchanged. No database was rebuilt. Full-build,
repository-wide suite and global retrospective audit gates remain unclaimed. See the [integration review](source_checklists/20260914-manual-surveys-review.md).

Since 1 January 2027 the cells with two answers ("eat!, he ate") are two words each, 312 more in Ho and 164 more
in Bhumij. In the Ho list the hand reading had typed a stroke for the printed letter l, and for the line between the
two forms of 20 verbs: "dʒom|ida|dʒomʌme" is *jomlida* and *jomame*. The machine reading of the same cells in
the package (`ocr_scaffold.tsv`) has the l. `data/other/form-corrections.csv` holds the 268 cells, and 25 others in
which a nasal vowel was misread (*ũr* 'skin'). The survey underlines its dental stops, so its plain t is ṭ.

## Jukes's Saraiki dictionary and Grierson's *Bihar Peasant Life* (31 December 2026)

`data/other/forms/20261231-jukes-jatki.csv` has the whole of A. Jukes's *Dictionary of the Jatki or Western
Panjábi Language* (1900): 12,475 rows from 12,164 entries, with the word in Jukes's roman spelling and in the
Perso-Arabic script. Words that he marks for Shahpur, the Salt Range, Hazara or another place have a dialect
tag (1,643 rows).

`data/other/forms/20261231-grierson-bihar.csv` has the words of George A. Grierson's *Bihar Peasant Life*
(1885), from tools and crops to dues and customs: 14,258 rows, one for each word with one meaning. `Native` is
the Devanagari of the book, and `Form` is made from it in the letters of Turner's dictionary. The language is
Bihari, and 8,279 rows have the districts where Grierson noted the word.

Both books are in the public domain and were read from page images, because the text layers of the scans have
no usable native script. Neither gives etymologies. The links to Turner's *Comparative Dictionary* were
assigned here, and the audits give the basis of each: 9,141 rows are inherited and 401 are loans, from
Sanskrit or from another modern language. Words that Turner has under two numbers, or only in a similar form,
are not linked, and the audits list the numbers.

Rebuild with `make ingest SOURCE=20261231-jukes-jatki` and `make ingest SOURCE=20261231-grierson-bihar`. See
the packages for [Jukes](data/other/forms/raw_data/jukes_jatki_1900/README.md) and
[Grierson](data/other/forms/raw_data/grierson_bihar_1885/README.md) and the
[review](source_checklists/20261231-jukes-bihar-review.md).

## *Candrakānta Abhidhāna*, the Assamese dictionary (31 December 2026)

`data/other/forms/20261231-candrakanta-assamese.csv` has the whole of the *Candrakānta Abhidhāna*
(3rd edition, 1987), read from the digital edition of Digital Dictionaries of South Asia: 36,873 rows
from 26,659 articles, with the printed Assamese script. The dictionary explains its words in Assamese
and only some of them in English too. 6,632 meanings were translated by Claude Opus 5.6, the note on the word
says so, and the Assamese stands in the entry text. DSAL's text types ব for ৱ and has many slips; the
repairs are listed in the package. No scan of the book is online, so they rest on the text itself and
on other Assamese dictionaries.

5,933 words stand under or are borrowed from a headword of CDIAL, either because CDIAL prints the same
word or because the dictionary names its Sanskrit source. Sanskrit words that were adapted in speech
(*yantra* > *yatan*) are loans. 2,196 words are tied to the old texts that the book quotes for them, and
through these to a date.

Rebuild with `make ingest SOURCE=20261231-candrakanta-assamese` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/candrakanta_assamese_1987/README.md) and
[review](source_checklists/20261231-candrakanta-assamese-review.md).

## Praharaj's Odia dictionary (1 January 2027)

`data/other/forms/20261231-praharaj-odia.csv` has the whole of Gopal Chandra Praharaj's *Purnnachandra Ordia
Bhashakosha* (seven volumes, 1931–1940), from the digital edition of Digital Dictionaries of South Asia, used with
permission via the SARVA project: 164,393 rows from 148,261 entries, all but 242 of them Odia. 32,149 are other
spellings and forms of another row. The meanings are the book's own English; 599 that it has only in Odia are
translated, and the note on the word says so. Its synonyms from Bengali, Hindi and other languages are left out.
DSAL's text was compared with a scan of the book, and the package lists every repair. 14,212 words are tied to the
texts that the book quotes for them, and 33 places of Orissa and its neighbours are new.

Turner took most of his Odia words from this dictionary, so his placing decides where he has the word. 5,901 rows are
inherited from an entry of CDIAL, 9,791 borrowed from one or from a word inside it, and 1,017 derived from another word
of the book. What Praharaj marks as Sanskrit or foreign has a loan tag in any case. For 52,122 of the other 115,535 rows
he names a source word or the parts of the word; they are in the package (`origins.csv.gz`), for later work.

Rebuild with `make ingest SOURCE=20261231-praharaj-odia` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/praharaj_odia_1931/README.md) and the
[review](source_checklists/20261231-praharaj-odia-review.md).

## Sircar's *Indian Epigraphical Glossary* and Sen's Bengali dictionary (31 December 2026)

`data/other/forms/20261231-sircar-ieg.csv` has D. C. Sircar's *Indian Epigraphical Glossary* (1966): the
technical terms, titles, taxes and coins of Indian inscriptions, 8,340 rows from 7,881 articles. The
text is the typed edition of the Cologne Digital Sanskrit Dictionaries (CC BY-NC-SA 3.0), which the
importer downloads. Sircar labels a word's language only when it is not Sanskrit, and not always then,
so 6,903 rows are Sanskrit, 1,437 belong to 21 other languages (Tamil 707, Kannada 224, Telugu 133 …),
and the 344 whose language was decided by the shape of the word are tagged `uncertain`. The book cites
no etymological dictionary; 1,338 words were linked afterwards (see [Origins for the new dictionaries](#origins-for-the-dictionaries-added-on-31-december-2026)).

`data/other/forms/20261231-sen-bengali.csv` has Sukumar Sen's *An Etymological Dictionary of Bengali:
c. 1000–1800 A.D.* (1971), read by OCR from two scans and corrected against the page images: 17,881 rows
from 15,198 entries. Words are Middle Bengali (15,340 rows), or Old Bengali where Sen cites the Caryā
songs or another early text (1,503); 1,038 rows are the Persian, Arabic, Portuguese and other words that
he gives as sources. Sen names Sanskrit etyma but not the numbers of Turner's *Comparative Dictionary*,
so those were assigned here for 4,702 entries by comparing the forms, 1,111 of them by hand, and the
audit gives the basis of each: 3,496 rows are inherited and 1,494 are loans from Sanskrit. The book is
in copyright. This repository has its words, short meanings, etyma and references, but not the
quotations or the scans. 1,812 more words were linked afterwards, and 185 links corrected (see
[Origins for the new dictionaries](#origins-for-the-dictionaries-added-on-31-december-2026)).

Rebuild with `make ingest SOURCE=20261231-sircar-ieg` and `make ingest SOURCE=20261231-sen-bengali`. See
the packages for [Sircar](data/other/forms/raw_data/sircar_ieg_1966/README.md) and
[Sen](data/other/forms/raw_data/sen_bengali_1971/README.md) and the
[review](source_checklists/20261231-sircar-sen-review.md).

## Biswas's Bengali dictionary (31 December 2026)

`data/other/forms/20261231-biswas-bengali.csv` has the whole of the *Samsad Bengali-English Dictionary* (Sailendra Biswas, 3rd
edition, Calcutta 2000): 51,318 rows from 24,250 articles, with the Bengali script. Words that the book explains inside
an article have rows of their own and name the word that they are formed from; phrases and examples are in the entry texts. The
text is the digital edition of Digital Dictionaries of South Asia, used with permission via the SARVA project. 2,396 typing
errors are corrected and listed in the package, many of them after a scan of the 2nd edition. Bengali script does not show
which vowels are silent; the roman spelling writes only those that are spoken (*pāglā*, not *pāgalā*).

The book has no etymologies, so the links are Jambu's own. 7,644 words have an origin: 2,838 are inherited, 4,253 are loans
from Sanskrit and 450 from Persian, Arabic and other languages, and 103 are formed from a word that Turner lists. They rest
on the Bengali words in CDIAL, on the etymologies in Sen's dictionary, and on a comparison with the Sanskrit words of CDIAL. A
word that only this comparison links is a loan if it has a sound that inherited words lose. 22,429 more rows are formed from
another word of the book.

Rebuild with `make ingest SOURCE=20261231-biswas-bengali` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/biswas_bengali_2000/README.md) and
[review](source_checklists/20261231-biswas-bengali-review.md).

## Sheth's Prakrit–Hindi dictionary (14 September 2026 to 2 January 2027)

The whole of Hargovind Das T. Sheth's *Pāia-sadda-mahaṇṇavo* (Calcutta 1923–1928) is in, read from the digital edition
of Digital Dictionaries of South Asia: 41,638 articles, 84,812 rows. `data/other/forms/20260914-sheth.csv` has the
31,501 articles that are one plain definition per sense (42,605 rows). `data/other/forms/20261231-sheth-complex.csv`
has the other 10,137, those with verb forms, compounds or senses that run on, among them nearly all verbs (42,207 rows). Of
all rows 11,786 are compounds and 10,870 verb forms and feminines. Sheth's Sanskrit equivalents are rows of their own,
39,204 in two files, compared with the Prakrit words but not given as their source.

The digital edition was typed by hand and has many errors: about one in thirty headwords, Hindi and Sanskrit words, and
more in the quotations. Both files were compared with scans of the printed book, the second before it came in and the
first on 1 January 2027; the package lists each of the 13,500 corrections. 71,554 rows name the texts that Sheth cites.

Every headword was compared with Turner's *Comparative Dictionary* by form and meaning: 27,369 Prakrit rows and 15,245
Sanskrit ones have a link of their own. A word goes to the entry where Turner cites it, else to the one that has Sheth's
Sanskrit word, if it is the Prakrit form of that word. Compounds and verb forms follow their headword, except 626 compounds
that Turner treats in an entry. 88 of the links lead to the DEDR, which has local words that Turner lacks. 557 are
uncertain. The tables of decisions say what each link rests on.

Rebuild both files with `make ingest SOURCE=20260914-sheth`. See the
[source package](data/other/forms/raw_data/sheth_2026/README.md), the reviews of
[September](source_checklists/20260914-sheth-review.md),
[December](source_checklists/20261231-sheth-complex-review.md) and
[January](source_checklists/20270101-sheth-comparison-review.md), and the
[review of the links](curation/etymology-lab/sheth-complex-cdial-20261231/REVIEW.md).

## Callewaert's *Dictionary of Bhakti* (31 December 2026)

`data/other/forms/20261231-callewaert-bhakti.csv` holds the whole of Winand Callewaert's *Dictionary of
Bhakti* (3 volumes, 2009): 63,992 rows from 28,595 entries. The source is the author's typeset PDF, as
archive.org has it. Its Hindi is in the old font Pavitri, which the importer decodes, so no OCR is involved.
Rebuild with `make ingest SOURCE=20261231-callewaert-bhakti`.

The book does not say which language a word is in, only which texts it is quoted from. Words from the
*Rāmacaritamānasa* and the *Padmāvata* are filed under Old Awadhi (17,056 rows), those from seven Kṛṣṇa
poets under Braj (13,306), those from four songs of Kevalarāma under Old Punjabi (114), and all others, among
them Kabīr, Dādū and the Ādi Granth, under Old Hindi (32,579). A form that is quoted from texts in two of
these languages has a row in each. Another 937 rows are the Persian and Arabic words that the book names as
sources.

All links are the book's own: 20,966 rows are variants, 4,154 compounds or derivatives, and 1,458 loanwords.
The book gives a number of Turner's *Comparative Dictionary* only once; 28,256 words were linked to it
afterwards (see [Origins for the new dictionaries](#origins-for-the-dictionaries-added-on-31-december-2026)).
3,411 idioms, phrases and word fragments are in the audit only.

Citations give the page of the PDF, as in `callewaert2009[PDF p. 39, col. 1]`, because its page numbers differ
from those of the printed book. The book is © the author with all rights reserved, and no licence comes with
the PDF. This repository has the headwords, short definitions and places of the quotations, but not the
quotations or the PDF. See the
[source package](data/other/forms/raw_data/callewaert_bhakti_2009/README.md) and the
[review](source_checklists/20261231-callewaert-bhakti.md).

## Carter's Sinhalese–English dictionary (31 December 2026)

`data/other/forms/20261231-carter-sinhala.csv` has 63,640 rows from the 56,937 articles of Charles Carter's dictionary of
1924, the first full Sinhala dictionary in Jambu. The text is the digital edition of the Digital South Asia Library, used
with permission via the SARVA project. It mistypes about one headword in ten and lacks page 259, so every Sinhala word was
compared with the page images: `spellings.tsv` lists 9,561 corrected words with the evidence for each, and `repairs.tsv`
805 other repairs. Carter's Sinhala synonyms are in the audit only, and inflected forms are in the notes. 3,169 rows
are linked to CDIAL, where Turner quotes the same Sinhala word with the same meaning or Carter names the source word; 221 of
them are borrowed, because one of the two books says so. Regenerate with `make ingest SOURCE=20261231-carter-sinhala`. See the
[package notes](data/other/forms/raw_data/carter_sinhala_1924/README.md) and the
[review](source_checklists/20261231-carter-sinhala-review.md).

## McGregor's *Oxford Hindi-English Dictionary* (31 December 2026)

`data/other/forms/20261231-mcgregor-hindi.csv` has the whole of R. S. McGregor's *Oxford Hindi-English Dictionary* (1993):
63,724 rows from 34,975 articles. The text is the digital edition of Digital Dictionaries of South Asia, used with
permission via the SARVA project. 34,972 rows are the headwords, 26,618 the phrases, compounds and derived words inside the
articles, and 2,134 other wordings of these or the same word in a second language: what the book marks as Braj, Awadhi or
early Hindi literature stands under Braj (2,188 rows), Old Awadhi (1,216) and Old Hindi (285). 782 examples of use are in
the entry texts. There are no page images at DSAL, so its text was compared with itself (Devanagari and transliteration,
letter by letter), with Platts's dictionary, with Turner's Sanskrit and with the English of all other sources. The package
lists the 2,258 repairs.

The links follow the book's own etymologies, most of which come from Turner. 5,658 rows stand under the entry of CDIAL that
the book names, 4,008 are linked to one as loans from Sanskrit, and 32,487 are formed from another word of the book. 4,836
loans from Persian, Arabic, English and twelve other languages are tagged and have no link, and a Sanskrit word that Turner
lacks has its etymology only. Seven regional varieties are new.

Rebuild with `make ingest SOURCE=20261231-mcgregor-hindi` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/mcgregor_hindi_1993/README.md) and the
[review](source_checklists/20261231-mcgregor-hindi-review.md).

## Macdonell's Sanskrit dictionary (2 January 2027)

`data/other/forms/20270102-macdonell-sanskrit.csv` has the whole of A. A. Macdonell's *A Sanskrit-English Dictionary* (1893):
60,824 rows from 20,752 articles, 7,475 of them verbs with their combinations, causatives and participles. Turner's dictionary
has the Sanskrit words that live on in the modern languages; this one adds the learned words, compounds and formed words that
they have borrowed. The text is the digital edition of the Cologne Digital Sanskrit Dictionaries (CC BY-NC-SA 3.0), compared word
by word with the independent one of the Digital South Asia Library (used with permission via the SARVA project); 6,193 places are
corrected in a table beside the importer. `Gloss` has the meanings with abbreviations, dashes and "id." written out, `Native` the
Nāgarī that the book prints, `Etymology` its division of the word. 459 idioms are entry texts.

58,892 rows have a link. 8,415 are words that Turner has and stand in his entries; 26,717 are formed from another word of the
book and 22,988 are compounds of two or more, so that one can go from *himālaya* to *himá* and *ālaya*; 591 are other forms of a
word, and 181 are roots that Turner only names. The column `Link_Source` says whether the book itself, Turner, Monier-Williams or
only Claude Opus 5.6 stands behind a link. 1,352 words have a date from the Vedic text that the book names.

To give a loan its source, name the key of the row, `macdonell:himālaya-1`, in `Borrowed_From_Key`. The key is the book's spelling
without accents; the number counts the words of that spelling in the order of the book and is there also when there is only one.

The importer needs Cologne's archive `mdtxt.zip` (`MACDONELL_ZIP`), which is not redistributed. Rebuild with
`make ingest SOURCE=20270102-macdonell-sanskrit`. See the
[source package](data/other/forms/raw_data/macdonell_sanskrit_1893/README.md) and the
[review](source_checklists/20270102-macdonell-sanskrit-review.md).

## Five vocabularies of Balochi (2 January 2027)

`data/other/forms/20270102-balochi-dsal.csv` has the vocabularies of five books: M. L. Dames's *Sketch of the Northern Balochi
Language* (1881) and its second edition, the *Text Book of the Balochi Language* (1922), Barker and Mengal's *Course in Baluchi*
(1969), Mumtaz Ahmad's *Baluchi Glossary* (1985) and N. A. Collett's *Grammar, Phrase Book and Vocabulary of Baluchi* (1986).
Jambu had 686 Balochi words; these are 12,568 rows, among them 2,020 phrases. The texts are the digital editions of the Digital
South Asia Library, used with permission via the SARVA project. Those of Dames lack 256 entries and the meanings behind his
braces, which come from scans of the books.

Every row names its dialect: Rakhshani (5,897), Eastern Hill (4,126), Kechi (2,513), Makrani (28) or Panjguri (4). `Original`
keeps the letters of each book; the table form is the same spelling for all five.

8,713 rows have a link. 3,871 are loans that lead to the word of the source language, mostly in Steingass's Persian and Mewaram's
Sindhi dictionary; Dames names the language for 1,376 of his words, and the rest was worked out, where sound and meaning are clear,
with `claude-opus-5-6` in `Link_Source`. 4,279 are formed from other words or are phrases and compounds of them, and 563 are other
forms of a word. The inherited words have no link yet. `same_words.csv` in the package says which words of the five books are the
same (1,849 words, 4,895 rows), so that an origin found for one can go to all.

Rebuild with `make ingest SOURCE=20270102-balochi-dsal` (needs DSAL's saved pages, `$DSAL_COPIES`). See the
[source package](data/other/forms/raw_data/balochi_dsal/README.md) and the
[review](source_checklists/20270102-balochi-dsal-review.md).

## The Pali Text Society's Pali–English Dictionary (31 December 2026)

`data/other/forms/20261231-pts-pali.csv` has the whole of T. W. Rhys Davids and William Stede's *Pali Text Society's
Pali–English Dictionary* (1921–25): 19,623 rows from 16,280 articles. The text is the digital edition of the Digital South
Asia Library, used with permission via the SARVA project; the Society has put the book under CC BY-NC 3.0. Verb forms,
feminines and other derived words that the book explains inside an article have rows of their own, compounds and phrases
stand in the entry texts, and 511 articles (rejected readings, mere references, affixes) are in the audit only. 507 slips of
the digital text and of the book are corrected from a scan of the first edition and listed in the package.

5,553 rows are linked to CDIAL, where it has the same Pali word with a like meaning or the headword that the book names. 8,842
are formed from other Pali words. For about 1,930 of these the book gives only a root, the Sanskrit word or no origin at all,
and Claude chose the word; `Etymology` always has the book's own words. 1,291 rows have no link. The 118,792 passages that the
book cites are in `citations.csv.gz`, from which `attestations.py` dates the words.

Rebuild with `make ingest SOURCE=20261231-pts-pali` (needs DSAL's saved pages). See the
[source package](data/other/forms/raw_data/pts_pali_1921/README.md) and the
[review](source_checklists/20261231-pts-pali-review.md).

## Origins for the dictionaries added on 31 December 2026

Eight dictionaries added on this day do not say to which entry of Turner's *Comparative Dictionary* (CDIAL)
their words belong, so most of the words came in without an origin. Every such word was compared, by sound and
meaning, with the headwords of CDIAL, with all words that already stood under them and with Platts's *Dictionary
of Urdu, Classical Hindi, and English*, and the proposals were read source by source. 39,345 words now have an
origin: 28,296 of the *Dictionary of Bhakti*, 5,249 of Singh's Panjabi, 1,999 of Sen's Bengali, 1,364 of
Turner's Nepali, 1,339 of Sircar's glossary, 601 of Raverty's Pashto, 331 of Macalister's Jaipuri and 166 of
Maniku's Dhivehi. The rows are in the etymology sidecars.

A word is a loan from Sanskrit if the book says so, if it keeps a sound that the inherited words of its language
have lost or changed, or if another dictionary marks the same word as a loan; `Notes` names the reason. In
Panjabi, words of Hindi shape (`hāṛ` 'bone' beside `haḍḍ`) are loans from Hindi. Compounds are linked to each of
their parts. 185 links of Sen's words were corrected: Turner's own entry for the Bengali word stands first, and
Sen's etymon second where the two differ. Learned Sanskrit words that CDIAL lacks are still without an origin.
See the [review](source_checklists/20261231-origins-review.md) for the method, the checks and what is open.

The importers of Turner's Nepali, Raverty's Pashto and Singh's Panjabi write their sidecars themselves. They
keep the rows that were added for other words, and an importer that does the same should use
`etymology_assignments.with_later_rows`.

## Kittel's Kannada dictionary (31 December 2026)

`data/other/forms/20261231-kittel-kannada.csv` has the whole of F. Kittel's *Kannada-English Dictionary* in the revised
edition of M. Mariappa Bhat (1968–1971): 90,225 rows, from 63,439 entries and the compounds printed under them. The text is
the digital edition of Digital Dictionaries of South Asia, used with permission via the SARVA project. The book prints native
words in large type and loans in small type, which the digital text has lost, so the type of every entry was read from the
page images. About 2,700 repairs are listed in the package. The quotations from literature are left out, but
`citations.csv.gz` names the 70 texts and glossaries that the book cites, word by word.

It is another book than the *Kannada-English Etymological Dictionary* of 2018 (KEED). Kittel wrote long before Burrow, Emeneau
and Turner, so the links to their dictionaries are Jambu's own. 6,887 words stand under an entry of DEDR and 316 under a loan
set of DBIA or DEDR's appendix. 13,307 are linked as loans: 10,339 to a headword of CDIAL, and 2,968 to a source word that CDIAL
lacks, mostly a learned Sanskrit, Marathi, Persian or Arabic one. A Tadbhava takes the link of the Sanskrit word that Kittel names, and a word that
came through Marathi or Hindustani goes to the source of that word if Jambu has it. Compounds are linked to their members, learned
words to the words that they are made of, and other spellings to the word that has the origin. 86% of the native entries and 96%
of the others reach an older word in this way, and 3,094 rows have no link. Two dialects are new, Mangalore and the Bēḍas of
Dharwar. The 28 source words that Jambu did not have are entries in `data/other/params/20270101-kannada-loan-donors.csv`.

Regenerate with `make ingest SOURCE=20261231-kittel-kannada`. See the
[package notes](data/other/forms/raw_data/kittel_kannada_1968/README.md) and the
[review](source_checklists/20261231-kittel-kannada-review.md).

## Srinivasa Varma's Vaagri Boli dictionary, read again (2 January 2027)

G. Srinivasa Varma's *Vaagri boli, an Indo-Aryan language* (Annamalai University, 1970) has a dictionary of the language
of the Narikkuravar in Tamil Nadu: 2,441 numbered entries on pp. 172–269 (PDF pages 186–283 of the open scan in the
Tamil Digital Library). Jambu had it since 2022 from an OCR that had read almost no dot below a letter and lost many
length marks, beside 155 rows typed by hand. Claude Opus 5.6 has now read the image of every page.
`raw_data/vaagri_dictionary.csv` keeps the reading in the letters of the book, with the comparison that an entry prints,
and `raw_data/vaagri_links.csv` holds the origins. Corrections go into these two; `make ingest
SOURCE=20220913-vaagri` makes the source file from them. See the
[review](source_checklists/20220913-vaagri-review.md).

`conversion/vaagri.txt` follows the sound chapter of the book (pp. 1–13): `:` is length, *R* a uvular trill (*ʀ*), *ɨ* a
central vowel, and *J* only another shape of the book's *j*. *ʀ* and *h* often stand for an older *s*: *dēʀ* 'country'
(*dēśá*), *hāp* 'snake' (*sarpá*). In 49 entries two words stand side by side and the second is another form of the
first (key with `:v2`); entries 836 and 2116 print two different words. A plural is in the notes, and so is every
misprint that the reading set right.

1,575 entries have an origin there, and one more, *lo:kaḍɨ* 'jackal', in Jambu's own set j283. The book prints a number
of Turner's in 444 entries and one of Burrow and Emeneau's first edition (DED) in 76. 70 of Turner's numbers are missing
or lead to another article than the one meant (*ḍar* 'fear' has 186 for 6186), so such a link names Claude's version as
its source. A link that rests on the printed number alone has only `CDIAL[…]` or `dedr[entry …]`. 303 words are loans
from a word that Jambu has, among them 110 from Persian or Arabic (Steingass), 107 from the Dravidian words of DEDR and
40 from Tamil words that only the *Tamil Lexicon* has. 169 doubtful origins have the tag `uncertain`, and 865 entries
have no origin.

The older rows without a key keep their addresses through `data/other/form-respellings.csv`. 14 of them had the number
of a neighbouring entry and lead to the right one now (`data/other/form_aliases/20270102-vaagri.csv`).

## Yoshioka's Eastern Burushaski vocabulary (14 September 2026)

The corrected Yoshioka source has 4,886 rows from 3,233 entries/senses. Native
Gentium font decoding replaces OCR repair, restores indented entries, and preserves
grammatical labels, noun classes, full plural forms and suffix paradigms. Exact
cross-references become variant links. 2,487 rows lead to words of Berger's and 319 to the Urdu, English,
Persian or other word that they were borrowed from; 148, mostly names, have no origin. Follow-up image review resolves 56 of 62
forms in the 57 previously unresolved index entries; six ambiguous forms
retain their candidate senses without an accepted edge. Historical
entry keys and aliases preserve existing identities. Source-local validation passes;
the full CLDF build, full suite and browser refresh remain pending. See the
[source package](data/other/forms/raw_data/yoshioka_2026/README.md) and
[review](source_checklists/20260914-yoshioka-review.md).

## Maniku's Dhivehi vocabulary (31 December 2026)

`data/other/forms/20261231-maniku-dhivehi.csv` has the whole of Hassan Ahmed Maniku's *A Concise
Etymological Vocabulary of Dhivehi Language* (Colombo 2000), read from the digital edition of
Digital Dictionaries of South Asia: 3,137 rows from 2,231 entries. Besides the headwords these are
602 dialect and spelling variants, 202 other words that the entries name, 25 spellings of a copper
plate of 1194 (Old Dhivehi) and 77 foreign words from which a headword was borrowed. Eight atolls
and islands are new dialects.

The author lists related words but does not say which Dhivehi words were inherited and which were
borrowed. The links to CDIAL are therefore made here, and `links.csv` in the package gives the
reason for each. 826 headwords are inherited and 359 borrowed, and 480 more are marked as loanwords.
For 284 of the words without a link the audit lists the numbers that are possible. The displayed
form comes from the Thaana spelling, because the official Latin spelling is ambiguous. Rebuild with
`make ingest SOURCE=20261231-maniku-dhivehi`. See the
[source package](data/other/forms/raw_data/maniku_dhivehi_2000/README.md) and
[review](source_checklists/20261231-maniku-dhivehi-review.md).

## VanBik's Proto-Kuki-Chin (1 January 2027)

`data/other/forms/20270101-vanbik-kuki-chin.csv` has the 1,358 numbered cognate sets of Kenneth VanBik's *Proto-Kuki-Chin:
A Reconstructed Ancestor of the Kuki-Chin Languages* (STEDT Monograph 8, 2009), read from the text layer of the PDF: 1,768
reconstructed forms, and 6,837 words of fifteen languages with their second verb stems and variants (8,401 forms). Each set is
an entry, `pkc-1` to `pkc-1355`, under the proto-language of its level. That is Proto-Kuki-Chin for 1,166 sets and
Proto-Central-Chin, Proto-Northern-Chin, Proto-Peripheral-Chin or Proto-Southern-Plains-Chin for the others. Eleven of the
modern languages are new: Hakha Lai, Falam Lai, Mara, Tedim, Thado Kuki, Paite, Sizang, Mindat Cho, Daai, Kaang and Matu.

The links are VanBik's, and his reconstructions keep their spelling. The tones of 497 sets stand as remarks on the entry,
because he writes them in another chapter. Comparisons with Burmese and other languages outside Kuki-Chin are not taken in.

SIL's survey of the Kuki-Chin languages of Bangladesh (`20260828-sil-kuki-chin-bangladesh.csv`: Mizo, Bawm, Pangkhua, Asho
and Khumi) gives no etymology itself. Since 2 January 2027, 2,132 of its 3,235 words are linked to VanBik's sets, 256 of them
as compounds. Claude made these links, and each cites the number and page of the set. Where only a part of a word belongs to
the set, the note of the link names it: `cognate part: ni` for Khumi *kɨnni* 'sky'.

Regenerate with `make ingest SOURCE=20270101-vanbik-kuki-chin`. See the
[package notes](data/other/forms/raw_data/vanbik_2009/README.md) and the
[review](source_checklists/20270101-vanbik-kuki-chin-review.md).

## Dialect site coordinates de-duplicated (17 September 2026)

191 registered dialects that had been pinned to one shared display point — every survey site
of a base language at the language's own coordinate (Kok Borok, Garo, Koch, Palakkad/Idukki
tribal surveys, Nilgiri Irula, Mudhili Gadaba), Morgenstierne's Pashai and Prasun villages,
Bhadarwah villages, Bashir's Khowar sub-localities, and SDML villages whose printed
coordinates duplicate a neighbour's — now carry their own reviewed points.
`fix_shared_dialect_coordinates.py` holds the hand-reviewed table (OpenStreetMap/Nominatim
and GeoNames village points at quality `B`; the nearest source-named administrative unit or an
explicit map reading at quality `C`) and records every row in
`data/dialect-coordinate-decisions.csv`. Comparative-language labels in the Romani source now
sit on their own country's centroid, and Magadhi/Paiśācī on approximate historical points.
Hamlets absent from both gazetteers (several Attappady and Idukki settlements, Garo villages
in Haluaghat/Dhobaura/Kalmakanda, the West Garo Hills Koch villages, the Rudhari sites) share
their block/upazila point and are marked approximate rather than left on the language point.
The 51 Bhil-area survey sites (ESR 2018-011 Bareli/Bhilali/Bhili, Nimadi 2012 Bhilala, Malvi 2009,
Dhule 2013 Vasave/Noiri, Noira 2015) previously had no coordinates at all, so the browser drew
them on their parent language's point; they are resolved the same way from the tahsil/district
printed in each Location, and `backfill_language_coordinates.py` now derives centroids for
Vasavi, Noiri and Dungra Bhili from them.
A further 347 dialects with blank coordinates (SIL Malvi, Bagheli, Kullu, Pothwari, Ho, Korwa,
Kodaku, Koya, Korku, Bonda/Didayi, Desia, Karbi, Gujari, Haryanvi, Kurumba, Adi and Kurux
surveys; PLSI chapter localities; Angika/Majhi/Danuwar/Vedda sites; Zoller's toponymic variety
labels) received hand-reviewed points the same way. The 129 still blank are regional or
register labels with no locatable place ("Uttar Pradesh", "Standard Bangla list", Zoller
"Western"), plus a few field villages (Bhumij 1989/1996, some Seligmann Vedda sites) that no
gazetteer knows.

## `id.` glosses resolved; grammatical labels attached to their forms (17 September 2026)

DEDR and CDIAL write `id.` (*idem*) for "same meaning as the preceding form"; 6,946 compiled
forms carried that abbreviation verbatim (the DEDR parser had even stripped its period).
`resolve_idem()` in `data/dedr/parser_utils.py` now expands it from the previous glossed form
in both parsers, keeping additions and citations. Two source problems it exposed are handled
alongside: italic Latin species names set in bold (`<i><b>Linum usitatissimum</b></i>`) no longer
parse as forms (221 bogus DEDR rows removed, the names restored to their glosses), and the
fifteen DEDR entries whose digital text opens with `id.` because the printed first gloss was
lost take that gloss from the printed dictionary (most now with the rest of the lost line, in
`data/dedr/markup-repairs.csv`; three are left in `entry_initial_glosses` in
`data/dedr/abbrevs.py`). In CDIAL, a grammatical label printed before a form (`pl. dōnye̯`,
`imper. bēza`, `obl. hamā`) is now stored as that form's note instead of the preceding form's,
and only such a detached label opens a new comma-run for definition sharing.

CDIAL blank definitions were then filled by Turner's layout conventions: a borrower in a
`(→ …)` note keeps the lender's meaning; a short comma-run closed by one glossed form across a
language label shares it; `do.` (ditto) substitutes the preceding head sense; and a reflex
printed without a meaning keeps its headword's (or its numbered section lemma's) meaning —
with causative/valency runs, derivative, contamination (`X`) and borrowing groups excluded,
extension groups preferring their own first printed gloss, and gender-labelled nouns under a
verbal lemma left blank. Two 50-row manual audits of the blanks drove these rules (≈62% then
≈62% would have been filled correctly by the naive "preceding gloss" rule, versus 0 wrong of
31 applicable in the sample for the headword rule). CDIAL blank glosses fell from 15,353 to
about 4,000, of which 3,600 are OIA head-paragraph variants and `see X` heads left blank on
purpose.

### Bhattacharya 1957 Ollari vocabulary

`data/other/forms/20260921-bhattacharya-ollari.csv` contains 880 rows from all
657 physical vocabulary entries on printed pp. 48–77 of *Ollari: A Dravidian
Speech*. The accompanying YAML routes the source transcription and preserves
stable keys, homonyms and meaningful hyphens. Regenerate with
`make ingest SOURCE=20260921-bhattacharya-ollari`. The importer requires the
passing pinned source-to-preview audit before installation.

The image-only Tamil Digital Library scan was visually transcribed using a
retained OCR scaffold. Raw review records, acquisition details, source hashes,
failed and passing audits, and relationship decisions are under
`data/other/forms/raw_data/bhattacharya_ollari_1957/`. The 509 ordered prose
passages are installed in `data/other/entry_texts/20260921-bhattacharya-ollari.csv`.
Comparative-language forms remain source-attributed prose, not independently
ingested attestations or inferred ancestry. The source creates 124 variant
and 111 derivation/inflection relations through stable keys.

Ollari maps to existing `OllariGadaba`; collection villages remain provenance
because no per-entry dialect assignment is supplied. No entries are excluded.
One cross-reference has no printed gloss; two suffix scopes remain unexpanded;
three lexical rows and two prose entries retain documented reading uncertainty.
The profile maps ṅ to ŋ and printed affricate pronunciations to house notation;
13 rows preserve explicit pronunciation overrides separately from source spelling.
The fresh 20-entry audit has zero material errors. Canonical inputs are installed;
full compilation, graph/ID survival, formatted references, and the full test suite
remain required. No browser refresh was requested.


Das (1987), *The Yeravas of Kodagu*, adds 90 source rows from its complete
comparison table: 48 Panjiri Yerava (Ravula), 42 Pani Yerava (Paniya). Printed
popular spelling is preserved without inferred phonemic values, and the two
Kodagu varieties have distinct dialect records. The [source package](data/other/forms/raw_data/das_yerava_1987/README.md)
records the 0/20 visual acceptance audit, exclusions, reproduction and outstanding
compiled-integration gates. Source inputs are installed; full ingestion is pending.


### Complete Sansi ordinary and argot source stage (LSI XI,1922)

`data/other/forms/raw_data/grierson_sansi_1922/import_source.py` reproduces1,943 reviewed forms from2,562 source units: full lexical/grammatical prose49–53/60–63, ordinary specimens54–57, argot specimens64–70, and all241 prompts in both standard-list columns178–210. The source-local audit retains32foreign comparisons,80Kheri Hindostani controls,26bound endings, two attached pronunciation approximations and533 repeated specimen attestations with every locator. Argot is a usage register under Sansi, while explicit regions use registered dialect tags without invented coordinates. Literal accents, nasal marks and underdots remain source evidence;154 explicit argot derivations are structured,148 contextual base-attributions remain uncertain. All87 pilot keys survive. Independent20/20 audit plus edges and6focused tests passed; fullCLDF/database/browser gates remain explicitly user-deferred. See `source_checklists/20260926-sansi-full-source.md`.
