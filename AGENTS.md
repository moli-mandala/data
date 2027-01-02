# AGENTS.md — moli-mandala/data

Agent-facing notes for the CLDF data repo. Read `README.md` first for the raw-data layout and
column definitions; this file covers the things that bit us and aren't obvious from the code.

## What this repo is

The **source of truth** for Jambu's etymological data. Raw dictionary data (CDIAL, DEDR, Munda,
DBIA, "other") lives under `data/`; the pipeline compiles it into a CLDF wordlist under `cldf/`.
The sibling `../jambu-static` consumes `cldf/` to build the browser DB. **Nothing here runs at
serve time** — it's all an offline build.

## Mandatory source-ingestion checklist

For every request to ingest, import, add, OCR, snapshot, re-ingest, or substantially reparse a
lexical/linguistic source, read `SOURCE_INGESTION_CHECKLIST.md` completely before taking ingestion
actions. Announce that it is active, use its standing editorial policy and applicable source-type
addendum, and treat its definition of done as mandatory. Do not silently skip gates. Record
inapplicable or explicitly deferred gates in the audit/final handoff, and do not call an ingestion
complete until the applicable focused tests, full data build, and browser-database QA pass.

Pure source discovery does not activate the installation/build portion until the user selects a
source for ingestion.

`WANTED_SOURCES.md` lists the sources we want but don't have yet. Check it before looking for new
sources, add a title when somebody asks for one, set its status in the pull request that starts or
installs it, and delete its row once the whole source is in.

## The pipeline (run order matters)

`make all` runs stages 2–5d below in order (then `make_refs.py` and the manual-survey etymology
test gate). Per-source importers, including `make markodi`, are separate targets and are never run
by `make all`. The stages, for when you need to run one by hand:

1. `data/cdial/parse.py` — regenerate `data/cdial/cdial.csv` from the CDIAL HTML.
   **Only when CDIAL parsing logic changes.** Slow; caches to `data/cdial/cdial.pickle`.
   (DEDR has a parallel `data/dedr/parse.py` + `get_params.py`.)
1b. `infer_extensions.py` — `data/cdial/inferred-extensions.csv`, the CDIAL reflexes that continue
   an extended stem (-kk-, -ḍ-, -l-, -r-) by surface shape although Turner left them on the bare
   etymon (`make inferred-extensions`; a `parsers` dependency, so `make all` refreshes it). Only
   the same-language-witness tier is written (≈92% precision against Turner's own "ext." sections;
   `--metrics` prints the evaluation). `unify_cldf.py` homes those rows to the entry's extension
   node and tags both node and reflex `inferred`. Never hand-edit the table; change the detector and
   regenerate. It names rows of `cdial.csv` by number, so it has to run again when a row comes or goes there.
2. `make_cldf.py` — raw `data/**` → `cldf/{forms,parameters,languages,references}.csv`.
   Per-source settings (transcription profile, dedupe-by-key, alternates splitting, excluded
   languages, gloss handling, audit-only notes, reference metadata) come from the YAML beside each
   source CSV (`data/other/forms/<stem>.yaml`; dictionaries: `data/<dict>/source.yaml`) via
   `source_meta.py`. Do not add `if source_key == …` branches; add a YAML key. Validate with
   `uv run python source_meta.py`. Appended-source ordering is declared there too
   (`defaults.identity.legacy_ids: stem` + `append_order`).
3. `link_refs.py` — resolve `<smallcaps>` cross-references in the descriptions to
   `<a data-entry="ID">` markers; also touches `derivation.csv` / `merges.csv`. Idempotent.
4. `unify_cldf.py` — fold `parameters.csv` (etyma) + `forms.csv` (reflexes) into ONE unified
   `cldf/forms.csv`, then **delete `parameters.csv`**. Applies the section-restructure, borrowed
   forms, and merges. `derived_headword` forms the headwords of Turner's sections ("ext. -kk-", "caus.")
   from the entry and the suffix. Where that gives an impossible word, or the heading names a double
   consonant and no suffix ("with anal. -tt-"), `data/cdial/section-headwords.csv` gives the headword.
   `data/cdial/headings.csv` has the forms that Turner names only above their words, and `section_addresses.py`
   gives every section its address from `data/cdial/section-addresses.csv`, to which it adds the new ones.
5. `assign_form_ids.py` — replace order-dependent IDs on attested forms with persistent `f_…` IDs,
   rewrite graph references, preserve old public IDs in `cldf/old-addresses.csv`, and apply the curated
   etymology sidecars (`etymology_assignments.py`: one `data/other/forms/etymologies/<source>.csv`
   per lexical source, `data/<dictionary>/etymologies.csv` for dictionary-entry children, and
   `data/cognate-sets/<batch>-words.csv` for the words of Jambu's own sets, and `moved-words.csv` there).
   Rows in the `_pending.csv` inbox are filed under the source that owns their child on every
   build. `cldf/etymology-files.csv` records the sidecars as this build read them: a link that one of them
   has gained since may be missing in the tables until the next rebuild, and the tests allow for it
   (`awaiting_rebuild` in `tests/compiled.py`). Its committed `data/form-identities.csv` registry is
   identity state: do not regenerate or discard it during a re-ingestion. Rich importers' immutable
   `Entry_Key` values reach this pass through generated `cldf/form-source-keys.csv`. After it,
   `form_source_keys.py` writes that table again and `cldf/form-id-aliases.csv` (position in this build →
   permanent ID) from the registry. GitHub refuses files over
   100 MB, so neither is committed; `conftest.py` makes them for the tests. At its end the step calls
   `nuristani_origins.py`, `dravidian_loans.py`, `turner_sections.py` and `editorial_changes.py`, in this order.
   `turner_sections.py` moves a word that is linked to a whole entry of Turner's to the section where he prints it, or
   where `data/cdial/section-choices.csv` puts it.
   So a link in the tables can name `9297-2` where the source file says `9297`: tests compare them with
   `as_built` in `tests/compiled.py`.
5a. `reconstruction_spelling.py` — writes the reconstructions of each family (`Form` in `cldf/forms.csv` and the
   heads in `cldf/pdr-headword-audit.csv`) in one spelling; `Original` keeps the spelling of the book. The
   rules are Aryaman's decision of 2026-12-31 and stand in `FAMILIES` there, the standards in `README.md`.
   `--list` shows what each rule changes. The step stops when the table is respelled already: his k would become kk
   twice. Give a new source of reconstructions its own spelling in the source file, and a rule here if it needs one.
5b. `branch_headwords.py` — heads a DEDR entry that has no Proto-Dravidian form with the reconstruction of a branch
   (`Language_ID` PSTDr, PSD1, PSD2, PCDr, PNDr or PKMDr) where that covers all inherited words of the entry. So a
   `d…` entry is not always `PDr`: use `edges_util.DRAVIDIAN_BRANCHES`. A new link to a word of another branch puts the
   cited word back, unless the link is `borrowed`. A published form that fits none of the words goes into `MISFITS`.
5c. `attestations.py` — `cldf/attestations.csv` (for each word that a dictionary cites from a text, the
   years of the earliest such text) and `cldf/texts.csv`, from the citations of the dictionaries and
   the hand-edited tables of signs and dates in `data/texts/`. See `data/texts/README.md`, also for
   how an importer hands over its citations. Reads the word tables and writes nothing else.
5d. `concepts.py` — `cldf/concepts.csv` and `cldf/form_concepts.csv`: the Concepticon meanings that
   the glosses are matched with by their spelling (pysem). `gloss_homonyms.py` corrects this for the
   English words with several meanings that are listed in the hand-edited `gloss_homonyms.tsv`: it
   tells the insect 'fly' from 'to fly' by the rest of the gloss, the word's relatives, its tags, its
   source and similar words. When a meaning on the site holds words that belong to another one, add
   or change a row there; `uv run python gloss_homonyms.py` shows what it does in 20 seconds. Needs
   the finished `edges.csv`.

Then, in `../jambu-static`: `npm run db:transform` reads `../data/cldf` directly.

`sound_laws/` is not part of the pipeline: the site runs these laws itself, in the reader's browser, on its page
*Sound laws* and on the pages of words. `sound_laws/README.md` says how they are written. `sound_changes/` is not
either: these chains of rules for 151 lects, and the scripts there that align words with their ancestors sound by
sound, are research and run by hand. Until January 2027 two steps of `make all` wrote their output to `cldf/`.

## Importers, scratch, and research passes

- Regenerate a source CSV with `make ingest SOURCE=<stem>`; `make sources` lists the sources whose
  YAML declares `defaults.importer.commands`. Do not add per-source Makefile targets.
- Validate an etymology-lab research pass with `make check-pass DECISIONS=<json> PASS=<name>` and
  save it with `make save-pass DECISIONS=<json> PASS=<name> NOTE="…" AUTH="…"` (both wrap
  `etymology_lab.py`). The helper performs the historical `*_save.py` checks, files rows into the
  per-source sidecars, and records sha256 ledgers instead of copying overlay files into `backups/`.
  Do not write new `*_save.py` scripts.
- `make check-sources` validates the per-source YAML settings and sidecar placement; run it before
  a build and after saving a pass.
- `make clean-scratch` at the workspace root shows (and with `FORCE=1` deletes) task scratch under
  `tmp/`, `data/tmp/`, and stale `.dbwork` builds; `make prune-lfs` drops superseded LFS blobs.

## What GitHub allows

GitHub refuses files above 100 MB. It keeps every version of every file for good, also of a closed pull request, and
asks for less than 5 GB in a repository. This one had 1.6 GB on 2027-01-02, half a GB of it from the last three days.
- Of a new version of a text Git stores only the lines that differ, but it stores a compressed file whole. So write
  an audit that is a `.gz` with `compresslevel=0`: its versions then take a sixth of the space, and readers see no
  difference.
- `cldf/forms.csv`, `cldf/edges.csv` and `data/form-identities.csv` are stored in pieces (`large_tables.py`). Put the
  next table of `cldf/` that grows beyond 60 MB into `TABLES` there.
- `tests/test_github_limits.py` checks both. Don't go back to Git LFS: it keeps every version whole, and the free plan
  has 10 GB.

## Run incantations

The repo env (`pyproject.toml`/`uv.lock`) carries everything the pipeline and both dictionary
parsers need, lxml included, so plain `uv run python …` works; `make` targets wrap the common
paths:

```bash
uv run python large_tables.py unpack   # after a clone or a pull: the three largest tables are stored in pieces
uv run python large_tables.py restore  # after a build that has stopped: git checkout does not bring these tables back
make all                      # parsers (only if stale) + every stage → cldf/
make forms                    # parsers + make_cldf → attestations: the content-only build (no meanings, references or checks)
make cdial | make dedr        # re-parse one dictionary (only when parse.py / helpers / the page snapshot changed)
make parser-diff P=cdial      # what a parser change did: glosses filled/blanked/edited vs HEAD, in seconds
cd data/cdial && uv run python parse.py --entry 10132 134   # one entry, rows to stdout, <1 s
cd data/dedr  && uv run python parse.py --entry 360 a12     # DEDR appendix entries are a<number>
```

Sound profiles (`conversion/*.txt`) must write the house transcription that `conversion/cdial.txt`
does — Turner's vowels (`ʌ`/`ə` → `a`, `ɪ` → `i`, `ʊ` → `u`; the source's long series → `ā ī ū`,
decided per profile in `profile_policy.py`), length as a macron, Indological consonants.
`uv run python profile_policy.py check` lists offending rules and `… fix` rewrites them (and adds
the `Vː`/`Cː` rules the routed sources need); the check is a test. When writing a new profile, add
it to `LONG_A`/`LONG_I`/`LONG_U`/`SCHWA` as its inventory warrants, and map the source's IPA to
house letters, never to `č ǰ ž ṅ ʃ ʈ w`.

The parser CSVs (`data/cdial/cdial.csv`, `data/dedr/dedr_new.csv`) are make targets with real
dependencies, and each parser writes to a temp file and renames on success, so a crashed parse
never leaves a stale CSV that `make all` would quietly build from. Iterate on a parser with
`--entry` and `make parser-diff`; run `make forms` to see the result in `cldf/forms.csv`; run
`make all` once at the end.

### Gotcha: parse.py silently drops the HTML wrapper without lxml
BeautifulSoup **without** `lxml` installed falls back to a parser that strips the outer
`<html><body>` wrapper, so each CDIAL entry's `Description` starts with `<number>` instead of the
full entry HTML. This is silent — the run "succeeds" — and later manifests as **all CDIAL
etymology vanishing** on the site. lxml is pinned in `pyproject.toml` for this reason; if you run
the parser outside the repo env, add `--with lxml`. (Downstream, `unify_cldf.py`
guards with `is_html = header.lstrip().startswith("<")`, but don't rely on that; parse it right.)

## Data-model invariants (edge model, 2026-08)

- **One row per node** in `cldf/forms.csv` (content only: no graph columns). Parentless nodes
  carry `Status` — `entry` (curated etymon) or `unlinked` (unetymologised import); attested
  rows have an empty Status. `Redirect` (addendum → main) stays on forms.csv.
- **All ancestry/derivation relations live in `cldf/edges.csv`**: `(Child_ID, Parent_ID, Kind, Rank, Pos, Source,
  Note)` with Kind ∈ {reflex, borrowed, variant, component, derived}. Rank 1 = the accepted
  etymology (≤1 per node across reflex/borrowed/variant); Rank ≥2 = alternate hypotheses
  (`Note` carries `review:*` markers for auto-classified ones). What a sidecar says in `Notes` on a rank-1
  reflex, loan or variant stays there, unless it begins with `cognate part: ` and so names the part of the
  word that goes back to the entry. `Pos` orders compound members
  on `component` edges. A variant's rank-1 edge points at its **true target** (parent or
  sibling); the etymon is reached transitively — there is no separate Variant_Of pointer.
- A Nuristani word is never a `reflex` of an Indo-Aryan entry (Aryaman's decision, 2027-01-01). `nuristani_origins.py`,
  called after curated assignments, puts the words that a source files under such an entry under
  Proto-Indo-Iranian (inherited) or turns their link into `borrowed`. Settle a word in
  `data/nuristani_origins.csv`, not in a sidecar; README.md describes the columns. Only an entry without a row
  keeps its words, with `etymology-group` in Tags.
- A Dravidian word is never a `reflex` of an Indo-Aryan entry. `dravidian_loans.py`, called after
  the Nuristani pass, links the words of the numbered loan sets (DBIA `dbiaN`, DEDR appendix `daN`)
  to the donor in `data/dravidian-loan-sets.csv` as `borrowed` and redirects the set there; it also
  turns any other such `reflex` link into `borrowed`. Settle a set in that table, not in a sidecar.
- Proto-forms that Jambu proposes itself live in `data/reconstructions/<family>.csv` and count only once
  Aryaman has accepted them there (`Decision`). `reconstructions.py install` then writes them into a
  source of their own and links their words. Never add one to a published source; `Decision` holds
  only what Aryaman answered. `unify_cldf.py` heads the entry with an accepted form and keeps a
  published one below it as a variant (Aryaman's decision, 2026-12-31). In `dravidian.csv` a row of
  the kind `chosen` puts another published form at the head of a DEDR entry, without a form of our own.
  The forms in `burushaski.csv` go to the entries that `burushaski_cognates.py` and
  `burushaski_comparisons.py` make; `Proto_Form` in `data/burushaski_cognates.csv` stays blank.
  `munda.csv` also holds the forms of three pairs of languages (`PSG`, `PGR`, `PKJ`), for words that only
  these two share. Burling's Proto-Bodo-Garo forms are a published source (`raw_data/stedt_proto_forms/`);
  its entries have the IDs of `bodo-garo.csv`, where a row stands only if Jambu's own form differs or is new.
  VanBik's Proto-Kuki-Chin (`raw_data/vanbik_2009/`) is a published source too, with the entries `pkc-1` to `pkc-1355`.
- Source-attributed article comparisons that do not assert an accepted ancestry relation live in
  `cldf/comparisons.csv`, never `edges.csv` or ordinary reflex rows. Their direction and confidence
  describe the printed claim and may remain explicitly undetermined/low.
- Words that no entry of CDIAL or the DEDR covers get a set of Jambu's own, `j1`, `j2` …, in `data/cognate-sets/`.
  Read its `README.md` before you make one; `cognate_sets.py` checks the files. The number is permanent and public.
  An Indo-Aryan set gets an ancestor, Old or Middle Indo-Aryan, that the sound laws allow. Only where none fits,
  one of the words heads the set, tagged `not-reconstructed`.
- Where Turner or the DEDR has one set in two entries, or prints a word under two, `data/editorial-changes.csv` leads one
  address to the other, and `editorial_changes.py`, which `assign_form_ids.py` calls last, moves what hangs on it. Both
  rows stay in `forms.csv`; the one that goes has a `Redirect` and no links.
- Where a word belongs to another origin than its source says, `data/cognate-sets/moved-words.csv` gives it that origin.
  Leave the file and the sidecar of the source as they are: they hold what the source says, and its importer and its tests
  expect that. `etymology_assignments.in_force()` lets the rows in `data/cognate-sets/` count before the sidecars.
- Aryaman decides which entries are one or are split and which words move. The rules stand in `README.md` under "Where
  Jambu differs from Turner and the DEDR".
- What Claude worked out itself (a set, an old form, an origin) names its exact version as the source, after any
  published work that it rests on: `CDIAL[13917];claude-opus-5-6`. Every version has its entry in `cldf/sources.bib`.
- `unify_cldf.py` still synthesizes the legacy columns internally; `edges_build.py` is the
  serialization boundary (classification rules + invariants live there, cross-checked by
  `tests/test_edges.py` via `unify_cldf.py --legacy-cols`). Read edges with `edges_util.py`
  (`rank1_map`, `effective_etymon`, `aligned_parent`, `attach_legacy_graph` shim).
- The etymology overlay is keyed `(Form_ID, Etymon_ID)` with `Kind/Rank/Status/Source/Notes/Pos`
  and split into per-source sidecars next to the source CSVs (`data/other/forms/etymologies/`);
  a row belongs to the sidecar of the source that owns its *child*. Read them with
  `etymology_assignments.read_assignments()`, write with `write_assignments(rows, SidecarResolver())`,
  and audit placement with `uv run python etymology_assignments.py check`. `Status=rejected` deletes a
  generated hypothesis edge, and with rank 1 also the accepted one; `Status=uncertain` accepts a rank-1 link that its source hedges
  ("prob. < IA") and tags the child `uncertain`.
- `Source` in `edges.csv` says who made a link. A link in a source CSV takes it from `Link_Source`, the optional 16th
  column of the row, a sidecar link from its own `Source`. A sidecar row that repeats a link of the CSV only fills an
  empty one. Empty says nothing about who made the link. In new files, give a `Link_Source` to every link that the
  source itself does not state (`data/other/forms/README.md`).
- `make_cldf.py` merge-joins are **order-deterministic** (dict.fromkeys) — set-based joins
  once re-minted ~650 durable f_ ids per rebuild; `reconcile_form_ids.py` repaired the
  historic drift once and is a no-op on current builds.
- **Section forms**: CDIAL entries with numbered sub-headers (`2. *kṣata-²`, `3. …`) are promoted
  to their own entries with IDs `{cdial-id}-{n}`, derived from the head via a `derivation.csv`
  edge (their `Origin_ID` is NULL — they're etyma). Reflexes are re-homed onto them by the `info`
  half of their cognateset (see below). `data/cdial/section-addresses.csv` keeps the IDs for good, so the
  number is not always Turner's: 1697-3 is his form 4. Sections of entries up to 188 have an `x` (`7-2x`),
  because `7-2` is also the second row of an old source file. `README.md` describes the tables behind them.
- **Non-CDIAL reflex IDs** are `{param}-{n}` (e.g. `m1-1`, `d1-1`), NOT `{file}-{row}`. But CDIAL
  numeric etyma (`re.fullmatch(r"\d+[a-z]?", epid)`) keep `{file}-{row}` — otherwise "other"-source
  reflexes hung on numeric CDIAL etyma collide with section-form IDs like `3643-2`.
- **cognateset = `subnum:info`**. `subnum` is `parse.py`'s paragraph counter; `info` is the form
  number and is what re-homes a reflex to its section. Borrowed rows are tagged
  `subnum:<parent-lang> →` (`→?` if Turner doubts the loan) and hang on the word whose note lists them.
  Non-numeric `info` carries forward under the most recent numeric section.

## Tags & Sanskrit eras

`tags.py` lifts a leading `;`-delimited run of structured tokens out of `Description` into `Tags`,
**only when the whole field is known tokens** (so prose is never mangled). Categories: gender,
grammatical, **source** (every Sanskrit-work abbreviation in `sanskrit.txt` + a few lexicographers),
and **era** (a cited work also contributes Early-Vedic / Late-Vedic / Epic / Classical / Medieval).

- `sanskrit.txt` — the abbreviation list (all become source tags).
- `sanskrit_meta.tsv` — hand-authored table: FullName, [Author], era, genre (~285 rows).
- `sanskrit_works.tsv` — **generated** abbrev→era mapping. The generator did diacritic-fold +
  sandhi (aupaniṣad→opaniṣad) + prefix + author matching to reach ~74 rows.
- The era tags are five broad periods. Years are in `cldf/attestations.csv` (see `attestations.py`),
  which also covers the headwords that name a text but have no source tag.
- `cldf/tags.csv` — **hand-edited** list of the gender, grammatical and era tags and of the named
  sources, each with the name and group (`Category`) that the site shows. `tags.py` takes its
  gender and grammatical tags from it, and the site its labels, so a new tag is one new row here
  and nothing in the site's repository. A source without a row is shown by its abbreviation. The
  `Sheth:` rows come from `sheth_sources.tsv` (`uv run python sheth_sources.py`).

## `cldf/languages.csv` is a hand-edited source, not generated

`make_cldf.py` **only reads** `languages.csv` (Clade column included) — it never rewrites it. To
change clades (e.g. the "Early NIA" grouping of the Old {Punjabi, Bengali, Assamese, Maithili,
Awadhi, Hindi, Marwari, Gujarati, Marathi, Sinhala} lects), edit the CSV directly. Clade **names**
must match `../jambu-static/src/lib/clades.ts` + `cladeTree.ts`.

`cldf/historical-languages.csv` is its hand-edited companion: every language that is not a living
one (`Basis` = `attested` historical stage, `reconstructed`, or family/group `label`). jambu-static
draws exactly these with the historical rhombus and never paints an atlas area for them; nothing is
inferred from a name or clade, so add a row with any new Old/Middle/Proto language or ancient
comparandum (`tests/test_historical_languages.py` checks the obvious cases).

## Shipping to prod

The site is built from the tables in `cldf/`, not from the sources:
1. Merge the sources into `main`, all that belong together.
2. Rebuild the tables. "Rebuild the tables" on GitHub (`.github/workflows/rebuild-tables.yml`, the
   button "Run workflow") runs `make all` and offers the result as a pull request that says what
   changed. The other way is `make all` in a checkout, but commit + push `cldf/` and
   `data/form-identities/` **only when the user asks.** Each rebuild that is pushed makes the
   repository 50 to 70 MB larger for good.
3. In the `jambu` repo, name the commit with the new tables in `data-version.json`. The site then
   builds its database from it; see "Which data is live" in that repo's README.

## Local resource budget (8 GB RAM laptop)

- Default to focused tests and small smoke checks locally. Run required full data builds,
  full test suites, production prerendering, and maximum-compression packaging in existing
  CI or an authorized remote environment. Relocate required gates; do not silently skip them.
- Before starting expensive work, inspect existing jobs and reuse verified artifacts/checks
  when their inputs are unchanged. Batch source changes into one full rebuild.
- Run at most one heavy local job at a time across this workspace. Do not overlap database
  generation, full tests, compression, and production builds. Do not stop another task's jobs
  without establishing ownership or authorization.
- If a heavy local run is necessary, explain why and run it sequentially with one worker/thread
  where supported. Avoid automatic all-core compression and high-memory compression settings
  locally. If required asset size/codec gates need those settings, package remotely instead.
- Prefer streaming reads, scoped SQL queries and bounded samples over loading multiple complete
  datasets into memory. Reuse one dev server and browser tab; avoid duplicate database loads.
- CPU priority (`nice`) does not limit RAM, and Node heap limits do not cap total process memory.
  Do not promise a memory ceiling without measuring and enforcing it.
- Use existing authorized CI for remote work; do not invent a cluster destination, incur new
  paid infrastructure, or publish unfinished changes merely to offload a check. If no suitable
  runner is available, report the deferred full gate and continue lightweight work.
