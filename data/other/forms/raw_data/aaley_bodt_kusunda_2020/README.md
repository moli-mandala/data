# Aaley--Bodt Kusunda 250-concept wordlist

This package freezes Lexibank `aaleykusunda` v2.1 at commit
`09b1e8d0c19e4f9c69352e4abee500212830f396` (release DOI
`10.5281/zenodo.13149034`, CC BY 4.0). It derives from Uday Raj Aaley and
Timotheus A. Bodt's 2019 elicitation, published in 2020 as *New Kusunda data: A
list of 250 concepts*. The source audio/PDF deposit is DOI
`10.5281/zenodo.3377537` (CC BY-NC-SA 4.0).

## Scope and modeling

All 662 v2.1 CLDF lexemes are installed. The source has 250 prompt records and
three columns of lexical evidence: Gyani Maiya Sen Kusunda, Kamala Khatri (Sen
Kusunda), and the authors' tentative ground-form reconstruction.

- The 451 words of the two speakers are the rows of
  `data/other/forms/20260901-aaley-bodt-kusunda.csv`. Speakers are provenance,
  not dialects; all rows therefore use canonical `Language_ID` `Kusunda`.
- The 211 ground forms are 203 entries of Proto-Kusunda (`PKus`, `pkus-1` to
  `pkus-250`, numbered like the prompts) in
  `data/other/params/20260901-aaley-bodt-kusunda.csv`. Until 2026-12-31 they
  stood among the words of Kusunda; their old addresses lead to the entries
  (`data/other/form_aliases/20261231-kusunda-ground-forms.csv`). Where the
  authors give the same ground form for prompts of one word, the prompts share
  an entry (`SAME_WORD` in the importer: ‘rain’ and ‘water’, ‘earth’ and ‘mud’,
  ‘good’ and ‘correct’, ‘feather’ and ‘wing’, ‘he/she’ and ‘that’, and ‘ice’,
  ‘snow’, ‘frost’ and ‘hail’).
- The authors' remarks on a ground form stand on its entry
  (`data/other/entry_texts/20260901-aaley-bodt-kusunda.csv`).

The audit contains exactly 750 rows, one per prompt x source-lect cell. Of
these, 662 map to released forms and 88 are blank or source-marked missing.
Full upstream `Value`, selected `Form`, segments, raw source cells, comments,
speaker mapping, and source-local CLDF IDs are retained. The six form-selection
repairs declared by the release remain frozen in `snapshot/lexemes.tsv`.

`Parameter_ID` holds the entry of the ground form that the source gives for the
same prompt: 397 words. The other 54 are words for which the authors reconstruct
nothing, words that differ from the ground form altogether (`OTHER_WORD`) and
words that the source marks as Nepali (`< NEP`); these last lead to the Nepali
word itself, in `../kusunda_links_2026/` and the etymology file. Four words with
a doubtful remark, such as “but told by Uday!”, carry `uncertain`.

## Transcription

The source uses Unicode IPA with syllable dots, IPA length `ː`, explicit dental
stops, dental versus palatal affricates, palatalization, nasalization, and
creaky voice. `conversion/kusunda-aaley-bodt.txt` removes syllable dots,
converts IPA length to Jambu macrons, maps dental stops to unmarked `t d`, maps
palatal affricates `ʧ ʤ` to `c j`, keeps dental affricates `ʦ ʣ`, maps IPA glide
`j` to `y`, and preserves the source's vowel-quality, uvular, nasalization, and
creaky-voice distinctions. Source IPA remains separately available in both
`Original` and `Phonemic`.

## Reproduction

Preview without installing:

```bash
uv run python data/other/forms/raw_data/aaley_bodt_kusunda_2020/import_kusunda.py
```

Install the dated CSV and checked-in audit:

```bash
uv run python data/other/forms/raw_data/aaley_bodt_kusunda_2020/import_kusunda.py --install
```

The importer verifies every frozen upstream checksum before writing output.
Its seeded 20-row sample (`20260901`) is marked in the audit; all 20 selected
rows were compared across the raw TSV, released CLDF, installed fields, and
rendered source table with zero material errors.

## The other Kusunda sources

Watters (2006), *Notes on Kusunda Grammar*, Appendix A, and Aaley (2021),
*Kusunda Gipan*, have packages of their own beside this one. Their words lead to
the entries of this package through `../kusunda_links_2026/`.
