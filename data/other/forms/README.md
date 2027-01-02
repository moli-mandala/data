Every `*.csv` directly in this directory is ingested as a lexical source. Its per-source settings
(transcription profile, dedupe rule, excluded languages, reference metadata, …) live beside it in
`<same stem>.yaml`; the schema is documented in `source_meta.py` at the repo root and the file is
required for every source. Curated etymology
decisions for a source live beside it in `etymologies/<same stem>.csv` (schema
`Form_ID,Etymon_ID,Kind,Rank,Status,Source,Notes,Pos`, keyed by persistent form ID); see
`etymology_assignments.py` at the repo root. `etymologies/_pending.csv` is an inbox that the build
files automatically.

Format for the CSVs, which have no header. A list of words needs only the first eight columns:

1. `Language_ID`
2. `Parameter_ID`: the entry that the word goes back to (`13917`, `d1234`), empty if none is known
3. `Form`
4. `Gloss`
5. `Native`: native script
6. `Phonemic`: IPA
7. `Notes`
8. `Source`
9. `Cognateset`
10. `Etymology`: what the source says about the origin
11. `Entry_Key`: a permanent name for the row within its source
12. `Variant_Of_Key`: the word that this is another form of, by its `Entry_Key`
13. `Borrowed_From_Key`: the word that this was borrowed from, by its `Entry_Key` or as `id:13474`
14. `Derivation_Parent_Keys`: the words that this is formed from, with `|` between them
15. `Tags`
16. `Link_Source`: who made the link in column 2, 12, 13 or 14, if the source itself does not

Where homonyms share one `Entry_Key`, columns 12 to 14 name the first of them by the key alone and any other as `key#word`,
with the word as column 3 has it: `bashir:khowar:4f93048283#nar²` is Khowar nar² 'male', not nar¹ 'mouth'.

`SOURCE_INGESTION_CHECKLIST.md` says more about columns 1 to 15. `Link_Source` is written like `Source`, with keys from
`cldf/sources.bib` and `;` between them, and goes into the column `Source` of `cldf/edges.csv`:
`CDIAL[13917];claude-opus-5-6` for a link that Claude Opus 5.6 worked out with Turner's help, `claude-opus-5-6` for one that no
book supports. An empty `Link_Source` says nothing about who made the link, since most older rows have none. A row in
`etymologies/` with the same word, parent and `Kind` adds the `Source` of such a link without a change to the CSV. It does not
replace a `Link_Source`.

Some importers write the file in `etymologies/` of their source themselves. They keep what was added there later for words
that they leave without a link (`with_later_rows` in `etymology_assignments.py`). For a word that they link themselves, a
later row stays only if its note begins with `Turner has the same word`: he lists that very word, in the same language and
spelling, in another entry or in a second one.

\d+.*?[ɦh]\n