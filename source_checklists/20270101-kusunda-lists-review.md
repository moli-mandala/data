# Two older Kusunda word lists (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for survey wordlists. Details are in the
[package README](../data/other/forms/raw_data/kusunda_lists_2027/README.md); this is the review.

| | |
|---|---|
| Sources | Brian H. Hodgson, “Comparative Vocabulary of the Languages of the broken Tribes of Népál”, *Journal of the Asiatic Society of Bengal* 26 (1857), pp. 317–332, Kusunda column pp. 327–332; The Rosetta Project, “Kusunda Swadesh List” (2010) |
| Copies | archive.org, [1857](https://archive.org/details/journalofasiatic2689asia) and [2010](https://archive.org/details/rosettaproject_kgg_swadesh-1), SHA-256 in `kusunda-lists-manifest.json` |
| Licence | public domain; CC BY 3.0 |
| Citation keys | `hodgson1857kusunda` (250 rows), `rosetta2010kusunda` (324) |
| Installed | `20270101-kusunda-lists.csv` (574 rows), `append_order` 202 |
| Origins | `raw_data/kusunda_links_2026/`, with the other Kusunda sources: 411 links for 380 words; 38 more words belong to another word of the lists |
| Profiles | `conversion/kusunda-hodgson.txt`, `conversion/kusunda-rosetta.txt`, both new |
| Tests | `tests/test_hodgson_1857.py`, `tests/test_kusunda_links_2026.py` |

## Decisions to review

- **The Rosetta list names no sources.** It is a compilation. 214 of its 560 lines repeat Hodgson, some of them twice and in two spellings, and are left
  out. The others must come from the fieldwork of the twentieth century and stand under the name of the list, because
  the page or book behind a single line cannot be told.
- **‘My’ in words for the body.** *chining* ‘eye’, *toho* ‘tooth’ and about twenty others have the prefix *t-* or *ch-*, ‘my’. The form stands as
  printed, the meaning without ‘my’, and a note on the link says so.
- **Words that do not fit.** Hodgson's *gharáu* ‘thin’ is ‘hot’ in the later sources, and his *mang gni* stands for both ‘much’ and ‘round’. Nothing
  was corrected; the links are `uncertain` or missing.
- **Loans.** 19 words lead to an Indo-Aryan word, 6 of them `uncertain`. Hodgson marks five loans himself.

## Languages and dialects

All words are Kusunda. Neither list names a place or a speaker, so there is no dialect tag.

## Quality

Hodgson's column was typed from the page images and compared with two machine-read texts, and then the whole column was read against the
images a second time: one accent was missing (*ghígna* ‘two’). The 20 rows drawn at random (`kusunda-lists-sample.json`) agree with
their pages and lines.
