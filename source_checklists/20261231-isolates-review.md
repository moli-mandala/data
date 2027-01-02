# Mohan's Nihali dictionary and de Silva's Vedda lexicon (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/isolates_2026/README.md); this is the review.

| | Mohan's Nihali | de Silva's Vedda |
|---|---|---|
| Source | Shailendra Mohan, *Nihali Dictionary*, Endangered Languages Archive, 2018, 38 pages | M. W. Sugathapala de Silva, *Vedda Language of Ceylon (Texts and Lexicon)*, Munich: Kitzinger, 1972, pp. 69–96 |
| Licence | none stated; only words and meanings are taken | in copyright; only words and meanings are taken |
| Citation key | `mohan2018nihali` | `desilva1972vedda` |
| Installed | `20261231-mohan-nihali.csv` (897 rows), `append_order` 190 | `20261231-desilva-vedda.csv` (514 rows), `append_order` 191 |
| Origins | `raw_data/nihali_links_2026/`, with the other Nihali sources | 322 words lead to Sinhala words and 35 to a Vedda word of another list, 33 of them uncertain |
| Profile | `conversion/mohan-nihali.txt`, new | `conversion/desilva-vedda.txt`, new |
| Tests | `tests/test_isolates_2026.py` | the same |

## Decisions to review

- **Short meanings.** Mohan's definitions are those of a learner's dictionary. Jambu has a short wording that
  agrees with the definition and with his Hindi equivalent; the definition stays in the audit.
- **34 names left out** of de Silva's lexicon: people, clans and places.
- **Phrases.** Of the phrases in de Silva's articles, 131 with a meaning of their own are in, linked to their
  headword; sentences are not.
- **The endings of Vedda nouns** (*-pojja*, *-tana*) have no origin. A noun leads to its Sinhala word alone.
- **Two slips of the books** are put right, with a note: Mohan defines *pãso* as “one more than three” and
  translates it as “five”; de Silva glosses *miimaññi* “buffalo” like *miimaññaa*, and it is the cow, as its
  ending shows (*gommaññi* ‘cow’ beside *gommaññaa* ‘bull’).

## Languages and dialects

Mohan's words carry the dialect tag of Jamod, with the coordinates of the town. De Silva names no places in the
lexicon. No new language.

## Quality

Every headword of Mohan was compared with the page image, and all of de Silva's lexicon was typed from it. Of
40 rows drawn at random (`mohan-nihali-sample.json`, `desilva-vedda-sample.json`), a second comparison with
the page images found none wrong in form, meaning or page.
