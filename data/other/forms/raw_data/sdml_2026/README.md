# SDML lexical export, 2026-09-11

Official source: https://sdml.ac.in/data-analysed (Deccan College and Rajya Marathi Vikas Sanstha). Website declares CC BY-SA 4.0; see archived home.html. Snapshot hashes and exact download URLs are in snapshot.json. The export page combines lexical.csv with database.json; the latter is empty in this snapshot. data.js is archived for label comparison. Fieldwork dates and sound inventory are in methodology.html.

Run `python data/other/forms/raw_data/sdml.py` from the data repository for a proposal, then `--install`. No network needed. The importer checks all snapshot hashes. The immutable local key is source + district/taluka/village + export column + within-cell response position. Village spelling and positions are pinned to this release; future updates must reconcile against this snapshot rather than regenerate keys after reordering variants.

The methodology describes 277 surveyed villages, but the downloadable lexical snapshot exposes 271 rows; no data for the six absent sites are invented.

271 village rows × 73 response columns = 19,783 cells. The website's 69-feature map is not the same dimensionality as this export. 47,956 comma-delimited tokens yield 47,317 attestations, 606 missing-response tokens (empty/NA/dot), and 33 unresolved alternative/parenthetical/malformed tokens held outside the installed CSV. 269 villages have usable forms. Bhose (Sangli/Miraj) and Gondia (Gondia/Gondia) have no usable responses. All 271 source localities are registered beneath Marathi (`M`), with source coordinates (quality A); the survey samples Marathi as mother tongue or village contact language. Do not infer individual donor languages from this aggregated export.

Each exported column is preserved in keys and locators, including separate broom stimuli and male/female kin terms. Glosses follow export column identifiers/headers because several frontend data.js kinship labels are copy errors. Roof and bolt stimulus distinctions are retained. The importer infers no POS, gender, donor, or cognacy, and words given for the same thing are not linked for that alone; what each word is and where it comes from is decided in the two tables described at the end. Native script is absent from this export and is not manufactured by matching to the map's variant list.

Original and Phonemic retain NFC source transcription: SDML describes it as IPA but uses Indological c/j (dental) versus č/ǰ (palatal). The sdml profile preserves these distinctions, converts g-shaped IPA ɡ to g and š to ś, composes underdots, and preserves aspiration and rare symbols. 37 forms with unusual characters retain the source reading with `uncertain` and a typed audit reason. Ambiguous alternative notation is excluded rather than expanded by guessing its scope. No OCR.

Audit contains every token, raw complete cell, original token, concept, site, frequency list, accepted count only when lists align, status and typed issues. 2,254 tokens have unavailable/unmatched frequency lists; these never get guessed counts. Repeated identical responses remain separate stable source attestations. Seeded 20-record inspection found 0 material parsing errors; sample-review.json documents edge cases.

No audio, narrative or grammatical dataset is included. Browser database refresh is a separate user-triggered step.

## Origins

The survey says nothing about where its words come from; the links in `data/other/forms/etymologies/20260911-sdml.csv` were worked out by Claude Opus 5.6 and name it as their source, after the dictionary that has the word. `origins.py` writes them from two tables:

- `origin_words.csv` lists the 293 dictionary words that the answers belong to, nearly all of them in Molesworth or Turner, each with its place in the book and its own origin. A word without an origin there serves as the main form of the survey's words.
- `origin_forms.csv` says for each question and each form that was heard which of these words it is. A compound has several: pʰulʣʰāḍu 'broom' is pʰūl 'flower' and ʣʰāḍū 'broom'.

Where a village gave the same answer twice, the build joins the two, which leaves 45,868 words. 41,581 of them have links there, and 37 more in Jambu's own cognate sets (`data/cognate-sets`), nearly all of them dʰākṭā and dʰāklā 'small' in `j23`. 799 links are `uncertain`, and their notes say why. Some 3,900 words stay open because no dictionary explains them, such as dʰopā 'colocasia leaves', bakkaḷ 'many', kavelu 'tiled roof' and gʰoḷ 'broom'. Some 350 more are words of Hindi such as kuṇḍī 'hasp' and bʰānjā 'sister's son'. McGregor's dictionary has them, and they get their links once the tables have been rebuilt with it. Twelve source words of loans that Jambu lacked are in `data/other/params/20270101-marathi-survey-loan-donors.csv`: nine English ones and three Portuguese kinship terms.

`python data/other/forms/raw_data/sdml_2026/origins.py` compares the links with the tables, and `--install` writes them. To change an origin, change a table and run it again.
