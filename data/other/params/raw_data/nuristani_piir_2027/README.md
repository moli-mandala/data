# Nuristani words: inherited or borrowed (`20270101-nuristani-piir`)

Until January 2027 every Nuristani word that Turner, Strand or another source connects with one of Turner's
headwords stood under that headword, with the remark that inheritance and borrowing are not told apart. Now an
inherited word stands under a Proto-Indo-Iranian form, and a loan says so and names the word it comes from
(Aryaman's decision, 2027-01-01).

| Words of Katë, Kamviri, Waigali, Tregami, Ashkun and Prasun | Count |
|---|---|
| inherited from Proto-Indo-Iranian | 5,523 |
| borrowed from Indo-Aryan | 5,579 |
| borrowed from Persian, Pashto and others | 391 |
| under a Proto-Nuristani form of Strand's that has no older origin | 811 |
| without an origin | 1,069 |

1,175 of these words are marked `uncertain`. Of the words that are either inherited or borrowed, between 42% and 54% are
inherited in each of the six languages (the Bashgali of the older books counted as Katë). (Counted in a trial build of
2 January 2027.)

This folder holds the 254 Proto-Indo-Iranian forms that Jambu lacked for this; 393 others were there already.
Which word goes where stands in `data/nuristani_origins.csv`, which is edited by hand and described in the main
`README.md`. `nuristani_origins.py` applies it in every build.

## How the words were sorted

The first of these that says something about a word decides:

1. Jakob Halfmann: *The Diversification of Indo-Iranian and the Position of the Nuristani Languages* (2025) and his
   Nuristani Etymological Dictionary (NurED).
2. Richard Strand's lexicon. It leads each of its words to an old form that is either Proto-Aryan (inherited) or Old
   Indo-Aryan and later (borrowed). Jambu had kept the forms and lost this difference. Data has two editions of the
   lexicon: `merge_redundant_strand_rows` in `make_cldf.py` joins a word of the older one with the same word of the newer
   one, whose origin counts.
3. English Wiktionary, for words that have a Proto-Nuristani or Proto-Indo-Iranian form there.
4. For the rest, words of the same entry and sound, read by Claude Opus 5.6. Sources with `claude-opus-5-6` name these
   readings, after the work that they rest on.

The sounds that decided, with the pages of Halfmann 2025:

| Sanskrit | Inherited | Loan | Pages |
|---|---|---|---|
| ś | *ts*; *s* in Ashkun, *z* in Prasun | *š*, *ś* | 43–45 |
| j, h from a palatal | *dz*, *z* | *j*, *h* | 43–45 |
| ṣ after i, u | *š* beside i, *s* after u | *ṣ* | 51–55 |
| ṣṭ | *št*, *st* | *ṣṭ* | 53–55 |
| sth, tth | *št*, *st* | *t* | 53–54, 84 |
| kṣ | *š*, *ts* | *c̣*, *ṣ*, *č* | 66–74 |
| ch | *ts*; *z* in Prasun | *č* | 71 |
| l in Katë | *r* | *l* | 87–89 |

Where none of them decides, the entry is marked `uncertain`: the likelier reading is the accepted link, and the other
one is kept as a second proposal. That is the case in every uncertain row of the table that has no note and cites only
Turner's entry and Claude; in the others the note or the cited page says who doubts it. Turner lists some words under
several entries; those were compared, so that one word has one origin everywhere. Strand's own reading is not followed
in some 160 entries, and the note says what it was. Where he writes “following T. 2682”, the number only tells where his
form would stand in Turner's book, which lacks it, and says nothing on the origin.

The surveys and older word lists (Liljegren, the survey of Northern Pakistan, Zoller, Grierson, Buddruss) had many
words without any link. 2,305 of them have one now:

* 1,629 get the origin that the same word has in another source;
* 525 lead to their parts. 222 of these are numerals, which count by twenties (Kamviri *dyy viʦa duʦ* ‘50’ is made of
  ‘40’ and ‘10’), and 236 are terms for relatives (Prasun *gəndar nan* ‘grandmother’ is made of ‘big’ and ‘mother’);
* 81 lead to the word that they are formed from;
* 70 lead straight to an old form or a source word.

Zoller's own proposals among them are marked `uncertain`. These links stand in the etymology files of their sources, with
`claude-opus-5-6` and a note such as “made of …” or “the same word as …”. Half of the words that are still without an
origin come from Zoller's book, a quarter from Grierson's survey, mostly short sentences and inflected forms.

## The 254 forms

| Source | Count | |
|---|---|---|
| Strand's lexicon | 157 | His Proto-Aryan forms, rewritten in Jambu's notation by the rule `house` in `build.py`; four by hand (`BY_HAND`). |
| English Wiktionary | 55 | Printed there as Proto-Indo-Iranian. `pages.csv` has the revision and the line of each page (dump of 1 December 2026). |
| Halfmann 2025 | 36 | Cited by page. |
| NurED | 6 | Cited by page and revision. |

Strand writes no laryngeals, and his forms stand here as he gives them: no form is Jambu's own. `data/strand_piir.csv`
does the same for the 205 Proto-Indo-Iranian forms that came in with his lexicon: 56 repeat a form that Jambu has
and lead to it, 149 get Jambu's spelling. Until now all 205 were spelled as if they were Sanskrit.

282 entries of Turner's stand under one of these forms or under an older one since this work (`data/cdial/etymologies.csv`);
there the Sanskrit and the Nuristani word continue the same formation. Where they only share a root, or the Nuristani
word is another formation, `cldf/comparisons.csv` leads from Turner's entry to the old form.

## Files

| File | Content |
|---|---|
| `etyma.csv` | One row for each new form: key, form, meaning, the form as printed, source with its place, remark. |
| `pages.csv` | The cited pages of English Wiktionary. |
| `build.py` | Checks the tables and, with `--install`, writes the forms and their entry texts. |

```
uv run python data/other/params/raw_data/nuristani_piir_2027/build.py             # check only
uv run python data/other/params/raw_data/nuristani_piir_2027/build.py --install   # write
```

The keys `npiir-NNN` are frozen: give a new form the next free number and never renumber.

## Rights

The publisher's page offers Halfmann 2025 under CC BY-SA 4.0
(<https://doi.org/10.29091/9783752003543>), but the imprint inside the PDF reserves the rights of use, text and data
mining among them. Therefore the repository has neither the PDF nor its text or word lists, only single etymologies,
each cited with its page, as in any etymological dictionary.

## Worth a second look

* Entry 11188 *vákṣas* ‘breast’. Ashkun *vāś* ‘belly’ fits an inherited \*wákšas-, but no such form is in print, so it
  is the one word that still stands under Turner's entry, as “Grouped with”.
* Numerals. Halfmann takes ‘seven’, ‘eight’ and ‘nine’ for probable loans, and ‘ten’ for inherited in Katë and Prasun
  only; Strand has all of them as inherited. Jambu follows Halfmann and marks the loans as uncertain.
* Words with *l*. Halfmann shows that Katë never kept an old *l*, and takes such words for loans. 29 entries that Strand
  has as inherited are uncertain loans here for that reason.
* 811 words stand under Proto-Nuristani forms for which Strand gives no older form, and so has Jambu.
* Seven of Strand's forms were matched in 2026 with an entry that only looks alike (`data/nuristani_cognates.csv`,
  `data/nuristani_borrowings.csv`): ‘egg’ with *ā́riya* ‘Aryan’ (1347-2), ‘spindle whorl’ with ‘turn’ (11547), ‘to lick’ with
  ‘defective’ (11053-3), ‘to chop’ with ‘movement’ (4684), ‘daytime’ with ‘hair of a foetus’ (4058), a causative suffix with
  ‘departure’ (481), and ‘at; if’ with ‘situated in’ (12702). Their rows here give the right origin.

Gates of `SOURCE_INGESTION_CHECKLIST.md` that do not apply: transcription profiles, dialects, concepts and grammar
tags (the package adds old forms and links, no attested words).
