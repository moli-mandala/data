# Proto-Indo-Iranian parents for the Proto-Iranian layer (`20261231-piir-links`)

Jambu had 1,288 Proto-Iranian entries (701 verb roots of Cheung 2007, 587 lemmata of ESIJa, letters
a to h) with no parent, beside an Indo-Aryan half with its own Proto-Indo-Iranian layer. This package
joins them. Wherever a dictionary names an Indo-Aryan cognate without reservation, the Proto-Iranian
entry and the Indo-Aryan entry now descend from one Proto-Indo-Iranian etymon.
The one exception is \*bʰakš- ‘share’: Cheung does not name Sanskrit *bhakṣ*, and the comparison is
English Wiktionary's.

| Proto-Iranian entries | Count |
|---|---|
| linked to a Proto-Indo-Iranian etymon | 798 |
| doubtful, not linked (reason for each in `doubtful.csv`) | 147 |
| doubtful, kept as a second proposal (rank 2) under an etymon that exists anyway | 5 |
| no Indo-Aryan cognate named by Cheung or ESIJa | 338 |
| total | 1,288 |

The 798 entries fall under 651 etyma: 150 were already in Jambu (`20260827-wiktionary-piir`) and 501
are new (`piir-001` to `piir-501`).

## Where the 501 new forms come from

Every etymon has an entry text that names its source in words. `Basis` in `etyma.csv` is the first of
these that applies.

| Basis | Count | Meaning |
|---|---|---|
| `printed` | 222 | English Wiktionary prints this very form as Proto-Indo-Iranian. The scholarly works that the page credits (Mayrhofer's EWAia, Lubotsky 2011, LIV and others) are cited too. |
| `esija` | 126 | ESIJa reconstructs an "Aryan" (Proto-Indo-Iranian) form in the article. It writes no laryngeals and gives roots with two aspirates after the first is lost (Grassmann's law); the text says so where it matters. |
| `cheung` | 5 | Cheung prints an Indo-Iranian form. |
| `related` | 99 | The root of a printed Proto-Indo-Iranian word, or a printed root in another shape. |
| `fick` | 22 | Only Fick 1890 (Part II, the Aryan vocabulary) gives a form. It is rewritten in Jambu's notation. |
| `editorial` | 27 | No printed form was found. The form is Jambu's own and the entry text says so. |

The notation is that of the installed layer: `bʰ dʰ gʰ ć ȷ́ ȷ́ʰ č ǰ ǰʰ š ž w y H r̥`, no asterisk.
Only the Proto-Indo-European root is taken from Cheung, and only where Cheung prints one without a
question mark.

## Files

| File | Content |
|---|---|
| `etyma.csv` | One row per etymon: form, gloss, Proto-Iranian and Indo-Aryan entries, basis, sources, remark. |
| `doubtful.csv` | The 152 comparisons that were not accepted, each with its reason. |
| `derived.csv` | 124 Proto-Indo-Iranian verbs and nouns already in Jambu that are formed from one of the roots. `Indo_Aryan` names a CDIAL headword that descends from the word itself and not from the root. |
| `pages.csv` | Every cited English Wiktionary page: id, revision, date and the printed line. |
| `audit.csv` | Written by `build.py`: one row for each of the 1,288 Proto-Iranian entries with its decision. |
| `sample.csv` | 28 entries drawn at random (14 of Cheung, 14 of ESIJa), compared with the dictionary page. |
| `build.py` | Checks the tables and writes the installed files. |

```
uv run python data/other/params/raw_data/piir_links_2026/build.py             # check only
uv run python data/other/params/raw_data/piir_links_2026/build.py --install   # write
```

A second run changes nothing. The links need the identity registry (`data/form-identities.csv`, Git
LFS); `--registry` reads it from another place. The keys `piir-NNN` are frozen: give a new etymon the
next free number and never renumber.

## Links

* Proto-Iranian entry to etymon: `reflex`, rank 1, citing the page of its own dictionary, in the
  sidecar of that dictionary (`20261025-cheung-ediv.csv`, `20261025-esija.csv`): 798 links.
* Indo-Aryan entry to etymon: `reflex`, rank 1, citing the Cheung and ESIJa pages that make the
  comparison, in `data/cdial/etymologies.csv`: 614 links, of which 48 stood already and 29 raise a
  second proposal of the Wiktionary layer to the accepted parent. The child is the CDIAL `√` root
  where there is one, otherwise the CDIAL headword. In two cases the headword hangs from a noun that
  is formed from the root: *vadhū́-* from \*wadʰúHs, *dūrá-* from \*duHrás. For 123 etyma the Sanskrit
  cognate has no entry in Jambu, because CDIAL lists only words that live on in later languages; the
  entry text of the etymon names it.
* Installed verb or noun to its root: `derived`, rank 1, citing the page of the word, in
  `20260827-wiktionary-piir.csv`: 124 links.
* Four links are removed, which spelling alone had made. CDIAL 1 *a-* is the pronoun ‘this’ and had
  stood under the negative prefix \*a- and the augment \*Há-. It now stands under \*Ha- ‘this’. CDIAL
  7030 *nas²* is the pronoun ‘us’ and had stood under \*náHs ‘nose’. CDIAL 12341 \*śarva is a horned
  animal and had stood under the god \*Ćarwás. (The last two were found in January 2027.)

No link points to the Proto-Indo-Iranian forms of Strand's lexicon. They stood under Indo-Aryan entries
when this package was made; since January 2027 `data/strand_piir.csv` leads each that repeats an etymon to it.

Running the importer of the Wiktionary layer again proposes the 29 raised links a second time, and the
four wrong ones. Run `build.py --install` after it: it drops them.

## Checks

* Every form was tested by script against the regular sound changes to Iranian and to Sanskrit. The
  exceptions are ablaut, moved laryngeals and notation, or are explained in a remark.
* All cited Wiktionary pages were read from the official dump of 1 December 2026, not from memory:
  each printed form stands in the recorded section and is labelled Proto-Indo-Iranian there.
* ESIJa's Aryan forms were read in the text layer of the scan and typed by hand. Cheung's come from
  the decoded text of the PDF, Fick's from the text layer of the archive.org scan.
* `tests/test_piir_links.py` holds the counts, the locators, the graph rules and a fixed sample.

Gates of `SOURCE_INGESTION_CHECKLIST.md` that do not apply: transcription profiles, dialects,
concepts and grammar tags (the package adds etyma and links, no attested forms).

## Worth a second look

* The 27 `editorial` and 22 `fick` forms.
* The laryngeal in \*Hwar- ‘to cover’ and \*Hwar- ‘to ward off’, where English Wiktionary prints \*war-.
* `doubtful.csv`: a "yes" to any row needs one more entry in `etyma.csv`.
