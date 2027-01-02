# Jambu's own cognate sets

Words that belong together and that no entry of Turner's dictionary (CDIAL), of the Dravidian Etymological Dictionary (DEDR) or of
another published list covers. Aryaman Arora decided on 2027-01-01 that Jambu gives such words sets of its own, and that every
new Indo-Aryan set gets a reconstructed ancestor, Middle or Old Indo-Aryan, that the sound laws allow.

## When words get a set

All of this has to hold:

1. At least two languages have the word. Where only neighbours have it, one may have taken it from the other, and the set says so.
2. The words come from one old form by the sound laws of their languages (see "The ancestor"). The set names what does not follow.
3. They mean the same, or the change of meaning is known from other words.
4. No entry fits. Look at Turner's second headwords, at the words in his brackets and at his cross-references, too. Then look at the
   older sets outside Turner (`data/other/params/extensions_ia.csv`, `data/other/params/20260911-mewari-families.csv`) and at the Hindi
   words that stand as entries because Munda or Dravidian languages borrowed them. A dictionary that gives an origin may be right:
   Platts, McGregor, Praharaj and Turner's Nepali dictionary of 1931 often name one that CDIAL lacks.
5. The word is no loan from a known source. Persian, Arabic, English and learned Sanskrit words go to the word that was borrowed
   (`Kind` `borrowed`), and a word formed from a word with an entry goes to that (`derived`, `component`).

Only words that hang on nothing yet are linked to a set. A spelling variant or a formed word follows its base word and needs no link
of its own.

Words of another family are linked with the `Kind` `borrowed`, and with the `Status` `uncertain` where it is open who had the word
first. If both families have it in many languages, each gets its own set, and a row in `data/manual-cross-family-comparisons.csv`
with the direction `undetermined` joins the two.

Munda, Burushaski and the Tibeto-Burman families have their own tables in `data/reconstructions/`. Their new sets stay there.

## The ancestor

`sound_laws/indo-aryan.laws` decides, not the look of the words: run the laws on the form, and compare what they give with every word
of the set. The engine that runs them is in `src/lib/laws/` of the app's repository.

1. Look for an attested ancestor first, in Monier-Williams for Sanskrit, in Sheth for Prakrit and in the Pali Text Society's dictionary.
   Its meaning has to fit, too. Words that only Sanskrit lexicographers have may be made from the Prakrit word.
2. Otherwise reconstruct one. It is Middle Indo-Aryan (`MIA`) where the words say nothing about an older stage: *\*bēllika* 'friend',
   not a guess at the cluster before its *ll*. It is Old Indo-Aryan (`OIA`) where they do. Lahnda, Punjabi and Sindhi keep a long vowel
   before two consonants, which Middle Indo-Aryan had shortened, so *khāḍī* 'chin' needs *\*khāḍḍa*. A cluster such as *rd* and a word
   with a clear Sanskrit origin need the older stage, too.
3. The form need not explain every word. Loans between neighbours are common: a short vowel before an old double consonant is regular in
   Punjabi, and in Hindi, Marathi or Gujarati it shows a word from there. `Reason` says what does not follow, and why.
4. Where no form explains the words of two languages, or those of one where only one has laws, the set has none, and `Reason` says so.
   That is so for words that imitate a sound, and for names of goods and fashions that spread in modern times.

## Number

A set has a number of its own, `j1`, `j2` and so on. It stands for the set everywhere: in the address of its page, beside its
headword, and as `Etymon_ID` in every list of links, like a number of Turner's or the DEDR. A new set takes the next free number.
A number is never given twice, and the row of a set is never deleted. If the words turn out to belong to another entry, put the
number of that entry into `Merged_Into`, and into `Etymon_ID` of the words. The next build writes the two numbers into
`cldf/old-addresses.csv`, so that the old address leads there.

## Files

Each batch of sets has two files, so that two pull requests do not touch the same one. `uv run python cognate_sets.py` checks them, and
lists the words that leave something else for their set.

`<batch>.csv`, one row for each set:

| Column | Content |
|---|---|
| `ID` | the number |
| `Language_ID` | `Indo-Aryan` or `PDr`, as for the entries of Turner and the DEDR |
| `Word` | one of the words, the oldest or the most conservative, in Jambu's spelling (`Form` in `cldf/forms.csv`). A spelling variant of one will do, too. It heads a set that has no ancestor, with the tag `not-reconstructed` |
| `Word_Language` | the language of that word. A Sanskrit one (`Sk`) need not be among the words of the set |
| `Form` | the ancestor, which heads the set. With a star it is reconstructed and gets the tag `jambu-reconstruction`; without one it is attested in Sanskrit, Pali or Prakrit (`Sk`, `Pa`, `Pk`), and `Word` has the same word. Empty if the words allow none. Jambu writes *ŋ*, *ḣ*, *r̩*, *ē*, *ō* and *kʰ* where others have *ṅ*, *ḥ*, *r̥*, *e*, *o* and *kh* |
| `Stage` | `OIA` or `MIA`, for the ancestor of an Indo-Aryan set. The page of the set names it |
| `Decision` | what Aryaman says about the ancestor: `accepted` or `rejected`. Until then it is empty, and the ancestor heads the set. A rejected one does not |
| `Gloss` | the meaning |
| `Source` | who stands behind the set, see below |
| `Reason` | why the words belong together, what does not fit, and what has been said about their origin, in Markdown. The page of the set shows it |
| `Merged_Into` | see above |

`<batch>-words.csv`, one row for each word, with the columns of the etymology sidecars (`data/other/forms/etymologies/`), which
the build reads in the same way. `Notes` begins with the language and the word. `Etymon_ID` may also be the address (`f_…`) of one of
the older sets outside Turner.

Words of later sources go into the sidecar of their own source, as for every other entry.

A batch need not wait until a rebuild has put its words into the tables. A trial build (`make forms`) gives the address of a word whose
source came in after the last one, and the check finds such a word in the file of its source. It does the same for a word that the source
has corrected since. Until the rebuild, the address holds only as long as the word keeps its key and its row in the file.

## Words that move

`moved-words.csv` belongs to no batch. It has the words that Jambu puts somewhere else than their source does: into another entry of
Turner or the DEDR, or to the word that was lent. Aryaman decides on them, as on the sets. The columns are those of the other files of
words.

- All files in this folder count before the sidecar of the source and before the link in the source's own file. Both stay as they are,
  because they hold what the source says.
- A word has all its origins from here. A row of rank 1 has the new one. Where the one that the source gives stays possible, a row of
  rank 2 repeats it. What the source says about the formation of the word (`derived`, `component`) stays without a row.
- `Notes` begins with the language and the word, in the spelling of the source or of Jambu, and says why the word moves. `Source` names
  the published work that supports the new origin, then who proposed it.
- A row of rank 1 with the `Status` `rejected` takes away the origin that the source gives, and the word has none then.

## Who proposed it

A set, an old form or an origin that Claude worked out names the exact version as its source. `cldf/sources.bib` has one entry
for each version, and its key is the name of the model: `claude-opus-5-6` for Claude Opus 5.6. This holds for the whole database:

| What | `Source` |
|---|---|
| the dictionary itself says it | the dictionary alone: `CDIAL[13917]` |
| Claude worked it out, and a published work supports it | the work with its page, then the version: `CDIAL[13917];claude-opus-5-6` |
| Claude worked it out with the sound laws of `data/reconstructions/` | `jambu2026munda`, whose entry in `cldf/sources.bib` names the version. A later version adds its own key |
| Claude worked it out from the words alone | `claude-opus-5-6` |

A link that stands in the file of a source itself (`Parameter_ID`, `Variant_Of_Key`, `Borrowed_From_Key`, `Derivation_Parent_Keys`)
names the version in the 16th column of its row, `Link_Source`, in the same form. An empty one says nothing about who made the link.

Claude finds its version in its own instructions, never by guessing. In older rows the version comes from the commit that added them,
and where the commit names none, the row stays as it was. `jambu_editor` in `cldf/sources.bib` and `editor` in the settings of a
source name the version, too: `Aryaman Arora and Claude Opus 5.6`.
