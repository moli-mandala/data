# Dated texts

Dictionaries of old languages name the texts that they know a word from: Turner's *RV.*, Sheth's *उत्त*,
Tulpule's *Jñā.* The two tables here say which text each sign stands for and when that text was written.
`attestations.py` joins them with the citations of the dictionaries, so that a word gets the years of the
earliest text it is cited from. Both tables are edited by hand.

## `texts.csv`, one row per text

| column | content |
|---|---|
| `ID` | short name, for example `rigveda` or `inscription-kudal-1` |
| `Title`, `Author` | in the romanisation of Turner's dictionary for all languages: *r̥* and *ṁ*. Tamil names follow the Tamil Lexicon (*Kampaṉ*, *Tirukkuṟaḷ*), those of modern authors their own spelling. The site lists the texts by these |
| `Language_ID` | the language of the text, by its ID in `cldf/languages.csv`. In the *Dictionary of Bhakti* and in Sen, whose entries have words of several languages, a citation counts only for the words of this language |
| `Kind` | `text`, `commentary`, `inscription`, `grammar`, `lexicon`, `poetics`; `corpus` for a collection that is cited as one, such as the Khotan Dharmapada; `genre` for a sign that names a kind of text, such as *Kāv.* for "Kāvya" |
| `From`, `To` | the years between which the text was written, as the source of the date gives them. Years before the common era are negative, and there is no year 0: "8th to 6th century BCE" is −800 to −501, "5th century" is 401 to 500 |
| `Circa` | `c.` if the source gives a single year as approximate |
| `Date_Source` | the work that the date comes from, with its page: `winternitz1963[53]`. Its key is in `cldf/sources.bib` |
| `Note` | why the text has this date, or none. The site prints it on the text's page, so it has to make sense there |

Rules for dates:

- Every date comes from a published work and is cited. A text that no source at hand dates stays
  without a date. It is not guessed from its language or genre. The one exception is a handful of Vedic sūtras
  (`manava-srautasutra`, `kausikasutra` …), which get the range of the dated Śrauta- or Gr̥hyasūtras.
- A date may rest on the author's lifetime, on another work of the same author, or on a parallel text. The
  note says so.
- A text that grew over centuries gets the whole period. A text whose parts are cited by one sign gets the
  period of all parts.
- Texts and their commentaries are separate rows, because a commentary can be a thousand years younger.
- Vikrama years minus 57 to 56 give years of the common era. Some handbooks mix the two up, and the note
  says where that matters.

## `sigla.csv`, one row per sign

| column | content |
|---|---|
| `Source` | the dictionary, as its key in `cldf/sources.bib` |
| `Siglum` | the sign as the dictionary's citations have it. `*` means every word that has this source, be it the first or a later one in its `Source` cell |
| `Text_ID` | the text. Blank if the sign does not name one, and then the note says what it is: a modern handbook, a journal, an inscription that cannot be identified |
| `Language_ID` | only with `*`: the rule holds for the words of this language |
| `Note` | |

Sheth's signs are the abbreviations of his list with `-` for a blank, as in the tags of his words
(`Sheth:उप-पृ`), and `:commentary` after those that he marks as a commentary.

## Adding a dictionary

1. Let its importer write `data/other/forms/raw_data/<source>/citations.csv` (or `citations.csv.gz`) with
   the columns `Entry_Key,Siglum,Locator`, one row per citation. `Entry_Key` is the key of the word's row in
   the source CSV. A word whose key ends in `:v2` or `:variant:2` shares the citations of its entry
   unless it has its own. A fourth column `Role` is for citations that do not show the word itself, such as
   those of a compound; rows with a role are not used.
2. Add its signs to `sigla.csv`, and texts that are not here yet to `texts.csv`. If all words of a source
   come from one text, a single line with `*` is enough.
3. Run `uv run python attestations.py` on built tables. It lists signs that have no line in `sigla.csv`,
   and `tests/test_attestations.py` fails if there are any.

Four older importers keep their citations in tables of their own. `attestations.py` has a small reader for
each of them.

## Where the citations of the present dictionaries are

| dictionary | words | citations are in |
|---|---|---|
| CDIAL (Old Indo-Aryan) | headwords and forms named beside them, without the reconstructed ones | tags such as `RV`, and the entry itself |
| Sheth, Prakrit | all | tags such as `Sheth:उत्त` |
| Tulpule and Feldhaus, Old Marathi | all | `tulpule_1999/citations.csv.gz`, read by `tulpule_citations.py` |
| Callewaert, *Dictionary of Bhakti* | all | `callewaert_bhakti_2009/audit.csv.gz` |
| Rhys Davids and Stede, *Pali–English Dictionary* | those with a passage that has the word itself, some 16,500 | `pts_pali_1921/citations.csv.gz` |
| Sen, Old and Middle Bengali | all | `sen_bengali_1971/records.csv` |
| *Candrakānta Abhidhāna*, Assamese | those that it quotes from a text, some 2,200 | `candrakanta_assamese_1987/citations.csv` |
| Praharaj, *Purnnachandra Ordia Bhashakosha*, Odia | those that it quotes from a text, some 14,200 | `praharaj_odia_1931/citations.csv.gz` |
| Macdonell, *A Sanskrit-English Dictionary* | those for which it names one of five Vedic texts (RV., AV., VS., TS., ŚB.), some 1,350 | `macdonell_sanskrit_1893/citations.csv` |
| Gandhari.org | all | `20260805-gandhari-org-audit.csv` |
| Sircar, inscriptions | those with a reference to a dated corpus | `sircar_ieg_1966/audit.csv` |
| Kittel, *Kannada–English Dictionary* | all | `kittel_kannada_1968/citations.csv.gz` |
| Uchida and Rajapurohit, *Kannada–English Etymological Dictionary* | those that it quotes from a text, some 1,200 | the `Source` cell of the word: `keed-pb[Pb.10.76]` after the dictionary's own key. Each such key has a line with `*` |
| Shackle, *A Guru Nanak Glossary*; Paranavitana, *Sigiri Graffiti*; Andersen on Asoka; the *Old Avestan Dictionary*; CDIAL's Asokan, Niya, Kharoṣṭhī and Khotan Dharmapada words; DEDR's words of the Pampa-Bhārata, the *Bhāṣākauṭalīyam* and the Old Telugu inscriptions; Maniku's Old Dhivehi; Cheung's Old Persian | all | one text for all words of the source, or of one language in it |

`sigla.csv` also has the signs of dictionaries whose import is not finished: Grierson's Kashmiri dictionary
(`grierson1932kashmiri`), the *Tamil Lexicon*
(`madras-tamil-lexicon`), Gundert's Malayalam dictionary (`gundert1872`) and Mewaram's Sindhi dictionary
(`mewaram1910`). Texts that only these cite have no words yet.

One citation in seven of the *Tamil Lexicon* names a commentary or an editor's note, not the text: `பரிபா.
5, 11, உரை` is Parimēlaḻakar's commentary, some eight hundred years younger than the Paripāṭal. Its signs
therefore keep the word that says so (`பரிபா. உரை`, `திவ். வ்யா.`, `சிலப். அரும்.`), and those that end in
`குறிப்பு`, a modern editor's note, name no text.
