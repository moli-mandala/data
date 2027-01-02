# Platts, *A Dictionary of Urdū, Classical Hindī, and English* (1884)

John T. Platts, *A Dictionary of Urdū, Classical Hindī, and English* (London: W. H. Allen & Co., 1884). Citation
key `platts1884`.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/platts/>, 1,254 pages saved on 31 December 2026 and used with permission
  via the SARVA project. The book is in the public domain. `articles.jsonl.xz` has every article as DSAL gives it;
  the site's pages are not in this repository.
- **Print:** the scan at archive.org,
  <https://archive.org/details/platts-a-dictionary-of-urdu-classical-hindi-and-english-1884>. It shows another
  printing than the one that DSAL typed: before about page 175 some origins are shorter or worded otherwise
  (72/12, 78/59, 131/46).
- **Included:** the whole dictionary, pages 1–1254: every headword with its other spellings, and every compound or
  phrase that the book gives a word class.
- **Excluded:** the preface and the lists of abbreviations, which were read for the marks and the sounds. The 9,072
  phrases without a word class have no row of their own; they stand in the full text of their article.

`72/12` is the twelfth article on DSAL's page 72. A page of DSAL is a printed page, but an article that runs over a
page break stands on the page where it ends.

## Files

| file | what it is |
|---|---|
| `extract.py`, `pages.csv`, `articles.jsonl.xz` | cuts the saved pages into articles; the checksums of the pages; the articles |
| `articles.py`, `parse.py` | apply the corrections; split an article into headwords, origin, word class, senses and compounds |
| `scripts.py`, `spelling.py` | compare the three scripts; clean up the spellings and choose the sound profile |
| `profiles.py`, `exceptions.py` | write the two sound profiles; words in which two letters are two sounds |
| `describe.py`, `origins.py` | make tags, short meanings and article texts; read the brackets on origin |
| `refer.py`, `relate.py`, `lookup.py`, `entries.py` | read the references between words and find the words that they name |
| `match.py`, `cited.py`, `regular.py`, `link.py` | find a word in CDIAL, or its Persian or Arabic source in Jambu |
| `rows.py`, `outputs.py`, `import_source.py` | make the rows; write the files; the command |
| `audit.jsonl.gz` | every article: its rows, its corrections, how its link was found or why it has none, and what was left out |
| `manifest.json` | counts, checksums, scope and the rounds of review |
| `sample.csv`, `sample-review.csv` | the last random sample and its review |

```sh
make ingest SOURCE=20261231-platts-urdu
```

writes both files of rows, both sidecars and the article texts in about three minutes. It needs neither the network
nor the saved pages, but the real `cldf/forms.csv` and `cldf/edges.csv` (Git LFS), where it looks up CDIAL's Hindi
words. The installed links were made with version 49 of the tables (commit b72122b4; `links_made_with` in the
manifest). Run again on other tables of CDIAL, the importer can find other links; `audit.jsonl.gz` says for each word
by which rule it was linked.

### The tables

What was decided by reading stands in these tables. `p0072:e012` is article 72/12, `p0072:e012:compound:3` the third
compound in it. The importer stops if a table names a word or a text that it does not find, or names one twice.

| table | rows | what it holds |
|---|---:|---|
| `corrections.csv` | 2,279 | passages of DSAL's text: `Find` becomes `Replace`. Some 930 are misspelled compounds and 361 Devanagari letters in the origins; the rest are lost commas, brackets and dots, æ typed for œ, words typed twice or torn in two, and the like |
| `word_corrections.csv` | 732 | English and Latin words that DSAL mistypes |
| `headword_corrections.csv` | 1,766 | spellings of headwords: 802 roman, 663 Devanagari, 301 Arabic script |
| `letter_corrections.csv` | 145 | language letters: 83 that the book leaves out, and 62 that are wrong |
| `meanings_by_hand.csv` | 282 | short meanings written by hand |
| `homonyms_by_hand.csv` | 305 | which of several words of one spelling a reference means |
| `same_word_by_hand.csv` | 472 | whether two words that the book calls equal are one word (`yes`) or two synonyms (`no`) |
| `sources_by_hand.csv` | 1,968 | the word of this dictionary that a word is formed from or a variant of, where the book says so in words that no rule reads |
| `sources_by_form.csv` | 4,168 | the same where the book does not say it: the word is its base with a regular ending or prefix (*lambāʼī* from *lambā*) |
| `links_by_hand.csv` | 4,255 | links to CDIAL, to DEDR, to Jambu's own sets (*kad* 'when', j40) and to Persian and Arabic words, each with its reason; `Source` names the works behind it. 694 lines name only the language that a loan comes from, and 99 say that a word has no link. Compounds and second forms get a link only here |
| `link_notes.csv` | 28 | status, source and note of single links in the sidecar; 27 are uncertain, most of them because McGregor gives them with a "perhaps" |

## From articles to rows

DSAL lists 56,282 entries. Two of them hold further headwords in their text, three in all (`1010:e017:b`).

| `Entry_Key` | rows | what it is |
|---|---:|---|
| `platts1884:p<page>:e<number>` | 56,285 | the first spelling of a headword |
| `…:variant:<n>`, `…:alternate:<n>` | 9,634 | its other spellings |
| `…:compound:<n>` | 27,850 | a compound or phrase inside the article |
| `…:compound:<n>:variant:<n>`, `…:alternate:<n>` | 4,443 | the other forms of a compound |
| | **98,212** | |

- **Two files.** The book writes *sh* for both ष and ش, and *th* for both थ and for ت with ہ. The scripts beside a
  word show which is meant, so the rows are divided over two sound profiles: 70,247 in `20261231-platts-urdu.csv` and
  27,965, mostly Persian and Arabic words, in `20261231-platts-urdu-persoarabic.csv`.
- **Other spellings** are variants (`variant`) if they are forms of the same word. If not, the row is an `alternate`
  with the note "= X". A spelling that Jambu writes like the first one has no row. A noun or adjective that the book
  equates with a verb (*rokan* "(i.q. *roknā*)") is formed from the verb and no second form of it.
- **Braces.** Where the book joins headwords with a brace, DSAL repeats the article for each of them. Each has its
  row, and the first one the article text. The others are variants of the first if they are forms of one word; an
  arabicized word is a variant of its Persian form (*zīj* of *zīć*). Compounds hang on the headword that they
  contain. Where the article refers to several words, each headword takes the one that it resembles most.
- **Compounds.** A compound printed in two articles, or that is a headword too, has one row (1,667 cases). The book
  shortens second forms (*pāṅw ukhaṛnā*, "or *ukhaṛ jānā*"); they are written out. A case word in brackets, as in
  "*pānī ćuʼānā* (*meṅ*)", is a remark and not a second form. A pair of words that belong together, printed
  "*yathā* — *tathā*", is the row *yathā tathā*.
- **References.** 11,600 articles only point elsewhere ("= X, q.v.", "See X", "corr. of X"). They take the meaning
  of X, in the senses of their own word class, and are its variants if the two are one word. Two words that only mean
  the same keep the note "= X". 42 rows have no meaning, because X is no headword or the book gives none.
- **Short meanings** (`Gloss`) are the first senses in Platts's words, as many as fit in 80 characters (70 for a
  compound); 272 are longer than 110, because their first sense is one long explanation. Long asides, examples and
  remarks on use are left out. A literal translation ("foot-nectar") goes to the notes if a real meaning follows it.
- **Full articles** are `definition` texts of the headword (33,902), unless they say no more than the short meaning.
  Its compounds and phrases are a second text (`usage`, 10,925).

## Columns

- `Native` is the Urdu spelling and, where the book has it, the Devanagari. DSAL types Sindhi letters for ٹ ڈ ڑ and
  one letter for ہ and ھ; these are set right. Compounds are printed in roman letters alone.
- `Etymology` has the bracket on origin as printed. Letters before a word name its language: S. Sanskrit, Prk.
  Prakrit, P. Persian, A. Arabic, T. Turkish, H. Hindi. The book shows with "(˚ta+ak˚)" how two words meet in a
  compound; that is written out. Brackets that DSAL or the book leaves open are closed here.
- `Notes` has "= X" for a word of the same meaning, literal meanings ("lit.", 2,298 rows), and remarks on use and
  construction.
- `Tags`: the word class and gender; `colloquial` (vulg.), `dialectal` (dialec., prov., Braj), `archaic`, `poetic`;
  `compound` and `multiword-expression`; `caus`, `intensive`, `diminutive`; the loan tags.

## Sounds

`conversion/platts-urdu.txt` and `conversion/platts-urdu-persoarabic.txt` read Platts's transcription; `profiles.py`
writes them. They were compared with the Devanagari of the 45,896 spellings that have it.

- *ć* is *c*, *w* is *v*, *g̠* is *ɣ*, *ḵẖ* is *x*, and *zh* is *ź*. The letters that Urdu writes differently but says
  alike are one sound: ث ص س *s*, ذ ز ض ظ *z*, ط ت *t*, ح ہ *h*.
- *sh* is *ṣ* in Indic words and *ś* in Persian and Arabic ones; *ś* is the book's own letter for श.
- A nasal before a stop is written as the stop's own nasal, and *ṅ* elsewhere as a nasal vowel: *aṅg* is *aŋg*,
  *pāṅć* is *pā̃c*.

## Loanwords

- Platts puts the letter of the language to which a word belongs before it: H (30,744 headwords), S (11,626), P
  (7,198), A (6,200), two or more of them (415), T (81) and a few others. S, P, A, T, E and PORT. give `loanword` with
  the language. For two letters the bracket decides; if it does not, the row has both languages.
- **H says little about loans.** The preface calls "innumerable" Hindi words recent corruptions of Sanskrit ones.
  For a word marked H the bracket gives the Sanskrit equivalent, whether the word is inherited or learned.
- **A word is a loan if either book calls it one.** A word that CDIAL has as a loan is tagged even if Platts has no
  letter for it; a word marked S is a loan even where CDIAL lists it without a remark. 35,806 rows are loans.
- **Foreign words beside inherited ones.** A word that the book marks as Sanskrit, Persian, Arabic, Turkish or English
  alone, and explains by an inherited Hindi word, stands apart from it with the note "= X", so that it keeps its own
  mark.
- A loan that is formed from another word of the book (*arzān* 'cheap' from *arz* 'price') hangs on that word and is
  tagged as a loan as well.

## Links to older entries

| | rows |
|---|---:|
| inherited: CDIAL prints the same Hindi word with the same meaning | 5,087 |
| inherited: the Sanskrit word that Platts cites is a headword of CDIAL, and the sounds are those of an inherited word | 329 |
| inherited: decided by reading | 2,078 |
| borrowed: a word marked S that CDIAL has as a headword, or beside one | 3,512 |
| borrowed: the Sanskrit word that Platts cites is a headword of CDIAL, and the sounds are those of a learned word | 652 |
| borrowed: CDIAL prints the same word as a loan, or Platts marks it S | 57 |
| borrowed: decided by reading | 977 |
| borrowed from a Persian or Arabic word that Jambu has | 398 |
| a main word that takes the link its variants agree on, or a second spelling that CDIAL prints under another entry | 148 |
| a compound or a second form that CDIAL has in an entry of its own: decided by reading | 345 |

- **Inherited or learned.** For a word marked H `regular.py` runs the repository's sound changes for Hindi on CDIAL's
  headword. The word is inherited if it is nearer to their outcome than to the learned form of the Sanskrit word and
  keeps no sound that inheritance changes: *r* beside a stop, *ś* or *ṣ*, or *jñ*. All Hindi words that the rule
  called loans were read, and the origins of 16,300 Hindi words, loans among them, were compared with R. S. McGregor's
  *Oxford Hindi–English Dictionary* (1993) as a second opinion. Turner's text went first where the two differ, and
  for Persian and Arabic words Platts's own bracket.
- **The meaning decides.** A word is linked only if its meaning shares a word with CDIAL's, in the short meaning first
  and then in the full article. Words that failed this test for other wording were read one by one.
- **Turner's full text.** Some Hindi words stand in the text of CDIAL but not in Jambu's table of it; these were
  linked by hand.
- **A second reading** in January 2027 went through the Hindi words that had no link yet: with Turner's full text,
  with the origin that McGregor names, with the words of the same form and meaning in Jambu's other languages, and
  with Steingass's Persian dictionary. The 2,846 words for which none of these had an answer were then read one by
  one, and the open Sanskrit words were compared with CDIAL's headwords once more without regard to length, doubled
  letters and final vowels: Turner writes *chattra* and *cákṣus*, Platts *ćhatra* and *ćakshu*. Some 1,620 words have a
  link since then, some 600 are marked as loans whose source word Jambu does not have,
  and words that make a family with words of other dictionaries but fit no older entry stand in Jambu's own sets
  (`data/cognate-sets/`).
- **Who made a link** stands in `Link_Source`, the 16th column of the rows, and in `Source` of the sidecars.
  Nothing, or `platts1884` in the sidecars: Platts himself, who marks the word as Sanskrit, Persian or Arabic or says
  what it is formed from. `CDIAL[…]` alone: Turner prints the Hindi word there. A work before `claude-opus-5-6`:
  Claude Opus 5.6 chose the entry, and that work supports it, as where Platts names a Sanskrit word and `regular.py`
  takes the Hindi one for an inherited word. `claude-opus-5-6` alone: Claude, from form and meaning; all words of
  `sources_by_form.csv` have it.
- **Doubtful origins** ("?", "prob.") are not linked.
- **Persian and Arabic words** link to their source word if Jambu has it, and to no Sanskrit cognate. A source word
  that has no origin itself counts only for a word that hangs on no other word of the book.
- **Variants** share the origin of their main word. A variant that CDIAL has under another entry stands apart, with its
  own link and the note "= X".
- **Compounds and second forms** hang on their headword or main form. Where CDIAL has one in an entry of its own, it has
  that link instead: *ćau-pās* 'on all sides' (447/2, CDIAL 4647), *indra-dhanush* 'rainbow' (90/18, 1577), *rusnā* 'to
  take offence' beside *risnā* (592/49, 10794). No rule makes such a link.
- ***kairī* 'unripe mango'** (888/56) has two origins: first a word of the Munda languages, as a possibility, and
  second Platts's own *karīra* 'caper bush'.
- **The sidecars** (`data/other/forms/etymologies/20261231-platts-urdu.csv`, 1,983 links, and `…-persoarabic.csv`, 457)
  hold what the forms table cannot: numbered sections of a CDIAL entry, second origins, and words that are borrowed
  from a word of another modern language. Rows that are added there later for other words stay when the importer runs
  again. So a link that is taken out of `links_by_hand.csv` has to be deleted there by hand.

15,894 headwords have no link in the tables of this folder: 4,139 Hindi words, 3,888 Sanskrit words, most of them learned
words that CDIAL does not list, and 7,867 others, nearly all Persian or Arabic. Two later programs have given most of them
one: 3,407 learned words, compounds among them, lead to Macdonell's Sanskrit dictionary
([review](../../../../../source_checklists/20270102-learned-words-review.md)), and 7,932 Persian and Arabic words to
Steingass's Persian dictionary ([table](../persian_arabic_loans_2027/README.md)).

## Links between words of this dictionary

42,598 rows name the word or words that they are formed from (`Derivation_Parent_Keys`). Most are compounds and
phrases, which hang on their headword. The 13,519 headwords among them come from the brackets ("[*ćoṭ*, q.v.+…]",
"(caus. of X)", "fem. of X"), from Platts's explanation ("the wife of a *baqqāl*"), or from the two tables above. Where a bracket names the base
of an Arabic plural or comparative in Urdu script only (*aḵẖbār* "pl. of خبر"), it was found by reading.
A row has only one kind of relation: an older origin before a main word, and a main word before the words that it is
formed from.

## DSAL's text against the print

- **Headwords.** The roman, Devanagari and Arabic spelling of every headword were compared by program, and the
  differences read, the doubtful ones on the page images. 1,766 spellings were corrected. Many of these errors are
  misprints of the book itself, such as *ṅ* for *n* or *ṇ* and *n* for *ṇ*. Where two spellings agreed against the
  Urdu script (317 places), the page image decided; in 16 of them the Urdu script was right. Words that Platts spells
  in an unusual way in all three scripts stay as they are.
- **Language letters.** 32,600 were compared with the page images by program, and about 150 by eye.
- **Compounds** have no second script. All parts of compounds that occur only once, and suspicious ones that occur a few
  times, were read (about 4,200), with the verb phrases that do not end in an infinitive, and so were the 1,300 that
  spell their headword in another way than the article does (*ḍhat bannā* under *ḍhab*).
- **English.** Words that no word list has were read in their context, and so were 3,541 places where a typing error
  could be a word of its own ('pat a lock' for 'put'). Commas that DSAL lost at the end of a printed line were looked
  for by program (109 in all). Misprints of the book stay: "bark-blue" (1208/25), "a
  worthless follow" (883/49), "sepent-demon" (1117/17), and old names of plants such as *Nelumbrium*.
- **Left as they are:** brackets that DSAL or the book leaves open in 201 article texts, and a few words that could not be found on
  the scan. 355/1 lacks the verb of its phrase (*ṭāṅḍā*, probably *ladnā*).

## Reviews

Claude read the articles, compared them with the page images, chose the links and made the reviews below.

- Five random samples of 40 articles were compared with the digital text, the third and fourth also with the page
  images. The first three had two, two and one material errors, the last two none. Each error was corrected together
  with all others of its kind (`seeded_sample_history` in the manifest).
- Whole classes of rows were read through, because samples miss rare errors: the links whose CDIAL headword has a
  double of the same spelling (444), references to one of several like-spelled words, words called equal, derived
  words that hang on their base by their form alone (a sample of 110 had no error), and short meanings by shape:
  those that begin or end with a function word, have one word, or lost a bracket.
- `tests/test_platts_urdu_1884.py` checks the installed files, the decision tables, and the parser on short pieces of
  text.
