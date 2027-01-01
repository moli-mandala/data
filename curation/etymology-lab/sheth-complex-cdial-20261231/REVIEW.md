# Sheth's articles of 31 December 2026 → CDIAL

The second part of Sheth's Prakrit dictionary (`20261231-sheth-complex.csv`, 10,137 articles, among them nearly
all of its verbs) came in without any link to Turner. This pass decides the origin of every headword in it and
of its Sanskrit equivalent, and corrects some links of the pass of 21 September 2026
([sheth-cdial-20260921](../sheth-cdial-20260921/REVIEW.md)) for the first part. On 1 January 2027 it was brought up
to date with the [comparison of the first part with the book](../../../source_checklists/20270101-sheth-comparison-review.md)
and with the corrections to Turner's text in data PR 85.

| | |
|---|---:|
| headwords read, by sense | 10,206 headwords in 10,497 lines |
| lines with a link / without | 5,166 / 5,331 |
| links of Prakrit rows | 10,549 to 3,759 entries (10,545 accepted, 4 uncertain) |
| links of Sanskrit equivalents | 6,614 to 1,968 entries (all accepted) |
| Prakrit rows that lead to an entry of Turner, compounds, forms and spellings included | 26,707 of 42,207 |
| links of September corrected | 63 lines in `corrections-20260914.tsv` |

Only headwords have links of their own. A second spelling hangs on the first, and a compound, a verb form or a
feminine on its headword; a link of its own would take the place of that one.

## Files

- `decisions.tsv`: one line for the senses of a headword that share a decision.
- `build_links.py`: writes both link files from it (`--install`), compares them (no option), or tests every
  statement of the table against the compiled tables (`--claims`, 6 seconds).
- `corrections-20260914.tsv`, `correct_20260914.py`: the same for September's links.
- `tests/test_sheth_links.py` tests all of this, 18 decisions that needed care and September's corrections.

| Column of `decisions.tsv` | |
|---|---|
| `Entry`, `Senses` | article and senses: `p2:e26`, `1,2` stands for `sheth1923:p2:e26:s1` and `:s2` |
| `Word`, `Equivalent`, `Meaning` | headword, Sheth's bracket (दे: a deśī word), beginning of his definition |
| `Etymon`, `Headword` | Turner's entry; `-`: read, and no link; `?`: uncertain |
| `Basis`, `Cited` | why; and the Prakrit word that Turner cites there: in another section (its number), in his note on the entry (`note`), or beside another word of it (`text`) |
| `Equivalent_Etymon`, `…_Headword`, `…_Basis` | the same for the Sanskrit equivalent |
| `Considered` | entries that were looked at and refused |
| `Remark` | what else there is to say |

To change a decision, edit its line, run `build_links.py --install` and `--claims`, then the test. The links name a
row by its permanent ID. `data/form-identities.csv` has it for every row that a build has seen; for a new one it
follows from the key and the place of the row in the source file, so run the script too when the file gains or loses a
row.

## What a link rests on

| `Basis` | Rows | |
|---|---:|---|
| `headword+word` | 5,238 | Sheth's Sanskrit equivalent is Turner's headword, and Turner cites this Prakrit word there with this meaning |
| `word` | 3,278 | Turner cites this Prakrit word in this meaning; the equivalent is missing, spelled otherwise or a root |
| `headword` | 749 | the equivalent is the headword; Turner cites no such Prakrit word, or only another form of it |
| `root` | 379 | a verb with the root, and the prefix, of the headword; Turner cites no such Prakrit verb, or only another form of it |
| `reference` | 326 | the article only says "see X", and this is the link of X |
| `form` | 284 | Turner cites another form of the same word |
| `reference+word` | 243 | the article only says "see X", and Turner cites the word himself |
| `reading` | 52 | read by form and meaning; mostly numerals and spellings that differ |

Of the equivalents, 6,141 are Turner's headword as such, 380 are printed inside the entry, and 93 are another spelling or
stem of the headword.

## Rules

1. **Same word, same meaning.** Turner took his Prakrit words from Sheth's dictionary, so his short English meaning
   usually shows which of several words of the same spelling he means. Every line was read with Sheth's
   definition beside the meanings of all candidates.
2. **Verbs.** A verb is linked to the entry of the same verb: same prefix, same root. An entry that has only a
   causative or a passive does not take the plain verb.
3. **Learned words stay without a link** when Turner has no entry for them, also when a related word has one.
   Examples: *kaham* 'how' (kathám), *puma* 'man' (puṁs), *payā* 'subjects' (prajā), *pasūi* 'birth' (prasūti),
   *majjaṇa* 'bathing' (majjana), *santhava* 'praise' (saṁstava), *sīa* 'to be dejected' (sīdati).
4. **Sanskrit equivalents** are linked only when the word itself is the headword or stands in the entry. An
   equivalent that only gives the meaning gets no link, even where the Prakrit word has one, such as पूर् 'to fill'
   beside *agghāḍa* (1062).
5. **"See X"** takes the entry in which Turner cites the word itself, else the entry of X. Where X has several
   words of that spelling under different entries and nothing decides, there is no link. "See above" and "see
   below" often mean only the same meaning, so they give a link only where the word itself is confirmed.
6. **Numbered sections.** A word goes to the section of an entry that Turner puts it in, such as 2668-2. Numbers from
   the Addenda that only repeat an entry (14348 = 2668-2, 14755a = 10264) are not used, except where the word stands
   only there.
7. **Deśī words** (दे) are linked where Turner cites them, whatever Sheth says about their origin.

## Uncertain links

| Word | Entry | Why |
|---|---|---|
| *paṅga*, *pagga* 'to seize' (p498:e30, p506:e21) | 7619 *pakkaḍ | Turner only compares them in his note, and calls the entry obscure |
| *pāha* 'to ask for' (p594:e27) | 8955 prārthayatē | Sheth derives it from प्र + अर्थय्; the *h* beside *patthēi* is irregular |
| *viraha* 'lonely place' (p797:e1) | 11851 viraha | Sheth marks it as deśī; his quotation fits viraha |

## September's links

The pass of 21 September compared spellings after writing ś and s alike, and did not see the headwords to which
Turner gives a number for words of the same spelling. Both led words to a neighbour: *sai* 'once' (sakr̥t) stood
under 'dung' (śakr̥t), *assattha* 'ill' (asvastha) under the tree aśvattha, *kaccha* 'armpit' under 'undergrowth'.
All its links on such words were compared again. 32 lines were changed: 16 lead to another entry, 16 to none.
Real variants of spelling stay (*āśrava*, *kuśūla*, *śyāla*, *śasya* and others).

On 1 January 2027 the first part was compared with the book. 174 of September's links belonged to a word or a bracket
that was corrected then, and in 212 linked rows a word of the meaning changed. All of them were read again, and 31 more
lines had to change: 14 lead to another entry, 17 to none. Examples: *diṇṇa* is दत्त 'given' (6140-5), not दन्त
'tooth'; *pāuraṇa* is प्रावरण 'garment' (8962-3), not आवरण 'covering'; *bahala* is बहल 'thick' (9182), not वहल 'accustomed
to the yoke'.

## Turner's corrected text

Data PR 85 (1 January 2027) read the words and meanings of CDIAL anew, and 139 statements of the table were no longer
so in the rebuilt tables. All were read again. Fifteen words go to another numbered section now, where Turner has them
(*lumpa* to 11083-2, *puruva* to 8343-2). *ussikka*, *ūsikka* and *dūhaa* lost their link, because he names them only to
compare them, and *vaḍḍhāra* hangs on its verb (11376). Five words that his text shows now gained one: *aḍasaṭṭhi* (953),
*avikkha* (899), *ahō* 'by day' (993), *ṇippīliya* (7516) and *pautta* 'to begin' (8788).

## Checks

- Every statement of the table is so in the compiled tables: 10,497 lines, 0 wrong (headword, cited word, section,
  note).
- Read a second time: all links of the bases `form` and `reading`, and 77 links of Sanskrit equivalents that are not the
  headword as such (5 were withdrawn).
- A fresh random sample of 94 Prakrit links over all bases had 2 wrong ones (*kaṇṭaga* under the number of the Addenda;
  *pakkaṇa* 'impatient' under 'able'). Both classes were searched for in the whole table and corrected. A fresh sample
  of 32 Sanskrit links had none wrong.
- The computed IDs of all 55,135 new rows are those of a full build. Since the rebuild of 1 January 2027 they are in
  the register.

## Left open

- **The first part has not had a pass like this one.** September's looked up the Sanskrit equivalent only, not the
  Prakrit words that Turner cites. Its links that rest on the headword alone, about 2,470, were not read again.
- 324 Sanskrit rows of the first part match exactly one headword of Turner and have no link, because that pass looked
  only at entries with the status `entry`, and some 510 entries have none in the tables. So do 295 senses whose word
  was corrected or added on 1 January 2027. 7,118 "see X" rows of the first part have no link either.
- *ṇimia* [न्यस्त] under 7612 looks like a match by meaning only.
- 8,310 of the 18,859 senses that could have a link of their own have none. 877 of them are deśī words, for which
  Turner has no entry.
