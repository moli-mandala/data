# Sheth's Prakrit dictionary → CDIAL

Where Turner's *Comparative Dictionary* has the words of Sheth's *Pāia-sadda-mahaṇṇavo*, and where it has the Sanskrit
words in Sheth's brackets. 89 words that Turner lacks, most of them local, lead to the *Dravidian Etymological
Dictionary* (DEDR).

The second part of the dictionary (`20261231-sheth-complex.csv`, 10,137 articles, among them nearly all of its verbs)
was compared with Turner word by word on 31 December 2026, the first (`20260914-sheth.csv`, 31,501 articles) on 1 and
2 January 2027. For the first part this takes the place of the pass of 21 September 2026
([sheth-cdial-20260921](../sheth-cdial-20260921/REVIEW.md)), which had looked up the Sanskrit words only.

| | First part | Second part |
|---|---:|---:|
| headwords | 31,519 | 10,206 |
| lines of the table with a link | 12,236 of 31,970 | 5,636 of 10,579 |
| compounds that have an entry of their own in Turner | | 626 |
| links of Prakrit rows | 15,618 to 6,529 entries | 11,826 to 4,354 |
| … of them to the DEDR | 73 | 22 |
| … uncertain | 419 | 155 |
| links of Sanskrit equivalents | 8,501 to 3,830 entries | 6,827 to 2,065 |
| Prakrit rows that lead to an entry of Turner, with compounds, forms and spellings | 16,881 of 42,605 (before 5,805) | 28,461 of 42,207 (before 26,707) |

| Links, Prakrit and Sanskrit together | First part | Second part |
|---|---:|---:|
| before | 11,286 | 17,163 |
| new | 13,431 | 1,506 |
| given up | 598 | 16 |
| **now** | **24,119** | **18,653** |
| … that lead to another entry or section than before | 493 | 92 |

Headwords have links of their own. So have the compounds that Turner treats in an entry, such as *bāvanna* 'fifty-two'
(6661); they keep the link to their first member beside it. Every other compound, a verb form and a feminine hang on
their headword, and a second spelling on the first.

## Files

- `decisions-20260914.tsv`, `decisions-20261231.tsv`: the decisions for the first and the second part, one line for
  the senses of a headword that share one.
- `build_links.py`: writes the four link files from them (`--install`), compares them (no option), or tests every
  statement of the tables against the compiled tables, Turner's text and the remarks of the DEDR (`--claims`, 20
  seconds).
- `claims.py`: what such a statement must fulfil.
- `tests/test_sheth_links.py`: all of this again, and decisions that needed care.

| Column of the tables | |
|---|---|
| `Entry`, `Senses` | article and senses: `p2:e26`, `1,2` stands for `sheth1923:p2:e26:s1` and `:s2` |
| `Word`, `Equivalent`, `Meaning` | headword, Sheth's bracket (दे: a local word), beginning of his definition |
| `Etymon`, `Headword` | Turner's entry, or one of the DEDR (`d4307`) with a Dravidian word of it; `-`: read, and no link; `?`: uncertain |
| `Basis`, `Cited` | why; and the Prakrit word that Turner cites there: in another section (its number), in his note on the entry (`note`), or beside another word of it (`text`) |
| `Equivalent_Etymon`, `…_Headword`, `…_Basis` | the same for the Sanskrit equivalent |
| `Considered` | entries that were looked at and refused |
| `Remark` | what else there is to say |

After a change of Turner's words in `data/cdial/`, `--claims` names the lines that are no longer so, as it did for 139
of them after data PR 85. Where Jambu joins two of his entries or gives one of his words another origin, the lines
stay as they are, because they say what Turner has. To change a decision, edit its line, run `build_links.py
--install` and `--claims`, then the test. The links name a row by its permanent ID. `data/form-identities.csv` has it
for every row that a build has seen; for a new one it follows from the key and the place of the row in the source
file, so run the script too when the file gains or loses a row.

## Two questions, two links

The link of a Prakrit word says where Turner has **this word**, and the link of its Sanskrit equivalent where he has
**Sheth's Sanskrit word**. Mostly both are the same entry. In 476 lines they are not, and in 147 more the section
differs, because Turner derives the Prakrit word from another form than Sheth does:

| Word | Turner has it under | Sheth's Sanskrit word, and its entry |
|---|---|---|
| *laṭṭhi* 'stick' (p722:e9) | 10991 *\*laṣṭi* | यष्टि, 10444 |
| *diṇṇa* 'given' (p463:e4) | 6140-5 *\*dinna* | दत्त, 6140 |
| *milhiya* 'left' (p690:e27) | 10333 *\*mēll* | मुक्त, 10151 |
| *mañjiṭṭha* 'red' (p662:e31) | 9717 *mañjiṣṭha* | माञ्जिष्ठ, 9995 |
| *kaṇṇaujja*, a town (p220:e10) | 2733 *kanyakubja* | कान्यकुब्ज, 3035 |

In 352 lines only the equivalent has a link: it gives the meaning of a word that Turner does not have, as दृष्ट does
for *pulaia* 'seen' (p609:e30). In 2,658 lines only the Prakrit word has one, because Turner does not have the
Sanskrit word, or because it is a mere root.

## What a link rests on

| `Basis` | First part | Second part | |
|---|---:|---:|---|
| `headword+word` | 4,580 | 5,285 | Sheth's Sanskrit equivalent is Turner's headword, and Turner cites this Prakrit word there with this meaning |
| `word` | 4,034 | 3,876 | Turner, or the DEDR, cites this Prakrit word in this meaning; the equivalent is missing, another word, or a root |
| `reference+word` | 1,474 | 360 | the article only says "see X", and Turner cites the word himself |
| `reference` | 2,152 | 401 | the article only says "see X", and this is the link of X |
| `form` | 1,452 | 466 | Turner, or the DEDR, cites another form of the same word |
| `headword` | 1,016 | 674 | the equivalent is the headword; Turner cites no such Prakrit word, or only another form of it |
| `equivalent` | 700 | 62 | the same with an equivalent that stands inside the entry or is another stem or spelling of the headword |
| `root` | 27 | 508 | a verb with the root, and the prefix, of the headword; Turner cites no such Prakrit verb, or only another form of it |
| `reading` | 183 | 89 | read by form and meaning; mostly words that Turner has in a modern language only |
| `compound` | | 105 | the headword is the Sanskrit of this compound |

| `Equivalent_Basis` | First part | Second part | Sheth's Sanskrit word … |
|---|---:|---:|---|
| `headword` | 6,467 | 6,144 | is the headword |
| `printed` | 1,061 | 369 | is printed in the entry |
| `variant` | 541 | 201 | is another spelling, gender or stem of the headword |
| `note` | 383 | 105 | stands in Turner's note on the entry |
| `reference` | 34 | 6 | is one from which Turner refers to the entry ("X- see Y-") |
| `form` | 15 | 2 | is formed from a word of the entry |

The column `Source` of a link follows from this. Where Turner himself has the word, it is his alone (`CDIAL[13917]`);
where Claude worked the link out from him, the version of Claude stands behind it (`CDIAL[13917];claude-opus-5-6`), as
[data/cognate-sets/README.md](../../../data/cognate-sets/README.md) asks. 5,956 links have it. Links that were there
before and stay keep their source.

## Rules

1. **Same word, same meaning.** Turner took his Prakrit words from Sheth's dictionary, so his short English meaning
   usually shows which of several words of the same spelling he means. Every line was read with Sheth's definition
   beside the meanings of all candidates.
2. **Turner's place decides.** A word goes to the entry, and to the section of it, where he cites it, whatever Sheth
   derives it from. If he does not cite it, it goes to the entry of Sheth's Sanskrit word when it is the Prakrit form
   of that word, not when it only has its meaning. Numbers from the Addenda that only repeat an entry are not used:
   14348 is 2668-2, and the word of 14755a goes to 10264-3.
3. **Verbs** go to the same verb: same prefix, same root. A causative goes to Turner's causative if he has one. An
   entry that has only a causative or a passive does not take the plain verb. A verb rests on "Turner cites this word"
   only if what he cites is the verb and not the noun beside it.
4. **Inflected words.** A gerundive, participle, passive or absolutive goes to the entry of just that form if Turner
   has one (*kattavva* 2859, *bhēavva* 9608c). Otherwise it goes to the verb, if Prakrit has formed it from its own
   verb (*paṇāmia* 'bowed' 8524, *kittiya* 'told' 3200, *vōḍhūṇa* 'having carried' 11453). If it continues a Sanskrit
   form that Turner does not have, it has no link (*uttiṇṇa* उत्तीर्ण, *aṇuṇṇāya* अनुज्ञात, *khantavva* क्षन्तव्य,
   *mattā* मत्वा).
5. **Derived words.** An ending that leaves the meaning as it is (-illa, -ulla, -ḍa, -ka, -ikā, a feminine) leaves the
   link: *turaṅgiā* 'mare' 5877, *dāsī* 'slave-girl' 6316. Nouns of action and agent, adjectives and abstract nouns
   have one only if Turner has them.
6. **Learned words stay without a link** when Turner has no entry for them, also when a related word has one: *kaham*
   'how' (kathám), *puma* 'man' (puṁs), *payā* 'subjects' (prajā), *pasūi* 'birth' (prasūti), *majjaṇa* 'bathing'
   (majjana), *santhava* 'praise' (saṁstava).
7. **Local words** (दे) are linked where Turner cites them, whatever Sheth says about their origin, and where he has
   their later form in a modern language: *ummāḍiya* 'firebrand' goes with Gujarati *ũbāṛiyũ* (2342).
8. **Sanskrit equivalents** are linked only when the word itself is the headword or stands in the entry with this
   meaning. Another gender, length of a vowel, sibilant or stem counts as a spelling. A mere root has no link.
9. **"See X"** takes the entry in which Turner cites the word itself, else that of X. Where X has several words of
   that spelling under different entries and nothing decides, there is none. "See above" and "see below" often mean
   only the same meaning, so they give a link only where the word itself is confirmed.
10. **What Turner doubts is uncertain.** So is a word that he only compares ("Cf.") or that has his question mark or
    his "poss.", in his notes as well as in the entry. A word that he names only to explain another one, or that has
    another prefix, has no link; the number stands in `Considered`. Nor has a word of an entry that his Addenda
    delete, if they give it another origin: *piukula* 'father's family' (8175), *suaria* 'good conduct' (13462).
11. **Names and numerals.** A name has a link only where Turner has the name. Of the ordinals and lunar days some
    thirty stand in Turner; the others have none.
12. **Words from Dravidian.** A word that Turner does not have, and that the DEDR compares, leads there as a loan.

## Words from Dravidian

Turner leaves out most of the words that Sheth calls local. The DEDR names Prakrit words in its remarks on 98
entries. In 66 of them it means a word of Sheth that Turner does not have with this meaning, as in entry 4307, Kannada
*puli* 'tiger': "Cf. Pkt. *pulli* 'tiger'". Such a word has a link of the kind `borrowed` to that entry, with
the DEDR as its source (`dedr[entry 4307]`). These are 95 senses of 89 articles, among them thirteen that only refer to
such a word, and two of Sheth's Sanskrit equivalents.

The DEDR only says "Cf.", not who has borrowed. 66 of the 95 links are accepted, because form and meaning fit a
Dravidian word well. 29 are uncertain: the DEDR has a question mark there, the forms agree only in part, the word
imitates a sound, or Sheth derives it from Sanskrit. Three links rest on Claude's own comparison: *sūlā* 'prostitute'
(2741), *kōlitta* 'firebrand' (2158) and *gōṇḍī* 'blossom' (2081, uncertain).

The other 32 entries name a Prakrit word that Turner has as well (*rajju* 'writer'), one that Dravidian has taken
from Indo-Aryan (*aṇiya* 'army'), one that stands in a set of Jambu's own (*khaḍḍa* 'beard', j42), or one that is not
in Sheth.

## Uncertain links

574 links in 489 lines. `Remark` has the reason for each.

| Why | Lines | For example |
|---|---:|---|
| Turner himself only compares, names or doubts the word | 154 | *paṅga* 'to seize' (7619): he only compares it, in his note to an entry that he calls obscure |
| the meaning is not among Turner's | 114 | *cavala* 'cowpea' (4749): Turner has 'rice' |
| a sound or an ending is not explained | 81 | *apphuṇṇa* 'full' (1213), with *pph* for *pp* |
| he has another formation of the same root | 73 | *ullua* 'rooted up' (2378) |
| Sheth refers to several words and does not say which | 31 | *pāyavva* (8209): of *pā* 'to drink' or *pā* 'to protect' |
| a loan from Dravidian is only one possibility | 25 | *tiṇisa* 'honeycomb' (DEDR 3268): the DEDR puts a question mark |
| the word he refers to is itself uncertain | 11 | *ajiṇṇa* (159) |

## How the words were looked for

First every line of both tables was decided with the candidates that a comparison by spelling, by Sanskrit equivalent
and by Turner's Prakrit words gave. Then lists looked for what that misses. Each was read to its end.

| List | Lines | Found |
|---|---:|---|
| words of the second part that had no link | 5,189 | 204 corrections |
| Prakrit words of Turner that no line of the tables leads to | 1,418 | 737 of his 12,364 are left: 398 that Sheth does not have, and 339 that are spelled like another word of his |
| entries with a Prakrit word to which no word of Sheth led | 138 | 28 links |
| linked words that Turner has in another entry than that of the link | 470 | about 30 |
| words of the same stem with and without a link; words that refer to a linked one | 959 | about 40 |
| homonyms | 192 | 7 |
| lines that had joined senses of different words | | about 60 senses |
| causatives, participles and other inflected words, beside the link of their verb | 2,887 | about 60 corrections |
| words that Turner names only in his notes | 1,005 | about 30 verbs |
| compounds that may have an entry of their own | 978 | the 626 above |
| local words, and words whose equivalent is only a synonym, beside the words of all languages in Turner | 2,067 | 27 |
| Sanskrit equivalents whose link rests on a variant, a note or the meaning | 1,900 | most of September's 218 that are given up |
| links to words that Turner doubts or only compares | 211 | 40 made uncertain |
| words still without a link, beside the linked words of all other dictionaries in a full build | 662 | 11 |
| local words without a link, once more beside the words of all languages, also with a first vowel lost or added | 2,102 | 6, all uncertain |
| lines that join senses of different kinds, such as an animal and a plant | 509 | 1: *āḍi*, a bird (1127) and a fish |
| "see X", where X is two words under different entries | 477 | 1 wrong |
| Prakrit words that the DEDR names | 98 | 95 links to it |
| articles that only refer to a word with a link, and have none | 434 | 13 |
| Sanskrit words that had a link in one article and none in another | 330 | about 40 |
| lines without a link whose Sanskrit word stands somewhere in Turner's text, and lines where only it had one | 1,105 | about 60, such as *daṭṭhu* 'one who sees' beside *draṣṭŕ̥* (6626), which is no headword; 14 links of the Sanskrit word given up |
| words of a verse that plays with *vāya* (श्रा २३) and gives them artificial meanings | 133 | 4 wrong, such as *avāya* 'arrival of water', which is not *apāya* 'misfortune' |

## Checks

- **Every statement is so.** `--claims` reads 43,176 lines against the compiled tables, Turner's text and the DEDR, and
  none is wrong: headword, cited word, section, note, meaning, and that a word which Turner does cite is not said to be
  missing. That holds for tables built after 2 January 2027; the ones before spell 23 of Turner's entries otherwise,
  such as *sōdʰayayati* for *śōdʰayayati* (12630-2), and 48 lines do not agree with them.
- **Four random samples**, each drawn after what the one before had shown was worked in. None of 530 links of words
  leads to a wrong word; seven led to the wrong section of the right entry, or to an entry beside it. None of 120
  links of Sanskrit equivalents is wrong. Of 355 lines without a link, four should have had one. Each of these finds
  led to one of the lists above.
- **A full build** with these links was compared with one of the same state without them, row by row: 15,350 rows of the
  dictionary change, and none of any other source. The tables were built twice more after later corrections, which
  brought the links to the DEDR and those of the last four lists above: all 42,771 links arrive. One more came later (*kundīra*, 3298).

## September's links

The pass of 21 September looked up Sheth's Sanskrit words by their spelling, after writing ś and s alike. Of its
11,286 links in the first part, 10,195 stay, 493 lead to another entry or section, and 598 are given up. (Four had been
corrected before, by data PR 146.) What was wrong with them:

- **Homonyms.** *sai* 'once' (sakr̥t) stood under 'dung' (śakr̥t), *assattha* 'ill' (asvastha) under the tree
  aśvattha, *kaccha* 'armpit' under 'undergrowth'.
- **Words that only share the meaning.** A synonym in the bracket had given the Prakrit word its own entry.
- **Misread words.** *diṇṇa* is दत्त 'given', not दन्त 'tooth'; *pāuraṇa* is प्रावरण 'garment' (8962-3), not आवरण
  'covering'; *bahala* is बहल 'thick' (9182), not वहल 'accustomed to the yoke'.

Above all it missed the words that Turner cites under another headword than Sheth's, and the 7,118 articles that only
say "see X".

## Left open

- **Old participles.** Some 190 words continue a Sanskrit participle that Turner does not have, although he has the
  verb. They have no link by rule 4.
- **Inflected forms** that are no articles of their own follow their headword in the tables, also where Turner has an
  entry for the form (*dīsaï* 'is seen', 6516, under *dakkha* p453:e30).
- **Six second spellings** stand under another entry in Turner than the first: p143:e16, p213:e10, p308:e26, p438:e13,
  p439:e19, p450:e60. They follow the first.
- **Some 80 numbered sections** that are not Turner's own but come from the importer of CDIAL (1589-2, 12430-2,
  5423-17) are the target of about 130 links. If that division changes, these links have to follow.
- **Words without a link.** 32,007 senses have none. 22,780 of them have a Sanskrit word in their bracket, mostly a
  learned one that Turner lacks, 5,612 are local words, 3,468 refer to a word without a link, and for 147 the book
  says nothing. 39 families of these words have partners in other languages and can found sets of Jambu's own.
- **Words from Iranian.** *bandira* 'port' (p627:e24), *suṅkāṇia* 'helmsman' (p911:e29), *jīṇa* 'saddle-skin' (p358:e11),
  *tīriyā* 'quiver' (p439:e36), *khapusā*, *kavāsa* and *kavisā* 'a kind of shoe' (p271:e33, p232:e51, p233:e16), *sāhi*
  'prince' and *sāhāṇusāhi* 'king of the Śakas' (p897:e8, p896:e28) look like Persian *bandar*, *sukkānī*, *zīn*,
  *tīr*, *kafš*, *šāh* and *šāhanšāh*. They can lead to these words when Steingass's dictionary is in the tables.
