# Jambu's own reconstructions

Proto-forms that no publication has, or that differ from the published one. Claude worked them out from the words in Jambu. **None of them counts until Aryaman Arora has accepted it**: only rows with `accepted` in the column `Decision` reach the tables. There they carry the tag `jambu-reconstruction` and a source of their own (`jambu2026munda`, `jambu2026dravidian`, `jambu2026burushaski`), so nobody can take them for published forms.

So far there are three families. Aryaman reads and decides on the proposals on a page outside this repository, which has the words of each set and the laws that they went through.

| Family | Proposed | Accepted on 2026-12-31 |
|---|---|---|
| Munda | 366 forms | 189: all 63 that differ from Rau's form, the 93 sets of grade A to C that had no reconstruction, and the 33 new sets of grade A and B. The others are not decided yet |
| Dravidian | 140 forms, and for 110 entries another published form than the one that heads them now | all 250 |
| Burushaski | 1,212 forms: 877 of words that Yasin has too, 20 of old loans, and 315 of words that only Hunza and Nager have | 1,200. The other twelve changed by a letter after Aryaman had accepted them, and wait for a second look |

| File | Content |
|---|---|
| `munda.csv` | one row for each proposal, or for each set that gets none, with the reason |
| `munda-words.csv` | words without an origin that the laws derive from one of the forms |
| `dravidian.csv` | one row for each proposal |
| `burushaski.csv` | one row for each proposal |

## Commands

    uv run python reconstructions.py check
    uv run python reconstructions.py install

After a decision, fill in `Decision` and run `install`. It writes the accepted forms as the source `20261231-jambu-<family>`, what each of them rests on as a text on its entry, and the links of their words into the etymology sidecars. An accepted form becomes the headword, and the entry keeps its address. A published form stays below it as a variant, with its own source. A cited word gives way. The forms of Burushaski need no source file of their own, because `burushaski_cognates.py` makes their entries during the build and takes the forms from here; `install` writes only the texts.

# Munda

## How the forms were found

95 sound laws (`sound_laws/munda.laws`) lead from Proto-Munda to twelve languages. A computer applies them to a proposed form, in order and without exception, and compares the result with the words. The form of a set is the one that explains the words of most branches; the languages in which it fails are listed.

The notation is that of Rau 2019, with two more vowels, *ɨ* and *ɤ* (see the questions below).

How far this carries, counting each language once per set:

- 72% of 2,226 cases come out exactly.
- When a language is left out and its words are predicted from the form that the others give, 66% of 1,908 are right: 72% in Rau's sets, 57% in the older sets that had no reconstruction. A word from a random other set fits in 0.1%.
- When a whole branch is left out, it is 68% in Rau's sets and 35% in the others. So the forms of the latter are much less certain.
- New sets with words in only two branches are weak evidence. With shuffled meanings, a search still finds 712 such pairs, against 1,705 with the right ones. With three branches it is 21 against 222.

## `munda.csv`

| Column | Content |
|---|---|
| `ID` | the entry: `m…` for a form of Rau 2019, `pinnow-…` for a set without a reconstruction, `pmu-…` for a new set |
| `Kind` | `published`: differs from Rau's form. `none`: the entry has only a cited word so far. `new`: Jambu has no entry yet |
| `Level` | `North Munda`: only North Munda has the word, so nothing shows that it is Proto-Munda (20 sets, see the questions) |
| `Head` | the headword that the entry has now |
| `Form` | the proposed form. Blank where none is proposed; `Reason` says why |
| `Grade` | how many of the six branches (North Munda, Kharia, Juang, Sora-Gorum, Gutob-Remo, Gtaʔ) follow the laws. A: four or more, and at most one does not. B: four or more, or three and at most one does not. C: three, or two whose words differ by regular laws. D: less |
| `Expected` | what the laws give in each language that has a word |
| `Regular`, `Irregular`, `Other_Word` | the languages whose word is just that, breaks a law, or is another word |
| `Alternatives` | other forms that explain nearly as much |
| `Reason` | why this form, and what does not fit |
| `Stampe_1985` | the set of Stampe's *Munda Etyma* that already joins some of these words, with the languages that it cites |
| `Decision` | blank, `accepted` or `rejected`: Aryaman's decision |
| `Comment` | what Aryaman noted with it |

Rau's other 63 forms agree with the laws as they are, and have no row.

## `munda-words.csv`

A word is listed when the laws derive it from the form of the set, its meaning is the same, and it has no origin in Jambu yet. `Fit` says whether it is regular as it stands, or after taking off a known prefix or ending, or doubled. Every line was read once, and 66 were taken out: compounds, words of another meaning and grammatical endings that only look alike.

The 636 words of existing entries are linked whether or not the proposed form is accepted. Those of a new set wait until the set is accepted: 231 are linked, 330 wait.

## Open questions

These choices run through many sets. The list is built on the first answer of each; `munda.csv` has to be made again if Aryaman decides otherwise. So far Aryaman has decided the last one.

1. **Give Proto-Munda two more vowels, \*ɨ and \*ɤ?** Rau 2019 writes six vowels and numbers the ones that fit none of them. Two of these numbers come back in many sets with the same outcomes. With \*ɨ, Kharia has i or u, Sora ɨ, Gorum u, Gutob and Gtaʔ i. With \*ɤ, Santali has e, Mundari i, Kharia o, Juang i, Sora e and Gorum u. In the 53 sets concerned, the laws explain 212 of 277 cases (one language in one set) with the two vowels, and 148 with the best spelling that does without them. *Taken here:* yes, written \*ɨ and \*ɤ. *Instead:* yes, but keep Rau’s numbers (v₃, v₇) instead of letters; no, leave these vowels open.
2. **Write ‘bite’ and ‘grab’ with \*ə, against Rau’s \*a?** In these two sets North Munda and Gtaʔ have a, while Juang, Gutob and Remo have o. In \*daˀp ‘cover’ and \*gam ‘say’ all languages have a. So the two groups need two vowels, and \*ə becomes a before a final p in North Munda and Gtaʔ. *Taken here:* \*k₂əˀp, \*səˀp. *Instead:* \*k₂aˀp, \*saˀp as Rau has it, with o unexplained.
3. **‘You’ (one person): \*am or \*əm?** Gutob nom, Remo no and Gorum enom have the vowel that \*əm would give. Kharia and Juang am need \*a, and so does Sora. *Taken here:* \*am, with o in Gorum, Gutob and Remo as an exception. *Instead:* \*əm, with a in Kharia, Juang and Sora as an exception.
4. **‘Rain’: \*gɨma or \*gəma?** Juang gima, Gutob gum and Sora gum speak for a high vowel, North Munda gama for \*ə. Neither form explains more than two branches, and Sidwell and Rau 2015 have \*gəma. *Taken here:* \*gɨma. *Instead:* \*gəma; leave it open.
5. **‘Stand’: \*təŋən or \*tənəŋ?** North Munda, Kharia and Juang have the two nasals in the order ŋ, n (Santali teŋgon, Kharia toŋgon). Sora tənəŋ, Gorum tinaŋ, Gutob tunon and Remo tinaŋ have n first. One of the two halves has swapped them. *Taken here:* \*təŋən. *Instead:* \*tənəŋ; give both, as Rau does.
6. **‘Fly’ (the insect): \*əroj or \*əroˀc?** Sora, Gorum and Gutob have forms with -j and with -ˀc, Kharia has -j. The same change of final j to ˀc is seen in Sora moˀc ‘one’ and boˀc ‘girl’, so -j is the older ending. *Taken here:* \*əroj. *Instead:* \*əroˀc.
7. **Why do Sora and Gorum keep s- in four words?** An s- at the beginning is lost in 15 sets (\*siˀ ‘louse’, \*sim ‘fowl’, \*səŋəl ‘fuel’) and stays in four: \*saŋsaŋ ‘turmeric’, \*sən ‘go’, \*siˀt ‘be lost’, \*sajel ‘wild buffalo’. A second sibilant would explain them, but nothing else in Munda speaks for one, and four words are few. The lists on the page that wait for a decision have more such words: with them the s- is lost in 17 sets and stays in 14, and in 23 more words that only Sora and Gorum have. *Taken here:* exceptions without an explanation. *Instead:* a second sibilant, written \*š.
8. **Santali o where the laws give u.** Of 45 Santali words that should have u, 11 have o in at least one source, and four only o: boj ‘girl’, tojo ‘jackal’, osoˀk ‘thin’, abo ‘we’. No neighbouring sound separates them from the others. *Taken here:* exceptions, listed as an irregular change. *Instead:* a separate vowel in Proto-Munda.
9. **Final ˀt that shows up as r or ɽ.** ‘Goat’ is merom in North Munda and Kharia, but Sora has -meˀt. The same is seen in Kharia ɟoŋgor ‘red’, Mundari tuɽ ‘squirrel’ and Gutob biɽ ‘sow’. In ‘goat’ the r stands before an ending and may be the voiced form of the t. *Taken here:* \*ˀt, with r as an irregular change. *Instead:* a final \*r in these words, which became ˀt elsewhere.
10. **What about sets that only North Munda has?** 20 sets have regular words in North Munda alone. A form for them is Proto-North-Munda, and nothing shows that it was in Proto-Munda. *Taken here:* label them Proto-North-Munda. *Instead:* give them a Proto-Munda form with a question mark; leave them without a form.
11. **What about new sets with only two branches?** When I matched meanings at random, sets with words in three branches came up 21 times against 222 real ones, but sets with two branches 712 times against 1,705. So about four in ten of the two-branch sets are chance. Those listed here were picked by hand from the better ones. *Taken here:* add only the ones that you accept one by one. *Instead:* add all of them, tagged as uncertain; leave them all out.
12. **Where a form differs from Rau’s, which one heads the entry?** *Decided by Aryaman on 2026-12-31:* ours is the headword, Rau’s stands below it. Jambu’s own form carries its own tag and source, so nobody can take it for a published one.

# Dravidian

## How the forms were found

102 sound laws lead from Proto-Dravidian to 22 languages. Only the root is compared, that is the first consonant, the first vowel and the consonant or cluster after it, because the endings differ from word to word. In each entry of the Dravidian Etymological Dictionary (DEDR), the published forms and every other possible root ran through the laws, and the results were compared with the words. Then Claude read the entries where something else explained the words clearly better than the present headword.

- **`published`, 119 entries:** no published form leads to the words as well as Jambu's own.
- **`none`, 21 entries:** they have had no Proto-Dravidian form. In 13 of them distant branches have the word. The other eight are known only from the south, or from the south and Telugu with its neighbours. Their forms have the language `PSD1` or `PSTDr`, because nothing shows that Proto-Dravidian had them. `branch_headwords.py` makes them the headwords, with the branch as the language of the entry.
- **`chosen`, 110 entries:** nothing new, but another published form leads to more of the words than the one that has headed the entry. In 59 cases it has another author, in 51 the same one.

How far this carries:

- One regular word being enough, 58% of 14,580 cases (one language in one entry) come out exactly, and 20% more with one irregular change that is also seen elsewhere.
- When a language is left out and its word is predicted from the form that the others give, 57% of 20,040 are right, and 14% more with one irregular change. A word from a random other entry fits in 0.2%.
- When a whole branch is left out, it is 42% and 16%.

## Spelling

The forms are in Krishnamurti's spelling: single and double stops (*k*, *kk*), one *\*c*, *\*ṯ*, *\*ẓ*. Starostin writes the same difference as weak and strong stops, so his *g* is *k* here and his *k* is *kk*. A chosen published form is spelled like the others at the head of its entry. In its own row below it keeps the letters of its author, and the text on the entry quotes them.

## `dravidian.csv`

| Column | Content |
|---|---|
| `ID` | the DEDR entry |
| `Kind` | `published`, `none` or `chosen`, as above |
| `Language_ID` | `PDr`, or the language of the branch that alone has the word |
| `Head`, `Head_Source` | the headword that the entry has had, and whose form it is (`dedr`: a cited word) |
| `Form` | the form that heads the entry once it is accepted |
| `Source`, `Printed` | of a chosen form: its author, and the form as the tables have it from there. The build finds its row by these two |
| `Expected` | the root that the laws give in each language that has a word |
| `Regular`, `Exception`, `Irregular` | the languages whose word is just that, shows one irregular change that is also seen elsewhere, or does not fit |
| `Head_Regular` | the languages in which the old headword is regular |
| `Reason` | what else speaks for the form or against it |
| `Decision`, `Comment` | as for Munda |

## Open questions

Aryaman has not decided these yet. The list takes the first answer of each.

1. **Write \*g, \*j, \*d and \*b at the beginning of a word?** Krishnamurti has only \*k, \*c, \*t and \*p there and takes every voiced stop for a later change. Starostin has both rows. In 943 entries at least three languages can tell the two apart: 680 have a voiceless stop in all of them, 122 a voiced one in all of them, 141 are mixed. By chance about three would agree on a voiced one. *Taken here:* one row in the forms, and a second spelling only for running the laws. *Instead:* both rows in the forms; one row, and every voiced stop is an exception.
2. **Two sounds where Krishnamurti and Starostin have \*c?** Tamil and Telugu *uppu* ‘salt’ stand beside Parji *cup*. In 69 entries at least two of the southern languages can tell: 15 have lost the consonant in all of them, 49 keep it in all of them, five are mixed. *Taken here:* \*c for both, with \*ś only for running the laws. *Instead:* \*ś in the forms too; \*c for both, and every loss is an exception.
3. **Which form stands at the head when Krishnamurti and Starostin differ?** In 108 entries their roots differ. Krishnamurti's leads to more of the words in 48, Starostin's in 47, and in 13 there is no difference. *Taken here:* only the entries of the list change. *Instead:* a general rule for all of them.
4. **Two forms where a root is published in two shapes?** Krishnamurti has both \*pin and \*piṯ ‘back, after’, and only the two together explain the words of 14 languages. A second form of the same author adds at least two languages in 106 entries. *Taken here:* only one of them heads the entry. *Instead:* both.
5. **The form for a branch at the head, where there is none for Proto-Dravidian?** 3,591 of the 5,566 entries have none, and for all but about 50 of these a published form for one branch stands below. *Taken here:* a cited word stays at the head. *Instead:* the form of the branch, with its level beside it.

# Burushaski

## How the forms were found

Burushaski has no known relative, so only its own dialects can be compared: Hunza and Nager, which are close to each other, on one side, and Yasin on the other. The words are those of Berger's dictionary (1998). Of its headwords from Hunza or Nager, 987 have a Yasin form beside them and are not borrowed according to Berger.

34 sound laws lead from Proto-Burushaski to the three dialects. A computer applies them, in order and without exception, to every form that could be behind the words of a set, and takes the one that gives most of them exactly. In 52 sets Claude chose another form by hand. Each word that does not follow has a reason, which a program derived from the difference or Claude wrote.

- **`none`, 706 forms:** the entry was there and had no headword.
- **`new`, 171 forms:** Berger derives the word from another one, and so it only hung on that one so far. With its own form it gets an entry. This entry is derived from that of the other word, if there is one, and the word itself stays derived from its base.
- 110 sets have no form and no row here. In 63 of them the neighbours have the word too, or it is formed from a borrowed one. In 35 the two words are too unlike each other for one form, eight imitate a sound, and in four each dialect formed the word anew.

After Aryaman's answers to questions 4 and 5 below, two more groups were added:

- **Old loans, 20 forms**, those whose `Reason` begins with “Old loan:”. Yasin and one of the others have 734 words that Berger calls borrowed, and 465 of these follow the laws. A form is only given where the dialects differ by a change that newer loans do not have, so that the word must have been there before Yasin went its own way. In 335 others the word is the same everywhere, which says nothing about its age. The entries have the tag `loanword`. 19 of them were there without a headword, and one is new.
- **Proto-Hunza-Nager, 315 forms**, with the language `PHN` and the kind `new`. Berger gives no Yasin word for them, so a form goes back no further than the ancestor of Hunza and Nager. He has 590 such sets that he does not call borrowed. The other 275 get none: in 199 no law explains how the two words differ, 64 are formed from a loan or are found in a neighbouring language, too, and twelve are calls, imitate a sound, or belong to the nursery. In 309 of the 315 both dialects have the same word, so the form is just that word.

How far this carries, counted on the first 877 forms:

- 762 of 860 Hunza words are exactly as the laws predict (89%), 393 of 475 from Nager (83%) and 729 of 877 from Yasin (83%). But the laws were found on these same words, and with only two sides to compare this says little. In 370 sets all dialects have the same word, so the form is just that word.
- The fair test: from the Hunza or Nager word alone, the laws allow about four Yasin words on average, and in half of the sets one or two. The real one is among them in 67% of 916 sets. In 46% the two words are equal anyway. A word from a random other set fits in 0.02%.
- Berger worked out the older sounds himself (*Beiträge zur historischen Laut- und Formenlehre des Burushaski*, 2008). That book is not online and was not available, so some of these laws and forms may be there already, or may differ.

## Spelling

The forms have the letters in which the tables write Berger's words: *c*, *ʦ* and *ʦ̣* for his *ć*, *ċ* and *c̣*, *ɣ* for *ġ*, *ŋ* for *ṅ*, and one long vowel for two, with the accent on its first or second half (*ā̂*, *ā̌* for *áa*, *aá*). *\*ẹ* is new: a vowel between *i* and *e* (question 1). A hyphen at the beginning stands for the prefix that nouns of the body and of the family and most verbs need, *-́* for the same prefix with the accent, and a hyphen at the end for the ending of a verb.

## `burushaski.csv`

| Column | Content |
|---|---|
| `ID` | the entry: `pbsk-` and the ID of its set in `data/burushaski_cognates.csv`, `pbsk-ia-…` if `burushaski_comparisons.py` makes it, because Berger compares the word with one of Turner's, and `pbsk-berger-derived-…` or `pbsk-hunza-nager-…` for a new one |
| `Kind` | `none` or `new`, as above |
| `Language_ID` | `PBr`, or `PHN` for Proto-Hunza-Nager |
| `Form` | the proposed form |
| `Grade` | A: every dialect that has the word is regular. B: Yasin and one of Hunza and Nager are. C: one difference is left. D: more. Of an old loan, B means that one side may have borrowed the word by itself |
| `Words` | the word of each dialect. If Berger gives several, it is the one that fits best |
| `Expected` | what the laws give there, without hyphens |
| `Regular`, `Irregular` | the dialects whose word is just that, or not |
| `Alternatives` | other forms that explain as much |
| `Reason` | what does not fit, and a similar word of a neighbouring language where there is one. Of an old loan, first what shows that it is borrowed, then what shows that it is old |
| `Evidence_Keys` | of a new set, and of an entry `pbsk-ia-…`: the keys of its words in Berger's files, the word of Hunza or Nager first |
| `Decision`, `Comment` | as for Munda |

## Open questions

Aryaman has answered the last two. The list takes the first answer of the others.

1. **A vowel \*ẹ between \*i and \*e?** Where Hunza and Nager have i, Yasin has i in some words and e in others: *garí* ‘lamp’ is the same everywhere, but ‘water’ is *ʦʰil* and *ʦel*. No sound beside the vowel tells the two groups apart, and all dialects also have words with e. So one vowel became two, or three became two. *Taken here:* a third vowel \*ẹ, which became i in Hunza and Nager and e in Yasin. *Instead:* \*e, raised to i in Hunza and Nager for no visible reason; \*i, lowered to e in Yasin for no visible reason.
2. **\*ny in six words?** Hunza and Nager y stands beside Yasin ny at the beginning (*uyám* and *nyam* ‘sweet’), and n beside in at the end of a stem (*ɣán-* and *ɣaín-* ‘count’). *Taken here:* \*ny, two consonants, of which Hunza and Nager lost one. *Instead:* \*ñ, a sound of its own; no form for these words.
3. **What about Hunza u beside Yasin e or i?** Twelve sets have it, such as *gármun* and *gármen* ‘eagle’, and no sound beside the vowel explains it. *Taken here:* \*u, and the Yasin vowel is an exception. *Instead:* a further vowel, such as \*ü.
4. **Should borrowed words get a form too?** *Decided by Aryaman on 2026-12-31:* yes, where both dialects follow the laws, marked as an old loan. These are the 20 forms marked “Old loan:”.
5. **Forms for words that only Hunza and Nager have?** *Decided by Aryaman on 2026-12-31:* yes, a form for these two together, marked as such. These are the 315 forms of Proto-Hunza-Nager.
