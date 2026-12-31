# Jambu's own reconstructions

Proto-forms that no publication has, or that differ from the published one. Claude worked them out from the words in Jambu. **None of them counts until Aryaman Arora has accepted it**: only rows with `accepted` in the column `Decision` reach the tables. There they carry the tag `jambu-reconstruction` and the source `jambu2026munda`, so nobody can take them for published forms.

So far there is one family, Munda. Aryaman reads and decides on the proposals on a page outside this repository, which has every word of each set and the laws that it went through. On 2026-12-31 Aryaman accepted 189 of the 366: all 63 that differ from Rau's form, the 93 sets of grade A to C that had no reconstruction, and the 33 new sets of grade A and B. The others are not decided yet.

| File | Content |
|---|---|
| `munda.csv` | one row for each proposal, or for each set that gets none, with the reason |
| `munda-words.csv` | words without an origin that the laws derive from one of the forms |

## How the forms were found

A set of 75 sound laws leads from Proto-Munda to each of twelve languages. A computer applies them to a proposed form, in order and without exception, and compares the result with the words. The form of a set is the one that explains the words of most branches; the languages in which it fails are listed. The laws are not part of this repository yet.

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

The 669 words of existing entries are linked whether or not the proposed form is accepted. Those of a new set wait until the set is accepted: 235 are linked, 336 wait.

## Open questions

These choices run through many sets. The list is built on the first answer of each; `munda.csv` has to be made again if Aryaman decides otherwise. So far Aryaman has decided the last one.

1. **Give Proto-Munda two more vowels, \*ɨ and \*ɤ?** Rau 2019 writes six vowels and numbers the ones that fit none of them. Two of these numbers come back in many sets with the same outcomes. With \*ɨ, Kharia has i or u, Sora ɨ, Gorum u, Gutob and Gtaʔ i. With \*ɤ, Santali has e, Mundari i, Kharia o, Juang i, Sora e and Gorum u. In the 53 sets concerned, the laws explain 212 of 277 cases (one language in one set) with the two vowels, and 148 with the best spelling that does without them. *Taken here:* yes, written \*ɨ and \*ɤ. *Instead:* yes, but keep Rau’s numbers (v₃, v₇) instead of letters; no, leave these vowels open.
2. **Write ‘bite’ and ‘grab’ with \*ə, against Rau’s \*a?** In these two sets North Munda and Gtaʔ have a, while Juang, Gutob and Remo have o. In \*daˀp ‘cover’ and \*gam ‘say’ all languages have a. So the two groups need two vowels, and \*ə becomes a before a final p in North Munda and Gtaʔ. *Taken here:* \*k₂əˀp, \*səˀp. *Instead:* \*k₂aˀp, \*saˀp as Rau has it, with o unexplained.
3. **‘You’ (one person): \*am or \*əm?** Gutob nom, Remo no and Gorum enom have the vowel that \*əm would give. Kharia and Juang am need \*a, and so does Sora. *Taken here:* \*am, with o in Gorum, Gutob and Remo as an exception. *Instead:* \*əm, with a in Kharia, Juang and Sora as an exception.
4. **‘Rain’: \*gɨma or \*gəma?** Juang gima, Gutob gum and Sora gum speak for a high vowel, North Munda gama for \*ə. Neither form explains more than two branches, and Sidwell and Rau 2015 have \*gəma. *Taken here:* \*gɨma. *Instead:* \*gəma; leave it open.
5. **‘Stand’: \*təŋən or \*tənəŋ?** North Munda, Kharia and Juang have the two nasals in the order ŋ, n (Santali teŋgon, Kharia toŋgon). Sora tənəŋ, Gorum tinaŋ, Gutob tunon and Remo tinaŋ have n first. One of the two halves has swapped them. *Taken here:* \*təŋən. *Instead:* \*tənəŋ; give both, as Rau does.
6. **‘Fly’ (the insect): \*əroj or \*əroˀc?** Sora, Gorum and Gutob have forms with -j and with -ˀc, Kharia has -j. The same change of final j to ˀc is seen in Sora moˀc ‘one’ and boˀc ‘girl’, so -j is the older ending. *Taken here:* \*əroj. *Instead:* \*əroˀc.
7. **Why do Sora and Gorum keep s- in four words?** An s- at the beginning is lost in 15 sets (\*siˀ ‘louse’, \*sim ‘fowl’, \*səŋəl ‘fuel’) and stays in four: \*saŋsaŋ ‘turmeric’, \*sən ‘go’, \*siˀt ‘be lost’, \*sajel ‘wild buffalo’. A second sibilant would explain them, but nothing else in Munda speaks for one, and four words are few. *Taken here:* four exceptions without an explanation. *Instead:* a second sibilant, written \*š.
8. **Santali o where the laws give u.** Of 45 Santali words that should have u, 11 have o in at least one source, and four only o: boj ‘girl’, tojo ‘jackal’, osoˀk ‘thin’, abo ‘we’. No neighbouring sound separates them from the others. *Taken here:* exceptions, listed as an irregular change. *Instead:* a separate vowel in Proto-Munda.
9. **Final ˀt that shows up as r or ɽ.** ‘Goat’ is merom in North Munda and Kharia, but Sora has -meˀt. The same is seen in Kharia ɟoŋgor ‘red’, Mundari tuɽ ‘squirrel’ and Gutob biɽ ‘sow’. In ‘goat’ the r stands before an ending and may be the voiced form of the t. *Taken here:* \*ˀt, with r as an irregular change. *Instead:* a final \*r in these words, which became ˀt elsewhere.
10. **What about sets that only North Munda has?** 20 sets have regular words in North Munda alone. A form for them is Proto-North-Munda, and nothing shows that it was in Proto-Munda. *Taken here:* label them Proto-North-Munda. *Instead:* give them a Proto-Munda form with a question mark; leave them without a form.
11. **What about new sets with only two branches?** When I matched meanings at random, sets with words in three branches came up 21 times against 222 real ones, but sets with two branches 712 times against 1,705. So about four in ten of the two-branch sets are chance. Those listed here were picked by hand from the better ones. *Taken here:* add only the ones that you accept one by one. *Instead:* add all of them, tagged as uncertain; leave them all out.
12. **Where a form differs from Rau’s, which one heads the entry?** *Decided by Aryaman on 2026-12-31:* ours is the headword, Rau’s stands below it. Jambu’s own form carries its own tag and source, so nobody can take it for a published one.

## Commands

    uv run python reconstructions.py check
    uv run python reconstructions.py install

After a decision, fill in `Decision` and run `install`. It writes the accepted forms as the source `20261231-jambu-munda`, what each of them rests on as a text on its entry, and the links of their words into the etymology sidecars. An accepted form becomes the headword, and the entry keeps its address. A published form stays below it as a variant, with its own source. A cited word gives way.
