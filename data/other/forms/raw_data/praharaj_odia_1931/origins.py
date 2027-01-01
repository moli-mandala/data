"""What the brackets after the word class say: places, registers, the make-up of a Sanskrit word, and the words that it comes from."""

from __future__ import annotations

import csv
import functools
import re
from dataclasses import dataclass, field
from pathlib import Path

import labels
from labels import pattern
from odia import romanise, tidy
from parse import ODIA, SPACES, WORD, split_top
from sanskrit import root, sanskrit

SHORT = {
    "Sanskrit": "Sk.", "Vedic": "Ved.", "Prakrit": "Pk.", "Pali": "Pa.", "Hindi": "H.", "Bengali": "B.", "Marathi": "M.", "Gujarati": "G.", "Nepali": "N.",
    "Assamese": "A.", "Maithili": "Mth.", "Odia": "O.", "Punjabi": "P.", "Sindhi": "S.", "Sinhala": "Sgh.", "Braj": "Brj.", "Bihari": "Bi.", "Urdu": "Urdu", "Arabic": "Ar.",
    "Persian": "Pers.", "Turkish": "Turk.", "English": "Eng.", "Portuguese": "Port.", "Italian": "It.", "Greek": "Gk.", "Latin": "Lat.", "German": "Germ.",
    "French": "Fr.", "Dutch": "Du.", "Hebrew": "Hebr.", "Spanish": "Sp.", "Telugu": "Tel.", "Tamil": "Tam.", "Dravidian": "Drav.", "Kannada": "Kan.", "Malay": "Malay",
    "Chinese": "Chin.", "Burmese": "Burm.", "Japanese": "Jap.", "Santali": "Sant.", "Kol": "Kol", "Ho": "Ho", "Mundari": "Mu.", "Kandha": "Kandha", "Savara": "Savara",
    "Gondi": "Gondi", "Bhatri": "Bhatri", "Laria": "Laria", "Tibetan": "Tib.", "Danish": "Dan.", "Saxon": "Sax.", "Lithuanian": "Lith.", "Prussian": "Pruss.",
}
CASE = r"(?:ପ୍ରଥମା|ଦ୍ୱିତୀୟା|ତୃତୀୟା|ଚତୁର୍ଥୀ|ପଞ୍ଚମୀ|ଷଷ୍ଠୀ|ଷଷ୍ଟୀ|ସପ୍ତମୀ|[0-9୦-୯] ?(?:ମା|ୟା|ୀୟା|ର୍ଥୀ|ଥୀ|ମୀ|ମ|ୟ|ଯା|(?:ଷ|ଷ୍ଠ|ଷ୍ଟ|ଣ୍ଠ|ଷଷ୍ଠ|ଶ୍ଠ|ଠ|ପ୍ତମ)(?:ୀ|ି)?)?)"
COMPOUNDS = [(pattern(text), name) for text, name in (              # tried in this order at every place of the remark
    (r"ନଞ୍?[ .]*(?:ତତ୍?(?: ?ପୁରୁଷ)?|ସମାସ)?|ନଞ୍ ?ତତ୍ ?ପୁରୁଷ", "negative tatpuruṣa"),
    (rf"(?:{CASE}[ .]*(?:(?:ବା|ଓ|କିମ୍ବା) *{CASE}[ .]*)?)?(?:ଅଲୁକ୍[ .]*)?(?:ଉପପଦ[ .]*)?ତତ୍?[ .]*(?:ପୁରୁଷ)?", "tatpuruṣa"),
    (r"(?:ସହାର୍ଥ|ଉପମିତ|ଉପମାନ|ବ୍ୟତିହାର|ନଞ୍)?[ .]*ବ(?:୍ର)?ହ[ୁିୂ]?[— ]*ବ(?:୍ର)?[ୀିା]?ହ[ିୀ]?", "bahuvrīhi"),
    (r"(?:ମ[. ]*ପ[. ]*ଲୋ?(?:ପୀ|ପ)?|ମଧ୍ୟ ?ପଦ ?ଲୋପୀ?)[ .]*(?:କର୍ମ ?ଧା(?:ରୟ)?|ସମାସ)?", "karmadhāraya with the middle word left out"),
    (r"ରୂପକ[ .]*(?:କର୍ମ ?ଧା(?:ରୟ)?|ସମାସ)?", "metaphorical compound"),
    (r"(?:ଉପମିତ|ଉପମାନ|ଉପମା)[ .]*(?:କର୍ମ ?ଧା(?:ରୟ)?|ସମାସ)?", "comparing compound"),
    (r"କର୍ମା? ?ଧା(?:ରୟ)?", "karmadhāraya"), (r"ଉପପଦ[ .]*(?:ସମାସ)?", "upapada"), (r"(?:ସମାହାର)?[ .]*ଦ୍[ୱବ]?ି ?ଗୁ|ଦିଗୁ", "dvigu"),
    (r"(?:ସମାହାର|ଇତରେତର)?[ .]*ଦ୍[ୱବ]?ନ?୍?ଦ୍?[ୱବ]?[ .]*(?:ସମାସ)?", "dvandva"), (r"ସମାହାର", "samāhāra compound"),
    (r"ଅବ୍ୟୟୀ ?(?:ଭାବ)?[ .]*(?:ସମାସ)?", "avyayībhāva"), (r"ନିତ୍ୟ[ .]*ସମାସ", "nitya compound"), (r"ପ୍ରାଦି[ .]*(?:ସମାସ|ତତ୍)?", "compound with a prefix"),
    (r"ଅଲୁକ୍[ .]*(?:ସମାସ)?", "aluk compound"), (r"ସୁପ୍ ?ସୁପା?୍?[ .]*(?:ସମାସ)?", "supsupā compound"),
)]
JOINING = pattern(r"[\s.,/—–-]*(?:(?:ବା|ଓ|କିମ୍ବା|ଏବଂ|କିଂବା)\s+)?")
# "+ agent. aka": what a suffix stands for; the grammar's labels are not words
SUFFIX_SENSE = pattern(r"(?:(?:କର୍ତ୍ତୃ|କର୍ମ|ଭାବ) ?ବାଚ୍ୟ(?:େ|ରେ)?|ଅ(?:ଭ|ଦ୍ଭ)[ୁୂ]ତ,? ?ତ(?:ଦ୍?|୍)? ?(?:ଦ୍)?(?:ଭାବେ?)?[ .]*|[^\s+;,.]+ ମଧ୍ୟରେ|(?:[^\s+;,.]+ )?ଅର୍ଥରେ|(?:[^\s+;,.]+ )?ଅର୍ଥେ|(?<![\u0b00-\u0b7f])(?:କର୍ତ୍ତୃ|କର୍ତ୍ତ୍ର|କର୍ତ୍ତା|କର୍ତ୍ତ|କତ୍ତୃ|କର୍ତୃ|କର୍ମ|କରଣ|ଅଧିକରଣ|ଅଧି|ଅପାଦାନ|ସମ୍ପ୍ରଦାନ|ଭାବ)(?:ରେ|େ)?(?![\u0b00-\u0b7f])|ସ୍[ୱବ]ାର୍ଥେ?|[^\s+;,.]*(?:ଅର୍ଥରେ|ାର୍ଥେ|ାର୍ଥରେ|ର୍ଥେ|ଅର୍ଥେ)|ସ୍ତ୍ରୀ|ସଂଜ୍ଞା(?:ର୍ଥ(?![େର]))?|ଆଗମ(?![\u0b00-\u0b7f])|ନିପାତନେ?)\s*[.।]?\s*")
DICTIONARY = pattern(r"\s*[—–.,-]*\s*(?<![\u0b00-\u0b7f])(?:ହିନ୍ଦ[ିୀ]|ହି)[ .—–-]*(?:ଶବ୍ଦ ?ସାଗର|ଶ(?:ବ୍ଦ)?[ .]*(?:ସା(?:ଗର)?)?(?=$|[\s.,;)]))[ .]*(?:ଭାବପ୍ରକାଶ)?")
AUTHOR = pattern(r"[\s.,=(—–-]*(?<![\u0b00-\u0b7f])(?:(?:ଯୋଗେଶ୍? ?ଚନ୍ଦ୍ର|ଯୋଗୋଶ୍ଚନ୍ଦ୍ର|ଜ୍ଞାନେନ୍ଦ୍ର|ବିଶ୍ୱକୋଷ|ଶବ୍ଦକଳ୍ପଦ୍ରୁମ|ମେଦିନୀକୋଷ|ପ୍ରକୃତିବାଦ|ଭାବପ୍ରକାଶ|ବିମ୍ସ୍|ଗୋପୀନାଥ ନନ୍ଦ|ରାଜନିର୍ଘଣ୍ଟ|ଆପ୍ତେ)(?![\u0b00-\u0b7f])|(?<=[—(])(?:ହେମଚନ୍ଦ୍ର|ନନ୍ଦେ|ହରେକୃଷ୍ଣ ଦ୍ରବ୍ୟଗୁଣ))['’)]*(?:\s*ଓ(?=\s|$))?")
SOURCE = pattern(r"(?:ହି[ .]*ଶ(?:ବ୍ଦ)?[ .]*(?:ସା(?:ଗର)?)?|ହିନ୍ଦୀ ଶବ୍ଦସାଗର|ବିଶ୍ୱକୋଷ|ଶବ୍ଦକଳ୍ପଦ୍ରୁମ|ବାଚସ୍ପତ୍ୟ|ଅମର(?:କୋଷ)?|ଯୋଗେଶ୍?ଚନ୍ଦ୍ର|ମେଦିନୀକୋଷ)")
SUFFIX_NEXT = pattern(r"[^=+]+ବା\s*\+\s*(?:ଭାବ|କର୍ତ୍ତୃ|କର୍ମ|କରଣ|ଅଧିକରଣ|ଅଧି|ସ୍ୱାର୍ଥେ|ସଂଜ୍ଞା|ସ୍ତ୍ରୀ)")
INFLECTION = pattern(r"^\(?[୦-୯\d]\s*ମା[ .,]*[୦-୯\d]\s*ବା?(?:ଚନ)?\.?\)?$|^\(?[୦-୯\d]\s*(?:ମା|ୟା|ୀୟା|ଥୀ|ର୍ଥୀ|ମୀ|ଷ୍ଠୀ|ମ|ୟ)?\.?\s*[୦-୯\d]?\s*(?:ବ|ବଚନ)?\.?\)?$|^(?:ଏକବଚନ|ବହୁବଚନ|ଏକବ|ବହୁବ)\.?$")
ECHO = pattern(r"(?:(?:ନିରର୍ଥକ|ଅନର୍ଥକ|ଅର୍ଥହୀନ|ଅର୍ଥଶୂନ୍ୟ|ଅନୁକରଣ|ଧ୍ୱନ୍ୟାତ୍ମକ|ନିତ୍ୟ|ଦ୍ୱିତୀୟ|\d ?ୟ)[ .]*)*(?:ସହଚର|ଅନୁଚର)(?:[ .]*ଶବ୍ଦ(?:ଦ୍ୱୟ)?)?")
PAIRED = [(pattern(text), note) for text, note in (
    (r"(?:ଏକାର୍ଥ|ସମାର୍ଥ|ସମାନାର୍ଥ|ଏକ ଅର୍ଥ)(?:କ|ବୋଧକ| ବୋଧକ)?[ .]*(?:ଦ୍ୱିତୀୟ[ .]*)?ସହଚର(?:[ .]*ଶବ୍ଦ(?:ଦ୍ୱୟ)?)?", "a pair of words of like meaning"),
    (r"ବିପରୀତ(?:ାର୍ଥ|ାର୍ଥକ|ାର୍ଥବୋଧକ)?[ .]*(?:ଦ୍ୱିତୀୟ[ .]*)?ସହଚର(?:[ .]*ଶବ୍ଦ(?:ଦ୍ୱୟ)?)?", "a pair of words of opposite meaning"),
    (r"(?:ଆପେକ୍ଷିକ|ସାପେକ୍ଷ)[ .]*ସହଚର(?:[ .]*ଶବ୍ଦ(?:ଦ୍ୱୟ)?)?", "a pair of related words"),
)]
# grammarians' remarks: the feminine, an irregular form, a letter added or changed, a bare suffix
GRAMMAR = pattern(r"(?:(?:ପର|ପୂର୍ବ)?ନିପାତନ?(?:[ .]*ସିଦ୍ଧ)?(?:ରେ)?|[ଣଷ]ତ୍ୱ[ .]*ବିଧାନ|[^\s+]{1,4}[ .]*ଆଗମ|\S{1,5} ସ୍ଥାନରେ \S{1,5}(?: (?:ଆଦେଶ|ଉଚ୍ଚାରଣ))?"
                  r"|ପ୍ରତ୍ୟୟ|ଉପସର୍ଗ|ପଦ|ଶବ୍ଦ|(?:ସ୍ତ୍ରୀ|ଭାବ|କର୍ତ୍ତୃ|କର୍ମ|କରଣ)[ .]+\S{1,3}|ଅ|ଆ|ଈ|ଇ|ଯ|ୟ|କ|ତ|ତ୍ୱ|ତା|ଇନ୍|ଇକ|ଇୟ|ଅନ|ଊର|ଊକ|କ୍ୱିପ୍|ବିଚି[— ]*କିତ୍ସ୍ୟ|ସନ୍ଧି\S*(?: .*)?)")
AMBIGUOUS = {tidy(w) for w in "ତା ଇ ଆ ପା ଲା ଉ ମ ଗୁ ଓ ଦେ ଫ ତେ ତୈ ହୋ".split()}        # suffixes and roots of a Sanskrit word, unless it is compared
NAME = tidy("ନାମ")
SAME = "="                                                        # stands for the word itself in another language
THE_SAME = pattern(r"(?:(?:ଏହି|ଏ|ସେହି|ସମ|ସମାନ|ଏକ) ?ଅର୍ଥ(?:ରେ|ରେ ବି)?[ .,]*)?(?:ଏହି|ଏ|ସେହି|ସମ|ସମାନ|ଏକ|ଅନୁରୂପ) ?(?:ଶବ୍ଦ|ରୂପ)?|(?:ଏହି|ଏ|ସେହି|ସମ|ସମାନ|ଏକ) ?ଅର୍ଥ(?:ରେ)?[ .,]*(?:ଶବ୍ଦ)?|ଶବ୍ଦ|ଐ")
NAMED = pattern(r"^(?:ଅନ୍ୟ ?)?ନାମ(?:ାନ୍ତର)?\s*(?:[—–:.,-]+\s*|\s)(?=\S)")
IMITATION = pattern(r"(?:(?:ଓ|ବା) \S+ ?)?(?:ସ୍କୁଲ ପାଠ୍ୟ ପୁସ୍ତକରୁ|ଭାଷାରୁ?|ଉଚ୍ଚାରଣ(?:ର|ରୁ)?|ପ୍ରତ୍ୟୟର?|ରୁ|ର|ଶବ୍ଦ(?:ର|ରୁ)?|ଶବ୍ଦର ଉଚ୍ଚାରଣରୁ?)?\s*(?:ଅନୁକ(?:ୃତ|ରଣ(?:ରେ)?)|ଗୃହୀତ|ଆଗତ|ଆନୀତ|ଅନୁବାଦ)")
IMITATED = pattern(r"(?:ଶବ୍ଦ)?(?:ର|ରୁ)? ?(?:ଅନୁକ(?:ୃତ|ରଣ(?:ରେ)?)|ଗୃହୀତ|ଆଗତ|ଆନୀତ)$")
THEN_COMPARE = pattern(r"(?:^|[\s,;.—–-])(?:ତୁଳ(?:ନୀୟ|ନା(?: ?କର)?)?|ତୂଳ|ତୁଲ|ତୁଳଃ)[\s.,;—–-]*$")
REMARKS = pattern(r"^\S*ଦେଶୀୟ ନାମ (?=\S)|^(?:ଓଡ଼ିଆ |ଫାର୍?ସୀ )?ପ୍ରତ୍ୟୟ[ .]+(?=\S)|(?<=ଅତ୍)[ .]*ଶତୃ$|(?<=ନ)[ .]*ଶାନଚ୍$| ଯାହାର$|(?: ଶବ୍ଦ)?ର? (?:ଅଶୁଦ୍ଧ|ଅପଭ୍ରଷ୍ଟ|ବିକୃତ)[ .]*(?:ଉଚ୍ଚାରଣ|ବ୍ୟବହାର|ପ୍ରୟୋଗ|ରୂପ|ଆକାର)$|ର? ଅପଭ୍ରଂଶ$")
CAUSATIVE = pattern(r"^(?:ଣିଜନ୍ତ )?(\S+?)[.]? (?:ଣିଚ୍?|ଣିଜନ୍ତ(?:ରେ)?|ସନ୍?|ସନନ୍ତ|ଇଚ୍ଛାର୍ଥେ ସନ୍?|[ଯଜ][ଙଞ]୍?[ .]*ଲୁ?ଗନ୍ତ|[ଯଜ] ?ଙ ଲୁଗନ୍ତ)(?:[ ,.].*)?$")
VERBAL = pattern(r"(?!(?:ଦିବା|ଶିବା|ସେବା|\S*(?:୍|ସେ|ଶି)ବା)$)(?:\S+ ){0,3}\S*(?:[ିେଇ]ବା|ହେବା|ଦେବା|ନେବା|ଯିବା|ହୋଇବା)")
GENDER = {tidy(t): g for t, g in (("ପୁଂ", "m"), ("ପୁ", "m"), ("ଫୁ", "m"), ("ସ୍ତ୍ରୀ", "f"), ("କ୍ଳୀ", "n"), ("ନପୁଂ", "n"))}
QUOTED = pattern(r"^(?:ଉ|ଉଦା)[\s.]*(?:[—–:-]|$)|^(?:ଯଥା)\s*[—–:-]|[।॥].*[।॥]")        # "ଉ" is always an example; Urdu is written out
COMPARE = pattern(r"^\(?(?:ତୁଳ(?:ନୀୟ|ନା|ା(?=\.))?|ତୂଳ|ତୁଲ|ତୁଳଃ)(?=କର|[^\u0b00-\u0b7f]|$)\s*[.,;—:]*\s*(?:କର\s*[.—]*)?")
COMPARE_ALONE = pattern(r"(ତୁଳ(?:ନୀୟ|ନା)?|ତୂଳ|ତୁଲ)\s*[.,]?\s*;\s*")
LABEL = re.compile(rf"(?<![{ODIA}])(?P<name>{labels.LANGUAGE})(?:\s*{tidy('ଭାଷା')}(?:{tidy('ର|ରେ')})?)?\s*(?:(?P<mark>[.,]?\s*[—–-]+|[.,])\s*|\s+(?=[{ODIA}]))")
UNDOTTED = {tidy(w) for w in "ସଂ ବଂ ହି ଫା ଇଂ ପ୍ରା ପାଲି ବଙ୍ଗଳା ହିନ୍ଦୀ ମରାଠୀ ତୁର୍କୀ ପର୍ତ୍ତୁଗୀଜ ପର୍ତୁଗୀଜ ଉର୍ଦ୍ଦୁ ଉର୍ଦୁ ଉର୍ଦ୍ଦୂ ସାନ୍ତାଳୀ ଗୁଜରାଟୀ ତେଲଗୁ ତାମିଲ ଗ୍ରୀକ୍ ଗ୍ରୀକ ଲାଟିନ୍ ଲାଟିନ ଫରାସୀ ଫ୍ରେଞ୍ଚ ପାରସୀ ଆରବୀ ପ୍ରାକୃତ ସଂସ୍କୃତ".split()}
BOTH = re.compile(rf"(?P<one>{labels.LANGUAGE})\s*[.]?\s*(?:,|(?:{tidy('ଓ')}|{tidy('ବା')})\s)\s*(?P<two>{labels.LANGUAGE})\s*[.]?")
ALONE = re.compile(rf"\(?(?P<name>{labels.LANGUAGE})\s*[.।]?\)?")
OR = pattern(r",|\s(?:ବା|କିମ୍ବା|କିଂବା)\s")
BARE = pattern(r"(?:ଧାତୁ|ରୁ|କିମ୍ବା|ବା|ଓ|ଏବଂ|ବିଭକ୍ତିରେ|ପ୍ରତ୍ୟୟ|ଉପସର୍ଗ)")          # what "+" never joins
EMPTY = pattern(r"(?:ଭାଷା|ଶବ୍ଦ|ଶବ୍ଦରୁ|ରୁ|ଧାତୁ|ଧାତୁରୁ|ଧାତୁ ଧାତୁ|ଏହି ଅର୍ଥରେ|ଏ ଅର୍ଥରେ|ସମ ଅର୍ଥରେ|(?:ଏହି|ଏ|ଏକ|ସେହି|ସମାନ) ?(?:ଶବ୍ଦ|ରୂପ).*|ଅନୁରୂପ|ଜାତ|ଅନୁକୃତ|ଅନୁକରଣ|ଅପଭ୍ରଂଶ|ପ୍ରାଚୀନ|ବୈଦିକ|ବିଣ|ଧ୍ୱନ୍ୟନୁକରଣ|ଅପଭ୍ରଷ୍ଟ|କିମ୍ବା|ବା|ଓ|ଏବଂ)")


# the book explains some origins in whole sentences: what is a word of a sentence, and what never stands in an etymon
NAMED_FORM = pattern(r"^(?:ଏଠାରେ )?['‘’]?([^\s'‘’]+)['‘’]? (?:ଶବ୍ଦ|ଧାତୁ|ପଦ)(?:ର|ରୁ|ଟି|ଜ)?(?: |$)")
FURTHER = pattern(r"^[^।;—]*\S(?=\s*(?:।|;|—))|^\S+?(?=[.]\s)|^\S+(?=\s+(?:କିନ୍ତୁ|ମାତ୍ର|ଅର୍ଥାତ୍|ଏହା(?:କୁ|ର)?|ଏମାନେ|ଏଥିରୁ)\s)")
SENTENCE = pattern(r"(?:^|\s)['‘’]?(?:ଏହା(?:କୁ|ର)?|ଏ|ଏହି|ଏଥି\S*|ଯାହା\S*|ଯେ\S*|ଯହିଁ\S*|ଯଥା|ଯାହାଙ୍କ|କେହି|ଅଥବା|ଅର୍ଥାତ୍|କିନ୍ତୁ|କେବଳ|ମଧ୍ୟ|ପରି|ପାଇଁ|ସଙ୍ଗେ|ନିଷ୍ପନ୍ନ|ଉତ୍ପନ୍ନ|ବ୍ୟବହୃତ|ବ୍ୟବହୁତ|ବ୍ୟବହାର\S*|ପ୍ରୟୋଗ|ନିରର୍ଥକ|ସହଚର"
                   r"|ଆକାର|ରୂପ|ନାମରୁ?|ଅଛି|ହୁଏ|ହୋଇ|କରା|କରି|କଲେ|ହେବା|କରିବା|ଥିବା\S*|ଇତ୍ୟାଦି|ଆଦି|ସାଙ୍କେତିକ|ଉଚ୍ଚାରଣ\S*|ପ୍ରତ୍ୟୟ|ଭାଷା(?:ରେ)?|ବହୁବଚନ|ବହୁ|ଦ୍ୱାରା|ଦେଶର?|ନଗର\S*|ବିଶେଷ|ଅର୍ଥ|ଅନୁବାଦ|ଅଶୁଦ୍ଧ|ଅସୁଦ୍ଧ|ଦେଶୀୟ?|ଦେଶଜ|ସଂସ୍କୃତ|ଓଡ଼ିଆ(?:ରେ)?|ଇଂରାଜୀ"
                   r"|ନିତ୍ୟ|ଶେଷ|ପୁନଃ|ଅତି|ଅଧିକରଣ\S*|ସ୍ଥାନରେ|ସ୍ଥଳରେ|ନିରର୍ଥକ|ଏକାର୍ଥକ|ସମାସ)['‘’]?(?=\s|$)|(?:ରେ|ରୁ|ଙ୍କ|ଙ୍କର|ାଏ|ନ୍ତି|ିବା|ୱାରା|ଅର୍ଥରେ|ଇଅଛି|ିଅଛି)['‘’]?(?=\s|$)")


def etymon(part: str) -> tuple[str, bool]:
    """The word that an explanation of three words or more names, or nothing; and whether it is a root."""
    if part.count(" ") < 2:
        return part, False
    if named := NAMED_FORM.match(part):
        return named.group(1), "ଧାତୁ" in named.group(0)
    if first := FURTHER.match(part):
        part = first.group(0).strip(" .।;—'‘’")
        if part.count(" ") < 2 and not SENTENCE.search(part):
            return part, False
    return ("", False) if SENTENCE.search(part) or part.count(" ") > 4 else (part, False)


# what the grammar says around a word of two or three: "ଅଥବା …" (or), "… ଧତୁ" (root), "…ର ସ୍ତ୍ରୀଲିଙ୍ଗ" (feminine of …)
BEFORE = pattern(r"^(?:(?:ଅଥବା|କିମ୍ବା|ତୁ[ଳଲ]?\.|ଓ|ଯଙ୍?|ଲୁଗନ୍ତ|ଯଙ ଲୁଗନ୍ତ|ଯଙନ୍ତ|ସଙ୍ଗେ|ଏଠାରେ|ଉଚ୍ଚାରଣ|ଉପସର୍ଗ|ଧ୍ୱନ୍ୟନୁକରଣ)\s+)+")
SENSE_FIRST = pattern(r"^(?:ରେ|ତଦ୍ୟୁକ୍ତ|ସମ୍ବନ୍ଧେ|ଘଟିବା|ଯିବା|ଲିଙ୍ଗରେ|\S*ବାଚ୍ୟରେ|ଭବିଷ୍ୟତରେ|ଶୀଳାର୍ଥ|ଶତୃ|କ୍ରିୟା\.|କର୍ମ\.|ଉପପଦ)\s+")       # of a suffix
AFTER = pattern(r"\s+(?:\?|ଯାହାର|ଯାହାଙ୍କର|ଯାହାକୁ|ଯାହାଦ୍ୱାରା|ଯାହା|ଯେ|ଯହିଁରେ|ଶବ୍ଦଜ|ପୁଂଲିଙ୍ଗ|(?:ବର୍ଣ୍ଣ |ଅକ୍ଷର )?ବିପର୍ୟ୍ୟୟ|(?:ପୌନଃ ?ପୁନ୍ୟାର୍ଥେ )?ଦ୍ୱିତ୍ୱ|ପ୍ରତ୍ୟୟର?|ଉପସର୍ଗ|ଶତୃ|ଧ୍ୱନ୍ୟନୁକରଣ)$|(?<=\S)ର ଅପଭ୍ରଷ୍ଟ$|(?<=ବା) କ୍ରିୟା$")
ROOTED = pattern(r"\s+(?:ଧତୁ|ଦାତୁ|ଧାତୁଜ|ଧାତୁର|ନାମ(?= ଧାତୁ)|ଧାତୁ)[ .?]*$")
FORM_OF = pattern(r"^(\S+?)(?:['’]?ର|ଙ୍କର) (?:ଅପଭ୍ରଂଶ|ସ୍ତ୍ର[ୀା]ଲିଙ୍ଗ(?: \S+)?|ବହୁବଚନ|ସାଙ୍କେତିକ|ଦ୍ୱିତ୍ୱ|(?:ଅକ୍ଷର |ବର୍ଣ୍ଣ )?ବିପର୍ୟ୍ୟୟ|ଅନୁକରଣରେ|'\S+' ଲୋପ)$")
CAME_FROM = pattern(r"^(\S{3,}?)(?:ଠାରୁ|ରୁ) (?!ଲଘୁ|ମିତ୍ର|ପର$|ଧର$)\S+$")
NO_WORD = pattern(r"^(?:\S+ )*(?:\S*[ାଅ]ର୍ଥରେ|ଲୁଗନ୍ତ|ଶବ୍ଦ(?:ଦ୍ୱୟ|ତ୍ରୟ)ର ସାଙ୍କେତିକ|ସାଙ୍କେତିକ \S+|ସହଚର(?: ଶବ୍ଦ)?|ଅନୁବାଦିତ|ପ୍ରଚଳିତ|ବ୍ୟବହୃତ(?: \S+)?|ପ୍ରୟୋଗ|ଥିବାରୁ|ଥିବାରୁ|କରିବାରୁ|ଉଦ୍ଧୃତ|ପରିଭାଷା|ବାକ୍ୟର ଅର୍ଥ|ଚିହ୍ନନ୍ତି)$|^(?:ଦେଶୀୟ|କଚିରିଆ|ସ୍ପେନ୍‌?ଦେଶୀୟ) ଭାଷାର?$|^ଅଛି$|^ର ସାଙ୍କେତିକ$|^(?:ଉପପଦ )?(?:ସମାସ|ତତ୍ ପୁରୁଷ)$")
ENDING_IN_RU = {tidy(w) for w in "ଗୁରୁ ଶତ୍ରୁ ମରୁ ତରୁ ଚାରୁ ମେରୁ ଡମରୁ ଶିଗ୍ରୁ ଟ୍ରୁ ପୁରୁ କୁରୁ ଦାରୁ ଭୀରୁ ଋରୁ ଊରୁ ବାରୁ".split()}


def bare(part: str, root: bool) -> tuple[str, bool]:
    """An etymon without what the grammar says of it, or nothing if no word is left."""
    if " " not in part:
        return part, root
    before = ""
    while " " in part and part != before:
        before = part
        if NO_WORD.match(part):
            return "", False
        part = SENSE_FIRST.sub("", BEFORE.sub("", part))
        if ROOTED.search(part):
            part, root = ROOTED.sub("", part), True
        if root:
            part = re.sub(tidy(r"\s+ନାମ$"), "", part)              # "କଣ୍ଡୂୟ ନାମ ଧାତୁ": the root of a verb made from a noun
        if of := FORM_OF.match(part):
            part = of.group(1)
        elif (of := CAME_FROM.match(part)) and part.split()[0] not in ENDING_IN_RU:
            part = of.group(1)
        else:
            part = AFTER.sub("", part)
    return ("" if NO_WORD.match(part) else part), root


@dataclass(slots=True)
class Word:
    language: str
    form: str                                                      # Odia letters, as printed
    root: bool = False
    meaning: str = ""                                              # Odia
    name: str = ""                                                 # of a Sanskrit root, in Latin letters


@dataclass(slots=True)
class Claim:
    relation: str                                                  # from, compare, parts (the make-up of the word itself), name (what Sanskrit calls it)
    words: list[Word] = field(default_factory=list)
    joined: bool = False                                           # the words are parts of one compound, not alternatives


@dataclass(slots=True)
class Sorted:
    places: list[tuple[str, str]] = field(default_factory=list)    # (dialect id, name)
    remarks: list[str] = field(default_factory=list)               # places named a few times, registers
    tags: list[str] = field(default_factory=list)
    compound: list[str] = field(default_factory=list)
    donors: list[str] = field(default_factory=list)                # "(ଫା.)": a language without a word
    claims: list[Claim] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)
    rest: list[str] = field(default_factory=list)


SUFFIXES = {tidy(w) for w in (
    "ଅ ଆ ଇ ଈ ଉ ଊ ତ ତି ତୃ ତୁ ତ୍ର ତ୍ୟ ତା ତ୍ୱ ତବ୍ୟ ତନ ଯ ୟ କ ନ ଣ ମ ର ଳ ଲ ବ ସ ଥ ଅକ ଆକ ଇକ ଈକ ଉକ ଊକ ଅନ ଆନ ମାନ ଅନୀୟ ଆନୀୟ ଈୟ ଏୟ ଇନ୍ ଇନ ଈନ "
    "ଅସ୍ ଅସ ଅତ୍ ଅତ ଅତି ଅନି ଅଥ ଅଥୁ ମନ୍ ବନ୍ ଅର ଆର ଇର ଈର ଉର ଊର ଏର ଓର ଅଳ ଆଳ ଇଳ ଉଳ ଓଳ ବର ଇଷ୍ଣୁ ଇତ ଇତ୍ର ଅଟ ନି ନୁ ମି ରୁ ଅଣ୍ଡ ଅମ ଅମ୍ ଅନ୍ ଅଭ ଅୟ ଆନୀ ଅନୀ "
    "ମତୁ ବତୁ ମତ୍ ବତ୍ ମୟ ଇମନ୍ ଇଷ୍ଠ ତସ୍ କଳ୍ପ ସାତ୍ କ୍ୱିପ୍ କ୍ୱିପ କ୍ବିପ୍ କ୍ବିପ ଶାନଚ୍ ଶାଳଚ୍ ଣିଚ୍ ସନ୍").split()}
# a dash between the parts of a word; after any other word it opens a meaning or a remark ("ନକ୍ତଂ—ରାତ୍ରି", "ବିକଳ—ବିଣ")
DASHED_PARTS = pattern(rf"(?<![\u0b00-\u0b7f])(ଅଞ୍ଜନ(?=—କେଶ)|ନ(?=—ଅବ)|ଗୋ(?=—ପାଳକ)|ଦତ୍ତ(?=—ଅପ)|ଦାହ(?=—ହେତି)|ବିଧାତୃ(?=—ଲିଖନ)|ମଦ୍ୟ(?=—ସନ୍ଧାନ)|(?!\S*ଣିଚ|ଦ୍ୱିତ୍ୱ|(?:{labels.LANGUAGE})—)[\u0b00-\u0b7f]+(?=—[\u0b00-\u0b7f]+[\s.]*ଧାତୁ))—")
DASHED_WORD = pattern(r"(?<![\u0b00-\u0b7f])(ପୃଶ୍ନି|ବିଭ୍ର|ସପ୍ତ)—(?=ପର୍ଣ୍ଣୀ|ମ(?![\u0b00-\u0b7f])|ତ୍ରିଂଶ)")
HYPHENED = pattern(r"^(?:ବେ|ନା|ମା|ଗୁଲ୍|ସନ୍|ମୁଦ୍ଦା|ମେହନତ୍|କମ୍ମାଣ୍ଡର୍|କାଷ୍ଟର)—")
BEFORE_DASH = pattern(r"^(?:ଉଚ୍ଚାରଣ|ପ୍ରତ୍ୟୟ|କର୍ମଧା|ଆଧୁନିକ ନାମ|ଆମ୍ହାରିକ୍ ଭାଷା|ଧ୍ୱନ୍ୟନୁକାରୀ ସହଚର)—|^(?:ଯଥା|ବିଣ[.] ପୁଂ)—.*")
PREFIXED_ROOT = pattern(r"(?<![\u0b00-\u0b7f])(ସମ୍|ଉତ୍|ପରି|ଅଭି|ନିର୍|ନକ୍ତ)(?:\s*[—–-])?\s+(?=[\u0b00-\u0b7f]+[\s.]*ଧାତୁ)")
OTHERWISE = pattern(r"[,;]?\s(?:କିମ୍ବା|କିଂବା|ଅଥବା|ବା)\s+")


def is_suffix(piece: str) -> bool:
    """``କର୍ତ୍ତୃ. ଅଳ ନିପାତନ``: what the grammar adds to a root."""
    left = SUFFIX_SENSE.sub(" ", piece).strip(" .,")
    return not left or left in SUFFIXES


def derivations(text: str) -> list[str]:
    """``ଯୋଗ+ଇନ୍ ବା ଯୁଜ୍ ଧାତୁ+ଇନ୍``: two ways to explain a word, each of them whole."""
    for match in OTHERWISE.finditer(text):
        left, right = text[:match.start()].split("+"), text[match.end():].split("+")
        ended = len(left) > 1 and (is_suffix(left[-1]) or re.search("[—–]", left[-1]) or tidy("ଧାତୁ") in left[-2] and len(SUFFIX_SENSE.sub(" ", left[-1]).strip(" .,")) <= 4)
        begun = not is_suffix(right[0]) or len(right) > 1 and not is_suffix(right[1])                 # "ବା ଆ+ଧା ଧାତୁ+ଇ"
        if ended and begun and (len(right) > 1 or tidy(" ଧାତୁ") in right[0]):
            return [text[:match.start()], *derivations(text[match.end():])]
    return [text]


def pieces_of(text: str) -> tuple[list[str], bool]:
    """Split at "+" and "ଓ" (and), or at commas and "ବା" (or). A meaning after "=" keeps its own commas."""
    text = re.sub(tidy(r"(?<=ଧାତୁ)\s*[—–-]+\s*(?=\S)"), "=", text)
    text = re.sub(r"(?<=[^\s—–-])[—–-]+ +(?=[^\s=+])", "", text)           # a word cut at the end of a line
    joined = "+" in text or bool(re.search(r"\s(?:ଓ|ଏବଂ)\s", text))
    out = []
    for i, part in enumerate(re.split(r"\+(?:\s*ଓ\s)?", text)):
        choice = [part] if "=" in part and "+" in text else re.split(r"\s(?:ଓ|ଏବଂ|ବା|କିମ୍ବା)\s", part)
        if i and len(choice) > 1 and all(map(is_suffix, choice)):              # "+ଯ ବା ତ୍ୟ", "+କର୍ମ ଓ କର୍ତ୍ତୃ. ତ": one suffix
            choice = [p for p in choice if SUFFIX_SENSE.sub(" ", p).strip(" .,")][:1] or choice[:1]
        out += choice
    if not joined:
        parts, out = [c for p in out for c in p.split(",")], []
        for part in parts:
            if out and "=" in out[-1] and "=" not in part:
                out[-1] += "," + part
            else:
                out.append(part)
    return out, joined


AFTER_ROOT = pattern(r"^\s*((?:\S+ )?\S+?)[\s.]*ଧାତୁ(ରୁ)?[\s.,]+(?!ଣି)([^=]*[^\s=.,])[\s.,]*(=.*)?$")


def after_root(part: str) -> tuple[str, str]:
    """``ଭୃ ଧାତୁ. କର୍ତ୍ତୃ. କ୍ୱିପ୍``, ``ମୁଚ୍ ଧାତୁରୁ ମୁକ୍ତ``, ``ଖଳ ଧାତୁ ସଞ୍ଚଳନ``: a root, and the suffix, the word made of it or its meaning."""
    match = AFTER_ROOT.match(part)
    if not match:
        return part, ""
    name, source, rest, meaning = match.groups()
    rest = SPACES.sub(" ", re.sub(r"\([^()]*\)", " ", SUFFIX_SENSE.sub(" ", rest))).strip(" .,()")
    made = " " not in rest and (source or rest[:1] == name.split()[-1][:1]) and not VERBAL.fullmatch(rest) and not rest.startswith(tidy("ବିପର୍ଯ୍ୟ"))
    return name + tidy(" ଧାତୁ"), rest + (meaning or "") if rest in SUFFIXES or made else ""


def endings(parts: tuple[str, str], place: int) -> list[str]:
    """``+ଣିଚ୍ ତ``: two suffixes one after the other."""
    several = SUFFIX_SENSE.sub(" ", parts[0]).split()
    if set(several) == {tidy("ତା"), tidy("ତ୍ୱ")}:                   # both make abstract nouns: one or the other
        return several[:1]
    return several if place and len(several) > 1 and all(s in SUFFIXES for s in several) else list(filter(None, parts)) or [""]


SENSE_ONLY = pattern(r"(?:ସ୍ୱା|ସଂଜ୍ଞା|ଇଚ୍ଛା)ର୍ଥେ|\S*ବାଚ୍ୟେ")


def words_of(text: str, language: str) -> tuple[list[Word], bool]:
    """``ଧନୁର୍ଦ୍ଧର=…``, ``ମେରୁ+ମାଳା``, ``କର୍ଦମ ଓ ପାନୀୟ``, ``ଅବୋଢ଼ା ବା ଅବ୍ୟୂଢ଼ା``."""
    text = PREFIXED_ROOT.sub(r"\1+", DASHED_WORD.sub(r"\1", text))
    parts, joined = pieces_of(text)
    out, parts = [], [p for i, part in enumerate(parts) for p in endings(after_root(part), i) if p or not i]
    for i, part in enumerate(parts):
        part, _, meaning = re.sub(tidy(r"(?<=ଧାତୁ)\s+(?=(?:\S+ )*\S*ବା\s*$)"), "=", part).partition("=")
        if joined and i:
            suffix = SUFFIX_SENSE.sub(" ", part)                   # "+କର୍ତ୍ତୃ. ଅ", but "+କରଣ" alone is a word
            part = suffix if WORD.search(suffix) or SENSE_ONLY.fullmatch(part.strip(" .")) else part
            if suffix := re.fullmatch(rf"\s*[{ODIA}]+\. *(?!{tidy('ଧାତୁ')})([{ODIA}]{{1,5}})\s*", part):
                part = suffix.group(1)
        root = bool(re.search(tidy(r"(?<=\S)[\s.]*ଧାତୁ(?:ରୁ)?(?=\s|$|[.,=]|ଣିଚ)"), part))
        part = re.sub(tidy(r"[\s.]*ଧାତୁ(?:ରୁ)?[ .,]*(?=ଣିଚ|ଣିଜନ୍ତ)"), " ", part)
        part = re.sub(tidy(r"[\s.]*ଧାତୁ(?:ରୁ)?(?=\s|$|[.,=])|\s*(?:ଶବ୍ଦରୁ|ଶବ୍ଦର|ଶବ୍ଦ|ଅପଭ୍ରଂଶ)$|^(?:ମୂଳ|ଏହି ଅର୍ଥରେ|ଏ ଅର୍ଥରେ|ସମ ଅର୍ଥରେ)\s+"), "", part)
        part = SPACES.sub(" ", re.sub(r"\([^()]*\)|[()\[\]]", " ", part)).strip(" .,।;:—–-'\"‘’")
        part = BEFORE_DASH.sub("", REMARKS.sub("", part))
        part = part.replace("—", "-") if HYPHENED.match(part) else re.split(r"\s*[—–]", part, maxsplit=1)[0]
        if joined:                                                 # "ତା, ତ୍ୱ", "ଅ କିମ୍ବା କ": two suffixes to choose from
            part = OR.split(part)[0].strip()
        if caus := CAUSATIVE.match(part):
            part, root = caus.group(1), True
        if language == "Sanskrit" and VERBAL.fullmatch(part) and not root:       # a meaning without its "="
            continue
        part, verbal = etymon(part)
        part, root = bare(part, root or verbal)
        empty = not root and (BARE if joined else EMPTY).fullmatch(part) and not (joined and meaning.strip())
        if WORD.search(part) and not empty and not re.search("[0-9A-Za-z]", part):
            out.append(Word(language, part, root, meaning.strip(" .;—")))
    return out, joined and len(out) > 1


def labelled(text: str, own: str, compared: bool = False) -> list[re.Match]:
    """The language names that stand before a word, not letters that only look like them."""
    out, foreign = [], own == "foreign"
    for match in LABEL.finditer(text):
        name = match.group("name")
        if own == "Sanskrit" and name in AMBIGUOUS and not compared:
            continue
        if name == "ଉ":                                            # "ଉ—" opens an example
            continue
        if match.group("mark") or name in UNDOTTED or "ଭାଷା" in match.group(0) or foreign and not match.start():
            out.append(match)
    return out


def compound_types(text: str) -> list[str]:
    """``6ଷ୍ଠୀ ତତ୍ ବା ରୂପକ``: the names of compounds, if the text holds nothing else."""
    out, i = [], JOINING.match(text).end()
    while i < len(text):
        size, name = max(((m.end() - i, name) for expression, name in COMPOUNDS if (m := expression.match(text, i))), default=(0, ""), key=lambda x: x[0])
        if not size:
            return []
        out.append(name)
        i = JOINING.match(text, i + size).end()
    return out


# why a thing has its name, what a compound means ("ଯାହାର …", "… ଥିବାରୁ"): what stands there does not tell how the word is used
EXPLAINS = pattern(r"^(?!ଗାଳି|ଲକ୍ଷଣାର୍ଥ|ଧ୍ୱନ୍ୟ)(?:.*(?<![\u0b00-\u0b7f])(?:ଯାହା|ଯେଉଁ|ଯହିଁ|ଯେ(?![\u0b00-\u0b7f]))|.*(?:ବାରୁ|ବୋଲି)(?![\u0b00-\u0b7f])|ତୁଳ|(?:ହିନ୍ଦି|ସଂସ୍କୃତ)ରେ )")
ALSO_WORDS = {tidy(w) for w in "ତୁମ୍ବିନୀ ପୟଃପେଟକ ଅକସ୍ମାତ୍ କ୍ଷୋଭକ ପତ୍ତନବାସୀ".split()}


def segment(text: str, own: str, out: Sorted) -> None:
    choice = bool(re.match(tidy(r"(?:କିମ୍ବା|କିଂବା|ବା)\s"), text))
    text = re.sub(tidy(r"^(?:କିମ୍ବା|କିଂବା|ବା|ଓ)\s+"), "", DASHED_PARTS.sub(r"\1+", AUTHOR.sub(" ", DICTIONARY.sub(" ", text))).strip(" .।,;—–-"))
    text = re.sub(tidy(r"(?<=\S)[\s.,]+[୦-୯\d]\s*ମା[ .,]*[୦-୯\d]\s*ବ?$"), "", text)
    if "+" in text:                                                # "6ଷ୍ଠୀ ତତ୍ ମୁଖ+ଆମୟ"
        for expression, name in COMPOUNDS:
            if (match := expression.match(text)) and match.end() > 4 and re.search(r"[\s.,]", text[match.end() - 1:match.end() + 1]) and re.match(rf"[\s.,]*[{ODIA}]+\s*[+=]", text[match.end():]):
                out.compound.append(name)
                text = text[match.end():].strip(" .,")
                break
    if not text:
        return
    whole = text
    if INFLECTION.search(text) or SOURCE.fullmatch(text):
        return
    alone = ALONE.fullmatch(text)
    if alone:
        if not (out.claims and out.claims[-1].relation == "compare") and not (text == tidy("ଆ") and out.claims):      # "ତୁଳ. ସଂ. ତାତ; ଉର୍ଦୁ"; "ଘର୍ଘର; ଆ" is the feminine ending
            out.donors.append(labels.LANGUAGES[alone.group("name")])
        return
    if both := BOTH.fullmatch(text):
        out.donors += [labels.LANGUAGES[both.group("one")], labels.LANGUAGES[both.group("two")]]
        return
    if QUOTED.search(text):
        out.quotes.append(whole)
        return
    kinds = compound_types(text)
    if kinds:
        out.compound += kinds
        return
    if ECHO.fullmatch(text):
        out.tags.append("echo")
        return
    for expression, note in PAIRED:
        if expression.fullmatch(text):
            out.remarks.append(note)
            return
    genders = [GENDER.get(w) for w in re.findall(f"[{ODIA}]+", text) if w not in labels.JOINERS]
    if genders and all(genders):
        out.tags += genders
        return
    if GRAMMAR.fullmatch(text):
        return
    names = labelled(text, own, bool(COMPARE.match(text)))
    if not names and "+" not in text:
        said = re.sub(r"[^\s,]+\s*=.*", "", text)                  # "ଛନ୍ଦ=ଇଚ୍ଛା": the word, not the label for metrics
        said = "" if EXPLAINS.search(text) else said
        left, found = said, False
        for expression, dialect, name in labels.PLACES:
            if expression.search(left):
                left, found = expression.sub(" ", left), True
                if (dialect, name) not in out.places:
                    out.places.append((dialect, name))
        for expression, name in labels.PLACE_NOTES:
            if expression.search(left):
                left, found = expression.sub(" ", left), True
                out.remarks.append(name)
        if found:                                                  # "ବସ୍ତର ଓ ଭତ୍ରିଭାଖା": also in a neighbouring language
            out.donors += [name for name, expression in (("Bhatri", labels.BHATRI), ("Laria", labels.LARIA)) if expression.search(left)]
            return
        for expression, tags, note in labels.REGISTERS:
            if expression.search(said):
                found = True
                out.tags += tags
                if note:
                    out.remarks.append(note)
        if labels.BHATRI.search(said) or labels.LARIA.search(said):
            out.donors.append("Bhatri" if labels.BHATRI.search(said) else "Laria")
            return
        if found:
            return
        imitated = labels.IMITATED.search(text)
        if imitated:
            out.donors.append(labels.LANGUAGES[imitated.group(1)])
            return
        root = re.fullmatch(tidy(r"(\S+)[\s.]*ଧାତୁ(?:ରୁ)?"), text)
        if root:
            out.claims.append(Claim("parts" if own == "Sanskrit" else "from", [Word("Sanskrit", root.group(1), True)]))
            return
        last = out.claims[-1] if out.claims else None
        if last and last.relation != "parts" and last.words and not last.joined and re.fullmatch(rf"[{ODIA}]+(?:\s*=.*)?", text):
            if last.words[-1].meaning and "=" not in text and not choice and text not in ALSO_WORDS:
                last.words[-1].meaning += "; " + text              # "ବଜାୟ=ସ୍ୱସ୍ଥାନରେ; ପରିବର୍ତ୍ତେ": a second meaning
            else:
                last.words += words_of(text, last.words[-1].language)[0]
            return
        single = re.fullmatch(rf"([{ODIA}]+)\s*({tidy('ଧାତୁ')})?\s*=(.*)", text)
        if single and own == "Sanskrit":
            out.claims.append(Claim("parts", [Word("Sanskrit", single.group(1), bool(single.group(2)), single.group(3).strip(" .;"))]))
            return
        out.rest.append(whole)
        return
    compare = COMPARE.match(text)
    if compare:
        text = text[compare.end():]
        names = labelled(text, own, True)
    if not names:                                                  # the make-up of the word itself
        if len(ways := derivations(text)) > 1:
            for way in ways:
                segment(way, own, out)
            return
        words, joined = words_of(text, own)
        if "+" in text and len(words) == 1 and not words[0].root and len(words[0].form) <= 4:
            return                                                 # "+ଭାବ. ତ": only the suffix of another sense
        if words:
            out.claims.append(Claim("compare" if compare else "parts", words, joined))
        else:
            out.rest.append(whole)
        return
    before = text[:names[0].start()].strip(" .,;—+")
    relation = "compare" if compare else "from"
    joined_before: Claim | None = None
    if WORD.search(before) and "+" in text[:names[0].start()]:     # "ଅ+ସଂ. …"
        words, _ = words_of(before, own)
        joined_before = Claim(relation, words, True)
        out.claims.append(joined_before)
    for i, match in enumerate(names):
        end = names[i + 1].start() if i + 1 < len(names) else len(text)
        gap = text[names[i - 1].end():match.start()] if i else text[:match.start()]
        body = text[match.end():end]
        language = labels.LANGUAGES[match.group("name")]
        relation_here, turn = relation, THEN_COMPARE.search(body)
        if turn:                                                   # "ଇଂ. ନେଟ୍, ତୁଳ. ସଂ. ନିଷ୍ଠା": the names after it are compared
            body, relation = body[:turn.start()], "compare"
        if THE_SAME.fullmatch(body.strip(" .,;—–-")):               # "ବଂ. ଏହି ଅର୍ଥରେ ଏହି ଶବ୍ଦ"
            out.claims.append(Claim(relation_here, [Word(language, SAME)]))
            continue
        if IMITATION.fullmatch(body.strip(" .,;—–-")) or labels.IMITATED.fullmatch(body.strip(" .,;—–-")):
            out.donors.append(language)
            continue
        if imitated := IMITATED.search(body.strip(" .,;—–-")):
            out.donors.append(language)
            body = body.strip(" .,;—–-")[:imitated.start()]
        if named := NAMED.match(body):                             # "ସଂ. ନାମ—ଢୋଲସମୁଦ୍ରିକା": what Sanskrit calls the thing
            body, relation_here = body[named.end():], "name"
        words, joined = words_of(re.sub(r"[+,]\s*$|\s(?:ଓ|ବା|ଏବଂ)\s*$", "", body), language)
        if not words:
            said = SPACES.sub(" ", body).strip(" .,;—+")
            if not said:
                out.donors.append(language)
            elif relation_here == "compare":
                if said.startswith(tidy("ଏହି ଶବ୍ଦ")):               # "ତୁଳ. ବଂ. ଏହି ଶବ୍ଦ ଏହି ଅର୍ଥରେ"
                    out.claims.append(Claim("compare", [Word(language, SAME)]))
            elif said == tidy("ଅପଭ୍ରଷ୍ଟ") or " " in said and NO_WORD.match(said) and not said.endswith(tidy("ଅନୁବାଦିତ")):       # "ଫା. ବିପରୀତ ସହଚର", but no word that translates an English one
                out.donors.append(language)
            continue
        words = [Word(language, SAME) if word.form == tidy("ଏହି") else word for word in words]           # "this word"
        joined = joined and (relation_here == "from" or "+" in body)
        linked = i and relation_here != "name" and re.search(r"\+\s*$", gap)                    # "ସଂ. ବନ୍ଧୁ+ ଆ. ବିଦାଇ": one compound
        if (linked or (joined_before is not None and i == 0)) and out.claims:
            out.claims[-1].words += words
            out.claims[-1].joined = True
        else:
            out.claims.append(Claim(relation_here, words, joined))


ETYMON_NEXT = pattern(r"\s*(?!\S+[.])[\u0b00-\u0b7f]{2,}(?: [\u0b00-\u0b7f]+)?\s*(?:[=+,].*)?$")
NO_ETYMON = pattern(r"(?<![\u0b00-\u0b7f])(?:\S*ସହଚର|ଶବ୍ଦ|\S*ଭାଷା|ବହୁବଚନ|କଚିରିଆ|ଏହା\S*|ଏହି|ଏଥିର|ଅର୍ଥ|ବ୍ୟବହୃତ|\S*ନିପାତନ)(?![\u0b00-\u0b7f])")


SUFFIX_LABEL = pattern(r"(\+\s*(?:ସଂଜ୍ଞାର୍ଥେ?[.,;]?\s*)?(?:କର୍ତ୍ତୃ|କର୍ମ|ଭାବେ?|କରଣ|ଅଧିକରଣ|ଅପାଦାନ|ସ୍ତ୍ରୀ|ସଂଜ୍ଞାର୍ଥେ?|ସ୍ୱାର୍ଥେ|କର୍ତ୍ତୃବାଚ୍ୟେ))\s*[;,]\s*"
                       r"(?=(?:କର୍ତ୍ତୃ|କର୍ମ|କରଣ|ଅଧିକରଣ|ଭାବେ|ସମୂହାର୍ଥେ)\.|(?!(?:ଏହା|ଏ|ଯେ|ଯାହା|ଯହିଁ|ସେ)(?![\u0b00-\u0b7f]))[\u0b00-\u0b7f]{1,5}(?:[\s;,.+=(—]|$))")   # "+କର୍ତ୍ତୃ, ତୃ" for "+କର୍ତ୍ତୃ. ତୃ"
TYPED = [(pattern(text), meant) for text, meant in (
    (r"\+\s*(?:କର୍ତ୍ତୃ[\s.—–-]*|(?:କର୍ତ୍ତୁ|କର୍ତ୍ତ୍ୱ|ଭବ)[.\s]+|କର୍ତ୍ତ(?=ତୃ))(?=(?:ଅ|ଇନ୍|ତ|ତୃ|ଅନ|ଅନି|ଅତ୍|ଅନ୍|ଅନ୍ୟ|ନ|ଅକ|କ୍ୱିପ୍?)(?![\u0b00-\u0b7f]))", "+କର୍ତ୍ତୃ. "),
    (r"(\+\s*ସ୍ତ୍ରୀ)\.?\s*\+\s*(?=[ଈଆଇ](?:[\s;,.+]|$))", r"\1. "), (r"(\+\s*(?:ଅ|ଇନ୍|କ|ଇକ|ଅନ|ବର|କ୍ୱିପ୍?)\s*)\+\s*ସ୍ତ୍ରୀ\.?\s*(?=$|;)", r"\1"),
    (r"(?<![\u0b00-\u0b7f])(ବହୁବ୍ରୀହି|କର୍ମଧା(?:ରୟ)?|ଦ୍ୱନ୍ଦ୍ୱ ସମାସ|ଅଲୁକ୍ ସମାସ|(?<!ଧ୍ୱନ୍ୟନୁକାରୀ )ସହଚର(?!\+(?:ସ୍ତ୍ରୀ|ଭାବ)))\s*[+=,—–-]+\s*(?:(?:କିମ୍ବା|କିଂବା)\s+)?(?=[\u0b00-\u0b7f])", r"\1; "),
    (r"(\+[^+;=]*?[\u0b00-\u0b7f])(?![\u0b00-\u0b7f])\.?\s*(?:\+|(?:କିମ୍ବା|କିଂବା|ବା|ଓ)\s)?\s*(?=(?:ମଧ୍ୟପଦଲୋପୀ |ରୂପକ )?(?:ବହୁବ୍ରୀହି|କର୍ମଧା(?:ରୟ)?)\.?\s*(?:$|;))", r"\1; "),
    (r",\s*(?=(?:ମଧ୍ୟପଦଲୋପୀ |ରୂପକ )?(?:ବହୁବ୍ରୀହି|କର୍ମଧା(?:ରୟ)?|ଦ୍ୱନ୍ଦ୍ୱ)(?:[\s,;.]|$))", "; "),
    (r"ନିପାତନ,?\s*(?:କିମ୍ବା|କିଂବା|ବା|ଅଥବା)\s+", "ନିପାତନ; "), (r"(?<=[\u0b00-\u0b7f]) ଶବ୍ଦ\s*,\s*(?=[+\u0b00-\u0b7f\d])", " ଶବ୍ଦ; "),
    (r"(?:^|;)\s*\d ?ମା[. ]*\d ?ବ(?: ବଚନ)?[.,]?\s+(?=[\u0b00-\u0b7f])", "; "), (r"^\s*ଓ\.\s*ଦ୍ୱନ୍ଦ୍ୱ ସମାସ", "ଦ୍ୱନ୍ଦ୍ୱ"),
    (r"(?<= ଯାହାର)\s+(?=[\u0b00-\u0b7f]+\s*\+)", "; "),
    (r"^ରା\+ଗ୍ରହ ଧାତୁ", "ସୁରା+ଗ୍ରହ ଧାତୁ"), (r"(ବହୁବ୍ରୀହି|ମଧ୍ୟପଦଲୋପୀ|କର୍ମଧା(?:ରୟ)?)\s*:\s*", r"\1; "), (r"(ପ୍ରା|ସ୍ତ୍ରୀ):", r"\1."), (r"(?<=[\u0b00-\u0b7f]):\s+(?=[\u0b00-\u0b7f])", "="),
    (r"(?<=[ାିୀୁୂୃେୈୋୌ])୍", ""), (r"['‘’]([\u0b00-\u0b7f]+)['‘’]ର(?= ଅଶୁଦ୍ଧ ପ୍ରୟୋଗ)", r"\1ର"), (r";?\s*ଷତ୍ୱବିଧାନର ନିୟମ.*", ""),
    (r'ବାକ୍ୟ "([^"]+)"', r"\1"), (r'"ତତ୍" ଶବ୍ଦରୁ.*', "ତତ୍"), (r"ସର୍ବନାମ 'ସବୁ' ଶବ୍ଦର ଷଷ୍ଠୀ ବିଭକ୍ତି", "ସର୍ବ"),
    (r"^ମଧ୍ୟପଦଲୋପୀ ଅଙ୍ଗାରକାଭ.*—(?=ଅଙ୍ଗାରକ\+ମଣି)", "ମଧ୍ୟପଦଲୋପୀ; "), (r"(?<=ବତ୍)-ଗୋଟାଳିଆ.*", ""), (r"(?<=ଅସଙ୍ଗମ)-ଯେଉଁ.*", ""), (r"ନାଟ୍ୟୋକ୍ତି-ଅତ୍ତା, ତୁଳ", "ଅତ୍ତା; ତୁଳ"),
)]
PREFIXES = {tidy(w) for w in "ପ୍ର ପରା ଅପ ସମ୍ ନି ଅବ ଅନୁ ନିର୍ ଦୁର୍ ବି ଅଧି ସୁ ଉତ୍ ପରି ପ୍ରତି ଅଭି ଅତି ଅପି ଉପ ଆ ନ ଅ ଅନ୍".split()}
NEW_WAY = pattern(r"(?:^|\s)(?:କିମ୍ବା|କିଂବା|ଅଥବା|ବା|ଓ|ତୁ[ଳଲ]\S*)[\s.]|ସନ୍ଧି|\d")
WHOLE = pattern(r"ଯାହା|ଯହିଁ|ତତ୍|କର୍ମଧା|ବହୁବ୍ରୀହି")                  # an explanation of the whole word, not of a part


def goes_on(parts: list[str], part: str) -> bool:
    """Whether a part begins with a second meaning of the word before it: "ଉପ=ନିକଟ; କ୍ଷୁଦ୍ର+ନଗର" is upa 'near, small' + nagara."""
    before = parts[-1]
    word, _, meaning = before.rpartition("+")[2].partition("=")
    first, plus, _ = part.partition("+")
    word, first = (re.sub(tidy(r"[\s.]*ଧାତୁ$"), "", x.strip(" .,")) for x in (word, first))
    return bool(plus and first and meaning.strip() and "=" not in first and first != word and first not in PREFIXES
                and not NEW_WAY.search(first) and not WHOLE.search(before) and not WHOLE.search(first) and not LABEL.search(first)
                and not any(p.rstrip().endswith("=" + first) for p in parts[:-1]))         # "…+ଅ=ପଳ; …+ଅ=ଆଶ; ପଳ+ଆଶ"


def sort_brackets(brackets: list[str], own: str) -> Sorted:
    """``own`` is the language of the word itself, for a make-up without a language name."""
    out = Sorted()
    for text in brackets:
        text = SPACES.sub(" ", labels.mended(text)).strip()
        if QUOTED.search(text):
            out.quotes.append(text)
            continue
        for expression, meant in TYPED:
            text = expression.sub(meant, text)
        text = SUFFIX_LABEL.sub(r"\1. ", COMPARE_ALONE.sub(lambda m: m.group(1) + ". ", text))
        parts = []
        for part in split_top(text, ";"):
            if parts and own != "Sanskrit" and ALONE.fullmatch(parts[-1].strip()) and ETYMON_NEXT.match(part) and not NO_ETYMON.search(part):
                parts[-1] = parts[-1].strip(" .") + ". " + part     # "ପର୍ଟୁଗୀଜ୍; ପିରିଜ୍": a semicolon after the name of the language
                continue
            if parts and "=" in parts[-1].rpartition("+")[2] and (SUFFIX_NEXT.match(part) or goes_on(parts, part)):
                parts[-1] += ", " + part                           # "=ସେବା କରିବା; ଅବଲମ୍ବନ କରିବା+ଭାବ. ଅନ": one meaning
            else:
                parts.append(part)
        for part in parts:
            segment(part, own, out)
        out.donors += [d for m in labels.IMITATED.finditer(text) if (d := labels.LANGUAGES[m.group(1)]) not in out.donors]
    return out


@functools.cache
def slips() -> dict[tuple[str, str], tuple[str, str]]:
    """Notes in whole sentences, or misprinted, where the rules above take too much for the source word: ``etymon-slips.csv``."""
    with open(Path(__file__).parent / "etymon-slips.csv", encoding="utf-8", newline="") as handle:
        return {(row["entry"], tidy(row["read"])): (tidy(row["meant"]), row["language"]) for row in csv.DictReader(handle)}


def mend(found: Sorted, entry: str) -> None:
    """Puts the words that are meant in the place of those that were read; a note may also name a language and no word."""
    for claim in found.claims:
        for word in claim.words:
            slip = slips().get((entry, word.form))
            if slip is None and word.form == NAME and word.language != "Sanskrit" and not claim.joined:
                slip = "", word.language                           # "ଇଂ. ନାମ": an English name
            if slip is not None:
                form, language = slip
                word.form, word.root, word.language = form.lstrip("√"), word.root or form.startswith("√"), language or word.language
                if language and not form:
                    found.donors.append(language)
        claim.words = [w for w in claim.words if w.form]
        claim.joined = claim.joined and len(claim.words) > 1


def name_roots(found: Sorted, entry: str, headword: str) -> None:
    """Gives the Sanskrit roots their usual names; what the grammar only adds to a root (କ୍ୱିପ୍) is no root itself."""
    mend(found, entry)
    for claim in found.claims:
        if [w.form for w in claim.words[-2:]] == ["ଅ", "ଅ"] and headword.endswith("ା"):
            claim.words[-1].form = "ଆ"                             # the suffix of the feminine, typed like the one before it
        for word in claim.words:
            if word.root and word.language in ("Sanskrit", "Vedic"):
                word.name = root(word.form, entry)
        claim.words = [w for w in claim.words if w.name or not w.root or w.language not in ("Sanskrit", "Vedic")]
    found.claims = [c for c in found.claims if c.words]


MARKERS = {tidy("କ୍ୱିପ"): "kvip", tidy("କ୍ବିପ"): "kvip", tidy("କ୍ବିପ୍"): "kvip", tidy("ଣିଚ"): "ṇic"}


def roman(word: Word) -> str:
    if word.name:
        return word.name
    if word.form in MARKERS:
        return MARKERS[word.form]
    return sanskrit(word.form) if word.language in ("Sanskrit", "Vedic") else romanise(word.form)


def described(found: Sorted, mark: str = "") -> str:
    """The Etymology column: ``<p>Sk. <i>upānaha</i>; H. <i>panahī</i>.</p>``."""
    parts = []
    for claim in found.claims:
        pieces, last = [], ""
        for word in claim.words:
            label = "" if word.language == last or claim.relation == "parts" else SHORT.get(word.language, word.language) + " "
            last = word.language
            pieces.append(label + ("id." if word.form == SAME else f"{'√' if word.root else ''}<i>{roman(word)}</i>"))
        text = (" + " if claim.joined else ", ").join(pieces)
        if claim.relation == "name":
            text = text.replace(" <i>", " name <i>", 1)
        parts.append(("cf. " if claim.relation == "compare" else "") + text)
    if found.compound:
        parts.append(", ".join(dict.fromkeys(found.compound)))
    donors = [SHORT.get(d, d) for d in dict.fromkeys(found.donors) if d not in ("Bhatri", "Laria")]
    if donors and not found.claims:
        parts.append(", ".join(donors))
    text = "; ".join(dict.fromkeys(parts))
    return f"<p>{text}{'' if text.endswith('.') else '.'}</p>" if text else ""
