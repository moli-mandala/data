"""The printed labels: origin marks, word classes, places, registers and languages (preface to volume 1)."""

from __future__ import annotations

import re

from odia import tidy


def pattern(text: str) -> re.Pattern:
    """Compile after tidying, because ଡ଼ can be typed as one letter or as two."""
    return re.compile(tidy(text))


# ---------------------------------------------------------------- where a word comes from

ORIGINS = {
    "ସଂ": "sanskrit", "ଦେ": "native", "ବୈଦେ": "foreign", "ପ୍ରାଦେ": "regional", "ଗ୍ରା": "rustic", "ଗ୍ରାମ୍ୟ": "rustic",
    # typing slips of DSAL
    "ସଂସ୍କୃତ": "sanskrit", "ସଃ": "sanskrit", "ବୈ": "foreign", "ବୈଦ": "foreign", "ବେଦେ": "foreign", "ବୌଦେ": "foreign",
    "ବେଦୈ": "foreign", "ଦୈଦେ": "foreign", "ଗୈଦେ": "foreign", "ବୈଦେଶିକ": "foreign", "ବୈଦୈ": "foreign", "ବଦେ": "foreign",
    "ବିଦେ": "foreign", "ଦେବି": "native", "ପ୍ରଦେ": "regional", "ପ୍ରାଦ": "regional", "ପ୍ରାଦେଶିକ": "regional",
    "ଫ୍ରାଦେ": "regional", "ପ୍ରାଦୈ": "regional", "ପ୍ରାଧେ": "regional", "ଗ୍ରାଦେ": "regional", "ଗ୍ରାମ୍ଯ": "rustic", "ଗା": "rustic",
}

# ---------------------------------------------------------------- word classes, genders, numbers

CLASSES = {
    "ବି": ("noun",), "ବିଣ": ("adj",), "କ୍ରି": ("verb",), "କ୍ରିବିଣ": ("adv",), "ଅ": ("indecl",), "ପୁଂ": ("m",), "ସ୍ତ୍ରୀ": ("f",),
    "କ୍ଳୀ": ("n",), "ନପୁଂ": ("n",), "ତ୍ରି": (), "ସର୍ବ": ("pron",), "ସର୍ବନାମ": ("pron",), "ଉପସର୍ଗ": ("prefix",),
    "ପ୍ରତ୍ୟୟ": ("suffix",), "ବିଭକ୍ତି": ("suffix",), "ସମ୍ବୋଧନ": ("interj",), "ବାକ୍ୟ": ("multiword-expression",),
    "ବାକ୍ୟାଂଶ": ("multiword-expression",), "ପ୍ରବଚନ": ("multiword-expression", "proverb"), "ନ୍ୟାୟ": ("multiword-expression", "proverb"),
    "ଢଗ": ("multiword-expression", "proverb"), "ପ୍ରବାଦ": ("multiword-expression", "proverb"), "ଧାତୁ": ("verb", "root"),
    "ସକର୍ମକ": ("tr",), "ସକ": ("tr",), "ଅକର୍ମକ": ("intr",), "ଅକ": ("intr",), "ଅସମାପିକା": ("conjunctive-participle",),
    "ବହୁବ": ("pl",), "ବହୁବଚନ": ("pl",), "ଏକବଚନ": ("sg",), "ଦ୍ୱିବଚନ": ("dual",), "ନାମଧାତୁ": ("verb",), "ଣିଜନ୍ତ": ("caus",), "ଣିଚ୍": ("caus",),
    "ସଂଖ୍ୟାବାଚକ": ("num",), "ପଦ୍ୟ": ("poetic",), "ପ୍ରାଚୀନ": ("archaic",), "ନାମ": ("proper-noun",), "ଅସ୍ତ୍ରୀ": ("m", "n"),
    # typing slips of DSAL
    "ପୁ": ("m",), "ଫୁ": ("m",), "ପୂଂ": ("m",), "ପୁ୍ଂ": ("m",), "ଫୁଂ": ("m",), "ପଂ": ("m",), "ବିଂ": ("noun",), "ବ": ("noun",), "ବୀ": ("noun",),
    "ବଣ": ("adj",), "ବିଣ୍": ("adj",), "ବିଶ": ("adj",), "ବିଣର": ("adj",), "ଣ": ("adj",), "ବିନ": ("adj",), "ବୀଣ": ("adj",), "ଵି": ("noun",),
    "କ୍ରୀ": ("verb",), "କ୍ର": ("verb",), "କ୍ରିୟା": ("verb",), "କି": ("verb",), "କ୍ରି୍": ("verb",), "ଅବ୍ୟୟ": ("indecl",), "ଅବ୍ୟ": ("indecl",),
    "ସ୍ତୀ": ("f",), "ସ୍ତ୍ରି": ("f",), "ସ୍ରୀ": ("f",), "ସ୍ତ୍ରୀଲିଙ୍ଗ": ("f",), "ସ୍ତ୍ରୀଂ": ("f",), "ପୁଂଲିଙ୍ଗ": ("m",), "କ୍ଲୀ": ("n",), "କ୍ଲୀବ": ("n",),
    "ବିଶେଷ୍ୟ": ("noun",), "ବିଶେଷଣ": ("adj",), "ସର୍ବନା": ("pron",), "ସର୍ବନାମି": ("pron",), "ସର୍ବନାମବିଣ": ("pron", "adj"), "ଉପ": ("prefix",),
}
JOINERS = {"ଓ", "ବା", "ଏବଂ", "କିମ୍ବା", "ଓଁ"}

# ---------------------------------------------------------------- places (after "regional")

PLACES = [(pattern(text), dialect, name) for text, dialect, name in (   # after "regional"
    (r"ସଂ?ମ୍?[ବୱ]ଲ ?ପୁ?ରୁ?|ସମ୍ବରପୁର|ସମଲପୁର|ସମ୍ବଲପୂର|ସମ୍ବଳପୁର|ସମ୍ବଲ(?!ପ)|ସମ୍ବଲପରୁ|ସମ୍ବଲପୁ|ସମ୍ବଲୁପୁର|ସସ୍ୱଲପୁର|ସ[ଂମ]୍?ମ୍?[ବୱ]ଲପୁର", "cdial-Or-sambhalpur", "Sambhalpur"),
    (r"(?<![\u0b00-\u0b7f])ବସ୍ତା?ର|^ବସ୍ତ[ିୁ]ର$", "cdial-Or-bastar", "Bastar"),
    (r"ଗ(?:ଡ଼|ଡ|ଢ|ଲଡ଼)ା?(?:ଜ|କ)ା?(?:ତ|ଇ)|(?:^|[(\s])ଗ(?:ଡ଼|ଡ)(?:$|[)\s;,])", "praharaj-garhjat", "Garhjat (hill states)"),
    (r"ଗଞ୍?[ଜଚ]ା?ମ|ଗଞାମ", "praharaj-ganjam", "Ganjam"),
    (r"ବା?[ଲଳ]େ—? ?ଶ୍ୱ[ରଲ]?", "praharaj-balasore", "Balasore"),
    (r"ମେ?ଦ[ିୀ]?ନ[ିୀା]?ପୁର?|ମେଦିନୀ|ମଦିନୀପୁର", "praharaj-midnapore", "Midnapore"),
    (r"ଯାଜପୁର|ଯାଯପୁର|ଜାଜପୁର", "praharaj-jajpur", "Jajpur"),
    (r"ସିଂ?ହ ?ଭ[ୁୂ]ମ[ି]?|ସଂହଭ[ୁୂ]ମି?", "praharaj-singhbhum", "Singhbhum"),
    (r"ଖ(?:ଡ଼|ଡ)ି?(?:ଆ|ଅ)[ଳଣଲ]", "praharaj-khariar", "Khariar"),
    (r"(?<![\u0b00-\u0b7f])(?:କଟକ|କଟଳ)", "beine_ocu", "Cuttack (OCU)"),
    (r"ବଲ୍?ଲ?ା?ଙ୍ଗ[ିୀ]ର|ବଳାଙ୍ଗିର|(?<!ବିଶାଖା)(?<!ବିଶାଖ )(?<!ତ୍)ପାଟ[ଣନ]ା?|(?<!ବିଶାଖା)(?<!ବିଶାଖ )ପଟଣା", "praharaj-patna", "Patna and Balangir"),
    (r"ଜୟପ(?:ୁର|ରୁ)", "praharaj-jeypore", "Jeypore"),
    (r"କ[ଳଲ]ା?ହା?ଣ୍ଡ[ିୀ]", "praharaj-kalahandi", "Kalahandi"),
    (r"ବାମଣ୍[ଡତ]ା|ବାମଡ଼ା", "praharaj-bamra", "Bamra"),
    (r"(?:^|[(\s])[ଆଅ]ଳି(?![\u0b00-\u0b7f])", "praharaj-aul", "Aul"),
    (r"ଆଠମ(?:ଲ୍ଲ|ଲ)ିକ", "praharaj-athmallik", "Athmallik"),
    (r"[ଜଯ]ା[ଶସ]ପୁର|କାଶପୁର", "praharaj-jashpur", "Jashpur"),
    (r"ବୌ(?:ଦ୍ଧ|ଦ(?!ିକ|୍ୟକ)|ଧ)|ବଉଦ", "praharaj-boudh", "Boudh"),
    (r"କେନ୍ଦ୍ରାପଡ଼ା", "praharaj-kendrapara", "Kendrapara"),
    (r"ବାଣପୁର", "praharaj-banpur", "Banpur"),
    (r"ଖୋ(?:ର୍ଦ୍ଧ|ର୍ଧ|ଦ୍ଧ|ରଧ|ରଦ)ା", "praharaj-khurda", "Khurda"),
    (r"କନିକା", "praharaj-kanika", "Kanika"),
    (r"କେନ୍ଦୁଝର", "praharaj-keonjhar", "Keonjhar"),
    (r"ବିଶାଖା? ?ପା?ଟ୍?ଟ?ଣା", "praharaj-visakhapatnam", "Visakhapatnam"),
    (r"ଭଦ୍ର[ଖକ]", "praharaj-bhadrak", "Bhadrak"),
    (r"କୁଜଙ୍ଗ", "praharaj-kujang", "Kujang"),
    (r"ଅନୁଗୁ?ଳ", "praharaj-angul", "Angul"),
    (r"ଚିଲିକା|ପାରିକୁଦ", "praharaj-chilika", "Chilika"),
    (r"ଛତିଶି? ?ଗଡ଼ି?|ରାଏପୁର|ମଧ୍ୟପ୍ରଦେଶ", "praharaj-chhattisgarh", "Chhattisgarh"),
    (r"ବଣ[ାେ]?ଇ", "praharaj-bonai", "Bonai"),
    (r"ବାଙ୍କ[ିୀ]", "praharaj-banki", "Banki"),
    (r"ସୋନପୁର", "praharaj-sonepur", "Sonepur"),
    (r"ଘୁମୁ?ସୁ?ର", "praharaj-ghumsur", "Ghumsur"),
    (r"ତା[ଳଲ]ଚେର", "praharaj-talcher", "Talcher"),
    (r"କନ୍ଧ(?:ମାଳ|ାନ୍?)", "praharaj-kandhan", "Kandhan (Khond hills)"),
    (r"(?:^|[(\s])ପୁର(?:ୀ|ି|କୀ)", "praharaj-puri", "Puri"),
)]
PLACE_NOTES = [(pattern(text), name) for text, name in (              # named a few times only: said in the notes
    (r"ତଳମାଳ|ତଳହଟ[ିୀ]", "the coastal lowlands"), (r"(?<!କନ୍ଧ)ମାଳ ଅଞ୍ଚଳ", "the hill country"), (r"ହିନ୍ଦୋଳ", "Hindol"), (r"କାନ୍ଥି", "Contai"),
    (r"ଧଳଭ[ୁୂ]ମ", "Dhalbhum"), (r"ଛୋଟନାଗପୁର", "Chota Nagpur"), (r"ମୟ[ୁୂ]ରଭଞ୍ଜ|ବାରିପଦା", "Mayurbhanj"), (r"ଗାଙ୍ଗପୁର", "Gangpur"),
    (r"ଢେଙ୍କାନାଳ", "Dhenkanal"), (r"ଉତ୍ତର ଓଡ଼ିଶା|ଉତ୍ତର ଓ଼ଡିଶା", "northern Orissa"), (r"ଦକ୍ଷିଣ ଓଡ଼ିଶା", "southern Orissa"),
    (r"ମାନ୍ଦ୍ରାଜ", "Madras"), (r"ଓଡ଼ିଶାର ସମୁଦ୍ର ଉପକୂଳ", "the coast of Orissa"), (r"ଷଢ଼େଇକଳା", "Seraikela"), (r"ନୀଳଗିରି", "Nilgiri"),
    (r"ବଡ଼ଖେମୁଣ୍ଡି", "Barakhemundi"), (r"ଭୁବେ?ନେଶ୍ୱର", "Bhubaneswar"), (r"ନରସିଂହପୁର", "Narsinghpur"), (r"ତିଗିରିଆ", "Tigiria"),
    (r"ଡମପଡ଼ା", "Dompara"), (r"^\s*(?!ଏହା)(?:\S+ (?:ଓ )?)?ବିହାର$", "Bihar"), (r"ଦଶପଲ୍ଲା", "Daspalla"), (r"ଖଣ୍ଡପଡ଼ା", "Khandpara"), (r"ନୂଆଗଡ଼", "Nayagarh"),
    (r"କାଶିପୁର", "Kashipur"),
)]
BHATRI = pattern(r"ଭ(?:ତ|କ)ି?(?:୍ର|ର|ଡ଼|ଡ)[ିୀ]\.? ?(?:ଭା[ଖଷ]ା)?|ଭିତଡ଼ିଭାଖା|ଭାତ୍ରି ?ଭାଖା")
LARIA = pattern(r"ଲା?ରିଆ")

# ---------------------------------------------------------------- registers and remarks on use

VERB_FORM = r"(?:କ୍ରିୟା|ଧାତୁ|ପୁରୁଷ|ପୁ[.]|କର୍ତ୍ତା|ଅନୁଜ୍ଞା|ବଚନ|ଶବ୍ଦ|'ର ଅ)"
REGISTERS = [(pattern(text), tags, note) for text, tags, note in (
    (r"ବଣିଆ(?:ଙ୍କ)? ?(?:ଶ[ବଦ]୍ଦ|ଭାଷା)", ("argot",), "goldsmiths' and traders' cant"),
    (r"ପାନ ?ବର[ଜବ][ିୀ](?:ଙ୍କ)? ?ଭାଷା", ("argot",), "cant of the betel growers"),
    (r"ଜାହାଜିଆ ?(?:ଶବ୍ଦ|ଭାଷା)?", (), "nautical term"), (r"ସାଙ୍କେତିକ", (), "conventional sign or term"),
    (r"ଧ[୍ୱବ]*ନ୍ୟ?[ା—– ]*(?:ନ[ୁୂ]?)?କ(?:ରଣ|ାର)ୀ?|ଧ୍ୱନ୍ୟର୍ଥକ|ଧ୍ୱନ୍ୟାତ୍ମକ", ("onomatopoeia",), ""),
    (r"ଶିଶୁ ?(?:ବଚନ|ଭାଷା)", (), "children's language"),
    (r"ଅଶ୍[ଳଲ][ୀି]ଳ", ("vulgar",), "obscene"), (r"ଗାଳି", ("pejorative",), "term of abuse"),
    # "'ତୁ' କର୍ତ୍ତା ସଙ୍ଗେ, ଅନାଦରାର୍ଥକ ରୂପ": the form of a verb or pronoun by the respect it shows
    (rf"^(?=.*{VERB_FORM}).*(?:ଅନାଦର|ଅବଜ୍ଞା|ତୁଚ୍ଛ)|ଅମାନ୍ୟାର୍ଥ", (), "familiar form"), (rf"^(?=.*{VERB_FORM}).*(?<!ଅନ)ଆଦରାର୍ଥ", (), "polite form"),
    (rf"^(?!.*{VERB_FORM}).*(?<![\u0b00-\u0b7f])(?:(?:ଅନାଦର|ଅବଜ୍ଞା|ଘୃଣା|ତୁଚ୍ଛ)(?:[^\s]| (?:ଓ|ବା|ସୂଚକ|ଅର୍ଥ))|ହୀନତା|ମନ୍ଦାର୍ଥ|ମନ୍ଦ ଅର୍ଥ|ନିନ୍ଦାର୍ଥ|କଦର୍ଥ|ହେୟ)", ("pejorative",), ""),
    (r"ସ୍ନେହ ?ସୂଚକ(?! ପତ୍ର)", (), "term of affection"), (rf"^(?!.*{VERB_FORM}).*(?<!ଅନ)ଆଦର(?!୍ଶ)", (), "term of endearment or respect"),
    (r"ସମ୍ମା?ନ(?!ିତ)|(?<!ଜନିତ )ଗୌରବ|(?<!ଅ)ମାନ୍ୟାର୍ଥ", ("honorific",), ""),
    (r"ଇତର|ଅଶିକ୍ଷିତ|ଅଶିଷ୍ଟ", ("vulgar",), ""),
    (r"ନୀଚ ?(?:ଭାଷା|ଜାତି)|ଶୂଦ୍ର", ("colloquial",), "used by the lower castes"), (r"ସ୍ତ୍ରୀ ?(?:ଭାଷା|ବଚନ)|ସ୍ତ୍ରୀ(?:ଲୋକ|ମାନ)ଙ୍କ (?:ଭାଷା|ବ୍ୟବହୃତ)", (), "women's language"),
    (r"ସହରର(?: ଶବ୍ଦ)?$", (), "used in the towns"), (r"ମହାଜନୀ", (), "used in moneylenders' books"), (r"ରାଜାଙ୍କ ପ୍ରତି", (), "said of kings"),
    (r"ବ୍ୟଙ୍ଗ", (), "ironic"), (r"ଗ୍ରାମ୍ୟ(?!ଲୋକ)|ଗାଉଁଲି", ("colloquial",), ""), (r"ଶୁଭବାଚନ|ଶୁଭବାଚକ|ଶୁଭ ବଚନ", (), "euphemism"), (r"ପଣ୍ଡିତିଆ", ("formal",), "learned"),
    (r"ମୁସ(?:ଲ|ଳ)ମାନ[ୀି]? ?ଭାଷା|ମୁସ(?:ଲ|ଳ)ମାନଙ୍କର? ବ୍ୟବହୃତ", (), "used by Muslims"), (r"ସବାରି ବେହେରା", (), "call of the palanquin bearers"),
    (r"ଶିଶୁରଞ୍ଜନ", (), "said to amuse children"), (r"କାହାଣୀରେ", (), "used in tales"), (r"ନାଟ୍ୟୋକ୍ତି", (), "used in plays"), (r"ଅତ୍ୟୁକ୍ତି", (), "hyperbole"),
    (r"ବୈଷ୍ଣବ ସାହିତ୍ୟ", (), "used in Vaiṣṇava literature"), (r"ଜମିଦାରୀ ସିରସ୍ତା", (), "used in the offices of estates"), (r"ଛାପାଖାନା", (), "printers' term"),
    (r"ପାନ ?ବରଜୀ", ("argot",), "cant of the betel growers"), (r"ଆଶୀର୍ବଚନ|ଆଶୀର୍ବାଦ", (), "blessing"), (r"ପ୍ରଶ୍ନାର୍ଥକ|ପ୍ରଶ୍ନବାଚକ", ("interr",), ""), (r"ଅସମାପିକା", ("conjunctive-participle",), ""),
    (r"ସଂଖ୍ୟାବାଚକ (?:ଅନ୍ୟ )?ଶ[ବଦ]୍ଦ ?(?:ସଙ୍ଗେ|ସହିତ|ପରେ|ପୂର୍ବେ|ସଙ୍ଗରେ)", (), "used with numerals"), (r"(?<!ବାଚକ )ଅନ୍ୟ ଶବ୍ଦ ?(?:ସଙ୍ଗେ|ସହିତ|ପରେ|ପୂର୍ବେ|ପୂର୍ବରେ|ସଙ୍ଗରେ)", (), "used with other words only"), (r"ପାରିଭାଷିକ", (), "technical term"), (r"ସହାନୁଭୂତି ?ସୂଚକ", (), "expresses sympathy"), (r"ପ୍ରା?ଚ[ିୀ]ନ(?! ?(?:ଇଂରାଜୀ|ଇରାନ୍|ବଙ୍ଗଳା|ଶିଳ୍ପ))|ପୁରାତନ|ଅପ୍ରଚଳିତ", ("archaic",), ""), (r"ପଦ୍ୟ", ("poetic",), ""),
    (r"ଆଧୁନିକ|ନୂତନ ପ୍ରୟୋଗ", ("modern",), ""), (r"ବ[ୈୌ]ଦିକ", (), "Vedic"),
    (r"(?<![\u0b00-\u0b7f])(?:କି?ଚ[ିେ]?ରିଆ|କରିଚିଆ|କଚିରି)", (), "language of the law courts"),
    (r"ଲକ୍ଷଣାର୍ଥ|ଲାକ୍ଷଣିକ|ରୂପକାର୍ଥ|ରୂପକଭାବ", ("figurative",), ""), (r"(?<!=)(?<!ପ୍ରଣବରୁ )ଅଶୁଦ୍ଧ(?!ତା)|ଭ୍ରମାତ୍ମକ|ଭ୍ରମରେ ବ୍ୟବହାର|ଭ୍ରାନ୍ତ (?:ପ୍ରୟୋଗ|ବ୍ୟବହାର|ଉଚ୍ଚାରଣ)", (), "incorrect"),
    (r"ବ[ୈୌ]ଦ୍ୟକ|(?<!ସମ୍ବନ୍ଧୀୟ )(?:ଆୟୁର୍ବେଦ|ଚିକିତ୍ସା)", (), "medicine"), (r"ଜ୍ୟୋତିଷ(?!୍)", (), "astrology and astronomy"), (r"(?<!ବିଷୟକ )(?<!ସମ୍ବନ୍ଧୀୟ )ଗଣିତ(?!ା)", (), "mathematics"),
    (r"ଜ୍ୟାମିତି", (), "geometry"), (r"ବ୍ୟାକରଣ(?! (?:ନିୟମ|ଅନୁସାର|ଶୁଦ୍ଧ))", (), "grammar"), (r"^(?:ଶବ୍ଦଘଟିତ |ଅର୍ଥ ସମ୍ବନ୍ଧୀୟ )?ଅଳ(?:ଙ୍|ଂ)କାର(?: ?ଶାସ୍ତ୍ର| ?ପରିଭାଷା)?$", (), "rhetoric"), (r"^ଛନ୍ଦ(?:ଃ? ?ଶାସ୍ତ୍ର| ?ପରିଭାଷା)?$", (), "metrics"),
    (r"ଭୂଗୋଳ", (), "geography"), (r"(?<!ବିଷୟକ )(?<!ସମ୍ବନ୍ଧୀୟ )ବିଜ୍ଞାନ(?!ବେତ୍ତା)", (), "science"), (r"(?<![\u0b00-\u0b7f])ତର୍କ(?!ଣ| ?ଧାତୁ)|ନ୍ୟାୟ ?ଦର୍ଶନ|ନ୍ୟାୟ ?ଶାସ୍ତ୍ର|ନ୍ୟାୟ ଓ ବୈଶେଷିକ", (), "logic"), (r"(?:^|(?:ସାଂଖ୍ୟ|ନ୍ୟାୟ|ବେଦାନ୍ତ|ଯୋଗ|ବୈଷୟିକ|ବୈଶେଷିକ|ହିନ୍ଦୁ|ବୌଦ୍ଧ|ଜୈନ|ଆଧୁନିକ) ?)ଦର୍ଶନ(?: ?ଶାସ୍ତ୍ର| ?ପରିଭାଷା)?$", (), "philosophy"),
    (r"^(?:ହି?ନ୍ଦୁ ?)?ସ୍ମୃତି(?: ?ଶାସ୍ତ୍ର| ବା ହିନ୍ଦୁ ଆଇନ୍)?$|ବ୍ୟବହାର ?ଶାସ୍ତ୍ର", (), "Hindu law"), (r"^(?:ହିନ୍ଦୁ )?ସ(?:ଙ୍|ଂ)ଗୀତ(?: ?ଶାସ୍ତ୍ର| ?ପରିଭାଷା)?$", (), "music"), (r"^ତନ୍ତ୍ର(?: ?ଶାସ୍ତ୍ର|ମତେ.*|ୋକ୍ତ ସାଧନ)?$|କଳ୍ପିତ ତନ୍ତ୍ରୋକ୍ତ", (), "Tantra"),
    (r"ସଂଖ୍ୟା ?ବାଚକ(?! (?:ଅନ୍ୟ )?ଶ[ବଦ]୍ଦ ?(?:ସଙ୍ଗେ|ସହିତ|ପରେ|ପୂର୍ବେ|ସଙ୍ଗରେ))", ("num",), ""), (r"ଶବ୍ଦର (?:ପୁଂଲିଙ୍ଗ )?ସମ୍ବୋଧନ|ସମ୍ବୋଧନରୂପ", ("voc",), ""), (r"(?<!ଶବ୍ଦର )(?<!ପୁଂଲିଙ୍ଗ )ସ[ମଂ]୍?ବୋଧନ(?!ରୂପ)", (), "form of address"),
    (r"ପ୍ରବଚନ|(?<!ପ୍ରଚଳିତ )ପ୍ରବାଦ(?! ଅଛି)|ଢଗ|(?:^|[\s(])ନ୍ୟାୟ(?=$| ବାକ୍ୟ| ବଚନ)", ("multiword-expression", "proverb"), ""),
    (r"ବାକ୍ୟାଂଶ|(?:^|[\s(])(?<!ମର୍ମଭେଦୀ )ବାକ୍ୟ(?=$|,)", ("multiword-expression",), ""),
    (r"^(?:(?:ସ୍ଥାନ|ବ୍ୟକ୍ତି|ଗ୍ରାମ|ନଦୀ|ନଗର|ଦେଶ)ର |ପ୍ରାଚୀନ |ଚ[ିୀ]ନ ?ଦେଶୀୟ |ହେବ୍ରୁ |ରୁଷ୍ |ଜର୍ମାନ୍ )?ନାମ(?:ଦ୍ୱୟ|ା)?$", ("proper-noun",), ""), (r"^ସର୍ବନାମ$", ("pron",), ""),
    (r"^(?!.*(?:ଏକକ?ବଚନ ଓ ବହୁବଚନ|ସଂସ୍କୃତ|ସଂରେ)).*ବହୁ ?ବଚନ(?!ରେ ବୁରୁଜ୍| ଅପ୍ସରସଃ| ?—ମୁସଲ୍ମୀନ୍| ତୁମ୍ଭେମାନେ)", ("pl",), ""),
    (r"ସକର୍ମକ", ("tr",), ""), (r"ଅକର୍ମକ", ("intr",), ""), (r"ନାମ ?ଧାତୁ", ("denom",), ""),
)]

# ---------------------------------------------------------------- languages named in an etymology

LANGUAGES = {
    "ସଂ": "Sanskrit", "ସଂସ୍କୃତ": "Sanskrit", "ବୈଦିକ": "Vedic", "ପ୍ରା": "Prakrit", "ପ୍ରାକୃତ": "Prakrit", "ପା": "Pali", "ପାଲି": "Pali", "ପାଳି": "Pali",
    "ହି": "Hindi", "ହିଂ": "Hindi", "ହିନ୍ଦୀ": "Hindi", "ହିନ୍ଦି": "Hindi", "ବଂ": "Bengali", "ବଙ୍ଗଳା": "Bengali", "ବଙ୍ଗ": "Bengali", "ମ": "Marathi", "ମରାଠୀ": "Marathi",
    "ମରାଠି": "Marathi", "ଗୁ": "Gujarati", "ଗୁଜରାଟୀ": "Gujarati", "ଗୁଜୁରାଟୀ": "Gujarati", "ନେପାଳୀ": "Nepali", "ଆସାମୀ": "Assamese", "ଆସାମି": "Assamese", "ମୈଥିଳୀ": "Maithili", "ମୈଥିଳ": "Maithili",
    "ଓ": "Odia", "ଓଡ଼ିଆ": "Odia", "ଦେ": "Odia", "ପଞ୍ଜାବୀ": "Punjabi", "ସିନ୍ଧୀ": "Sindhi", "ସିଂହଳୀ": "Sinhala", "ବ୍ରଜ": "Braj", "ବିହାରୀ": "Bihari", "ଉ": "Urdu", "ଉର୍ଦୁ": "Urdu", "ଉର୍ଦ୍ଦୁ": "Urdu", "ଉର୍ଦ୍ଦୂ": "Urdu", "ଉର୍ଦୂ": "Urdu", "ଉର୍ଦ୍ଦ": "Urdu", "ଉର୍ଦ୍ଧୁ": "Urdu",
    "ଆ": "Arabic", "ଆରବୀ": "Arabic", "ଆରବି": "Arabic", "ଆର": "Arabic", "ଫା": "Persian", "ଫ": "Persian", "ଫାର୍ସି": "Persian", "ଫାର୍ସୀ": "Persian", "ଫାରସୀ": "Persian", "ପାରସୀ": "Persian", "ପାର୍ସୀ": "Persian", "ପାରସ୍ୟ": "Persian",
    "ତୁର୍କୀ": "Turkish", "ତୁର୍କି": "Turkish", "ତୁର୍କ": "Turkish", "ଇଂ": "English", "ଇ": "English", "ଇଂରାଜୀ": "English", "ଇଂରାଜି": "English", "ଇଂଲିଶ୍": "English",
    "ପର୍ତ୍ତୁ": "Portuguese", "ପର୍ତ୍ତୁଗୀଜ": "Portuguese", "ପର୍ତ୍ତୁଗୀଜ୍": "Portuguese", "ପର୍ତୁଗୀଜ": "Portuguese", "ପର୍ତୁଗୀଜ୍": "Portuguese", "ପର୍ଟୁଗୀଜ": "Portuguese", "ପର୍ତୁ": "Portuguese", "ପର୍ତ୍ତୁଗିଜ": "Portuguese",
    "ଇତା": "Italian", "ଇଟାଲୀ": "Italian", "ଗ୍ରୀ": "Greek", "ଗ୍ରୀକ": "Greek", "ଗ୍ରୀକ୍": "Greek", "ଲାଟିନ": "Latin", "ଲାଟିନ୍": "Latin", "ଲା": "Latin", "ଲାଟ": "Latin", "ଜର୍ମାନ": "German", "ଜର୍ମାନ୍": "German",
    "ଫ୍ରେଞ୍ଚ": "French", "ଫ୍ରେଞ୍ଚ୍": "French", "ଫରାସୀ": "French", "ଫରାସି": "French", "ଫ୍ରେ": "French", "ଡଚ୍": "Dutch", "ଡଚ": "Dutch", "ହେବ୍ରୁ": "Hebrew", "ହିବ୍ରୁ": "Hebrew", "ସ୍ପେନ": "Spanish", "ସ୍ପେନୀୟ": "Spanish",
    "ତେ": "Telugu", "ତେଲଗୁ": "Telugu", "ତେଲୁଗୁ": "Telugu", "ତେଲେଗୁ": "Telugu", "ତେଳଗୁ": "Telugu", "ତୈ": "Telugu", "ତୈଲଙ୍ଗ": "Telugu", "ତା": "Tamil", "ତାମିଲ": "Tamil", "ତାମିଲ୍": "Tamil", "ତାମିଳ": "Tamil", "ଦ୍ରା": "Dravidian",
    "ଦ୍ରାବିଡ଼": "Dravidian", "କାନାଡ଼ୀ": "Kannada", "କର୍ଣ୍ଣାଟ": "Kannada", "ମାଲୟ": "Malay", "ମଲୟ": "Malay", "ମାଳୟ": "Malay", "ମଲାୟ": "Malay", "ଚୀନ": "Chinese", "ଚୀନା": "Chinese", "ବର୍ମା": "Burmese", "ବର୍ମି": "Burmese", "ଜାପାନ": "Japanese", "ଜାପାନୀ": "Japanese",
    "ସାନ୍ତାଳ": "Santali", "ସାନ୍ତାଳୀ": "Santali", "କୋହ୍ଲ": "Kol", "କୋହ୍ଳ": "Kol", "କୋଲ": "Kol", "ହୋ": "Ho", "ମୁଣ୍ଡାରୀ": "Mundari", "କନ୍ଧ": "Kandha", "ଭୂଇଁ": "Kandha", "ଶବର": "Savara", "ଗଣ୍ଡ": "Gondi",
    "ଭତ୍ରି": "Bhatri", "ଭତ୍ରୀ": "Bhatri", "ଭତରୀ": "Bhatri", "ଭତରି": "Bhatri", "ଲରିଆ": "Laria",
    # as misspelled or named a few times
    "ବଙ୍ଗଲା": "Bengali", "ମରହଟ୍ଟୀ": "Marathi", "ମରହଟ୍ଟା": "Marathi", "ଗୁଜୁରାଟି": "Gujarati", "ପାଲୀ": "Pali", "ଫାର୍ଶି": "Persian", "ତୁକୀ": "Turkish", "ତୁରକୀ": "Turkish", "ତୁରଷ୍କ": "Turkish",
    "ଇଂରେଜୀ": "English", "ପର୍ଟୁଗୀଜ୍": "Portuguese", "ପର୍ଟୁ ଗୀଜ୍": "Portuguese", "ପର୍ଟୁଗାଜ୍": "Portuguese", "ପର୍ଟୁଗିଜ": "Portuguese", "ପର୍ଟୁଗିଜ୍": "Portuguese", "ପର୍ତ୍ତୁଗିଜ୍": "Portuguese",
    "ପର୍ତ୍ତୃଗିଜ": "Portuguese", "ପର୍ତ୍ତୃଗୀଜ୍": "Portuguese", "ପର୍ତ୍ତୃ": "Portuguese", "ପତ୍ତୁଗୀଜ": "Portuguese", "ପାର୍ତୁଗିଜ": "Portuguese", "ପାର୍ଟୁଗୀଜ୍": "Portuguese", "ପର୍ଟୂଗୀଜ୍": "Portuguese", "ଲାଟୀନ": "Latin", "ଲାଟୀନ୍": "Latin",
    "ଲଟୀନ": "Latin", "ଇଟାଲୀୟ": "Italian", "ହେବ୍ର": "Hebrew", "ସ୍ପେ": "Spanish", "ସ୍ପେନ୍": "Spanish", "ଜର୍ମାନୀ": "German", "ଚୀନ୍": "Chinese", "ଚୀନ୍ଭାଷା": "Chinese", "ତିବ୍ୱତୀଭାଷା": "Tibetan",
    "ଡେନ୍ମାର୍କ": "Danish", "ସାକ୍ସନ୍": "Saxon", "ଲିଥନୀୟ": "Lithuanian", "ଲିଥୁନିୟ": "Lithuanian", "ପ୍ରୁସିୟ": "Prussian",
}
LANGUAGES = {tidy(name): language for name, language in LANGUAGES.items()}
LANGUAGE = "|".join(sorted(map(re.escape, LANGUAGES), key=len, reverse=True))
IMITATED = pattern(rf"(?<![\u0b00-\u0b7f])({LANGUAGE})(?:ଭାଷା)?(?:ରୁ| ଭାଷାରୁ| ଶବ୍ଦରୁ|ର(?= ଅନୁକରଣ)) ?(?:ଅନୁକୃତ|ଅନୁକରଣ|ଗୃହୀତ|ଆନୀତ|ଆଗତ)")

# abbreviations that the digital text misspells, and longer ways to name a language
MISTYPED = [(pattern(text), meant) for text, meant in (
    (r"(?:^|(?<=[;,+]))\s*(?:ସ|ସି|ସିଂ|ସମ|ସ୍ୱଂ|ସ୍ତ)\.\s*(?!ଧାତୁ|ଆଗମ|ଅଗମ|ଦି\.|ପ\.)(?=[\u0b00-\u0b7f])", " ସଂ. "),
    (r"(?<![\u0b00-\u0b7f])(?:ଇଁ|ଇଂୟ|ବିଂ|ଲଂ)\.", "ଇଂ."), (r"(?<![\u0b00-\u0b7f])ପାଂ\.", "ଫା."), (r"(?<![\u0b00-\u0b7f])ପ୍ରେଂ\.", "ଫ୍ରେ."),
    (r"(?<![\u0b00-\u0b7f])ପ୍ର\.(?= ?(?:ଓବେ|ଗଡ୍|ଛତ୍|ମାଇ))", "ପ୍ରା."), (r"(?:^|(?<=; )|(?<=ତୁଳ )|(?<=ତୁଳ\. ))ବ\.(?=\s*[\u0b00-\u0b7f])", "ବଂ."),
    (r"(?<![\u0b00-\u0b7f])ଢୁଳ\s*[.—–-]*", "ତୁଳ. "), (rf"(?<![\u0b00-\u0b7f])(?:ଡୁଳ|ତଳୁ|ତଳ|ତିଳ|କୁଳ|କୁ)\s*[.—–-]+\s*(?=(?:{LANGUAGE})[\s.—–-])", "ତୁଳ. "),
    (rf"(?<![\u0b00-\u0b7f])({LANGUAGE})\s?ଦେଶୀୟ ?ଭା?ଷା(?:ର ଶବ୍ଦ|ରେ(?: ବ୍ୟବ— ?ହୃତ ଶବ୍ଦ)?|ରୁ (?:ଗୃହୀତ|ଆନୀତ))?\s*[—–-]?", r"\1. "), (r"ମାଲକ୍କାଦ୍ୱୀପ ଭାଷା\s*—", "ମାଲୟ. "),
    (r"ପଟା\+ଭୂମି ଆଦିର", "ପଟା=ଭୂମି ଆଦିର"), (r"ବି=ରାଧ୍ ଧାତୁ", "ବି+ରାଧ୍ ଧାତୁ"), (r"(?<=\S )(?:ଘାତୁ|ଧାତି|ଧାତୁ_)(?=[\s=+]|$)", "ଧାତୁ"),
)]


def mended(text: str) -> str:
    """What stands in a bracket, with the names of languages as the book writes them."""
    for expression, meant in MISTYPED:
        text = expression.sub(meant, text)
    return text
