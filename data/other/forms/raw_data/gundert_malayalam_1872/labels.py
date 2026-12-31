"""Gundert's abbreviations, from his own list (pp. xvi–xviii of the book)."""

from __future__ import annotations

import re

LANGUAGES = {
    "T": "Tamil", "aT": "Old Tamil", "M": "Malayalam", "aM": "Old Malayalam", "C": "Kannada", "aC": "Old Kannada",
    "Te": "Telugu", "Tu": "Tulu", "S": "Sanskrit", "Ved": "Vedic", "Tdbh": "Sanskrit", "Ar": "Arabic", "P": "Persian",
    "H": "Hindustani", "Hind": "Hindustani", "Dakh": "Dakhini", "Mahr": "Marathi", "Beng": "Bengali", "Guz": "Gujarati", "Port": "Portuguese",
    "E": "English", "Fr": "French", "Syr": "Syriac", "Turk": "Turkish", "Heb": "Hebrew", "Hebr": "Hebrew", "Malay": "Malay",
    "Chin": "Chinese", "L": "Latin", "G": "Greek", "Gr": "Greek", "Ge": "German", "Hung": "Hungarian", "Finn": "Finnish",
    "Esthn": "Estonian", "Gōṇḍ": "Gondi", "Drav": "Dravidian", "Dutch": "Dutch", "Cing": "Sinhala", "Pers": "Persian",
}
DRAVIDIAN = ("Tamil", "Malayalam", "Kannada", "Telugu", "Tulu")
LOANS = ("Sanskrit", "Arabic", "Persian", "Hindustani", "Dakhini", "Marathi", "Bengali", "Gujarati", "Portuguese", "English", "French",
         "Syriac", "Turkish", "Hebrew", "Malay", "Chinese", "Latin", "Greek", "Dutch", "Sinhala")

# Where a word was heard. "N." alone is north only after an example, so it is not read.
REGIONS = {
    "No": "North Malabar", "NoM": "North Malabar", "no": "North Malabar", "So": "South Malabar", "SoM": "South Malabar",
    "so": "South Malabar", "Palg": "Palghat", "palg": "Palghat", "Trav": "Travancore", "Cal": "Calicut", "Coch": "Cochin",
    "Can": "Cannanore", "Cann": "Cannanore", "Tell": "Tellicherry", "Tellich": "Tellicherry", "Talip": "Talipparamba",
    "Kaḍ": "Kadattanad", "Er̀": "Eranad", "Weṭṭ": "Vettattunad", "Cher̀": "Cheranad", "Col": "Kolattunad",
    "Malap": "Malappuram", "Mal": "Malabar", "Mpl": "Mappila", "Mapl": "Mappila", "Nasr": "Nasrani",
}
USAGE = {
    "po": "poetic", "vu": "vulgar", "obs": "archaic", "obsol": "archaic", "mod": "modern", "hon": "honorific", "loc": "dialectal",
    "coll": "colloquial", "fig": "figurative", "met": "figurative", "obsc": "vulgar", "euph": "euphemistic", "abusive": "", "jud": "",
    "rev": "", "med": "", "gram": "", "gramm": "", "astrol": "", "astr": "", "astron": "", "math": "", "phil": "", "superst": "",
    "epist": "", "doc": "", "huntg": "", "prov": "", "Mantr": "", "Tantr": "",
}
USAGE |= {name.capitalize(): tag for name, tag in USAGE.items() if name in ("vu", "po", "obs", "obsol", "mod", "hon", "med", "math", "astr", "jud")}
GRAMMAR = {
    "N. pr": "proper-noun", "Npr": "proper-noun", "VN": "noun", "CV": "caus", "denV": "", "den V": "", "defV": "", "freqV": "",
    "v. a": "tr", "a. v": "tr", "v. t": "tr", "v. n": "intr", "n. v": "intr", "v. i": "intr", "v. int": "intr", "v. tr": "tr",
    "adv": "adv", "adj": "adj", "Interj": "interj", "interj": "interj", "Onomat": "onomatopoeia", "Onomatop": "onomatopoeia",
    "Inf": "inf", "Neg": "neg", "neg": "neg", "part": "participle", "p. p": "pp", "part. pass": "pp", "adj. part": "participle",
    "adv. part": "participle", "pron": "pron", "num": "num", "pl": "pl", "plur": "pl", "Pl": "pl", "fem": "f", "f": "f", "m": "m", "masc": "m",
    "n": "n", "neut": "n", "aux. v": "aux", "auxV": "aux", "aux": "aux", "intens": "", "freq": "", "act": "tr", "desid": "", "impers": "", "interrog": "",
    "dem": "", "Obl. case": "", "obl. case": "", "fut": "", "Fut": "", "Cond": "", "Imp": "", "imp": "", "Imper": "", "Loc": "", "Acc": "", "Dat": "", "Instr": "",
    "Gen": "", "Abl": "", "Voc": "", "Nom": "", "Soc": "", "Superl": "", "Compr": "", "Compar": "", "prep": "", "conj": "", "superl": "", "simpl": "",
    "abstr. N": "noun", "abstrN": "noun", "dimin": "diminutive", "pass": "pass", "caus": "caus",
}
# Books and people quoted; a name may carry a page or canto number.
WORKS = set("""TR Bhr KR CG Bhg KU AR MR RC Nal TP Mud PT SiPu Sipu CC CCh Anj VyM VetC VC VCh Brhmd Brhm Brahm MC Nid ChVr ChV RS GP Pay KeiN
VilvP Vil Sah CS Anach Gan UR Ti SG GnP KM KN KumK Genov PP CrArj DM TrP HNK Sil Som EP CrP ChR DN PR SidD Asht PrC Chintar ChintAr Onap BR SitVij
AdwS Vednt PatR Tatw CatR VedD CartV Rup Cr ChS Ch Swab Sund Bhadr Bhod Bhavad UmV Cat Pat MM Sk Matsy MBh Gr Pañch Jew JM Ghōs Arj Pal
Mārk Pu MatsyaPu Sakt Cākya Āch KKu Kum Bhāg Nāl Vētāḷa SB ŚP VS TrPu Cam Cūḍ VivR BrhmP BhrmP Prahl VeY HK HV SiR EM Hor Stuti Bh Bhgs Si
SiP PM Sahy Amar TrPur Vyav Vivah Kal Hitop Bhag Vēd""".split()) | {"Ch Vr", "Ch P", "Tr P", "Si Pu", "Si P", "Adw S", "Vilv P", "Swarg Kaly", "Vil P", "Brhm P", "GuP", "Hyd"}
AUTHORITIES = {"V1": "Verapoly dictionary", "V2": "Verapoly dictionary", "V": "Verapoly dictionary", "B": "Bailey", "W": "Wilson",
               "Winsl": "Winslow", "Rh": "Rheede", "D": "Day", "J": "Jerdon", "Buch": "Buchanan", "Arb": "Arbuthnot", "Cur": "Curian"}

MARK = r"(?<![\w.̀-ͯ])"
_tail = r"(?:\s?\d+(?:\s?[,&.]\s?\d+)*)?"


def alternatives(names) -> str:
    return "|".join(re.escape(name).replace(r"\ ", r"\.?\s?") for name in sorted(names, key=len, reverse=True))


LANGUAGE = re.compile(rf"({alternatives(LANGUAGES)})(?:\.(?![a-z])|(?=(?:,| ?&| ) ?(?:a?[TMC]|T[eu])\.))")
REGION = re.compile(rf"({alternatives(REGIONS)})\.(?!\w)")
USE = re.compile(rf"({alternatives(USAGE)})\.(?!\w)")
GRAMMATICAL = re.compile(rf"({alternatives(GRAMMAR)})\.(?!\w)")
_plain = [name for name in WORKS if re.search("[A-Z].*[A-Z]", name)] + ["Bhr", "Bhg", "Nal", "Mud", "Anj", "Vednt", "Brhmd"]      # no English words
WORK = re.compile(rf"({alternatives(WORKS)})(?:\.{_tail}|\s?\d+)(?!\w)|({alternatives(_plain)})(?=\s*(?:[,;)⟨—]|$)|\s[A-Za-z])")
AUTHORITY = re.compile(rf"({alternatives(AUTHORITIES)})\.(?!\w)|(V[12])\b\.?")
