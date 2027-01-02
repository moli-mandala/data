import csv
import gzip
import importlib.util
import io
import json
import re
import unicodedata
from pathlib import Path
from functools import lru_cache
import pytest
from compiled import awaits_rebuild, without_persian_arabic_loans
from make_cldf import parse_file, WESTERN_SURVEY_FILES
from segments import Tokenizer
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('keed_import',ROOT/'data/other/forms/raw_data/keed_2018.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
@lru_cache(None)
def built():return m.build()

def test_complete_source_accounting_and_reproducibility():
    rows,audit,records=built()
    assert len(records)==28797 and len(audit)==31250 and len(rows)==44066
    assert sum(r['status']=='alphabet-heading' for r in records)==50
    assert {r['key'] for r in records if r['status']=='parse-review'}=={'keed2018:p698:c1:e21'}
    assert list(csv.reader(m.OUT.open()))==rows
    assert len({r[10] for r in rows})==len(rows)
    assert all(len(r)==15 and r[2] for r in rows)
    assert all('�' not in v and unicodedata.is_normalized('NFC',v) for r in rows for v in r)
    assert all(not any(0xe000<=ord(c)<=0xf8ff for c in v) for r in rows for v in r)
    assert all(not re.search('[①②③④⑤⑥⑦⑧⑨⑩{}]',r[2]) for r in rows)
    for r in rows:
        if r[4]:assert re.fullmatch(r'[\u0c80-\u0cff\s,/-]+',r[4])
    keys={r[10] for r in rows}
    # Eight Hindi and Marathi source words are loans themselves, and name the Sanskrit word in Turner.
    assert sum(r[12].startswith('id:') for r in rows if ':donor:' in r[10])==8
    assert all(key in keys for r in rows for i in (11,12,13) for key in r[i].split('|') if key and not key.startswith('id:'))

@pytest.mark.parametrize('reference, works', [
    ('Pb.8.82', ['Pb']),
    ('Pb.8.82.V', ['Pb']),              # prose in the Pampa-Bhārata, not Kittel's "V."
    ('Bp. 5.3; V. 7', ['Bp', 'V']),
    ('Abh.P.3.2', ['Abh.P']),           # not also "P."
    ('U.P.U.', ['U.P.U']),
    ('Šmd. Dh.', ['Šmd.Dh']),           # not also "Šmd." and "Dh."
    ('Śmd.', ['Šmd']),                  # the font has the haček in several ways
    ('Č.Bp. 5.3', ['Č.Bp']),            # not also "Bp."
    ('Si. & Pl.', ['Si. & Pl.']),
    ('R; Mhr.', ['R']),
    ('A for B', []),
])
def test_works_named_in_a_reference(reference, works):
    assert m.parser.works(reference) == works

def test_font_gloss_and_citation_regressions():
    rows,audit,_=built();bykey={r['key']:r for r in audit}
    assert bykey['keed2018:p12:c1:e5']['native']=='ಅಗಲಿಚು'
    assert bykey['keed2018:p133:c1:e8']['gloss']=='to spit'
    assert bykey['keed2018:p133:c1:e8']['extra_ipa']==['ulɪ̆ɡu']
    assert bykey['keed2018:p129:c2:e2']['gloss']==''
    assert 'My' not in bykey['keed2018:p67:c1:e9']['gloss']
    assert 'Hal.' not in bykey['keed2018:p909:c2:e3']['gloss']
    assert bykey['keed2018:p25:c1:e14']['gloss']=='uvula'
    assert 'cokka' not in bykey['keed2018:p370:c2:e3']['gloss']
    assert 'm' in bykey['keed2018:p709:c2:e17']['tags']
    assert 'pl' in bykey['keed2018:p704:c1:e3']['tags']
    assert 'caus' in bykey['keed2018:p661:c1:e10']['tags']
    assert 'dat' not in bykey['keed2018:p24:c1:e15:sub:4']['tags']
    assert bykey['keed2018:p120:c2:e7:sub:1']['ety']==['Sk.']
    assert 'IMP 4.267' in bykey['keed2018:p689:c1:e12']['aux_citations']
    assert 'pee-' not in bykey['keed2018:p871:c1:e14']['gloss']
    assert 'municipality' in bykey['keed2018:p375:c2:e13']['gloss']
    assert 'loanword' in bykey['keed2018:p613:c1:e2']['tags']
    assert 'loanword' in bykey['keed2018:p375:c2:e13']['tags']
    assert 'stem' in bykey['keed2018:p243:c1:e9']['tags']
    assert 'pejorative' in bykey['keed2018:p431:c1:e19']['tags']
    assert '?' not in bykey['keed2018:p431:c1:e19']['gloss']
    assert 'ಮುದ್ರೆ' not in bykey['keed2018:p745:c2:e6']['gloss']
    assert bykey['keed2018:p698:c1:e22']['native'].startswith('ಭೂಮಾಪನ, ಕಂದಾಯವ್ಯವಸ್ಥೆ')
    assert 'bʰūdākʰalegaḷa' in bykey['keed2018:p698:c1:e22']['form']
    assert bykey['keed2018:p589:c2:e5']['native']=='ಪರ್ರ್'
    assert bykey['keed2018:p825:c2:e17']['native']=='ಶರ್ಟ್'
    assert bykey['keed2018:p142:c1:e2']['form']=='r̥̄'
    assert 'ō̃' in bykey['keed2018:p332:c1:e15']['ety'][0]
    assert bykey['keed2018:p247:c1:e16']['alternates']==['ಕುಱುಕಿ','ಕುಱುಕೆ','ಕುಱುಕ್ಕಿ']

def test_source_claims_and_relationships():
    rows,audit,_=built();bykey={r[10]:r for r in rows}
    assert bykey['keed2018:p718:c1:e5'][1]=='d4723'
    assert bykey['keed2018:p13:c2:e14'][12]
    donor=bykey[bykey['keed2018:p13:c2:e14'][12]]
    assert donor[0]=='Sk' and donor[1]=='8478' and donor[2]=='pragrahaṇa-'
    assert bykey['keed2018:p511:c2:e13'][12]
    donor=bykey[bykey['keed2018:p511:c2:e13'][12]]
    assert donor[0]=='H' and donor[1]=='6886'
    assert bykey['keed2018:p469:c1:e4:sub:1'][13]=='keed2018:p469:c1:e4'
    assert not bykey['keed2018:p25:c1:e14'][1]
    assert 'uncertain' in bykey['keed2018:p25:c1:e14'][14]
    assert bykey['keed2018:p430:c2:e10'][2]=='taḷar'
    assert bykey['keed2018:p430:c2:e10:head-variant:2'][2]=='taḷaru'
    assert bykey['keed2018:p430:c2:e10:head-variant:2'][5]=='təɭəru'
    assert all(not re.search(r'[0-9{}]',r[2]) for r in rows if ':donor:' in r[10])

def test_remarks_name_the_source_of_a_loan():
    rows,_,_=built();bykey={r[10]:r for r in rows};tags=lambda key:bykey[key][14].split()
    for remark in ('Sk.','Sk. x','Sk.x','H./M. x','Ar.-Pe. x','H.,M. x','‰Pk. x','< Sk. x','Pl. x','OM. x'):
        assert m.parser.loan(remark),remark
    for remark in ('Ka. D1','? cf. Sk. x','Sk.? x','Sk./Dr.? x','Dr. x','My','Sk. x + y'):
        assert not m.parser.loan(remark),remark
    # "cf." and "onom." after the language are no words of it, and "Pe. bow" gives only the meaning.
    donors=[r for r in rows if ':donor:' in r[10]]
    assert not {'cf','onom','bow','bfraiseout'}&{r[2] for r in donors}
    for key in ('keed2018:p204:c1:e4','keed2018:p237:c2:e5','keed2018:p198:c1:e4'):
        assert not bykey[key][12] and 'loanword' in tags(key)
    # The font draws ā̃ with the glyph of r̥̄.
    assert bykey['keed2018:p398:c2:e17:donor:1'][2]=='ṭā̃gā'
    assert not any('r̥̄' in r[9] for r in rows)
    # A plain loan is not uncertain for want of a parent among its printed numbers; a doubted or a Dravidian one is.
    for remark in ('H. x < Sk. y T39','A20, T2592','Ka. *A9, *T629, M50','Sk. x- cf. D3285','Sk. T49 ‰Dr. D13'):
        assert m.parser.settled_loan(remark),remark
    for remark in ('M. x? T2615','Dr., T4053','Sk. x-/Ka. D3283','Ka. D9, cf. T629','Ka. D1349, cf. D1356'):
        assert not m.parser.settled_loan(remark),remark
    assert 'uncertain' not in tags('keed2018:p186:c1:e4') and 'uncertain' in tags('keed2018:p521:c1:e13')
    # Doubt about the older history of the source word is none about the loan.
    for remark in ('M. x <?','H. x < Sk. y-?','H./M. x < Sk. y-? T1315','Sk. x- cf. D3285'):
        assert not m.parser.doubted(remark),remark
    for remark in ('M. x?','Sk. x-? D3285','Sk. x-/Ka. D3283','Sk. x- × Ka. y?','Sk. cf. x-?','Ka. D9?'):
        assert m.parser.doubted(remark),remark

@pytest.mark.parametrize('remark, words', [
    ('H. x “y” < Sk. z- T39', [('H', 'x', 'y'), ('Sk', 'z-', '')]),
    ('M. x ‰Ar.-Pe. y', [('M', 'x', ''), ('Pers', 'y', '')]),
    ('‰Pk. x', [('Pk', 'x', '')]),
    ('Pe. xvud', [('Pers', 'xvud', '')]),
    ('H. ‰Pe. xāṣdār', [('Pers', 'xāṣdār', '')]),       # no form for the Hindi word
    ('Eg. T.V.', [('Eng', 'T.V.', '')]),
    ('Sk. kristānă < Pt. cristAo × musalămānă', [('H', 'kristānă', ''), ('Port', 'cristão', '')]),      # misprints
    ('Sk.', []),
])
def test_words_named_in_a_remark(remark, words):
    assert [w[:3] for w in m.named_words(remark,'x')]==words

def test_source_words_behind_longer_remarks():
    """All loans from one word share its row, however KEED spells it. source-words.csv holds its entry in Turner."""
    rows,_,_=built();bykey={r[10]:r for r in rows};source=lambda key:bykey[bykey[key][12]]
    loans={}
    for r in rows:
        if r[12]:loans.setdefault(r[12],[]).append(r)
    new=rows[43109:];assert len(new)==957 and all(':donor:' in r[10] and r[10] in loans for r in new)
    # Homonyms: 'bolt' beside 'front', the 'nib' beside the weight, and the pot beside the standing-place.
    twice={k for k in {(r[0],m.spelling(r[2])) for r in new} if sum((r[0],m.spelling(r[2]))==k for r in rows if ':donor:' in r[10])>1}
    assert twice=={('Pk','aggala'),('M','ṭā̃k'),('Sk','krōḍa'),('Sk','stʰālī')}
    assert (source('keed2018:p399:c1:e8')[1],source('keed2018:p399:c1:e10')[1])==('5427','5426')
    # "Sk. khani-" is the word of "Sk. kʰani-", and "Ar. ḫāṭir" behind the Marathi word has a row as well.
    assert source('keed2018:p192:c1:e8')[2]=='kʰani-'
    row=next(r for r in new if r[:1]+r[2:3]==['M','kʰātărī']);assert row[14]=='loanword' and bykey[row[12]][0]=='Ar'
    # The table: every line is used, names an entry that exists, and explains itself where KEED prints another number.
    with (m.PACKAGE/'source-words.csv').open() as f:table=list(csv.DictReader(f))
    entry=lambda r:r[12][3:] if r[12].startswith('id:') else r[1]
    found={(r[0],m.spelling(r[2]),entry(r)) for r in new}
    with (ROOT/'data/cdial/params.csv').open() as f:cdial={r[0] for r in csv.reader(f)}
    for r in table:
        assert (r['Status']=='rejected')!=((r['Language'],m.spelling(r['Word']),r['Etymon']) in found),r
        assert not r['Etymon'][:1].isdigit() or r['Etymon'].split('-')[0] in cdial,r
    for r in new:
        number=entry(r).split('-')[0]
        printed={n for loan in loans[r[10]] for n in re.findall(r'(?<![\d.])[TC](\d+)',loan[9])}
        if printed and number.isdigit() and number not in printed:assert re.search(r'KEED (prints|compares) T\d',r[9]),r
    # KEED only guesses at āyattā- and *cakralikā-, and these loans keep their link to another word.
    for key in ('keed2018:p48:c1:e6','keed2018:p345:c1:e16','keed2018:p896:c2:e9'):
        assert not bykey[key][12] and {'loanword','uncertain'}<=set(bykey[key][14].split())

@lru_cache(None)
def sidecar():
    """The curated links of KEED's words, and the key of each word by its ID."""
    with (ROOT/'data/form-identities.csv').open() as f:
        keys={r['Form_ID']:r['Source_Key'] for r in csv.DictReader(f) if r['Source_Key'].startswith('keed2018:')}
    with (ROOT/'data/other/forms/etymologies/20260912-keed.csv').open() as f:return without_persian_arabic_loans(csv.DictReader(f)),keys

def test_loans_are_linked_to_their_sources():
    """The etymology sidecar names the source of a loan once: on KEED's own source word where it has a row, else on the loan."""
    rows,_,_=built();bykey={r[10]:r for r in rows};links,keys=sidecar()
    with (ROOT/'data/other/params/20261231-dravidian-loan-donors.csv').open() as f:donors={r[0] for r in csv.reader(f)}
    with (ROOT/'data/cdial/params.csv').open() as f:cdial={r[0] for r in csv.reader(f)}
    with (ROOT/'cldf/merges.csv').open() as f:addenda={r['Addendum_ID'] for r in csv.DictReader(f)}
    links=[r for r in links if r['Kind']=='borrowed' or ':donor:' in keys[r['Form_ID']]]
    assert len({r['Form_ID'] for r in links})==len(links)>4050
    for r in links:
        word=bykey[keys[r['Form_ID']]];source=r['Etymon_ID']
        # Marathi cʰāvṇī is from Hindi by KEED, the other source words are at home in their language.
        assert r['Kind']==('reflex' if ':donor:' in word[10] and word[2]!='cʰāvṇī' else 'borrowed')
        assert not word[11] and not word[12],r            # neither a variant nor a loan whose source word has a row
        assert source in donors or source.startswith('f_') or source.split('-')[0] in cdial-addenda,r
    link={keys[r['Form_ID']]:r for r in links}
    # KEED prints T10722, the number of the entry on rāṣṭrakūṭa, for maithuna-.
    assert bykey['keed2018:p715:c2:e7:donor:1'][1]=='10722'
    assert link['keed2018:p715:c2:e7:donor:1']['Etymon_ID']=='10341'
    # Homonyms: 'axle', 'dice' and 'to serve food' beside 'to increase'.
    assert link['keed2018:p15:c1:e7:donor:1']['Etymon_ID']=='21'
    assert link['keed2018:p15:c1:e8:donor:1']['Etymon_ID']=='22'
    assert link['keed2018:p650:c1:e12:donor:1']['Etymon_ID']==link['keed2018:p650:c2:e6:donor:1']['Etymon_ID']=='11381'
    # kōpisu, "Sk. kōpa + -isu": the source of the word beside the link to the suffix.
    assert bykey['keed2018:p276:c1:e11'][13]=='keed2018:p104:c1:e14' and link['keed2018:p276:c1:e11']['Etymon_ID']=='3516'

def test_native_words_are_linked_to_the_entry_of_dedr_that_keed_names():
    """Where KEED prints numbers of DEDR beside a word, its link leads to one of them, or a note names the misprint."""
    rows,_,_=built();bykey={r[10]:r for r in rows};links,keys=sidecar()
    number=lambda text:re.match(r'\d+',text).group()
    checked=0
    for r in links:
        word=bykey[keys[r['Form_ID']]];printed={number(n) for n in re.findall(r'dedr\[(\d[^]]*)\]',word[7])}
        if r['Kind']=='reflex' and ':donor:' not in word[10] and printed and not r['Notes']:
            assert r['Etymon_ID'][0]=='d' and number(r['Etymon_ID'][1:]) in printed,(r,word);checked+=1
    assert checked>1300
    link={keys[r['Form_ID']]:r for r in links}
    # "Ka. D5974" beside miṟugu 'to glitter', which stands under 5074.
    assert link['keed2018:p735:c1:e3']['Etymon_ID']=='d5074' and 'misprint' in link['keed2018:p735:c1:e3']['Notes']

def test_compounds_are_linked_to_the_parts_that_keed_names():
    """KEED explains a compound by its parts, "cuccu + mātu". A sub-entry, "+ mātu" below savi, leaves out the first one."""
    rows,_,_=built();bykey={r[10]:r for r in rows};links,keys=sidecar()
    with (m.PACKAGE/'compound-parts.csv').open() as f:table=list(csv.DictReader(f))
    for r in table:
        assert bykey[r['Entry_Key']][13]==r['Part_Keys'] and bykey[r['Entry_Key']][2]==r['Form'],r
        assert r['Parts']==' + '.join(bykey[key][2] for key in r['Part_Keys'].split('|') if key),r
    # Parts that stand in the table are not in the sidecar as well; it has those of which DEDR has one.
    own={r['Entry_Key']:bool(r['Part_Keys']) for r in table}
    pairs=[(r['Entry_Key'],key) for r in table for key in r['Part_Keys'].split('|') if key]
    for r in links:
        if r['Kind'] in ('component','derived') and not r['Notes'] and r['Source'].startswith('uchida-rajapurohit2018'):
            assert not own.get(keys[r['Form_ID']]),r
            if r['Etymon_ID'] in keys:pairs.append((keys[r['Form_ID']],keys[r['Etymon_ID']]))
    bare=lambda text:re.sub(r'[\d()\[\]?*‰<-]','',text).strip()
    def named(word,part):return bare(part[2]) in {bare(p) for p in re.split(r'[\s+/,;*]+|D\d+',word[9])}
    other=[(word,part) for word,part in pairs if not named(bykey[word],bykey[part]) and bykey[word][2][:2]!=bykey[part][2][:2]]
    assert len(pairs)>2250 and len(other)<25,(len(pairs),[(bykey[a][2],bykey[b][2]) for a,b in other])
    # kaidīvige 'a kind of hand-lamp' stands below kaigaḍa 'temporary loan', and haṇahūḍike 'investment' below haṇabe 'mushroom'.
    parts={r['Form']:r['Parts'] for r in table}
    assert parts['kaidīvige']=='kai + dīvige' and parts['haṇahūḍike']=='haṇa'

def test_profiles_registry_and_boundaries():
    assert "data/other/forms/20260912-keed.csv" in WESTERN_SURVEY_FILES
    assert "data/other/forms/20260912-muduga.csv" in WESTERN_SURVEY_FILES
    errors=io.StringIO();parsed,stats=parse_file(str(m.OUT),errors)
    assert not errors.getvalue()
    assert stats['converted']==stats['for_conversion']==sum(r[0] not in ('Eng','Fr','Lat','Port') for r in built()[0])
    assert len(parsed)==len(built()[0])
    bykey={r.entry_key:r for r in parsed}
    assert bykey['keed2018:p325:c2:e15'].form=='-ge'
    t=Tokenizer(str(ROOT/'conversion/keed.txt'))
    def convert(x):return unicodedata.normalize('NFC',t(x,column='IPA').replace(' ','').replace('#',' '))
    assert convert('ಅಗಲಿಚು')==convert('agalicu')=='agalicu'
    assert convert('ಅಂಕ')==convert('aṃka')
    assert convert('r̤')=='ṛ̆' and convert('r̥̄')=='r̩̄' and convert('ಕೃ')==convert('kr̥')=='kr̩'
    assert convert('ಕಲ್ದ-')=='kalda-'
    # Each source word in the spelling of its language: r̥ is a flap in Hindi, and English and Portuguese stay as printed.
    spelled={(r.lang,r.form) for r in parsed if ':donor:' in r.entry_key}
    for word in [('H','kʰicṛī'),('Sk','aspr̩ṣṭa-'),('Eng','athletic'),('Port','cristão'),('Ar','ʿalāqa'),('Pers','xuśḣāl'),('M','caṭṇī'),('Tr','qala-batɯn')]:
        assert word in spelled,word
    dialects={r['Tag']:r for r in csv.DictReader((ROOT/'cldf/dialects.csv').open())}
    languages={r['ID'] for r in csv.DictReader((ROOT/'cldf/languages.csv').open())}
    for r in built()[0]:
        assert r[0] in languages
        for tag in r[14].split():
            assert tag in GENDER_TAGS|GRAMMATICAL_TAGS or tag in dialects
            if tag in dialects:assert dialects[tag]['Language_ID']==r[0]
    assert any('dialect:Kannada:havyaka:' in r[14] for r in built()[0] if r[10]=='keed2018:p755:c2:e13')

def test_compiled_source_keys_and_references():
    keys={r['Source_Key'] for r in csv.DictReader((ROOT/'cldf/form-source-keys.csv').open()) if r['Source_Key'].startswith('keed2018:')}
    source={r[10] for r in built()[0]}
    assert keys<=source
    if missing:=source-keys:
        # The 957 source words behind longer remarks are newer than the tables. A rebuild brings them in all at once.
        assert len(missing)==957 and all(':donor:' in key for key in missing)
        assert awaits_rebuild("KEED's source words behind longer remarks",missing)
    refs={r['ID'] for r in csv.DictReader((ROOT/'cldf/references.csv').open())}
    for r in built()[0]:
        assert all(x.split('[',1)[0] in refs for x in r[7].split(';'))
