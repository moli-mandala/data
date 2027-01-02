import csv, importlib.util, json, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from segments.tokenizer import Tokenizer
import compiled
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('sdml',ROOT/'data/other/forms/raw_data/sdml.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
spec=importlib.util.spec_from_file_location('sdml_origins',ROOT/'data/other/forms/raw_data/sdml_2026/origins.py')
origins=importlib.util.module_from_spec(spec);spec.loader.exec_module(origins)
DONORS=ROOT/'data/other/params/20270101-marathi-survey-loan-donors.csv'
def rows():return list(csv.reader((ROOT/'data/other/forms/20260911-sdml.csv').open()))
def test_snapshot_counts_and_reproduction(tmp_path):
 r=m.propose(tmp_path)
 assert r['statuses']=={'unlinked':47317,'ambiguous':33,'skipped':606}
 assert r['raw_cells']==19783 and r['tokens']==47956
 assert (tmp_path/'20260911-sdml.csv').read_bytes()==(ROOT/'data/other/forms/20260911-sdml.csv').read_bytes()
def test_keys_and_dialects():
 rs=rows();assert len({r[10] for r in rs})==47317
 registry={r['Tag']:r for r in csv.DictReader((ROOT/'cldf/dialects.csv').open())}
 assert len({r[14].split()[0] for r in rs})==269
 for r in rs:
  assert len(r)==15 and r[0]=='M' and not r[1] and not r[4] and r[5]==r[2]
  d=registry[r[14].split()[0]];assert d['Language_ID']=='M' and d['Quality'] in ('A','B')
  assert 15<float(d['Latitude'])<23 and 72<float(d['Longitude'])<82
  assert r[7].startswith('sdml2026[') and r[10].startswith('sdml2026:')
def test_profile_coverage():
 t=Tokenizer(str(ROOT/'conversion/sdml.txt'))
 for r in rows():assert '�' not in t(r[2],column='IPA')
 assert t('c č j ǰ',column='IPA').replace(' ','').replace('#',' ')=='ʦ c ʣ j'  # dental c/j are the house ʦ/ʣ, palatal č/ǰ the house c/j
def test_gloss_and_exclusions():
 assert m.gloss('female_egos_brothers_daughter')=="female ego's brother's daughter"
 audit=[json.loads(l) for l in (m.RAW/'20260911-sdml-audit.jsonl').open()]
 assert any(a['raw_token']=='NA' and a['status']=='skipped' for a in audit)
 assert any(a['raw_token']=='attya (3) atti (6) mawḷəṇ' and a['status']=='ambiguous' for a in audit)
 assert all(a['frequency'] is None for a in audit if 'frequency:missing-or-unmatched-list' in a['reasons'])
def test_etymology_file_follows_from_the_two_tables():
 links=origins.read(origins.SIDECAR)
 assert origins.same(links,origins.sidecar(origins.surveyed()))
 assert len({r['Form_ID'] for r in links})==41590 and len(links)==46572
 assert not {r['Form_ID'] for r in links}&origins.in_a_set()      # a word of a set has its link there
 names={r[0]:r for r in csv.reader(DONORS.open())}   # a rebuild writes permanent IDs for these names
 foreign={r['Etymon_ID'] for r in links if r['Source']==origins.CLAUDE}
 assert foreign in (set(names),{compiled.form_ids().get(n) for n in names})
def test_tables_of_origins():
 words,placed=origins.lexemes(),origins.read(origins.HERE/'origin_forms.csv')
 heard=Counter((meaning,form) for _,meaning,form in origins.surveyed())
 assert all(heard[r['Meaning'],r['Form']]==int(r['Words']) for r in placed) and len(placed)==len({(r['Meaning'],r['Form']) for r in placed})==4488
 assert {n for r in placed for n in r['Lexemes'].split('+')}==set(words)
 for name,lines in words.items():
  assert all(r['Status']=='accepted' or r['Notes'] for r in lines),name   # say what is uncertain
  assert len({r['Word_ID'] for r in lines})==1,name
  assert len(lines)==1 or all(r['Kind']=='component' and r['Pos'] for r in lines),name
def test_dictionary_words_of_the_origins():
 """Each dictionary word is still the one that was read, and a word with an origin gives the survey just that."""
 wanted={r['Word_ID']:r for lines in origins.lexemes().values() for r in lines if r['Word_ID']}
 found={r['ID']:r['Form'] for r in csv.DictReader((ROOT/'cldf/forms.csv').open()) if r['ID'] in wanted}
 respelled={'phālyā':'pʰālyā'}      # Ghatage's Kudali word in tables that were built before its letter table read ph as pʰ
 assert {i:respelled.get(f,f) for i,f in found.items()}=={i:r['Word'] for i,r in wanted.items()}
def test_origins_of_some_words():
 links=defaultdict(set)
 for r in origins.read(origins.SIDECAR):links[r['Form_ID']].add((r['Kind'],r['Etymon_ID'],r['Status']))
 heard={};[heard.setdefault((meaning,form),i) for i,meaning,form in origins.surveyed()]
 def of(meaning,form):return links.get(heard[meaning,form],set())
 assert of("ego's mother's elder brother",'māmā')=={('reflex','10055','accepted')}
 assert {k for k,_,_ in of('broom','pʰulʣʰāḍu')}=={'component'}       # pʰūl ‘flower’ + ʣʰāḍū ‘broom’
 assert not of('broom','gʰoḷ')                                     # nobody could say what this is
def test_compiled_source():
 forms=[r for r in csv.DictReader((ROOT/'cldf/forms.csv').open()) if r['Source'].startswith('sdml2026[') and r['Status']!='entry']
 assert {r['ID'] for r in forms}==compiled.words_of(r[10] for r in rows())
 assert all(r['Language_ID']=='M' and r['Original'] and r['Phonemic'] for r in forms)
 compiled.assert_linked_only_by_curation(forms)
