import tempfile
import unittest
from pathlib import Path
from genome.decision_ledger import Ledger
from genome.loop import Session
from genome.tools import Tools

class Provider:
    name='fake'; model='fake'
    def __init__(self): self.calls=[]
    def respond(self, instructions, history, specs, *args):
        self.calls.append((instructions, list(history), list(specs)))
        return {'text':'done','calls':[]}

class Observer:
    def __init__(self, fail=False): self.calls=0; self.fail=fail
    def observe(self):
        self.calls += 1
        if self.fail: raise RuntimeError('sensitive arbitrary text')

class IntegrationTests(unittest.TestCase):
    def test_ledger_allows_only_fixed_status_and_no_text(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.sqlite'; ledger=Ledger(path)
            ledger.record('invalid', 10)
            with self.assertRaises(ValueError): ledger.record('secret text', 10)
            self.assertNotIn(b'secret text', path.read_bytes())

    def test_ledger_retains_only_numeric_decision_and_hashed_bindings(self):
        import hashlib, json, sqlite3
        from contextlib import closing
        from genome.decision_contracts import Envelope
        from genome.decision_policy import validate
        e=Envelope('private decision','private project','private session','private turn',1,2,'a'*64,'v','b'*64,('candidate secret','b'),3,(), 'jev-1.14.0',1.,'shadow','fictional-v1')
        raw=json.dumps({'model':e.model, 'answers':{'choice':{'type':'choice','choice':'candidate secret','probabilities':{'candidate secret':.8,'b':.2},'confidence':.6},'applicable':{'type':'noul','noul':.9}},'usage':{'input_tokens':5,'output_tokens':1}}).encode()
        decision=validate(e,raw)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.sqlite'; ledger=Ledger(path)
            ledger.record_decision(e,decision,12)
            with closing(sqlite3.connect(path)) as db:
                row=db.execute('SELECT kind, values_json, selected_index, confidence, applicability, input_tokens, output_tokens, task_revision, constraint_revision, catalog_revision FROM decisions').fetchone()
            self.assertEqual(row,('catalog','[0.8,0.2]',0,.6,.9,5,1,1,2,3))
            for text in (b'private decision',b'private project',b'private session',b'private turn',b'candidate secret'):
                self.assertNotIn(text,path.read_bytes())

class ShadowTests(unittest.TestCase):
    def test_fixture_only_one_dispatch_and_ledger_failure_blocks(self):
        import hashlib, json
        from genome.decision_contracts import Envelope
        from genome.decision_shadow import Shadow
        payload={'model':'jev-1.14.0', 'state':{'task':'fictional task','candidates':[{'id':'a','description':'A'},{'id':'b','description':'B'}]}, 'questions':{'choice':{'type':'choice','instructions':'Select the best matching candidate.','criteria':{'a':'A','b':'B'}},'applicable':{'type':'noul','instructions':'Does any candidate fit the task?'}}}
        raw=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        e=Envelope('d','p','s','t',1,1,hashlib.sha256(raw).hexdigest(),'v','b'*64,('a','b'),1,(), 'jev-1.14.0',1.0,'shadow','fictional-v1')
        class T:
            calls=0
            def request(self,*a): self.calls+=1; return b'{}'
        class L:
            def __init__(self,fail=False): self.rows=[]; self.fail=fail
            def record(self,*row):
                if self.fail: raise OSError('secret')
                self.rows.append(row)
        t=T(); ledger=L(); shadow=Shadow(e,payload,t,ledger)
        shadow.observe(); shadow.observe()
        self.assertEqual(t.calls,1); self.assertEqual([r[0] for r in ledger.rows],['pending','invalid'])
        t2=T(); Shadow(e,payload,t2,L(True)).observe(); self.assertEqual(t2.calls,0)
        t3=T(); shadow=Shadow(e,payload,t3,L()); shadow.cancel(); shadow.observe(); self.assertEqual(t3.calls,0)

    def test_decision_kind_is_host_bound_and_mismatch_refused(self):
        import hashlib, json
        from dataclasses import replace
        from genome.decision_contracts import Envelope, Source
        from genome.decision_policy import relevance_packet
        from genome.decision_shadow import Shadow
        base=Envelope('d','p','s','t',1,1,'a'*64,'v','b'*64,('x',),1,(Source('x',1,'date','fixture'),), 'jev-1.14.0',1.,'shadow','fictional-v1',kind='relevance')
        payload=relevance_packet(base,'fictional',(('x','evidence'),))
        digest=hashlib.sha256(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
        e=replace(base,packet_digest=digest)
        class T:
            calls=0
            def request(self,*a):
                self.calls+=1
                return json.dumps({'model':e.model,'answers':{'relevance_0':{'type':'noul','noul':.8}},'usage':{'input_tokens':1,'output_tokens':1}}).encode()
        class L:
            def __init__(self): self.rows=[]
            def record(self,*row): self.rows.append(row)
        t=T(); ledger=L(); Shadow(e,payload,t,ledger).observe()
        self.assertEqual(t.calls,1); self.assertEqual(ledger.rows[-1][0], 'uncertain')
        wrong=replace(e,kind='catalog'); t=T(); ledger=L(); Shadow(wrong,payload,t,ledger).observe()
        self.assertEqual(t.calls,0); self.assertEqual(ledger.rows[-1][0], 'invalid')
        payload['state']['snippets'][0]['revision'] = True
        digest=hashlib.sha256(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
        t=T(); ledger=L(); Shadow(replace(e,packet_digest=digest),payload,t,ledger).observe()
        self.assertEqual(t.calls,0); self.assertEqual(ledger.rows[-1][0], 'invalid')

    def test_shadow_retains_valid_relevance_without_text(self):
        import hashlib, json, sqlite3
        from contextlib import closing
        from dataclasses import replace
        from genome.decision_contracts import Envelope, Source
        from genome.decision_policy import relevance_packet
        from genome.decision_shadow import Shadow
        e=Envelope('d','p','s','t',1,1,'a'*64,'v','b'*64,('x',),1,(Source('x',1,'date','fixture'),), 'jev-1.14.0',1.,'shadow','fictional-v1',kind='relevance')
        payload=relevance_packet(e,'secret task',(('x','secret evidence'),))
        e=replace(e,packet_digest=hashlib.sha256(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest())
        class T:
            def request(self,*args):
                return json.dumps({'model':e.model,'answers':{'relevance_0':{'type':'noul','noul':.8}},'usage':{'input_tokens':1,'output_tokens':2}}).encode()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.sqlite'; Shadow(e,payload,T(),Ledger(path)).observe()
            with closing(sqlite3.connect(path)) as db:
                row=db.execute('SELECT kind,values_json,input_tokens,output_tokens FROM decisions').fetchone()
            self.assertEqual(row,('relevance','[0.8]',1,2))
            self.assertNotIn(b'secret',path.read_bytes())

    def test_cancellation_and_deadline_win_before_evidence_commit(self):
        import hashlib, json, sqlite3, threading, time
        from contextlib import closing
        from dataclasses import replace
        from unittest.mock import patch
        from genome.decision_contracts import Envelope, Source
        from genome.decision_policy import relevance_packet, validate_relevance
        from genome.decision_shadow import Shadow
        e=Envelope('d','p','s','t',1,1,'a'*64,'v','b'*64,('x',),1,(Source('x',1,'date','fixture'),), 'jev-1.14.0',.2,'shadow','fictional-v1',kind='relevance')
        payload=relevance_packet(e,'fictional',(('x','evidence'),))
        e=replace(e,packet_digest=hashlib.sha256(json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest())
        raw=json.dumps({'model':e.model,'answers':{'relevance_0':{'type':'noul','noul':.8}},'usage':{'input_tokens':1,'output_tokens':2}}).encode()
        class T:
            def request(self,*args): return raw
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.sqlite'; ledger=Ledger(path); shadow=Shadow(e,payload,T(),ledger)
            entered, release = threading.Event(), threading.Event()
            def paused(*args):
                entered.set(); release.wait(1)
                return validate_relevance(*args)
            with patch('genome.decision_shadow.validate_relevance', side_effect=paused):
                thread=threading.Thread(target=shadow.observe); thread.start()
                self.assertTrue(entered.wait(1)); shadow.cancel(); release.set(); thread.join(1)
                self.assertFalse(thread.is_alive())
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM decisions').fetchone()[0],0)
                self.assertEqual(db.execute('SELECT status FROM attempts ORDER BY rowid DESC').fetchone()[0],'cancelled')
            shadow=Shadow(e,payload,T(),ledger)
            def delayed(*args):
                time.sleep(.25)
                return validate_relevance(*args)
            with patch('genome.decision_shadow.validate_relevance', side_effect=delayed): shadow.observe()
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM decisions').fetchone()[0],0)
                self.assertEqual(db.execute('SELECT status FROM attempts ORDER BY rowid DESC').fetchone()[0],'unavailable')
