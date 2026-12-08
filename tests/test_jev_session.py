import copy
import tempfile
import unittest
from pathlib import Path
from genome.loop import Session
from genome.tools import Tools

class Provider:
    name='fixture'; model='fixture'
    def __init__(self, mutate=None): self.calls=[]; self.mutate=mutate
    def respond(self, instructions, history, specs, *args):
        self.calls.append(copy.deepcopy((instructions,history,specs)))
        if self.mutate: self.mutate()
        return {'text':'done','calls':[]}

def make(d, provider=None, **kwargs):
    return Session(provider or Provider(), Tools(Path(d), lambda *a: False), **kwargs)

class FixtureSessionTests(unittest.TestCase):
    def test_off_shadow_exact_provider_parity(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=make(d),make(d,fixture_shadow='catalog')
            self.assertEqual(a.turn('private task'),b.turn('private task'))
            self.assertEqual(a.provider.calls,b.provider.calls)
            self.assertEqual(a.history,b.history)
            self.assertEqual(a.fixture_records(),())
            self.assertEqual(b.fixture_records(),(('catalog','uncertain',.8),))
            self.assertNotIn('private',repr(b.fixture_records()))
    def test_one_use_cross_session_cancel_and_bound(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=make(d,fixture_shadow='catalog'),make(d,fixture_shadow='catalog')
            token=a.fixture_begin()
            self.assertFalse(b.fixture_finish(token))
            self.assertTrue(a.fixture_finish(token)); self.assertFalse(a.fixture_finish(token))
            token=a.fixture_begin(); a.fixture_cancel(); self.assertFalse(a.fixture_finish(token))
            for _ in range(80): a.fixture_finish(a.fixture_begin())
            self.assertEqual(len(a.fixture_records()),64)
    def test_provider_reentrant_invalidation_and_cancellation(self):
        with tempfile.TemporaryDirectory() as d:
            for change in ('cancel','model','permission','notes','provider'):
                session=make(d,fixture_shadow='catalog')
                def mutate():
                    if change=='cancel': session.fixture_cancel()
                    if change=='model': session.provider.model='new'
                    if change=='permission': session.tools.mode='readonly'
                    if change=='notes': session.notes['x']='private'
                    if change=='provider': session.provider=Provider()
                session.provider=Provider(mutate)
                session.turn('task')
                with self.subTest(change=change): self.assertEqual(session.fixture_records(),())
    def test_compact_rewind_invalidate(self):
        with tempfile.TemporaryDirectory() as d:
            s=make(d,fixture_shadow='catalog'); s.turn('before')
            t=s.fixture_begin(); s.compact(); self.assertFalse(s.fixture_finish(t))
            s.turn('next'); t=s.fixture_begin(); s.rewind(len(s.checkpoints)-1); self.assertFalse(s.fixture_finish(t))

class ContextFixtureTests(unittest.TestCase):
    def test_real_context_lifecycle_invalidates_even_if_mode_restored(self):
        from genome import commands
        class Term:
            def good(self,*a): pass
            def hint(self,*a): pass
            def say(self,*a): pass
        with tempfile.TemporaryDirectory() as d:
            s=make(d,fixture_shadow='catalog')
            c=commands.Context(s,Term(),None,Path(d),{},None,lambda *a,**k:None)
            for operation in (lambda:c.fresh(), lambda:c.adopt({'history':[]}),
                              lambda:commands.permissions(c,'auto'), lambda:commands.plan(c,'test')):
                t=s.fixture_begin(); operation()
                self.assertFalse(s.fixture_finish(t))
            s.history.append({'role':'user','text':'fictional'})
            t=s.fixture_begin(); commands.fork(c,'fork'); self.assertFalse(s.fixture_finish(t))
    def test_error_and_keyboard_interrupt_do_not_record(self):
        from genome.providers import ProviderError
        with tempfile.TemporaryDirectory() as d:
            for error in (KeyboardInterrupt(),ProviderError('fixture','fixture')):
                s=make(d,fixture_shadow='catalog')
                def fail(): raise error
                s.provider=Provider(fail)
                if isinstance(error,KeyboardInterrupt): self.assertEqual(s.turn('x')['outcome'],'cancelled')
                else:
                    with self.assertRaises(ProviderError): s.turn('x')
                self.assertEqual(s.fixture_records(),())
    def test_cancel_before_concurrent_commit(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            s=make(d,fixture_shadow='catalog'); token=s.fixture_begin()
            ready=threading.Event(); release=threading.Event(); result=[]
            def commit(): ready.set(); release.wait(1); result.append(s.fixture_finish(token))
            t=threading.Thread(target=commit); t.start(); self.assertTrue(ready.wait(1))
            s.fixture_cancel(); release.set(); t.join(1)
            self.assertEqual(result,[False]); self.assertEqual(s.fixture_records(),())

class FaultTests(unittest.TestCase):
    def test_fixture_failure_isolated_from_provider(self):
        from unittest.mock import patch
        from genome.decision_fixture import FixtureState
        with tempfile.TemporaryDirectory() as d:
            for method in ('invalidate','begin','finish'):
                s=make(d,fixture_shadow='catalog')
                with patch.object(FixtureState,method,side_effect=RuntimeError('fixture failure')):
                    self.assertEqual(s.turn('task')['outcome'],'unchecked')
                    self.assertEqual(len(s.provider.calls),1)
                    self.assertEqual(s.fixture_records(),())
    def test_notes_invalidation_failure_disables_fixture(self):
        from unittest.mock import patch
        from genome.decision_fixture import FixtureState
        with tempfile.TemporaryDirectory() as d:
            s=make(d,fixture_shadow='catalog'); t=s.fixture_begin()
            with patch.object(FixtureState,'invalidate',side_effect=RuntimeError('fixture failure')):
                s.notes['fictional']='text'
            self.assertFalse(s.fixture_finish(t))
    def test_cancel_between_snapshot_and_begin_rejects_admission(self):
        import threading
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            s=make(d,fixture_shadow='catalog'); entered=threading.Event(); release=threading.Event(); result=[]
            original=s._fixture_snapshot
            def pause():
                snapshot=original(); entered.set(); release.wait(1); return snapshot
            with patch.object(s,'_fixture_snapshot',side_effect=pause):
                t=threading.Thread(target=lambda:result.append(s.fixture_begin())); t.start()
                self.assertTrue(entered.wait(1)); s.fixture_cancel(); release.set(); t.join(1)
            self.assertEqual(result,[None]); self.assertEqual(s.fixture_records(),())
    def test_lock_contention_disables_without_blocking_provider(self):
        with tempfile.TemporaryDirectory() as d:
            s=make(d,fixture_shadow='catalog'); state=s._fixture
            state._lock.acquire()
            try:
                self.assertEqual(s.turn('task')['outcome'],'unchecked')
                self.assertEqual(len(s.provider.calls),1)
                self.assertEqual(s.fixture_records(),())
            finally: state._lock.release()
    def test_goal_check_and_permission_parity(self):
        class ToolProvider:
            name='fixture'; model='fixture'
            def __init__(self): self.calls=[]; self.count=0
            def respond(self,instructions,history,specs,*args):
                self.calls.append(copy.deepcopy((instructions,history,specs))); self.count+=1
                if self.count==1:
                    return {'text':'','calls':[{'id':'1','name':'write_file','arguments':{'path':'fictional.txt','content':'fictional'}}]}
                return {'text':'GOAL COMPLETE','calls':[]}
        with tempfile.TemporaryDirectory() as d:
            observed=[]
            for mode in (None,'catalog'):
                root=Path(d)/('off' if mode is None else 'shadow'); root.mkdir()
                prompts=[]; provider=ToolProvider()
                tool=Tools(root, lambda *args:prompts.append(args) or False)
                checks=[]
                tool.run=lambda command, timeout=None: (checks.append(command) or (0,'fixture check'))
                session=Session(provider,tool,check='fixture-check',fixture_shadow=mode)
                outcome=session.pursue('fictional goal',max_rounds=1)
                observed.append((outcome,provider.calls,prompts,checks,session.history))
            self.assertEqual(observed[0],observed[1])
            self.assertEqual(observed[0][3],['fixture-check'])
    def test_child_scope_parity(self):
        class Library:
            agents={'helper':{}}
            def agent(self,name): return {'name':'helper','instructions':'fictional child','allowed_tools':['read_file']}
            def skill_text(self,name): return ''
            def read(self,path): return ''
            def catalog(self): return ''
        with tempfile.TemporaryDirectory() as d:
            observed=[]
            for mode in (None,'catalog'):
                provider=Provider(); s=make(d,provider,fixture_shadow=mode,library=Library())
                s.notes['project']='fictional constraint'
                s.history.append({'role':'user','origin':'owner','owner_text':'owner constraint','text':'owner constraint'})
                report=s.run_agent('helper','fictional task')
                observed.append((report,provider.calls,s.tools.changed))
            self.assertEqual(observed[0],observed[1])
