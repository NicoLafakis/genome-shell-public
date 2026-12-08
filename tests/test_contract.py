"""Fictional contract tests; no provider, audio, accounts or network."""
import dataclasses
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import hashlib
import unittest
from unittest.mock import patch

from genome.engine import Engine, Stale, Busy, Unavailable, Invalid


class Contract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'fictional.sqlite'
        self.e = Engine(self.path)

    def tearDown(self):
        self.e.close()
        self.tmp.cleanup()

    def source(self, **kw):
        options = dict(value='call the brief a star note', owner='Ada', scope='work',
                       conditions={'day': 'morning'}, episode='episode-1')
        options.update(kw)
        return self.e.add_source(**options)

    def task(self, sources=(), **kw):
        options = dict(request='fictional orbital garden', sources=sources,
                       owner='Ada', scope='work', deliverables=('brief', 'term'))
        options.update(kw)
        return self.e.request(**options)

    def satisfy(self, sources=(), **kw):
        t = self.task(sources, **kw)
        proposal = self.e.dispatch(t)
        handle = self.e.publish(proposal)
        return t, handle

    def test_a01_real_duplicate_process_lock(self):
        child = "from genome.engine import Engine,Busy; import sys\ntry:\n e=Engine(sys.argv[1]);e.close();sys.exit(9)\nexcept Busy:sys.exit(0)"
        result = subprocess.run([sys.executable, '-B', '-c', child, str(self.path)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a02_stale_fence_and_missing_lineage(self):
        task = self.task()
        old = self.e.dispatch(task)
        self.e.close()
        self.e = Engine(self.path)
        with self.assertRaises(Stale):
            self.e.publish(old)
        proposal = self.e.dispatch(task)
        missing = dataclasses.replace(proposal, stamp=None)
        with self.assertRaises(Stale):
            self.e.publish(missing)

    def test_a03_worker_success_is_not_verification(self):
        task = self.task()
        proposal = self.e.dispatch(task)
        wrong = dataclasses.replace(proposal, outputs={'brief': 'thanks'}, success=True)
        with self.assertRaises(Invalid):
            self.e.publish(wrong)
        self.assertEqual(self.e.status(task)['state'], 'requested')
        self.assertEqual(self.e.counts()['outbox'], 0)
        handle = self.e.publish(proposal)
        self.assertEqual(self.e.status(task)['state'], 'satisfied')
        self.assertIn('brief', self.e.read_artifact(handle))
        self.assertEqual(self.e.counts()['outbox'], 1)

    def test_a04_satisfaction_receipt_outbox_rollback_and_retry(self):
        task = self.task()
        proposal = self.e.dispatch(task)
        with self.assertRaises(RuntimeError):
            self.e.publish(proposal, crash='before_commit')
        self.assertEqual(self.e.counts()['results'], 0)
        self.assertEqual(self.e.counts()['outbox'], 0)
        self.e.close()
        self.e = Engine(self.path)
        current = self.e.dispatch(task)
        handle = self.e.publish(current)
        self.assertEqual(self.e.publish(current), handle)
        self.assertEqual(self.e.counts()['results'], 1)
        self.assertEqual(self.e.counts()['outbox'], 1)

    def test_a05_reflection_atomic_duplicate_and_defer(self):
        source = self.source()
        self.satisfy([source])
        packet = self.e.prepare_reflection()
        self.assertIsNotNone(packet)
        self.assertEqual(self.e.commit_reflection(packet, defer=True), 'deferred')
        self.assertEqual(self.e.counts()['completed_events'], 0)
        with self.assertRaises(RuntimeError):
            self.e.commit_reflection(packet, crash='before_commit')
        self.assertEqual(self.e.counts()['memory'], 0)
        self.assertEqual(self.e.counts()['completed_events'], 0)
        self.assertEqual(self.e.commit_reflection(packet), 'completed')
        self.assertEqual(self.e.commit_reflection(packet), 'completed')
        self.assertEqual(self.e.counts()['supports'], 1)
        self.assertEqual(self.e.counts()['completed_events'], 1)

    def test_a06_scoped_provenance_and_mismatch(self):
        source = self.source()
        self.satisfy([source])
        self.e.pump()
        selected = self.e.select_recall(owner='Ada', scope='work', context={'day': 'morning'})
        delivered = self.e.deliver_recall(selected)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivered[0]['provenance'][0]['source'], source)
        self.assertEqual(delivered[0]['provenance'][0]['revision'], 1)
        self.assertEqual(delivered[0]['support_count'], 1)
        for owner, scope, context in [('Bea', 'work', {'day':'morning'}),
                                       ('Ada', 'home', {'day':'morning'}),
                                       ('Ada', 'work', {'day':'evening'})]:
            self.assertEqual(self.e.deliver_recall(self.e.select_recall(owner=owner, scope=scope, context=context)), [])

    def test_a07_origin_and_episode_independence(self):
        quote = self.source(origin='quote')
        assistant = self.source(speaker='assistant', episode='assistant')
        for source in [quote, assistant]:
            self.satisfy([source])
            self.e.pump()
        self.assertEqual(self.e.counts()['memory'], 0)
        source = self.source()
        for _ in range(2):
            self.satisfy([source]); self.e.pump()
        copy = self.source(origin='copy', parents=[source], episode='copied')
        self.satisfy([copy]); self.e.pump()
        self.assertEqual(self.e.counts()['supports'], 1)
        independent = self.source(episode='independent')
        self.satisfy([independent]); self.e.pump()
        self.assertEqual(self.e.counts()['supports'], 2)

    def test_a08_correction_restriction_transitive_and_unrelated(self):
        source = self.source()
        child = self.source(origin='copy', parents=[source], episode='child')
        self.satisfy([source])
        late = self.e.prepare_reflection()
        child_task, child_handle = self.satisfy([child])
        other = self.task()
        self.e.correct(source, 'use comet note')
        with self.assertRaises(Stale): self.e.commit_reflection(late)
        with self.assertRaises(Stale): self.e.read_artifact(child_handle)
        self.assertEqual(self.e.publish(self.e.dispatch(other)).task_id, other)
        self.satisfy([source]); self.e.pump()
        recall = self.e.deliver_recall(self.e.select_recall(owner='Ada',scope='work',context={'day':'morning'}))
        self.assertEqual([x['value'] for x in recall], ['use comet note'])
        self.e.restrict(source, ('result',))
        self.assertEqual(self.e.deliver_recall(self.e.select_recall(owner='Ada',scope='work',context={'day':'morning'})), [])

    def test_a09_forget_paused_reflection_and_restart_scrubs(self):
        marker = 'fictional-secret-starword'
        source = self.source(value=marker)
        self.satisfy([source])
        paused = self.e.prepare_reflection()
        self.e.forget(source)
        with self.assertRaises(Stale): self.e.commit_reflection(paused)
        with self.assertRaises(Unavailable): self.e.recover(source)
        self.e.close(); self.e = Engine(self.path)
        self.e.pump()
        self.assertEqual(self.e.counts()['memory'], 0)
        db = sqlite3.connect(self.path)
        try:
            dump = '\n'.join(db.iterdump())
        finally: db.close()
        self.assertNotIn(marker, dump)

    def test_a10_recall_and_artifact_admission_after_forget(self):
        source = self.source()
        task, handle = self.satisfy([source]); self.e.pump()
        selected = self.e.select_recall(owner='Ada',scope='work',context={'day':'morning'})
        self.e.forget(source)
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        with self.assertRaises(Stale): self.e.read_artifact(handle)
        self.e.close(); self.e = Engine(self.path)
        with self.assertRaises(Stale): self.e.read_artifact(handle)

    def test_a11_cancel_independent_of_paused_worker(self):
        task = self.task()
        proposal = self.e.dispatch(task)
        ready, release = threading.Event(), threading.Event()
        outcomes = []
        def worker():
            ready.set()
            if not release.wait(5): return
            try: self.e.publish(proposal)
            except Stale: outcomes.append('refused')
        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(ready.wait(2))
            self.e.cancel(task)
            self.assertEqual(self.e.status(task)['state'], 'cancelled')
            with self.assertRaises(Stale): self.e.dispatch(task)
        finally:
            release.set(); thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes, ['refused'])
        self.assertEqual(self.e.counts()['results'], 0)

    def test_a12_startup_expiry_and_outbox_recovery(self):
        source = self.source()
        self.satisfy([source])
        old = self.e.prepare_reflection()
        fence = self.e.fence
        self.e.close(); self.e = Engine(self.path)
        self.assertGreater(self.e.fence, fence)
        with self.assertRaises(Stale): self.e.commit_reflection(old)
        self.e.pump()
        self.assertEqual(self.e.counts()['memory'], 1)
        expired = self.source(episode='expires', expiry=0)
        with self.assertRaises(Stale): self.task([expired])

    def test_a13_bounds_live_denial_and_archive_unavailable(self):
        with self.assertRaises(Invalid): self.source(value='x' * 4097)
        with self.assertRaises(Invalid): self.e.pump(limit=17)
        with self.assertRaises(Invalid): self.e.select_recall(owner='Ada',scope='work',context={},limit=6)
        with self.assertRaises(Unavailable): self.e.authority.require('live-account')
        with self.assertRaises(Unavailable): self.e.recover('anything')
        self.assertEqual(self.e.capabilities()['provider'], 'unavailable')

    def test_receipt_fast_path_requires_original_lineage(self):
        task = self.task()
        proposal = self.e.dispatch(task)
        self.e.publish(proposal)
        for malformed in [dataclasses.replace(proposal, stamp=None),
                          dataclasses.replace(proposal, task_id='wrong-task'),
                          dataclasses.replace(proposal, stamp=dataclasses.replace(proposal.stamp, task_revision=99))]:
            with self.assertRaises(Stale): self.e.publish(malformed)

    def test_artifact_identity_cannot_borrow_another_tasks_stamp(self):
        _,first=self.satisfy()
        _,second=self.satisfy(owner='Bea',scope='home')
        forged=dataclasses.replace(second,stamp=first.stamp)
        with self.assertRaises(Stale):self.e.read_artifact(forged)

    def test_mutable_worker_output_is_snapshotted_before_verification(self):
        import genome.verifier as verifier
        task=self.task();proposal=self.e.dispatch(task)
        expected=dict(proposal.outputs)
        def mutate_after_check(request,deliverables,values,outputs):
            verifier.verify(request,deliverables,values,outputs)
            proposal.outputs['brief']='UNVERIFIED MUTATION'
        with patch('genome.engine.verify',side_effect=mutate_after_check):
            handle=self.e.publish(proposal)
        self.assertEqual(self.e.read_artifact(handle),expected)

    def test_fixture_corpus_is_bounded_and_cancel_still_works(self):
        task = self.task()
        for n in range(128):
            self.source(episode=f'bounded-{n}')
        with self.assertRaises(Invalid): self.source(episode='overflow')
        self.e.cancel(task)
        self.assertEqual(self.e.status(task)['state'], 'cancelled')

    def test_each_stamp_dimension_refused_without_mutation(self):
        source = self.source()
        task = self.task([source])
        proposal = self.e.dispatch(task)
        stamp = proposal.stamp
        variants = [dataclasses.replace(stamp,task_revision=9),
                    dataclasses.replace(stamp,chain_revision=9),
                    dataclasses.replace(stamp,cancel_generation=9),
                    dataclasses.replace(stamp,sources=()),
                    dataclasses.replace(stamp,sources=((source,9,stamp.sources[0][2]),)),
                    dataclasses.replace(stamp,sources=((source,1,('result',)),)),
                    dataclasses.replace(stamp,owner='Bea')]
        for changed in variants:
            with self.assertRaises(Stale): self.e.publish(dataclasses.replace(proposal,stamp=changed))
        self.assertEqual(self.e.counts()['results'],0)
        self.assertEqual(self.e.status(task)['revision'],1)

    def test_actual_owner_death_releases_lock_with_higher_fence(self):
        old_fence = self.e.fence
        self.e.close()
        ready = Path(self.tmp.name) / 'ready.txt'
        child = "from genome.engine import Engine;from pathlib import Path;import sys,time;e=Engine(sys.argv[1]);Path(sys.argv[2]).write_text(str(e.fence));time.sleep(20)"
        process = subprocess.Popen([sys.executable,'-B','-c',child,str(self.path),str(ready)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic()+5
            while not ready.exists() and process.poll() is None and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists(),'child did not acquire ownership')
            acquired = int(ready.read_text())
            self.assertGreater(acquired,old_fence)
            with self.assertRaises(Busy): Engine(self.path)
            process.kill(); process.communicate(timeout=5)
            self.e = Engine(self.path)
            self.assertGreater(self.e.fence,acquired)
        finally:
            if process.poll() is None:
                process.kill(); process.communicate(timeout=5)

    def test_actual_process_crash_satisfaction_and_reflection_rollback(self):
        source = self.source()
        task = self.task([source])
        self.e.close()
        child = "from genome.engine import Engine;import sys;e=Engine(sys.argv[1]);e.publish(e.dispatch(sys.argv[2]),crash='exit_before_commit')"
        crash = subprocess.run([sys.executable,'-B','-c',child,str(self.path),task],capture_output=True,text=True,timeout=10)
        self.assertEqual(crash.returncode,71,crash.stderr)
        self.e = Engine(self.path)
        self.assertEqual(self.e.counts()['results'],0)
        self.assertEqual(self.e.counts()['outbox'],0)
        self.e.publish(self.e.dispatch(task))
        self.e.close()
        child = "from genome.engine import Engine;import sys;e=Engine(sys.argv[1]);e.commit_reflection(e.prepare_reflection(),crash='exit_before_commit')"
        crash = subprocess.run([sys.executable,'-B','-c',child,str(self.path)],capture_output=True,text=True,timeout=10)
        self.assertEqual(crash.returncode,71,crash.stderr)
        self.e = Engine(self.path)
        self.assertEqual(self.e.counts()['memory'],0)
        self.assertEqual(self.e.counts()['completed_events'],0)
        self.e.pump()
        self.assertEqual(self.e.counts()['supports'],1)
        self.assertEqual(self.e.counts()['completed_events'],1)

    def test_schema_rejects_foreign_or_future_database_without_changes(self):
        foreign = Path(self.tmp.name)/'foreign.sqlite'
        db=sqlite3.connect(foreign)
        db.execute('CREATE TABLE existing(value TEXT)');db.execute("INSERT INTO existing VALUES('fictional untouched')");db.commit();db.close()
        digest=hashlib.sha256(foreign.read_bytes()).hexdigest()
        with self.assertRaises(Invalid): Engine(foreign)
        self.assertEqual(hashlib.sha256(foreign.read_bytes()).hexdigest(),digest)
        self.e.close()
        db=sqlite3.connect(self.path);db.execute('PRAGMA user_version=99');db.close()
        digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaises(Invalid): Engine(self.path)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(),digest)

    def test_no_new_claim_completion_and_postcommit_restart_receipt(self):
        task,handle=self.satisfy()
        self.assertEqual(self.e.pump(),['completed'])
        self.assertEqual(self.e.counts()['completed_events'],1)
        self.assertEqual(self.e.counts()['memory'],0)
        self.e.close();self.e=Engine(self.path)
        current=self.e.result_handle(task)
        self.assertEqual(current.operation_id,handle.operation_id)
        self.assertEqual(self.e.read_artifact(current)['brief'],'Fixture brief: fictional orbital garden')
        self.assertEqual(self.e.counts()['outbox'],1)

    def test_correction_and_restriction_after_selection_refuse_admission(self):
        for change in ('correct','restrict'):
            source=self.source(episode=change)
            task,artifact=self.satisfy([source]);self.e.pump()
            selected=self.e.select_recall(owner='Ada',scope='work',context={'day':'morning'})
            if change=='correct':self.e.correct(source,'revised fictional term')
            else:self.e.restrict(source,('result',))
            with self.assertRaises(Stale):self.e.deliver_recall(selected)
            with self.assertRaises(Stale):self.e.read_artifact(artifact)

    def test_expiry_applied_before_startup_retrieval_and_cancel_preserves_done(self):
        source=self.source(expiry=time.time()+.1)
        task,handle=self.satisfy([source]);self.e.pump()
        self.assertEqual(self.e.cancel(task),'already-completed')
        before=self.e.status(task)
        self.e.close();time.sleep(.12);self.e=Engine(self.path)
        db=sqlite3.connect(self.path)
        try:self.assertEqual(db.execute('SELECT valid FROM sources WHERE id=?',(source,)).fetchone()[0],0)
        finally:db.close()
        self.assertEqual(self.e.status(task),before)
        self.assertEqual(self.e.deliver_recall(self.e.select_recall(owner='Ada',scope='work',context={'day':'morning'})),[])

    def test_overlapping_ancestor_child_expiry_is_idempotent(self):
        expiry=time.time()+1000
        parent=self.source(expiry=expiry)
        self.source(parents=[parent],origin='copy',episode='expiry-child',expiry=expiry)
        unrelated=self.task()
        with patch('genome.engine.time.time',return_value=expiry+1):
            self.assertEqual(self.e.status(unrelated)['state'],'requested')
            self.e.close();self.e=Engine(self.path)
            self.assertEqual(self.e.status(unrelated)['state'],'requested')

    def test_source_relationships_are_bounded_metadata_ids(self):
        with self.assertRaises(Invalid):self.source(supersedes='fictional payload pretending to be a link')
        with self.assertRaises(Invalid):self.source(contradiction='x'*4097)

    def test_a14_mini_day_observable_transitions(self):
        from genome.demo import mini_day
        result=mini_day()
        self.assertEqual(result.get('trace'),[
            'requested','verified-result-available','reflection-pending','reflection-completed',
            'duplicate-completed','scoped-recall','context-mismatch','correction-acknowledged',
            'reflection-paused','forget-acknowledged','late-reflection-refused','cancelled','restart-clean'])
        self.assertEqual(result['after_restart']['memory'],0)
        self.assertEqual(result['capabilities']['provider'],'unavailable')

    def test_mini_day_final_summary_does_not_redeliver_forgotten_payload(self):
        from genome.demo import mini_day
        final_summary=json.dumps(mini_day())
        self.assertNotIn('Call my briefing a star note',final_summary)
        self.assertNotIn('Use comet note instead',final_summary)

    def test_cancel_while_actual_fixture_compute_is_paused(self):
        import genome.verifier as verifier
        task=self.task()
        ready,release=threading.Event(),threading.Event()
        outcomes=[]
        def paused_compute(*args):
            ready.set()
            if not release.wait(5):raise AssertionError('compute barrier timed out')
            return verifier.fixture_outputs(*args)
        def worker():
            try:self.e.publish(self.e.dispatch(task))
            except Stale:outcomes.append('refused')
        with patch('genome.engine.fixture_outputs',side_effect=paused_compute):
            thread=threading.Thread(target=worker);thread.start()
            try:
                self.assertTrue(ready.wait(2))
                self.assertEqual(self.e.cancel(task),'cancelled')
                self.assertEqual(self.e.status(task)['state'],'cancelled')
            finally:release.set();thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes,['refused'])

    def test_postcommit_process_exit_keeps_one_receipt_and_one_learning(self):
        source=self.source();task=self.task([source])
        self.e.close()
        child="from genome.engine import Engine;import os,sys;e=Engine(sys.argv[1]);e.publish(e.dispatch(sys.argv[2]));e.pump();os._exit(0)"
        result=subprocess.run([sys.executable,'-B','-c',child,str(self.path),task],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.e=Engine(self.path)
        handle=self.e.result_handle(task)
        self.assertIn('brief',self.e.read_artifact(handle))
        self.assertEqual(self.e.pump(),[])
        self.assertEqual(self.e.counts(),{'outbox':1,'results':1,'supports':1,'memory':1,'completed_events':1})

    def test_duplicate_process_denial_cannot_increment_fence_or_dispatch(self):
        task=self.task()
        before=self.e.status(task),self.e.counts(),self.e.fence
        child="from genome.engine import Engine,Busy;import sys\ntry:\n e=Engine(sys.argv[1]);e.dispatch(sys.argv[2]);sys.exit(9)\nexcept Busy:sys.exit(0)"
        result=subprocess.run([sys.executable,'-B','-c',child,str(self.path),task],capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual((self.e.status(task),self.e.counts(),self.e.fence),before)
        db=sqlite3.connect(self.path)
        try:self.assertEqual(db.execute('SELECT fence FROM meta').fetchone()[0],before[2])
        finally:db.close()


if __name__ == '__main__':
    unittest.main()
