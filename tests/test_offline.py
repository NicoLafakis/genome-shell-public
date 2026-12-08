import tempfile
import unittest
from pathlib import Path
from genome.engine import Engine
from genome.contracts import Invalid, Stale
from genome.offline import FictionalProvider
import sqlite3
import threading
import json
import time
from unittest.mock import patch
from genome.policy import digest
from genome.contracts import Unavailable


class OfflineRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'offline.sqlite'
        self.engine = Engine(self.path, mode='offline')

    def tearDown(self):
        self.engine.close()
        self.tmp.cleanup()

    def test_two_turn_result_and_restart(self):
        source = self.engine.add_source(value='star', owner='Ada', scope='work', episode='one')
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source], context={})
        handle = self.engine.execute_offline(task)
        self.assertEqual(self.engine.read_artifact(handle), {'brief': 'Offline brief: garden | Sources: star'})
        self.engine.close()
        self.engine = Engine(self.path, mode='offline')
        self.assertEqual(self.engine.read_artifact(self.engine.result_handle(task)), {'brief': 'Offline brief: garden | Sources: star'})

    def test_forget_blocks_offline_result(self):
        source = self.engine.add_source(value='star', owner='Ada', scope='work', episode='one')
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source], context={})
        handle = self.engine.execute_offline(task)
        self.engine.forget(source)
        with self.assertRaises(Stale):
            self.engine.read_artifact(handle)

    def test_tool_validation_and_wrong_output(self):
        class BadTool(FictionalProvider):
            def first(self, request, values):
                return {'tool': 'read_sources', 'arguments': {'extra': 1}}
        class BadAnswer(FictionalProvider):
            def second(self, request, result):
                return {'brief': 'wrong'}
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        for provider in (BadTool(), BadAnswer()):
            with self.assertRaises(Invalid):
                self.engine.execute_offline(task, _provider=provider)
        self.assertEqual(self.engine.status(task)['state'], 'requested')

    def test_cancel_during_provider_stops_commit(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        engine = self.engine
        class Cancel(FictionalProvider):
            def first(self, request, values):
                engine.cancel(task)
                return super().first(request, values)
        with self.assertRaises(Stale):
            self.engine.execute_offline(task, _provider=Cancel())
        with self.assertRaises(Stale):
            self.engine.result_handle(task)

    def test_recall_only_forget_scrubs_result_and_request(self):
        source = self.engine.add_source(value='rare secret text', owner='Ada', scope='work', episode='one')
        task = self.engine.request(request='learn', owner='Ada', scope='work', sources=[source])
        self.engine.publish(self.engine.dispatch(task))
        self.engine.pump()
        offline = self.engine.request_offline(request='offline task', owner='Ada', scope='work', context={})
        handle = self.engine.execute_offline(offline)
        self.engine.forget(source)
        with self.assertRaises(Stale):
            self.engine.read_artifact(handle)
        db = sqlite3.connect(self.path)
        self.assertEqual(db.execute('SELECT request FROM tasks WHERE id=?', (offline,)).fetchone()[0], None)
        self.assertEqual(db.execute('SELECT payload FROM results WHERE task_id=?', (offline,)).fetchone()[0], None)
        self.assertNotIn('rare secret text', db.execute('SELECT projection FROM offline_operations WHERE task_id=?', (offline,)).fetchone()[0])
        db.close()
        self.engine.close()
        self.engine = Engine(self.path, mode='offline')
        with self.assertRaises(Stale):
            self.engine.result_handle(offline)

    def test_precommit_crash_rolls_back_then_retries(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        with self.assertRaises(RuntimeError):
            self.engine.execute_offline(task, crash='before_commit')
        with self.assertRaises(Stale):
            self.engine.result_handle(task)
        self.assertEqual(self.engine.status(task)['state'], 'requested')
        self.engine.execute_offline(task)

    def test_source_change_during_provider_refuses_use(self):
        source = self.engine.add_source(value='star', owner='Ada', scope='work', episode='one')
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source], context={})
        engine = self.engine
        class Change(FictionalProvider):
            def first(self, request, values):
                engine.correct(source, 'comet')
                return super().first(request, values)
        with self.assertRaises(Stale):
            self.engine.execute_offline(task, _provider=Change())
        with self.assertRaises(Stale):
            self.engine.result_handle(task)

    def test_v2_database_refused_by_offline_mode_without_mutation(self):
        path = Path(self.tmp.name) / 'fixture.sqlite'
        fixture = Engine(path)
        fixture.close()
        before = path.read_bytes()
        with self.assertRaises(Invalid):
            Engine(path, mode='offline')
        self.assertEqual(before, path.read_bytes())

    def test_malformed_v3_refused_before_fence_mutation(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        self.engine.close()
        db = sqlite3.connect(self.path)
        db.execute("UPDATE offline_operations SET projection='{}' WHERE task_id=?", (task,))
        db.commit()
        db.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid):
            Engine(self.path, mode='offline')
        self.assertEqual(before, self.path.read_bytes())

    def test_competing_identical_proposals_commit_once(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        barrier = threading.Barrier(2)
        class Delayed(FictionalProvider):
            def second(self, request, result):
                barrier.wait(timeout=2)
                return super().second(request, result)
        outcomes = []
        def run():
            try:
                outcomes.append(self.engine.execute_offline(task, _provider=Delayed()))
            except Exception as exc:
                outcomes.append(exc)
        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(3)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(len(outcomes), 2)
        self.assertFalse(any(isinstance(x, Exception) for x in outcomes), outcomes)
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(self.engine.counts()['results'], 1)

    def test_recall_evidence_change_refuses_snapshot(self):
        source = self.engine.add_source(value='star note', owner='Ada', scope='work', episode='one')
        task = self.engine.request(request='learn', owner='Ada', scope='work', sources=[source])
        self.engine.publish(self.engine.dispatch(task))
        self.engine.pump()
        offline = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        self.engine.check_literal(source, expected_value='star note', items=('star',))
        with self.assertRaises(Stale):
            self.engine.execute_offline(offline)

    def test_competing_execution_reconciles_before_tool(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        entered, release = threading.Event(), threading.Event()
        class Delayed(FictionalProvider):
            def first(self, request, values):
                entered.set()
                release.wait(3)
                return super().first(request, values)
        outcomes = []
        def slow():
            try:
                outcomes.append(self.engine.execute_offline(task, _provider=Delayed()))
            except Exception as exc:
                outcomes.append(exc)
        thread = threading.Thread(target=slow)
        thread.start()
        self.assertTrue(entered.wait(2))
        fast = self.engine.execute_offline(task)
        release.set()
        thread.join(3)
        self.assertEqual(outcomes, [fast])

    def test_deadline_after_verification_prevents_commit(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        from genome.offline import verify_offline
        def delayed(*args):
            verify_offline(*args)
            time.sleep(.03)
        with patch('genome.engine.verify_offline', side_effect=delayed):
            with self.assertRaises(Unavailable):
                self.engine.execute_offline(task, deadline_seconds=.01)
        with self.assertRaises(Stale):
            self.engine.result_handle(task)

    def test_tampered_recall_closure_refused_before_forget(self):
        source = self.engine.add_source(value='star', owner='Ada', scope='work', episode='one')
        task = self.engine.request(request='learn', owner='Ada', scope='work', sources=[source])
        self.engine.publish(self.engine.dispatch(task))
        self.engine.pump()
        offline = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        self.engine.execute_offline(offline)
        self.engine.close()
        db = sqlite3.connect(self.path)
        projection = json.loads(db.execute('SELECT projection FROM offline_operations WHERE task_id=?', (offline,)).fetchone()[0])
        projection['claims'][0]['source_ids'] = []
        db.execute('UPDATE offline_operations SET projection=?, projection_digest=? WHERE task_id=?', (json.dumps(projection), digest(projection), offline))
        db.commit()
        db.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid):
            Engine(self.path, mode='offline')
        self.assertEqual(before, self.path.read_bytes())

    def test_recall_invalidation_matrix_after_delivery_and_restart(self):
        for mode in ('correct', 'restrict', 'forget', 'expiry'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, patch('genome.engine.time.time', return_value=1000.) as clock:
                path = Path(directory) / 'state.sqlite'
                engine = Engine(path, mode='offline')
                try:
                    source = engine.add_source(value='star', owner='Ada', scope='work', episode='one', expiry=1010.)
                    initial = engine.request(request='learn', owner='Ada', scope='work', sources=[source])
                    engine.publish(engine.dispatch(initial))
                    engine.pump()
                    task = engine.request_offline(request='garden', owner='Ada', scope='work', context={})
                    handle = engine.execute_offline(task)
                    packet = engine.prepare_reflection()
                    if mode == 'correct':
                        engine.correct(source, 'comet')
                    elif mode == 'restrict':
                        engine.restrict(source, ())
                    elif mode == 'forget':
                        engine.forget(source)
                    else:
                        clock.return_value = 1010.
                    for call in (lambda: engine.read_artifact(handle), lambda: engine.result_handle(task), lambda: engine.commit_reflection(packet)):
                        with self.assertRaises(Stale):
                            call()
                    db = sqlite3.connect(path)
                    self.assertIsNone(db.execute('SELECT payload FROM results WHERE task_id=?', (task,)).fetchone()[0])
                    self.assertIsNone(db.execute('SELECT request FROM tasks WHERE id=?', (task,)).fetchone()[0])
                    db.close()
                    engine.close()
                    engine = Engine(path, mode='offline')
                    with self.assertRaises(Stale):
                        engine.result_handle(task)
                finally:
                    engine.close()

    def test_unrelated_source_forget_does_not_block_task(self):
        source = self.engine.add_source(value='star', owner='Ada', scope='work', episode='one')
        other = self.engine.add_source(value='moon', owner='Ada', scope='other', episode='two')
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source], context={})
        self.engine.forget(other)
        handle = self.engine.execute_offline(task)
        self.assertIn('star', self.engine.read_artifact(handle)['brief'])

    def test_alternative_support_change_rejects_old_snapshot(self):
        one = self.engine.add_source(value='star', owner='Ada', scope='work', episode='one')
        two = self.engine.add_source(value='star', owner='Ada', scope='work', episode='two')
        for source in (one, two):
            task = self.engine.request(request='learn', owner='Ada', scope='work', sources=[source])
            self.engine.publish(self.engine.dispatch(task))
            self.engine.pump()
        offline = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        self.engine.forget(one)
        with self.assertRaises(Stale):
            self.engine.execute_offline(offline)
        fresh = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        self.assertIn('star', self.engine.read_artifact(self.engine.execute_offline(fresh))['brief'])

    def test_oversized_result_fails_without_satisfaction(self):
        source = self.engine.add_source(value='x' * 4096, owner='Ada', scope='work', episode='one')
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source], context={})
        with self.assertRaises(Invalid):
            self.engine.execute_offline(task)
        self.assertEqual(self.engine.status(task)['state'], 'requested')

    def test_forged_offline_receipt_refused_on_restart(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        self.engine.execute_offline(task)
        self.engine.close()
        db = sqlite3.connect(self.path)
        receipt = json.loads(db.execute('SELECT evidence FROM results WHERE task_id=?', (task,)).fetchone()[0])
        receipt['verifier'] = 'forged'
        db.execute('UPDATE results SET evidence=? WHERE task_id=?', (json.dumps(receipt), task))
        db.commit()
        db.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid):
            Engine(self.path, mode='offline')
        self.assertEqual(before, self.path.read_bytes())

    def test_competing_completion_does_not_accept_bad_tool_arguments(self):
        task = self.engine.request_offline(request='garden', owner='Ada', scope='work', context={})
        entered, release = threading.Event(), threading.Event()
        class BadDelayed(FictionalProvider):
            def first(self, request, values):
                entered.set()
                release.wait(3)
                return {'tool': 'read_sources', 'arguments': {'unexpected': 1}}
        outcomes = []
        def slow():
            try:
                outcomes.append(self.engine.execute_offline(task, _provider=BadDelayed()))
            except Exception as exc:
                outcomes.append(exc)
        thread = threading.Thread(target=slow)
        thread.start()
        self.assertTrue(entered.wait(2))
        self.engine.execute_offline(task)
        release.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(outcomes), 1)
        self.assertIsInstance(outcomes[0], Invalid)

    def test_default_engine_refuses_offline_database(self):
        self.engine.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid):
            Engine(self.path)
        self.assertEqual(before, self.path.read_bytes())
