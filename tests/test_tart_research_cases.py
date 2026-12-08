"""Research probes of fictional Genome-Shell state, not live-provider tests.

Expected failures document unsupported contracts. The owner/speaker and origin
labels are supplied by the caller; they are not a semantic attribution model.
"""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from genome.contracts import Invalid, Stale
from genome.engine import Engine
from genome.offline import FictionalProvider


class InterruptedInvocationResearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'fictional.sqlite'
        self.engine = Engine(self.path, mode='offline')
        self.task = self.engine.request_offline(request='garden', owner='Ada', scope='work')

    def tearDown(self):
        self.engine.close()
        self.tmp.cleanup()

    def test_partial_invocations_never_call_fixture_tool_or_commit(self):
        for partial in ({'tool': 'read_sources'},
                        {'tool': 'read_sources', 'arguments': '{'},
                        {'tool': 'read_sources', 'arguments': {'partial': 1}}):
            class Partial(FictionalProvider):
                def first(self, request, values):
                    return partial
            with self.subTest(partial=partial), patch('genome.engine.read_sources') as tool:
                with self.assertRaises(Invalid):
                    self.engine.execute_offline(self.task, _provider=Partial())
                tool.assert_not_called()
                self.assertEqual(self.engine.status(self.task)['state'], 'requested')
                self.assertEqual(self.engine.counts()['results'], 0)
                self.assertEqual(self.engine.counts()['outbox'], 0)
                with self.assertRaises(Stale):
                    self.engine.result_handle(self.task)

    def test_interruption_before_invocation_does_not_dispatch_or_commit(self):
        class Interrupted(FictionalProvider):
            def first(self, request, values):
                raise RuntimeError('fictional interrupted stream')
        with patch('genome.engine.read_sources') as tool:
            with self.assertRaisesRegex(RuntimeError, 'interrupted stream'):
                self.engine.execute_offline(self.task, _provider=Interrupted())
            tool.assert_not_called()
        self.assertEqual(self.engine.status(self.task)['state'], 'requested')
        self.assertEqual(self.engine.counts()['results'], 0)
        self.assertEqual(self.engine.counts()['outbox'], 0)
        with self.assertRaises(Stale):
            self.engine.result_handle(self.task)

    def test_truncated_or_interrupted_final_does_not_commit(self):
        class Truncated(FictionalProvider):
            def second(self, request, result):
                return {}
        class InterruptedFinal(FictionalProvider):
            def second(self, request, result):
                raise RuntimeError('fictional interrupted final')
        for provider, error in ((Truncated(), Invalid), (InterruptedFinal(), RuntimeError)):
            with self.subTest(provider=type(provider).__name__):
                with self.assertRaises(error):
                    self.engine.execute_offline(self.task, _provider=provider)
                self.assertEqual(self.engine.status(self.task)['state'], 'requested')
                self.assertEqual(self.engine.counts()['results'], 0)
                self.assertEqual(self.engine.counts()['outbox'], 0)
                with self.assertRaises(Stale):
                    self.engine.result_handle(self.task)
    def test_partial_attempt_currently_adds_no_audit_record(self):
        class Partial(FictionalProvider):
            def first(self, request, values):
                return {'tool': 'read_sources'}
        def audit_rows():
            db = sqlite3.connect(self.path)
            try:
                return db.execute('SELECT kind, entity, revision, status FROM audit ORDER BY rowid').fetchall()
            finally:
                db.close()
        before = audit_rows()
        with self.assertRaises(Invalid):
            self.engine.execute_offline(self.task, _provider=Partial())
        self.assertEqual(audit_rows(), before)

    @unittest.skip('No incomplete-attempt trace/evidence contract exists in this prototype')
    def test_wanted_incomplete_attempt_is_persisted_as_evidence(self):
        pass
    @unittest.skip('No event stream or terminal-event scoring interface exists in this prototype')
    def test_duplicate_and_missing_terminal_event_scoring(self):
        pass


class SubjectAttributionResearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'fictional.sqlite'
        self.engine = Engine(self.path)

    def tearDown(self):
        self.engine.close()
        self.tmp.cleanup()

    def learn(self, sources):
        task = self.engine.request(request='learn', owner='Ada', scope='work', sources=sources)
        self.engine.publish(self.engine.dispatch(task))
        self.engine.pump()

    def values(self):
        return [x['value'] for x in self.engine.deliver_recall(
            self.engine.select_recall(owner='Ada', scope='work', context={}))]

    def restart(self):
        self.engine.close()
        self.engine = Engine(self.path)

    def test_explicit_speaker_and_quote_labels_and_correction_survive_reload(self):
        owner = self.engine.add_source(value='I prefer tea', owner='Ada', scope='work', episode='owner')
        colleague = self.engine.add_source(value='I prefer coffee', owner='Ada', scope='work',
                                            episode='colleague', speaker='Bea')
        quote = self.engine.add_source(value='I prefer juice', owner='Ada', scope='work',
                                        episode='quote', origin='quote')
        self.learn([owner, colleague, quote])
        self.assertEqual(self.values(), ['I prefer tea'])
        self.restart()
        self.assertEqual(self.values(), ['I prefer tea'])
        selected = self.engine.select_recall(owner='Ada', scope='work', context={})
        self.engine.correct(owner, 'I prefer water')
        with self.assertRaises(Stale):
            self.engine.deliver_recall(selected)
        self.assertEqual(self.values(), [])
        self.learn([owner])
        self.restart()
        self.assertEqual(self.values(), ['I prefer water'])

    def test_unstructured_third_person_is_admitted_under_default_labels(self):
        # Characterization of the gap, not a successful attribution test.
        source = self.engine.add_source(value='My colleague Bea prefers coffee', owner='Ada',
                                        scope='work', episode='owner-utterance')
        self.learn([source])
        self.restart()
        self.assertEqual(self.values(), ['My colleague Bea prefers coffee'])

    @unittest.expectedFailure
    def test_wanted_owner_quoting_colleague_is_not_owner_preference(self):
        source = self.engine.add_source(value='Bea said, "I prefer coffee"', owner='Ada',
                                        scope='work', episode='owner-quote')
        self.learn([source])
        self.restart()
        self.assertEqual(self.values(), [])
    @unittest.expectedFailure
    def test_wanted_owner_utterance_about_colleague_is_not_owner_preference(self):
        source = self.engine.add_source(value='My colleague Bea prefers coffee', owner='Ada',
                                        scope='work', episode='owner-utterance')
        self.learn([source])
        self.restart()
        self.assertEqual(self.values(), [])