"""J must preserve exact reports/errors while exercising its real optimized path."""
from contextlib import closing
from dataclasses import asdict
import json
import inspect
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from genome.engine import Engine, encode
from genome.contracts import Invalid, QuerySpec, Stale
from recall_context_fixture import NOW, learn, records


class RecallContext(unittest.TestCase):
    def setUp(self):
        self.clock = patch('genome.engine.time.time', return_value=NOW)
        self.clock.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.e = Engine(Path(self.tmp.name) / 'fictional.sqlite', mode='subject-aware')

    def tearDown(self):
        self.e.close(); self.tmp.cleanup(); self.clock.stop()

    def select(self, text='tea', limit=5):
        return self.e.select_relevant_recall(owner='Ada', scope='work', context={}, query=QuerySpec(text), limit=limit)

    def test_exact_frozen_reports_packet_and_delivery(self):
        expected = json.loads((Path(__file__).parent / 'fixtures' / 'recall_context.json').read_text())
        self.assertEqual(records(), expected)

    def test_native_stock_clock_mock_path_defers_only_selected_reports(self):
        sources = []
        for i in range(128):
            sources.append(self.e.add_subject_source(value='tea ' + str(i), owner='Ada', scope='work', episode=str(i),
                subject='Ada', speaker='Ada', origin='direct', quote_speaker=None))
        for i in range(0, 128, 16):
            task = self.e.request(request='fictional', owner='Ada', scope='work', sources=sources[i:i + 16])
            self.e.publish(self.e.dispatch(task)); self.e.pump()
        report_code = Engine._source_report.__code__
        support_code = Engine._valid_supports.__code__
        from genome._review_bindings import freeze
        freeze_code = freeze.__code__
        counts = {'report': 0, 'support': 0, 'freeze': 0}
        def profile(frame, event, unused):
            if event == 'call':
                if frame.f_code is report_code: counts['report'] += 1
                if frame.f_code is support_code: counts['support'] += 1
                if frame.f_code is freeze_code: counts['freeze'] += 1
        before = sys.getprofile()
        try:
            sys.setprofile(profile)
            packet = self.select()
        finally:
            sys.setprofile(before)
        self.assertEqual(len(packet.entries), 5)
        self.assertEqual(counts, {'report': 5, 'support': 128, 'freeze': 0})
        try:
            sys.setprofile(profile)
            delivered = self.e.deliver_relevant_recall(packet)
        finally:
            sys.setprofile(before)
        self.assertEqual(len(delivered), 5)
        self.assertEqual(counts, {'report': 15, 'support': 261, 'freeze': 0})
        self.assertTrue(all(type(support[4]) is str for _, supports, _ in packet.entries for support in supports))

    def test_missing_assertion_keys_in_zero_match_source_stay_eager(self):
        source = learn(self.e, 'unrelated source', 'missing')
        with closing(sqlite3.connect(self.e.path)) as db:
            evidence = json.loads(db.execute('SELECT evidence FROM sources WHERE id=?', (source,)).fetchone()[0])
            evidence['assertions'] = {}
            db.execute('UPDATE sources SET evidence=? WHERE id=?', (encode(evidence), source)); db.commit()
        with self.assertRaises(KeyError) as error:
            self.select('tea')
        self.assertEqual(str(error.exception), "'grounding'")

    def test_self_parent_zero_match_source_stays_eager(self):
        source = learn(self.e, 'unrelated cycle', 'cycle')
        with closing(sqlite3.connect(self.e.path)) as db:
            db.execute('UPDATE sources SET parents=? WHERE id=?',
                       (encode([(source, 1, ['recall', 'reflect', 'result'])]), source)); db.commit()
        with self.assertRaises(RecursionError):
            self.select('tea')

    def test_unknown_report_override_is_cold_before_scoring(self):
        learn(self.e, 'unrelated source', 'override')
        with patch.object(self.e, '_source_report', side_effect=RuntimeError('fictional report error')):
            with self.assertRaisesRegex(RuntimeError, 'fictional report error'):
                self.select('tea')

    def test_private_context_abort_cannot_be_swallowed_as_source_stale(self):
        from genome.recall_context import RecallContextChanged
        self.assertFalse(issubclass(RecallContextChanged, Stale))
        self.assertTrue(issubclass(RecallContextChanged, RuntimeError))

    def test_barrier_malformed_freshness_decodes_before_expand_clock(self):
        import test_recall_context_cases as cases
        with cases.fictional() as engine:
            source = cases.learn(engine)
            events = []
            def clock():
                frame = inspect.currentframe().f_back
                while frame is not None:
                    if frame.f_globals.get('__name__') == 'genome.engine':
                        events.append(frame.f_code.co_name)
                        break
                    frame = frame.f_back
                return NOW
            with patch('genome.engine.time.time', side_effect=clock):
                outcome = cases.barrier(engine, source, lambda db, sid:
                    db.execute('UPDATE sources SET freshness=? WHERE id=?', ('not-json', sid)))
            self.assertEqual(outcome['status'], 'raised')
            self.assertEqual(outcome['causes'][0]['type'], 'json.decoder.JSONDecodeError')
            self.assertEqual(events, ['_validate_metadata', '_expire'])

    def test_final_context_items_callback_cannot_change_policy_after_guard(self):
        from genome.policy import WINDOWS
        learn(self.e, 'tea', 'late-callback')
        original = dict(WINDOWS)
        class Context(dict):
            mutations = 0
            def items(self):
                frame = inspect.currentframe().f_back
                if frame.f_code.co_name == 'select_relevant_recall':
                    WINDOWS['stable'] -= 1
                    self.mutations += 1
                return super().items()
        context = Context()
        try:
            with self.assertRaises(Stale):
                self.e.select_relevant_recall(owner='Ada', scope='work', context=context, query=QuerySpec('tea'))
            self.assertEqual(context.mutations, 1)
        finally:
            WINDOWS.clear(); WINDOWS.update(original)
