"""Transaction-local raw row lookups must preserve the full admission algorithm."""
from contextlib import closing
import json
import copy
import sqlite3
import unittest
from unittest.mock import patch
import test_relevant_recall as base
from genome.recall_view import ScopedRecallRows
from genome.engine import Engine, encode


class RecallView(unittest.TestCase):
    setUp = base.RelevantRecall.setUp
    tearDown = base.RelevantRecall.tearDown
    learn = base.RelevantRecall.learn
    select = base.RelevantRecall.select

    def compare(self):
        with self.e._transaction() as db:
            rows = db.execute("SELECT * FROM memory WHERE valid=1 AND owner='Ada' AND scope='work' ORDER BY id").fetchall()
            view = ScopedRecallRows(db, 'Ada', 'work', rows)
            for row in rows:
                self.assertEqual(self.e._valid_supports(db, row['id'], 'Ada', 'work'),
                                 self.e._valid_supports(view, row['id'], 'Ada', 'work'))

    def test_exact_support_reports_permissions_revisions_and_alternatives(self):
        first = self.learn('tea', episode='first')
        self.learn('tea', episode='second')
        self.learn('coffee', scope='private')
        self.compare()
        self.e.restrict(first, ('result',))
        self.compare()

    def test_no_clock_or_source_report_cache_across_expiry_or_calls(self):
        import time
        observed = time.time()
        self.learn('tea', observed_at=observed, volatility='volatile')
        self.compare()
        with patch('genome.engine.time.time', return_value=observed + 900):
            self.compare()
            self.assertEqual(self.e.deliver_relevant_recall(self.select('tea')), [])

    def test_literal_checks_caller_assertions_and_complete_packets_match(self):
        first = self.learn('tea', episode='first', evidence={'grounding': 'source-supported', 'owner_acceptance': 'accepted'})
        self.learn('tea', episode='second')
        self.e.check_literal(first, expected_value='tea', items=('tea',))
        self.compare()
        packet = self.select('tea')
        delivered = self.e.deliver_relevant_recall(packet)
        with patch('genome.engine.ScopedRecallRows', side_effect=lambda db, owner, scope, rows: db):
            self.assertEqual(packet, self.select('tea'))
            self.assertEqual(delivered, self.e.deliver_relevant_recall(packet))

    def test_denied_foreign_parent_revision_and_corruption_equivalence(self):
        from genome.contracts import Invalid
        first = self.learn('tea')
        foreign = self.learn('foreign tea', scope='private')
        with self.e._transaction() as db:
            rows = db.execute("SELECT * FROM memory WHERE valid=1 AND owner='Ada' AND scope='work' ORDER BY id").fetchall()
            claim = rows[0]['id']
            source = dict(db.execute('SELECT * FROM sources WHERE id=?', (first,)).fetchone())
            for field, value in (
                ('revision', source['revision'] + 1),
                ('uses', encode(['result'])),
                ('parents', encode([(foreign, 1, ['recall', 'reflect', 'result'])])),
            ):
                with self.subTest(field=field):
                    db.execute('UPDATE sources SET ' + field + '=? WHERE id=?', (value, first))
                    view = ScopedRecallRows(db, 'Ada', 'work', rows)
                    self.assertEqual(self.e._valid_supports(db, claim, 'Ada', 'work'), ())
                    self.assertEqual(self.e._valid_supports(view, claim, 'Ada', 'work'), ())
                    db.execute('UPDATE sources SET ' + field + '=? WHERE id=?', (source[field], first))
            refs = db.execute('SELECT refs FROM supports WHERE source_id=?', (first,)).fetchone()[0]
            db.execute('UPDATE supports SET refs=? WHERE source_id=?', ('not-json', first))
            view = ScopedRecallRows(db, 'Ada', 'work', rows)
            for reader in (db, view):
                with self.assertRaises(Invalid):
                    self.e._valid_supports(reader, claim, 'Ada', 'work')
            db.execute('UPDATE supports SET refs=? WHERE source_id=?', (refs, first))

    def test_clock_checks_are_not_reused_or_removed(self):
        import time
        first = self.learn('tea')
        with self.e._transaction() as db:
            rows = db.execute("SELECT * FROM memory WHERE valid=1 AND owner='Ada' AND scope='work'").fetchall()
            view = ScopedRecallRows(db, 'Ada', 'work', rows)
            now = time.time()
            with patch('genome.engine.time.time', return_value=now) as clock:
                expected = self.e._valid_supports(db, rows[0]['id'], 'Ada', 'work')
                calls = clock.call_count
                clock.reset_mock()
                self.assertEqual(self.e._valid_supports(view, rows[0]['id'], 'Ada', 'work'), expected)
                self.assertEqual(clock.call_count, calls)
            self.assertEqual(self.e._expand(db, [first], 'Ada', 'work', 'recall'),
                             self.e._expand(view, [first], 'Ada', 'work', 'recall'))
            self.assertEqual(self.e._source_report(db, first), self.e._source_report(view, first))

    def test_json_memo_caches_only_successful_exact_raw_strings(self):
        with self.e._transaction() as db:
            view = ScopedRecallRows(db, 'Ada', 'work', [])
            original = json.loads
            with patch('genome.recall_view.json.loads', wraps=original) as decode:
                self.assertEqual(view.loads('{"a":1}'), {'a': 1})
                self.assertEqual(view.loads('{"a":1}'), {'a': 1})
                self.assertEqual(decode.call_count, 1)
                self.assertEqual(view.loads('{ "a": 1 }'), {'a': 1})
                self.assertEqual(decode.call_count, 2)
                for _ in range(2):
                    with self.assertRaises(json.JSONDecodeError):
                        view.loads('not-json')
                self.assertEqual(decode.call_count, 4)

    def test_memo_does_not_cache_validation_or_mutate_decoded_inputs(self):
        from genome.contracts import Invalid
        source = self.learn('tea', evidence={'grounding': 'source-supported'})
        self.e.check_literal(source, expected_value='tea', items=('tea',))
        with self.e._transaction() as db:
            rows = db.execute("SELECT * FROM memory WHERE valid=1 AND owner='Ada' AND scope='work'").fetchall()
            view = ScopedRecallRows(db, 'Ada', 'work', rows)
            expected = self.e._valid_supports(db, rows[0]['id'], 'Ada', 'work')
            self.assertEqual(self.e._valid_supports(view, rows[0]['id'], 'Ada', 'work'), expected)
            before = copy.deepcopy(view._decoded)
            self.assertEqual(self.e._valid_supports(view, rows[0]['id'], 'Ada', 'work'), expected)
            self.assertEqual(view._decoded, before)
            with self.assertRaises(Invalid) as reference:
                self.e._decode_refs('[1]')
            for _ in range(2):
                with self.assertRaises(Invalid) as actual:
                    self.e._decode_refs('[1]', _loads=view.loads)
                self.assertEqual(str(actual.exception), str(reference.exception))

    def test_decoded_state_never_reaches_engine_packet_or_future_delivery(self):
        self.learn('tea', evidence={'grounding': 'source-supported'})
        fields = set(vars(self.e))
        packet = self.select('tea')
        delivered = self.e.deliver_relevant_recall(packet)
        delivered[0]['provenance'][0]['evidence']['assertions']['grounding'] = 'mutated caller copy'
        delivered[0]['retrieval']['reason']['unique_token_matches'] = -1
        fresh = self.e.deliver_relevant_recall(packet)
        self.assertEqual(fresh[0]['retrieval']['reason']['unique_token_matches'], 1)
        self.assertEqual(fresh[0]['provenance'][0]['evidence']['assertions']['grounding'], 'source-supported')
        self.assertEqual(set(vars(self.e)), fields)
        self.assertNotIn('_decoded', vars(packet))

    def test_context_conditions_are_checked_on_every_row_and_call(self):
        self.learn('tea', conditions={'place': 'office'})
        self.learn('coffee', conditions={'place': 'office'})
        class Context(dict):
            calls = 0
            def get(self, *args):
                self.calls += 1
                return super().get(*args)
        from genome.contracts import QuerySpec
        context = Context(place='office')
        first = self.e.select_relevant_recall(owner='Ada', scope='work', context=context, query=QuerySpec('tea coffee'))
        self.assertEqual(context.calls, 2)
        self.assertEqual(len(first.entries), 2)
        context['place'] = 'elsewhere'
        second = self.e.select_relevant_recall(owner='Ada', scope='work', context=context, query=QuerySpec('tea coffee'))
        self.assertEqual(context.calls, 4)
        self.assertEqual(second.entries, ())

    def test_legacy_and_offline_paths_do_not_construct_view(self):
        from pathlib import Path
        self.learn('tea')
        with patch('genome.engine.ScopedRecallRows', side_effect=AssertionError('legacy built optional view')):
            self.assertEqual(len(self.e.deliver_recall(self.e.select_recall(owner='Ada', scope='work', context={}))), 1)
            with Engine(Path(self.tmp.name) / 'offline.sqlite', mode='offline') as offline:
                self.assertEqual(offline.deliver_recall(offline.select_recall(owner='Ada', scope='work', context={})), [])

    def test_view_is_rebuilt_after_correction_forgetting_and_restart(self):
        from genome.contracts import Stale
        first = self.learn('tea')
        old = self.select('tea')
        self.e.correct(first, 'water')
        self.assertEqual(self.select('tea').entries, ())
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(old)
        second = self.learn('tea', episode='new')
        self.assertEqual(len(self.select('tea').entries), 1)
        self.e.forget(second)
        self.assertEqual(self.select('tea').entries, ())
        path = self.e.path
        self.e.close(); self.e = Engine(path, mode='subject-aware')
        self.assertEqual(self.select('tea').entries, ())

    def test_row_lookup_has_no_database_fallback_and_keeps_invalid_rows(self):
        source = self.learn('tea')
        hidden = self.learn('secret', scope='private')
        self.e.forget(source)
        class ReadGate:
            blocked = False
            def __init__(self, db):
                self.db = db
            def execute(self, *args):
                if self.blocked:
                    raise AssertionError('late SQL or outside-scope fallback')
                return self.db.execute(*args)
        with self.e._transaction() as db:
            gate = ReadGate(db)
            rows = db.execute("SELECT * FROM memory WHERE owner='Ada' AND scope='work'").fetchall()
            view = ScopedRecallRows(gate, 'Ada', 'work', rows)
            gate.blocked = True
            self.assertEqual(view.execute('SELECT * FROM sources WHERE id=?', (source,)).fetchone()['valid'], 0)
            self.assertIsNone(view.execute('SELECT * FROM sources WHERE id=?', (hidden,)).fetchone())
            self.assertIsNone(view.execute('SELECT revision FROM sources WHERE id=?', (hidden,)).fetchone())
            for row in rows:
                self.assertEqual(self.e._valid_supports(view, row['id'], 'Ada', 'work'), ())

    def test_missing_parent_and_condition_exclusion_do_not_gain_support(self):
        source = self.learn('tea')
        self.learn('secret conditional', conditions={'place': 'elsewhere'})
        with closing(sqlite3.connect(self.e.path)) as db:
            original = db.execute('SELECT parents FROM sources WHERE id=?', (source,)).fetchone()[0]
            db.execute('UPDATE sources SET parents=? WHERE id=?', (encode([('x' * 32, 1, ['recall', 'reflect', 'result'])]), source))
            db.commit()
        try:
            self.compare()
            with patch('genome.engine.score', side_effect=AssertionError('ineligible value scored')):
                self.assertEqual(self.select('tea').entries, ())
        finally:
            with closing(sqlite3.connect(self.e.path)) as db:
                db.execute('UPDATE sources SET parents=? WHERE id=?', (original, source)); db.commit()
