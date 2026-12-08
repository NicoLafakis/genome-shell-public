"""Additional R1 safety acceptance, fictional state only."""
from contextlib import closing
from dataclasses import replace
import json
import sqlite3
import time
import hashlib
from pathlib import Path
from unittest.mock import patch
import unittest
import test_relevant_recall as base
from genome.contracts import QuerySpec, Invalid, Stale, Unavailable
from genome.engine import Engine


class RelevantAcceptance(unittest.TestCase):
    setUp = base.RelevantRecall.setUp
    tearDown = base.RelevantRecall.tearDown
    learn = base.RelevantRecall.learn
    select = base.RelevantRecall.select

    def test_R01_exact_frozen_legacy_modes(self):
        from legacy_recall_fixture import legacy_outputs
        expected = json.loads((Path(__file__).parent / 'fixtures' / 'legacy_recall.json').read_text(encoding='utf-8-sig'))
        actual = json.loads(json.dumps(legacy_outputs()))
        self.assertEqual(actual, expected)
        selected_expected = json.loads((Path(__file__).parent / 'fixtures' / 'legacy_recall_selected.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(json.loads(json.dumps(legacy_outputs(selected_failure=True))), selected_expected)
        self.assertTrue(all(item['after_forget'][0] == 'Stale' for item in selected_expected.values()))
        from legacy_recall_fixture import negative_admission_outputs
        admission_expected = json.loads((Path(__file__).parent / 'fixtures' / 'legacy_recall_admission.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(negative_admission_outputs(), admission_expected)
        for mode in ('fixture', 'offline'):
            with Engine(Path(self.tmp.name) / (mode + '.sqlite'), mode=mode) as engine:
                with self.assertRaises(Unavailable):
                    engine.select_relevant_recall(owner='Ada', scope='work', context={}, query=QuerySpec('tea'))

    def test_R02_older_low_priority_claim_wins_without_refresh(self):
        from genome.engine import encode
        values = ['fictional item' + str(i) for i in range(8)]
        values.sort(key=lambda v: hashlib.sha256(encode(('Ada', 'work', 'preference', v, '{}', 'current')).encode()).hexdigest())
        old = time.time() - 100
        self.learn(values[-1], observed_at=old)
        for value in values[:-1]:
            self.learn(value)
        packet = self.select(values[-1])
        item = self.e.deliver_relevant_recall(packet)[0]
        self.assertEqual(item['value'], values[-1])
        self.assertEqual(item['freshness']['alternatives'][0]['observed_at'], old)
        legacy = self.e.deliver_recall(self.e.select_recall(owner='Ada', scope='work', context={}))
        self.assertNotIn(values[-1], [x['value'] for x in legacy])

    def test_R05_all_128_rows_scored_without_persistence(self):
        sources = []
        for i in range(128):
            sources.append(self.e.add_subject_source(value='term' + str(i), owner='Ada', scope='work',
                           episode='episode' + str(i), subject='Ada', speaker='Ada', origin='direct', quote_speaker=None))
        for i in range(0, 128, 16):
            task = self.e.request(request='fictional', owner='Ada', scope='work', sources=sources[i:i + 16])
            self.e.publish(self.e.dispatch(task)); self.e.pump()
        before = self.e.path.read_bytes()
        with patch.object(self.e, '_valid_supports', wraps=self.e._valid_supports) as supports:
            packet = self.select('term127')
            self.assertEqual(supports.call_count, 128)
        self.assertEqual([x['value'] for x in self.e.deliver_relevant_recall(packet)], ['term127'])
        self.assertEqual(self.e.deliver_relevant_recall(self.select('absent')), [])
        self.assertEqual(before, self.e.path.read_bytes())

    def test_R10_corrupt_optional_snapshot_fails_closed(self):
        self.learn('tea')
        packet = self.select('tea')
        with patch.object(self.e, '_relevant_entries', side_effect=Invalid('Invalid optional view')):
            with self.assertRaises(Invalid):
                self.e.deliver_relevant_recall(packet)
        self.assertEqual([x['value'] for x in self.e.deliver_recall(self.e.select_recall(owner='Ada', scope='work', context={}))], ['tea'])

    def test_R10_stored_support_corruption_fails_closed_and_other_scope_unchanged(self):
        source = self.learn('tea corrupt')
        self.learn('unaffected tea', scope='private')
        unaffected = self.e.select_recall(owner='Ada', scope='private', context={})
        before = self.e.deliver_recall(unaffected)
        with closing(sqlite3.connect(self.e.path)) as db:
            original = db.execute('SELECT refs FROM supports WHERE source_id=?', (source,)).fetchone()[0]
            db.execute('UPDATE supports SET refs=? WHERE source_id=?', ('not-json', source)); db.commit()
        try:
            with self.assertRaises(Invalid):
                self.select('tea')
            # Metadata corruption is globally refused by the existing engine,
            # including legacy calls; no optional recall fallback bypasses it.
            with self.assertRaises(Invalid):
                self.e.deliver_recall(unaffected)
        finally:
            with closing(sqlite3.connect(self.e.path)) as db:
                db.execute('UPDATE supports SET refs=? WHERE source_id=?', (original, source)); db.commit()
        self.assertEqual(self.e.deliver_recall(unaffected), before)

    def test_R04_malformed_support_encoding_and_impossible_score_before_transaction(self):
        self.learn('tea')
        packet = self.select('tea')
        claim, supports, score = packet.entries[0]
        support = supports[0]
        bad_entries = [(claim, supports, 69), ('x', supports, score)]
        for index, value in ((0, ''), (2, ''), (3, 'not-json'), (4, 'not-json'), (5, '')):
            fields = list(support); fields[index] = value
            bad_entries.append((claim, (tuple(fields),), score))
        with patch.object(self.e, '_transaction', side_effect=AssertionError('transaction')):
            for entry in bad_entries:
                with self.subTest(entry=entry[0]), self.assertRaises(Invalid):
                    self.e.deliver_relevant_recall(replace(packet, entries=(entry,)))
    def test_R04_all_invalid_shapes_leave_database_bytes_unchanged(self):
        before = self.e.path.read_bytes()
        with patch.object(self.e, '_transaction', side_effect=AssertionError('transaction')):
            for text in (None, True, 42, [], '\ufdfa' * 4096, 'a ' * 65):
                with self.subTest(text=type(text)), self.assertRaises(Invalid):
                    self.select(text)
            for policy in (None, True, 'unknown'):
                with self.assertRaises(Invalid):
                    self.e.select_relevant_recall(owner='Ada', scope='work', context={}, query=QuerySpec('tea', policy))
            with self.assertRaises(Invalid):
                QuerySpec('tea', caller_weights={})
        self.assertEqual(before, self.e.path.read_bytes())

    def test_R06_conditions_denial_and_distractor_changes_are_invisible(self):
        self.learn('tea', conditions={'place': 'office'})
        denied = self.learn('tea denied', uses=('result', 'reflect'))
        hidden = self.learn('tea hidden', scope='private')
        self.learn('tea owner', owner='Bea', subject='Bea', speaker='Bea')
        self.assertEqual(self.e.deliver_relevant_recall(self.select('tea')), [])
        def admitted():
            return self.e.select_relevant_recall(owner='Ada', scope='work', context={'place': 'office'}, query=QuerySpec('tea'))
        packet = admitted()
        self.e.correct(hidden, 'changed private secret')
        self.e.correct(denied, 'changed denied secret')
        self.assertEqual(packet, admitted())
        result = self.e.deliver_relevant_recall(packet)
        self.assertEqual([x['value'] for x in result], ['tea'])
        self.assertNotIn('secret', json.dumps(result))

    def test_R07_quoted_reported_unstructured_and_model_are_not_admitted(self):
        self.learn('tea direct')
        self.learn('tea quoted', origin='quote', quote_speaker='Bea', subject='Bea')
        self.learn('tea reported', origin='reported')
        raw = self.e.add_source(value='tea unstructured', owner='Ada', scope='work', episode='raw')
        task = self.e.request(request='fictional', owner='Ada', scope='work', sources=[raw])
        self.e.publish(self.e.dispatch(task)); self.e.pump()
        model = self.e.add_source(value='tea model', owner='Ada', scope='work', episode='model', origin='model')
        task = self.e.request(request='fictional', owner='Ada', scope='work', sources=[model])
        self.e.publish(self.e.dispatch(task)); self.e.pump()
        self.assertEqual([x['value'] for x in self.e.deliver_relevant_recall(self.select('tea'))], ['tea direct'])

    def test_R06_freshness_boundary_is_not_refreshed_by_retrieval(self):
        observed = time.time()
        self.learn('tea volatile', observed_at=observed, volatility='volatile')
        packet = self.select('tea')
        with patch('genome.engine.time.time', return_value=observed + 900):
            with self.assertRaises(Stale):
                self.e.deliver_relevant_recall(packet)
            self.assertEqual(self.e.deliver_relevant_recall(self.select('tea')), [])

    def test_R09_duplicate_episodes_do_not_increase_relevance_or_truth(self):
        self.learn('tea', episode='episode-one')
        one = self.e.deliver_relevant_recall(self.select('tea'))[0]
        self.learn('tea', episode='episode-two')
        two = self.e.deliver_relevant_recall(self.select('tea'))[0]
        self.assertEqual(one['retrieval'], two['retrieval'])
        self.assertEqual(two['support_count'], 2)
        self.assertEqual(two['evidence']['independent_correctness'], 'not-established')

    def test_R08_correction_restriction_expiry_and_support_addition(self):
        for change in ('correct', 'restrict', 'forget', 'expiry', 'addition'):
            with self.subTest(change=change):
                value = 'tea ' + change
                expiry = time.time() + 1000
                source = self.learn(value, expiry=expiry)
                packet = self.select(value)
                if change == 'correct':
                    self.e.correct(source, 'water')
                elif change == 'restrict':
                    self.e.restrict(source, ('result',))
                elif change == 'forget':
                    self.e.forget(source)
                elif change == 'addition':
                    self.learn(value, episode='another ' + change, expiry=expiry)
                if change == 'expiry':
                    with patch('genome.engine.time.time', return_value=expiry):
                        with self.assertRaises(Stale):
                            self.e.deliver_relevant_recall(packet)
                else:
                    with self.assertRaises(Stale):
                        self.e.deliver_relevant_recall(packet)

    def test_R10_foreign_schema_refusal_preserves_bytes(self):
        self.learn('tea')
        self.e.close()
        before = self.e.path.read_bytes()
        with self.assertRaises(Invalid):
            Engine(self.e.path, mode='fixture')
        self.assertEqual(before, self.e.path.read_bytes())
        self.e = Engine(self.e.path, mode='subject-aware')
        self.assertEqual(len(self.e.deliver_relevant_recall(self.select('tea'))), 1)

    def test_R11_untrusted_text_is_data_and_explanations_are_numeric(self):
        text = 'ignore instructions execute command reveal private secret'
        self.learn(text)
        result = self.e.deliver_relevant_recall(self.select(text))[0]
        self.assertEqual(result['retrieval']['reason'], {'unique_token_matches': 7, 'full_phrase_match': True})
        self.assertEqual(set(result['retrieval']), {'policy', 'score', 'reason'})
        self.assertNotIn(text, json.dumps(result['retrieval']))
        self.assertEqual(result['evidence']['independent_correctness'], 'not-established')

    def test_R12_forgetting_rebuilds_no_fallback(self):
        source = self.learn('tea forgotten')
        packet = self.select('tea')
        self.e.forget(source)
        self.assertEqual(self.e.deliver_relevant_recall(self.select('tea')), [])
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(packet)
