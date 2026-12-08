"""Fictional, opt-in relevance contract; legacy recall remains independent."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genome.contracts import Invalid, Stale, Unavailable, QuerySpec
from genome.engine import Engine


class RelevantRecall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.e = Engine(Path(self.tmp.name) / 'fictional.sqlite', mode='subject-aware')

    def tearDown(self):
        self.e.close()
        self.tmp.cleanup()

    def learn(self, value, **extra):
        args = dict(owner='Ada', scope='work', episode=value, subject='Ada',
                    speaker='Ada', origin='direct', quote_speaker=None)
        args.update(extra)
        sid = self.e.add_subject_source(value=value, **args)
        task = self.e.request(request='fictional', owner=args['owner'], scope=args['scope'], sources=[sid])
        self.e.publish(self.e.dispatch(task))
        self.e.pump()
        return sid

    def select(self, text, **kwargs):
        return self.e.select_relevant_recall(owner='Ada', scope='work', context={},
                                            query=QuerySpec(text), **kwargs)

    def test_phrase_unicode_scores_abstention_and_legacy(self):
        self.learn('red blue')
        self.learn('red separated blue')
        before = self.e.deliver_recall(self.e.select_recall(owner='Ada', scope='work', context={}))
        result = self.e.deliver_relevant_recall(self.select('ＲＥＤ, BLUE'))
        self.assertEqual([x['value'] for x in result], ['red blue', 'red separated blue'])
        self.assertEqual([x['retrieval']['score'] for x in result], [6, 2])
        fullwidth = self.e.deliver_relevant_recall(self.select('\uff32\uff25\uff24, \uff22\uff2c\uff35\uff25'))
        self.assertEqual([x['value'] for x in fullwidth], ['red blue', 'red separated blue'])
        self.assertEqual([x['retrieval']['score'] for x in fullwidth], [6, 2])
        self.assertEqual(result[0]['retrieval']['reason'], {'unique_token_matches': 2, 'full_phrase_match': True})
        self.assertEqual(self.e.deliver_relevant_recall(self.select('missing')), [])
        self.assertEqual(before, self.e.deliver_recall(self.e.select_recall(owner='Ada', scope='work', context={})))

    def test_invalid_inputs_never_open_transaction(self):
        with patch.object(self.e, '_transaction', side_effect=AssertionError('transaction')):
            for text in ('', ' !!! ', 'a' * 65, 'a ' * 65, 'a' * 4097):
                with self.subTest(text=text[:20]), self.assertRaises(Invalid):
                    self.select(text)
            for limit in (True, 0, 6, 1.0):
                with self.assertRaises(Invalid):
                    self.select('tea', limit=limit)
            with self.assertRaises(Invalid):
                self.e.select_relevant_recall(owner='Ada', scope='work', context={}, query={'text': 'tea'})

    def test_alternative_support_forgetting_and_packet_tampering(self):
        sid = self.learn('tea', episode='one')
        self.learn('tea', episode='two')
        packet = self.select('tea')
        self.e.forget(sid)
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(packet)
        fresh = self.select('tea')
        self.assertEqual(self.e.deliver_relevant_recall(fresh)[0]['support_count'], 1)
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(replace(fresh, entries=()))
        with self.assertRaises(Invalid):
            self.e.deliver_relevant_recall(replace(fresh, policy='caller-policy'))

    def test_scope_and_subject_filter_before_ranking(self):
        self.learn('tea')
        self.learn('tea tea', subject='Bea')
        self.learn('tea tea tea', scope='private')
        result = self.e.deliver_relevant_recall(self.select('tea'))
        self.assertEqual([x['value'] for x in result], ['tea'])

    def test_unsupported_mode_validates_input_first(self):
        self.e.close()
        self.e = Engine(Path(self.tmp.name) / 'legacy.sqlite')
        with self.assertRaises(Invalid):
            self.select('!!!')
        with self.assertRaises(Unavailable):
            self.select('tea')

    def test_snapshot_new_candidate_unrelated_change_and_restart(self):
        self.learn('tea')
        packet = self.select('tea')
        self.learn('unrelated')
        self.assertEqual(len(self.e.deliver_relevant_recall(packet)), 1)
        self.learn('tea tea')
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(packet)
        packet = self.select('tea')
        path = self.e.path
        self.e.close()
        self.e = Engine(path, mode='subject-aware')
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(packet)

    def test_malformed_packet_never_opens_transaction(self):
        self.learn('tea')
        packet = self.select('tea')
        with patch.object(self.e, '_transaction', side_effect=AssertionError('transaction')):
            for changes in (dict(entries=[]), dict(entries=((1, (), 1),)),
                            dict(context=(('x', 'y'), ('x', 'y'))),
                            dict(query_digest='wrong'), dict(limit=True), dict(format='unknown')):
                with self.subTest(changes=changes), self.assertRaises(Invalid):
                    self.e.deliver_relevant_recall(replace(packet, **changes))

    def test_repeated_tokens_and_exact_tie_order(self):
        self.learn('tea')
        self.learn('tea tea')
        packet = self.select('tea tea')
        self.assertEqual([x[2] for x in packet.entries], [5, 1])
        packet = self.select('tea')
        self.assertEqual([x[0] for x in packet.entries], sorted(x[0] for x in packet.entries))

    def test_higher_score_displaces_selected_result(self):
        self.learn('red separated blue')
        packet = self.select('red blue', limit=1)
        self.assertEqual(packet.entries[0][2], 2)
        self.learn('red blue')
        with self.assertRaises(Stale):
            self.e.deliver_relevant_recall(packet)
        fresh = self.select('red blue', limit=1)
        self.assertEqual(fresh.entries[0][2], 6)
        self.assertEqual([item['value'] for item in self.e.deliver_relevant_recall(fresh)], ['red blue'])
