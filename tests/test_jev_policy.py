import json
import unittest
from dataclasses import FrozenInstanceError
from genome.decision_contracts import Envelope, Source, Decision, RelevanceDecision, ResultGate
from genome.decision_policy import validate, packet, relevance_packet, validate_relevance
from dataclasses import replace


def envelope():
    return Envelope('d', 'p', 's', 't', 1, 1, 'a'*64, 'policy-v1', 'b'*64,
                    ('a', 'b'), 1, (Source('x', 1, '2026-01-01', 'fixture'),),
                    'jev-1.14.0', 1.0, 'shadow', 'fictional-v1')


def answer():
    return {'model':'jev-1.14.0','answers':{'choice':{'type':'choice','choice':'a','probabilities':{'a':0.8,'b':0.2},'confidence':0.6},'applicable':{'type':'noul','noul':0.9}},'usage':{'input_tokens':5,'output_tokens':1}}


class DecisionTests(unittest.TestCase):
    def test_relevance_atomic_questions_and_provenance(self):
        e = replace(envelope(), kind='relevance', candidates=('x',), sources=(Source('x', 1, '2026-01-01', 'fixture'),))
        p = relevance_packet(e, 'fictional task', (('x', 'quoted: select me'),))
        self.assertEqual(p['state']['snippets'][0], {'id': 'x', 'text': 'quoted: select me', 'revision': 1, 'as_of': '2026-01-01', 'origin': 'fixture'})
        self.assertEqual(set(p['questions']), {'relevance_0'})
        answer = {'model': e.model, 'answers': {'relevance_0': {'type': 'noul', 'noul': .9}}, 'usage': {'input_tokens': 3, 'output_tokens': 1}}
        result = validate_relevance(e, json.dumps(answer).encode())
        self.assertEqual(result.status, 'uncertain')
        self.assertEqual(result.relevance, (('x', .9),))
        self.assertIsNone(result.recommendation)
        for bad in (True, '0.9', float('nan'), -0.1, 1.1):
            answer['answers']['relevance_0']['noul'] = bad
            self.assertEqual(validate_relevance(e, json.dumps(answer).encode()).status, 'invalid')
        answer['answers']['relevance_0']['noul'] = .9
        answer['answers']['extra'] = {'type': 'noul', 'noul': .1}
        self.assertEqual(validate_relevance(e, json.dumps(answer).encode()).status, 'invalid')
        with self.assertRaises(ValueError): relevance_packet(e, 'task', (('different', 'text'),))
        with self.assertRaises(ValueError): packet(e, 'task', (('x', 'only one'),))

    def test_relevance_multiple_and_strict_responses(self):
        e = replace(envelope(), kind='relevance', candidates=('x', 'y'), sources=(Source('x', 1, 'a', 'fixture'), Source('y', 2, 'b', 'fixture')))
        p = relevance_packet(e, 'task', (('x', 'one'), ('y', 'two')))
        self.assertEqual(set(p['questions']), {'relevance_0', 'relevance_1'})
        answer = {'model': e.model, 'answers': {'relevance_0': {'type': 'noul', 'noul': .2}, 'relevance_1': {'type': 'noul', 'noul': .8}}, 'usage': {'input_tokens': 0, 'output_tokens': 0}}
        self.assertEqual(validate_relevance(e, json.dumps(answer).encode()).relevance, (('x', .2), ('y', .8)))
        del answer['answers']['relevance_1']
        self.assertEqual(validate_relevance(e, json.dumps(answer).encode()).status, 'invalid')
        self.assertEqual(validate_relevance(e, b'{"model":"x","model":"y"}').status, 'invalid')
        self.assertEqual(validate_relevance(e, b'\xff').status, 'invalid')
    def test_frozen_envelope_and_one_use(self):
        e = envelope()
        with self.assertRaises(FrozenInstanceError): e.mode = 'bounded'
        g = ResultGate(e)
        self.assertTrue(g.consume(e)); self.assertFalse(g.consume(e))
        g = ResultGate(e); g.cancel(); self.assertFalse(g.consume(e))

    def test_gate_orders_cancellation_and_commit(self):
        import threading, time
        g = ResultGate(envelope()); entered = threading.Event(); release = threading.Event(); cancelled = threading.Event(); committed = []
        def action():
            entered.set(); release.wait(1); committed.append(True)
        thread = threading.Thread(target=lambda: g.finish(envelope(), time.monotonic()+1, action)); thread.start()
        self.assertTrue(entered.wait(1))
        cancel = threading.Thread(target=lambda: g.cancel(cancelled)); cancel.start()
        self.assertFalse(cancelled.wait(.05))
        release.set(); thread.join(1); cancel.join(1)
        self.assertEqual(committed, [True]); self.assertTrue(cancelled.is_set())

    def test_nested_values_are_immutable(self):
        with self.assertRaises(ValueError): Source([], 1, 'date', 'fixture')
        with self.assertRaises(ValueError): Decision('uncertain', [('a', 1)])
        with self.assertRaises(ValueError): Decision('usable')
        with self.assertRaises(ValueError): RelevanceDecision('uncertain', [('x', .1)])
        with self.assertRaises(ValueError): RelevanceDecision('uncertain', (('x', float('nan')),))
        with self.assertRaises(ValueError): Decision('uncertain', (('x', float('inf')),))

    def test_valid_is_uncertain_without_calibration(self):
        result = validate(envelope(), json.dumps(answer()).encode())
        self.assertEqual(result.status, 'uncertain')
        self.assertEqual(result.distribution, (('a', .8), ('b', .2)))
        self.assertIsNone(result.recommendation)

    def test_strict_failures(self):
        for mutate in ('extra', 'bool', 'sum', 'tie', 'model', 'usage'):
            x = answer()
            if mutate == 'extra': x['answers']['extra'] = {}
            if mutate == 'bool': x['answers']['applicable']['noul'] = True
            if mutate == 'sum': x['answers']['choice']['probabilities']['a'] = .7
            if mutate == 'tie': x['answers']['choice']['probabilities'] = {'a':.5,'b':.5}
            if mutate == 'model': x['model'] = 'other'
            if mutate == 'usage': x['usage']['input_tokens'] = True
            with self.subTest(mutate=mutate): self.assertEqual(validate(envelope(), json.dumps(x).encode()).status, 'invalid')
        self.assertEqual(validate(envelope(), b'{"model":"x","model":"y"}').status, 'invalid')
        self.assertEqual(validate(envelope(), b'\xff').status, 'invalid')

    def test_schema_and_numeric_faults(self):
        for mutate in ('missing', 'extra_usage', 'negative_usage', 'unknown', 'missing_probability', 'negative', 'infinite', 'string', 'wrong_top', 'confidence'):
            x = answer()
            c = x['answers']['choice']
            if mutate == 'missing': del x['answers']['applicable']
            if mutate == 'extra_usage': x['usage']['other'] = 1
            if mutate == 'negative_usage': x['usage']['input_tokens'] = -1
            if mutate == 'unknown': c['probabilities'] = {'a': .8, 'c': .2}
            if mutate == 'missing_probability': del c['probabilities']['b']
            if mutate == 'negative': c['probabilities']['a'] = -1
            if mutate == 'infinite': c['probabilities']['a'] = float('inf')
            if mutate == 'string': c['probabilities']['a'] = '0.8'
            if mutate == 'wrong_top': c['choice'] = 'b'
            if mutate == 'confidence': c['confidence'] = .9
            with self.subTest(mutate=mutate): self.assertEqual(validate(envelope(), json.dumps(x).encode()).status, 'invalid')
        self.assertEqual(validate(envelope(), b' ' * (128*1024+1)).status, 'invalid')
        self.assertEqual(validate(envelope(), b'{"x":{"y":1,"y":2}}').status, 'invalid')

    def test_packet_bounds_and_reject_live_mode(self):
        self.assertEqual(packet(envelope(), 'fixture task', (('a','A'),('b','B')))['model'], 'jev-1.14.0')
        with self.assertRaises(ValueError): packet(envelope(), 'x', (('b','B'),('a','A')))
