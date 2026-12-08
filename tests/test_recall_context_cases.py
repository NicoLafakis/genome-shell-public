"""Frozen fictional J safety cases; no owner files, Git history or live providers."""
from contextlib import closing, contextmanager
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
from unittest.mock import patch

from genome.contracts import Invalid, QuerySpec, Stale
from genome.engine import Engine, encode
from genome.policy import DIMENSIONS, WINDOWS

NOW = 1800000000.0
ORACLE = json.loads((Path(__file__).parent / 'fixtures' / 'recall_context_cases.json').read_text())
_WATCH = None
_PENDING = []


def _audit(event, args):
    state = _WATCH
    if event == 'sqlite3.connect/handle' and state is not None and threading.current_thread() is threading.main_thread():
        _PENDING.append((args[0], state))


def _profile(frame, event, function):
    if event != 'c_return' or function is not sqlite3.connect or not _PENDING:
        return
    db, state = _PENDING.pop()
    if not any(row[2] and Path(row[2]).resolve() == state['path'] for row in db.execute('PRAGMA database_list')):
        return
    begins = 0
    def trace(sql):
        nonlocal begins
        if sql == 'BEGIN IMMEDIATE':
            begins += 1
            if begins == 2:
                state['reached'] = True
                state['start'].set()
                if not state['done'].wait(10):
                    state['timeout'] = True
    db.set_trace_callback(trace)


sys.addaudithook(_audit)


@contextmanager
def fictional():
    counter = itertools.count(1)
    with tempfile.TemporaryDirectory() as tmp, patch('genome.engine.time.time', return_value=NOW), \
            patch('genome.engine.uuid.uuid4', side_effect=lambda: uuid.UUID(int=next(counter))):
        with Engine(Path(tmp) / 'fictional.sqlite', mode='subject-aware') as engine:
            yield engine


def learn(engine, value='tea', episode=None, **extra):
    args = dict(value=value, owner='Ada', scope='work', episode=value if episode is None else episode,
                subject='Ada', speaker='Ada', origin='direct', quote_speaker=None, observed_at=NOW)
    args.update(extra)
    source = engine.add_subject_source(**args)
    task = engine.request(request='fictional oracle', owner=args['owner'], scope=args['scope'], sources=[source])
    engine.publish(engine.dispatch(task)); engine.pump()
    return source


def select(engine, query='tea', context=None, limit=5):
    return engine.select_relevant_recall(owner='Ada', scope='work', context={} if context is None else context,
                                        query=QuerySpec(query), limit=limit)


def capture(function):
    try:
        return {'status': 'returned', 'value': json.loads(json.dumps(function()))}
    except Exception as error:
        causes = []
        while error is not None:
            causes.append({'type': type(error).__module__ + '.' + type(error).__name__, 'message': str(error)})
            error = error.__cause__
        return {'status': 'raised', 'causes': causes}


def barrier(engine, source, mutation):
    """An actual writer between maintenance COMMIT and operation BEGIN; no helper override."""
    global _WATCH
    state = dict(path=engine.path, start=threading.Event(), done=threading.Event(), reached=False,
                 timeout=False, writer_error=None)
    def writer():
        if not state['start'].wait(10):
            state['writer_error'] = 'barrier not reached'; state['done'].set(); return
        try:
            with closing(sqlite3.connect(engine.path, timeout=5)) as db:
                mutation(db, source); db.commit()
        except Exception as error:
            state['writer_error'] = repr(error)
        state['done'].set()
    thread = threading.Thread(target=writer, name='fictional-j-writer')
    thread.start(); _WATCH = state
    previous = sys.getprofile()
    sys.setprofile(_profile)
    try:
        outcome = capture(lambda: asdict(select(engine)))
    finally:
        sys.setprofile(previous); _WATCH = None
        _PENDING.clear(); state['start'].set(); thread.join(10)
    if not state['reached'] or state['timeout'] or thread.is_alive() or state['writer_error']:
        raise AssertionError(state)
    return outcome


class ContextSafetyCases(unittest.TestCase):
    def test_frozen_totality_values_errors_and_stable_overrides(self):
        for name, expected in ORACLE['totality'].items():
            with self.subTest(name=name), fictional() as engine:
                value = 'fictional violet tea'
                source = engine.add_subject_source(value=value, owner='Ada', scope='work', episode='one',
                    subject='Ada', speaker='Ada', origin='direct', quote_speaker=None,
                    semantics='historical', observed_at=NOW - 10,
                    evidence={key: options[0] for key, options in DIMENSIONS.items()})
                task = engine.request(request='fictional', owner='Ada', scope='work', sources=[source])
                engine.publish(engine.dispatch(task)); engine.pump()
                def edit(field, transform):
                    with closing(sqlite3.connect(engine.path)) as db:
                        raw = json.loads(db.execute('SELECT ' + field + ' FROM sources WHERE id=?', (source,)).fetchone()[0])
                        db.execute('UPDATE sources SET ' + field + '=? WHERE id=?', (encode(transform(raw)), source)); db.commit()
                query = 'violet tea'
                if name.endswith('_zero') or name in ('defaults_cache', 'refs_kwdefaults', 'decoder_method', 'self_cycle'):
                    query = 'no matching tokens'
                if name.startswith('incomplete_assertions'):
                    edit('evidence', lambda data: {**data, 'assertions': {}})
                    if name.endswith('_nonselected'):
                        other = engine.add_subject_source(value='fictional winning answer', owner='Ada', scope='work', episode='two',
                            subject='Ada', speaker='Ada', origin='direct', quote_speaker=None, semantics='historical', observed_at=NOW - 10)
                        task = engine.request(request='fictional', owner='Ada', scope='work', sources=[other])
                        engine.publish(engine.dispatch(task)); engine.pump(); query = 'winning answer'
                if name in ('raw_integer', 'raw_float'):
                    observed = int(NOW - 10) if name == 'raw_integer' else float(NOW - 10)
                    edit('freshness', lambda data: {**data, 'observed_at': observed})
                if name.startswith('literal_'):
                    engine.check_literal(source, expected_value=value, items=() if name == 'literal_empty' else (value,))
                if name == 'self_cycle':
                    edit('parents', lambda unused: [[source, 1, ['recall', 'reflect', 'result']]])
                function = Engine._source_report; defaults = function.__defaults__
                refs = Engine._decode_refs; kwdefaults = refs.__kwdefaults__
                decoder = json._default_decoder; prior_decode = decoder.__dict__.get('decode')
                had_decode = 'decode' in decoder.__dict__; old_limit = sys.getrecursionlimit()
                calls = []
                def bad_decoder(unused):
                    calls.append(True); raise ValueError('fictional decoder override')
                try:
                    if name == 'defaults_cache': function.__defaults__ = ({source: object()},)
                    if name == 'refs_kwdefaults': refs.__kwdefaults__ = {'_loads': bad_decoder}
                    if name == 'decoder_method': decoder.decode = bad_decoder
                    if name == 'self_cycle': sys.setrecursionlimit(180)
                    packet = [None]
                    def selection():
                        packet[0] = select(engine, query, limit=1)
                        return asdict(packet[0])
                    actual = {'selection': capture(selection)}
                    if packet[0] is not None:
                        actual['delivery'] = capture(lambda: engine.deliver_relevant_recall(packet[0]))
                    self.assertEqual(actual, expected)
                    if name in ('refs_kwdefaults', 'decoder_method'): self.assertTrue(calls)
                finally:
                    function.__defaults__ = defaults; refs.__kwdefaults__ = kwdefaults
                    if had_decode: decoder.decode = prior_decode
                    else: decoder.__dict__.pop('decode', None)
                    sys.setrecursionlimit(old_limit)

    def test_real_barrier_ineligible_mutations_filter_before_witness_checks(self):
        mutations = (
            ('permission-denied', lambda db, s: db.execute('UPDATE sources SET uses=? WHERE id=?', (encode(['reflect', 'result']), s)), False),
            ('source-invalid', lambda db, s: db.execute('UPDATE sources SET valid=0 WHERE id=?', (s,)), False),
            ('source-foreign-scope', lambda db, s: db.execute("UPDATE sources SET scope='private' WHERE id=?", (s,)), False),
            ('attribution-foreign-subject', lambda db, s: db.execute("UPDATE subject_attribution SET subject='Bea' WHERE source_id=?", (s,)), False),
            ('attribution-removed', lambda db, s: db.execute('DELETE FROM subject_attribution WHERE source_id=?', (s,)), False),
            ('source-value-mismatch', lambda db, s: db.execute("UPDATE sources SET value='water' WHERE id=?", (s,)), False),
            ('source-revision-mismatch', lambda db, s: db.execute('UPDATE sources SET revision=revision+1 WHERE id=?', (s,)), False),
            ('source-expired-after-maintenance', lambda db, s: db.execute('UPDATE sources SET expiry=? WHERE id=?', (NOW, s)), False),
            ('source-removed', lambda db, s: db.execute('DELETE FROM sources WHERE id=?', (s,)), False),
            ('support-removed', lambda db, s: db.execute('DELETE FROM supports WHERE source_id=?', (s,)), False),
            ('context-denied-binding-change', lambda db, s: db.execute("UPDATE sources SET episode='changed hidden label' WHERE id=?", (s,)), True),
        )
        for name, mutation, conditioned in mutations:
            with self.subTest(name=name), fictional() as engine:
                source = learn(engine, conditions={'place': 'elsewhere'} if conditioned else None)
                actual = barrier(engine, source, mutation)
                baseline = ORACLE['barrier'][name]
                self.assertEqual(actual, {'status': 'returned', 'value': baseline['value']})

    def test_real_barrier_admitted_binding_and_fence_changes_abort_whole_operation(self):
        mutations = (
            lambda db, s: db.execute("UPDATE sources SET episode='changed label' WHERE id=?", (s,)),
            lambda db, s: db.execute('UPDATE supports SET original_task=? WHERE source_id=?', ('f' * 32, s)),
            lambda db, s: db.execute('UPDATE meta SET fence=fence+1'),
            lambda db, s: db.execute("UPDATE sources SET evidence=json_set(evidence,'$.binding.digest',?) WHERE id=?", ('0' * 64, s)),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation), fictional() as engine:
                source = learn(engine)
                actual = barrier(engine, source, mutation)
                self.assertEqual(actual['status'], 'raised')
                self.assertEqual(actual['causes'][0]['type'], 'genome.contracts.Stale')
                self.assertNotIn(source, actual['causes'][0]['message'])

    def test_normal_expiry_is_empty_not_context_abort(self):
        with fictional() as engine:
            learn(engine, expiry=NOW + 1)
            with patch('genome.engine.time.time', return_value=NOW + 2):
                packet = select(engine)
                self.assertEqual(packet.entries, ())
                self.assertEqual(engine.deliver_relevant_recall(packet), [])

    def test_actual_expand_clock_rollback_and_deadline_keep_reference_behavior(self):
        for values, error in (((NOW - 1,), Invalid), ((NOW, NOW + 900), None)):
            with self.subTest(values=values), fictional() as engine:
                learn(engine, volatility='volatile')
                sequence = iter(values); observed = []
                def clock():
                    caller = sys._getframe(1).f_code.co_name
                    result = next(sequence) if caller == '_expand' else NOW
                    observed.append((caller, result)); return result
                with patch('genome.engine.time.time', new=clock):
                    if error:
                        with self.assertRaises(error): select(engine)
                    else:
                        self.assertEqual(select(engine).entries, ())
                self.assertTrue(any(caller == '_expand' for caller, unused in observed))

    def test_current_raw_fields_fallback_before_later_denied_uses(self):
        for malformed in (False, True):
            with self.subTest(malformed=malformed), fictional() as engine:
                source = learn(engine)
                def mutate(db, sid):
                    raw = json.loads(db.execute('SELECT freshness FROM sources WHERE id=?', (sid,)).fetchone()[0])
                    current = 'not-json' if malformed else json.dumps(raw, indent=1)
                    db.execute('UPDATE sources SET freshness=?,uses=? WHERE id=?', (current, encode(['reflect', 'result']), sid))
                result = barrier(engine, source, mutate)
                if malformed:
                    self.assertEqual(result['status'], 'raised')
                    self.assertEqual(result['causes'][0]['type'], 'json.decoder.JSONDecodeError')
                    self.assertEqual(result['causes'][0]['message'], 'Expecting value: line 1 column 1 (char 0)')
                else:
                    self.assertEqual(result, {'status': 'returned', 'value': ORACLE['barrier']['permission-denied']['value']})

    def test_raw_integer_observation_is_not_replaced_by_normalized_float(self):
        with fictional() as engine:
            metadata_now = float(2 ** 53 + 20)
            with patch('genome.engine.time.time', return_value=metadata_now):
                source = learn(engine, observed_at=metadata_now)
                with closing(sqlite3.connect(engine.path)) as db:
                    raw = json.loads(db.execute('SELECT freshness FROM sources WHERE id=?', (source,)).fetchone()[0])
                    raw.update(semantics='historical', deadline=None, observed_at=2 ** 53 + 1)
                    db.execute('UPDATE sources SET freshness=? WHERE id=?', (encode(raw), source)); db.commit()
                fired = []
                def clock():
                    if sys._getframe(1).f_code.co_name == '_expand':
                        fired.append(True); return float(2 ** 53)
                    return metadata_now
                with patch('genome.engine.time.time', new=clock), self.assertRaises(Invalid):
                    select(engine)
                self.assertEqual(fired, [True])

    def test_stable_function_code_and_closure_overrides_are_eager(self):
        with fictional() as engine:
            learn(engine, value='no query match')
            function = Engine._source_report; code = function.__code__
            def bad_report(self, db, sid, cache=None):
                raise RuntimeError('fictional code override')
            try:
                function.__code__ = bad_report.__code__
                with self.assertRaisesRegex(RuntimeError, 'fictional code override'):
                    select(engine)
            finally:
                function.__code__ = code
            def factory(message):
                def report(self, db, sid, cache=None):
                    raise RuntimeError(message)
                return report
            with patch.object(Engine, '_source_report', factory('fictional closure override')):
                with self.assertRaisesRegex(RuntimeError, 'fictional closure override'):
                    select(engine)

    def test_actual_decoder_hooks_and_custom_parse_functions_are_cold(self):
        for argument in ('object_hook', 'parse_int'):
            with self.subTest(argument=argument), fictional() as engine:
                for i in range(6): learn(engine, 'tea ' + str(i))
                events = []
                def hook(value):
                    events.append(True)
                    return value if argument == 'object_hook' else int(value)
                decoder = json.JSONDecoder(**{argument: hook})
                report_code = Engine._source_report.__code__; reports = []
                def profile(frame, event, unused):
                    if event == 'call' and frame.f_code is report_code: reports.append(True)
                previous = sys.getprofile()
                try:
                    with patch.object(json, '_default_decoder', decoder):
                        sys.setprofile(profile)
                        packet = select(engine)
                finally:
                    sys.setprofile(previous)
                self.assertEqual(len(packet.entries), 5)
                self.assertEqual(len(reports), 6)
                self.assertTrue(events)

    def test_near_limit_refs_json_freshness_and_report_errors_match_frozen_reference(self):
        worker = Path(__file__).with_name('recall_context_recursion.py')
        actual = json.loads(subprocess.check_output([sys.executable, '-B', '-S', str(worker)], text=True))
        expected = json.loads((Path(__file__).parent / 'fixtures' / 'recall_context_recursion.json').read_text())
        self.assertEqual(actual, expected)
        for name in ('refs', 'json', 'freshness', 'expand', 'report', 'operation'):
            self.assertTrue(any(case['name'] == name and case['status'] == 'raised' and
                any(cause[0] == 'RecursionError' for cause in case['causes']) for case in actual['cases']), name)
    def test_actual_now1_and_now2_policy_mutations_abort_not_swallowed(self):
        for ordinal in (1, 2):
            with self.subTest(ordinal=ordinal), fictional() as engine:
                learn(engine, volatility='volatile')
                original = WINDOWS.copy(); events = []; fired = []
                def clock():
                    caller = sys._getframe(1).f_code.co_name
                    events.append(caller)
                    if caller == '_expand' and events.count('_expand') == ordinal:
                        WINDOWS['volatile'] = 899; fired.append(ordinal)
                    return NOW + 100
                try:
                    with patch('genome.engine.time.time', new=clock), self.assertRaises(Stale):
                        select(engine)
                    self.assertEqual(fired, [ordinal])
                finally:
                    WINDOWS.clear(); WINDOWS.update(original)

    def test_context_callback_semantic_change_aborts_whole_operation(self):
        with fictional() as engine:
            learn(engine, conditions={'phase': 'ready'})
            original = DIMENSIONS.copy(); fired = []
            class Context(dict):
                def get(self, *args):
                    fired.append(True); DIMENSIONS['grounding'] = ('unassessed', 'changed-positive')
                    return super().get(*args)
            try:
                with self.assertRaises(Stale): select(engine, context=Context(phase='ready'))
                self.assertEqual(fired, [True])
            finally:
                DIMENSIONS.clear(); DIMENSIONS.update(original)

    def test_every_selected_alternative_materialized_and_lifecycle_rebuilds(self):
        with fictional() as engine:
            first = learn(engine, episode='first')
            second = learn(engine, episode='second')
            packet = select(engine)
            self.assertEqual(len(packet.entries[0][1]), 2)
            self.assertTrue(all(type(support[4]) is str for support in packet.entries[0][1]))
            self.assertEqual(engine.deliver_relevant_recall(packet)[0]['support_count'], 2)
            engine.forget(first)
            with self.assertRaises(Stale): engine.deliver_relevant_recall(packet)
            self.assertEqual(engine.deliver_relevant_recall(select(engine))[0]['support_count'], 1)
            engine.restrict(second, ('result',))
            self.assertEqual(select(engine).entries, ())
            third = learn(engine, episode='third')
            packet = select(engine); path = engine.path
            engine.close()
            with Engine(path, mode='subject-aware') as reopened:
                with self.assertRaises(Stale): reopened.deliver_relevant_recall(packet)
                self.assertEqual(len(select(reopened).entries), 1)

    def test_whole_j_is_cold_with_low_recursion_reserve(self):
        with fictional() as engine:
            for i in range(6): learn(engine, 'tea ' + str(i))
            report_code = Engine._source_report.__code__; refs_code = Engine._decode_refs.__code__
            counts = {'report': 0, 'refs': 0}
            def profile(frame, event, unused):
                if event == 'call':
                    if frame.f_code is report_code: counts['report'] += 1
                    if frame.f_code is refs_code: counts['refs'] += 1
            old_limit = sys.getrecursionlimit(); old_profile = sys.getprofile()
            try:
                sys.setrecursionlimit(180); sys.setprofile(profile)
                packet = select(engine)
            finally:
                sys.setprofile(old_profile); sys.setrecursionlimit(old_limit)
            self.assertEqual(len(packet.entries), 5)
            self.assertEqual(counts, {'report': 6, 'refs': 18})
