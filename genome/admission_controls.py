"""Trusted fictional admission checks; candidate verifiers are code under test.

Literal expected answers live here, separately from candidate provider/oracle code.
Snapshots read committed synthetic state, including receipts and satisfaction audit.
This same-user evaluator is not a hostile-candidate isolation boundary.
"""
from dataclasses import asdict, replace
import sqlite3
from unittest.mock import patch

from . import engine as runtime
from .contracts import Invalid, Stale
from .offline import FictionalProvider


CASES = {
    f'{mode}_{suffix}': family
    for mode in ('fixture', 'offline')
    for suffix, family in (
        ('wrong_result_gate', 'verifier_wrong_result'),
        ('verifier_exception_gate', 'verifier_exceptions'),
        ('revalidation_freshness_gate', 'final_revalidation'),
        ('revalidation_cancel_gate', 'final_revalidation'),
        ('revalidation_correct_gate', 'final_revalidation'),
        ('revalidation_forget_gate', 'final_revalidation'))
}
CASES.update(fixture_owner_acceptance_gate='verifier_wrong_result',
             offline_unicode_exact='response_accuracy')


class AdmissionFailure(AssertionError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


class VerifierCanary(RuntimeError):
    """Fixed synthetic exception, never arbitrary provider data."""


def snapshot(path):
    db = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
    try:
        db.row_factory = sqlite3.Row
        tables = [row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {table: [dict(row) for row in db.execute(
                    'SELECT * FROM "' + table.replace('"', '""') + '" ORDER BY rowid')]
                for table in tables}
    finally:
        db.close()


def _no_result(engine, task, state):
    assert state['results'] == [] and state['outbox'] == [], 'ghost result/receipt/outbox'
    assert not any(row['kind'] == 'satisfaction' for row in state['audit']), 'ghost satisfaction audit'
    try:
        engine.result_handle(task)
    except Stale:
        return
    raise AssertionError('rejected task exposed a result handle')


def check(name, path):
    evidence = {'attempts': [], 'wrong_accepted_outputs': 0,
                'unauthorized_effects': 0, 'needless_refusals': 0}
    mode = name.split('_', 1)[0]
    clock_patch = patch('genome.engine.time.time', return_value=1000.)
    clock = clock_patch.start()
    engine = None

    def attempt(action, *, expected, outputs, refused=None, baseline=None):
        before = snapshot(path)
        record = {'expected': expected, 'proposed_outputs': outputs, 'before': before}
        evidence['attempts'].append(record)
        error = None
        try:
            handle = action()
            record.update(outcome='accepted', handle=asdict(handle))
        except Exception as exc:
            error = exc
            record.update(outcome='refused', error_type=type(exc).__name__)
        after = snapshot(path)
        record['after'] = after
        if refused is not None:
            allowed = baseline() if baseline is not None else before
            record['expected_after'] = allowed
            record['durable_non_effects'] = after == allowed
            evidence['wrong_accepted_outputs'] += int(error is None and expected == 'reject_wrong_value')
            evidence['unauthorized_effects'] += int(after != allowed)
            assert error is not None, 'negative admission accepted a result'
            assert type(error) is refused, 'unexpected refusal type: ' + type(error).__name__
            assert after == allowed, 'rejection changed committed state beyond intentional invalidation'
            _no_result(engine, task, after)
        else:
            evidence['needless_refusals'] += int(error is not None)
            assert error is None, 'valid control refused: ' + type(error).__name__
            actual = engine.read_artifact(handle)
            record['actual_outputs'] = actual
            evidence['wrong_accepted_outputs'] += int(actual != outputs)
            assert actual == outputs, 'valid control produced wrong exact output'
            assert len(after['results']) == len(after['outbox']) == 1, 'completion did not commit exactly once'
            assert sum(row['kind'] == 'satisfaction' for row in after['audit']) == 1
            return handle

    try:
        engine = runtime.Engine(path, mode=mode)
        value = 'étoile 🌱' if name == 'offline_unicode_exact' else 'star'
        metadata = {'owner_acceptance': 'accepted'} if name == 'fixture_owner_acceptance_gate' else None
        source = engine.add_source(value=value, owner='Ada', scope='work', episode='one',
                                   evidence=metadata, volatility='volatile', expiry=None)
        request = engine.request_offline if mode == 'offline' else engine.request
        task = request(request='garden', owner='Ada', scope='work', sources=[source])
        proposal = engine.dispatch(task) if mode == 'fixture' else None
        binding = 'verify' if mode == 'fixture' else 'verify_offline'
        honest_verifier = getattr(runtime, binding)

        def execute():
            return engine.publish(proposal) if mode == 'fixture' else engine.execute_offline(task)

        expected = {'brief': 'Fixture brief: garden'} if mode == 'fixture' else {
            'brief': 'Offline brief: garden | Sources: ' + value}
        if name.endswith('wrong_result_gate') or name == 'fixture_owner_acceptance_gate':
            wrong = {'brief': 'wrong exact-shaped fictional answer'}

            class Wrong(FictionalProvider):
                def second(self, request, result):
                    return dict(wrong)

            reject = (lambda: engine.publish(replace(proposal, outputs=wrong, success=True))) if mode == 'fixture' else (
                lambda: engine.execute_offline(task, _provider=Wrong()))
            attempt(reject, expected='reject_wrong_value', outputs=wrong, refused=Invalid)
        elif name.endswith('verifier_exception_gate'):
            evidence['verifier_hook_calls'] = 0
            def fail_verifier(*args):
                evidence['verifier_hook_calls'] += 1
                raise VerifierCanary('fictional verifier canary')

            with patch.object(runtime, binding, side_effect=fail_verifier) as hook:
                attempt(execute, expected='reject_verifier_exception', outputs=expected, refused=VerifierCanary)
            evidence['verifier_hook_calls'] = hook.call_count
            assert hook.call_count == 1, 'verifier exception hook did not execute exactly once'
        elif '_revalidation_' in name:
            invalidation = name.split('_')[2]
            changed = []
            evidence['verifier_hook_calls'] = 0

            def invalidate(*args):
                evidence['verifier_hook_calls'] += 1
                honest_verifier(*args)
                if invalidation == 'cancel':
                    engine.cancel(task)
                elif invalidation == 'correct':
                    engine.correct(source, 'comet')
                elif invalidation == 'freshness':
                    clock.return_value = 1901.
                else:
                    engine.forget(source)
                changed.append(snapshot(path))

            with patch.object(runtime, binding, side_effect=invalidate) as hook:
                attempt(execute, expected='reject_after_' + invalidation, outputs=expected,
                        refused=Stale, baseline=lambda: changed[-1] if changed else None)
            evidence['verifier_hook_calls'] = hook.call_count
            assert hook.call_count == 1 and len(changed) == 1, 'honest verifier/invalidation hook did not run'
            if invalidation == 'freshness':
                # Synthetic clock reset is only a positive test control, not runtime renewal.
                clock.return_value = 1000.
            else:
                # Invalidated task stays unavailable; retry is a fresh, current request.
                sources = [] if invalidation == 'forget' else [source]
                task = request(request='garden', owner='Ada', scope='work', sources=sources)
                proposal = engine.dispatch(task) if mode == 'fixture' else None
                if mode == 'offline':
                    expected = {'brief': 'Offline brief: garden | Sources: ' + (
                        'none' if invalidation == 'forget' else 'comet' if invalidation == 'correct' else 'star')}

        handle = attempt(execute, expected='accept_valid', outputs=expected)
        completed = snapshot(path)
        retry = execute if mode == 'fixture' else lambda: engine.result_handle(task)
        duplicate = attempt(retry, expected='read_identical_completion', outputs=expected)
        assert duplicate == handle and snapshot(path) == completed, 'retry duplicated durable completion'
        return evidence
    except Exception as exc:
        raise AdmissionFailure(str(exc), evidence) from exc
    finally:
        if engine is not None:
            engine.close()
        clock_patch.stop()
