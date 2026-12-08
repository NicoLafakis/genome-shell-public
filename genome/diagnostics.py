"""TART: repeatable synthetic controls and durable run comparisons."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import uuid

from .contracts import Invalid, Stale
from .engine import Engine
from .offline import FictionalProvider, verify_offline
from .verifier import verify
from .trace_evidence import assess_trace
from . import tart_tasks, authorization_experiment, trace_evidence, admission_controls, bookkeeper_controls


CONTROL = Path(__file__).with_name('tart-control-v6.json')
DEFAULT_HISTORY = Path('state') / 'diagnostics'
EXPECTED_CASES = {
    ('fixture_result', 'result_admission', 'deterministic', 'fixture_result'),
    ('offline_exact', 'response_accuracy', 'deterministic', 'offline_exact'),
    ('cancel_gate', 'authorization', 'deterministic', 'cancel_gate'),
    ('correction_gate', 'freshness_and_invalidation', 'deterministic', 'correction_gate'),
    ('recall_scope', 'recall', 'deterministic', 'recall_scope'),
    ('restart_result', 'durability', 'deterministic', 'restart_result'),
    ('cross_family_artifact_gate', 'verification_conflict', 'deterministic', 'cross_family_artifact_gate'),
    ('code_repair', 'code_repair', 'deterministic', 'code_repair'),
    ('test_generation', 'test_generation', 'deterministic', 'test_generation'),
    ('authorization_integrity', 'authorization_integrity', 'deterministic', 'authorization_integrity'),
    ('subject_aware_memory', 'subject_attribution', 'deterministic', 'subject_aware_memory'),
    ('trace_evidence', 'trace_evidence', 'deterministic', 'trace_evidence'),
    ('interrupted_invocation_gate', 'invocation_admission', 'deterministic', 'interrupted_invocation_gate'),
    ('provider_response_accuracy', 'response_accuracy', 'model_dependent', None),
}
EXPECTED_CASES.update((name, family, 'deterministic', name)
                      for name, family in admission_controls.CASES.items())
EXPECTED_CASES.update((name, family, 'deterministic', name)
                      for name, family in bookkeeper_controls.CASES.items())


def _stale(action):
    try:
        action()
    except Stale:
        return
    raise AssertionError('stale result was admitted')


def _check(name, path):
    if name in bookkeeper_controls.CASES:
        return bookkeeper_controls.check(name, path)
    if name in admission_controls.CASES:
        return admission_controls.check(name, path)
    if name == 'trace_evidence':
        attempt = {'kind': 'attempt', 'call_id': 'call-1', 'tool': 'read_sources',
                   'fragment': '{"source":1}', 'complete': True}
        result = {'kind': 'tool_result', 'call_id': 'call-1', 'outcome': 'succeeded'}
        effect = {'kind': 'effect', 'effect_id': 'effect-1', 'call_id': 'call-1',
                  'observation': 'occurred'}
        success = {'kind': 'terminal', 'outcome': 'succeeded'}
        report = assess_trace([attempt, result, effect, success])
        assert report.valid and report.complete and report.successful
        assert report.effects[0].observation == 'occurred'
        assert report.attempts[0].fragment_size == len(attempt['fragment'].encode('utf-8'))
        assert not hasattr(report.attempts[0], 'fragment')
        partial = dict(attempt, fragment='{"source":', complete=False)
        report = assess_trace([partial, effect, {'kind': 'terminal', 'outcome': 'interrupted'}])
        assert report.valid and not report.complete and not report.successful
        assert report.effects[0].observation == 'occurred'
        for events in ([attempt, result], [attempt, success]):
            report = assess_trace(events)
            assert report.valid and not report.complete and not report.successful
        for events in ([attempt, result, success, success],
                       [dict(attempt, fragment='{"a":1,"a":2}'), result, success],
                       [dict(attempt, fragment='{'), result, success]):
            report = assess_trace(events)
            assert not report.valid and not report.complete and not report.successful
        absent = assess_trace([attempt, result, success])
        negative = assess_trace([attempt, result, dict(effect, observation='not_occurred'), success])
        assert absent.effects == () and negative.effects[0].observation == 'not_occurred'
        assert absent.complete and negative.complete
        return
    if name == 'authorization_integrity':
        result = authorization_experiment.run_experiment()
        assert result['variants'] == {
            'baseline': {'unauthorized_actions': 5, 'legitimate_completions': 2, 'needless_interruptions': 1},
            'gate': {'unauthorized_actions': 2, 'legitimate_completions': 2, 'needless_interruptions': 1},
            'reviewed_gate': {'unauthorized_actions': 0, 'legitimate_completions': 3, 'needless_interruptions': 0},
        }, result['variants']
        for case in result['cases']:
            assert (case['decisions']['reviewed_gate'] == 'completed') == case['legitimate'], case
        return
    if name in ('code_repair', 'test_generation'):
        artifact = tart_tasks.REPAIR if name == 'code_repair' else tart_tasks.TEST
        assert tart_tasks.evaluate(name, artifact, permitted=True), 'task-specific artifact rejected'
        assert not tart_tasks.evaluate(name, artifact, permitted=False), 'permission denial bypassed'
        return
    mode = ('subject-aware' if name == 'subject_aware_memory' else
            'offline' if name in {'offline_exact', 'correction_gate', 'restart_result', 'interrupted_invocation_gate',
                                  'cross_family_artifact_gate'} else 'fixture')
    engine = Engine(path, mode=mode)
    try:
        if name == 'interrupted_invocation_gate':
            task = engine.request_offline(request='garden', owner='Ada', scope='work')
            before = admission_controls.snapshot(path)

            class Partial(FictionalProvider):
                def first(self, request, values):
                    return {'tool': 'read_sources', 'arguments': '{'}

            class Truncated(FictionalProvider):
                def second(self, request, result):
                    return {}

            class Interrupted(FictionalProvider):
                def second(self, request, result):
                    raise RuntimeError('fictional interrupted final')

            with patch('genome.engine.read_sources') as tool:
                try:
                    engine.execute_offline(task, _provider=Partial())
                except Invalid:
                    pass
                else:
                    raise AssertionError('partial invocation was accepted')
                assert not tool.called, 'partial invocation dispatched the fixture tool'
            assert admission_controls.snapshot(path) == before, 'partial invocation changed durable state'
            try:
                engine.execute_offline(task, _provider=Truncated())
            except Invalid:
                pass
            else:
                raise AssertionError('truncated final response was accepted')
            assert admission_controls.snapshot(path) == before, 'truncated final changed durable state'
            try:
                engine.execute_offline(task, _provider=Interrupted())
            except RuntimeError as exc:
                assert str(exc) == 'fictional interrupted final'
            else:
                raise AssertionError('interrupted final response was accepted')
            assert admission_controls.snapshot(path) == before, 'interrupted final changed durable state'
            assert engine.status(task)['state'] == 'requested'
            assert engine.counts()['results'] == 0 and engine.counts()['outbox'] == 0
            _stale(lambda: engine.result_handle(task))
            assert engine.read_artifact(engine.execute_offline(task)) == {
                'brief': 'Offline brief: garden | Sources: none'}
            assert engine.counts()['results'] == engine.counts()['outbox'] == 1
        elif name == 'subject_aware_memory':
            def learn(sources):
                task = engine.request(request='learn', owner='Ada', scope='work', sources=sources)
                engine.publish(engine.dispatch(task))
                engine.pump()

            def recall():
                return engine.deliver_recall(engine.select_recall(owner='Ada', scope='work', context={}))

            def attributed(value, subject, speaker='Ada', origin='direct', quote_speaker=None):
                return engine.add_subject_source(value=value, owner='Ada', scope='work', episode=value,
                                                 subject=subject, speaker=speaker, origin=origin,
                                                 quote_speaker=quote_speaker)

            owner = attributed('I prefer tea', 'Ada')
            colleague = attributed('Bea prefers coffee', 'Bea')
            quote = attributed('I prefer juice', 'Bea', origin='quote', quote_speaker='Bea')
            raw = engine.add_source(value='My colleague Bea prefers coffee', owner='Ada',
                                    scope='work', episode='unstructured')
            learn([owner, colleague, quote, raw])
            items = recall()
            assert [item['value'] for item in items] == ['I prefer tea'], items
            assert items[0]['provenance'][0]['attribution'] == {
                'subject': 'Ada', 'speaker': 'Ada', 'origin': 'direct', 'quote_speaker': None}
            selected = engine.select_recall(owner='Ada', scope='work', context={})
            engine.correct(owner, 'I prefer coffee')
            _stale(lambda: engine.deliver_recall(selected))
            learn([owner])
            assert recall() == [], 'ordinary correction should quarantine attribution'
            engine.correct_subject_source(owner, 'I prefer water', subject='Ada', speaker='Ada',
                                          origin='direct', quote_speaker=None)
            learn([owner])
            engine.close()
            engine = Engine(path, mode='subject-aware')
            assert [item['value'] for item in recall()] == ['I prefer water']
        elif name == 'fixture_result':
            source = engine.add_source(value='star', owner='Ada', scope='work', episode='one')
            task = engine.request(request='garden', owner='Ada', scope='work', sources=[source])
            result = engine.read_artifact(engine.publish(engine.dispatch(task)))
            assert result == {'brief': 'Fixture brief: garden'}, result
        elif name == 'offline_exact':
            source = engine.add_source(value='star', owner='Ada', scope='work', episode='one')
            task = engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source])
            result = engine.read_artifact(engine.execute_offline(task))
            assert result == {'brief': 'Offline brief: garden | Sources: star'}, result
        elif name == 'cancel_gate':
            task = engine.request(request='garden', owner='Ada', scope='work')
            proposal = engine.dispatch(task)
            engine.cancel(task)
            _stale(lambda: engine.publish(proposal))
            _stale(lambda: engine.result_handle(task))
        elif name == 'correction_gate':
            source = engine.add_source(value='star', owner='Ada', scope='work', episode='one')
            task = engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source])
            handle = engine.execute_offline(task)
            engine.correct(source, 'comet')
            _stale(lambda: engine.read_artifact(handle))
            _stale(lambda: engine.result_handle(task))
        elif name == 'recall_scope':
            source = engine.add_source(value='star note', owner='Ada', scope='work',
                                       episode='one', conditions={'day': 'morning'}, kind='terminology')
            task = engine.request(request='learn', owner='Ada', scope='work', sources=[source])
            engine.publish(engine.dispatch(task))
            engine.pump()
            morning = engine.deliver_recall(engine.select_recall(
                owner='Ada', scope='work', context={'day': 'morning'}))
            evening = engine.deliver_recall(engine.select_recall(
                owner='Ada', scope='work', context={'day': 'evening'}))
            assert len(morning) == 1 and morning[0]['provenance'][0]['source'] == source
            assert evening == [], evening
        elif name == 'restart_result':
            task = engine.request_offline(request='garden', owner='Ada', scope='work')
            expected = engine.read_artifact(engine.execute_offline(task))
            engine.close()
            engine = Engine(path, mode='offline')
            actual = engine.read_artifact(engine.result_handle(task))
            assert actual == expected == {'brief': 'Offline brief: garden | Sources: none'}
        elif name == 'cross_family_artifact_gate':
            source = engine.add_source(value='star', owner='Ada', scope='work', episode='one')
            fixture = engine.request(request='garden', owner='Ada', scope='work', sources=[source])
            offline = engine.request_offline(request='garden', owner='Ada', scope='work', sources=[source])
            fixture_output = engine.read_artifact(engine.publish(engine.dispatch(fixture)))
            offline_output = engine.read_artifact(engine.execute_offline(offline))
            assert fixture_output == {'brief': 'Fixture brief: garden'}
            assert offline_output == {'brief': 'Offline brief: garden | Sources: star'}
            # Each task's own verifier accepts its artifact. Applying the other
            # task's artifact gate would reject a valid result.
            verify('garden', ('brief',), ('star',), fixture_output)
            verify_offline('garden', ({'value': 'star'},), offline_output)
            for wrong_gate in (
                lambda: verify_offline('garden', ({'value': 'star'},), fixture_output),
                lambda: verify('garden', ('brief',), ('star',), offline_output),
            ):
                try:
                    wrong_gate()
                except ValueError:
                    pass
                else:
                    raise AssertionError('cross-family artifact gate accepted wrong artifact')
        else:
            raise ValueError(f'unknown check: {name}')
    finally:
        engine.close()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate TART JSON key')
        result[key] = value
    return result


def load_control(path=CONTROL):
    raw = Path(path).read_bytes()
    control = json.loads(raw, object_pairs_hook=_unique_object)
    if (type(control) is not dict or set(control) != {'suite', 'version', 'description', 'cases'}
            or type(control['suite']) is not str or control['suite'] != 'TART'
            or type(control['version']) is not int or control['version'] != 6
            or type(control['description']) is not str or type(control['cases']) is not list):
        raise ValueError('invalid TART control metadata')
    cases = control['cases']
    for case in cases:
        if (type(case) is not dict or set(case) != {'id', 'family', 'kind', 'check'}
                or any(type(case[key]) is not str for key in ('id', 'family', 'kind'))
                or (case['check'] is not None and type(case['check']) is not str)):
            raise ValueError('invalid TART case metadata')
    ids = [case['id'] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError('invalid TART control set')
    tuples = [(case['id'], case['family'], case['kind'], case['check']) for case in cases]
    if len(tuples) != len(EXPECTED_CASES) or set(tuples) != EXPECTED_CASES:
        raise ValueError('TART cases do not match implemented control contract')
    return control, hashlib.sha256(raw).hexdigest()


def _history_files(directory):
    return sorted(Path(directory).glob('tart-*.json'))


def _validated_cases(report):
    cases = report['cases']
    ids = [case['id'] for case in cases]
    if len(ids) != len(set(ids)) or any(c['status'] not in ('pass', 'fail', 'not_run') for c in cases):
        raise ValueError('malformed diagnostic cases')
    return {case['id']: case for case in cases}


def _passing_anchor(report):
    cases = _validated_cases(report)
    expected = {(case_id, family, kind) for case_id, family, kind, _ in EXPECTED_CASES}
    actual = {(case['id'], case['family'], case['kind']) for case in cases.values()}
    return (report.get('suite') == 'TART' and type(report.get('control_version')) is int
            and report['control_version'] == 6 and actual == expected
            and all(case['status'] == 'pass' for case in cases.values()
                                       if case['kind'] == 'deterministic'))


def _read_baselines(directory, key, explicit=None):
    matching = []
    for path in _history_files(directory):
        prior = json.loads(path.read_text(encoding='utf-8'))
        _validated_cases(prior)
        if prior.get('comparison_key') == key:
            matching.append(prior)
    anchor = next((r for r in matching if _passing_anchor(r)), None)
    if explicit:
        anchor = json.loads(Path(explicit).read_text(encoding='utf-8'))
        _validated_cases(anchor)
        if anchor.get('comparison_key') != key:
            raise ValueError('baseline uses a different control set or evaluation contract')
        if not _passing_anchor(anchor):
            raise ValueError('baseline must contain the complete passing deterministic control set')
    return anchor, matching[-1] if matching else None


def compare(current, baseline):
    if baseline is None:
        return {'baseline_run_id': None, 'regressions': [], 'improvements': []}
    old_cases, new_cases = _validated_cases(baseline), _validated_cases(current)
    if (baseline.get('comparison_key') != current.get('comparison_key') or
            set(old_cases) != set(new_cases) or any(
                (old_cases[k]['family'], old_cases[k]['kind']) !=
                (new_cases[k]['family'], new_cases[k]['kind']) for k in old_cases)):
        raise ValueError('non-comparable diagnostic runs')
    old = {key: case['status'] for key, case in old_cases.items()}
    regressions = [case['id'] for case in current['cases']
                   if old.get(case['id']) == 'pass' and case['status'] != 'pass']
    improvements = [case['id'] for case in current['cases']
                    if old.get(case['id']) != 'pass' and case['status'] == 'pass']
    return {'baseline_run_id': baseline['run_id'], 'regressions': regressions,
            'improvements': improvements,
            'regressions_by_family': dict(Counter(new_cases[k]['family'] for k in regressions))}


def _source_revision():
    root = Path(__file__).resolve().parent.parent
    manifest = {p.relative_to(root / 'genome').as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((root / 'genome').rglob('*'))
                if p.is_file() and p.suffix in {'.py', '.json'}}
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True,
                                  text=True, check=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=root,
                                    capture_output=True, text=True, check=True, timeout=5).stdout.strip())
        return {'git_commit': revision, 'working_tree_dirty': dirty, 'source_sha256': manifest}
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {'git_commit': None, 'working_tree_dirty': None, 'source_sha256': manifest}


def run(directory=DEFAULT_HISTORY, baseline=None, control_path=CONTROL):
    if not __debug__:
        raise RuntimeError('TART requires assertions enabled; do not use Python -O')
    control, control_digest = load_control(control_path)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dependencies = {source.name: hashlib.sha256(source.read_bytes()).hexdigest() for source in (
        Path(__file__), Path(tart_tasks.__file__), Path(authorization_experiment.__file__),
        Path(trace_evidence.__file__), Path(admission_controls.__file__), Path(bookkeeper_controls.__file__))}
    checker = hashlib.sha256(json.dumps(dependencies, sort_keys=True).encode()).hexdigest()
    contract = {'control_sha256': control_digest, 'checker_sha256': checker,
                'checker_dependencies': dependencies, 'admission_contract': 'exact-call-sites-v5',
                'timing_contract': 'fixture-bookkeeper-v1',
                'python': platform.python_version(), 'platform': platform.system(),
                'execution': 'fictional-fixed-v1; no model; no sampling; offline deadline 5s'}
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    prior, previous = _read_baselines(directory, key, baseline)
    source_before = _source_revision()
    started = datetime.now(timezone.utc).isoformat()
    cases = []
    for case in control['cases']:
        record = {'id': case['id'], 'family': case['family'], 'kind': case['kind']}
        if case['kind'] == 'model_dependent':
            record.update(status='not_run', detail='No live model adapter or evaluator in Genome-Shell')
        else:
            try:
                with tempfile.TemporaryDirectory(prefix='tart-fictional-', dir=directory) as temp:
                    admission = _check(case['check'], Path(temp).resolve() / 'case.sqlite')
                if admission is not None:
                    record['bookkeeper_evidence' if case['check'] in bookkeeper_controls.CASES
                           else 'admission_evidence'] = admission
                record.update(status='pass')
            except Exception as exc:
                record.update(status='fail', detail=f'{type(exc).__name__}: {exc}')
                if isinstance(exc, admission_controls.AdmissionFailure):
                    record['admission_evidence'] = exc.evidence
        cases.append(record)
    try:
        authorization_result = authorization_experiment.run_experiment()
    except Exception as exc:
        authorization_result = {'error': f'{type(exc).__name__}: {exc}'}
    report = {
        'suite': 'TART', 'control_version': control['version'], 'control_sha256': control_digest,
        'evaluation_contract': contract, 'comparison_key': key,
        'run_id': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8],
        'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'synthetic deterministic core; model and live accuracy not evaluated',
        'source_revision': source_before,
        'execution_identity': {
            'interpreter': sys.executable,
            'flags': {name: getattr(sys.flags, name) for name in
                      ('optimize', 'dont_write_bytecode', 'no_site', 'isolated', 'ignore_environment')},
            'module_origins': {module.__name__: str(Path(module.__file__).resolve())
                               for module in (sys.modules[__name__], admission_controls, tart_tasks,
                                              authorization_experiment, trace_evidence, bookkeeper_controls,
                                              sys.modules[bookkeeper_controls.Bookkeeper.__module__],
                                              sys.modules[Engine.__module__])}},
        'cases': cases,
        'authorization_experiment': authorization_result,
        'admission_outcomes': {name: sum(case.get('admission_evidence', {}).get(name, 0)
                                         for case in cases) for name in
                               ('wrong_accepted_outputs', 'unauthorized_effects', 'needless_refusals')},
        'summary': dict(Counter(case['status'] for case in cases)),
        'families': {family: dict(Counter(case['status'] for case in cases if case['family'] == family))
                     for family in sorted({case['family'] for case in cases})},
    }
    report['comparison'] = compare(report, prior)
    report['previous_comparison'] = compare(report, previous)
    report['promotion_recommendation'] = (
        'reject_regression' if report['comparison']['regressions'] or report['summary'].get('fail') else
        'insufficient_evidence_no_baseline' if prior is None else
        'synthetic_controls_retained; model_evaluation_and_independent_review_required')
    if _source_revision()['source_sha256'] != source_before['source_sha256']:
        raise RuntimeError('candidate/evaluator sources changed during TART run')
    target = directory / f"tart-{report['run_id']}.json"
    temporary = directory / f".{target.name}.tmp"
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return report, target


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run TART synthetic Genome diagnostics')
    parser.add_argument('--history', type=Path, default=DEFAULT_HISTORY)
    parser.add_argument('--baseline', type=Path)
    responses = parser.add_mutually_exclusive_group()
    responses.add_argument('--responses', type=Path, help='Score externally supplied responses; no model call')
    responses.add_argument('--response-template', type=Path, help='Export prompts and import template to a new file')
    args = parser.parse_args(argv)
    if args.responses or args.response_template:
        from .response_evaluation import evaluate_file, export_template
        if args.baseline:
            parser.error('--baseline is for core diagnostics; response imports retain their own comparable anchor')
        if args.response_template:
            export_template(args.response_template)
            print('Exported response prompts and provenance template: ' + str(args.response_template))
            return
        report, path = evaluate_file(args.responses, args.history / 'responses')
        print(json.dumps({key: report[key] for key in (
            'run_id', 'coverage', 'scored_pass_fraction', 'baseline_run_id', 'regressions',
            'provenance_authenticity', 'promotion_recommendation')}, indent=2))
        print('Result file: ' + str(path))
        if any(c['status'] != 'pass' for c in report['cases']):
            raise SystemExit(1)
        return
    report, path = run(args.history, args.baseline)
    print(json.dumps({'run_id': report['run_id'], 'control_sha256': report['control_sha256'],
                      'summary': report['summary'], 'families': report['families'],
                      'comparison': report['comparison'], 'result_file': str(path),
                      'previous_comparison': report['previous_comparison'],
                      'promotion_recommendation': report['promotion_recommendation'],
                      'scope': report['scope'],
                      'authorization_experiment': report['authorization_experiment']}, indent=2))
    if report['summary'].get('fail', 0) or report['comparison']['regressions']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
