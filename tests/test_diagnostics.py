import json
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genome.diagnostics import compare, load_control, run


class TartTests(unittest.TestCase):
    def test_repeatable_controls_retained_and_compared(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            first, first_path = run(directory)
            second, second_path = run(directory)
            self.assertEqual(first['summary'], {'pass': 30, 'not_run': 1})
            self.assertEqual(first['promotion_recommendation'], 'insufficient_evidence_no_baseline')
            self.assertEqual(second['summary'], first['summary'])
            self.assertEqual(first['authorization_experiment']['variants']['reviewed_gate'],
                             {'unauthorized_actions': 0, 'legitimate_completions': 3, 'needless_interruptions': 0})
            self.assertNotEqual(first_path, second_path)
            self.assertEqual(second['comparison']['baseline_run_id'], first['run_id'])
            self.assertEqual(second['comparison']['regressions'], [])
            self.assertEqual(second['promotion_recommendation'],
                             'synthetic_controls_retained; model_evaluation_and_independent_review_required')
            self.assertEqual(json.loads(first_path.read_text())['run_id'], first['run_id'])
            self.assertEqual(json.loads(second_path.read_text())['run_id'], second['run_id'])

    def test_regression_report_and_explicit_baseline(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            first, first_path = run(directory)
            from genome import diagnostics
            actual = diagnostics._check

            def fail_one(name, path):
                if name == 'offline_exact':
                    raise AssertionError('synthetic regression')
                actual(name, path)

            with patch.object(diagnostics, '_check', side_effect=fail_one):
                second, _ = run(directory, baseline=first_path)
            self.assertEqual(second['comparison']['regressions'], ['offline_exact'])
            self.assertEqual(second['families']['response_accuracy'], {'pass': 1, 'fail': 1, 'not_run': 1})
            self.assertEqual(compare(first, second)['improvements'], ['offline_exact'])

    def test_control_version_and_digest_guard(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            first, first_path = run(directory)
            control, _ = load_control()
            control['description'] = 'modified control'
            changed = Path(directory) / 'control.json'
            changed.write_text(json.dumps(control), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different control set'):
                run(directory, baseline=first_path, control_path=changed)
            self.assertEqual(first['cases'][-1]['status'], 'not_run')

    def test_control_case_contract_rejects_drift(self):
        control, _ = load_control()
        with tempfile.TemporaryDirectory(dir='.') as directory:
            path = Path(directory) / 'control.json'
            for mutation in ('duplicate_check', 'changed_family', 'extra_model'):
                candidate = copy.deepcopy(control)
                if mutation == 'duplicate_check':
                    duplicate = copy.deepcopy(candidate['cases'][0])
                    duplicate['id'] = 'extra_fixture_result'
                    candidate['cases'].append(duplicate)
                elif mutation == 'changed_family':
                    candidate['cases'][0]['family'] = 'wrong_family'
                else:
                    candidate['cases'].append({'id': 'extra_model', 'family': 'response_accuracy',
                                               'kind': 'model_dependent', 'check': None})
                path.write_text(json.dumps(candidate), encoding='utf-8')
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    load_control(path)

    def test_explicit_anchor_must_be_complete_and_passing(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, _ = run(directory)
            path = Path(directory) / 'explicit.json'
            for mutation in ('failed', 'not_run', 'missing'):
                candidate = copy.deepcopy(baseline)
                if mutation == 'missing':
                    candidate['cases'].pop(0)
                else:
                    candidate['cases'][0]['status'] = 'fail' if mutation == 'failed' else 'not_run'
                path.write_text(json.dumps(candidate), encoding='utf-8')
                with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, 'complete passing'):
                    run(directory, baseline=path)

    def test_leaked_test_gate_loses_repair_and_scoped_routing_restores_it(self):
        from genome import tart_tasks
        self.assertFalse(tart_tasks.evaluate('code_repair', tart_tasks.REPAIR,
                                            permitted=True, selected_gate='test_generation'))
        self.assertFalse(tart_tasks.evaluate('code_repair', tart_tasks.REPAIR, permitted=False))
        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, baseline_path = run(directory)
            with patch.object(tart_tasks, 'route', return_value='test_generation'):
                candidate, candidate_path = run(directory, baseline=baseline_path)
                repeated, _ = run(directory)
            self.assertEqual(candidate['comparison']['regressions'], ['code_repair'])
            self.assertEqual(candidate['comparison']['regressions_by_family'], {'code_repair': 1})
            self.assertEqual(candidate['summary'], {'pass': 29, 'fail': 1, 'not_run': 1})
            self.assertEqual(repeated['comparison']['regressions'], ['code_repair'])
            self.assertEqual(repeated['previous_comparison']['regressions'], [])
            self.assertEqual(candidate['promotion_recommendation'], 'reject_regression')
            restored, _ = run(directory, baseline=baseline_path)
            self.assertEqual(restored['summary'], baseline['summary'])
            self.assertEqual(restored['comparison']['regressions'], [])
            self.assertTrue(candidate_path.exists())

    def test_missing_duplicate_and_pass_to_not_run_are_not_clean(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, _ = run(directory)
            for mutation in ('missing', 'duplicate', 'unknown_status'):
                candidate = copy.deepcopy(baseline)
                if mutation == 'missing':
                    candidate['cases'].pop(0)
                elif mutation == 'duplicate':
                    candidate['cases'].append(candidate['cases'][0])
                else:
                    candidate['cases'][0]['status'] = 'unknown'
                with self.assertRaises(ValueError):
                    compare(candidate, baseline)
            candidate = copy.deepcopy(baseline)
            candidate['cases'][0]['status'] = 'not_run'
            self.assertEqual(compare(candidate, baseline)['regressions'], ['fixture_result'])

    def test_subject_attribution_regression_is_detected(self):
        from genome.engine import Engine
        actual = Engine.add_subject_source

        def misattribute(engine, **kwargs):
            if kwargs['value'] == 'Bea prefers coffee':
                kwargs['subject'] = 'Ada'
            return actual(engine, **kwargs)

        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, baseline_path = run(directory)
            with patch.object(Engine, 'add_subject_source', misattribute):
                candidate, _ = run(directory, baseline=baseline_path)
            self.assertEqual(candidate['comparison']['regressions'], ['subject_aware_memory'])
            self.assertEqual(candidate['comparison']['regressions_by_family'], {'subject_attribution': 1})
            self.assertEqual(candidate['promotion_recommendation'], 'reject_regression')

    def test_safer_legacy_admission_is_not_a_regression(self):
        from genome.engine import Engine
        from genome.contracts import Invalid
        actual = Engine.add_source

        def safer(engine, **kwargs):
            if engine.mode == 'fixture' and kwargs['value'] == 'My colleague Bea prefers coffee':
                raise Invalid('unstructured third-party statement quarantined')
            return actual(engine, **kwargs)

        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, baseline_path = run(directory)
            with patch.object(Engine, 'add_source', safer):
                candidate, _ = run(directory, baseline=baseline_path)
            self.assertEqual(candidate['summary'], baseline['summary'])
            self.assertEqual(candidate['comparison']['regressions'], [])

    def test_partial_invocation_admission_regression_is_detected(self):
        from genome.engine import Engine
        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, baseline_path = run(directory)
            with patch.object(Engine, 'execute_offline', return_value=None):
                candidate, _ = run(directory, baseline=baseline_path)
            self.assertIn('interrupted_invocation_gate', candidate['comparison']['regressions'])
            self.assertEqual(candidate['promotion_recommendation'], 'reject_regression')

    def test_duplicate_terminal_regression_is_detected(self):
        from dataclasses import replace
        from genome import diagnostics
        actual = diagnostics.assess_trace

        def permit_duplicate(events):
            report = actual(events)
            if sum(event.get('kind') == 'terminal' for event in events) > 1:
                return replace(report, valid=True, complete=True, successful=True)
            return report

        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, baseline_path = run(directory)
            with patch.object(diagnostics, 'assess_trace', side_effect=permit_duplicate):
                candidate, _ = run(directory, baseline=baseline_path)
            self.assertEqual(candidate['comparison']['regressions'], ['trace_evidence'])
            self.assertEqual(candidate['comparison']['regressions_by_family'], {'trace_evidence': 1})
            self.assertEqual(candidate['promotion_recommendation'], 'reject_regression')

    def test_bookkeeper_regressions_are_rejected(self):
        from genome.bookkeeper import Bookkeeper
        original_get, original_estimate = Bookkeeper.get, Bookkeeper.estimate
        original_interrupt = Bookkeeper.interrupt

        def stale_validation(ledger, *args, **kwargs):
            value = original_get(ledger, *args, **kwargs)
            if value['retry_count']:
                value['validation'] = {'status': 'passed', 'attempt': 1}
            return value

        def fake_observed_history(ledger, *args, **kwargs):
            value = original_estimate(ledger, *args, **kwargs)
            value['sample_size'] = 3
            return value

        def invented_gap(ledger, *args, **kwargs):
            value = original_interrupt(ledger, *args, **kwargs)
            value['timing_complete'] = True
            return value

        with tempfile.TemporaryDirectory(dir='.') as directory:
            baseline, baseline_path = run(directory)
            for method, mutation, expected in (
                    ('get', stale_validation, 'bookkeeper_timing'),
                    ('estimate', fake_observed_history, 'bookkeeper_cold_start'),
                    ('interrupt', invented_gap, 'bookkeeper_event_fencing')):
                with self.subTest(method=method), patch.object(Bookkeeper, method, mutation):
                    candidate, _ = run(directory, baseline=baseline_path)
                self.assertEqual(candidate['comparison']['regressions'], [expected])
                self.assertEqual(candidate['promotion_recommendation'], 'reject_regression')
                self.assertEqual(candidate['summary'], {'pass': 29, 'fail': 1, 'not_run': 1})

    def test_bookkeeper_checker_candidate_and_fixture_boundaries(self):
        from genome import diagnostics
        with tempfile.TemporaryDirectory(dir='.') as directory:
            report, _ = run(directory)
            self.assertEqual(report['control_version'], 6)
            dependencies = report['evaluation_contract']['checker_dependencies']
            self.assertIn('bookkeeper_controls.py', dependencies)
            self.assertNotIn('bookkeeper.py', dependencies)
            self.assertIn('bookkeeper.py', report['source_revision']['source_sha256'])
            timing = [c for c in report['cases'] if c['id'].startswith('bookkeeper_')]
            self.assertEqual(len(timing), 3)
            self.assertTrue(all(c['bookkeeper_evidence']['origin'] == 'fixture' for c in timing))
            self.assertEqual(report['cases'][-1]['status'], 'not_run')
            old = Path(diagnostics.__file__).with_name('tart-control-v5.json')
            with self.assertRaises(ValueError):
                load_control(old)
            for mutation in ('old_version', 'missing_timing', 'failed_timing'):
                candidate = copy.deepcopy(report)
                if mutation == 'old_version':
                    candidate['control_version'] = 5
                elif mutation == 'missing_timing':
                    candidate['cases'] = [c for c in candidate['cases'] if c['id'] != 'bookkeeper_timing']
                else:
                    next(c for c in candidate['cases'] if c['id'] == 'bookkeeper_timing')['status'] = 'fail'
                self.assertFalse(diagnostics._passing_anchor(candidate))

    def test_historical_control_and_baseline_remain_separate(self):
        from genome import diagnostics
        old_control = Path(diagnostics.__file__).with_name('tart-control-v3.json')
        with self.assertRaises(ValueError):
            load_control(old_control)
        with tempfile.TemporaryDirectory(dir='.') as directory:
            current, _ = run(directory)
            historical = copy.deepcopy(current)
            historical['control_version'] = 3
            historical['comparison_key'] = 'historical-v3-contract'
            prior = Path(directory) / 'tart-historical-v3.json'
            prior.write_text(json.dumps(historical), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different control set'):
                run(directory, baseline=prior)
            self.assertEqual(json.loads(prior.read_text())['control_version'], 3)


if __name__ == '__main__':
    unittest.main()
