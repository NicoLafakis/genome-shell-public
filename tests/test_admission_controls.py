"""Admission controls exercise Engine call sites, never candidate test discovery."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genome import diagnostics


REQUIRED = {
    f'{mode}_{suffix}'
    for mode in ('fixture', 'offline')
    for suffix in ('wrong_result_gate', 'verifier_exception_gate',
                   'revalidation_cancel_gate', 'revalidation_correct_gate', 'revalidation_freshness_gate',
                   'revalidation_forget_gate')
} | {'fixture_owner_acceptance_gate', 'offline_unicode_exact'}


class AdmissionControls(unittest.TestCase):
    def test_v6_control_ids_and_positive_results(self):
        control, _ = diagnostics.load_control()
        self.assertEqual(control['version'], 6)
        self.assertLessEqual(REQUIRED, {case['id'] for case in control['cases']})
        with tempfile.TemporaryDirectory() as directory:
            report, _ = diagnostics.run(directory)
        self.assertEqual(report['summary'], {'pass': 30, 'not_run': 1})
        for case in report['cases']:
            if case['id'] in REQUIRED:
                self.assertTrue(case['admission_evidence']['attempts'])

    def test_bypassed_engine_bindings_fail_required_wrong_result_cases(self):
        for mode, binding in (('fixture', 'verify'), ('offline', 'verify_offline')):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                with patch('genome.engine.' + binding, return_value=None):
                    report, _ = diagnostics.run(directory)
                cases = {case['id']: case for case in report['cases']}
                self.assertIn(mode + '_wrong_result_gate', cases)
                self.assertEqual(cases[mode + '_wrong_result_gate']['status'], 'fail')
                self.assertEqual(cases[mode + '_wrong_result_gate']['admission_evidence']
                                 ['wrong_accepted_outputs'], 1)

    def test_exact_control_metadata_and_duplicate_keys(self):
        control, _ = diagnostics.load_control()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'control.json'
            for value in (True, 6.0, '6', None):
                candidate = copy.deepcopy(control)
                candidate['version'] = value
                path.write_text(json.dumps(candidate), encoding='utf-8')
                with self.subTest(version=value), self.assertRaises(ValueError):
                    diagnostics.load_control(path)
            for field, value in (('id', []), ('family', True), ('check', {}), ('kind', 1)):
                candidate = copy.deepcopy(control)
                candidate['cases'][0][field] = value
                path.write_text(json.dumps(candidate), encoding='utf-8')
                with self.subTest(field=field), self.assertRaises(ValueError):
                    diagnostics.load_control(path)
            path.write_text(json.dumps(control).replace('"version": 6',
                            '"version": 5, "version": 6'), encoding='utf-8')
            with self.assertRaises(ValueError):
                diagnostics.load_control(path)

    def test_fingerprint_declares_evaluator_and_candidate_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            report, _ = diagnostics.run(directory)
        dependencies = report['evaluation_contract']['checker_dependencies']
        self.assertEqual(set(dependencies), {'diagnostics.py', 'admission_controls.py',
                         'tart_tasks.py', 'authorization_experiment.py', 'trace_evidence.py',
                         'bookkeeper_controls.py'})
        self.assertNotIn('engine.py', dependencies)
        self.assertNotIn('verifier.py', dependencies)
        self.assertIn('verifier.py', report['source_revision']['source_sha256'])
        self.assertIn('tart-control-v5.json', report['source_revision']['source_sha256'])

    def test_trace_dependency_change_refuses_old_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            _, baseline = diagnostics.run(directory)
            changed = Path(directory) / 'trace_evidence.py'
            changed.write_text(Path(diagnostics.trace_evidence.__file__).read_text() + '\n# changed\n')
            with patch.object(diagnostics.trace_evidence, '__file__', str(changed)):
                with self.assertRaisesRegex(ValueError, 'different control set'):
                    diagnostics.run(directory, baseline=baseline)

    def test_v4_controls_refused_and_history_bytes_retained(self):
        historical = Path(diagnostics.__file__).with_name('tart-control-v4.json')
        before = historical.read_bytes()
        with self.assertRaises(ValueError):
            diagnostics.load_control(historical)
        self.assertEqual(historical.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
