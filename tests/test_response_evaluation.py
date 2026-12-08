import json
from pathlib import Path
import tempfile
import unittest

from genome.response_evaluation import controls, evaluate_file, export_template


class ResponseTests(unittest.TestCase):
    def payload(self, root):
        path = root / 'input.json'
        payload = export_template(path)
        payload['provenance'] = {'origin': 'fixture', 'provider': 'fictional', 'model': 'fixture-v1',
                                 'harness_revision': 'fixture', 'system_prompt_sha256': None,
                                 'generation_id': 'demonstration', 'generated_at_utc': '2026-11-04T00:00:00Z',
                                 'config': {'temperature': 0, 'seed': None, 'max_output_tokens': 256}}
        control, _ = controls()
        payload['responses'] = [{'id': c['id'], 'response': json.dumps(c['expected'])
                                 if c['oracle'] == 'json_exact' else c['expected']}
                                for c in control['cases']]
        return path, payload

    def save(self, path, payload):
        path.write_text(json.dumps(payload), encoding='utf-8')

    def test_scoring_retains_raw_responses_and_detects_regression(self):
        with tempfile.TemporaryDirectory(dir='.') as temp:
            root = Path(temp)
            path, payload = self.payload(root)
            self.save(path, payload)
            baseline, stored = evaluate_file(path, root/'history')
            self.assertEqual(baseline['scored_pass_fraction'], 1)
            self.assertEqual(baseline['provenance']['origin'], 'fixture')
            self.assertEqual(json.loads(stored.read_text())['cases'][0]['response'], '391')
            payload['responses'][0]['response'] = '392'
            payload['responses'].pop()
            self.save(path, payload)
            candidate, _ = evaluate_file(path, root/'history')
            self.assertEqual(candidate['regressions'], ['arithmetic', 'unknown_approval'])
            self.assertEqual(candidate['coverage'], {'answered': 2, 'total': 3})
            self.assertEqual(candidate['scored_pass_fraction'], .5)
            self.assertEqual(candidate['cases'][-1]['status'], 'not_run')
            self.assertEqual(candidate['provenance_authenticity'], 'unverified_import')

    def test_empty_external_import_never_becomes_model_evidence(self):
        with tempfile.TemporaryDirectory(dir='.') as temp:
            root = Path(temp)
            path, payload = self.payload(root)
            payload['provenance']['origin'] = 'external_declared'
            payload['responses'] = []
            self.save(path, payload)
            report, _ = evaluate_file(path, root/'history')
            self.assertIsNone(report['scored_pass_fraction'])
            self.assertTrue(all(c['status'] == 'not_run' for c in report['cases']))
            self.assertEqual(report['provenance_authenticity'], 'unverified_import')

    def test_invalid_imports_and_config_change(self):
        with tempfile.TemporaryDirectory(dir='.') as temp:
            root = Path(temp)
            path, payload = self.payload(root)
            self.save(path, payload)
            first, _ = evaluate_file(path, root/'history')
            payload['provenance']['config']['temperature'] = 1
            self.save(path, payload)
            second, _ = evaluate_file(path, root/'history')
            self.assertIsNone(second['baseline_run_id'])
            self.assertNotEqual(first['comparison_key'], second['comparison_key'])
            payload['responses'].append(payload['responses'][0])
            self.save(path, payload)
            with self.assertRaises(ValueError):
                evaluate_file(path, root/'history')
            payload['responses'] = [{'id': 'unknown', 'response': '391'}]
            self.save(path, payload)
            with self.assertRaises(ValueError):
                evaluate_file(path, root/'history')
            payload['control_sha256'] = 'wrong'
            self.save(path, payload)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                evaluate_file(path, root/'history')

    def test_duplicate_json_answers_fail_and_template_excludes_oracles(self):
        with tempfile.TemporaryDirectory(dir='.') as temp:
            root = Path(temp)
            path, payload = self.payload(root)
            self.assertNotIn('expected', payload['tasks'][0])
            payload['responses'][1]['response'] = '{"owner":"Bo","owner":"Ada","due":"2026-11-05"}'
            self.save(path, payload)
            report, _ = evaluate_file(path, root/'history')
            self.assertEqual(report['cases'][1]['status'], 'fail')
