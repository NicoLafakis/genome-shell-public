"""Unknown effective dependencies must use eager reference semantics, including startup."""
import inspect
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
from genome import engine as module, policy, recall_context as context, recall_view as view
from test_recall_context_cases import fictional, learn, select


def in_report():
    frame = inspect.currentframe().f_back
    while frame:
        if frame.f_code.co_name == '_source_report':
            return True
        frame = frame.f_back
    return False


class ContextBindings(unittest.TestCase):
    def constructor_probe(self, mode):
        worker = Path(__file__).with_name('recall_context_constructor_probe.py')
        result = subprocess.run([sys.executable, '-B', '-S', str(worker), mode],
            cwd=worker.parent.parent, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('constructor assertions passed', result.stdout)

    def test_actual_reader_method_override_keeps_zero_match_report_error(self):
        with fictional() as engine:
            learn(engine, 'unrelated')
            original = view._Rows.fetchone
            def read(rows):
                if in_report(): raise RuntimeError('fictional unselected report reader')
                return original(rows)
            with patch.object(view._Rows, 'fetchone', read):
                self.assertFalse(context._STOCK.matches(engine))
                with self.assertRaisesRegex(RuntimeError, 'fictional unselected report reader'):
                    select(engine, 'needle')

    def test_actual_view_decoder_alias_keeps_zero_match_report_error(self):
        with fictional() as engine:
            learn(engine, 'unrelated')
            def loads(raw):
                if in_report(): raise RuntimeError('fictional report decoder alias')
                return json.loads(raw)
            with patch.object(view, 'json', types.SimpleNamespace(loads=loads)):
                self.assertFalse(context._STOCK.matches(engine))
                with self.assertRaisesRegex(RuntimeError, 'fictional report decoder alias'):
                    select(engine, 'needle')

    def test_effective_engine_builtin_shadow_is_cold_and_eager(self):
        with fictional() as engine:
            learn(engine, 'unrelated', evidence={'grounding': 'source-supported'})
            original = all
            def all_shadow(values):
                if in_report(): raise RuntimeError('fictional report builtin shadow')
                return original(values)
            with patch.object(module, 'all', all_shadow, create=True):
                self.assertFalse(context._STOCK.matches(engine))
                with self.assertRaisesRegex(RuntimeError, 'fictional report builtin shadow'):
                    select(engine, 'needle')

    def test_private_witness_constructor_override_does_not_add_failure(self):
        self.constructor_probe('private')

    def test_reader_class_constructors_and_methods_are_bound(self):
        self.constructor_probe('readers')

    def test_explicit_bad_constructor_restoration_is_cold(self):
        self.constructor_probe('bad-restore')

    def test_policy_qualified_aliases_are_bound(self):
        with fictional() as engine:
            learn(engine)
            for name in ('_encode_strict', 'bounded_text'):
                prior = getattr(policy, name)
                def delegate(*args, _prior=prior, **kwargs):
                    return _prior(*args, **kwargs)
                with self.subTest(name=name), patch.object(policy, name, delegate):
                    self.assertFalse(context._STOCK.matches(engine))

    def test_unknown_preimport_configuration_is_cold_without_import_failure(self):
        worker = Path(__file__).with_name('recall_context_startup.py')
        expected = {
            'decoder-hook': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import decoder report'},
            'encoder-instance': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import encoder report'},
            'private-reader': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import reader report'},
            'decoder-defaults': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import decoder default'},
            'builtin-shadow': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import builtin report'},
            'encoder-factory': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import encoder factory'},
            'freshness-parse': {'kind': 'error', 'type': 'RuntimeError', 'message': 'fictional pre-import freshness parse'},
        }
        for mode in ('decoder-hook', 'decoder-parser', 'decoder-strict', 'encoder-instance',
                     'encoder-settings', 'windows', 'dimensions', 'private-reader', 'private-constructor',
                     'decoder-defaults', 'encoder-defaults', 'builtin-shadow', 'encoder-factory', 'windows-unknown-shape',
                     'freshness-parse', 'policy-codec', 'score-wrapper', 'policy-descriptor'):
            with self.subTest(mode=mode):
                result = subprocess.run([sys.executable, '-B', '-S', str(worker), mode],
                    cwd=worker.parent.parent, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = json.loads(result.stdout)
                self.assertFalse(actual['qualified'])
                self.assertFalse(actual['optimized'])
                self.assertEqual(actual['result'], expected.get(mode, {'kind': 'value', 'entries': []}))

    def test_captured_scanner_configuration_cannot_be_hidden_by_decoder_attributes(self):
        worker = Path(__file__).with_name('recall_context_startup.py')
        for mode in ('captured-hook', 'captured-pairs', 'captured-int', 'captured-float',
                     'captured-constant', 'captured-strict', 'captured-factory'):
            with self.subTest(mode=mode):
                result = subprocess.run([sys.executable, '-B', '-S', str(worker), mode],
                    cwd=worker.parent.parent, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                actual = json.loads(result.stdout)
                self.assertTrue(actual['capture_checked'])
                self.assertFalse(actual['qualified'])
                self.assertFalse(actual['optimized'])
                if mode in ('captured-constant', 'captured-strict'):
                    expected = {'kind': 'value', 'entries': []}
                else:
                    expected = {'kind': 'error', 'type': 'RuntimeError',
                                'message': 'fictional captured scanner factory' if mode == 'captured-factory' else 'fictional ' + mode}
                self.assertEqual(actual['result'], expected)
