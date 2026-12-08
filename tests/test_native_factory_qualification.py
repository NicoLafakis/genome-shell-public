"""Builtin class and function factory categories must remain distinct."""
from pathlib import Path
import subprocess
import sys
import unittest


class NativeFactoryQualification(unittest.TestCase):
    def probe(self, mode):
        worker = Path(__file__).with_name('recall_native_factory_probe.py')
        result = subprocess.run([sys.executable, '-B', '-S', str(worker), mode], cwd=worker.parent.parent,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_python_classes_cannot_replace_builtin_factory_categories(self):
        for mode in ('map', 'zip', 'compile', 'exec'):
            with self.subTest(mode=mode): self.probe(mode)

    def test_borrowed_native_allocator_receiver_does_not_qualify_heap_class(self):
        for mode in ('map-borrow', 'zip-borrow'):
            with self.subTest(mode=mode): self.probe(mode)

    def test_real_native_factories_still_qualify_and_lower(self):
        self.probe('real')
