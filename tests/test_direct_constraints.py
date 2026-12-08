"""Direct lowering/native rows preserve independent reference semantics."""
import importlib
import sqlite3
import subprocess
import sys
import types
import unittest
from genome import _review_bindings as bindings, recall_context, engine


def observe(call):
    counts = {'vm': 0, 'extend': 0}
    code = bindings._fast_matches.__code__
    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is code: counts['vm'] += 1
        if event == 'c_call' and getattr(arg, '__name__', None) == 'extend' and type(getattr(arg, '__self__', None)) is list:
            counts['extend'] += 1
    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        value = call()
    finally: sys.setprofile(previous)
    return value, counts


def old_signature(row):
    result = []
    for value in row:
        result.extend((type(value), value.hex() if type(value) is float else value))
    return tuple(result)


def reference(checks, values):
    try:
        return len(values) == len(checks.nodes) and (bindings._fast_matches(zip(checks.nodes, values)) or
            tuple(bindings.freeze(value) for value in values) == checks.expected)
    except Exception: return False


class DirectConstraints(unittest.TestCase):
    def test_stock_top_guard_avoids_generic_vm(self):
        from test_recall_context_cases import fictional
        with fictional() as instance:
            matched, counts = observe(lambda: recall_context._STOCK.matches(instance))
            self.assertTrue(matched)
            self.assertEqual(counts['vm'], 0)

    def test_native_exact_row_avoids_python_extend_with_same_flat_format(self):
        with sqlite3.connect(':memory:') as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT ?, 7, NULL, X'62697473'", ('\uff21\x00text',)).fetchone()
            actual, counts = observe(lambda: recall_context.signature(row))
            self.assertEqual(actual, old_signature(row))
            self.assertEqual(counts['extend'], 0)

    def test_direct_predicate_differential_and_each_live_location(self):
        def function(arg=[1], *, option={'a': 2}): return arg, option
        def simple(): return None
        def method(receiver): return receiver
        item = object()
        prototype = (None, True, 1, -0.0, float('nan'), b'x', 'literal', [1, {'a': [2]}],
            function, function, simple, types.MethodType(method, {'x': [1]}), item, len)
        checks = bindings.CompiledChecks(prototype)
        self.assertIsNotNone(checks.direct)
        self.assertTrue(checks.direct.matches(prototype))
        candidates = [prototype, (*prototype[:-1], max), (None,),
            (*prototype[:7], [1, {'a': [3]}], *prototype[8:]), (*prototype[:8], simple, *prototype[9:])]
        for current in candidates: self.assertEqual(checks.matches(current), reference(checks, current))
        defaults, keywords = function.__defaults__, function.__kwdefaults__
        for mutation in (lambda: setattr(function, '__defaults__', ([2],)),
                         lambda: setattr(function, '__kwdefaults__', {'option': {'a': 3}})):
            mutation()
            self.assertFalse(checks.direct.matches(prototype))
            self.assertEqual(checks.matches(prototype), reference(checks, prototype))
            function.__defaults__, function.__kwdefaults__ = defaults, keywords
        shared = {'x': [1]}
        checks = bindings.CompiledChecks((shared, shared))
        left, right = {'x': [1]}, {'x': [1]}
        self.assertTrue(checks.direct.matches((left, right)))
        right['x'][0] = 2
        self.assertFalse(checks.direct.matches((left, right)))

    def test_generated_constants_are_indices_not_prototype_text(self):
        text, key = "OWNER_SOURCE_TEXT_'__import__(not_code)'", 'PRIVATE_KEY_[not_syntax]'
        checks = bindings.CompiledChecks(({key: (text,)},))
        direct = checks.direct
        self.assertIsNotNone(direct)
        def visit(code):
            for constant in code.co_consts:
                self.assertNotEqual(constant, text); self.assertNotEqual(constant, key)
                if type(constant) is types.CodeType: visit(constant)
        visit(direct.function.__code__)
        self.assertTrue(direct.matches(({key: (text,)},)))
        self.assertTrue(all(type(value) in (int, bool, type(None), tuple) for value in direct.function.__code__.co_consts))

    def test_generated_function_ownership_and_namespace_are_live(self):
        direct = bindings.CompiledChecks((None, 'x')).direct
        original = direct.function.__code__
        direct.function.__code__ = original.replace(co_name='changed')
        self.assertFalse(direct.matches((None, 'x')))
        direct.function.__code__ = original
        self.assertTrue(direct.matches((None, 'x')))
        direct.function.__defaults__ = ()
        self.assertFalse(direct.matches((None, 'x')))
        direct.function.__defaults__ = None
        direct.function.__kwdefaults__ = {}
        self.assertFalse(direct.matches((None, 'x')))
        direct.function.__kwdefaults__ = None
        direct.function.__globals__['extra'] = object()
        self.assertFalse(direct.matches((None, 'x')))
        del direct.function.__globals__['extra']
        key = next(key for key in direct.function.__globals__ if key != '__builtins__')
        value = direct.function.__globals__[key]
        direct.function.__globals__[key] = object()
        self.assertFalse(direct.matches((None, 'x')))
        direct.function.__globals__[key] = value
        self.assertTrue(direct.matches((None, 'x')))

    def test_cap_depth_unknown_and_constant_runtime_frames(self):
        module = importlib.import_module('genome._direct_constraints')
        nested = 1
        for _ in range(8): nested = [nested]
        checks = bindings.CompiledChecks((nested,))
        self.assertIsNone(module.compile_predicate(checks.nodes, max_nodes=1))
        cycle = []; cycle.append(cycle)
        self.assertFalse(reference(checks, (cycle,)))
        with self.assertRaisesRegex(ValueError, 'Unsupported semantic closure'):
            checks.matches((cycle,))
        baseline = 0
        frame = sys._getframe()
        while frame is not None: baseline += 1; frame = frame.f_back
        maximum = baseline
        def profile(frame, event, arg):
            nonlocal maximum
            if event == 'call':
                depth = 0
                while frame is not None: depth += 1; frame = frame.f_back
                maximum = max(maximum, depth)
        old = sys.getprofile()
        try:
            sys.setprofile(profile)
            self.assertTrue(checks.direct.matches((nested,)))
        finally: sys.setprofile(old)
        self.assertLessEqual(maximum - baseline, 64)
        self.assertIsNone(module.compile_predicate((('unknown',),)))

    def test_rows_float_unknown_iterables_and_hostile_types_keep_reference(self):
        with sqlite3.connect(':memory:') as db:
            db.row_factory = sqlite3.Row
            for value in (None, -2**62, 2**62, '\x00\uff21\U0001f680', b'\x00', -0.0, 1.5, float('inf'), float('nan')):
                row = db.execute('SELECT ?, 1', (value,)).fetchone()
                self.assertEqual(recall_context.signature(row), old_signature(row))
        events = []
        class Unknown:
            def __iter__(self):
                events.append('iterate'); yield 'x'; yield 1.0
        self.assertEqual(recall_context.signature(Unknown()), old_signature(('x', 1.0)))
        self.assertEqual(events, ['iterate'])
        class Meta(type):
            def __hash__(cls): raise AssertionError('new class hash')
            def __eq__(cls, other): raise AssertionError('new class equality')
        class Opaque(metaclass=Meta): pass
        with sqlite3.connect(':memory:') as db:
            db.row_factory = sqlite3.Row; db.text_factory = lambda value: Opaque()
            row = db.execute("SELECT 'x'").fetchone()
            actual = recall_context.signature(row)
            self.assertIs(actual[0], Opaque); self.assertIs(actual[1], row[0])
        self.assertEqual(recall_context.signature((True, 1, 1.0)), old_signature((True, 1, 1.0)))

    def test_preimport_factories_decline_without_import_failure(self):
        for mutation in (
            "import sqlite3; sqlite3.Row = type('Row', (), {'__module__':'sqlite3'})",
            "import itertools; itertools.chain = type('chain', (), {'__module__':'itertools'})",
            "import builtins; original_map=builtins.map; builtins.map=lambda *args: original_map(*args)",
        ):
            with self.subTest(mutation=mutation):
                script = mutation + "\nfrom genome import engine,recall_context\nassert not recall_context._STOCK.qualified\n"
                result = subprocess.run([sys.executable, '-B', '-S', '-c', script], capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_preimport_ast_factory_cannot_reinterpret_check_as_return(self):
        script = """
import ast, _ast
class If(ast.Return):
    value = ast.Constant(value=True)
If.__module__ = 'ast'
ast.If = _ast.If = If
from genome import engine, recall_context
assert not recall_context._STOCK.qualified, 'AST factory learned wrong native node kind'
"""
        result = subprocess.run([sys.executable, '-B', '-S', '-c', script], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
