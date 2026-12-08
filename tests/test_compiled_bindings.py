"""Compiled program comparisons retain the original freezer's truth table."""
import gc
import sys
import types
import unittest
import weakref
from unittest.mock import patch
from genome import _review_bindings as bindings
from genome import recall_context as context, policy, engine


def reference(value, expected):
    try:
        return bindings.freeze(value) == expected
    except Exception:
        return False


class CompiledBindings(unittest.TestCase):
    def matcher(self, value):
        return bindings.compile_matcher(value)

    def test_scalar_and_container_reference_truth_table(self):
        class Text(str): pass
        opaque = object()
        values = [None, False, True, 0, 1, -1, 2**90, '', 'x\x00\ud800', b'', b'x',
                  0.0, -0.0, 1.0, float('nan'), float('inf'), -float('inf'), Text('x'), opaque,
                  (), [], (1, 'x'), [1, 'x'], {'a': [1], 'b': (None,)}, {'b': (None,), 'a': [1]}]
        for prototype in values:
            expected = bindings.freeze(prototype)
            matcher = self.matcher(prototype)
            for current in values:
                with self.subTest(prototype=repr(prototype), current=repr(current)):
                    self.assertEqual(matcher.matches(current), reference(current, expected))
        with self.assertRaises(ValueError):
            self.matcher({'not': 0, 1: 'key'})

    def test_current_structural_replacement_and_independent_aliases(self):
        first = {'x': [1, {'y': 2}]}
        matcher = self.matcher((first, first))
        left, right = {'x': [1, {'y': 2}]}, {'x': [1, {'y': 2}]}
        self.assertTrue(matcher.matches((left, right)))
        right['x'][1]['y'] = 3
        self.assertFalse(matcher.matches((left, right)))
        right['x'][1]['y'] = 2
        self.assertTrue(matcher.matches((left, right)))
        left['x'][0] = True
        self.assertFalse(matcher.matches((left, right)))

    def test_function_defaults_keywords_cells_and_code_live(self):
        def factory():
            captured = {'x': [1]}
            def function(arg=[1], *, option={'a': 2}):
                return captured, arg, option
            return function
        function = factory()
        matcher = self.matcher(function)
        expected = bindings.freeze(function)
        defaults, keywords, code = function.__defaults__, function.__kwdefaults__, function.__code__
        self.assertTrue(matcher.matches(function))
        function.__defaults__ = ([1],)
        self.assertTrue(matcher.matches(function))
        function.__defaults__[0].append(2)
        self.assertFalse(matcher.matches(function))
        function.__defaults__ = defaults
        function.__kwdefaults__ = {'option': {'a': 2}}
        self.assertTrue(matcher.matches(function))
        function.__kwdefaults__['option']['a'] = 3
        self.assertFalse(matcher.matches(function))
        function.__kwdefaults__ = keywords
        function.__closure__[0].cell_contents = {'x': [1]}
        self.assertTrue(matcher.matches(function))
        function.__closure__[0].cell_contents['x'][0] = 9
        self.assertFalse(matcher.matches(function))
        function.__closure__[0].cell_contents = {'x': [1]}
        other = factory()
        self.assertFalse(matcher.matches(other))
        function.__code__ = other.__code__.replace(co_name='changed')
        self.assertFalse(matcher.matches(function))
        function.__code__ = code
        self.assertTrue(matcher.matches(function))
        self.assertEqual(bindings.freeze(function), expected)
        del function.__closure__[0].cell_contents
        self.assertFalse(matcher.matches(function))

    def test_identity_leaves_are_strongly_pinned(self):
        class Opaque: pass
        def factory():
            captured = Opaque()
            def function(arg=Opaque()): return captured
            return function
        function = factory()
        function.__code__ = function.__code__.replace(co_name='pinned-original')
        code = function.__code__
        code_ref = weakref.ref(code)
        default_ref = weakref.ref(function.__defaults__[0])
        cell_ref = weakref.ref(function.__closure__[0].cell_contents)
        matcher = self.matcher(function)
        function.__code__ = code.replace(co_name='different')
        function.__defaults__ = None
        function.__closure__[0].cell_contents = None
        del code
        gc.collect()
        self.assertIsNotNone(code_ref())
        self.assertIsNotNone(default_ref())
        self.assertIsNotNone(cell_ref())
        self.assertFalse(matcher.matches(function))

    def test_method_receivers_follow_recursive_reference_semantics(self):
        def function(receiver): return receiver
        for receiver, replacement in (([1], [1]), ({'a': [1]}, {'a': [1]}), (1, 1), ('x', 'x')):
            matcher = self.matcher(types.MethodType(function, receiver))
            self.assertTrue(matcher.matches(types.MethodType(function, replacement)))
            if type(replacement) is list:
                replacement.append(2)
                self.assertFalse(matcher.matches(types.MethodType(function, replacement)))
        first, second = object(), object()
        matcher = self.matcher(types.MethodType(function, first))
        self.assertFalse(matcher.matches(types.MethodType(function, second)))
        # builtin bound receivers use the reference's recursive classification too.
        first, second = {'a': 1}, {'a': 1}
        matcher = self.matcher(first.get)
        self.assertEqual(matcher.matches(second.get), reference(second.get, matcher.expected))

    def test_depth_cycles_and_comparator_frame_bound(self):
        nested = 1
        for _ in range(8): nested = [nested]
        matcher = self.matcher(nested)
        baseline_depth = 0
        frame = sys._getframe()
        while frame is not None:
            baseline_depth += 1
            frame = frame.f_back
        maximum = baseline_depth
        def profiler(frame, event, arg):
            nonlocal maximum
            if event == 'call':
                depth = 0
                while frame is not None:
                    depth += 1
                    frame = frame.f_back
                maximum = max(maximum, depth)
        sys.setprofile(profiler)
        try: self.assertTrue(matcher.matches(nested))
        finally: sys.setprofile(None)
        self.assertLessEqual(maximum - baseline_depth, 64)
        with self.assertRaises(ValueError): self.matcher([nested])
        cycle = []; cycle.append(cycle)
        self.assertFalse(matcher.matches(cycle))
        # The successful path must not reconstruct the reference token.
        with patch.object(bindings, 'freeze', side_effect=AssertionError('re-freeze')):
            self.assertTrue(matcher.matches(nested))

    def test_dynamic_policy_preserves_reference_errors_and_short_circuit(self):
        self.matcher(policy.WINDOWS)  # meaningful missing-primitive red before any source edit
        facts = context.ValidationContext('fictional', 'scope')
        original = policy.WINDOWS
        for malformed in ({1: 'key'}, {'a': {'b': {1: 2}}}):
            with patch.object(policy, 'WINDOWS', malformed):
                with self.assertRaisesRegex(ValueError, 'Unsupported semantic mapping'):
                    facts.dynamic_guard()
        cycle = []; cycle.append(cycle)
        with patch.object(policy, 'WINDOWS', {'stable': cycle}):
            with self.assertRaisesRegex(ValueError, 'Unsupported semantic closure'):
                facts.dynamic_guard()
        # Valid WINDOWS mismatch short circuits before malformed DIMENSIONS.
        with patch.object(policy, 'WINDOWS', {**original, 'stable': 1}), patch.object(policy, 'DIMENSIONS', {1: 2}):
            with self.assertRaises(context.RecallContextChanged): facts.dynamic_guard()
        with patch.object(policy, 'WINDOWS', dict(reversed(tuple(original.items())))):
            facts.dynamic_guard()
            policy.WINDOWS['stable'] += 1
            with self.assertRaises(context.RecallContextChanged): facts.dynamic_guard()

    def test_flat_signature_preserves_native_row_equality(self):
        self.matcher(None)
        values = [None, '', '\x00\uff21\ud800', b'bytes', 0, 1, -1, 2**62, False, True,
                  0.0, -0.0, 1.0, float('nan'), float('inf'), -float('inf')]
        rows = [(), *((value,) for value in values), *((value, 'id', 1) for value in values)]
        def old(row):
            return tuple((type(value), value.hex() if type(value) is float else value) for value in row)
        for first in rows:
            self.assertEqual(len(context.signature(first)), 2 * len(first))
            for second in rows:
                self.assertEqual(context.signature(first) == context.signature(second), old(first) == old(second))

    def test_multiple_live_locations_do_not_merge_bindings(self):
        def function(arg=[1]): return arg
        checks = bindings.CompiledChecks((function, function, {'x': [1]}, {'x': [1]}))
        left, right = {'x': [1]}, {'x': [1]}
        self.assertTrue(checks.matches((function, function, left, right)))
        def other(arg=[1]): return arg
        self.assertFalse(checks.matches((function, other, left, right)))
        right['x'].append(2)
        self.assertFalse(checks.matches((function, function, left, right)))
        right['x'].pop()
        self.assertTrue(checks.matches((function, function, left, right)))
        function.__defaults__ = ([2],)
        self.assertFalse(checks.matches((function, function, left, right)))
        function.__defaults__ = ([1],)
        self.assertTrue(checks.matches((function, function, left, right)))
        with self.assertRaisesRegex(ValueError, 'prototype changed'):
            bindings.compile_matcher(left, bindings.freeze({'different': 1}))

    def test_malformed_policy_clock_callback_keeps_original_error_and_events(self):
        import inspect
        from test_recall_context_cases import fictional, learn, select, NOW
        for replacement, message in (({1: 2}, 'Unsupported semantic mapping'),
                                      ({'stable': 1, 'z': {1: 2}}, 'Unsupported semantic mapping')):
            with self.subTest(replacement=replacement), fictional() as instance:
                learn(instance)
                original = policy.WINDOWS
                events, triggers = [], []
                def clock():
                    frame = inspect.currentframe().f_back
                    while frame is not None:
                        if frame.f_globals.get('__name__') == 'genome.engine':
                            events.append(frame.f_code.co_name)
                            if frame.f_code.co_name == '_expand':
                                policy.WINDOWS = replacement
                                triggers.append(True)
                            break
                        frame = frame.f_back
                    return NOW
                try:
                    with patch('genome.engine.time.time', side_effect=clock):
                        with self.assertRaisesRegex(ValueError, message) as error:
                            select(instance)
                    self.assertIsNone(error.exception.__cause__)
                    self.assertEqual(events, ['_validate_metadata', '_expire', '_expand'])
                    self.assertEqual(triggers, [True])
                finally:
                    policy.WINDOWS = original

    def test_opaque_identity_also_binds_original_exact_type(self):
        class First: pass
        class Second: pass
        value = First()
        matcher = self.matcher(value)
        expected = bindings.freeze(value)
        value.__class__ = Second
        self.assertFalse(reference(value, expected))
        self.assertFalse(matcher.matches(value))
        value.__class__ = First
        self.assertTrue(matcher.matches(value))

    def test_actual_freezer_classifier_alias_is_not_hidden_by_compilation(self):
        from test_recall_context_cases import fictional
        with fictional() as instance:
            self.assertTrue(context._STOCK.matches(instance))
            original = types.MethodType
            try:
                types.MethodType = object
                self.assertFalse(context._STOCK.matches(instance))
            finally:
                types.MethodType = original
            self.assertTrue(context._STOCK.matches(instance))

    def test_deepest_function_defaults_keyword_and_cells_have_bounded_frames(self):
        def nested(depth):
            value = 1
            for _ in range(depth): value = [value]
            return value
        def factory():
            captured = nested(7)
            def function(arg=nested(6), *, option=nested(6)): return captured
            return function
        function = factory()
        matcher = self.matcher(function)
        checks = bindings.CompiledChecks((function, function))
        baseline = 0
        frame = sys._getframe()
        while frame is not None:
            baseline += 1
            frame = frame.f_back
        maximum = baseline
        def profiler(frame, event, arg):
            nonlocal maximum
            if event == 'call':
                depth = 0
                while frame is not None:
                    depth += 1
                    frame = frame.f_back
                maximum = max(maximum, depth)
        previous = sys.getprofile()
        sys.setprofile(profiler)
        try:
            self.assertTrue(matcher.matches(function))
            self.assertTrue(checks.matches((function, function)))
        finally:
            sys.setprofile(previous)
        self.assertLessEqual(maximum - baseline, 64)
        function.__defaults__ = (nested(7),)
        self.assertFalse(matcher.matches(function))
        with self.assertRaisesRegex(ValueError, 'Unsupported semantic closure'):
            bindings.freeze(function)

    def test_compiler_qualifier_preimport_override_is_not_learned_as_stock(self):
        import subprocess
        script = """
from genome import _review_bindings as bindings
original = bindings.compiler_definition
def changed(): return original()
bindings.compiler_definition = changed
from genome import engine, recall_context
assert not recall_context._STOCK.qualified, 'preimport qualifier learned'
"""
        result = subprocess.run([sys.executable, '-B', '-S', '-c', script], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
