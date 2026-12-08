"""Positive guard cases remove work without accepting changed live semantics."""
import sys
import unittest
from unittest.mock import patch
from genome import _review_bindings as bindings, policy, engine, recall_context


def observed(call):
    counts = {'vm': 0, 'freeze': 0, 'append': 0}
    vm, freeze = bindings._fast_matches.__code__, bindings.freeze.__code__
    def profiler(frame, event, arg):
        if event == 'call':
            if frame.f_code is vm: counts['vm'] += 1
            if frame.f_code is freeze: counts['freeze'] += 1
        elif event == 'c_call' and getattr(arg, '__name__', None) == 'append' and type(getattr(arg, '__self__', None)) is list:
            counts['append'] += 1
    previous = sys.getprofile()
    try:
        sys.setprofile(profiler)
        result = call()
    finally:
        sys.setprofile(previous)
    return result, counts


class CompiledPositiveCases(unittest.TestCase):
    def test_canonical_policy_avoids_generic_vm_and_reference_freezer(self):
        for prototype in (policy.WINDOWS, policy.DIMENSIONS):
            matcher = bindings.compile_matcher(prototype)
            result, counts = observed(lambda: matcher.equivalent(prototype))
            self.assertTrue(result)
            self.assertEqual(counts, {'vm': 0, 'freeze': 0, 'append': 0})

    def test_simple_function_reads_live_metadata_without_child_worklist(self):
        def function(): return None
        matcher = bindings.compile_matcher(function)
        result, counts = observed(lambda: matcher.matches(function))
        self.assertTrue(result)
        self.assertEqual(counts, {'vm': 1, 'freeze': 0, 'append': 0})
        function.__defaults__ = ()
        self.assertFalse(matcher.matches(function))
        function.__defaults__ = None
        function.__kwdefaults__ = {}
        self.assertFalse(matcher.matches(function))
        function.__kwdefaults__ = None
        code = function.__code__
        function.__code__ = code.replace(co_name='changed')
        self.assertFalse(matcher.matches(function))
        function.__code__ = code
        self.assertTrue(matcher.matches(function))
        def factory():
            value = 1
            def closure(): return value
            return closure
        self.assertFalse(matcher.matches(factory()))

    def test_policy_reordered_replacement_keys_and_value_mutation(self):
        prototype = {'changing': 86400, 'stable': 2592000, 'volatile': 900}
        matcher = bindings.compile_matcher(prototype)
        replacement = {''.join(('vol', 'atile')): 900,
                       ''.join(('sta', 'ble')): 2592000,
                       ''.join(('chan', 'ging')): 86400}
        self.assertTrue(matcher.equivalent(replacement))
        replacement['stable'] = 2592000.0
        self.assertFalse(matcher.equivalent(replacement))
        replacement['stable'] = 2592000
        self.assertTrue(matcher.equivalent(replacement))
        replacement[1] = None
        with self.assertRaisesRegex(ValueError, 'Unsupported semantic mapping'):
            matcher.equivalent(replacement)
        del replacement[1]
        replacement['stable'] = 1
        replacement['volatile'] = {1: 2}
        with self.assertRaisesRegex(ValueError, 'Unsupported semantic mapping'):
            matcher.equivalent(replacement)

    def test_only_builtin_immutable_tuple_children_allow_pointer_shortcut(self):
        tuple_value = ('x', 1, None, True, b'x', -0.0, float('nan'))
        matcher = bindings.compile_matcher({'a': tuple_value})
        result, counts = observed(lambda: matcher.equivalent({'a': tuple_value}))
        self.assertTrue(result)
        self.assertEqual(counts['vm'], 0)
        equivalent_tuple = tuple(list(tuple_value))
        self.assertTrue(matcher.equivalent({'a': equivalent_tuple}))
        wrong = tuple_value[:-2] + (0.0, float('nan'))
        self.assertFalse(matcher.equivalent({'a': wrong}))
        class Original: pass
        class Changed: pass
        item = Original()
        opaque_tuple = (item,)
        matcher = bindings.compile_matcher({'a': opaque_tuple})
        self.assertTrue(matcher.equivalent({'a': opaque_tuple}))
        item.__class__ = Changed
        self.assertFalse(matcher.equivalent({'a': opaque_tuple}))

    def test_subclass_keys_and_values_keep_exact_reference_fallback(self):
        class Text(str): pass
        matcher = bindings.compile_matcher({'a': ('x',)})
        with self.assertRaisesRegex(ValueError, 'Unsupported semantic mapping'):
            matcher.equivalent({Text('a'): ('x',)})
        self.assertFalse(matcher.equivalent({'a': (Text('x'),)}))
        cycle = []; cycle.append(cycle)
        with self.assertRaisesRegex(ValueError, 'Unsupported semantic closure'):
            matcher.equivalent({'a': cycle})
        # Existing operation-level WINDOW-before-DIMENSION short circuit remains covered.
        context = recall_context.ValidationContext('fictional', 'scope')
        with patch.object(policy, 'WINDOWS', {'stable': 1}), patch.object(policy, 'DIMENSIONS', {1: 2}):
            with self.assertRaises(recall_context.RecallContextChanged): context.dynamic_guard()
