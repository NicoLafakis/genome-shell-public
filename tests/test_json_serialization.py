"""Fixed encoders preserve standard-library bytes, failures and call isolation."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import gc
import json
import unittest
import weakref
from genome.engine import encode
from genome.policy import canonical
from genome import _json_serialization as serializer


def capture(function, value):
    try:
        return ('value', function(value))
    except Exception as error:
        return ('error', type(error).__name__, str(error))


def cases():
    values = [None, True, False, 0, 1, -1, 1.25, -0.0, 1e300, '',
              'fictional \u00e9 \ud800 \udfff', [], (), {},
              [1, {'z': 2, 'a': None}], {2: 'two', 1: 'one'},
              {None: 'none', False: 'false'}, {'a': 1, 2: 'two'},
              float('nan'), float('inf'), -float('inf'), object(), {1, 2}, Decimal('1.25')]
    cycle = []; cycle.append(cycle); values.append(cycle)
    cycle = {}; cycle['self'] = cycle; values.append(cycle)
    return values


class FixedSerialization(unittest.TestCase):
    def test_fixed_settings_and_complete_standard_bytes_and_errors(self):
        for function, encoder, allow in ((encode, serializer._PERMISSIVE, True),
                                          (canonical, serializer._STRICT, False)):
            for attribute, expected in (('sort_keys', True), ('skipkeys', False), ('ensure_ascii', True),
                                        ('check_circular', True), ('allow_nan', allow), ('indent', None),
                                        ('item_separator', ','), ('key_separator', ':')):
                self.assertEqual(getattr(encoder, attribute), expected)
            for value in cases():
                reference = lambda item: json.dumps(item, sort_keys=True, separators=(',', ':'), allow_nan=allow)
                self.assertEqual(capture(function, value), capture(reference, value))

    def test_concurrent_calls_and_post_error_calls_are_independent(self):
        values = cases()
        for function, allow in ((encode, True), (canonical, False)):
            expected = [capture(lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=allow), value) for value in values]
            with ThreadPoolExecutor(max_workers=8) as pool:
                actual = list(pool.map(lambda i: capture(function, values[i % len(values)]), range(1000)))
            self.assertEqual(actual, [expected[i % len(values)] for i in range(1000)])
            self.assertEqual(function({'after': 'error'}), '{"after":"error"}')

    def test_reentrant_inputs_do_not_share_circular_markers(self):
        for function in (encode, canonical):
            class ReentrantList(list):
                nested = None
                def __iter__(self):
                    self.nested = function({'nested': [7]})
                    return super().__iter__()
            value = ReentrantList([1, 2])
            self.assertEqual(function(value), '[1,2]')
            self.assertEqual(value.nested, '{"nested":[7]}')

    def test_encoders_do_not_retain_inputs_or_outputs(self):
        class TrackableList(list):
            pass
        for function in (encode, canonical):
            value = TrackableList(['fictional'])
            reference = weakref.ref(value)
            self.assertEqual(function(value), '["fictional"]')
            del value
            gc.collect()
            self.assertIsNone(reference())
