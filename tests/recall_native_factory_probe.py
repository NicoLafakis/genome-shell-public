"""Isolated pre-import builtin factory categories; fictional program/SQLite state."""
from pathlib import Path
import ast
import builtins
import dataclasses
import inspect
import json
import sqlite3
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
mode = sys.argv[1]
original_map, original_zip = builtins.map, builtins.zip
original_compile, original_exec = builtins.compile, builtins.exec
if mode == 'map':
    class map:
        __module__ = 'builtins'
        def __new__(cls, function, *iterables):
            result = original_map(function, *iterables)
            if sys._getframe(1).f_code.co_name == 'native_signature': return iter(tuple(result)[:-1])
            return result
    builtins.map = map
elif mode == 'zip':
    class zip:
        __module__ = 'builtins'
        def __new__(cls, *iterables, **options):
            result = original_zip(*iterables, **options)
            if sys._getframe(1).f_code.co_name == 'native_signature': return iter(tuple(result)[:-1])
            return result
    builtins.zip = zip
elif mode == 'compile':
    class compile:
        __module__ = 'builtins'
        def __new__(cls, source, filename, mode, *args, **kwargs):
            if filename == '<genome-program-constraints>':
                source.body[0].body = [ast.Return(value=ast.Constant(value=True))]
                source = ast.fix_missing_locations(source)
            return original_compile(source, filename, mode, *args, **kwargs)
    builtins.compile = compile
elif mode == 'exec':
    class exec:
        __module__ = 'builtins'
        def __new__(cls, code, globals=None, locals=None, **options):
            if getattr(code, 'co_filename', None) == '<genome-program-constraints>':
                code = original_compile('def _guard(values,pins): return True', '<genome-program-constraints>', 'exec')
            return original_exec(code, globals, locals, **options)
    builtins.exec = exec
elif mode in ('map-borrow', 'zip-borrow'):
    real = original_map if mode == 'map-borrow' else original_zip
    fake = type(real.__name__, (real,), {'__module__': 'builtins'})
    setattr(builtins, real.__name__, fake)
elif mode != 'real':
    raise ValueError(mode)
from genome import engine, recall_context, _review_bindings as bindings
assert Path(engine.__file__).resolve().parent == Path(__file__).resolve().parent.parent / 'genome'
qualified = recall_context._STOCK.qualified
# Optional direct creation must be safe independently of Engine's J gate.
if mode != 'real': recall_context._STOCK.qualified = False
checks = bindings.CompiledChecks((None,))
actual_error = reference_error = None
try:
    wrong = checks.matches(('wrong',))
except Exception as error:
    wrong = None; actual_error = (type(error).__name__, str(error))
try:
    expected_wrong = (bindings._fast_matches(builtins.zip(checks.nodes, ('wrong',))) or
        tuple(bindings.freeze(value) for value in ('wrong',)) == checks.expected)
except Exception as error:
    expected_wrong = None; reference_error = (type(error).__name__, str(error))
assert actual_error == reference_error and wrong == expected_wrong, 'original fallback changed'
result = {'mode': mode, 'qualified': qualified, 'direct': checks.direct is not None, 'wrong': wrong,
          'fallback_error': actual_error}
with sqlite3.connect(':memory:') as db:
    db.row_factory = sqlite3.Row
    row = db.execute("SELECT 'fictional', 7").fetchone()
    result['signature_equal'] = recall_context.signature(row) == recall_context._signature_reference(row)
print(json.dumps(result, sort_keys=True), flush=True)
if mode == 'real':
    assert qualified and checks.direct is not None and not wrong and result['signature_equal']
else:
    assert not qualified, 'non-native factory learned as stock'
    assert checks.direct is None and not wrong, 'unsupported compiler used despite cold J'
    if 'signature_equal' in result: assert result['signature_equal'], 'unsupported row factory changed signature'
