"""Fixed program-only AST lowering and exact native row transport; no data cache."""
import ast
import _ast
import builtins
import itertools
import sqlite3
import _sqlite3
import types
from . import _review_bindings as bindings

_ROW = _sqlite3.Row
_CHAIN = itertools.chain
_FROM_ITERABLE = getattr(_CHAIN, 'from_iterable', None)
_AST_NAMES = ('Module', 'FunctionDef', 'arguments', 'arg', 'Return', 'If', 'Call', 'Name',
              'Load', 'Compare', 'Is', 'IsNot', 'Constant', 'Subscript', 'Assign', 'Store',
              'Attribute', 'For', 'Tuple', 'BoolOp', 'Or', 'UnaryOp', 'Not', 'NotEq', 'Eq', 'NotIn')
_AST_BASES = ('mod', 'stmt', 'AST', 'AST', 'stmt', 'stmt', 'expr', 'expr',
              'expr_context', 'expr', 'cmpop', 'cmpop', 'expr', 'expr', 'stmt', 'expr_context',
              'expr', 'stmt', 'expr', 'expr', 'boolop', 'expr', 'unaryop', 'cmpop', 'cmpop', 'cmpop')


def _native_class(factory, name):
    """A native iterator class has a C allocator bound to that exact class."""
    try:
        return (type(factory) is type and factory.__module__ == 'builtins' and factory.__name__ == name and
                len(factory.__bases__) == 1 and factory.__bases__[0] is object and
                type(factory.__new__) is types.BuiltinFunctionType and factory.__new__.__self__ is factory and
                type(factory.__call__) is types.MethodWrapperType and factory.__call__.__self__ is factory and
                factory.__call__.__objclass__ is type and
                type(factory.__getattribute__) is types.WrapperDescriptorType and
                factory.__getattribute__.__objclass__ is factory and
                factory.__getattribute__.__name__ == '__getattribute__')
    except Exception:
        return False


def _native_builtin(function, name):
    return (type(function) is types.BuiltinFunctionType and function.__module__ == 'builtins' and
            function.__name__ == name and function.__qualname__ == name and function.__self__ is builtins)


# Program bindings only. Unsupported startup retains None, never a fake allocator.
_MAP = builtins.map if _native_class(builtins.map, 'map') else None
_ZIP = builtins.zip if _native_class(builtins.zip, 'zip') else None
_COMPILE = builtins.compile if _native_builtin(builtins.compile, 'compile') else None
_EXEC = builtins.exec if _native_builtin(builtins.exec, 'exec') else None


def _factory_fields(factory):
    if type(factory) is type:
        call = factory.__call__
        return (factory, factory.__module__, factory.__name__, factory.__bases__,
                factory.__new__, getattr(factory.__new__, '__self__', None),
                type(call), getattr(call, '__self__', None), getattr(call, '__objclass__', None),
                factory.__getattribute__, vars(factory).get('__new__'), vars(factory).get('__getattribute__'))
    return (factory, getattr(factory, '__module__', None), getattr(factory, '__name__', None),
            getattr(factory, '__qualname__', None), getattr(factory, '__self__', None))


def known_startup():
    if _DEFINITION is None or definition() != _DEFINITION: return False
    if (_MAP is None or _ZIP is None or _COMPILE is None or _EXEC is None or
            builtins.map is not _MAP or builtins.zip is not _ZIP or
            builtins.compile is not _COMPILE or builtins.exec is not _EXEC or
            not _native_class(_MAP, 'map') or not _native_class(_ZIP, 'zip') or
            not _native_builtin(_COMPILE, 'compile') or not _native_builtin(_EXEC, 'exec')): return False
    if (sqlite3.Row is not _ROW or _sqlite3.Row is not _ROW or type(_ROW) is not type or
            _ROW.__module__ != 'sqlite3' or _ROW.__name__ != 'Row' or
            type(_ROW.__new__) is not types.BuiltinFunctionType or _ROW.__new__.__self__ is not _ROW): return False
    if (itertools.chain is not _CHAIN or type(_CHAIN) is not type or
            _CHAIN.__module__ != 'itertools' or _CHAIN.__name__ != 'chain' or
            type(_CHAIN.__new__) is not types.BuiltinFunctionType or _CHAIN.__new__.__self__ is not _CHAIN or
            type(_CHAIN.from_iterable) is not types.BuiltinFunctionType or
            _CHAIN.from_iterable.__self__ is not _CHAIN or
            type(_FROM_ITERABLE) is not types.BuiltinFunctionType or _FROM_ITERABLE.__self__ is not _CHAIN or
            _FROM_ITERABLE.__name__ != 'from_iterable'): return False
    if ast.AST is not _ast.AST: return False
    for name, base_name in zip(_AST_NAMES, _AST_BASES):
        factory = getattr(ast, name)
        if (factory is not getattr(_ast, name) or type(factory) is not type or
                factory.__module__ != 'ast' or factory.__name__ != name or
                factory.__new__ is not _ast.AST.__new__ or
                factory.__init__ is not _ast.AST.__init__ or
                factory.__getattribute__ is not _ast.AST.__getattribute__ or
                factory.__setattr__ is not _ast.AST.__setattr__ or
                len(factory.__bases__) != 1 or
                factory.__bases__[0] is not getattr(_ast, base_name)): return False
    helper = ast.fix_missing_locations
    return (type(helper) is types.FunctionType and helper.__module__ == 'ast' and
            helper.__qualname__ == 'fix_missing_locations' and
            helper.__code__.co_filename == ast.__file__ and helper.__defaults__ is None and
            helper.__kwdefaults__ is None and helper.__closure__ is None)


def native_signature(row):
    """None declines before iteration on unknown objects; exact rows are immutable."""
    if type(row) is not _ROW or _MAP is None or _ZIP is None: return None
    kinds = tuple(_MAP(type, row))
    for kind in kinds:
        # Identity only: unknown converter classes can have hostile metaclasses.
        if kind is not str and kind is not bytes and kind is not int and kind is not type(None): return None
    return tuple(_FROM_ITERABLE(_ZIP(kinds, row)))


class DirectPredicate:
    def __init__(self, function, pins):
        self.function = self._function = function
        self._code = function.__code__
        self._namespace = function.__globals__
        self._bindings = tuple(self._namespace.items())
        self.pins = self._pins = tuple(pins)

    def evaluate(self, values):
        function = self.function
        namespace = self._namespace
        if (function is not self._function or type(function) is not types.FunctionType or
                function.__code__ is not self._code or function.__defaults__ is not None or
                function.__kwdefaults__ is not None or function.__closure__ is not None or
                function.__globals__ is not namespace or function.__builtins__ is not None or
                self.pins is not self._pins or type(namespace) is not dict or len(namespace) != len(self._bindings)):
            return None
        for key in namespace:
            if type(key) is not str: return None
        for key, value in self._bindings:
            if key not in namespace or namespace[key] is not value: return None
        try:
            return function(values, self.pins)
        except Exception:
            return False  # Original VM/freezer still determines the outer error boundary.

    def matches(self, values):
        return self.evaluate(values) is True


def compile_predicate(nodes, max_nodes=8192):
    """Lower only fixed node grammar. Prototype values are indexed pins, never syntax."""
    try:
        if not known_startup(): return None
    except Exception:
        return None
    if type(max_nodes) is not int or not 1 <= max_nodes <= 8192: return None
    pins, body, seen = [], [], set()
    counter = 0
    def name(value, store=False): return ast.Name(id=value, ctx=ast.Store() if store else ast.Load())
    def constant(value): return ast.Constant(value=value)
    def pin(value):
        index = len(pins); pins.append(value)
        return ast.Subscript(value=name('pins'), slice=constant(index), ctx=ast.Load())
    def call(function, args): return ast.Call(func=name(function), args=args, keywords=[])
    def attribute(value, field): return ast.Attribute(value=value, attr=field, ctx=ast.Load())
    def compare(left, operation, right): return ast.Compare(left=left, ops=[operation], comparators=[right])
    def require(condition):
        body.append(ast.If(test=ast.UnaryOp(op=ast.Not(), operand=condition),
                           body=[ast.Return(value=constant(False))], orelse=[]))
    def assign(expression):
        nonlocal counter
        variable = 'v' + str(counter); counter += 1
        body.append(ast.Assign(targets=[name(variable, True)], value=expression))
        return name(variable)
    require(compare(call('_len', [name('values')]), ast.Eq(), constant(len(nodes))))
    pending = [(node, ast.Subscript(value=name('values'), slice=constant(index), ctx=ast.Load()))
               for index, node in reversed(tuple(enumerate(nodes)))]
    count = 0
    try:
        while pending:
            count += 1
            if count + len(pending) > max_nodes: return None
            node, expression = pending.pop()
            value = assign(expression)
            kind = node[0]
            children = []
            if kind == 'scalar':
                require(compare(call('_type', [value]), ast.Is(), pin(node[1])))
                require(compare(value, ast.Eq(), pin(node[2])))
            elif kind == 'float':
                require(compare(call('_type', [value]), ast.Is(), pin(float)))
                require(compare(ast.Call(func=attribute(value, 'hex'), args=[], keywords=[]), ast.Eq(), pin(node[1])))
            elif kind == 'identity':
                require(compare(call('_type', [value]), ast.Is(), pin(node[1])))
                require(compare(value, ast.Is(), pin(node[2])))
            elif kind == 'sequence':
                require(compare(call('_type', [value]), ast.Is(), pin(node[1])))
                require(compare(call('_len', [value]), ast.Eq(), constant(len(node[2]))))
                children = [(child, ast.Subscript(value=value, slice=constant(index), ctx=ast.Load()))
                            for index, child in enumerate(node[2])]
            elif kind == 'mapping':
                require(compare(call('_type', [value]), ast.Is(), pin(dict)))
                require(compare(call('_len', [value]), ast.Eq(), constant(len(node[1]))))
                body.append(ast.For(target=name('_key', True), iter=value,
                    body=[ast.If(test=compare(call('_type', [name('_key')]), ast.IsNot(), pin(str)),
                                 body=[ast.Return(value=constant(False))], orelse=[])], orelse=[]))
                for key, child in node[1]:
                    key_expression = pin(key)
                    require(ast.UnaryOp(op=ast.Not(), operand=compare(key_expression, ast.NotIn(), value)))
                    children.append((child, ast.Subscript(value=value, slice=key_expression, ctx=ast.Load())))
            elif kind == 'method':
                require(call('_isinstance', [value, name('_method')]))
                children = [(node[1], attribute(value, '__self__')), (node[2], attribute(value, '__func__'))]
            elif kind in ('simple-function', 'function'):
                require(compare(value, ast.Is(), pin(node[1])))
                require(compare(attribute(value, '__code__'), ast.Is(), pin(node[2])))
                if kind == 'simple-function':
                    require(compare(attribute(value, '__defaults__'), ast.Is(), constant(None)))
                    require(compare(attribute(value, '__kwdefaults__'), ast.Is(), constant(None)))
                    require(ast.UnaryOp(op=ast.Not(), operand=attribute(value, '__closure__')))
                elif id(node) not in seen:
                    seen.add(id(node))
                    cells = assign(ast.BoolOp(op=ast.Or(), values=[attribute(value, '__closure__'), ast.Tuple(elts=[], ctx=ast.Load())]))
                    require(compare(call('_len', [cells]), ast.Eq(), constant(len(node[5]))))
                    children = [(node[3], attribute(value, '__defaults__')), (node[4], attribute(value, '__kwdefaults__'))]
                    children += [(child, attribute(ast.Subscript(value=cells, slice=constant(index), ctx=ast.Load()), 'cell_contents'))
                                 for index, child in enumerate(node[5])]
            elif kind == 'builtin':
                require(compare(value, ast.Is(), pin(node[1])))
                children = [(node[2], attribute(value, '__self__'))]
            else:
                return None
            if count + len(pending) + len(children) > max_nodes: return None
            pending.extend(reversed(children))
        body.append(ast.Return(value=constant(True)))
        function = ast.FunctionDef(name='_guard', args=ast.arguments(posonlyargs=[],
            args=[ast.arg(arg='values'), ast.arg(arg='pins')], vararg=None, kwonlyargs=[],
            kw_defaults=[], kwarg=None, defaults=[]), body=body, decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        namespace = {'__builtins__': None, '_type': type, '_len': len,
                     '_isinstance': isinstance, '_method': types.MethodType}
        local = {}
        _EXEC(_COMPILE(module, '<genome-program-constraints>', 'exec'), namespace, local)
        return DirectPredicate(local['_guard'], pins)
    except Exception:
        return None  # Optional optimization cannot break an eager core operation/import.


def _items():
    return (known_startup, _native_class, _native_builtin, _factory_fields,
            native_signature, compile_predicate, DirectPredicate,
            DirectPredicate.__new__, DirectPredicate.__getattribute__, DirectPredicate.__init__,
            DirectPredicate.evaluate, DirectPredicate.matches, ast, _ast, ast.AST, _ast.AST,
            ast.fix_missing_locations, tuple(getattr(ast, name) for name in _AST_NAMES),
            tuple(getattr(_ast, name) for name in _AST_NAMES), _AST_NAMES, _AST_BASES,
            tuple((getattr(ast, name).__new__, getattr(ast, name).__init__,
                   getattr(ast, name).__getattribute__, getattr(ast, name).__setattr__,
                   getattr(ast, name).__bases__, getattr(_ast, base)) for name, base in zip(_AST_NAMES, _AST_BASES)),
            builtins, builtins.map, builtins.zip, builtins.compile, builtins.exec,
            _MAP, _ZIP, _COMPILE, _EXEC,
            tuple(_factory_fields(getattr(builtins, name)) for name in ('map', 'zip', 'compile', 'exec')),
            sqlite3, _sqlite3, sqlite3.Row, _sqlite3.Row, _ROW, _ROW.__new__,
            _ROW.__getattribute__, _ROW.__init__, itertools, itertools.chain, _CHAIN,
            _CHAIN.__new__, _CHAIN.__getattribute__, _FROM_ITERABLE, _CHAIN.__dict__.get('from_iterable'),
            bindings, bindings.freeze, bindings.class_resolution)


def definition():
    return (bindings.freeze(_items()), bindings.class_resolution(DirectPredicate),
            bindings.global_values(_GLOBAL_READS))


_GLOBAL_READS = bindings.seal_readers(_items)
_DEFINITION = bindings.seal_definition(definition)
