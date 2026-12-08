"""Immutable definition descriptors for private optimization configuration, never data."""
import types
import builtins
import dis


def freeze(value, depth=0):
    if depth > 8:
        raise ValueError('Unsupported semantic closure')
    if value is None or type(value) in (str, int, bool, bytes):
        return type(value), value
    if type(value) is float:
        return float, value.hex()
    if type(value) in (tuple, list):
        return type(value), tuple(freeze(item, depth + 1) for item in value)
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise ValueError('Unsupported semantic mapping')
        return dict, tuple((key, freeze(value[key], depth + 1)) for key in sorted(value))
    if isinstance(value, types.MethodType):
        return freeze(value.__self__, depth + 1), freeze(value.__func__, depth + 1)
    if isinstance(value, types.FunctionType):
        return (id(value), id(value.__code__), freeze(value.__defaults__, depth + 1),
                freeze(value.__kwdefaults__, depth + 1),
                tuple(freeze(cell.cell_contents, depth + 1) for cell in value.__closure__ or ()))
    if isinstance(value, types.BuiltinFunctionType):
        return id(value), freeze(getattr(value, '__self__', None), depth + 1)
    return type(value), id(value)


def class_resolution(cls):
    """Raw ownership matters: restoring an inherited constructor by setattr is different."""
    namespace = vars(cls)
    return tuple((name, name in namespace, freeze(namespace.get(name)), freeze(getattr(cls, name)))
                 for name in ('__new__', '__getattribute__', '__init__'))


def global_reads(items):
    """Precompute only LOAD_GLOBAL reads of this finite helper list and nested code."""
    reads = []
    seen = set()
    visited = set()
    def code_reads(code, namespace):
        for instruction in dis.get_instructions(code):
            if instruction.opname == 'LOAD_GLOBAL' and instruction.argval not in ('_STOCK', '_DEFINITION', '_GLOBAL_READS', '_COMPILER_READS', '_COMPILER_DEFINITION'):
                key = (id(namespace), instruction.argval)
                if key not in seen:
                    seen.add(key)
                    reads.append((namespace, instruction.argval))
        for constant in code.co_consts:
            if type(constant) is types.CodeType:
                code_reads(constant, namespace)
    def visit(value):
        if type(value) in (tuple, list):
            for item in value: visit(item)
        if isinstance(value, types.MethodType): value = value.__func__
        if type(value) is not types.FunctionType or id(value) in visited: return
        visited.add(id(value))
        code_reads(value.__code__, value.__globals__)
        for cell in value.__closure__ or (): visit(cell.cell_contents)
    visit(items)
    return tuple(reads)


def global_values(reads):
    if reads is None:
        return None
    return tuple(freeze(namespace[name] if name in namespace else vars(builtins).get(name))
                 for namespace, name in reads)


def seal_readers(items):
    try:
        return global_reads(items())
    except Exception:
        return None  # Unknown configuration is not a reason to break legacy import.


def seal_definition(definition):
    try:
        return definition()
    except Exception:
        return None

class CompiledMatcher:
    """An immutable program prototype, not a cached comparison outcome."""
    def __init__(self, prototype, expected=None):
        actual = freeze(prototype)
        if expected is not None and actual != expected:
            raise ValueError('Program prototype changed before compilation')
        self.expected = actual
        self.node = _compile_node(prototype, 0, {})
        self.positive_mapping = _positive_shape(prototype)

    def matches(self, value):
        try:
            return self.equivalent(value)
        except Exception:
            return False

    def equivalent(self, value):
        if self.positive_mapping is not None:
            if _positive_mapping_matches(self.positive_mapping, value): return True
            return freeze(value) == self.expected
        if _fast_matches(((self.node, value),)):
            return True
        return freeze(value) == self.expected


def _compile_node(value, depth, functions):
    if depth > 8:
        raise ValueError('Unsupported semantic closure')
    kind = type(value)
    if value is None or kind in (str, int, bool, bytes):
        return 'scalar', kind, value
    if kind is float:
        return 'float', value.hex()
    if kind in (tuple, list):
        return 'sequence', kind, tuple(_compile_node(item, depth + 1, functions) for item in value)
    if kind is dict:
        if any(type(key) is not str for key in value):
            raise ValueError('Unsupported semantic mapping')
        return 'mapping', tuple((key, _compile_node(value[key], depth + 1, functions)) for key in sorted(value))
    if isinstance(value, types.MethodType):
        return ('method', _compile_node(value.__self__, depth + 1, functions),
                _compile_node(value.__func__, depth + 1, functions))
    if isinstance(value, types.FunctionType):
        key = id(value), depth
        if key not in functions:
            if value.__defaults__ is None and value.__kwdefaults__ is None and not value.__closure__:
                if depth >= 8: raise ValueError('Unsupported semantic closure')
                functions[key] = ('simple-function', value, value.__code__)
                return functions[key]
            functions[key] = ('function', value, value.__code__,
                _compile_node(value.__defaults__, depth + 1, functions),
                _compile_node(value.__kwdefaults__, depth + 1, functions),
                tuple(_compile_node(cell.cell_contents, depth + 1, functions) for cell in value.__closure__ or ()))
        return functions[key]
    if isinstance(value, types.BuiltinFunctionType):
        return 'builtin', value, _compile_node(getattr(value, '__self__', None), depth + 1, functions)
    return 'identity', kind, value  # Pin original type AND every opaque descendant/descriptor.


def _fast_matches(pending):
    """Iterative live proof; unknown/mismatched state goes to the original freezer."""
    stack = list(pending)
    checked_functions = None
    while stack:
        node, value = stack.pop()
        kind = node[0]
        if kind == 'scalar':
            if type(value) is not node[1] or value != node[2]: return False
        elif kind == 'float':
            if type(value) is not float or value.hex() != node[1]: return False
        elif kind == 'sequence':
            if type(value) is not node[1] or len(value) != len(node[2]): return False
            for child, current in zip(node[2], value): stack.append((child, current))
        elif kind == 'mapping':
            if type(value) is not dict or len(value) != len(node[1]): return False
            if any(type(key) is not str for key in value): return False
            for key, child in node[1]:
                if key not in value: return False
                stack.append((child, value[key]))
        elif kind == 'method':
            if not isinstance(value, types.MethodType): return False
            stack.append((node[1], value.__self__))
            stack.append((node[2], value.__func__))
        elif kind == 'simple-function':
            if (value is not node[1] or value.__code__ is not node[2] or
                    value.__defaults__ is not None or value.__kwdefaults__ is not None or value.__closure__):
                return False
        elif kind == 'function':
            if value is not node[1] or value.__code__ is not node[2]: return False
            # Every location has passed identity BEFORE shared metadata is factored.
            marker = id(node)
            if checked_functions is None: checked_functions = set()
            if marker in checked_functions: continue
            checked_functions.add(marker)
            cells = value.__closure__ or ()
            if len(cells) != len(node[5]): return False
            stack.append((node[3], value.__defaults__))
            stack.append((node[4], value.__kwdefaults__))
            for child, cell in zip(node[5], cells): stack.append((child, cell.cell_contents))
        elif kind == 'builtin':
            if value is not node[1]: return False
            stack.append((node[2], getattr(value, '__self__', None)))
        elif type(value) is not node[1] or value is not node[2]:
            return False
    return True


def _positive_shape(prototype):
    """Only shallow dictionaries of immutable builtin scalars or scalar tuples."""
    if type(prototype) is not dict: return None
    result = []
    for key, value in prototype.items():
        if type(key) is not str: return None
        kind = type(value)
        if kind in (type(None), str, int, bool, bytes, float):
            result.append((key, kind, value.hex() if kind is float else value, None))
        elif kind is tuple:
            children = []
            for child in value:
                child_type = type(child)
                if child_type not in (type(None), str, int, bool, bytes, float): return None
                children.append((child_type, child.hex() if child_type is float else child))
            result.append((key, tuple, value, tuple(children)))
        else:
            return None
    return tuple(result)


def _positive_mapping_matches(shape, value):
    if type(value) is not dict or len(value) != len(shape): return False
    # Validate ALL key types before any lookup, like the reference freezer.
    for key in value:
        if type(key) is not str: return False
    for key, expected_type, expected, children in shape:
        if key not in value: return False
        current = value[key]
        if type(current) is not expected_type: return False
        if children is None:
            if (current.hex() if expected_type is float else current) != expected: return False
        elif current is not expected:
            if len(current) != len(children): return False
            for child, (child_type, child_value) in zip(current, children):
                if type(child) is not child_type: return False
                if (child.hex() if child_type is float else child) != child_value: return False
        # A pinned exact tuple with only immutable builtin children cannot change.
    return True


def compile_matcher(prototype, expected=None):
    return CompiledMatcher(prototype, expected)


class CompiledChecks:
    """Independent live locations with shared program-function metadata constraints."""
    def __init__(self, prototypes):
        functions = {}
        self.expected = tuple(freeze(value) for value in prototypes)
        self.nodes = tuple(_compile_node(value, 0, functions) for value in prototypes)
        self.direct = self._direct_owner = _direct_constraints.compile_predicate(self.nodes)

    def matches(self, values):
        if len(values) != len(self.nodes): return False
        if self.direct is not self._direct_owner: return False
        if self.direct is not None:
            outcome = self.direct.evaluate(values)
            if outcome is None: return False
            if outcome: return True
        if _fast_matches(zip(self.nodes, values)): return True
        return tuple(freeze(value) for value in values) == self.expected


def _compiler_items():
    return (types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.CodeType,
            CompiledMatcher, CompiledMatcher.__new__, CompiledMatcher.__getattribute__,
            CompiledMatcher.__init__, CompiledMatcher.matches, CompiledMatcher.equivalent,
            CompiledChecks, CompiledChecks.__new__, CompiledChecks.__getattribute__,
            CompiledChecks.__init__, CompiledChecks.matches,
            _compile_node, _fast_matches, _positive_shape, _positive_mapping_matches,
            compile_matcher, _compiler_items, compiler_definition,
            freeze, class_resolution, global_reads, global_values, seal_readers, seal_definition,
            _direct_constraints, _direct_constraints.compile_predicate, _direct_constraints.known_startup,
            _direct_constraints.definition, _direct_constraints._items)


def compiler_definition():
    return freeze(_compiler_items()), global_values(_COMPILER_READS)


from . import _direct_constraints

_COMPILER_READS = seal_readers(_compiler_items)
_COMPILER_DEFINITION = seal_definition(compiler_definition)
